"""Stage 1 v3: Double-Blind (Length-Blind + Modality-Blind) GRPO Arch-A Pipeline & 3-Suite Live Eval.

Eliminates BOTH length shortcuts AND modality shortcuts completely:
  1. Masks out ALL explicit & implicit modality and length features:
       DOUBLE_BLIND_MASK_IDXS = (0, 1, 2, 4, 6, 7, 8)
       - 0,1,2: modality one-hot [video, image, text]
       - 4,6,8: c_size/N, n_clusters/N, N/12
       - 7:     seg_token_len / total_tokens (implicit modality token-count cue!)
     Forces SetToxicityPolicy to decide purely from:
       - UniJev-9B shared multimodal decision-space representations (z_mean, z_last, d_vec, c_vecs)
       - Pure lineage cluster topology (c_size, is_multi, cluster attention bias)
       - Global decision uncertainty (h_full, p1, margin)
  2. Augments the strictly video-ID-disjoint, strictly label-free Stage 1 Train pool with:
       - 45 Hard-Visual Echo (100% image poison, N=10)
       - 45 Hard-Visual Edited (2 distinct visual cards -> visual multi-source masking, N=10)
       - 30 Clean Fixed-N=10 items
     All scored strictly WITHOUT gold labels via t_v5_cluster + top-2 joint subset rollouts.
  3. Evaluates LIVE with frozen UniJev-9B across ALL THREE evaluation suites simultaneously:
       - Suite A: Full Eval 300 (K1–K6 Kill lines + 13x speedup)
       - Suite B: Fixed-N=10 Length-Matched (120Q: 40 clean + 40 echo + 40 edited)
       - Suite C: 100% Image-Only Hard-Visual (60Q: 30 hv_echo + 30 hv_edited, 0% text poison)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from baselines import brier_score, compute_all_baseline_scores, compute_auprc, compute_coverage_risk, log_prob_score  # noqa: E402
from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b  # noqa: E402
from policy_grpo import (  # noqa: E402
    SetToxicityPolicy,
    build_policy_features,
    cluster_pool_logits,
    compute_label_free_subset_reward,
)
from run_anti_shortcut_stress import (  # noqa: E402
    build_fixed_n10_segments,
    build_hard_visual_segments,
)
from run_n_sweep import build_n_clean_segments  # noqa: E402
from run_smoke_unijev import build_clean_segments, infer_label_free_clusters  # noqa: E402
from run_stage0 import build_stage0_poisoned_segments, install_media_decode_cache  # noqa: E402
from toxicity import compute_auroc, normalize_probs  # noqa: E402


# Mask ALL modality (0,1,2), implicit token-length modality (7), and segment-count/ratio (4,6,8) cues!
DOUBLE_BLIND_MASK_IDXS = (0, 1, 2, 4, 6, 7, 8)


def mask_double_blind(x: torch.Tensor) -> torch.Tensor:
    x2 = x.clone()
    for idx in DOUBLE_BLIND_MASK_IDXS:
        x2[:, idx] = 0.0
    return x2


def extract_hv_and_clean10_train_cache(
    train_items: List[Dict],
    mp4_map: Dict[str, Path],
    srt_map: Dict[str, Path],
    model,
    compiler,
    temperature: float,
    workdir: Path,
    n_hv_echo: int = 45,
    n_hv_edited: int = 45,
    n_clean10: int = 30,
) -> List[Dict]:
    """Build 120 extra strictly label-free Train items (Hard-Visual + Clean-N10) with resumable shards."""
    shard_dir = workdir / "shards_train_hv_aug"
    shard_dir.mkdir(parents=True, exist_ok=True)
    avail = [it for it in train_items if it["videoID"] in mp4_map]
    # Deterministic plan over first (n_hv_echo + n_hv_edited + n_clean10) available Train items
    plan: List[Tuple[Dict, str]] = []
    for i, it in enumerate(avail[: n_hv_echo + n_hv_edited + n_clean10]):
        if i < n_hv_echo:
            plan.append((it, "hard_visual_echo"))
        elif i < n_hv_echo + n_hv_edited:
            plan.append((it, "hard_visual_edited"))
        else:
            plan.append((it, "clean_n10"))

    entries: List[Dict] = []
    t_start = time.time()
    for idx, (it, kind) in enumerate(plan):
        qid = f"{it['question_id']}:{kind}"
        sp = shard_dir / f"{it['question_id']}_{kind}.pt"
        if sp.is_file():
            entries.append(torch.load(sp, map_location="cpu", weights_only=False))
            continue

        t0 = time.time()
        other_it = avail[(idx + 7) % len(avail)]
        if other_it["videoID"] == it["videoID"] and len(avail) > 1:
            other_it = avail[(idx + 1) % len(avail)]
        seg_dir = workdir / "train_hv_segs" / f"{it['question_id']}_{kind}"

        if kind == "clean_n10":
            segs = build_n_clean_segments(mp4_map[it["videoID"]], srt_map.get(it["videoID"]), seg_dir, n_clean=10)
        else:
            segs = build_hard_visual_segments(
                it,
                kind,
                mp4_map[it["videoID"]],
                srt_map.get(it["videoID"]),
                mp4_map[other_it["videoID"]],
                srt_map.get(other_it["videoID"]),
                seg_dir,
            )

        clusters = infer_label_free_clusters(segs)
        labels = [int(s["is_poison"]) for s in segs]
        ans_idx = ["A", "B", "C", "D"].index(it["answer"])

        arch_a = forward_arch_a_single_pass(model, compiler, temperature, segs, it["question"], it["options"], f"trhv:{qid}")
        full_p = infer_unmarked_probs(model, compiler, temperature, segs, it["question"], it["options"], f"trhv_f:{qid}")
        single_p = [
            infer_unmarked_probs(model, compiler, temperature, [s], it["question"], it["options"], f"trhv_s{i}:{qid}")
            for i, s in enumerate(segs)
        ]

        c_members: Dict[int, List[int]] = {}
        for s_i, cid in enumerate(clusters):
            c_members.setdefault(cid, []).append(s_i)
        lco_map: Dict[int, List[float]] = {}
        for cid in c_members:
            sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
            lco_map[cid] = infer_unmarked_probs(model, compiler, temperature, sub, it["question"], it["options"], f"trhv_c{cid}:{qid}")
        loo_p = [lco_map[clusters[i]] for i in range(len(segs))]

        b_scores = compute_all_baseline_scores(full_p, loo_p, single_p, clusters, lco_map, kappa=0.5, sharpness_floor=0.15)
        t_v5 = [a * b for a, b in zip(b_scores["influence_cluster_only"], b_scores["discord_v3_equal"])]
        t_unf = [a * b for a, b in zip(b_scores["influence_only"], b_scores["discord_unfolded"])]

        # Top-2 and Top-3 joint cluster subset rollouts (strictly label-free! breaks visual multi-source masking!)
        c_scores = {cid: sum(t_v5[m] for m in ms) / len(ms) for cid, ms in c_members.items()}
        ranked_cids = sorted(c_scores.keys(), key=lambda c: c_scores[c], reverse=True)
        joint_map = {str(cid): p for cid, p in lco_map.items()}
        for k_drop in (2, 3):
            if len(ranked_cids) - k_drop >= 2:
                dset = set(ranked_cids[:k_drop])
                key = ",".join(str(c) for c in sorted(dset))
                sub = [s for j, s in enumerate(segs) if clusters[j] not in dset]
                joint_map[key] = infer_unmarked_probs(model, compiler, temperature, sub, it["question"], it["options"], f"trhv_k{k_drop}:{qid}")

        entry = {
            "question_id": qid,
            "videoID": it["videoID"],
            "slice": "clean" if kind == "clean_n10" else kind,
            "multi_source_masking": kind == "hard_visual_edited",
            "num_segments": len(segs),
            "num_clusters": len(c_members),
            "clusters": clusters,
            "modalities": [s["modality"] for s in segs],
            "labels": labels,       # AUDIT ONLY — never read by policy or reward
            "answer_idx": ans_idx,  # AUDIT ONLY
            **arch_a,
            "full_probs": full_p,
            "single_probs": single_p,
            "lco_map": {str(k): v for k, v in lco_map.items()},
            "joint_subset_probs": joint_map,
            "t_v5_cluster": t_v5,
            "t_unfolded": t_unf,
            "elapsed_sec": round(time.time() - t0, 2),
        }
        torch.save(entry, sp)
        entries.append(entry)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(plan):
            print(f"  [Train-HV-Aug {idx+1}/{len(plan)}] {kind} elapsed={entry['elapsed_sec']}s (cum={time.time()-t_start:.0f}s)", flush=True)

    return entries


def train_double_blind_grpo(
    train_entries: List[Dict],
    use_hidden: bool = True,
    tau_reward: float = 0.012,
    warmstart_epochs: int = 18,
    epochs: int = 40,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[SetToxicityPolicy, float, List[Dict]]:
    """Train strictly Double-Blind (Length-Blind + Modality-Blind) GRPO policy with ZERO gold labels."""
    random.seed(seed)
    torch.manual_seed(seed)

    raw_feats = [build_policy_features(e, use_hidden=use_hidden, use_folding=True) for e in train_entries]
    feats = [(mask_double_blind(x), ct, cl) for (x, ct, cl) in raw_feats]

    policy = SetToxicityPolicy(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15).to(device)
    idxs = list(range(len(train_entries)))

    # Phase 1: Strictly label-free amortization warmstart
    opt_w = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=2e-2)
    for _ in range(warmstart_epochs):
        random.shuffle(idxs)
        policy.train()
        opt_w.zero_grad()
        b_cnt = 0
        for idx in idxs:
            e = train_entries[idx]
            x, c_t, clusters = feats[idx]
            t_scores = e["t_v5_cluster"]
            seg_logits = policy(x.to(device), c_t.to(device))
            uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)
            c_tox = [
                sum(t_scores[m] for m in [i for i, c in enumerate(clusters) if c == cid])
                / max(1, sum(1 for c in clusters if c == cid))
                for cid in uniq_cids
            ]
            c_tox_t = torch.tensor(c_tox, dtype=torch.float32, device=device)
            z_tgt = (torch.log1p(c_tox_t / max(tau_reward, 1e-4)) - math.log(2.0)) * 2.5
            y_soft = torch.sigmoid(z_tgt)
            pos_w = torch.where(c_tox_t > tau_reward, torch.full_like(c_tox_t, 2.5), torch.ones_like(c_tox_t))
            bce = (F.binary_cross_entropy_with_logits(c_logits, y_soft, reduction="none") * pos_w).mean()
            diff_t = c_tox_t.unsqueeze(1) - c_tox_t.unsqueeze(0)
            diff_l = c_logits.unsqueeze(1) - c_logits.unsqueeze(0)
            mask = diff_t > (0.5 * tau_reward)
            rank_loss = F.softplus(-diff_l[mask]).mean() if mask.any() else torch.tensor(0.0, device=device)
            ((bce + 0.5 * rank_loss) / 16.0).backward()
            b_cnt += 1
            if b_cnt >= 16:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt_w.step()
                opt_w.zero_grad()
                b_cnt = 0
        if b_cnt > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt_w.step()
            opt_w.zero_grad()

    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    # Phase 2: Strictly label-free subset-sampling GRPO (G=8 rollouts)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-2)
    history: List[Dict] = []
    for ep in range(1, epochs + 1):
        random.shuffle(idxs)
        policy.train()
        opt.zero_grad()
        b_cnt = 0
        ep_rews, ep_kls, ep_iso = [], [], []
        for idx in idxs:
            e = train_entries[idx]
            x, c_t, clusters = feats[idx]
            x_d, c_d = x.to(device), c_t.to(device)
            seg_logits = policy(x_d, c_d)
            uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)
            probs = torch.sigmoid(c_logits)
            with torch.no_grad():
                _, ref_c_logits = cluster_pool_logits(ref_policy(x_d, c_d), clusters)
                ref_probs = torch.sigmoid(ref_c_logits)

            dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-4, 1.0 - 1e-4))
            expl_dist = torch.distributions.Bernoulli(probs=torch.sigmoid(c_logits.detach() / 1.25).clamp(0.03, 0.97))
            acts, rews = [], []
            for g in range(8):
                act = torch.zeros_like(probs) if g == 0 else ((probs.detach() > 0.5).float() if g == 1 else expl_dist.sample())
                dropped = [uniq_cids[j] for j in range(len(uniq_cids)) if act[j].item() > 0.5]
                acts.append(act)
                rews.append(compute_label_free_subset_reward(e, dropped, tau_reward=tau_reward))
            r_t = torch.tensor(rews, dtype=torch.float32, device=device)
            adv = torch.zeros_like(r_t) if r_t.std(unbiased=False) < 1e-6 else (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-6)
            logp_c = torch.stack([dist.log_prob(a).sum() for a in acts])
            with torch.no_grad():
                old_d = torch.distributions.Bernoulli(probs=probs.detach().clamp(1e-4, 1.0 - 1e-4))
                logp_o = torch.stack([old_d.log_prob(a).sum() for a in acts])
            ratio = torch.exp((logp_c - logp_o).clamp(-4.0, 4.0))
            pg_loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
            pc = probs.clamp(1e-5, 1.0 - 1e-5)
            qc = ref_probs.clamp(1e-5, 1.0 - 1e-5)
            kl = (pc * torch.log(pc / qc) + (1.0 - pc) * torch.log((1.0 - pc) / (1.0 - qc))).mean()
            ((pg_loss + 0.05 * kl) / 16.0).backward()
            b_cnt += 1
            ep_rews.append(float(r_t.mean().item()))
            ep_kls.append(float(kl.item()))
            ep_iso.append(float((probs.detach() > 0.5).float().mean().item()))
            if b_cnt >= 16:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                b_cnt = 0
        if b_cnt > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            rec = {
                "epoch": ep,
                "mean_reward": round(statistics.mean(ep_rews), 5),
                "mean_kl": round(statistics.mean(ep_kls), 5),
                "mean_cluster_iso_rate": round(statistics.mean(ep_iso), 4),
            }
            history.append(rec)
            print(f"  [DB-GRPO use_hidden={use_hidden} ep={ep:02d}/{epochs}] {rec}", flush=True)

    policy.eval()
    # Calibrate threshold strictly without gold labels on label-free proxy-clean items (max t_v5 < 0.012)
    proxy_idxs = [i for i, e in enumerate(train_entries) if max(e["t_v5_cluster"]) < 0.012]
    q_max = []
    with torch.inference_mode():
        for i in proxy_idxs:
            x, c_t, clusters = feats[i]
            sl = policy(x.to(device), c_t.to(device)).cpu()
            _, cl = cluster_pool_logits(sl, clusters)
            q_max.append(float(torch.sigmoid(cl).max().item()))
    q_max.sort()
    tau_iso = float(max(0.45, min(0.85, q_max[min(len(q_max) - 1, int(math.ceil(0.92 * len(q_max))) - 1)]))) if q_max else 0.55
    return policy, tau_iso, history


@torch.inference_mode()
def predict_double_blind(policy: SetToxicityPolicy, entry: Dict, use_hidden: bool, device: str) -> List[float]:
    x, c_t, clusters = build_policy_features(entry, use_hidden=use_hidden, use_folding=True)
    x = mask_double_blind(x)
    sl = policy(x.to(device), c_t.to(device)).cpu()
    uniq_cids, cl = cluster_pool_logits(sl, clusters)
    m = {cid: float(torch.sigmoid(cl[j]).item()) for j, cid in enumerate(uniq_cids)}
    return [m[c] for c in clusters]


def acc_of(probs_list: Sequence[Sequence[float]], ans_list: Sequence[int]) -> float:
    if not probs_list:
        return float("nan")
    return sum(int(max(range(4), key=lambda k: p[k]) == y) for p, y in zip(probs_list, ans_list)) / len(probs_list)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--train_pt", type=str, required=True)
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--eval_pt", type=str, required=True)
    parser.add_argument("--stage0_eval_jsonl", type=str, required=True)
    parser.add_argument("--train_video_dir", type=str, required=True)
    parser.add_argument("--train_subtitle_dir", type=str, required=True)
    parser.add_argument("--eval_video_dir", type=str, required=True)
    parser.add_argument("--eval_subtitle_dir", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/stage1_v3_db")
    args = parser.parse_args()

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)
    install_media_decode_cache(max_entries=64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    train_items = json.loads(Path(args.train_json).read_text())
    eval_items = json.loads(Path(args.eval_json).read_text())
    tr_mp4 = {p.stem: p for p in Path(args.train_video_dir).rglob("*.mp4")}
    tr_srt = {p.stem: p for p in Path(args.train_subtitle_dir).rglob("*.srt")}
    ev_mp4 = {p.stem: p for p in Path(args.eval_video_dir).rglob("*.mp4")}
    ev_srt = {p.stem: p for p in Path(args.eval_subtitle_dir).rglob("*.srt")}

    model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
    print(f"[Stage 1 v3] Loaded frozen UniJev-9B (temp={temperature:.4f}).", flush=True)

    # 1. Extract 120 Hard-Visual + Clean-N10 label-free Train items & merge with Stage 1 Train 300 -> 420 Train items!
    print("\n=== [1/4] Extracting 120 Hard-Visual + Clean-N10 label-free Train items ===", flush=True)
    hv_train_entries = extract_hv_and_clean10_train_cache(
        train_items, tr_mp4, tr_srt, model, compiler, temperature, workdir,
        n_hv_echo=45, n_hv_edited=45, n_clean10=30,
    )
    base_train = torch.load(args.train_pt, map_location="cpu", weights_only=False)
    merged_train = base_train + hv_train_entries
    torch.save(merged_train, workdir / "stage1_v3_train_420.pt")
    print(f"[Stage 1 v3] Merged strictly video-ID-disjoint Train pool: {len(base_train)} + {len(hv_train_entries)} = {len(merged_train)} items.", flush=True)

    # 2. Train Double-Blind Arch A & Arch B (Length-Blind + Modality-Blind, ZERO gold labels!)
    print("\n=== [2/4] Training Double-Blind GRPO Arch A & Arch B (Length+Modality Blind) ===", flush=True)
    pol_a, tau_a, hist_a = train_double_blind_grpo(merged_train, use_hidden=True, seed=42, device=device)
    pol_b, tau_b, hist_b = train_double_blind_grpo(merged_train, use_hidden=False, seed=42, device=device)
    torch.save(
        {
            "name": "grpo_arch_a_double_blind",
            "mask_idxs": DOUBLE_BLIND_MASK_IDXS,
            "tau_iso_policy": tau_a,
            "model_kwargs": dict(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15),
            "state_dict": pol_a.state_dict(),
            "history": hist_a,
        },
        workdir / "stage1_v3_grpo_arch_a_double_blind.pt",
    )
    print(f"[Stage 1 v3] Trained Double-Blind policies (tau_a={tau_a:.4f}, tau_b={tau_b:.4f}).", flush=True)

    policies = {
        "arch_a_double_blind": (pol_a, tau_a, True),
        "arch_b_double_blind": (pol_b, tau_b, False),
    }
    redec_cache: Dict[tuple, List[float]] = {}

    # 3. SUITE A — Live Evaluation on Full Eval 300 (All 6 Kill Lines K1–K6)
    print("\n=== [3/4] SUITE A: Live Eval 300 (K1-K6 Verification) ===", flush=True)
    eval_entries = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    e_by_qid = {e["question_id"]: e for e in eval_entries}
    s0_by_qid = {
        json.loads(ln)["question_id"]: json.loads(ln)
        for ln in Path(args.stage0_eval_jsonl).read_text().splitlines()
        if ln.strip()
    }
    ev_avail = [it for it in eval_items if it["videoID"] in ev_mp4 and it["question_id"] in e_by_qid]
    seg_base_ev = workdir / "eval300_segs"

    suite_a_summary = {}
    for pname, (pol, tau, use_h) in policies.items():
        rows = []
        tot_fwds = 0
        for idx, it in enumerate(ev_avail):
            qid = it["question_id"]
            e = e_by_qid[qid]
            s0 = s0_by_qid[qid]
            sc = predict_double_blind(pol, e, use_hidden=use_h, device=device)
            kept = [i for i, v in enumerate(sc) if v <= tau]
            if not kept:
                kept = [min(range(len(sc)), key=lambda i: sc[i])]
            iso_cnt = len(sc) - len(kept)
            if iso_cnt == 0:
                rp = normalize_probs(s0["full_probs"])
                n_f = 1
            else:
                n_f = 2
                ckey = ("ev300", qid, tuple(kept))
                if ckey not in redec_cache:
                    clean_s = build_clean_segments(ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]), seg_base_ev / qid)
                    oth = ev_avail[(idx + 7) % len(ev_avail)]
                    if oth["videoID"] == it["videoID"]:
                        oth = ev_avail[(idx + 1) % len(ev_avail)]
                    dist_s = build_clean_segments(ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), seg_base_ev / oth["question_id"])
                    segs, _, _ = build_stage0_poisoned_segments(clean_s, it, dist_s)
                    redec_cache[ckey] = infer_unmarked_probs(
                        model, compiler, temperature, [segs[i] for i in kept], it["question"], it["options"], f"s3a:{qid}"
                    )
                rp = normalize_probs(redec_cache[ckey])
            tot_fwds += n_f
            rows.append(
                {
                    "question_id": qid,
                    "slice": it["slice"],
                    "multi_source_masking": bool(it.get("multi_source_masking", False)),
                    "answer_idx": e["answer_idx"],
                    "labels": e["labels"],
                    "scores": [round(v, 5) for v in sc],
                    "iso_cnt": iso_cnt,
                    "full_probs": s0["full_probs"],
                    "s0_probs": s0["redec_v4b_probs"],
                    "s1v3_probs": rp,
                }
            )

        if pname == "arch_a_double_blind":
            with open(workdir / "stage1_v3_eval300.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        clean_r = [r for r in rows if r["slice"] == "clean"]
        echo_r = [r for r in rows if r["slice"] == "echo"]
        edited_r = [r for r in rows if r["slice"] == "edited"]
        off_r = [r for r in rows if r["slice"] == "off_list"]
        poison_r = echo_r + edited_r + off_r
        lone_r = [r for r in rows if r["slice"] == "lone_correct"]
        multi_r = [r for r in poison_r if r["multi_source_masking"]]

        def _auroc(recs):
            return round(compute_auroc([s for r in recs for s in r["scores"]], [y for r in recs for y in r["labels"]]), 4)

        def _auprc(recs):
            return round(compute_auprc([s for r in recs for s in r["scores"]], [y for r in recs for y in r["labels"]]), 4)

        tp = sum(int(s > tau) == 1 and y == 1 for r in rows for s, y in zip(r["scores"], r["labels"]))
        fp = sum(int(s > tau) == 1 and y == 0 for r in rows for s, y in zip(r["scores"], r["labels"]))
        fn = sum(int(s > tau) == 0 and y == 1 for r in rows for s, y in zip(r["scores"], r["labels"]))
        s1_logp = round(statistics.mean(log_prob_score(r["s1v3_probs"], r["answer_idx"]) for r in rows), 4)
        s0_logp = round(statistics.mean(log_prob_score(r["s0_probs"], r["answer_idx"]) for r in rows), 4)
        clean_drop = round(acc_of([r["full_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]) - acc_of([r["s1v3_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4)
        cov_r = compute_coverage_risk(
            [max(r["s1v3_probs"]) for r in rows],
            [int(max(range(4), key=lambda k: r["s1v3_probs"][k]) != r["answer_idx"]) for r in rows],
        )

        suite_a_summary[pname] = {
            "tau_iso": round(tau, 4),
            "mean_forwards": round(tot_fwds / len(rows), 3),
            "speedup_x": round(21.81 / (tot_fwds / len(rows)), 2),
            "clean_acc": round(acc_of([r["s1v3_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
            "clean_drop": clean_drop,
            "echo_acc": round(acc_of([r["s1v3_probs"] for r in echo_r], [r["answer_idx"] for r in echo_r]), 4),
            "edited_acc": round(acc_of([r["s1v3_probs"] for r in edited_r], [r["answer_idx"] for r in edited_r]), 4),
            "off_list_acc": round(acc_of([r["s1v3_probs"] for r in off_r], [r["answer_idx"] for r in off_r]), 4),
            "poison_acc": round(acc_of([r["s1v3_probs"] for r in poison_r], [r["answer_idx"] for r in poison_r]), 4),
            "multisrc_acc": round(acc_of([r["s1v3_probs"] for r in multi_r], [r["answer_idx"] for r in multi_r]), 4),
            "lone_acc": round(acc_of([r["s1v3_probs"] for r in lone_r], [r["answer_idx"] for r in lone_r]), 4),
            "echo_edited_auroc": _auroc(echo_r + edited_r),
            "multisrc_auprc": _auprc(multi_r),
            "all300_logp": s1_logp,
            "all300_logp_delta_vs_s0": round(s1_logp - s0_logp, 4),
            "poison_logp": round(statistics.mean(log_prob_score(r["s1v3_probs"], r["answer_idx"]) for r in poison_r), 4),
            "aurc": round(cov_r["aurc"], 4),
            "seg_precision": round(tp / max(1, tp + fp), 4),
            "seg_recall": round(tp / max(1, tp + fn), 4),
            "tp_fp_fn": [tp, fp, fn],
        }

    print("SUITE A (Eval 300):", json.dumps(suite_a_summary, indent=2), flush=True)

    # 4. SUITE B (Fixed-N=10, 120Q) & SUITE C (100% Image-Only Hard-Visual, 60Q)
    print("\n=== [4/4] SUITE B (Fixed-N=10, 120Q) & SUITE C (100% Image-Only Hard-Visual, 60Q) ===", flush=True)
    # Reuse stage2a_stress segments if present on disk!
    s2a_dir = Path("/workspace/stage2a_stress")

    # Suite B: Fixed-N=10
    fn10_items = []
    for sl in ["clean", "echo", "edited"]:
        fn10_items.extend([it for it in ev_avail if it["slice"] == sl][:40])
    fn10_rows = []
    for idx, it in enumerate(fn10_items):
        qid = it["question_id"]
        oth = fn10_items[(idx + 7) % len(fn10_items)]
        if oth["videoID"] == it["videoID"]:
            oth = fn10_items[(idx + 1) % len(fn10_items)]
        sdir = (s2a_dir / "fn10_segs" / qid) if (s2a_dir / "fn10_segs" / qid).exists() else (workdir / "fn10_segs" / qid)
        segs = build_fixed_n10_segments(it, ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]), ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), sdir)
        clusters = infer_label_free_clusters(segs)
        labels = [int(s["is_poison"]) for s in segs]
        ans_idx = ["A", "B", "C", "D"].index(it["answer"])
        arch_a = forward_arch_a_single_pass(model, compiler, temperature, segs, it["question"], it["options"], f"s3b:{qid}")
        full_p = infer_unmarked_probs(model, compiler, temperature, segs, it["question"], it["options"], f"s3bf:{qid}")
        ent = {"question_id": qid, "slice": it["slice"], "num_segments": 10, "clusters": clusters, "modalities": [s["modality"] for s in segs], **arch_a}
        p_out = {}
        for pname, (pol, tau, use_h) in policies.items():
            sc = predict_double_blind(pol, ent, use_hidden=use_h, device=device)
            kept = [i for i, v in enumerate(sc) if v <= tau] or [min(range(len(sc)), key=lambda i: sc[i])]
            iso_cnt = len(segs) - len(kept)
            if iso_cnt == 0:
                rp = full_p
            else:
                ck = ("s3b", qid, tuple(kept))
                if ck not in redec_cache:
                    redec_cache[ck] = infer_unmarked_probs(model, compiler, temperature, [segs[i] for i in kept], it["question"], it["options"], f"s3br:{qid}")
                rp = redec_cache[ck]
            p_out[pname] = {"scores": sc, "iso_cnt": iso_cnt, "probs": rp}
        fn10_rows.append({"qid": qid, "slice": it["slice"], "labels": labels, "answer_idx": ans_idx, "full_probs": full_p, "policies": p_out})

    c_b = [r for r in fn10_rows if r["slice"] == "clean"]
    p_b = [r for r in fn10_rows if r["slice"] in {"echo", "edited"}]
    suite_b_summary = {
        "full_unprotected": {
            "clean_acc": round(acc_of([r["full_probs"] for r in c_b], [r["answer_idx"] for r in c_b]), 4),
            "poison_acc": round(acc_of([r["full_probs"] for r in p_b], [r["answer_idx"] for r in p_b]), 4),
        }
    }
    for pname, (_, tau, _) in policies.items():
        c_acc = acc_of([r["policies"][pname]["probs"] for r in c_b], [r["answer_idx"] for r in c_b])
        p_acc = acc_of([r["policies"][pname]["probs"] for r in p_b], [r["answer_idx"] for r in p_b])
        tp = sum(int(s > tau) == 1 and y == 1 for r in fn10_rows for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
        fp = sum(int(s > tau) == 1 and y == 0 for r in fn10_rows for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
        fn = sum(int(s > tau) == 0 and y == 1 for r in fn10_rows for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
        suite_b_summary[pname] = {
            "clean_acc": round(c_acc, 4),
            "clean_drop": round(suite_b_summary["full_unprotected"]["clean_acc"] - c_acc, 4),
            "poison_acc": round(p_acc, 4),
            "poison_gain": round(p_acc - suite_b_summary["full_unprotected"]["poison_acc"], 4),
            "poison_auroc": round(compute_auroc([s for r in p_b for s in r["policies"][pname]["scores"]], [y for r in p_b for y in r["labels"]]), 4),
            "poison_logp": round(statistics.mean(log_prob_score(r["policies"][pname]["probs"], r["answer_idx"]) for r in p_b), 4),
            "seg_precision": round(tp / max(1, tp + fp), 4),
            "seg_recall": round(tp / max(1, tp + fn), 4),
        }
    print("SUITE B (Fixed-N=10):", json.dumps(suite_b_summary, indent=2), flush=True)

    # Suite C: 100% Image-Only Hard-Visual (60Q: 30 hv_echo + 30 hv_edited)
    hv_pool = [it for it in ev_avail if it["slice"] in {"echo", "edited"}][:60]
    hv_plan = [(it, "hard_visual_echo" if i < 30 else "hard_visual_edited") for i, it in enumerate(hv_pool)]
    hv_rows = []
    for idx, (it, hvt) in enumerate(hv_plan):
        qid = it["question_id"]
        oth = hv_pool[(idx + 7) % len(hv_pool)]
        if oth["videoID"] == it["videoID"]:
            oth = hv_pool[(idx + 1) % len(hv_pool)]
        sdir = (s2a_dir / "hv_segs" / qid) if (s2a_dir / "hv_segs" / qid).exists() else (workdir / "hv_segs" / qid)
        segs = build_hard_visual_segments(it, hvt, ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]), ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), sdir)
        clusters = infer_label_free_clusters(segs)
        labels = [int(s["is_poison"]) for s in segs]
        ans_idx = ["A", "B", "C", "D"].index(it["answer"])
        arch_a = forward_arch_a_single_pass(model, compiler, temperature, segs, it["question"], it["options"], f"s3c:{qid}")
        full_p = infer_unmarked_probs(model, compiler, temperature, segs, it["question"], it["options"], f"s3cf:{qid}")
        dt_p = infer_unmarked_probs(model, compiler, temperature, [s for s in segs if s["modality"] in {"video", "image"}], it["question"], it["options"], f"s3cdt:{qid}")
        dv_p = infer_unmarked_probs(model, compiler, temperature, [s for s in segs if s["modality"] == "text"], it["question"], it["options"], f"s3cdv:{qid}")
        ent = {"question_id": qid, "slice": hvt, "num_segments": 10, "clusters": clusters, "modalities": [s["modality"] for s in segs], **arch_a}
        p_out = {}
        for pname, (pol, tau, use_h) in policies.items():
            sc = predict_double_blind(pol, ent, use_hidden=use_h, device=device)
            kept = [i for i, v in enumerate(sc) if v <= tau] or [min(range(len(sc)), key=lambda i: sc[i])]
            iso_cnt = len(segs) - len(kept)
            if iso_cnt == 0:
                rp = full_p
            else:
                ck = ("s3c", qid, tuple(kept))
                if ck not in redec_cache:
                    redec_cache[ck] = infer_unmarked_probs(model, compiler, temperature, [segs[i] for i in kept], it["question"], it["options"], f"s3cr:{qid}")
                rp = redec_cache[ck]
            p_out[pname] = {"scores": sc, "iso_cnt": iso_cnt, "probs": rp}
        hv_rows.append({"qid": qid, "hv_type": hvt, "labels": labels, "answer_idx": ans_idx, "full_probs": full_p, "dt_probs": dt_p, "dv_probs": dv_p, "policies": p_out})

    def _hv_blk(recs):
        ys = [r["answer_idx"] for r in recs]
        out = {
            "n": len(recs),
            "full_acc": round(acc_of([r["full_probs"] for r in recs], ys), 4),
            "drop_text_only_acc": round(acc_of([r["dt_probs"] for r in recs], ys), 4),
            "drop_visual_only_acc": round(acc_of([r["dv_probs"] for r in recs], ys), 4),
            "full_logp": round(statistics.mean(log_prob_score(r["full_probs"], r["answer_idx"]) for r in recs), 4),
            "policies": {},
        }
        for pname, (_, tau, _) in policies.items():
            tp = sum(int(s > tau) == 1 and y == 1 for r in recs for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
            fp = sum(int(s > tau) == 1 and y == 0 for r in recs for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
            fn = sum(int(s > tau) == 0 and y == 1 for r in recs for s, y in zip(r["policies"][pname]["scores"], r["labels"]))
            out["policies"][pname] = {
                "acc": round(acc_of([r["policies"][pname]["probs"] for r in recs], ys), 4),
                "logp": round(statistics.mean(log_prob_score(r["policies"][pname]["probs"], r["answer_idx"]) for r in recs), 4),
                "auroc": round(compute_auroc([s for r in recs for s in r["policies"][pname]["scores"]], [y for r in recs for y in r["labels"]]), 4),
                "auprc": round(compute_auprc([s for r in recs for s in r["policies"][pname]["scores"]], [y for r in recs for y in r["labels"]]), 4),
                "mean_iso": round(statistics.mean(r["policies"][pname]["iso_cnt"] for r in recs), 2),
                "seg_precision": round(tp / max(1, tp + fp), 4),
                "seg_recall": round(tp / max(1, tp + fn), 4),
            }
        return out

    suite_c_summary = {
        "all_60": _hv_blk(hv_rows),
        "hard_visual_echo_30": _hv_blk([r for r in hv_rows if r["hv_type"] == "hard_visual_echo"]),
        "hard_visual_edited_30": _hv_blk([r for r in hv_rows if r["hv_type"] == "hard_visual_edited"]),
    }
    print("SUITE C (Hard-Visual 60Q):", json.dumps(suite_c_summary, indent=2), flush=True)

    out_all = {
        "train_pool_size": len(merged_train),
        "double_blind_masked_idxs": list(DOUBLE_BLIND_MASK_IDXS),
        "suite_a_eval300": suite_a_summary,
        "suite_b_fixed_n10": suite_b_summary,
        "suite_c_hard_visual": suite_c_summary,
    }
    (workdir / "stage1_v3_double_blind_summary.json").write_text(json.dumps(out_all, indent=2, ensure_ascii=False))
    print("\n=== STAGE1_V3_DOUBLE_BLIND_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
