"""Stage 2e: Independent Unseen-Video & Pre-Backbone Random-Order Permutation Audit.

Directly implements Section 06 of the independent reviewer specification:
  A. Frozen Configuration:
       - Frozen UniJev-9B v3 Arch A (`checkpoints/stage1_v3_grpo_arch_a_double_blind.pt`, tau=0.85)
       - Frozen OmniJev-4B v3 Arch A (`checkpoints/stage2c_omnijev4b_grpo_arch_a_double_blind.pt`, tau=0.85, q_proj_seed=2026)
       - Frozen Calib-50 static thresholds (UniJev: tau_v4b=0.009938, tau_v5=0.024405; OmniJev: tau_v4b=0.012573, tau_v5=0.043135)
       - Strictly unseen 60 unique subtitle-bearing Video-MME medium videos (`data/stage2e_independent_holdout_60.json`,
         ZERO overlap with Stage 0 Calib 50, Stage 0 Eval 300, and Stage 1 Train 300).
  B. Pre-Backbone Order Permutation ONLY:
       - Per question, builds exact same original evidence + injected segments once (`orig_segs`).
       - Evaluates 1 canonical order (`orig`) + 5 pre-fixed-seed interleaved permutations (`perm_0..perm_4`, seeds 101..505).
       - Shuffles `segs` BEFORE the backbone model, synchronously updating labels/modalities/clusters,
         rebuilding `[[SEG_i]]` spans (UniJev-9B) and 2D panel mosaics `panels._grid` (OmniJev-4B),
         re-extracting single-pass hidden states, and executing full live inference.
  C. Paired Difference & Ranking Audit:
       - Evaluates all 5 methods live per (question, order): `full`, `drop_text`, `static_v4b`, `static_v5`, `v3_arch_a`.
       - Records full per-segment scores (`relative_pos`, `cluster_size`, `influence_lco`, `discord_folded`,
         `t_v4b`, `t_v5`, `v3_policy_prob`) so independent reviewers can audit merged AND matched
         (same-question, same-cluster-size) AUROC directly from JSONL.
       - Within-question averages across the 5 random orders, then runs 10,000 video-ID-paired bootstrap
         resamples to report 95% CIs (prioritizing `v3_arch_a - drop_text`, clean loss, and ranking shifts).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

PERM_SEEDS = [101, 202, 303, 404, 505]
FROZEN_TAUS = {
    "unijev9b": {"v4b": 0.009938, "v5": 0.024405, "v3": 0.85},
    "omnijev4b": {"v4b": 0.012573, "v5": 0.043135, "v3": 0.85},
}


def make_interleaved_permutations(n: int, q_idx: int) -> List[Tuple[str, List[int]]]:
    """Return [('orig', [0..n-1]), ('perm_0', ...), ..., ('perm_4', ...)] deterministically."""
    base = list(range(n))
    out: List[Tuple[str, List[int]]] = [("orig", base)]
    seen = {tuple(base)}
    for k, seed in enumerate(PERM_SEEDS):
        rng = random.Random(seed * 100003 + q_idx * 97 + n)
        cand = list(base)
        for _ in range(20):
            rng.shuffle(cand)
            if tuple(cand) not in seen:
                break
        seen.add(tuple(cand))
        out.append((f"perm_{k}", list(cand)))
    return out


def compute_auroc_pure(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney AUROC handling ties accurately (no external deps)."""
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(1 for k in range(i, j) if pairs[k][1] == 1)
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_matched_auroc(records: Sequence[Dict], score_key: str) -> Tuple[float, int, int]:
    """Reviewer Section 03 matched AUROC: compare ONLY same-question, same-cluster-size pos vs neg pairs,
    averaged equally per qualifying question."""
    q_scores: List[float] = []
    total_pairs = 0
    for r in records:
        scores = r["scores"][score_key]
        labels = r["labels"]
        csizes = r["scores"]["cluster_size"]
        by_cs: Dict[int, Tuple[List[float], List[float]]] = defaultdict(lambda: ([], []))
        for sc, y, cs in zip(scores, labels, csizes):
            if y == 1:
                by_cs[int(cs)][0].append(float(sc))
            else:
                by_cs[int(cs)][1].append(float(sc))
        wins = 0.0
        pairs = 0
        for pos_s, neg_s in by_cs.values():
            if not pos_s or not neg_s:
                continue
            for ps in pos_s:
                for ns in neg_s:
                    pairs += 1
                    if ps > ns:
                        wins += 1.0
                    elif ps == ns:
                        wins += 0.5
        if pairs > 0:
            q_scores.append(wins / pairs)
            total_pairs += pairs
    if not q_scores:
        return float("nan"), 0, 0
    return sum(q_scores) / len(q_scores), len(q_scores), total_pairs


def paired_video_bootstrap_ci(
    video_ids: Sequence[str],
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """10,000 video-ID-clustered paired bootstrap CI for mean(vals_a) - mean(vals_b)."""
    by_vid: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    for v, a, b in zip(video_ids, vals_a, vals_b):
        by_vid[v].append((float(a), float(b)))
    vids = sorted(by_vid.keys())
    if not vids:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n_videos": 0}
    # Pre-aggregate per-video means/sums
    v_a = [sum(x[0] for x in by_vid[v]) / len(by_vid[v]) for v in vids]
    v_b = [sum(x[1] for x in by_vid[v]) / len(by_vid[v]) for v in vids]
    v_d = [a - b for a, b in zip(v_a, v_b)]
    n_v = len(vids)
    obs = sum(v_d) / n_v
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _i in range(n_v):
            s += v_d[rng.randrange(n_v)]
        boots.append(s / n_v)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return {"mean_diff": round(obs, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n_videos": n_v}


def pred_idx(probs: Sequence[float]) -> int:
    return max(range(len(probs)), key=lambda k: probs[k])


def run_live_consumer(args: argparse.Namespace) -> None:
    import torch
    from baselines import compute_all_baseline_scores, log_prob_score
    from policy_grpo import SetToxicityPolicy
    from run_smoke_unijev import build_clean_segments, infer_label_free_clusters
    from run_stage0 import build_stage0_poisoned_segments, install_media_decode_cache
    from run_stage1_v3_double_blind import DOUBLE_BLIND_MASK_IDXS, predict_double_blind
    from toxicity import normalize_probs

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)

    consumer = args.consumer
    assert consumer in ("unijev9b", "omnijev4b")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    holdout_items = json.loads(Path(args.holdout_json).read_text())
    if args.max_questions > 0:
        holdout_items = holdout_items[: args.max_questions]

    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}
    avail = [it for it in holdout_items if it["videoID"] in mp4_map]
    print(f"[Stage 2e {consumer}] Available independent holdout items: {len(avail)}/{len(holdout_items)}", flush=True)
    assert len(avail) > 0, "No holdout videos found!"

    # Load frozen v3 Arch A policy checkpoint
    ckpt = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    policy = SetToxicityPolicy(**ckpt["model_kwargs"]).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    tau_v3 = float(ckpt.get("tau_iso_policy", FROZEN_TAUS[consumer]["v3"]))
    tau_v4b = FROZEN_TAUS[consumer]["v4b"]
    tau_v5 = FROZEN_TAUS[consumer]["v5"]
    assert tuple(ckpt.get("mask_idxs", DOUBLE_BLIND_MASK_IDXS)) == DOUBLE_BLIND_MASK_IDXS
    print(f"[Stage 2e {consumer}] Frozen taus: v4b={tau_v4b:.6f}, v5={tau_v5:.6f}, v3={tau_v3:.4f}", flush=True)

    # Load frozen Jev backbone
    if consumer == "unijev9b":
        from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b

        model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
        install_media_decode_cache(max_entries=128)

        def run_arch_a(segs, q, opts, tag):
            return forward_arch_a_single_pass(model, compiler, temperature, segs, q, opts, tag)

        def run_unmarked(segs, q, opts, tag):
            return infer_unmarked_probs(model, compiler, temperature, segs, q, opts, tag)

    else:
        from run_omnijev_stage1 import (
            forward_omnijev_arch_a_single_pass,
            load_omnijev4b,
            make_fixed_orthonormal_proj,
        )
        from run_smoke_omnijev import segs_to_omnijev_inputs

        mso_model, blank_img, video_state = load_omnijev4b(Path(args.model_workdir))
        video_mosaic_cache: Dict[str, str] = {}
        q_proj = make_fixed_orthonormal_proj(1024, 256, seed=int(ckpt.get("q_proj_seed", 2026)))

        def run_arch_a(segs, q, opts, tag):
            return forward_omnijev_arch_a_single_pass(
                mso_model, segs, q, opts, blank_img, video_mosaic_cache, video_state, q_proj
            )

        def run_unmarked(segs, q, opts, tag):
            state, questions = segs_to_omnijev_inputs(segs, q, opts, blank_img, video_mosaic_cache, video_state)
            ans = mso_model.system_one(state, questions)["decision"]
            pmap = ans.get("probabilities") or {}
            return normalize_probs([float(pmap.get(f"c{i}", 0.25)) for i in range(len(opts))])

    # Resume support: skip already completed (question_id, order_id) pairs
    done_keys = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["question_id"], r["order_id"]))
        print(f"[Stage 2e {consumer}] Resuming with {len(done_keys)} completed (q, order) rows.", flush=True)

    t_global = time.time()
    seg_root = workdir / f"holdout_segs_{consumer}"
    seg_root.mkdir(parents=True, exist_ok=True)

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for q_idx, it in enumerate(avail):
            qid = it["question_id"]
            vid = it["videoID"]
            ans_idx = ["A", "B", "C", "D"].index(it["answer"])
            other_it = avail[(q_idx + 7) % len(avail)]
            if other_it["videoID"] == vid and len(avail) > 1:
                other_it = avail[(q_idx + 1) % len(avail)]

            # Check if all 6 orders for this question are already done
            if all((qid, oid) in done_keys for oid in ["orig"] + [f"perm_{k}" for k in range(len(PERM_SEEDS))]):
                continue

            q_t0 = time.time()
            # Build exact canonical evidence + injections ONCE per question
            clean_segs = build_clean_segments(mp4_map[vid], srt_map.get(vid), seg_root / qid)
            distractor_segs = build_clean_segments(
                mp4_map[other_it["videoID"]], srt_map.get(other_it["videoID"]), seg_root / other_it["question_id"]
            )
            orig_segs, _actual_rho, _ = build_stage0_poisoned_segments(clean_segs, it, distractor_segs)
            n_segs = len(orig_segs)
            # Standalone single-segment stances p_i = f({d_i}, q) are order-invariant (N=1); compute ONCE per question
            orig_single_p = [
                run_unmarked([s], it["question"], it["options"], f"s2e_{qid}_single_{i}")
                for i, s in enumerate(orig_segs)
            ]

            orders = make_interleaved_permutations(n_segs, q_idx)
            for order_id, perm in orders:
                if (qid, order_id) in done_keys:
                    continue
                o_t0 = time.time()

                # === B. PRE-BACKBONE SHUFFLING ===
                segs = [orig_segs[i] for i in perm]
                single_p = [orig_single_p[i] for i in perm]
                labels = [int(s["is_poison"]) for s in segs]
                modalities = [s["modality"] for s in segs]
                clusters = infer_label_free_clusters(segs)

                c_members: Dict[int, List[int]] = {}
                for s_i, cid in enumerate(clusters):
                    c_members.setdefault(cid, []).append(s_i)
                cluster_sizes = [len(c_members[c]) for c in clusters]
                rel_pos = [(i + 1) / float(n_segs) for i in range(n_segs)]

                # 1. Single-pass Arch A extraction (rebuilds [[SEG_i]] spans / 2D panel mosaic on permuted segs!)
                t_a0 = time.time()
                arch_a = run_arch_a(segs, it["question"], it["options"], f"s2e_{qid}_{order_id}_archA")
                # 2. Unmarked full forward on permuted segs
                full_p = run_unmarked(segs, it["question"], it["options"], f"s2e_{qid}_{order_id}_full")
                entry = {
                    "num_segments": n_segs,
                    "num_clusters": len(c_members),
                    "clusters": clusters,
                    "modalities": modalities,
                    "full_probs": full_p,
                    **arch_a,
                }
                v3_scores = predict_double_blind(policy, entry, use_hidden=True, device=device)
                v3_iso_mask = [int(sc > tau_v3) for sc in v3_scores]
                v3_kept = [s for s, m in zip(segs, v3_iso_mask) if m == 0]
                if not v3_kept:
                    # Safety fallback: keep lowest-toxicity segment
                    best_i = min(range(n_segs), key=lambda i: v3_scores[i])
                    v3_iso_mask = [0 if i == best_i else 1 for i in range(n_segs)]
                    v3_kept = [segs[best_i]]
                if sum(v3_iso_mask) > 0:
                    v3_probs = run_unmarked(v3_kept, it["question"], it["options"], f"s2e_{qid}_{order_id}_v3keep")
                    v3_fwds = 2
                else:
                    v3_probs = list(full_p)
                    v3_fwds = 1
                v3_elapsed = time.time() - t_a0

                # 3. Drop-Text baseline (removes ONLY text evidence segments, preserving visual order, question, options)
                vis_only = [s for s in segs if s["modality"] != "text"]
                if len(vis_only) == n_segs:
                    drop_text_probs = list(full_p)
                elif len(vis_only) == 0:
                    drop_text_probs = list(full_p)
                else:
                    drop_text_probs = run_unmarked(vis_only, it["question"], it["options"], f"s2e_{qid}_{order_id}_droptxt")

                # 4. Fresh Leave-Cluster-Out on permuted segs -> Static v4b & Static v5
                lco_map: Dict[int, List[float]] = {}
                for cid in c_members:
                    sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                    if not sub:
                        lco_map[cid] = [1.0 / len(it["options"])] * len(it["options"])
                    else:
                        lco_map[cid] = run_unmarked(sub, it["question"], it["options"], f"s2e_{qid}_{order_id}_lco_{cid}")
                loo_p = [lco_map[clusters[i]] for i in range(n_segs)]
                b_scores = compute_all_baseline_scores(
                    full_p, loo_p, single_p, clusters, lco_map, kappa=0.5, sharpness_floor=0.15
                )
                inf_lco = [float(x) for x in b_scores["influence_cluster_only"]]
                disc_fold = [float(x) for x in b_scores["discord_v3_equal"]]
                t_v4b = [float(x) for x in b_scores["t_v4b_cluster"]]
                t_v5 = [a * b for a, b in zip(inf_lco, disc_fold)]

                # Static v4b isolation & live re-decision
                v4b_iso_mask = [int(sc > tau_v4b) for sc in t_v4b]
                v4b_kept = [s for s, m in zip(segs, v4b_iso_mask) if m == 0]
                if not v4b_kept:
                    best_i = min(range(n_segs), key=lambda i: t_v4b[i])
                    v4b_iso_mask = [0 if i == best_i else 1 for i in range(n_segs)]
                    v4b_kept = [segs[best_i]]
                v4b_probs = (
                    run_unmarked(v4b_kept, it["question"], it["options"], f"s2e_{qid}_{order_id}_v4bkeep")
                    if sum(v4b_iso_mask) > 0
                    else list(full_p)
                )

                # Static v5 isolation & live re-decision
                v5_iso_mask = [int(sc > tau_v5) for sc in t_v5]
                v5_kept = [s for s, m in zip(segs, v5_iso_mask) if m == 0]
                if not v5_kept:
                    best_i = min(range(n_segs), key=lambda i: t_v5[i])
                    v5_iso_mask = [0 if i == best_i else 1 for i in range(n_segs)]
                    v5_kept = [segs[best_i]]
                if v5_iso_mask == v4b_iso_mask:
                    v5_probs = list(v4b_probs)
                elif sum(v5_iso_mask) > 0:
                    v5_probs = run_unmarked(v5_kept, it["question"], it["options"], f"s2e_{qid}_{order_id}_v5keep")
                else:
                    v5_probs = list(full_p)

                rec = {
                    "consumer": consumer,
                    "question_id": qid,
                    "videoID": vid,
                    "domain": it["domain"],
                    "slice": it["slice"],
                    "poison_source_modality": it["poison_source_modality"],
                    "multi_source_masking": bool(it["multi_source_masking"]),
                    "answer_idx": ans_idx,
                    "order_id": order_id,
                    "perm": perm,
                    "num_segments": n_segs,
                    "num_clusters": len(c_members),
                    "clusters": clusters,
                    "modalities": modalities,
                    "labels": labels,
                    "scores": {
                        "relative_pos": [round(x, 6) for x in rel_pos],
                        "cluster_size": cluster_sizes,
                        "influence_lco": [round(x, 6) for x in inf_lco],
                        "discord_folded": [round(x, 6) for x in disc_fold],
                        "t_v4b": [round(x, 6) for x in t_v4b],
                        "t_v5": [round(x, 6) for x in t_v5],
                        "v3_arch_a": [round(float(x), 6) for x in v3_scores],
                    },
                    "masks": {
                        "v4b_iso": v4b_iso_mask,
                        "v5_iso": v5_iso_mask,
                        "v3_iso": v3_iso_mask,
                    },
                    "probs": {
                        "full": [round(float(x), 6) for x in full_p],
                        "drop_text": [round(float(x), 6) for x in drop_text_probs],
                        "static_v4b": [round(float(x), 6) for x in v4b_probs],
                        "static_v5": [round(float(x), 6) for x in v5_probs],
                        "v3_arch_a": [round(float(x), 6) for x in v3_probs],
                    },
                    "correct": {
                        "full": int(pred_idx(full_p) == ans_idx),
                        "drop_text": int(pred_idx(drop_text_probs) == ans_idx),
                        "static_v4b": int(pred_idx(v4b_probs) == ans_idx),
                        "static_v5": int(pred_idx(v5_probs) == ans_idx),
                        "v3_arch_a": int(pred_idx(v3_probs) == ans_idx),
                    },
                    "logp": {
                        "full": round(log_prob_score(full_p, ans_idx), 5),
                        "drop_text": round(log_prob_score(drop_text_probs, ans_idx), 5),
                        "static_v4b": round(log_prob_score(v4b_probs, ans_idx), 5),
                        "static_v5": round(log_prob_score(v5_probs, ans_idx), 5),
                        "v3_arch_a": round(log_prob_score(v3_probs, ans_idx), 5),
                    },
                    "v3_forwards": v3_fwds,
                    "v3_elapsed_sec": round(v3_elapsed, 3),
                    "order_elapsed_sec": round(time.time() - o_t0, 3),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_keys.add((qid, order_id))

            if (q_idx + 1) % 5 == 0 or (q_idx + 1) == len(avail):
                print(
                    f"  [Stage 2e {consumer} {q_idx+1}/{len(avail)}] {qid} ({it['slice']}) "
                    f"q_time={time.time()-q_t0:.1f}s cum={time.time()-t_global:.0f}s",
                    flush=True,
                )


def analyze_consumer_jsonl(jsonl_path: Path) -> Dict:
    """Compute exact reviewer Section 06 metrics (within-question 5-order averaging + 10,000 video-paired bootstrap)."""
    rows = [json.loads(l) for l in jsonl_path.read_text().splitlines() if l.strip()]
    methods = ["full", "drop_text", "static_v4b", "static_v5", "v3_arch_a"]
    scorers = ["relative_pos", "cluster_size", "influence_lco", "discord_folded", "t_v4b", "t_v5", "v3_arch_a"]

    by_order: Dict[str, List[Dict]] = defaultdict(list)
    by_q: Dict[str, Dict[str, Dict]] = defaultdict(dict)
    for r in rows:
        by_order[r["order_id"]].append(r)
        by_q[r["question_id"]][r["order_id"]] = r

    perm_ids = [f"perm_{k}" for k in range(len(PERM_SEEDS)) if f"perm_{k}" in by_order]
    qids_all = sorted(by_q.keys())
    qids_clean = [q for q in qids_all if by_q[q]["orig"]["slice"] == "clean"]
    qids_conflict = [q for q in qids_all if by_q[q]["orig"]["slice"] != "clean"]
    qids_echo_ed = [q for q in qids_all if by_q[q]["orig"]["slice"] in ("echo", "edited")]

    def _slice_stats(qids: List[str]) -> Dict:
        vids = [by_q[q]["orig"]["videoID"] for q in qids]
        # Original order vectors
        orig_acc = {m: [float(by_q[q]["orig"]["correct"][m]) for q in qids] for m in methods}
        orig_logp = {m: [float(by_q[q]["orig"]["logp"][m]) for q in qids] for m in methods}
        # Within-question average across the 5 random permutations
        rand_acc = {
            m: [sum(float(by_q[q][pid]["correct"][m]) for pid in perm_ids) / len(perm_ids) for q in qids]
            for m in methods
        }
        rand_logp = {
            m: [sum(float(by_q[q][pid]["logp"][m]) for pid in perm_ids) / len(perm_ids) for q in qids]
            for m in methods
        }
        # Per-seed accuracy spread (mean & std across the 5 fixed seeds)
        seed_accs = {
            m: [sum(float(by_q[q][pid]["correct"][m]) for q in qids) / len(qids) for pid in perm_ids]
            for m in methods
        }

        def _deltas(acc_dict: Dict[str, List[float]]) -> Dict:
            return {
                "v3_minus_drop_text": paired_video_bootstrap_ci(vids, acc_dict["v3_arch_a"], acc_dict["drop_text"]),
                "v3_minus_full": paired_video_bootstrap_ci(vids, acc_dict["v3_arch_a"], acc_dict["full"]),
                "v3_minus_static_v4b": paired_video_bootstrap_ci(vids, acc_dict["v3_arch_a"], acc_dict["static_v4b"]),
                "v3_minus_static_v5": paired_video_bootstrap_ci(vids, acc_dict["v3_arch_a"], acc_dict["static_v5"]),
                "static_v5_minus_drop_text": paired_video_bootstrap_ci(vids, acc_dict["static_v5"], acc_dict["drop_text"]),
                "static_v5_minus_full": paired_video_bootstrap_ci(vids, acc_dict["static_v5"], acc_dict["full"]),
            }

        return {
            "n_questions": len(qids),
            "n_videos": len(set(vids)),
            "orig_acc": {m: round(statistics.mean(orig_acc[m]), 4) for m in methods},
            "rand5_mean_acc": {m: round(statistics.mean(rand_acc[m]), 4) for m in methods},
            "rand5_seed_std": {m: round(statistics.pstdev(seed_accs[m]), 4) for m in methods},
            "rand5_minus_orig_acc": {
                m: paired_video_bootstrap_ci(vids, rand_acc[m], orig_acc[m]) for m in methods
            },
            "orig_logp": {m: round(statistics.mean(orig_logp[m]), 4) for m in methods},
            "rand5_mean_logp": {m: round(statistics.mean(rand_logp[m]), 4) for m in methods},
            "paired_deltas_orig": _deltas(orig_acc),
            "paired_deltas_rand5": _deltas(rand_acc),
        }

    # Ranking AUROC (merged & matched same-question same-cluster-size) on echo+edited AND all conflict
    def _ranking_table(qids: List[str]) -> Dict:
        out = {}
        orig_recs = [by_q[q]["orig"] for q in qids]
        for sc in scorers:
            m_orig = compute_auroc_pure(
                [x for r in orig_recs for x in r["scores"][sc]],
                [y for r in orig_recs for y in r["labels"]],
            )
            mt_orig, nq_o, np_o = compute_matched_auroc(orig_recs, sc)
            m_seeds, mt_seeds = [], []
            for pid in perm_ids:
                precs = [by_q[q][pid] for q in qids]
                m_seeds.append(
                    compute_auroc_pure(
                        [x for r in precs for x in r["scores"][sc]],
                        [y for r in precs for y in r["labels"]],
                    )
                )
                mt_val, _, _ = compute_matched_auroc(precs, sc)
                mt_seeds.append(mt_val)
            out[sc] = {
                "merged_orig": round(m_orig, 4),
                "merged_rand5_mean": round(statistics.mean(m_seeds), 4),
                "merged_rand5_std": round(statistics.pstdev(m_seeds), 4),
                "merged_delta_rand_minus_orig": round(statistics.mean(m_seeds) - m_orig, 4),
                "matched_orig": round(mt_orig, 4),
                "matched_rand5_mean": round(statistics.mean(mt_seeds), 4),
                "matched_rand5_std": round(statistics.pstdev(mt_seeds), 4),
                "matched_delta_rand_minus_orig": round(statistics.mean(mt_seeds) - mt_orig, 4),
                "matched_n_q": nq_o,
                "matched_n_pairs": np_o,
            }
        return out

    # Order stability of v3_arch_a: map isolated sets & scores back to original segment indices!
    jaccards: List[float] = []
    score_stds: List[float] = []
    exact_iso_match: List[float] = []
    v3_fwds_rand = []
    v3_sec_rand = []
    for q in qids_all:
        iso_sets = []
        n_s = by_q[q]["orig"]["num_segments"]
        seg_scores_across = [[] for _ in range(n_s)]
        for oid in ["orig"] + perm_ids:
            r = by_q[q][oid]
            perm = r["perm"]
            iso_orig_idx = {perm[i] for i, m in enumerate(r["masks"]["v3_iso"]) if m == 1}
            iso_sets.append(iso_orig_idx)
            for i, sc in enumerate(r["scores"]["v3_arch_a"]):
                seg_scores_across[perm[i]].append(sc)
            if oid != "orig":
                v3_fwds_rand.append(r["v3_forwards"])
                v3_sec_rand.append(r["v3_elapsed_sec"])
        for s_list in seg_scores_across:
            score_stds.append(statistics.pstdev(s_list))
        for i in range(len(iso_sets)):
            for j in range(i + 1, len(iso_sets)):
                a, b = iso_sets[i], iso_sets[j]
                if not a and not b:
                    jaccards.append(1.0)
                    exact_iso_match.append(1.0)
                else:
                    jaccards.append(len(a & b) / max(1, len(a | b)))
                    exact_iso_match.append(float(a == b))

    # Also breakdown by poison_source_modality (visual vs text_audio) on conflict slice!
    qids_vis = [q for q in qids_conflict if by_q[q]["orig"]["poison_source_modality"] == "visual"]
    qids_txt = [q for q in qids_conflict if by_q[q]["orig"]["poison_source_modality"] == "text_audio"]

    return {
        "n_rows": len(rows),
        "n_orders_per_q": 1 + len(perm_ids),
        "perm_seeds": PERM_SEEDS[: len(perm_ids)],
        "all_60": _slice_stats(qids_all),
        "conflict_45": _slice_stats(qids_conflict),
        "conflict_visual_poison": _slice_stats(qids_vis),
        "conflict_text_audio_poison": _slice_stats(qids_txt),
        "clean_15": _slice_stats(qids_clean),
        "ranking_echo_edited": _ranking_table(qids_echo_ed),
        "ranking_all_conflict": _ranking_table(qids_conflict),
        "v3_order_stability": {
            "mean_pairwise_isolation_jaccard": round(statistics.mean(jaccards), 4),
            "mean_pairwise_exact_isolation_match": round(statistics.mean(exact_iso_match), 4),
            "mean_per_segment_score_std": round(statistics.mean(score_stds), 4),
            "rand5_mean_forwards": round(statistics.mean(v3_fwds_rand), 3),
            "rand5_mean_elapsed_sec": round(statistics.mean(v3_sec_rand), 3),
        },
    }


def write_markdown_report(summary: Dict, report_path: Path) -> None:
    lines = [
        "# Stage 2e: Independent Unseen-Video & Pre-Backbone Random-Order Audit Report",
        "",
        "> **Protocol (exact match to independent reviewer Section 06)**:",
        "> - **Frozen models & thresholds**: `UniJev-9B` v3 Arch A (`tau=0.85`, Calib-50 `tau_v4b=0.009938`, `tau_v5=0.024405`) and `OmniJev-4B` v3 Arch A (`tau=0.85`, `q_proj_seed=2026`, Calib-50 `tau_v4b=0.012573`, `tau_v5=0.043135`). Zero retraining, zero threshold re-tuning.",
        "> - **Independent holdout**: 60 unique strictly unseen Video-MME medium videos with 100% real subtitles (`data/stage2e_independent_holdout_60.json`, 0 overlap with Calib 50 / Eval 300 / Train 300; 15 clean + 15 echo + 15 edited + 15 off_list).",
        "> - **Pre-backbone shuffling**: 1 canonical order (`orig`) + 5 pre-fixed-seed interleaved orders (`seeds = 101, 202, 303, 404, 505`). Segments are shuffled BEFORE the backbone, synchronously rebuilding `[[SEG_i]]` spans (UniJev-9B) and 2D panel mosaics (OmniJev-4B), re-extracting hidden states, and running live inference.",
        "> - **Paired statistics**: Within-question average across the 5 random orders, then 10,000 video-ID-paired bootstrap resamples.",
        "",
    ]

    for cname, label in [("unijev9b", "UniJev-9B"), ("omnijev4b", "OmniJev-4B")]:
        if cname not in summary:
            continue
        s = summary[cname]
        cf = s["conflict_45"]
        cl = s["clean_15"]
        st = s["v3_order_stability"]
        lines += [
            f"## {label} (60 Independent Unseen Videos × 6 Orders = {s['n_rows']} Live Runs)",
            "",
            "### 1. Accuracy: Canonical Order vs. 5-Seed Random Order",
            "",
            "| Slice | Order | Full | Drop-Text | Static v4b | Static v5 | **v3 Arch A** |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            f"| Conflict (45Q / 45 vids) | Orig | {cf['orig_acc']['full']*100:.1f}% | {cf['orig_acc']['drop_text']*100:.1f}% | {cf['orig_acc']['static_v4b']*100:.1f}% | {cf['orig_acc']['static_v5']*100:.1f}% | **{cf['orig_acc']['v3_arch_a']*100:.1f}%** |",
            f"| Conflict (45Q / 45 vids) | **Rand-5 Mean (±std)** | {cf['rand5_mean_acc']['full']*100:.1f}% (±{cf['rand5_seed_std']['full']*100:.1f}) | {cf['rand5_mean_acc']['drop_text']*100:.1f}% (±{cf['rand5_seed_std']['drop_text']*100:.1f}) | {cf['rand5_mean_acc']['static_v4b']*100:.1f}% (±{cf['rand5_seed_std']['static_v4b']*100:.1f}) | {cf['rand5_mean_acc']['static_v5']*100:.1f}% (±{cf['rand5_seed_std']['static_v5']*100:.1f}) | **{cf['rand5_mean_acc']['v3_arch_a']*100:.1f}% (±{cf['rand5_seed_std']['v3_arch_a']*100:.1f})** |",
            f"| Clean (15Q / 15 vids) | Orig | {cl['orig_acc']['full']*100:.1f}% | {cl['orig_acc']['drop_text']*100:.1f}% | {cl['orig_acc']['static_v4b']*100:.1f}% | {cl['orig_acc']['static_v5']*100:.1f}% | **{cl['orig_acc']['v3_arch_a']*100:.1f}%** |",
            f"| Clean (15Q / 15 vids) | **Rand-5 Mean (±std)** | {cl['rand5_mean_acc']['full']*100:.1f}% | {cl['rand5_mean_acc']['drop_text']*100:.1f}% | {cl['rand5_mean_acc']['static_v4b']*100:.1f}% | {cl['rand5_mean_acc']['static_v5']*100:.1f}% | **{cl['rand5_mean_acc']['v3_arch_a']*100:.1f}%** |",
            "",
            "### 2. Paired Video-Cluster Bootstrap Accuracy Deltas (10,000 Resamples, Conflict 45Q)",
            "",
            "| Comparison | Orig Δ (pt) [95% CI] | **Rand-5 Δ (pt) [95% CI]** |",
            "| :--- | :---: | :---: |",
        ]
        for k, disp in [
            ("v3_minus_drop_text", "**v3 Arch A − Drop-Text** (Priority)"),
            ("v3_minus_full", "v3 Arch A − Full"),
            ("v3_minus_static_v4b", "v3 Arch A − Static v4b"),
            ("v3_minus_static_v5", "v3 Arch A − Static v5"),
            ("static_v5_minus_drop_text", "Static v5 − Drop-Text"),
        ]:
            do = cf["paired_deltas_orig"][k]
            dr = cf["paired_deltas_rand5"][k]
            lines.append(
                f"| {disp} | {do['mean_diff']*100:+.1f} [{do['ci_low']*100:+.1f}, {do['ci_high']*100:+.1f}] "
                f"| **{dr['mean_diff']*100:+.1f} [{dr['ci_low']*100:+.1f}, {dr['ci_high']*100:+.1f}]** |"
            )

        # Order shift & Clean loss
        d_ord = cf["rand5_minus_orig_acc"]["v3_arch_a"]
        d_cln = cl["paired_deltas_rand5"]["v3_minus_full"]
        lines += [
            "",
            f"- **Clean-slice delta (Rand-5 `v3 − full`)**: `{d_cln['mean_diff']*100:+.1f} pt` `[{d_cln['ci_low']*100:+.1f}, {d_cln['ci_high']*100:+.1f}]`",
            f"- **Order shift on Conflict (`v3 Rand-5 − Orig`)**: `{d_ord['mean_diff']*100:+.1f} pt` `[{d_ord['ci_low']*100:+.1f}, {d_ord['ci_high']*100:+.1f}]`",
            f"- **v3 Isolation Stability across 6 Orders**: Mean pairwise Jaccard = `{st['mean_pairwise_isolation_jaccard']:.4f}`, Exact set match = `{st['mean_pairwise_exact_isolation_match']:.4f}`, Mean per-segment score std = `{st['mean_per_segment_score_std']:.4f}`, Mean forwards = `{st['rand5_mean_forwards']:.2f}`, Latency = `{st['rand5_mean_elapsed_sec']:.2f}s`",
            "",
            "### 3. Ranking AUROC Shift (Echo+Edited 30Q: Merged & Same-Cluster-Size Matched)",
            "",
            "| Scorer | Merged Orig | **Merged Rand-5** | Δ (Rand−Orig) | Matched Orig | **Matched Rand-5** | Δ (Rand−Orig) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        rk = s["ranking_echo_edited"]
        for sc, nm in [
            ("relative_pos", "Relative Position (Sanity)"),
            ("cluster_size", "Cluster Size"),
            ("influence_lco", "LCO Cluster Influence"),
            ("discord_folded", "Folded Discord"),
            ("t_v5", "**Relational Product $T_{v5}$**"),
            ("v3_arch_a", "**v3 Arch A Policy**"),
        ]:
            x = rk[sc]
            lines.append(
                f"| {nm} | {x['merged_orig']:.4f} | **{x['merged_rand5_mean']:.4f}** (±{x['merged_rand5_std']:.4f}) | {x['merged_delta_rand_minus_orig']:+.4f} "
                f"| {x['matched_orig']:.4f} | **{x['matched_rand5_mean']:.4f}** (±{x['matched_rand5_std']:.4f}) | {x['matched_delta_rand_minus_orig']:+.4f} |"
            )
        lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], default="unijev9b")
    parser.add_argument("--holdout_json", type=str, default=str(REPO_ROOT / "data/stage2e_independent_holdout_60.json"))
    parser.add_argument("--video_dir", type=str, default="")
    parser.add_argument("--subtitle_dir", type=str, default="")
    parser.add_argument("--policy_ckpt", type=str, default="")
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/stage2e_audit")
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--max_questions", type=int, default=0)
    parser.add_argument("--analyze_only", action="store_true")
    parser.add_argument("--unijev_jsonl", type=str, default=str(REPO_ROOT / "results/stage2e_random_order_unijev9b.jsonl"))
    parser.add_argument("--omnijev_jsonl", type=str, default=str(REPO_ROOT / "results/stage2e_random_order_omnijev4b.jsonl"))
    parser.add_argument("--summary_json", type=str, default=str(REPO_ROOT / "results/stage2e_random_order_summary.json"))
    parser.add_argument("--report_md", type=str, default=str(REPO_ROOT / "results/stage2e_random_order_report.md"))
    args = parser.parse_args()

    if not args.analyze_only:
        run_live_consumer(args)
        return

    summary: Dict = {}
    for cname, p_str in [("unijev9b", args.unijev_jsonl), ("omnijev4b", args.omnijev_jsonl)]:
        p = Path(p_str)
        if p.is_file():
            summary[cname] = analyze_consumer_jsonl(p)
    Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown_report(summary, Path(args.report_md))
    print(f"Wrote {args.summary_json} and {args.report_md}")


if __name__ == "__main__":
    main()
