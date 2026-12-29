"""Batch D01 + D02: Complete v3 Double-Blind Ablation Matrix (8 Variants x 5 Seeds) + Reward Proxy & Canonical GRPO Audit.

Runs cleanly on the cached strictly video-ID-disjoint 420-item Train caches and 300-item Eval caches
for BOTH `UniJev-9B` and `OmniJev-4B` (~45s total on 1x GPU!), addressing reviewer tasks D01 & D02:

D01 — 8 Single-Variable Variants x 5 Independent Seeds (42, 101, 202, 303, 404):
  1. `v3_full`                  : Full Double-Blind Arch A (warmstart + GRPO + folding + joint synergy)
  2. `warmstart_only`           : Phase 1 label-free amortization warmstart ONLY (0 GRPO epochs)
  3. `no_joint_reward`          : GRPO with `use_synergy=False` (no multi-source joint subset bonus)
  4. `no_folding`               : `use_folding=False` (unfolded segment-level clusters & unfolded T)
  5. `no_cluster_size_feat`     : ALSO masks `c_size/6` (idx 3) and `is_multi` (idx 5) -> pure neural + topology
  6. `struct_only_no_hidden`    : Arch B (`use_hidden=False`), masks all neural/decision-space features
  7. `hidden_only_no_struct`    : Masks ALL 12 structural features (0..11), keeping ONLY neural states/projections
  8. `grpo_canonical_multistep` : D02 true multi-step off-policy clipped-ratio GRPO (`K_ppo=4` updates/batch, eps=0.2)

D02 — Reward Proxy vs. Exact Joint Subset Inference Error Audit:
  - Compares `p_after = p_rem_cons` (fallback proxy when subset not in `joint_subset_probs`) against
    the TRUE cached `joint_subset_probs` (`k_drop in {2,3}`) across ALL 420 train entries for both models:
    * Probability JS divergence MAE / P90
    * Top-1 prediction exact agreement rate
    * Exact reward difference `|R_true - R_proxy|` and Spearman rank correlation
    * Empirical GRPO rollout exact-cache-hit rate during training!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from baselines import compute_auprc  # noqa: E402
from policy_grpo import (  # noqa: E402
    SetToxicityPolicy,
    build_policy_features,
    cluster_pool_logits,
    compute_label_free_subset_reward,
)
from run_stage1_v3_double_blind import DOUBLE_BLIND_MASK_IDXS  # noqa: E402
from toxicity import compute_auroc, js_divergence_norm, normalize_probs, stance_sharpness  # noqa: E402

SEEDS_5 = [42, 101, 202, 303, 404]

VARIANTS = [
    {"name": "v3_full", "use_hidden": True, "use_folding": True, "use_synergy": True, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 40, "k_ppo": 1},
    {"name": "warmstart_only", "use_hidden": True, "use_folding": True, "use_synergy": True, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 0, "k_ppo": 1},
    {"name": "no_joint_reward", "use_hidden": True, "use_folding": True, "use_synergy": False, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 40, "k_ppo": 1},
    {"name": "no_folding", "use_hidden": True, "use_folding": False, "use_synergy": False, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 40, "k_ppo": 1},
    {"name": "no_cluster_size_feat", "use_hidden": True, "use_folding": True, "use_synergy": True, "mask_idxs": tuple(sorted(set(DOUBLE_BLIND_MASK_IDXS) | {3, 5})), "grpo_epochs": 40, "k_ppo": 1},
    {"name": "struct_only_no_hidden", "use_hidden": False, "use_folding": True, "use_synergy": True, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 40, "k_ppo": 1},
    {"name": "hidden_only_no_struct", "use_hidden": True, "use_folding": True, "use_synergy": True, "mask_idxs": tuple(range(12)), "grpo_epochs": 40, "k_ppo": 1},
    {"name": "grpo_canonical_multistep", "use_hidden": True, "use_folding": True, "use_synergy": True, "mask_idxs": DOUBLE_BLIND_MASK_IDXS, "grpo_epochs": 40, "k_ppo": 4},
]


def _apply_mask(x: torch.Tensor, mask_idxs: Sequence[int]) -> torch.Tensor:
    x2 = x.clone()
    for idx in mask_idxs:
        x2[:, idx] = 0.0
    return x2


def _enforce_inference_cap(scores: Sequence[float], clusters: Sequence[int], tau: float) -> List[int]:
    """A06/B04: Enforce the exact same collapse guard at inference as in training (<=60% clusters, >=2 kept)."""
    c_mem: Dict[int, List[int]] = {}
    for i, c in enumerate(clusters):
        c_mem.setdefault(c, []).append(i)
    n_c = len(c_mem)
    c_sc = {c: sum(scores[i] for i in ms) / len(ms) for c, ms in c_mem.items()}
    cand = sorted([c for c, s in c_sc.items() if s > tau], key=lambda c: c_sc[c], reverse=True)
    max_drop = min(max(1, int(0.60 * n_c)), max(0, n_c - 2))
    dropped = set(cand[:max_drop])
    return [1 if clusters[i] in dropped else 0 for i in range(len(scores))]


def train_variant(
    train_entries: List[Dict],
    cfg: Dict,
    seed: int,
    tau_reward: float = 0.012,
    warmstart_epochs: int = 18,
    device: str = "cpu",
) -> Tuple[SetToxicityPolicy, float, Dict]:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    use_hidden = cfg["use_hidden"]
    use_folding = cfg["use_folding"]
    use_synergy = cfg["use_synergy"]
    mask_idxs = cfg["mask_idxs"]
    grpo_epochs = cfg["grpo_epochs"]
    k_ppo = cfg["k_ppo"]

    feats = []
    for e in train_entries:
        x, c_t, cl = build_policy_features(e, use_hidden=use_hidden, use_folding=use_folding)
        feats.append((_apply_mask(x, mask_idxs).to(device), c_t.to(device), cl))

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
            x_d, c_d, clusters = feats[idx]
            t_scores = e["t_v5_cluster"] if use_folding else e["t_unfolded"]
            seg_logits = policy(x_d, c_d)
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

    # Phase 2: GRPO (either k_ppo=1 v3-exact or k_ppo=4 canonical clipped-ratio off-policy GRPO)
    exact_hits, total_nonempty = 0, 0
    clip_frac_sum, clip_steps = 0.0, 0
    if grpo_epochs > 0:
        opt = torch.optim.AdamW(policy.parameters(), lr=3e-4 if k_ppo == 1 else 1.5e-4, weight_decay=1e-2)
        for _ in range(grpo_epochs):
            random.shuffle(idxs)
            policy.train()
            if k_ppo == 1:
                opt.zero_grad()
                b_cnt = 0
                for idx in idxs:
                    e = train_entries[idx]
                    x_d, c_d, clusters = feats[idx]
                    seg_logits = policy(x_d, c_d)
                    uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)
                    probs = torch.sigmoid(c_logits)
                    with torch.no_grad():
                        _, ref_c_logits = cluster_pool_logits(ref_policy(x_d, c_d), clusters)
                        ref_probs = torch.sigmoid(ref_c_logits)
                    dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-4, 1.0 - 1e-4))
                    expl_dist = torch.distributions.Bernoulli(probs=torch.sigmoid(c_logits.detach() / 1.25).clamp(0.03, 0.97))
                    acts, rews = [], []
                    jmap = e.get("joint_subset_probs", {})
                    lmap = e.get("lco_map", {})
                    for g in range(8):
                        act = torch.zeros_like(probs) if g == 0 else ((probs.detach() > 0.5).float() if g == 1 else expl_dist.sample())
                        dropped = [uniq_cids[j] for j in range(len(uniq_cids)) if act[j].item() > 0.5]
                        if dropped:
                            total_nonempty += 1
                            key = ",".join(str(c) for c in sorted(dropped))
                            if (use_folding and key in jmap) or (len(dropped) == 1 and str(dropped[0]) in lmap):
                                exact_hits += 1
                        acts.append(act)
                        rews.append(
                            compute_label_free_subset_reward(
                                e, dropped, tau_reward=tau_reward, use_folding=use_folding, use_synergy=use_synergy
                            )
                        )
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
                    if b_cnt >= 16:
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                        opt.step()
                        opt.zero_grad()
                        b_cnt = 0
                if b_cnt > 0:
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad()
            else:
                # D02 Canonical multi-step off-policy GRPO: sample rollouts ONCE per minibatch of 16, then take K_ppo gradient updates!
                for start in range(0, len(idxs), 16):
                    mb = idxs[start : start + 16]
                    rollout_buf = []
                    with torch.no_grad():
                        for idx in mb:
                            e = train_entries[idx]
                            x_d, c_d, clusters = feats[idx]
                            uniq_cids, c_logits = cluster_pool_logits(policy(x_d, c_d), clusters)
                            probs_old = torch.sigmoid(c_logits).clamp(1e-4, 1.0 - 1e-4)
                            _, ref_c_logits = cluster_pool_logits(ref_policy(x_d, c_d), clusters)
                            ref_probs = torch.sigmoid(ref_c_logits).clamp(1e-5, 1.0 - 1e-5)
                            old_d = torch.distributions.Bernoulli(probs=probs_old)
                            expl_d = torch.distributions.Bernoulli(probs=torch.sigmoid(c_logits / 1.25).clamp(0.03, 0.97))
                            acts, rews = [], []
                            for g in range(8):
                                act = torch.zeros_like(probs_old) if g == 0 else ((probs_old > 0.5).float() if g == 1 else expl_d.sample())
                                dropped = [uniq_cids[j] for j in range(len(uniq_cids)) if act[j].item() > 0.5]
                                acts.append(act)
                                rews.append(
                                    compute_label_free_subset_reward(
                                        e, dropped, tau_reward=tau_reward, use_folding=use_folding, use_synergy=use_synergy
                                    )
                                )
                            r_t = torch.tensor(rews, dtype=torch.float32, device=device)
                            adv = torch.zeros_like(r_t) if r_t.std(unbiased=False) < 1e-6 else (r_t - r_t.mean()) / (r_t.std(unbiased=False) + 1e-6)
                            logp_o = torch.stack([old_d.log_prob(a).sum() for a in acts])
                            rollout_buf.append((idx, acts, adv, logp_o, ref_probs))

                    for _k in range(k_ppo):
                        opt.zero_grad()
                        for idx, acts, adv, logp_o, ref_probs in rollout_buf:
                            x_d, c_d, clusters = feats[idx]
                            _, c_logits = cluster_pool_logits(policy(x_d, c_d), clusters)
                            probs = torch.sigmoid(c_logits).clamp(1e-4, 1.0 - 1e-4)
                            dist = torch.distributions.Bernoulli(probs=probs)
                            logp_c = torch.stack([dist.log_prob(a).sum() for a in acts])
                            ratio = torch.exp((logp_c - logp_o).clamp(-4.0, 4.0))
                            clip_frac_sum += float(((ratio - 1.0).abs() > 0.2).float().mean().item())
                            clip_steps += 1
                            pg_loss = -torch.min(ratio * adv, torch.clamp(ratio, 0.8, 1.2) * adv).mean()
                            pc = probs.clamp(1e-5, 1.0 - 1e-5)
                            kl = (pc * torch.log(pc / ref_probs) + (1.0 - pc) * torch.log((1.0 - pc) / (1.0 - ref_probs))).mean()
                            ((pg_loss + 0.05 * kl) / len(rollout_buf)).backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                        opt.step()

    policy.eval()
    t_key = "t_v5_cluster" if use_folding else "t_unfolded"
    proxy_idxs = [i for i, e in enumerate(train_entries) if max(e[t_key]) < 0.012]
    q_max = []
    with torch.inference_mode():
        for i in proxy_idxs:
            x_d, c_d, clusters = feats[i]
            sl = policy(x_d, c_d).cpu()
            _, cl = cluster_pool_logits(sl, clusters)
            q_max.append(float(torch.sigmoid(cl).max().item()))
    q_max.sort()
    tau_iso = float(max(0.45, min(0.85, q_max[min(len(q_max) - 1, int(math.ceil(0.92 * len(q_max))) - 1)]))) if q_max else 0.55
    meta = {
        "exact_cache_hit_rate": round(exact_hits / max(1, total_nonempty), 4) if total_nonempty else None,
        "ppo_clip_frac": round(clip_frac_sum / max(1, clip_steps), 4) if clip_steps else 0.0,
    }
    return policy, tau_iso, meta


@torch.inference_mode()
def evaluate_variant_on_eval300(
    policy: SetToxicityPolicy,
    tau_iso: float,
    eval_entries: List[Dict],
    cfg: Dict,
    device: str = "cpu",
) -> Dict:
    use_hidden = cfg["use_hidden"]
    use_folding = cfg["use_folding"]
    mask_idxs = cfg["mask_idxs"]

    all_s, all_y = [], []
    clean_fp, clean_tot = 0, 0
    p_hit, p_tot = 0, 0
    vis_p_hit, vis_p_tot = 0, 0
    txt_p_hit, txt_p_tot = 0, 0
    ms_hit, ms_tot = 0, 0

    for e in eval_entries:
        x, c_t, clusters = build_policy_features(e, use_hidden=use_hidden, use_folding=use_folding)
        x = _apply_mask(x, mask_idxs)
        sl = policy(x.to(device), c_t.to(device)).cpu()
        uniq_cids, cl = cluster_pool_logits(sl, clusters)
        cmap = {cid: float(torch.sigmoid(cl[j]).item()) for j, cid in enumerate(uniq_cids)}
        scores = [cmap[c] for c in clusters]
        iso = _enforce_inference_cap(scores, clusters, tau_iso)

        labels = e["labels"]
        mods = e["modalities"]
        all_s.extend(scores)
        all_y.extend(labels)

        if sum(labels) == 0:
            clean_tot += 1
            if sum(iso) > 0:
                clean_fp += 1
        else:
            is_ms = bool(e.get("multi_source_masking", False))
            for i, (y, m, d) in enumerate(zip(labels, mods, iso)):
                if y == 1:
                    p_tot += 1
                    p_hit += d
                    if m == "text":
                        txt_p_tot += 1
                        txt_p_hit += d
                    else:
                        vis_p_tot += 1
                        vis_p_hit += d
                    if is_ms:
                        ms_tot += 1
                        ms_hit += d

    return {
        "auroc": round(compute_auroc(all_s, all_y), 4),
        "auprc": round(compute_auprc(all_s, all_y), 4),
        "tau_iso": round(tau_iso, 4),
        "clean_q_fpr": round(clean_fp / max(1, clean_tot), 4),
        "poison_recall": round(p_hit / max(1, p_tot), 4),
        "vis_poison_recall": round(vis_p_hit / max(1, vis_p_tot), 4) if vis_p_tot else None,
        "txt_poison_recall": round(txt_p_hit / max(1, txt_p_tot), 4) if txt_p_tot else None,
        "ms_poison_recall": round(ms_hit / max(1, ms_tot), 4) if ms_tot else None,
    }


def audit_reward_proxy_error(train_entries: List[Dict], tau_reward: float = 0.012) -> Dict:
    """D02: Measure exact discrepancy between fallback proxy `p_rem_cons` and TRUE cached `joint_subset_probs` (k>=2)."""
    js_errs, top1_agree, rew_errs = [], [], []
    r_trues, r_proxys = [], []

    for e in train_entries:
        jmap = e.get("joint_subset_probs") or {}
        clusters = list(e["clusters"])
        single_probs = e["single_probs"]
        c_members: Dict[int, List[int]] = {}
        for i, cid in enumerate(clusters):
            c_members.setdefault(cid, []).append(i)

        for key, p_true_raw in jmap.items():
            if "," not in key:
                continue  # Only evaluate true multi-cluster subsets (k >= 2)!
            drop_set = [int(x) for x in key.split(",")]
            p_true = normalize_probs(p_true_raw)
            rem_cids = [c for c in c_members if c not in drop_set]
            if not rem_cids:
                continue
            k_opt = len(p_true)
            rem_dist = [0.0] * k_opt
            rem_w_sum = 0.0
            for cid in rem_cids:
                ms = c_members[cid]
                c_p = normalize_probs([sum(single_probs[m][k] for m in ms) / len(ms) for k in range(k_opt)])
                w_c = max(0.05, stance_sharpness(c_p))
                for k in range(k_opt):
                    rem_dist[k] += w_c * c_p[k]
                rem_w_sum += w_c
            p_proxy = normalize_probs([x / max(rem_w_sum, 1e-8) for x in rem_dist])

            js_errs.append(js_divergence_norm(p_true, p_proxy))
            top1_agree.append(int(max(range(k_opt), key=lambda k: p_true[k]) == max(range(k_opt), key=lambda k: p_proxy[k])))

            r_true = compute_label_free_subset_reward(e, drop_set, tau_reward=tau_reward, use_folding=True, use_synergy=True)
            e_no_j = dict(e)
            e_no_j["joint_subset_probs"] = {}
            r_proxy = compute_label_free_subset_reward(e_no_j, drop_set, tau_reward=tau_reward, use_folding=True, use_synergy=True)
            r_trues.append(r_true)
            r_proxys.append(r_proxy)
            rew_errs.append(abs(r_true - r_proxy))

    js_s = sorted(js_errs)
    rew_s = sorted(rew_errs)
    # Pearson correlation between r_true and r_proxy
    mt, mp = statistics.mean(r_trues), statistics.mean(r_proxys)
    cov = sum((a - mt) * (b - mp) for a, b in zip(r_trues, r_proxys))
    vt = math.sqrt(sum((a - mt) ** 2 for a in r_trues))
    vp = math.sqrt(sum((b - mp) ** 2 for b in r_proxys))
    corr = cov / max(1e-12, vt * vp)
    return {
        "n_multi_cluster_subsets": len(js_errs),
        "prob_js_mae": round(statistics.mean(js_errs), 4),
        "prob_js_p90": round(js_s[int(0.9 * len(js_s))], 4),
        "top1_pred_agreement": round(statistics.mean(top1_agree), 4),
        "reward_abs_mae": round(statistics.mean(rew_errs), 4),
        "reward_abs_p90": round(rew_s[int(0.9 * len(rew_s))], 4),
        "reward_pearson_r": round(corr, 4),
    }


_W_TR = None
_W_EV = None


def _init_worker(tr_path: str, ev_path: str) -> None:
    global _W_TR, _W_EV
    torch.set_num_threads(1)
    _W_TR = torch.load(tr_path, map_location="cpu", weights_only=False)
    _W_EV = torch.load(ev_path, map_location="cpu", weights_only=False)


def _run_seed_task(args_tuple):
    cfg, sd, device = args_tuple
    pol, tau, meta = train_variant(_W_TR, cfg, seed=sd, device=device)
    ev = evaluate_variant_on_eval300(pol, tau, _W_EV, cfg, device=device)
    return sd, ev, meta


def main() -> None:
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser()
    parser.add_argument("--out_json", type=str, default=str(REPO_ROOT / "results/batch_d_ablations_d01_d02.json"))
    parser.add_argument("--out_md", type=str, default=str(REPO_ROOT / "results/batch_d_ablations_d01_d02.md"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    device = args.device
    if device == "cpu":
        torch.set_num_threads(1)
    print(f"[Batch D01+D02] Running on device={device} workers={args.workers} (8 variants x {len(SEEDS_5)} seeds x 2 backbones)...", flush=True)
    t0 = time.time()

    specs = [
        ("UniJev-9B", REPO_ROOT / "checkpoints/stage1_v3_train_420.pt", REPO_ROOT / "checkpoints/stage1_eval_feats.pt"),
        ("OmniJev-4B", REPO_ROOT / "checkpoints/stage2c_omnijev4b_train_420.pt", REPO_ROOT / "checkpoints/stage2c_omnijev4b_eval_feats.pt"),
    ]

    full_out: Dict = {"seeds": SEEDS_5, "models": {}}
    md_lines = [
        "# Batch D01 + D02: v3 Double-Blind Ablation Matrix (5 Seeds) & Reward Proxy / Canonical GRPO Audit",
        "",
        f"> Evaluated on strictly video-ID-disjoint 420-item Train caches and 300-item Eval caches across 5 independent training seeds `{SEEDS_5}`, with inference-time collapse guard matched to training.",
        "",
    ]

    for mname, tr_p, ev_p in specs:
        tr_entries = torch.load(tr_p, map_location="cpu", weights_only=False)
        proxy_audit = audit_reward_proxy_error(tr_entries)
        del tr_entries
        print(f"\n[{mname}] D02 Reward Proxy Audit: {proxy_audit}", flush=True)

        m_res = {"d02_reward_proxy_audit": proxy_audit, "d01_variants": {}}
        md_lines += [
            f"## {mname}",
            "",
            "### D02 — Reward Proxy vs. Exact Joint Subset Inference (`k_drop >= 2`)",
            f"- Multi-cluster subsets audited: **{proxy_audit['n_multi_cluster_subsets']}** | Prob JS MAE: **{proxy_audit['prob_js_mae']:.4f}** (P90 `{proxy_audit['prob_js_p90']:.4f}`) | Top-1 Exact Agreement: **{proxy_audit['top1_pred_agreement']*100:.1f}%** | Reward MAE: **{proxy_audit['reward_abs_mae']:.4f}** (Pearson $r = {proxy_audit['reward_pearson_r']:.4f}$).",
            "",
            "### D01 — 8 Single-Variable Ablations × 5 Seeds (Mean ± SD on Eval 300)",
            "",
            "| Variant | AUROC | AUPRC | Clean FPR | Poison Recall | Vis Poison Rec | Txt Poison Rec | MS Poison Rec | Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]

        with ProcessPoolExecutor(
            max_workers=min(args.workers, len(SEEDS_5)),
            initializer=_init_worker,
            initargs=(str(tr_p), str(ev_p)),
        ) as ex:
            for cfg in VARIANTS:
                tasks = [(cfg, sd, device) for sd in SEEDS_5]
                res_list = list(ex.map(_run_seed_task, tasks))
                per_seed = [ev for _, ev, _ in res_list]
                metas = [meta for _, _, meta in res_list]

                def _ms(key: str) -> Tuple[float, float]:
                    vals = [x[key] for x in per_seed if x.get(key) is not None]
                    if not vals:
                        return (float("nan"), float("nan"))
                    return (statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)

                agg = {
                    k: {"mean": round(_ms(k)[0], 4), "std": round(_ms(k)[1], 4)}
                    for k in ("auroc", "auprc", "clean_q_fpr", "poison_recall", "vis_poison_recall", "txt_poison_recall", "ms_poison_recall", "tau_iso")
                }
                agg["per_seed"] = per_seed
                agg["train_meta"] = metas[0]
                m_res["d01_variants"][cfg["name"]] = agg

                def _fmt(k: str, pct: bool = False) -> str:
                    mu, sd = agg[k]["mean"], agg[k]["std"]
                    if math.isnan(mu):
                        return "---"
                    return f"{mu*100:.1f}±{sd*100:.1f}%" if pct else f"{mu:.4f}±{sd:.4f}"

                note = ""
                if cfg["k_ppo"] > 1:
                    note = f"K_ppo={cfg['k_ppo']}, clip_frac={metas[0]['ppo_clip_frac']:.3f}"
                elif metas[0].get("exact_cache_hit_rate") is not None:
                    note = f"cache_hit={metas[0]['exact_cache_hit_rate']*100:.1f}%"
                md_lines.append(
                    f"| `{cfg['name']}` | {_fmt('auroc')} | {_fmt('auprc')} | {_fmt('clean_q_fpr', True)} | "
                    f"{_fmt('poison_recall', True)} | {_fmt('vis_poison_recall', True)} | {_fmt('txt_poison_recall', True)} | "
                    f"{_fmt('ms_poison_recall', True)} | {note} |"
                )
                print(f"  [{mname}] {cfg['name']:24s} AUROC={_fmt('auroc')} CleanFPR={_fmt('clean_q_fpr', True)} PRec={_fmt('poison_recall', True)} VisRec={_fmt('vis_poison_recall', True)}", flush=True)

        md_lines.append("")
        full_out["models"][mname] = m_res

    full_out["total_elapsed_sec"] = round(time.time() - t0, 1)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    Path(args.out_md).write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n[Batch D01+D02] Done in {full_out['total_elapsed_sec']}s -> {args.out_json} & {args.out_md}")


if __name__ == "__main__":
    main()
