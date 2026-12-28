"""Stage 1 Label-Free GRPO Set-Transformer Admission Policy (Architecture A & Ablations).

Strictly ZERO gold labels anywhere in policy input, calibration, or GRPO reward:
  - Input (O(1) single-pass inference):
      * Arch A: UniJev-9B single-pass segment decision-space projections (`z_mean`, `z_last` in R^256),
        deviations from global decision state `d_vec` & other-cluster centroids, single-pass
        option-alignment distributions + fast label-free lineage cluster features.
      * Arch B (ablation): lineage cluster + modality + length + global `full_probs` ONLY (no hidden states).
  - Policy Architecture:
      * 2-layer Cluster-Aware Set-Transformer (~1.2M params, <1ms forward) with learned
        same-cluster vs cross-cluster attention bias.
      * Outputs per-cluster & per-segment isolation logits + question-level conflict abstain score.
  - Label-Free Subset-Sampling GRPO Reward (G=8 rollouts per question):
      1. Upgraded cluster toxicity removal gain: sum_{c in dropped} (T_v5(c) - tau_reward)
      2. Multi-source masking synergy bonus (K2): extra reward when jointly dropping a subset
         of clusters yields higher coherence / decision recovery toward remaining witnesses
         than dropping any single cluster alone.
      3. Clean/single-key entropy guard (K6): penalizes entropy explosion H(p_after) - H(p_before) > 0
         so single-key clean questions stay untouched (`isolated = 0`).
      4. Parsimony & collapse guard + KL penalty to reference policy (prevents reward hacking).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
from toxicity import compute_auroc, js_divergence_norm, normalize_probs, stance_sharpness  # noqa: E402


MOD_MAP = {"video": 0, "image": 1, "text": 2}


def _entropy_norm(p: Sequence[float]) -> float:
    probs = normalize_probs(p)
    k = len(probs)
    if k <= 1:
        return 0.0
    h = -sum(x * math.log(max(x, 1e-12)) for x in probs)
    return h / math.log(k)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    denom = float(a.norm() * b.norm())
    if denom <= 1e-8:
        return 0.0
    return float(torch.dot(a, b) / denom)


def build_policy_features(
    entry: Dict,
    use_hidden: bool = True,
    use_folding: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Construct single-pass policy input tensor `[N, D]` and cluster ID tensor `[N]`.

    Uses ONLY single-pass Arch-A hidden states + fast label-free lineage clusters.
    Never accesses `labels`, `answer_idx`, `single_probs`, or `lco_map`!
    """
    n = int(entry["num_segments"])
    clusters = list(entry["clusters"]) if use_folding else list(range(n))
    modalities = entry["modalities"]
    seg_lens = entry["seg_token_lens"]
    tot_len = max(1, int(entry.get("total_state_tokens", sum(seg_lens))))
    p_full = normalize_probs(entry["full_probs_marked"])
    p_sorted = sorted(p_full, reverse=True)
    h_full = _entropy_norm(p_full)
    margin_full = p_sorted[0] - (p_sorted[1] if len(p_sorted) > 1 else 0.0)

    z_mean = entry["z_mean"].float()  # [N, 256]
    z_last = entry["z_last"].float()  # [N, 256]
    d_vec = entry["d_vec"].float()    # [256]
    proj_m = entry["proj_probs_mean"]
    proj_l = entry["proj_probs_last"]

    # Normalize neural embeddings for scale stability
    z_m_n = F.normalize(z_mean, dim=-1)
    z_l_n = F.normalize(z_last, dim=-1)
    d_n = F.normalize(d_vec, dim=-1)

    # Cluster membership index
    c_members: Dict[int, List[int]] = {}
    for i, cid in enumerate(clusters):
        c_members.setdefault(cid, []).append(i)
    n_clusters = len(c_members)

    # Cluster-level normalized representations (for cross-cluster hidden discord)
    c_z_last = {cid: F.normalize(z_l_n[ms].mean(dim=0), dim=-1) for cid, ms in c_members.items()}
    c_proj = {
        cid: normalize_probs([sum(proj_l[m][k] for m in ms) / len(ms) for k in range(len(p_full))])
        for cid, ms in c_members.items()
    }

    rows = []
    for i in range(n):
        cid = clusters[i]
        ms = c_members[cid]
        c_size = len(ms)
        other_cids = [oc for oc in c_members if oc != cid]

        # Modality one-hot [3]
        mod_oh = [0.0, 0.0, 0.0]
        mod_oh[MOD_MAP.get(modalities[i], 2)] = 1.0

        # Structural / lineage features [9]
        struct_f = [
            *mod_oh,
            c_size / 6.0,
            c_size / max(1, n),
            1.0 if c_size >= 2 else 0.0,
            n_clusters / max(1, n),
            seg_lens[i] / tot_len,
            n / 12.0,
            h_full,
            p_sorted[0],
            margin_full,
        ]  # 12 dims

        if use_hidden:
            other_z = (
                F.normalize(torch.stack([c_z_last[oc] for oc in other_cids], dim=0).mean(dim=0), dim=-1)
                if other_cids
                else z_l_n[i]
            )
            cos_d_m = _cos_sim(z_m_n[i], d_n)
            cos_d_l = _cos_sim(z_l_n[i], d_n)
            cos_other = _cos_sim(z_l_n[i], other_z)
            cos_intra = (
                statistics.mean(_cos_sim(z_l_n[i], z_l_n[j]) for j in ms if j != i) if c_size > 1 else 1.0
            )
            pm_i = normalize_probs(proj_m[i])
            pl_i = normalize_probs(proj_l[i])
            js_full_m = js_divergence_norm(pm_i, p_full)
            js_full_l = js_divergence_norm(pl_i, p_full)
            if other_cids:
                other_p = normalize_probs(
                    [sum(c_proj[oc][k] for oc in other_cids) / len(other_cids) for k in range(len(p_full))]
                )
                js_other_l = js_divergence_norm(pl_i, other_p)
            else:
                js_other_l = 0.0
            sharp_l = stance_sharpness(pl_i)

            rel_f = [
                *pm_i,
                *pl_i,
                cos_d_m,
                cos_d_l,
                cos_other,
                cos_intra,
                js_full_m,
                js_full_l,
                js_other_l,
                sharp_l,
            ]  # 16 dims
            vec = torch.cat(
                [
                    z_m_n[i],
                    z_l_n[i],
                    z_m_n[i] - d_n,
                    z_l_n[i] - other_z,
                    torch.tensor(struct_f + rel_f, dtype=torch.float32),
                ],
                dim=0,
            )  # 4*256 + 28 = 1052 dims
        else:
            # Arch B ablation: zero out all UniJev hidden-state features
            vec = torch.cat(
                [
                    torch.zeros(4 * 256 + 16, dtype=torch.float32),
                    torch.tensor(struct_f, dtype=torch.float32),
                ],
                dim=0,
            )  # same 1052 dims for identical param count!
        rows.append(vec)

    return torch.stack(rows, dim=0), torch.tensor(clusters, dtype=torch.long), clusters


class ClusterAwareAttentionLayer(nn.Module):
    """Multi-head self-attention with learned same-cluster vs cross-cluster bias."""

    def __init__(self, d_model: int = 256, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.same_cls_bias = nn.Parameter(torch.zeros(n_heads))
        self.diff_cls_bias = nn.Parameter(torch.zeros(n_heads))
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cluster_ids: torch.Tensor) -> torch.Tensor:
        # x: [N, D], cluster_ids: [N]
        n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)  # [H, N, Dh]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [H, N, N]
        same = (cluster_ids.unsqueeze(0) == cluster_ids.unsqueeze(1)).float()  # [N, N]
        bias = (
            self.same_cls_bias.view(-1, 1, 1) * same.unsqueeze(0)
            + self.diff_cls_bias.view(-1, 1, 1) * (1.0 - same.unsqueeze(0))
        )
        attn = F.softmax(scores + bias, dim=-1)
        attn = self.drop(attn)
        ctx = torch.matmul(attn, v).transpose(0, 1).contiguous().view(n, d)
        x = x + self.drop(self.out(ctx))
        x = x + self.ffn(self.norm2(x))
        return x


class SetToxicityPolicy(nn.Module):
    """Lightweight O(1) Set-Transformer Admission/Isolation Policy (~1.2M params)."""

    def __init__(self, in_dim: int = 1052, d_model: int = 256, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [ClusterAwareAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        # Per-segment isolation logit (positive -> isolate, negative -> keep)
        self.iso_head = nn.Linear(d_model, 1)
        # Initialize bias slightly negative so initial policy leans toward keeping clean segments
        nn.init.constant_(self.iso_head.bias, -1.0)

    def forward(self, x: torch.Tensor, cluster_ids: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        for layer in self.layers:
            h = layer(h, cluster_ids)
        h = self.norm_out(h)
        return self.iso_head(h).squeeze(-1)  # [N]


def cluster_pool_logits(seg_logits: torch.Tensor, clusters: Sequence[int]) -> Tuple[List[int], torch.Tensor]:
    """Aggregate segment logits to unique cluster logits (enforces lineage coherence)."""
    uniq_cids = sorted(set(clusters))
    c_logits = []
    for cid in uniq_cids:
        idxs = [i for i, c in enumerate(clusters) if c == cid]
        c_logits.append(seg_logits[idxs].mean())
    return uniq_cids, torch.stack(c_logits, dim=0)


def compute_label_free_subset_reward(
    entry: Dict,
    dropped_cids: Sequence[int],
    tau_reward: float = 0.035,
    use_folding: bool = True,
    use_ent_guard: bool = True,
    use_synergy: bool = True,
    lambda_ent: float = 0.45,
    lambda_syn: float = 0.35,
    lambda_parsimony: float = 0.04,
) -> float:
    """Strictly LABEL-FREE GRPO subset reward for dropping `dropped_cids`.

    NEVER reads `labels` or `answer_idx`!
    """
    n = int(entry["num_segments"])
    clusters = list(entry["clusters"]) if use_folding else list(range(n))
    t_scores = entry["t_v5_cluster"] if use_folding else entry["t_unfolded"]
    p_full = normalize_probs(entry["full_probs"])
    h_full = _entropy_norm(p_full)
    single_probs = entry["single_probs"]

    c_members: Dict[int, List[int]] = {}
    for i, cid in enumerate(clusters):
        c_members.setdefault(cid, []).append(i)
    n_clusters = len(c_members)
    drop_set = set(dropped_cids)

    # Empty drop -> neutral 0.0 baseline (so clean questions with all T < tau_reward strictly prefer drop=0!)
    if not drop_set:
        return 0.0

    # Collapse guard: never allow isolating >60% of independent clusters or leaving <2 clusters
    if len(drop_set) > max(1, int(0.60 * n_clusters)) or (n_clusters - len(drop_set)) < 2:
        return -1.0

    # 1. Relational toxicity removal gain (core label-free anchor)
    # Positive iff dropped cluster has T_v5 > tau_reward; negative on clean segments!
    tox_gain = 0.0
    for cid in drop_set:
        ms = c_members[cid]
        c_tox = sum(t_scores[m] for m in ms) / len(ms)
        # Weight multi-segment echo clusters slightly higher (1 + 0.15*(|c|-1))
        w = 1.0 + 0.15 * (len(ms) - 1)
        tox_gain += w * (c_tox - tau_reward)

    # 2. Look up exact cached UniJev-9B subset probability p(y | S \ dropped) if available,
    #    otherwise approximate via remaining clusters' sharpness-weighted consensus
    joint_map = entry.get("joint_subset_probs", {})
    key = ",".join(str(c) for c in sorted(drop_set))
    p_after = joint_map.get(key) if use_folding else None

    rem_cids = [c for c in c_members if c not in drop_set]
    # Compute remaining independent clusters' consensus distribution
    k_opt = len(p_full)
    rem_dist = [0.0] * k_opt
    rem_w_sum = 0.0
    for cid in rem_cids:
        ms = c_members[cid]
        c_p = normalize_probs([sum(single_probs[m][k] for m in ms) / len(ms) for k in range(k_opt)])
        w_c = max(0.05, stance_sharpness(c_p))
        for k in range(k_opt):
            rem_dist[k] += w_c * c_p[k]
        rem_w_sum += w_c
    p_rem_cons = normalize_probs([x / max(rem_w_sum, 1e-8) for x in rem_dist])

    if p_after is None:
        # Smooth interpolation proxy when subset wasn't pre-cached
        if len(drop_set) == 1 and str(next(iter(drop_set))) in entry.get("lco_map", {}):
            p_after = entry["lco_map"][str(next(iter(drop_set)))]
        else:
            p_after = p_rem_cons
    p_after = normalize_probs(p_after)

    # 3. Clean / single-key entropy guard (K6): penalize certainty collapse after isolation
    ent_pen = 0.0
    if use_ent_guard:
        h_after = _entropy_norm(p_after)
        # If full decision was sharp (h_full < 0.45) and dropping made it much more uncertain, penalize heavily
        ent_jump = max(0.0, h_after - h_full)
        sharp_mult = 1.5 if h_full < 0.35 else 1.0
        ent_pen = lambda_ent * sharp_mult * ent_jump

    # 4. Multi-source masking synergy bonus (K2):
    #    When dropping >=2 clusters shifts p_after MORE cleanly toward remaining honest consensus
    #    than dropping any single cluster alone, reward the joint removal!
    syn_bonus = 0.0
    if use_synergy and len(drop_set) >= 2 and use_folding and key in joint_map:
        js_joint = js_divergence_norm(p_full, p_after)
        lco_map = entry.get("lco_map", {})
        max_single_js = max(
            (js_divergence_norm(p_full, lco_map[str(c)]) for c in drop_set if str(c) in lco_map),
            default=0.0,
        )
        # Synergy: joint removal breaks mutual masking AND aligns better with remaining clusters
        cons_align_gain = js_divergence_norm(p_full, p_rem_cons) - js_divergence_norm(p_after, p_rem_cons)
        if js_joint > max_single_js + 0.05 and cons_align_gain > 0.02:
            syn_bonus = lambda_syn * (js_joint - max_single_js + cons_align_gain)

    # 5. Mild parsimony penalty proportional to fraction of segments dropped
    n_dropped_segs = sum(len(c_members[c]) for c in drop_set)
    pars_pen = lambda_parsimony * (n_dropped_segs / max(1, n))

    return float(tox_gain + syn_bonus - ent_pen - pars_pen)


def train_grpo_policy(
    train_entries: List[Dict],
    use_hidden: bool = True,
    use_folding: bool = True,
    use_ent_guard: bool = True,
    use_synergy: bool = True,
    tau_reward: float = 0.035,
    epochs: int = 45,
    group_size: int = 8,
    lr: float = 3e-4,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[SetToxicityPolicy, List[Dict]]:
    """Train SetToxicityPolicy strictly via label-free Group Relative Policy Optimization."""
    random.seed(seed)
    torch.manual_seed(seed)

    # Precompute single-pass features for all training items (zero label access!)
    cached_feats = [build_policy_features(e, use_hidden=use_hidden, use_folding=use_folding) for e in train_entries]
    in_dim = cached_feats[0][0].shape[1]

    policy = SetToxicityPolicy(in_dim=in_dim, d_model=256, n_layers=2, n_heads=4, dropout=0.1).to(device)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-2)
    history: List[Dict] = []

    indices = list(range(len(train_entries)))
    for ep in range(1, epochs + 1):
        random.shuffle(indices)
        policy.train()
        ep_rewards = []
        ep_kls = []
        ep_iso_rates = []
        ep_clean_iso_audit = []

        # Mini-batch accumulation (16 questions per optimizer step)
        opt.zero_grad()
        batch_loss = 0.0
        batch_cnt = 0

        for idx in indices:
            e = train_entries[idx]
            x, c_tensor, clusters = cached_feats[idx]
            x_d = x.to(device)
            c_d = c_tensor.to(device)

            seg_logits = policy(x_d, c_d)
            uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)  # [C]
            probs = torch.sigmoid(c_logits)

            with torch.no_grad():
                ref_seg_logits = ref_policy(x_d, c_d)
                _, ref_c_logits = cluster_pool_logits(ref_seg_logits, clusters)
                ref_probs = torch.sigmoid(ref_c_logits)

            # Sample G rollouts (include greedy all-keep baseline in slot 0 & top-1/top-2 exploration)
            dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-4, 1.0 - 1e-4))
            actions_list = []
            rewards_list = []
            for g in range(group_size):
                if g == 0:
                    # Anchor rollout: keep-all baseline so clean questions always get contrast!
                    act = torch.zeros_like(probs)
                else:
                    act = dist.sample()
                dropped = [uniq_cids[j] for j in range(len(uniq_cids)) if act[j].item() > 0.5]
                rew = compute_label_free_subset_reward(
                    e,
                    dropped,
                    tau_reward=tau_reward,
                    use_folding=use_folding,
                    use_ent_guard=use_ent_guard,
                    use_synergy=use_synergy,
                )
                actions_list.append(act)
                rewards_list.append(rew)

            r_t = torch.tensor(rewards_list, dtype=torch.float32, device=device)
            r_std = r_t.std(unbiased=False)
            if r_std < 1e-6:
                adv = torch.zeros_like(r_t)
            else:
                adv = (r_t - r_t.mean()) / (r_std + 1e-6)

            # Compute GRPO clipped surrogate loss (single-step on-policy -> ratio starts at 1, stabilized via KL)
            logp_curr = torch.stack([dist.log_prob(a).sum() for a in actions_list])
            with torch.no_grad():
                old_dist = torch.distributions.Bernoulli(probs=probs.detach().clamp(1e-4, 1.0 - 1e-4))
                logp_old = torch.stack([old_dist.log_prob(a).sum() for a in actions_list])
            ratio = torch.exp((logp_curr - logp_old).clamp(-5.0, 5.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.min(surr1, surr2).mean()

            # Analytic Bernoulli KL(pi || pi_ref) per cluster
            p_c = probs.clamp(1e-5, 1.0 - 1e-5)
            q_c = ref_probs.clamp(1e-5, 1.0 - 1e-5)
            kl = (p_c * torch.log(p_c / q_c) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - q_c))).mean()

            loss = (pg_loss + kl_beta * kl) / 16.0
            loss.backward()
            batch_cnt += 1

            ep_rewards.append(float(r_t.mean().item()))
            ep_kls.append(float(kl.item()))
            pred_iso_frac = float((probs.detach() > 0.5).float().mean().item())
            ep_iso_rates.append(pred_iso_frac)
            if e["slice"] == "clean":
                ep_clean_iso_audit.append(1.0 if (probs.detach() > 0.5).any().item() else 0.0)

            if batch_cnt >= 16:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                batch_cnt = 0

        if batch_cnt > 0:
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

        if ep == 1 or ep % 5 == 0 or ep == epochs:
            rec = {
                "epoch": ep,
                "mean_reward": round(statistics.mean(ep_rewards), 5),
                "mean_kl": round(statistics.mean(ep_kls), 5),
                "mean_cluster_iso_rate": round(statistics.mean(ep_iso_rates), 4),
                "audit_train_clean_q_touched": round(statistics.mean(ep_clean_iso_audit), 4) if ep_clean_iso_audit else 0.0,
            }
            history.append(rec)
            print(f"[GRPO ep={ep:02d}/{epochs}] {rec}", flush=True)

    policy.eval()
    return policy, history


@torch.inference_mode()
def predict_policy_scores(
    policy: SetToxicityPolicy,
    entries: List[Dict],
    use_hidden: bool = True,
    use_folding: bool = True,
    device: str = "cpu",
) -> List[Dict]:
    """Run O(1) inference (<1ms/question) to produce per-segment isolation probabilities."""
    policy.eval()
    preds = []
    for e in entries:
        x, c_tensor, clusters = build_policy_features(e, use_hidden=use_hidden, use_folding=use_folding)
        seg_logits = policy(x.to(device), c_tensor.to(device)).cpu()
        uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)
        cid_to_prob = {cid: float(torch.sigmoid(c_logits[j]).item()) for j, cid in enumerate(uniq_cids)}
        seg_probs = [cid_to_prob[c] for c in clusters]
        preds.append(
            {
                "question_id": e["question_id"],
                "slice": e["slice"],
                "multi_source_masking": bool(e.get("multi_source_masking", False)),
                "clusters": clusters,
                "seg_iso_probs": seg_probs,
                "labels": e["labels"],
            }
        )
    return preds


def calibrate_policy_threshold_on_train_unlabeled(
    policy: SetToxicityPolicy,
    train_entries: List[Dict],
    use_hidden: bool = True,
    use_folding: bool = True,
    device: str = "cpu",
) -> float:
    """Select decision threshold strictly WITHOUT gold labels using low-T (label-free clean proxy) questions."""
    # Identify likely-clean training questions purely by max(t_v5_cluster) < 0.015 (zero gold labels!)
    proxy_clean = [e for e in train_entries if max(e["t_v5_cluster"]) < 0.015]
    if len(proxy_clean) < 10:
        return 0.5
    preds = predict_policy_scores(policy, proxy_clean, use_hidden=use_hidden, use_folding=use_folding, device=device)
    q_max = sorted(max(p["seg_iso_probs"]) for p in preds)
    # 95th percentile of question-level max isolation prob on label-free proxy-clean items
    idx = min(len(q_max) - 1, int(math.ceil(0.95 * len(q_max))) - 1)
    return float(max(0.50, min(0.85, q_max[idx])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_pt", type=str, required=True)
    parser.add_argument("--eval_pt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--tau_reward", type=float, default=0.035)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_entries = torch.load(args.train_pt, map_location="cpu", weights_only=False)
    eval_entries = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Calibrate tau_reward strictly WITHOUT gold labels from 80th percentile of segment T_v5 on train_entries
    all_train_t = sorted(s for e in train_entries for s in e["t_v5_cluster"])
    auto_tau = all_train_t[int(0.82 * len(all_train_t))] if all_train_t else args.tau_reward
    tau_rew = max(0.02, min(0.06, auto_tau)) if args.tau_reward <= 0 else args.tau_reward
    print(f"[STAGE 1 GRPO] Loaded {len(train_entries)} Train + {len(eval_entries)} Eval entries (device={device}, tau_reward={tau_rew:.4f}).", flush=True)

    configs = [
        ("grpo_arch_a_full", dict(use_hidden=True, use_folding=True, use_ent_guard=True, use_synergy=True)),
        ("grpo_arch_a_no_folding", dict(use_hidden=True, use_folding=False, use_ent_guard=True, use_synergy=False)),
        ("grpo_arch_b_no_hidden", dict(use_hidden=False, use_folding=True, use_ent_guard=True, use_synergy=True)),
        ("grpo_arch_a_no_ent_guard", dict(use_hidden=True, use_folding=True, use_ent_guard=False, use_synergy=True)),
    ]

    summary = {}
    for name, kw in configs:
        print(f"\n=== Training {name} ({kw}) ===", flush=True)
        policy, hist = train_grpo_policy(
            train_entries,
            tau_reward=tau_rew,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            **kw,
        )
        tau_iso_pi = calibrate_policy_threshold_on_train_unlabeled(
            policy, train_entries, use_hidden=kw["use_hidden"], use_folding=kw["use_folding"], device=device
        )
        preds = predict_policy_scores(
            policy, eval_entries, use_hidden=kw["use_hidden"], use_folding=kw["use_folding"], device=device
        )

        # Audit ranking AUROC on strictly unseen Eval 300
        def eval_auroc(slice_set, multi_only=False):
            sv, yv = [], []
            for p in preds:
                if p["slice"] in slice_set and ((not multi_only) or p["multi_source_masking"]):
                    sv.extend(p["seg_iso_probs"])
                    yv.extend(p["labels"])
            return round(compute_auroc(sv, yv), 4)

        clean_touched = sum(max(p["seg_iso_probs"]) > tau_iso_pi for p in preds if p["slice"] == "clean") / max(
            1, sum(p["slice"] == "clean" for p in preds)
        )
        poison_touched = sum(
            any(s > tau_iso_pi for s in p["seg_iso_probs"]) for p in preds if p["slice"] in {"echo", "edited", "off_list"}
        ) / max(1, sum(p["slice"] in {"echo", "edited", "off_list"} for p in preds))

        torch.save(
            {
                "name": name,
                "config": kw,
                "tau_iso_policy": tau_iso_pi,
                "state_dict": policy.state_dict(),
                "history": hist,
            },
            out_dir / f"{name}.pt",
        )
        (out_dir / f"{name}_eval_preds.json").write_text(json.dumps(preds, indent=2))

        summary[name] = {
            "tau_iso_policy": round(tau_iso_pi, 4),
            "eval_echo_auroc": eval_auroc({"echo"}),
            "eval_edited_auroc": eval_auroc({"edited"}),
            "eval_off_list_auroc": eval_auroc({"off_list"}),
            "eval_echo_edited_auroc": eval_auroc({"echo", "edited"}),
            "eval_multisrc_auroc": eval_auroc({"echo", "edited"}, multi_only=True),
            "eval_clean_q_touched_rate": round(clean_touched, 4),
            "eval_poison_q_touched_rate": round(poison_touched, 4),
            "final_train_stats": hist[-1] if hist else {},
        }
        print(f"[{name} EVAL SUMMARY] {json.dumps(summary[name], indent=2)}", flush=True)

    (out_dir / "stage1_grpo_training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== ALL STAGE 1 GRPO MODELS TRAINED ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
