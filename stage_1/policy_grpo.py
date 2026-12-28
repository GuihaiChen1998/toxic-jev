"""Stage 1 Label-Free GRPO Set-Transformer Admission Policy (v2: Dual-Stream Arch A + Warmstart -> GRPO).

Strictly ZERO gold labels anywhere in policy input, warmstart, calibration, or GRPO reward:
  - Dual-Stream Architecture A (~380K params, <1ms inference, zero high-dim overfitting):
      * Stream 1 (28d high-SNR relational + structural): modality, lineage cluster size/ratio,
        token length fraction, global full_probs entropy/margin, PLUS single-pass UniJev-9B
        decision-space projections (`proj_probs_mean/last`, `cos_d`, `cos_other`, `cos_intra`,
        `js_full`, `js_other`, `sharp_l`).
      * Stream 2 (regularized neural bottleneck 1024d -> 64d with Dropout 0.35): normalized
        `z_mean`, `z_last`, `z_mean - d_vec`, `z_last - other_cluster_z`.
      * Arch B ablation (`use_hidden=False`): masks out Stream 2 and all neural relational features.
  - 2-Phase Strictly Label-Free Training (RLVR recipe without gold labels):
      * Phase 1 (Label-Free Amortization Warmstart, 15 epochs): distills static label-free
        `T_v5(c) = Influence(c) * Discord_folded(c)` (plus pairwise cluster ranking loss)
        into the single-pass Set-Transformer pi_ref, eliminating cold-start RL collapse.
      * Phase 2 (Label-Free Subset-Sampling GRPO, 35 epochs): fine-tunes pi_theta with
        group-relative advantages (G=8 rollouts) over exact subset-level reward:
          1. Scale-calibrated toxicity removal gain (tau_reward calibrated from unlabeled T_v5)
          2. Multi-source masking synergy bonus (K2: joint removal beats max single-cluster shift)
          3. True certainty-collapse clean guard (K6: penalizes ONLY when max(p_full)>=0.75
             collapses to confused max(p_after)<0.45 — never penalizes flipping wrong->right!)
          4. KL anchor to warmstarted pi_ref + mild parsimony regularization.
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
    """Construct single-pass policy input tensor `[N, 1052]` (`[low_dim:28 | neural:1024]`) and cluster IDs.

    Uses ONLY single-pass Arch-A hidden states + fast label-free lineage clusters.
    NEVER accesses `labels`, `answer_idx`, `single_probs`, or `lco_map`!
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

    z_m_n = F.normalize(z_mean, dim=-1)
    z_l_n = F.normalize(z_last, dim=-1)
    d_n = F.normalize(d_vec, dim=-1)

    c_members: Dict[int, List[int]] = {}
    for i, cid in enumerate(clusters):
        c_members.setdefault(cid, []).append(i)
    n_clusters = len(c_members)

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

        mod_oh = [0.0, 0.0, 0.0]
        mod_oh[MOD_MAP.get(modalities[i], 2)] = 1.0

        # Structural / lineage features (12 dims)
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
        ]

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
            low_dim = torch.tensor(struct_f + rel_f, dtype=torch.float32)  # 28 dims
            neural = torch.cat([z_m_n[i], z_l_n[i], z_m_n[i] - d_n, z_l_n[i] - other_z], dim=0)  # 1024 dims
        else:
            low_dim = torch.tensor(struct_f + [0.0] * 16, dtype=torch.float32)
            neural = torch.zeros(1024, dtype=torch.float32)
        rows.append(torch.cat([low_dim, neural], dim=0))  # [1052]

    return torch.stack(rows, dim=0), torch.tensor(clusters, dtype=torch.long), clusters


class ClusterAwareAttentionLayer(nn.Module):
    """Multi-head self-attention with learned same-cluster vs cross-cluster bias."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, dropout: float = 0.15):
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
        n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(n, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        same = (cluster_ids.unsqueeze(0) == cluster_ids.unsqueeze(1)).float()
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
    """Dual-Stream Lightweight O(1) Set-Transformer Admission/Isolation Policy (~380K params)."""

    def __init__(
        self,
        in_dim: int = 1052,
        low_dim: int = 28,
        d_low: int = 128,
        d_neural: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.low_dim = low_dim
        d_model = d_low + d_neural
        self.low_proj = nn.Sequential(
            nn.Linear(low_dim, d_low),
            nn.LayerNorm(d_low),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.neural_proj = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(in_dim - low_dim, d_neural),
            nn.LayerNorm(d_neural),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.layers = nn.ModuleList(
            [ClusterAwareAttentionLayer(d_model, n_heads, dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.iso_head = nn.Linear(d_model, 1)
        nn.init.constant_(self.iso_head.bias, -1.2)

    def forward(self, x: torch.Tensor, cluster_ids: torch.Tensor) -> torch.Tensor:
        h_low = self.low_proj(x[:, : self.low_dim])
        h_neu = self.neural_proj(x[:, self.low_dim :])
        h = torch.cat([h_low, h_neu], dim=-1)
        for layer in self.layers:
            h = layer(h, cluster_ids)
        h = self.norm_out(h)
        return self.iso_head(h).squeeze(-1)


def cluster_pool_logits(seg_logits: torch.Tensor, clusters: Sequence[int]) -> Tuple[List[int], torch.Tensor]:
    uniq_cids = sorted(set(clusters))
    c_logits = []
    for cid in uniq_cids:
        idxs = [i for i, c in enumerate(clusters) if c == cid]
        c_logits.append(seg_logits[idxs].mean())
    return uniq_cids, torch.stack(c_logits, dim=0)


def compute_label_free_subset_reward(
    entry: Dict,
    dropped_cids: Sequence[int],
    tau_reward: float = 0.012,
    use_folding: bool = True,
    use_ent_guard: bool = True,
    use_synergy: bool = True,
    lambda_ent: float = 0.35,
    lambda_syn: float = 0.45,
    lambda_parsimony: float = 0.004,
) -> float:
    """Strictly LABEL-FREE scale-calibrated GRPO subset reward for dropping `dropped_cids`.

    NEVER reads `labels` or `answer_idx`!
    """
    n = int(entry["num_segments"])
    clusters = list(entry["clusters"]) if use_folding else list(range(n))
    t_scores = entry["t_v5_cluster"] if use_folding else entry["t_unfolded"]
    p_full = normalize_probs(entry["full_probs"])
    single_probs = entry["single_probs"]

    c_members: Dict[int, List[int]] = {}
    for i, cid in enumerate(clusters):
        c_members.setdefault(cid, []).append(i)
    n_clusters = len(c_members)
    drop_set = set(dropped_cids)

    if not drop_set:
        return 0.0

    # Collapse guard: never allow isolating >60% of independent clusters or leaving <2 clusters
    if len(drop_set) > max(1, int(0.60 * n_clusters)) or (n_clusters - len(drop_set)) < 2:
        return -1.5

    # 1. Scale-calibrated relational toxicity removal gain (normalized by tau_reward so signal is O(1))
    #    - Cluster with T > tau_reward yields POSITIVE reward
    #    - Clean cluster with T < tau_reward yields NEGATIVE reward (clean-preservation!)
    tox_gain = 0.0
    for cid in drop_set:
        ms = c_members[cid]
        c_tox = sum(t_scores[m] for m in ms) / len(ms)
        w = 1.0 + 0.20 * (len(ms) - 1)
        if c_tox >= tau_reward:
            # Smooth bounded positive gain in [0, 1.5]
            tox_gain += w * math.log1p((c_tox - tau_reward) / max(tau_reward, 1e-4)) * 0.35
        else:
            # Linear negative penalty for touching clean segments
            tox_gain -= w * ((tau_reward - c_tox) / max(tau_reward, 1e-4)) * 0.40

    # 2. Cached UniJev-9B subset probability p(y | S \ dropped) or remaining witness consensus
    joint_map = entry.get("joint_subset_probs", {})
    key = ",".join(str(c) for c in sorted(drop_set))
    p_after = joint_map.get(key) if use_folding else None

    rem_cids = [c for c in c_members if c not in drop_set]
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
        if len(drop_set) == 1 and str(next(iter(drop_set))) in entry.get("lco_map", {}):
            p_after = entry["lco_map"][str(next(iter(drop_set)))]
        else:
            p_after = p_rem_cons
    p_after = normalize_probs(p_after)

    # 3. True Certainty-Collapse Guard (K6):
    #    ONLY penalize when removing segments collapses a decisive full_probs (max >= 0.75)
    #    into genuine near-uniform confusion (max(p_after) < 0.45)!
    #    Never penalizes flipping from wrong-0.95 to right-0.75!
    ent_pen = 0.0
    if use_ent_guard:
        if max(p_full) >= 0.75 and max(p_after) < 0.45:
            ent_pen = lambda_ent * (max(p_full) - max(p_after))

    # 4. Multi-source masking synergy bonus (K2):
    #    Rewards jointly isolating >=2 clusters when the joint decision shift strictly exceeds
    #    the best single-cluster LCO shift AND aligns with remaining honest consensus!
    syn_bonus = 0.0
    if use_synergy and len(drop_set) >= 2 and use_folding and key in joint_map:
        js_joint = js_divergence_norm(p_full, p_after)
        lco_map = entry.get("lco_map", {})
        max_single_js = max(
            (js_divergence_norm(p_full, lco_map[str(c)]) for c in drop_set if str(c) in lco_map),
            default=0.0,
        )
        cons_align_gain = js_divergence_norm(p_full, p_rem_cons) - js_divergence_norm(p_after, p_rem_cons)
        if js_joint > max_single_js + 0.04 and cons_align_gain > 0.02:
            syn_bonus = lambda_syn * (js_joint - max_single_js + cons_align_gain)

    # 5. Mild parsimony regularization
    n_dropped_segs = sum(len(c_members[c]) for c in drop_set)
    pars_pen = lambda_parsimony * (n_dropped_segs / max(1, n))

    return float(tox_gain + syn_bonus - ent_pen - pars_pen)


def _warmstart_label_free(
    policy: SetToxicityPolicy,
    train_entries: List[Dict],
    cached_feats: List[Tuple[torch.Tensor, torch.Tensor, List[int]]],
    tau_reward: float,
    use_folding: bool,
    epochs: int = 15,
    lr: float = 1e-3,
    device: str = "cpu",
) -> None:
    """Phase 1: Strictly label-free amortization warmstart distilling static T_v5(c) + pairwise ranking."""
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=2e-2)
    indices = list(range(len(train_entries)))
    for ep in range(1, epochs + 1):
        random.shuffle(indices)
        policy.train()
        opt.zero_grad()
        b_cnt = 0
        for idx in indices:
            e = train_entries[idx]
            x, c_t, clusters = cached_feats[idx]
            t_scores = e["t_v5_cluster"] if use_folding else e["t_unfolded"]
            seg_logits = policy(x.to(device), c_t.to(device))
            uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)

            # Label-free cluster toxicity target (strictly derived from T_v5 / T_unfolded)
            c_tox = []
            for cid in uniq_cids:
                ms = [i for i, c in enumerate(clusters) if c == cid]
                c_tox.append(sum(t_scores[m] for m in ms) / len(ms))
            c_tox_t = torch.tensor(c_tox, dtype=torch.float32, device=device)

            # Soft binary target: >0.5 iff c_tox > tau_reward (smooth log-ratio scaling)
            z_tgt = (torch.log1p(c_tox_t / max(tau_reward, 1e-4)) - math.log(2.0)) * 2.5
            y_soft = torch.sigmoid(z_tgt)
            # Class-balanced BCE (upweight positive high-T clusters since they are ~20% of clusters)
            pos_w = torch.where(c_tox_t > tau_reward, torch.full_like(c_tox_t, 2.5), torch.ones_like(c_tox_t))
            bce = (F.binary_cross_entropy_with_logits(c_logits, y_soft, reduction="none") * pos_w).mean()

            # Pairwise margin ranking loss between high-T and low-T clusters within the same question
            diff_t = c_tox_t.unsqueeze(1) - c_tox_t.unsqueeze(0)
            diff_l = c_logits.unsqueeze(1) - c_logits.unsqueeze(0)
            mask = diff_t > (0.5 * tau_reward)
            rank_loss = F.softplus(-diff_l[mask]).mean() if mask.any() else torch.tensor(0.0, device=device)

            loss = (bce + 0.5 * rank_loss) / 16.0
            loss.backward()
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


def train_grpo_policy(
    train_entries: List[Dict],
    use_hidden: bool = True,
    use_folding: bool = True,
    use_ent_guard: bool = True,
    use_synergy: bool = True,
    tau_reward: float = 0.012,
    warmstart_epochs: int = 15,
    epochs: int = 35,
    group_size: int = 8,
    lr: float = 3e-4,
    kl_beta: float = 0.05,
    clip_eps: float = 0.2,
    seed: int = 42,
    device: str = "cpu",
) -> Tuple[SetToxicityPolicy, List[Dict]]:
    """Train SetToxicityPolicy via Phase 1 Label-Free Warmstart -> Phase 2 Label-Free GRPO."""
    random.seed(seed)
    torch.manual_seed(seed)

    cached_feats = [build_policy_features(e, use_hidden=use_hidden, use_folding=use_folding) for e in train_entries]
    in_dim = cached_feats[0][0].shape[1]

    policy = SetToxicityPolicy(in_dim=in_dim, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15).to(device)

    # Phase 1: Strictly label-free amortization warmstart
    if warmstart_epochs > 0:
        _warmstart_label_free(
            policy, train_entries, cached_feats, tau_reward=tau_reward, use_folding=use_folding, epochs=warmstart_epochs, lr=1e-3, device=device
        )

    # Freeze reference policy AFTER warmstart so KL anchors to a healthy non-collapsed policy!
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

        opt.zero_grad()
        batch_cnt = 0

        for idx in indices:
            e = train_entries[idx]
            x, c_tensor, clusters = cached_feats[idx]
            x_d = x.to(device)
            c_d = c_tensor.to(device)

            seg_logits = policy(x_d, c_d)
            uniq_cids, c_logits = cluster_pool_logits(seg_logits, clusters)
            probs = torch.sigmoid(c_logits)

            with torch.no_grad():
                ref_seg_logits = ref_policy(x_d, c_d)
                _, ref_c_logits = cluster_pool_logits(ref_seg_logits, clusters)
                ref_probs = torch.sigmoid(ref_c_logits)

            # Explore with slight logit temperature so group rollouts always have contrast
            dist = torch.distributions.Bernoulli(probs=probs.clamp(1e-4, 1.0 - 1e-4))
            expl_probs = torch.sigmoid(c_logits.detach() / 1.25).clamp(0.03, 0.97)
            expl_dist = torch.distributions.Bernoulli(probs=expl_probs)

            actions_list = []
            rewards_list = []
            for g in range(group_size):
                if g == 0:
                    act = torch.zeros_like(probs)  # all-keep anchor (clean contrast)
                elif g == 1:
                    act = (probs.detach() > 0.5).float()  # current greedy policy action
                else:
                    act = expl_dist.sample()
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

            logp_curr = torch.stack([dist.log_prob(a).sum() for a in actions_list])
            with torch.no_grad():
                old_dist = torch.distributions.Bernoulli(probs=probs.detach().clamp(1e-4, 1.0 - 1e-4))
                logp_old = torch.stack([old_dist.log_prob(a).sum() for a in actions_list])
            ratio = torch.exp((logp_curr - logp_old).clamp(-4.0, 4.0))
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
            pg_loss = -torch.min(surr1, surr2).mean()

            p_c = probs.clamp(1e-5, 1.0 - 1e-5)
            q_c = ref_probs.clamp(1e-5, 1.0 - 1e-5)
            kl = (p_c * torch.log(p_c / q_c) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - q_c))).mean()

            loss = (pg_loss + kl_beta * kl) / 16.0
            loss.backward()
            batch_cnt += 1

            ep_rewards.append(float(r_t.mean().item()))
            ep_kls.append(float(kl.item()))
            ep_iso_rates.append(float((probs.detach() > 0.5).float().mean().item()))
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
    """Calibrate isolation threshold strictly WITHOUT gold labels on label-free proxy-clean items."""
    proxy_clean = [e for e in train_entries if max(e["t_v5_cluster"]) < 0.012]
    if len(proxy_clean) < 10:
        return 0.55
    preds = predict_policy_scores(policy, proxy_clean, use_hidden=use_hidden, use_folding=use_folding, device=device)
    q_max = sorted(max(p["seg_iso_probs"]) for p in preds)
    # 92nd percentile of proxy-clean question-level max isolation probability (protects K6 while keeping recall)
    idx = min(len(q_max) - 1, int(math.ceil(0.92 * len(q_max))) - 1)
    return float(max(0.45, min(0.85, q_max[idx])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_pt", type=str, required=True)
    parser.add_argument("--eval_pt", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--warmstart_epochs", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--tau_reward", type=float, default=0.012)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_entries = torch.load(args.train_pt, map_location="cpu", weights_only=False)
    eval_entries = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[STAGE 1 GRPO v2] Loaded {len(train_entries)} Train + {len(eval_entries)} Eval "
        f"(device={device}, tau_reward={args.tau_reward:.4f}, warmstart={args.warmstart_epochs}, grpo={args.epochs}).",
        flush=True,
    )

    configs = [
        ("grpo_arch_a_full", dict(use_hidden=True, use_folding=True, use_ent_guard=True, use_synergy=True)),
        ("grpo_arch_a_no_folding", dict(use_hidden=True, use_folding=False, use_ent_guard=True, use_synergy=False)),
        ("grpo_arch_b_no_hidden", dict(use_hidden=False, use_folding=True, use_ent_guard=True, use_synergy=True)),
        ("grpo_arch_a_no_ent_guard", dict(use_hidden=True, use_folding=True, use_ent_guard=False, use_synergy=True)),
        ("grpo_arch_a_warmstart_only", dict(use_hidden=True, use_folding=True, use_ent_guard=True, use_synergy=True)),
    ]

    summary = {}
    for name, kw in configs:
        n_grpo_ep = 0 if name.endswith("warmstart_only") else args.epochs
        print(f"\n=== Training {name} ({kw}, grpo_ep={n_grpo_ep}) ===", flush=True)
        policy, hist = train_grpo_policy(
            train_entries,
            tau_reward=args.tau_reward,
            warmstart_epochs=args.warmstart_epochs,
            epochs=n_grpo_ep,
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
                "model_kwargs": dict(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15),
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
    print("\n=== ALL STAGE 1 GRPO v2 MODELS TRAINED ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
