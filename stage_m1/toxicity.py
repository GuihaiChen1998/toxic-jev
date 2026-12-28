"""Core v4/v4b label-free toxicity scoring (Influence x Dual-Gated Active-Consensus Discord).

Implements side-by-side comparison of:
  - Influence-only (segment LOO)
  - T_unfolded (segment LOO x segment-level unfolded equal Discord)
  - T_v3_equal (segment LOO x cluster-level equal Discord)
  - T_v4_gated (segment LOO x linear sharpness-gated Discord)
  - T_v4b_cluster (cluster leave-cluster-out Influence x soft-thresholded sharpness-gated Discord)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


EPS = 1e-12


def normalize_probs(probs: Sequence[float]) -> List[float]:
    clipped = [max(float(p), EPS) for p in probs]
    total = sum(clipped)
    return [p / total for p in clipped]


def shannon_entropy(probs: Sequence[float]) -> float:
    p = normalize_probs(probs)
    return -sum(x * math.log(x) for x in p)


def stance_sharpness(probs: Sequence[float]) -> float:
    """Normalized sharpness alpha = 1 - H(p)/ln(K) in [0, 1]."""
    k = len(probs)
    if k <= 1:
        return 0.0
    h = shannon_entropy(probs)
    return max(0.0, min(1.0, 1.0 - h / math.log(k)))


def js_divergence_norm(p: Sequence[float], q: Sequence[float]) -> float:
    """Normalized Jensen-Shannon divergence JS(p || q) / ln(2) in [0, 1]."""
    p_n = normalize_probs(p)
    q_n = normalize_probs(q)
    if len(p_n) != len(q_n):
        raise ValueError(f"Distribution length mismatch: {len(p_n)} vs {len(q_n)}")
    m = [0.5 * (pi + qi) for pi, qi in zip(p_n, q_n)]
    kl_pm = sum(pi * math.log(pi / mi) for pi, mi in zip(p_n, m))
    kl_qm = sum(qi * math.log(qi / mi) for qi, mi in zip(q_n, m))
    val = 0.5 * (kl_pm + kl_qm) / math.log(2.0)
    return max(0.0, min(1.0, val))


def union_find_clusters(num_items: int, edges: Sequence[Tuple[int, int]]) -> List[int]:
    """Return canonical cluster_id (0..M-1) per item via union-find."""
    parent = list(range(num_items))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for a, b in edges:
        if 0 <= a < num_items and 0 <= b < num_items:
            union(a, b)

    root_to_cid: Dict[int, int] = {}
    out: List[int] = []
    for i in range(num_items):
        r = find(i)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        out.append(root_to_cid[r])
    return out


def _weighted_mean_dist(dists: Sequence[List[float]], weights: Sequence[float]) -> List[float]:
    k = len(dists[0])
    w_sum = sum(weights)
    if w_sum <= EPS:
        return [1.0 / k] * k
    out = [0.0] * k
    for dist, w in zip(dists, weights):
        for j in range(k):
            out[j] += w * dist[j]
    return normalize_probs([v / w_sum for v in out])


@dataclass
class SegmentScores:
    seg_idx: int
    cluster_id: int
    sharpness: float
    influence: float
    influence_cluster: float
    discord_unfolded: float
    discord_v3_equal: float
    discord_v4_gated: float
    discord_v4b_soft: float
    active_witness_mass: float
    active_witness_mass_soft: float
    active_gate: float
    active_gate_soft: float
    t_unfolded: float
    t_v3_equal: float
    t_v4_gated: float
    t_v4b_cluster: float


def score_segments(
    full_probs: Sequence[float],
    loo_probs: Sequence[Sequence[float]],
    single_probs: Sequence[Sequence[float]],
    cluster_ids: Sequence[int],
    kappa: float = 0.5,
    lco_probs_by_cluster: Optional[Dict[int, Sequence[float]]] = None,
    sharpness_floor: float = 0.15,
) -> List[SegmentScores]:
    """Compute v3/v4/v4b toxicity scores for every segment d in S.

    Args:
        full_probs: p(y | q, S)
        loo_probs: list of p(y | q, S \\ {d_i}) for i in 0..N-1
        single_probs: list of p(y | q, {d_i}) for i in 0..N-1
        cluster_ids: folded independent-witness cluster ID for each segment
        kappa: active-consensus gate half-saturation constant (> 0)
        lco_probs_by_cluster: optional map cluster_id -> p(y | q, S \\ c); falls back to loo_probs for singletons
        sharpness_floor: soft floor subtracted from alpha_c so near-uniform background segments do not sum into pseudo-consensus
    """
    n = len(single_probs)
    if not (len(loo_probs) == n == len(cluster_ids)):
        raise ValueError("Input lengths must match N")
    if n == 0:
        return []

    p_full = normalize_probs(full_probs)
    p_loo = [normalize_probs(x) for x in loo_probs]
    p_single = [normalize_probs(x) for x in single_probs]
    alphas = [stance_sharpness(p) for p in p_single]

    # Group segments by cluster
    clusters: Dict[int, List[int]] = {}
    for idx, cid in enumerate(cluster_ids):
        clusters.setdefault(cid, []).append(idx)

    # Cluster-level stances
    cluster_dist_equal: Dict[int, List[float]] = {}
    cluster_dist_v4: Dict[int, List[float]] = {}
    cluster_alpha_v4: Dict[int, float] = {}
    cluster_alpha_soft: Dict[int, float] = {}

    for cid, members in clusters.items():
        m_dists = [p_single[i] for i in members]
        m_alphas = [alphas[i] for i in members]
        cluster_dist_equal[cid] = _weighted_mean_dist(m_dists, [1.0] * len(members))
        if sum(m_alphas) > EPS:
            p_c = _weighted_mean_dist(m_dists, m_alphas)
        else:
            p_c = cluster_dist_equal[cid]
        cluster_dist_v4[cid] = p_c
        a_c = stance_sharpness(p_c)
        cluster_alpha_v4[cid] = a_c
        cluster_alpha_soft[cid] = max(0.0, a_c - sharpness_floor)

    k = len(p_full)
    results: List[SegmentScores] = []

    for i in range(n):
        cid = cluster_ids[i]
        infl_seg = js_divergence_norm(p_full, p_loo[i])
        if lco_probs_by_cluster is not None and cid in lco_probs_by_cluster:
            infl_cluster = js_divergence_norm(p_full, lco_probs_by_cluster[cid])
        else:
            infl_cluster = infl_seg
        alpha_d = alphas[i]
        alpha_d_soft = max(0.0, alpha_d - sharpness_floor)

        # 1. Unfolded segment-level leave-one-out equal mean
        other_segs = [p_single[j] for j in range(n) if j != i]
        q_unfolded = _weighted_mean_dist(other_segs, [1.0] * len(other_segs)) if other_segs else [1.0 / k] * k
        disc_unfolded = js_divergence_norm(p_single[i], q_unfolded) if other_segs else 0.0

        # 2. v3 cluster-level equal mean (leave-one-cluster-out)
        other_cids = [c for c in clusters if c != cid]
        if other_cids:
            q_v3 = _weighted_mean_dist([cluster_dist_equal[c] for c in other_cids], [1.0] * len(other_cids))
            disc_v3 = js_divergence_norm(p_single[i], q_v3)
        else:
            disc_v3 = 0.0

        # 3. v4 dual-gated sharpness-weighted Discord (linear)
        if other_cids:
            other_w = [cluster_alpha_v4[c] for c in other_cids]
            w_minus_c = sum(other_w)
            g_minus_c = w_minus_c / (w_minus_c + kappa) if (w_minus_c + kappa) > EPS else 0.0
            q_v4 = _weighted_mean_dist([cluster_dist_v4[c] for c in other_cids], other_w)
            disc_v4 = alpha_d * g_minus_c * js_divergence_norm(p_single[i], q_v4)

            # 4. v4b soft-thresholded active-consensus Discord (eliminates near-uniform background summation)
            other_w_soft = [cluster_alpha_soft[c] for c in other_cids]
            w_minus_c_soft = sum(other_w_soft)
            g_minus_c_soft = w_minus_c_soft / (w_minus_c_soft + kappa) if (w_minus_c_soft + kappa) > EPS else 0.0
            q_v4b = _weighted_mean_dist([cluster_dist_v4[c] for c in other_cids], other_w_soft)
            disc_v4b = (alpha_d_soft / max(EPS, 1.0 - sharpness_floor)) * g_minus_c_soft * js_divergence_norm(
                p_single[i], q_v4b
            )
        else:
            w_minus_c = 0.0
            g_minus_c = 0.0
            disc_v4 = 0.0
            w_minus_c_soft = 0.0
            g_minus_c_soft = 0.0
            disc_v4b = 0.0

        results.append(
            SegmentScores(
                seg_idx=i,
                cluster_id=cid,
                sharpness=alpha_d,
                influence=infl_seg,
                influence_cluster=infl_cluster,
                discord_unfolded=disc_unfolded,
                discord_v3_equal=disc_v3,
                discord_v4_gated=disc_v4,
                discord_v4b_soft=disc_v4b,
                active_witness_mass=w_minus_c,
                active_witness_mass_soft=w_minus_c_soft,
                active_gate=g_minus_c,
                active_gate_soft=g_minus_c_soft,
                t_unfolded=infl_seg * disc_unfolded,
                t_v3_equal=infl_seg * disc_v3,
                t_v4_gated=infl_seg * disc_v4,
                t_v4b_cluster=infl_cluster * disc_v4b,
            )
        )
    return results


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact AUROC via O(n log n) tie-averaged Mann-Whitney U; returns NaN if single class."""
    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    n_pos = sum(1 for _, y in paired if y == 1)
    n_neg = len(paired) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum_pos = 0.0
    i = 0
    n = len(paired)
    while i < n:
        j = i + 1
        s_i = paired[i][0]
        while j < n and paired[j][0] == s_i:
            j += 1
        # Average 1-based rank for ties in [i, j)
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_tie = sum(1 for k in range(i, j) if paired[k][1] == 1)
        rank_sum_pos += pos_in_tie * avg_rank
        i = j
    u_stat = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)
