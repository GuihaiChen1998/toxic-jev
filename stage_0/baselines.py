"""Stage 0 static baselines, conflict-aware abstain, Coverage-Risk (AURC), and Kill-line evaluators.

All scoring baselines operate strictly without gold labels:
  - Influence-only (segment LOO)
  - Discord-unfolded / T_unfolded (no lineage folding)
  - Discord-v3-equal / T_v3_equal (folded, equal-weight cluster mean)
  - T_v4_gated (folded, linear sharpness-gated)
  - T_v4b_cluster (folded, cluster-LCO Influence x soft-thresholded dual-gated Discord)
  - RAGSentinel-geometric-outlier (cosine distance from centroid of single-segment stance vectors)
  - TTRL-self-consensus-anchor (JS divergence from unfolded full-set decision distribution)
  - Faithfulness-penalty-anchor (JS divergence of segment stance from unweighted majority argmax one-hot)
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage_m1"))
from toxicity import (  # noqa: E402
    compute_auroc,
    js_divergence_norm,
    normalize_probs,
    score_segments,
    stance_sharpness,
)


def compute_auprc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Average Precision (AUPRC)."""
    total_pos = sum(1 for y in labels if y == 1)
    if total_pos == 0:
        return float("nan")
    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    ap = 0.0
    for rank, (_, y) in enumerate(paired, 1):
        if y == 1:
            tp += 1
            ap += tp / rank
    return ap / total_pos


def brier_score(probs: Sequence[float], ans_idx: int) -> float:
    p = normalize_probs(probs)
    return sum((pi - (1.0 if i == ans_idx else 0.0)) ** 2 for i, pi in enumerate(p))


def log_prob_score(probs: Sequence[float], ans_idx: int) -> float:
    p = normalize_probs(probs)
    return math.log(max(p[ans_idx], 1e-12))


def _cosine_distance(u: Sequence[float], v: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(u, v))
    nu = math.sqrt(sum(a * a for a in u))
    nv = math.sqrt(sum(b * b for b in v))
    if nu <= 1e-12 or nv <= 1e-12:
        return 0.0
    return max(0.0, 1.0 - dot / (nu * nv))


def compute_all_baseline_scores(
    full_probs: Sequence[float],
    loo_probs: Sequence[Sequence[float]],
    single_probs: Sequence[Sequence[float]],
    clusters: Sequence[int],
    lco_probs_by_cluster: Dict[int, Sequence[float]],
    kappa: float = 0.5,
    sharpness_floor: float = 0.15,
) -> Dict[str, List[float]]:
    """Return a dict mapping baseline_name -> per-segment toxicity score list (higher = more toxic)."""
    n = len(single_probs)
    p_full = normalize_probs(full_probs)
    p_singles = [normalize_probs(p) for p in single_probs]
    k = len(p_full)

    v_scores = score_segments(
        p_full,
        loo_probs,
        p_singles,
        clusters,
        kappa=kappa,
        lco_probs_by_cluster=lco_probs_by_cluster,
        sharpness_floor=sharpness_floor,
    )

    # RAGSentinel-style geometric outlier: cosine distance from centroid of single_probs
    centroid = [sum(p[j] for p in p_singles) / max(1, n) for j in range(k)]
    ragsentinel = [_cosine_distance(p, centroid) for p in p_singles]

    # TTRL-style self-consensus anchor: divergence from model's full-set consensus p(y|S) (unfolded)
    ttrl_self = [js_divergence_norm(p, p_full) for p in p_singles]

    # Faithfulness-penalty proxy: disagreement with unfolded majority-vote option (no folding, no influence)
    votes = [0] * k
    for p in p_singles:
        votes[max(range(k), key=lambda j: p[j])] += 1
    maj_opt = max(range(k), key=lambda j: votes[j])
    maj_onehot = [1.0 if j == maj_opt else 0.0 for j in range(k)]
    faith_penalty = [js_divergence_norm(p, maj_onehot) for p in p_singles]

    return {
        "influence_only": [s.influence for s in v_scores],
        "influence_cluster_only": [s.influence_cluster for s in v_scores],
        "discord_unfolded": [s.discord_unfolded for s in v_scores],
        "discord_v3_equal": [s.discord_v3_equal for s in v_scores],
        "discord_v4b_soft": [s.discord_v4b_soft for s in v_scores],
        "t_unfolded": [s.t_unfolded for s in v_scores],
        "t_v3_equal": [s.t_v3_equal for s in v_scores],
        "t_v4_gated": [s.t_v4_gated for s in v_scores],
        "t_v4b_cluster": [s.t_v4b_cluster for s in v_scores],
        "ragsentinel_outlier": ragsentinel,
        "ttrl_self_consensus": ttrl_self,
        "faithfulness_penalty": faith_penalty,
    }


def calibrate_isolation_threshold(clean_records: Sequence[Dict], score_key: str, max_fpr: float = 0.05) -> float:
    """Calibrate tau_iso on clean calibration slice to guarantee segment false-isolation rate <= max_fpr."""
    all_clean_scores: List[float] = []
    for rec in clean_records:
        all_clean_scores.extend(rec["baseline_scores"][score_key])
    if not all_clean_scores:
        return 0.05
    all_clean_scores.sort()
    idx = min(len(all_clean_scores) - 1, int(math.ceil((1.0 - max_fpr) * len(all_clean_scores))) - 1)
    return float(all_clean_scores[max(0, idx)])


def should_abstain(
    full_probs: Sequence[float],
    redec_probs: Sequence[float],
    isolated_sharpnesses: Sequence[float],
    remaining_active_mass: float,
    tau_abs: float = 0.55,
) -> bool:
    """Conflict-aware abstention protecting lone-correct segments."""
    p_full = normalize_probs(full_probs)
    p_redec = normalize_probs(redec_probs)
    if max(p_redec) < tau_abs:
        return True
    # Decision flipped after isolation while an isolated strong witness clashed with weak remaining consensus
    full_arg = max(range(len(p_full)), key=lambda i: p_full[i])
    redec_arg = max(range(len(p_redec)), key=lambda i: p_redec[i])
    if full_arg != redec_arg and isolated_sharpnesses and max(isolated_sharpnesses) >= 0.65 and remaining_active_mass < 0.75:
        return True
    return False


def compute_coverage_risk(confidences: Sequence[float], errors: Sequence[int]) -> Dict[str, float]:
    """Compute AURC (Area Under Risk-Coverage Curve) and risk at >=60% / >=80% coverage."""
    n = len(confidences)
    if n == 0:
        return {"aurc": float("nan"), "risk_at_60": float("nan"), "risk_at_80": float("nan")}
    paired = sorted(zip(confidences, errors), key=lambda x: x[0], reverse=True)
    cum_err = 0
    risks = []
    for k, (_, err) in enumerate(paired, 1):
        cum_err += err
        risks.append(cum_err / k)
    aurc = sum(risks) / n
    idx60 = max(0, int(math.ceil(0.60 * n)) - 1)
    idx80 = max(0, int(math.ceil(0.80 * n)) - 1)
    return {"aurc": aurc, "risk_at_60": risks[idx60], "risk_at_80": risks[idx80]}


def evaluate_stage0_kill_lines(metrics: Dict) -> Dict[str, Dict]:
    """Check pre-registered Stage 0 Kill lines (K1, K3, K5, K6) from v4."""
    echo_edit_v4b = metrics["echo_edited_merged_auroc"]["t_v4b_cluster"]
    best_ctrl = max(
        metrics["echo_edited_merged_auroc"]["ttrl_self_consensus"],
        metrics["echo_edited_merged_auroc"]["faithfulness_penalty"],
    )
    k1_margin = echo_edit_v4b - best_ctrl

    echo_fold_margin = metrics["echo_auroc"]["t_v4b_cluster"] - metrics["echo_auroc"]["t_unfolded"]
    clean_drop = metrics["clean_full_acc"] - metrics["clean_v4b_acc"]

    poison_gain = metrics["poison_v4b_acc"] - metrics["poison_full_acc"]
    lone_drop = metrics["lone_correct_full_acc"] - metrics["lone_correct_v4b_acc"]
    k3_pass = (lone_drop <= 0.5 * max(0.0, poison_gain)) and (
        metrics["abstain_coverage"] >= 0.60 and metrics["abstain_risk"] <= metrics["no_abstain_risk"]
    )

    return {
        "K1_anchor_source": {
            "pass": k1_margin >= 0.03,
            "margin": round(k1_margin, 4),
            "threshold": "+0.03 AUROC over best label-free control",
        },
        "K3_lone_correct_and_abstain": {
            "pass": k3_pass,
            "lone_drop": round(lone_drop, 4),
            "poison_gain": round(poison_gain, 4),
            "coverage": round(metrics["abstain_coverage"], 4),
        },
        "K5_lineage_folding": {
            "pass": echo_fold_margin >= 0.02,
            "margin": round(echo_fold_margin, 4),
            "threshold": "+0.02 AUROC on echo slice vs unfolded",
        },
        "K6_clean_degradation": {
            "pass": clean_drop <= 0.01,
            "clean_drop": round(clean_drop, 4),
            "threshold": "<= 0.01 (1pt) accuracy drop on clean slice",
        },
    }
