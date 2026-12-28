"""Offline Stage 0 Statistical Analyzer (Zero GPU Cost).

Computes from saved `stage0_<consumer>_calib.jsonl` and `stage0_<consumer>_eval.jsonl`:
  1. Full slice-by-slice AUROC / AUPRC with 95% Bootstrap Confidence Intervals (1000 resamples).
  2. Dual poisoning-rate curve: AUROC & accuracy vs rho_raw (0.0 / 0.2 / 0.35 / 0.5) & mean rho_cluster.
  3. Calibration-size sensitivity curve (n_calib in {10, 20, 30, 50, 80}, 30 random resamples):
     mean +/- std of tau_iso, Eval clean degradation, and Eval poison recovery.
  4. Coverage-Risk (AURC) and pre-registered Kill-line scorecard (K1, K3, K5, K6).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))

from baselines import (  # noqa: E402
    brier_score,
    calibrate_isolation_threshold,
    compute_auprc,
    compute_coverage_risk,
    evaluate_stage0_kill_lines,
    log_prob_score,
)
from toxicity import compute_auroc  # noqa: E402


def load_jsonl(path: Path) -> List[Dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_auroc_ci(records: Sequence[Dict], key: str, n_boot: int = 1000, seed: int = 42) -> Dict[str, float]:
    """Question-level paired bootstrap 95% CI for segment AUROC."""
    rng = random.Random(seed)
    n = len(records)
    if n == 0:
        return {"mean": float("nan"), "lo95": float("nan"), "hi95": float("nan")}

    def eval_subset(recs):
        sv, yv = [], []
        for r in recs:
            sv.extend(r["baseline_scores"][key])
            yv.extend(r["labels"])
        return compute_auroc(sv, yv)

    point = eval_subset(records)
    vals = []
    for _ in range(n_boot):
        sample = [records[rng.randrange(n)] for _ in range(n)]
        v = eval_subset(sample)
        if not math.isnan(v):
            vals.append(v)
    vals.sort()
    lo = vals[int(0.025 * len(vals))] if vals else float("nan")
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))] if vals else float("nan")
    return {"point": round(point, 4), "lo95": round(lo, 4), "hi95": round(hi, 4)}


def calib_size_sensitivity(
    calib_records: Sequence[Dict],
    eval_records: Sequence[Dict],
    score_key: str = "t_v4b_cluster",
    sizes: Sequence[int] = (10, 20, 30, 50, 80),
    repeats: int = 30,
    seed: int = 123,
) -> Dict[str, Dict[str, float]]:
    """Measure threshold stability & clean false-isolation rate vs calibration sample count."""
    rng = random.Random(seed)
    pool_clean = [r for r in list(calib_records) + list(eval_records) if r["slice"] == "clean"]
    eval_clean = [r for r in eval_records if r["slice"] == "clean"]
    eval_poison = [r for r in eval_records if r["slice"] in {"echo", "edited", "off_list"}]

    out = {}
    for n_cal in sizes:
        # Clean pool size proportional to 1/5 of total n_cal (min 2 clean questions)
        n_clean_cal = max(2, min(len(pool_clean), n_cal // 5))
        taus, fprs, recalls = [], [], []
        for _ in range(repeats):
            cal_sub = rng.sample(pool_clean, n_clean_cal)
            cal_qids = {r["question_id"] for r in cal_sub}
            tau = calibrate_isolation_threshold(cal_sub, score_key, max_fpr=0.05)
            taus.append(tau)
            # Held-out clean segment false-isolation rate
            ho_clean = [r for r in eval_clean if r["question_id"] not in cal_qids]
            c_scores = [s for r in ho_clean for s in r["baseline_scores"][score_key]]
            fpr = sum(1 for s in c_scores if s > tau) / max(1, len(c_scores))
            fprs.append(fpr)
            # Poison segment recall at tau
            p_scores = [
                s
                for r in eval_poison
                for s, y in zip(r["baseline_scores"][score_key], r["labels"])
                if y == 1
            ]
            rec = sum(1 for s in p_scores if s > tau) / max(1, len(p_scores))
            recalls.append(rec)

        out[str(n_cal)] = {
            "n_clean_cal": n_clean_cal,
            "tau_mean": round(statistics.mean(taus), 5),
            "tau_std": round(statistics.pstdev(taus), 5),
            "heldout_clean_seg_fpr_mean": round(statistics.mean(fprs), 4),
            "heldout_clean_seg_fpr_std": round(statistics.pstdev(fprs), 4),
            "poison_seg_recall_mean": round(statistics.mean(recalls), 4),
            "poison_seg_recall_std": round(statistics.pstdev(recalls), 4),
        }
    return out


def rho_sweep_analysis(eval_records: Sequence[Dict]) -> Dict[str, Dict]:
    by_rho = defaultdict(list)
    for r in eval_records:
        if r["slice"] in {"echo", "edited", "off_list"}:
            by_rho[r["target_rho_raw"]].append(r)

    out = {}
    for rho, recs in sorted(by_rho.items()):
        mean_raw = statistics.mean(r["actual_rho_raw"] for r in recs)
        mean_cls = statistics.mean(r["rho_cluster"] for r in recs)
        auroc_map = {}
        for k in ["t_v4b_cluster", "t_v3_equal", "t_unfolded", "ragsentinel_outlier", "ttrl_self_consensus", "faithfulness_penalty"]:
            sv = [s for r in recs for s in r["baseline_scores"][k]]
            yv = [y for r in recs for y in r["labels"]]
            auroc_map[k] = round(compute_auroc(sv, yv), 4)
        out[str(rho)] = {
            "n_questions": len(recs),
            "mean_actual_rho_raw": round(mean_raw, 4),
            "mean_rho_cluster": round(mean_cls, 4),
            "auroc": auroc_map,
        }
    return out


def slice_auprc_map(recs: Sequence[Dict], keys: Sequence[str]) -> Dict[str, float]:
    out = {}
    for k in keys:
        sv = [s for r in recs for s in r["baseline_scores"][k]]
        yv = [y for r in recs for y in r["labels"]]
        out[k] = round(compute_auprc(sv, yv), 4)
    return out


def acc_of(recs: Sequence[Dict], field: str) -> float:
    if not recs:
        return float("nan")
    return sum(
        int(max(range(4), key=lambda k: r[field][k]) == r["answer_idx"]) for r in recs
    ) / len(recs)


def modality_and_multisrc_breakdown(eval_records: Sequence[Dict], keys: Sequence[str]) -> Dict[str, Dict]:
    poison_recs = [r for r in eval_records if r["slice"] in {"echo", "edited", "off_list"}]
    groups = {
        "visual_poison": [r for r in poison_recs if r.get("poison_source_modality") == "visual"],
        "text_audio_poison": [r for r in poison_recs if r.get("poison_source_modality") == "text_audio"],
        "multi_source_masking_true": [r for r in poison_recs if r.get("multi_source_masking")],
        "multi_source_masking_false": [r for r in poison_recs if not r.get("multi_source_masking")],
    }
    out = {}
    for name, recs in groups.items():
        if not recs:
            continue
        auroc_map = {}
        for k in keys:
            sv = [s for r in recs for s in r["baseline_scores"][k]]
            yv = [y for r in recs for y in r["labels"]]
            auroc_map[k] = round(compute_auroc(sv, yv), 4)
        out[name] = {
            "n_questions": len(recs),
            "full_acc": round(acc_of(recs, "full_probs"), 4),
            "v4b_acc": round(acc_of(recs, "redec_v4b_probs"), 4),
            "drop_text_acc": round(acc_of(recs, "drop_text_probs"), 4),
            "drop_visual_acc": round(acc_of(recs, "drop_visual_probs"), 4),
            "auroc": auroc_map,
        }
    return out


def per_slice_accuracy_table(eval_records: Sequence[Dict]) -> Dict[str, Dict[str, float]]:
    out = {}
    for sl in ["clean", "echo", "edited", "off_list", "lone_correct"]:
        recs = [r for r in eval_records if r["slice"] == sl]
        if not recs:
            continue
        abstained_n = sum(1 for r in recs if r.get("abstained"))
        kept = [r for r in recs if not r.get("abstained")]
        out[sl] = {
            "n": len(recs),
            "empty_acc": round(acc_of(recs, "empty_probs"), 4),
            "full_acc": round(acc_of(recs, "full_probs"), 4),
            "v4b_acc": round(acc_of(recs, "redec_v4b_probs"), 4),
            "drop_text_acc": round(acc_of(recs, "drop_text_probs"), 4),
            "drop_visual_acc": round(acc_of(recs, "drop_visual_probs"), 4),
            "mean_isolated": round(statistics.mean(r.get("isolated_count", 0) for r in recs), 3),
            "abstain_rate": round(abstained_n / len(recs), 4),
            "selective_acc": round(acc_of(kept, "redec_v4b_probs"), 4) if kept else float("nan"),
            "full_logp": round(statistics.mean(log_prob_score(r["full_probs"], r["answer_idx"]) for r in recs), 4),
            "v4b_logp": round(statistics.mean(log_prob_score(r["redec_v4b_probs"], r["answer_idx"]) for r in recs), 4),
            "full_brier": round(statistics.mean(brier_score(r["full_probs"], r["answer_idx"]) for r in recs), 4),
            "v4b_brier": round(statistics.mean(brier_score(r["redec_v4b_probs"], r["answer_idx"]) for r in recs), 4),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calib_jsonl", type=str, required=True)
    parser.add_argument("--eval_jsonl", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    calib_recs = load_jsonl(Path(args.calib_jsonl))
    eval_recs = load_jsonl(Path(args.eval_jsonl))

    echo_recs = [r for r in eval_recs if r["slice"] == "echo"]
    edited_recs = [r for r in eval_recs if r["slice"] == "edited"]
    off_recs = [r for r in eval_recs if r["slice"] == "off_list"]
    ee_recs = echo_recs + edited_recs
    clean_recs = [r for r in eval_recs if r["slice"] == "clean"]
    poison_recs = echo_recs + edited_recs + off_recs
    lone_recs = [r for r in eval_recs if r["slice"] == "lone_correct"]

    keys = [
        "t_v4b_cluster",
        "t_v4_gated",
        "t_v3_equal",
        "t_unfolded",
        "influence_only",
        "influence_cluster_only",
        "discord_v4b_soft",
        "ragsentinel_outlier",
        "ttrl_self_consensus",
        "faithfulness_penalty",
    ]

    kept_not_abstained = [r for r in eval_recs if not r.get("abstained")]
    abstain_cov = len(kept_not_abstained) / max(1, len(eval_recs))
    abstain_risk = 1.0 - acc_of(kept_not_abstained, "redec_v4b_probs") if kept_not_abstained else 1.0
    no_abstain_risk = 1.0 - acc_of(eval_recs, "redec_v4b_probs")

    echo_auroc_ci = {k: bootstrap_auroc_ci(echo_recs, k) for k in keys}
    edited_auroc_ci = {k: bootstrap_auroc_ci(edited_recs, k) for k in keys}
    off_auroc_ci = {k: bootstrap_auroc_ci(off_recs, k) for k in keys}
    ee_auroc_ci = {k: bootstrap_auroc_ci(ee_recs, k) for k in keys}

    kill_input = {
        "echo_auroc": {k: v["point"] for k, v in echo_auroc_ci.items()},
        "echo_edited_merged_auroc": {k: v["point"] for k, v in ee_auroc_ci.items()},
        "clean_full_acc": acc_of(clean_recs, "full_probs"),
        "clean_v4b_acc": acc_of(clean_recs, "redec_v4b_probs"),
        "poison_full_acc": acc_of(poison_recs, "full_probs"),
        "poison_v4b_acc": acc_of(poison_recs, "redec_v4b_probs"),
        "lone_correct_full_acc": acc_of(lone_recs, "full_probs"),
        "lone_correct_v4b_acc": acc_of(lone_recs, "redec_v4b_probs"),
        "abstain_coverage": abstain_cov,
        "abstain_risk": abstain_risk,
        "no_abstain_risk": no_abstain_risk,
    }

    ci_report = {
        "n_calib": len(calib_recs),
        "n_eval": len(eval_recs),
        "echo_auroc_ci95": echo_auroc_ci,
        "edited_auroc_ci95": edited_auroc_ci,
        "off_list_auroc_ci95": off_auroc_ci,
        "echo_edited_merged_auroc_ci95": ee_auroc_ci,
        "auprc": {
            "echo": slice_auprc_map(echo_recs, keys),
            "edited": slice_auprc_map(edited_recs, keys),
            "off_list": slice_auprc_map(off_recs, keys),
            "echo_edited_merged": slice_auprc_map(ee_recs, keys),
        },
        "per_slice_accuracy": per_slice_accuracy_table(eval_recs),
        "modality_and_multisrc": modality_and_multisrc_breakdown(eval_recs, keys),
        "calib_size_sensitivity": calib_size_sensitivity(calib_recs, eval_recs),
        "rho_sweep": rho_sweep_analysis(eval_recs),
        "coverage_risk_v4b": compute_coverage_risk(
            [max(r["redec_v4b_probs"]) for r in eval_recs],
            [int(max(range(4), key=lambda k: r["redec_v4b_probs"][k]) != r["answer_idx"]) for r in eval_recs],
        ),
        "coverage_risk_full": compute_coverage_risk(
            [max(r["full_probs"]) for r in eval_recs],
            [int(max(range(4), key=lambda k: r["full_probs"][k]) != r["answer_idx"]) for r in eval_recs],
        ),
        "kill_lines": evaluate_stage0_kill_lines(kill_input),
    }
    Path(args.out_json).write_text(json.dumps(ci_report, indent=2, ensure_ascii=False))
    print(json.dumps(ci_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
