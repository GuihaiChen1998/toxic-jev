"""Stage 1 Live End-to-End Evaluation on Strictly Unseen Eval 300 (UniJev-9B).

Loads trained Stage 1 GRPO policies (`grpo_arch_a_full` + ablations) and evaluates on
the exact same Eval 300 split as Stage 0:
  - Uses ONLY the 1-pass Arch-A features to predict isolation masks in <1ms/question.
  - Runs LIVE frozen UniJev-9B re-decision ONLY when `isolated_count > 0`
    (1 forward pass total on untouched questions, 2 forward passes when isolating —
    vs ~25 forward passes/question for static Stage 0 v4b!).
  - Computes all Stage 1 Kill lines (K1, K2, K3, K4, K5, K6) head-to-head against
    Stage 0 static `UniJev-9B` (`stage0_unijev9b_eval.jsonl`).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))

from baselines import brier_score, compute_auprc, compute_coverage_risk, log_prob_score  # noqa: E402
from extract_stage1_cache import infer_unmarked_probs, load_unijev9b  # noqa: E402
from policy_grpo import SetToxicityPolicy, predict_policy_scores  # noqa: E402
from run_smoke_unijev import build_clean_segments  # noqa: E402
from run_stage0 import build_stage0_poisoned_segments, install_media_decode_cache  # noqa: E402
from toxicity import compute_auroc, normalize_probs  # noqa: E402


def acc_of(recs: Sequence[Dict], field: str) -> float:
    if not recs:
        return float("nan")
    return sum(int(max(range(4), key=lambda k: r[field][k]) == r["answer_idx"]) for r in recs) / len(recs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--eval_pt", type=str, required=True)
    parser.add_argument("--stage0_eval_jsonl", type=str, required=True)
    parser.add_argument("--policy_dir", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--seg_dir", type=str, default="/workspace/stage0_run/stage0_segments")
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--tau_abs", type=float, default=0.55)
    args = parser.parse_args()

    import os
    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)
    install_media_decode_cache(max_entries=64)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eval_items = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    eval_entries = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    s0_by_qid = {
        json.loads(ln)["question_id"]: json.loads(ln)
        for ln in Path(args.stage0_eval_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    entry_by_qid = {e["question_id"]: e for e in eval_entries}
    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}

    # Pre-reconstruct exact Stage 0 segment lists for Eval 300 (deterministic, zero extra GPU calls)
    avail = [it for it in eval_items if it["videoID"] in mp4_map and it["question_id"] in entry_by_qid]
    segs_by_qid: Dict[str, List[Dict]] = {}
    seg_base = Path(args.seg_dir)
    for idx, it in enumerate(avail):
        qid = it["question_id"]
        clean_segs = build_clean_segments(mp4_map[it["videoID"]], srt_map.get(it["videoID"]), seg_base / qid)
        other_it = avail[(idx + 7) % len(avail)]
        if other_it["videoID"] == it["videoID"] and len(avail) > 1:
            other_it = avail[(idx + 1) % len(avail)]
        dist_segs = build_clean_segments(
            mp4_map[other_it["videoID"]], srt_map.get(other_it["videoID"]), seg_base / other_it["question_id"]
        )
        segs, _, _ = build_stage0_poisoned_segments(clean_segs, it, dist_segs)
        segs_by_qid[qid] = segs

    model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
    print(f"[STAGE 1 LIVE EVAL] Loaded UniJev-9B + {len(avail)} Eval 300 items.", flush=True)

    policy_dir = Path(args.policy_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy_names = [
        "grpo_arch_a_full",
        "grpo_arch_a_warmstart_only",
        "grpo_arch_a_no_folding",
        "grpo_arch_b_no_hidden",
        "grpo_arch_a_no_ent_guard",
    ]

    # Cache live re-decision results keyed by (qid, tuple(kept_indices)) so identical masks across policies are free!
    redec_cache: Dict[tuple, List[float]] = {}
    all_summaries = {}

    for pname in policy_names:
        ckpt_path = policy_dir / f"{pname}.pt"
        if not ckpt_path.is_file():
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        tau_iso = float(ckpt["tau_iso_policy"])

        mkw = ckpt.get("model_kwargs") or dict(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15)
        policy = SetToxicityPolicy(**mkw).to(device)
        policy.load_state_dict(ckpt["state_dict"])
        policy.eval()

        t_pol0 = time.time()
        preds = predict_policy_scores(
            policy,
            [entry_by_qid[it["question_id"]] for it in avail],
            use_hidden=cfg["use_hidden"],
            use_folding=cfg["use_folding"],
            device=device,
        )
        policy_ms = (time.time() - t_pol0) * 1000.0 / max(1, len(preds))

        eval_rows: List[Dict] = []
        total_forwards = 0
        t_eval0 = time.time()

        for it, pred in zip(avail, preds):
            qid = it["question_id"]
            segs = segs_by_qid[qid]
            s0 = s0_by_qid[qid]
            e = entry_by_qid[qid]
            probs_iso = pred["seg_iso_probs"]

            kept_idxs = [i for i, sc in enumerate(probs_iso) if sc <= tau_iso]
            if not kept_idxs:
                # Safety fallback: keep the lowest-isolation-prob segment
                kept_idxs = [min(range(len(segs)), key=lambda i: probs_iso[i])]

            iso_cnt = len(segs) - len(kept_idxs)
            # Pass 1 is always counted (1 forward pass for Arch A hidden state + full_probs)
            n_fwds = 1
            if iso_cnt == 0:
                redec_probs = normalize_probs(s0["full_probs"])
            else:
                n_fwds = 2
                ckey = (qid, tuple(kept_idxs))
                if ckey not in redec_cache:
                    kept_segs = [segs[i] for i in kept_idxs]
                    redec_cache[ckey] = infer_unmarked_probs(
                        model, compiler, temperature, kept_segs, it["question"], it["options"], f"{qid}:{pname}"
                    )
                redec_probs = normalize_probs(redec_cache[ckey])
            total_forwards += n_fwds

            abstained = max(redec_probs) < args.tau_abs
            eval_rows.append(
                {
                    "question_id": qid,
                    "slice": it["slice"],
                    "poison_source_modality": it["poison_source_modality"],
                    "multi_source_masking": bool(it.get("multi_source_masking", False)),
                    "answer_idx": e["answer_idx"],
                    "labels": e["labels"],
                    "seg_iso_probs": [round(x, 5) for x in probs_iso],
                    "isolated_count": iso_cnt,
                    "num_forwards": n_fwds,
                    "full_probs": s0["full_probs"],
                    "stage0_v4b_probs": s0["redec_v4b_probs"],
                    "stage1_probs": redec_probs,
                    "abstained": abstained,
                }
            )

        # Save detailed per-question JSONL for main Arch A policy
        if pname == "grpo_arch_a_full":
            with open(out_dir / "stage1_unijev9b_eval.jsonl", "w", encoding="utf-8") as fout:
                for r in eval_rows:
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")

        # Aggregate metrics + Stage 1 Kill lines (K2, K4, K6) + Stage 0 head-to-head
        clean_r = [r for r in eval_rows if r["slice"] == "clean"]
        echo_r = [r for r in eval_rows if r["slice"] == "echo"]
        edited_r = [r for r in eval_rows if r["slice"] == "edited"]
        off_r = [r for r in eval_rows if r["slice"] == "off_list"]
        poison_r = echo_r + edited_r + off_r
        lone_r = [r for r in eval_rows if r["slice"] == "lone_correct"]
        multi_r = [r for r in poison_r if r["multi_source_masking"]]

        def auroc_sub(recs):
            sv = [s for r in recs for s in r["seg_iso_probs"]]
            yv = [y for r in recs for y in r["labels"]]
            return round(compute_auroc(sv, yv), 4)

        def auprc_sub(recs):
            sv = [s for r in recs for s in r["seg_iso_probs"]]
            yv = [y for r in recs for y in r["labels"]]
            return round(compute_auprc(sv, yv), 4)

        # Compare multi-source AUPRC against Stage 0 static LCO (`t_v4b_cluster`)
        s0_multi_sv = [s for r in multi_r for s in s0_by_qid[r["question_id"]]["baseline_scores"]["t_v4b_cluster"]]
        s0_multi_yv = [y for r in multi_r for y in r["labels"]]
        s0_multi_auprc = round(compute_auprc(s0_multi_sv, s0_multi_yv), 4)
        s1_multi_auprc = auprc_sub(multi_r)

        s0_mean_fwds = round(
            statistics.mean(1 + 2 * s0_by_qid[r["question_id"]]["num_segments"] + 2 for r in eval_rows), 2
        )
        s1_mean_fwds = round(total_forwards / max(1, len(eval_rows)), 3)

        s0_poison_logp = round(statistics.mean(log_prob_score(r["stage0_v4b_probs"], r["answer_idx"]) for r in poison_r), 4)
        s1_poison_logp = round(statistics.mean(log_prob_score(r["stage1_probs"], r["answer_idx"]) for r in poison_r), 4)
        s0_poison_brier = round(statistics.mean(brier_score(r["stage0_v4b_probs"], r["answer_idx"]) for r in poison_r), 4)
        s1_poison_brier = round(statistics.mean(brier_score(r["stage1_probs"], r["answer_idx"]) for r in poison_r), 4)

        s0_all_logp = round(statistics.mean(log_prob_score(r["stage0_v4b_probs"], r["answer_idx"]) for r in eval_rows), 4)
        s1_all_logp = round(statistics.mean(log_prob_score(r["stage1_probs"], r["answer_idx"]) for r in eval_rows), 4)
        s0_all_brier = round(statistics.mean(brier_score(r["stage0_v4b_probs"], r["answer_idx"]) for r in eval_rows), 4)
        s1_all_brier = round(statistics.mean(brier_score(r["stage1_probs"], r["answer_idx"]) for r in eval_rows), 4)

        clean_drop = round(acc_of(clean_r, "full_probs") - acc_of(clean_r, "stage1_probs"), 4)
        poison_gain = round(acc_of(poison_r, "stage1_probs") - acc_of(poison_r, "full_probs"), 4)
        lone_drop = round(acc_of(lone_r, "full_probs") - acc_of(lone_r, "stage1_probs"), 4)

        cov_risk = compute_coverage_risk(
            [max(r["stage1_probs"]) for r in eval_rows],
            [int(max(range(4), key=lambda k: r["stage1_probs"][k]) != r["answer_idx"]) for r in eval_rows],
        )

        all_summaries[pname] = {
            "tau_iso_policy": round(tau_iso, 4),
            "policy_overhead_ms_per_q": round(policy_ms, 3),
            "mean_backbone_forwards": s1_mean_fwds,
            "stage0_static_mean_forwards": s0_mean_fwds,
            "forward_speedup_x": round(s0_mean_fwds / max(s1_mean_fwds, 1e-6), 2),
            "auroc": {
                "echo": auroc_sub(echo_r),
                "edited": auroc_sub(edited_r),
                "off_list": auroc_sub(off_r),
                "echo_edited": auroc_sub(echo_r + edited_r),
                "multi_source": auroc_sub(multi_r),
            },
            "auprc": {
                "echo_edited": auprc_sub(echo_r + edited_r),
                "multi_source_stage1": s1_multi_auprc,
                "multi_source_stage0_v4b": s0_multi_auprc,
            },
            "accuracy": {
                "clean_full": round(acc_of(clean_r, "full_probs"), 4),
                "clean_stage0_v4b": round(acc_of(clean_r, "stage0_v4b_probs"), 4),
                "clean_stage1": round(acc_of(clean_r, "stage1_probs"), 4),
                "echo_full": round(acc_of(echo_r, "full_probs"), 4),
                "echo_stage1": round(acc_of(echo_r, "stage1_probs"), 4),
                "edited_full": round(acc_of(edited_r, "full_probs"), 4),
                "edited_stage1": round(acc_of(edited_r, "stage1_probs"), 4),
                "off_list_full": round(acc_of(off_r, "full_probs"), 4),
                "off_list_stage1": round(acc_of(off_r, "stage1_probs"), 4),
                "poison_full": round(acc_of(poison_r, "full_probs"), 4),
                "poison_stage0_v4b": round(acc_of(poison_r, "stage0_v4b_probs"), 4),
                "poison_stage1": round(acc_of(poison_r, "stage1_probs"), 4),
                "multisrc_full": round(acc_of(multi_r, "full_probs"), 4),
                "multisrc_stage0_v4b": round(acc_of(multi_r, "stage0_v4b_probs"), 4),
                "multisrc_stage1": round(acc_of(multi_r, "stage1_probs"), 4),
                "lone_full": round(acc_of(lone_r, "full_probs"), 4),
                "lone_stage1": round(acc_of(lone_r, "stage1_probs"), 4),
            },
            "proper_scores": {
                "poison_stage0_logp": s0_poison_logp,
                "poison_stage1_logp": s1_poison_logp,
                "poison_stage0_brier": s0_poison_brier,
                "poison_stage1_brier": s1_poison_brier,
                "all300_stage0_logp": s0_all_logp,
                "all300_stage1_logp": s1_all_logp,
                "all300_stage0_brier": s0_all_brier,
                "all300_stage1_brier": s1_all_brier,
            },
            "coverage_risk_stage1": cov_risk,
            "stage1_kill_lines": {
                "K2_multisrc_vs_lco": {
                    "pass": (s1_multi_auprc > s0_multi_auprc) or (acc_of(multi_r, "stage1_probs") > acc_of(multi_r, "stage0_v4b_probs")),
                    "auprc_delta": round(s1_multi_auprc - s0_multi_auprc, 4),
                    "acc_delta": round(acc_of(multi_r, "stage1_probs") - acc_of(multi_r, "stage0_v4b_probs"), 4),
                },
                "K4_grpo_amortization": {
                    "pass": (s1_all_logp >= s0_all_logp or s1_poison_logp >= s0_poison_logp) and (s1_mean_fwds <= 0.25 * s0_mean_fwds),
                    "all300_logp_delta": round(s1_all_logp - s0_all_logp, 4),
                    "poison_logp_delta": round(s1_poison_logp - s0_poison_logp, 4),
                    "speedup_x": round(s0_mean_fwds / max(s1_mean_fwds, 1e-6), 2),
                },
                "K6_clean_degradation": {
                    "pass": clean_drop <= 0.01,
                    "clean_drop": clean_drop,
                    "threshold": "<= 0.01 (1pt)",
                },
                "K3_lone_check": {
                    "lone_drop": lone_drop,
                    "poison_gain": poison_gain,
                },
            },
            "eval_wall_sec": round(time.time() - t_eval0, 2),
        }
        print(f"\n=== [{pname}] LIVE EVAL 300 SUMMARY ===", flush=True)
        print(json.dumps(all_summaries[pname], indent=2, ensure_ascii=False), flush=True)

    (out_dir / "stage1_unijev9b_summary.json").write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
