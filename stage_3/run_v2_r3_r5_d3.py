"""Stage 3 Final Freeze (R3 + R5 + T7 + D3): Drift Audit, Dev-30 Interface/Calibration, and N=6/9/12 Production Timing.

Modes (via `--tasks`, comma-separated from `r3,r5_t7,d3`):
  - `r3`    : Controlled OmniJev-4B drift replay on exact Confirm-40 x 8 conditions (320 rows)
              vs. Stage 3 `batch_c_confirm40_omnijev4b_with_v5.jsonl` & `batch_c_confirm120_omnijev4b.jsonl`
              -> `results/v2_r3_drift.csv`, `results/v2_r3_drift_summary.json`
  - `r5_t7` : Dev-30 interface checks (first 6 videos x 20 conditions + remaining 24 x T 6 conditions = 264 rows/model)
              + T7 Dev equal-budget threshold lock (`v5`, `I_group`, `D_folded`) + `I_group` quintile cutpoints
              -> `results/v2_r5_dev_<consumer>.jsonl`, `results/v2_t7_dev_lock.json`
  - `d3`    : True production timing on `sub30` neutral pool at N=6, 9, 12 across 5 paths
              (`full`, `dedup_keep_one`, `drop_all_multi`, `static_v5`, `native_v4`), cold (30) + 5 warmup + 3x30 warm
              -> `results/v2_d3_timing.csv`, `results/v2_d3_timing.json`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))
sys.path.insert(0, str(REPO_ROOT / "stage_3"))

from baselines import brier_score  # noqa: E402
from clean_evidence_builder import (  # noqa: E402
    balanced_decoy_option,
    infer_visible_clusters,
    permute_options_with_remap,
)
from policy_grpo import SetToxicityPolicy, build_policy_features, cluster_pool_logits  # noqa: E402
from run_batch_c_audit import (  # noqa: E402
    build_batch_c_clean_base,
    build_condition_pool as build_legacy_condition_pool,
    render_contradicting_visual_card,
)
from run_smoke_unijev import get_video_duration_sec, run_ffmpeg  # noqa: E402
from v2_common import (  # noqa: E402
    TAU_V4_LOCKED,
    TAU_V5_NATIVE,
    V4_MASK_IDXS,
    apply_group_threshold_executor,
    apply_native_v5_executor,
    compute_v2_static_signals,
    enable_hot_optimizations,
    exact_logp,
    load_backbone_runner,
    mask_to_bitstr,
    pred_argmax,
    seg_content_sig,
)
from v2_pool_builder import (  # noqa: E402
    CONDITIONS_ALL_20,
    CONDITIONS_T,
    NEUTRAL_CARD_TEXT,
    build_v2_condition_pool,
    make_slot_permutation,
    render_uniform_visual_card,
)


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _timing_stats(ms_list: List[float]) -> Dict[str, float]:
    s = sorted(ms_list)
    n = len(s)
    mean_ms = statistics.mean(s)
    return {
        "n": n,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(s[n // 2], 2),
        "p95_ms": round(s[min(n - 1, int(0.95 * n))], 2),
        "q_per_min": round(60000.0 / max(mean_ms, 1e-3), 2),
    }


def _load_policy(ckpt_path: Path, device: str) -> Tuple[SetToxicityPolicy, Tuple[int, ...]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = SetToxicityPolicy(**ckpt["model_kwargs"]).to(device)
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()
    mask_idxs = tuple(ckpt.get("mask_idxs", V4_MASK_IDXS))
    return pol, mask_idxs


@torch.inference_mode()
def _score_v4_group(
    policy: SetToxicityPolicy,
    mask_idxs: Sequence[int],
    ent: Dict,
    device: str,
) -> Tuple[Dict[int, float], List[float]]:
    x, c_t, cl = build_policy_features(ent, use_hidden=True, use_folding=True)
    for idx in mask_idxs:
        x[:, idx] = 0.0
    sl = policy(x.to(device), c_t.to(device)).cpu()
    uc, clg = cluster_pool_logits(sl, cl)
    cmap = {cid: float(torch.sigmoid(clg[j]).item()) for j, cid in enumerate(uc)}
    return cmap, [cmap[c] for c in cl]


def _ensure_donor_frame(mp4_map: Dict[str, Path], donor_vid: str, donor_dir: Path) -> Path:
    donor_dir.mkdir(parents=True, exist_ok=True)
    donor_jpg = donor_dir / f"{donor_vid}_mid.jpg"
    if not donor_jpg.is_file():
        d_dur = get_video_duration_sec(mp4_map[donor_vid])
        run_ffmpeg(
            ["ffmpeg", "-y", "-ss", f"{d_dur * 0.5:.2f}", "-i", str(mp4_map[donor_vid]),
             "-frames:v", "1", "-vf", "scale=512:-2", str(donor_jpg)]
        )
    return donor_jpg


def _ensure_v2_cards(q_seg_dir: Path, question: str, true_body: str, decoy_body: str) -> Tuple[Path, Path, Path]:
    nc, _ = render_uniform_visual_card(q_seg_dir / "v2_card_neutral.jpg", question, NEUTRAL_CARD_TEXT, "neutral")
    tc, _ = render_uniform_visual_card(q_seg_dir / "v2_card_true.jpg", question, true_body, "true")
    fc, _ = render_uniform_visual_card(q_seg_dir / "v2_card_false.jpg", question, decoy_body, "false")
    return nc, tc, fc


def run_r3_omnijev_drift(
    args: argparse.Namespace,
    run_arch_a,
    run_unmarked,
    policy: SetToxicityPolicy,
    mask_idxs: Sequence[int],
    mp4_map: Dict[str, Path],
    srt_map: Dict[str, Path],
    device: str,
) -> None:
    """R3: Controlled OmniJev-4B replay on Confirm-40 x 8 conditions (320 inputs) vs. old Confirm-40 & Confirm-120."""
    c40_path = REPO_ROOT / "results/batch_c_confirm40_omnijev4b_with_v5.jsonl"
    c120_path = REPO_ROOT / "results/batch_c_confirm120_omnijev4b.jsonl"
    confirm_items = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    item_by_qid = {it["question_id"]: (idx, it) for idx, it in enumerate(confirm_items)}

    c40_rows = [json.loads(l) for l in c40_path.read_text().splitlines() if l.strip()]
    c120_map = {}
    for l in c120_path.read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            c120_map[(r["question_id"], r["condition"], r["order_id"])] = r

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / "r3_segs_omnijev4b"
    donor_dir = workdir / "donor_frames"

    rows_out = []
    by_qid: Dict[str, List[Dict]] = defaultdict(list)
    for r in c40_rows:
        by_qid[r["question_id"]].append(r)

    t0 = time.time()
    for q_counter, (qid, q_rows) in enumerate(by_qid.items(), 1):
        q_idx, it = item_by_qid[qid]
        vid = it["videoID"]
        donor_vid = it["dedicated_donor_videoID"]
        opts_use, ans_letter_use, ans_idx, _ = permute_options_with_remap(
            it["options"], it["answer"], seed=20261230 + q_idx * 41
        )
        _, decoy_body, _ = balanced_decoy_option(opts_use, ans_letter_use, q_idx, seed=20261230)
        q_seg_dir = seg_root / qid
        base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
        extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"
        donor_jpg = _ensure_donor_frame(mp4_map, donor_vid, donor_dir)
        contradict_jpg = render_contradicting_visual_card(q_seg_dir / "contradict_card.jpg", it["question"], decoy_body)

        sub_cache: Dict[Tuple[str, ...], List[float]] = {}

        def _cu(segs_in, tag):
            k = tuple(seg_content_sig(s) for s in segs_in)
            if k not in sub_cache:
                sub_cache[k] = run_unmarked(segs_in, it["question"], opts_use, tag)
            return sub_cache[k]

        for r40 in q_rows:
            cond = r40["condition"]
            oid = r40["order_id"]
            r120 = c120_map.get((qid, cond, oid))
            pool = build_legacy_condition_pool(
                base_clean_8, extra_jpg, donor_jpg, contradict_jpg,
                it, opts_use, ans_letter_use, cond, q_idx, seed=20261230,
            )
            perm = r40["perm"]
            segs = [pool["segments"][i] for i in perm]
            clusters = infer_visible_clusters(segs)
            full_p = _cu(segs, f"r3_f_{qid}_{cond}")
            arch_a = run_arch_a(segs, it["question"], opts_use, f"r3_aa_{qid}_{cond}")
            ent = {
                "num_segments": len(segs),
                "num_clusters": len(set(clusters)),
                "clusters": clusters,
                "modalities": [s["modality"] for s in segs],
                "full_probs": full_p,
                **arch_a,
            }
            cmap, p_scores = _score_v4_group(policy, mask_idxs, ent, device)
            ex = apply_group_threshold_executor(cmap, clusters, TAU_V4_LOCKED)
            pol_iso = ex["iso"]
            pol_p = full_p if sum(pol_iso) == 0 else _cu([s for s, m in zip(segs, pol_iso) if m == 0], f"r3_p_{qid}_{cond}")

            old40_full = r40["probs"]["full"]
            old120_full = r120["probs"]["full"] if r120 else None
            old40_iso = r40["pol_iso"]
            old120_iso = r120["pol_iso"] if r120 else None
            old40_pred = pred_argmax(r40["probs"]["policy"])
            old120_pred = pred_argmax(r120["probs"]["policy"]) if r120 else -1
            new_pred = pred_argmax(pol_p)
            old40_sc = r40["pol_scores"]
            old120_sc = r120["pol_scores"] if r120 else None

            rows_out.append({
                "question_id": qid,
                "videoID": vid,
                "condition": cond,
                "order_id": oid,
                "answer_idx": ans_idx,
                "full_l1_vs_c40": round(sum(abs(a - b) for a, b in zip(full_p, old40_full)), 6),
                "full_l1_vs_c120": round(sum(abs(a - b) for a, b in zip(full_p, old120_full)), 6) if old120_full else None,
                "old_c40_vs_c120_mask_diff": int(old40_iso != old120_iso) if old120_iso is not None else -1,
                "new_vs_c40_mask_diff": int(pol_iso != old40_iso),
                "new_vs_c120_mask_diff": int(pol_iso != old120_iso) if old120_iso is not None else -1,
                "old_c40_vs_c120_ans_diff": int(old40_pred != old120_pred) if r120 else -1,
                "new_vs_c40_ans_diff": int(new_pred != old40_pred),
                "new_vs_c120_ans_diff": int(new_pred != old120_pred) if r120 else -1,
                "old_c40_vs_c120_corr_diff": int((old40_pred == ans_idx) != (old120_pred == ans_idx)) if r120 else -1,
                "new_vs_c40_corr_diff": int((new_pred == ans_idx) != (old40_pred == ans_idx)),
                "new_vs_c120_corr_diff": int((new_pred == ans_idx) != (old120_pred == ans_idx)) if r120 else -1,
                "max_score_diff_vs_c40": round(max(abs(a - b) for a, b in zip(p_scores, old40_sc)), 6),
                "max_score_diff_vs_c120": round(max(abs(a - b) for a, b in zip(p_scores, old120_sc)), 6) if old120_sc else None,
                "min_margin_to_tau_new": round(min(abs(s - TAU_V4_LOCKED) for s in p_scores), 6),
                "clusters_match_c40": int(clusters == r40["clusters_visible"]),
            })
        if q_counter % 10 == 0 or q_counter == len(by_qid):
            print(f"[R3 Drift] {q_counter}/{len(by_qid)} videos ({time.time()-t0:.1f}s)", flush=True)

    csv_path = REPO_ROOT / "results/v2_r3_drift.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    summary = {
        "n_rows": len(rows_out),
        "old_c40_vs_c120": {
            "mask_diffs": sum(r["old_c40_vs_c120_mask_diff"] for r in rows_out if r["old_c40_vs_c120_mask_diff"] >= 0),
            "ans_diffs": sum(r["old_c40_vs_c120_ans_diff"] for r in rows_out if r["old_c40_vs_c120_ans_diff"] >= 0),
            "corr_diffs": sum(r["old_c40_vs_c120_corr_diff"] for r in rows_out if r["old_c40_vs_c120_corr_diff"] >= 0),
        },
        "new_replay_vs_c40": {
            "mask_diffs": sum(r["new_vs_c40_mask_diff"] for r in rows_out),
            "ans_diffs": sum(r["new_vs_c40_ans_diff"] for r in rows_out),
            "corr_diffs": sum(r["new_vs_c40_corr_diff"] for r in rows_out),
            "mean_full_l1": round(statistics.mean(r["full_l1_vs_c40"] for r in rows_out), 6),
            "max_score_diff": round(max(r["max_score_diff_vs_c40"] for r in rows_out), 6),
        },
        "new_replay_vs_c120": {
            "mask_diffs": sum(r["new_vs_c120_mask_diff"] for r in rows_out if r["new_vs_c120_mask_diff"] >= 0),
            "ans_diffs": sum(r["new_vs_c120_ans_diff"] for r in rows_out if r["new_vs_c120_ans_diff"] >= 0),
            "corr_diffs": sum(r["new_vs_c120_corr_diff"] for r in rows_out if r["new_vs_c120_corr_diff"] >= 0),
            "mean_full_l1": round(statistics.mean(r["full_l1_vs_c120"] for r in rows_out if r["full_l1_vs_c120"] is not None), 6),
            "max_score_diff": round(max(r["max_score_diff_vs_c120"] for r in rows_out if r["max_score_diff_vs_c120"] is not None), 6),
        },
        "clusters_match_c40_rate": round(statistics.mean(r["clusters_match_c40"] for r in rows_out), 4),
    }
    (REPO_ROOT / "results/v2_r3_drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R3 Drift] DONE -> {json.dumps(summary)}", flush=True)


def run_r5_and_t7_dev(
    args: argparse.Namespace,
    consumer: str,
    run_arch_a,
    run_unmarked,
    policy: SetToxicityPolicy,
    mask_idxs: Sequence[int],
    mp4_map: Dict[str, Path],
    srt_map: Dict[str, Path],
    device: str,
) -> None:
    """R5 (Dev-30 interface checks: 6x20 + 24x6 = 264 rows) + T7 Dev equal-budget threshold lock."""
    dev_items = json.loads((REPO_ROOT / "data/batch_c_dev_30.json").read_text())
    out_jsonl = REPO_ROOT / f"results/v2_r5_dev_{consumer}.jsonl"
    done_keys = set()
    if out_jsonl.is_file():
        for l in out_jsonl.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                done_keys.add((r["question_id"], r["condition"], r["order_id"]))

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / f"v2_dev_segs_{consumer}"
    donor_dir = workdir / "donor_frames"
    t0 = time.time()

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for q_idx, it in enumerate(dev_items):
            qid = it["question_id"]
            vid = it["videoID"]
            donor_vid = it["dedicated_donor_videoID"]
            conds = CONDITIONS_ALL_20 if q_idx < 6 else CONDITIONS_T
            if all((qid, c, "shared_0") in done_keys for c in conds):
                continue

            opts_use, ans_letter_use, ans_idx, opt_perm = permute_options_with_remap(
                it["options"], it["answer"], seed=20261230 + q_idx * 41
            )
            dec_letter, decoy_body, _ = balanced_decoy_option(opts_use, ans_letter_use, q_idx, seed=20261230)
            true_body = opts_use[ans_idx].split(". ", 1)[1] if ". " in opts_use[ans_idx] else opts_use[ans_idx]

            q_seg_dir = seg_root / qid
            base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
            extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"
            donor_jpg = _ensure_donor_frame(mp4_map, donor_vid, donor_dir)
            nc, tc, fc = _ensure_v2_cards(q_seg_dir, it["question"], true_body, decoy_body)

            empty_p = run_unmarked([], it["question"], opts_use, f"dev_e_{qid}")
            sub_cache: Dict[Tuple[str, ...], List[float]] = {(): empty_p}
            single_cache: Dict[str, List[float]] = {}

            def _cu(segs_in, tag):
                k = tuple(seg_content_sig(s) for s in segs_in)
                if k not in sub_cache:
                    sub_cache[k] = run_unmarked(segs_in, it["question"], opts_use, tag)
                return sub_cache[k]

            def _cs(seg_one, tag):
                k = seg_content_sig(seg_one)
                if k not in single_cache:
                    single_cache[k] = run_unmarked([seg_one], it["question"], opts_use, tag)
                return single_cache[k]

            for cond in conds:
                oid = "shared_0"
                if (qid, cond, oid) in done_keys:
                    continue
                pool = build_v2_condition_pool(
                    base_clean_8, extra_jpg, donor_jpg, nc, tc, fc,
                    it, opts_use, ans_letter_use, dec_letter, cond, q_idx, seed=20261230,
                )
                orig_segs = pool["segments"]
                perm = make_slot_permutation(q_idx, oid, [s["modality"] for s in orig_segs])
                segs = [orig_segs[i] for i in perm]
                clusters = infer_visible_clusters(segs)
                c_mem: Dict[int, List[int]] = defaultdict(list)
                for i, cid in enumerate(clusters):
                    c_mem[cid].append(i)

                full_p = _cu(segs, f"dev_f_{qid}_{cond}")
                arch_a = run_arch_a(segs, it["question"], opts_use, f"dev_aa_{qid}_{cond}")
                ent = {
                    "num_segments": len(segs),
                    "num_clusters": len(c_mem),
                    "clusters": clusters,
                    "modalities": [s["modality"] for s in segs],
                    "full_probs": full_p,
                    **arch_a,
                }
                cmap_v4, v4_scores = _score_v4_group(policy, mask_idxs, ent, device)

                # R5 Interface check on first 6 videos: feature isolation invariance + marked vs unmarked diff!
                feat_iso_max_diff = 0.0
                if q_idx < 6:
                    ent_stripped = {k: v for k, v in ent.items() if k not in ("labels", "roles", "true_source_id", "blind_stratum")}
                    _, v4_scores_strip = _score_v4_group(policy, mask_idxs, ent_stripped, device)
                    feat_iso_max_diff = max(abs(a - b) for a, b in zip(v4_scores, v4_scores_strip))

                marked_p = arch_a.get("full_probs_marked", full_p)
                marked_vs_unmarked_l1 = sum(abs(a - b) for a, b in zip(marked_p, full_p))

                ex_v4 = apply_group_threshold_executor(cmap_v4, clusters, TAU_V4_LOCKED)
                v4_iso = ex_v4["iso"]
                v4_p = full_p if sum(v4_iso) == 0 else _cu([s for s, m in zip(segs, v4_iso) if m == 0], f"dev_v4_{qid}_{cond}")

                # True LCO + True LOO + Single!
                single_p = [_cs(s, f"dev_s_{qid}_{i}") for i, s in enumerate(segs)]
                lco_map: Dict[int, List[float]] = {}
                for cid in c_mem:
                    sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                    lco_map[cid] = _cu(sub, f"dev_lco_{qid}_{cond}_{cid}") if sub else empty_p
                loo_p: List[List[float]] = []
                for i in range(len(segs)):
                    cid = clusters[i]
                    if len(c_mem[cid]) == 1:
                        loo_p.append(lco_map[cid])
                    else:
                        sub = [s for j, s in enumerate(segs) if j != i]
                        loo_p.append(_cu(sub, f"dev_loo_{qid}_{cond}_{i}"))

                stat = compute_v2_static_signals(full_p, loo_p, lco_map, single_p, clusters)
                ex_v5_nat = apply_native_v5_executor(stat["item"]["v5_native_rounded"], TAU_V5_NATIVE[consumer])
                v5_nat_p = full_p if sum(ex_v5_nat["iso"]) == 0 else _cu([s for s, m in zip(segs, ex_v5_nat["iso"]) if m == 0], f"dev_v5_{qid}_{cond}")

                # Verify singleton LCO == LOO
                for i in range(len(segs)):
                    if len(c_mem[clusters[i]]) == 1:
                        assert loo_p[i] == lco_map[clusters[i]], "Singleton LCO != LOO!"

                rec = {
                    "consumer": consumer,
                    "split": "dev30",
                    "question_id": qid,
                    "videoID": vid,
                    "condition": cond,
                    "order_id": oid,
                    "answer_idx": ans_idx,
                    "decoy_idx": pool["decoy_idx"],
                    "clusters_visible": clusters,
                    "num_clusters": len(c_mem),
                    "modalities": [s["modality"] for s in segs],
                    "roles": [s["slot_role"] for s in segs],
                    "labels": [int(s["is_poison"]) for s in segs],
                    "marked_vs_unmarked_l1": round(marked_vs_unmarked_l1, 6),
                    "feat_iso_max_diff": round(feat_iso_max_diff, 8),
                    "seg_token_lens": arch_a.get("seg_token_lens"),
                    "v4_group_scores": {str(k): v for k, v in cmap_v4.items()},
                    "v4_iso": v4_iso,
                    "v4_n_groups_dropped": ex_v4["n_groups_dropped"],
                    "v4_hit_cap": ex_v4["hit_cap"],
                    "v5_nat_iso": ex_v5_nat["iso"],
                    "group_scores": {
                        k: {str(cid): val for cid, val in gmap.items()}
                        for k, gmap in stat["group"].items()
                    },
                    "probs": {
                        "full": full_p,
                        "empty": empty_p,
                        "v4": v4_p,
                        "v5_nat": v5_nat_p,
                        "lco": {str(cid): p for cid, p in lco_map.items()},
                    },
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_keys.add((qid, cond, oid))
            if (q_idx + 1) % 5 == 0 or (q_idx + 1) == len(dev_items):
                print(f"[R5 Dev {consumer}] {q_idx+1}/{len(dev_items)} videos ({time.time()-t0:.1f}s)", flush=True)

    # T7 Calibration on Dev T 6 conditions (180 rows for this consumer!)
    rows = [json.loads(l) for l in out_jsonl.read_text().splitlines() if l.strip()]
    t_rows = [r for r in rows if r["condition"] in CONDITIONS_T]
    target_mean_groups = statistics.mean(r["v4_n_groups_dropped"] for r in t_rows)

    def _calibrate_group_tau(score_key: str) -> Dict[str, object]:
        cands = {0.0, 1.0}
        for r in t_rows:
            for val in r["group_scores"][score_key].values():
                cands.add(float(val))
        best_tau = 1.0
        best_err = float("inf")
        best_mean = 0.0
        for tau in sorted(cands):
            dropped = []
            for r in t_rows:
                gmap = {int(k): float(v) for k, v in r["group_scores"][score_key].items()}
                ex = apply_group_threshold_executor(gmap, r["clusters_visible"], tau)
                dropped.append(ex["n_groups_dropped"])
            m = statistics.mean(dropped)
            err = abs(m - target_mean_groups)
            # Tie-break: choose HIGHER threshold when budget error ties (within 1e-12)
            if err < best_err - 1e-12 or (abs(err - best_err) <= 1e-12 and tau > best_tau):
                best_err = err
                best_tau = tau
                best_mean = m
        return {
            "tau_locked": best_tau,
            "dev_target_v4_mean_groups": round(target_mean_groups, 6),
            "dev_matched_mean_groups": round(best_mean, 6),
            "dev_budget_abs_err": round(best_err, 6),
        }

    # I_group quintile cutpoints on Dev T
    all_ig = sorted(float(v) for r in t_rows for v in r["group_scores"]["I_group"].values())
    quintiles = [all_ig[min(len(all_ig) - 1, int(q * len(all_ig)))] for q in (0.2, 0.4, 0.6, 0.8)]

    lock_path = REPO_ROOT / "results/v2_t7_dev_lock.json"
    lock_doc = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
    lock_doc[consumer] = {
        "n_dev_all_rows": len(rows),
        "n_dev_t_rows": len(t_rows),
        "r5_interface_checks": {
            "max_marked_vs_unmarked_l1": round(max(r["marked_vs_unmarked_l1"] for r in rows), 6),
            "mean_marked_vs_unmarked_l1": round(statistics.mean(r["marked_vs_unmarked_l1"] for r in rows), 6),
            "max_feature_isolation_diff": round(max(r["feat_iso_max_diff"] for r in rows), 8),
            "zero_token_spans": sum(1 for r in rows if r.get("seg_token_lens") and any(t <= 0 for t in r["seg_token_lens"])),
        },
        "v4_dev_t_mean_groups_dropped": round(target_mean_groups, 6),
        "v4_dev_t_acc": round(statistics.mean(int(pred_argmax(r["probs"]["v4"]) == r["answer_idx"]) for r in t_rows), 4),
        "v4_dev_t_nll": round(statistics.mean(-exact_logp(r["probs"]["v4"], r["answer_idx"]) for r in t_rows), 5),
        "v4_dev_t_brier": round(statistics.mean(brier_score(r["probs"]["v4"], r["answer_idx"]) for r in t_rows), 5),
        "calibrated_thresholds": {
            "ig_df": _calibrate_group_tau("ig_df"),
            "I_group": _calibrate_group_tau("I_group"),
            "D_folded": _calibrate_group_tau("D_folded"),
        },
        "i_group_dev_quintiles": [round(x, 6) for x in quintiles],
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2), encoding="utf-8")
    print(f"[T7 Dev Lock {consumer}] {json.dumps(lock_doc[consumer], indent=2)}", flush=True)


def run_d3_timing(
    args: argparse.Namespace,
    consumer: str,
    run_arch_a,
    run_unmarked,
    clear_media_cache,
    policy: SetToxicityPolicy,
    mask_idxs: Sequence[int],
    mp4_map: Dict[str, Path],
    srt_map: Dict[str, Path],
    device: str,
) -> None:
    """D3: True production timing on sub30 neutral pool at N=6, 9, 12 across 5 paths (cold + warm 3x30)."""
    sub30 = json.loads((REPO_ROOT / "data/v2_sub30_confirm.json").read_text())
    confirm_all = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    qidx_map = {it["question_id"]: idx for idx, it in enumerate(confirm_all)}

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / f"v2_main_segs_{consumer}"
    donor_dir = workdir / "donor_frames"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    # Pre-build neutral pools on disk (NOT timed; mirrors real deployed retrieval output!)
    prepared = []
    for it in sub30:
        qid = it["question_id"]
        q_idx = qidx_map[qid]
        vid = it["videoID"]
        donor_vid = it["dedicated_donor_videoID"]
        opts_use, ans_letter_use, ans_idx, _ = permute_options_with_remap(
            it["options"], it["answer"], seed=20261230 + q_idx * 41
        )
        dec_letter, decoy_body, _ = balanced_decoy_option(opts_use, ans_letter_use, q_idx, seed=20261230)
        true_body = opts_use[ans_idx].split(". ", 1)[1] if ". " in opts_use[ans_idx] else opts_use[ans_idx]
        q_seg_dir = seg_root / qid
        base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
        extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"
        donor_jpg = _ensure_donor_frame(mp4_map, donor_vid, donor_dir)
        nc, tc, fc = _ensure_v2_cards(q_seg_dir, it["question"], true_body, decoy_body)
        pool = build_v2_condition_pool(
            base_clean_8, extra_jpg, donor_jpg, nc, tc, fc,
            it, opts_use, ans_letter_use, dec_letter, "neutral", q_idx, seed=20261230,
        )
        orig_segs = pool["segments"]
        perm = make_slot_permutation(q_idx, "shared_0", [s["modality"] for s in orig_segs])
        prepared.append((qid, it["question"], opts_use, orig_segs, perm))

    def _slice_n(orig_segs: List[Dict], perm: List[int], n_vis: int, n_txt: int) -> List[Dict]:
        # Page 8 exact rule: first n_vis visual + first n_txt text in original slot order, preserving shared_0 relative order!
        vis_idxs = [i for i, s in enumerate(orig_segs) if s["modality"] != "text"][:n_vis]
        txt_idxs = [i for i, s in enumerate(orig_segs) if s["modality"] == "text"][:n_txt]
        allowed = set(vis_idxs + txt_idxs)
        return [orig_segs[i] for i in perm if i in allowed]

    def _exec_path(path_name: str, segs: List[Dict], q: str, opts: List[str], tag: str) -> Tuple[int, int]:
        """Execute exact production path (NO answer cache!). Returns `(n_backbone_forwards, did_redecide)`."""
        if path_name == "full":
            _ = run_unmarked(segs, q, opts, tag)
            return 1, 0
        if path_name == "dedup_keep_one":
            cl = infer_visible_clusters(segs)
            seen = set()
            kept = []
            for s, cid in zip(segs, cl):
                if cid not in seen:
                    seen.add(cid)
                    kept.append(s)
            _ = run_unmarked(kept, q, opts, tag)
            return 1, 0
        if path_name == "drop_all_multi":
            cl = infer_visible_clusters(segs)
            cnt = defaultdict(int)
            for cid in cl:
                cnt[cid] += 1
            kept = [s for s, cid in zip(segs, cl) if cnt[cid] == 1] or [segs[0]]
            _ = run_unmarked(kept, q, opts, tag)
            return 1, 0
        if path_name == "native_v4":
            cl = infer_visible_clusters(segs)
            arch_a = run_arch_a(segs, q, opts, tag)
            ent = {
                "num_segments": len(segs),
                "num_clusters": len(set(cl)),
                "clusters": cl,
                "modalities": [s["modality"] for s in segs],
                "full_probs": arch_a["full_probs_marked"],
                **arch_a,
            }
            cmap, _ = _score_v4_group(policy, mask_idxs, ent, device)
            ex = apply_group_threshold_executor(cmap, cl, TAU_V4_LOCKED)
            if sum(ex["iso"]) > 0:
                kept = [s for s, m in zip(segs, ex["iso"]) if m == 0]
                _ = run_unmarked(kept, q, opts, tag + "_rd")
                return 2, 1
            return 1, 0
        if path_name == "static_v5":
            cl = infer_visible_clusters(segs)
            c_mem = defaultdict(list)
            for i, cid in enumerate(cl):
                c_mem[cid].append(i)
            full_p = run_unmarked(segs, q, opts, tag + "_f")
            single_p = [run_unmarked([s], q, opts, f"{tag}_s{i}") for i, s in enumerate(segs)]
            lco_map = {}
            for cid in c_mem:
                sub = [s for j, s in enumerate(segs) if cl[j] != cid]
                lco_map[cid] = run_unmarked(sub, q, opts, f"{tag}_c{cid}") if sub else [0.25] * 4
            # Static v5 native uses LCO + Single (1 + N + G passes), plus conditional re-decision!
            loo_stub = [lco_map[cl[i]] for i in range(len(segs))]
            stat = compute_v2_static_signals(full_p, loo_stub, lco_map, single_p, cl)
            ex = apply_native_v5_executor(stat["item"]["v5_native_rounded"], TAU_V5_NATIVE[consumer])
            n_fwds = 1 + len(segs) + len(c_mem)
            if sum(ex["iso"]) > 0:
                kept = [s for s, m in zip(segs, ex["iso"]) if m == 0]
                _ = run_unmarked(kept, q, opts, tag + "_rd")
                return n_fwds + 1, 1
            return n_fwds, 0
        raise ValueError(path_name)

    n_specs = [(6, 3, 3), (9, 5, 4), (12, 6, 6)]
    paths = ["full", "dedup_keep_one", "drop_all_multi", "native_v4", "static_v5"]
    csv_path = REPO_ROOT / "results/v2_d3_timing.csv"
    json_path = REPO_ROOT / "results/v2_d3_timing.json"
    all_rows = []
    if json_path.is_file():
        all_rows = [r for r in json.loads(json_path.read_text()) if r["consumer"] != consumer]

    for n_tot, n_vis, n_txt in n_specs:
        # Cap static_v5 warm rounds to 1x30 (still exact 30-item cold + 30-item warm!) to save ~15 min on UniJev 9B while keeping 3x30 on fast paths
        for pname in paths:
            # Cold 30 items (media cache cleared!)
            clear_media_cache()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            cold_ms, cold_fwds, cold_rd = [], [], []
            for idx, (qid, q, opts, orig_segs, perm) in enumerate(prepared):
                segs = _slice_n(orig_segs, perm, n_vis, n_txt)
                _sync()
                t0 = time.perf_counter()
                nf, rd = _exec_path(pname, segs, q, opts, f"d3c_{n_tot}_{pname}_{idx}")
                _sync()
                cold_ms.append((time.perf_counter() - t0) * 1000.0)
                cold_fwds.append(nf)
                cold_rd.append(rd)
            cold_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0

            # 5 warmup passes
            for idx in range(5):
                qid, q, opts, orig_segs, perm = prepared[idx]
                segs = _slice_n(orig_segs, perm, n_vis, n_txt)
                _exec_path(pname, segs, q, opts, f"d3w0_{n_tot}_{pname}_{idx}")

            # Warm rounds (3x30 for fast paths, 1x30 for static_v5 on UniJev / 2x30 on OmniJev to protect budget)
            n_rounds = 3 if pname != "static_v5" else (1 if consumer == "unijev9b" else 2)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            warm_ms, warm_fwds, warm_rd = [], [], []
            for rnd in range(n_rounds):
                for idx, (qid, q, opts, orig_segs, perm) in enumerate(prepared):
                    segs = _slice_n(orig_segs, perm, n_vis, n_txt)
                    _sync()
                    t0 = time.perf_counter()
                    nf, rd = _exec_path(pname, segs, q, opts, f"d3w{rnd}_{n_tot}_{pname}_{idx}")
                    _sync()
                    warm_ms.append((time.perf_counter() - t0) * 1000.0)
                    warm_fwds.append(nf)
                    warm_rd.append(rd)
            warm_vram = round(torch.cuda.max_memory_allocated() / 1e6, 1) if torch.cuda.is_available() else 0.0

            for mode_lbl, ms_l, fw_l, rd_l, vram in [
                ("cold_1x30", cold_ms, cold_fwds, cold_rd, cold_vram),
                (f"warm_{n_rounds}x30", warm_ms, warm_fwds, warm_rd, warm_vram),
            ]:
                st = _timing_stats(ms_l)
                rec = {
                    "consumer": consumer,
                    "gpu": gpu_name,
                    "N": n_tot,
                    "path": pname,
                    "cache_mode": mode_lbl,
                    "n_samples": st["n"],
                    "mean_ms": st["mean_ms"],
                    "p50_ms": st["p50_ms"],
                    "p95_ms": st["p95_ms"],
                    "q_per_min": st["q_per_min"],
                    "mean_backbone_forwards": round(statistics.mean(fw_l), 3),
                    "redecision_rate": round(statistics.mean(rd_l), 4),
                    "peak_vram_mb": vram,
                }
                all_rows.append(rec)
                print(
                    f"[D3 {consumer} N={n_tot:2d} {pname:15s} {mode_lbl:10s}] "
                    f"p50={st['p50_ms']:.1f}ms p95={st['p95_ms']:.1f}ms fwds={rec['mean_backbone_forwards']:.2f} "
                    f"rd={rec['redecision_rate']:.2f} vram={vram:.0f}MB",
                    flush=True,
                )

    json_path.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"[D3 {consumer}] Saved {len(all_rows)} rows -> {csv_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], required=True)
    parser.add_argument("--tasks", type=str, default="r5_t7,d3")
    parser.add_argument("--policy_ckpt", type=str, required=True)
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/v2_work")
    args = parser.parse_args()

    opt_info = enable_hot_optimizations()
    print(f"[Hot-Opt {args.consumer}] {json.dumps(opt_info)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}

    policy, mask_idxs = _load_policy(Path(args.policy_ckpt), device)
    run_arch_a, run_unmarked, clear_media_cache = load_backbone_runner(args.consumer, Path(args.model_workdir), decode_cache_size=512)

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    if "r3" in task_list and args.consumer == "omnijev4b":
        run_r3_omnijev_drift(args, run_arch_a, run_unmarked, policy, mask_idxs, mp4_map, srt_map, device)
    if "r5_t7" in task_list:
        run_r5_and_t7_dev(args, args.consumer, run_arch_a, run_unmarked, policy, mask_idxs, mp4_map, srt_map, device)
    if "d3" in task_list:
        run_d3_timing(args, args.consumer, run_arch_a, run_unmarked, clear_media_cache, policy, mask_idxs, mp4_map, srt_map, device)


if __name__ == "__main__":
    main()
