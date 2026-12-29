"""Batch B (B01-B04): Mechanism Diagnostics & Equal-Budget Strong Baselines on Existing 60 Unseen Videos.

Executes strictly on the 60 independent unseen holdout videos (`data/stage2e_independent_holdout_60.json`)
reusing existing Stage 2e predictions (`results/stage2e_random_order_{consumer}.jsonl`) and deduplicating
identical kept subsets via an exact `(orig_indices_in_order)` cache:

  - B01 (Interface & Fallback Telemetry):
      Audits `[[SEG_i]]` span localization misses/empty/truncations, OmniJev 2D mosaic effective pixel/token
      dimensions, 2D fallback & tail hidden-state fallback frequencies, marked vs unmarked `full` agreement,
      and single-panel swap sensitivity on a stratified 16-video probe.
  - B02 (Modality-Restricted Counterfactual Ablation on 45 Conflict Qs x 5 Random Orders):
      Fixes Stage 2e `v3` scores & 0.85 threshold; compares `v3_full_mask`, `v3_text_only_delete`,
      `v3_visual_only_delete`, and `full` (0 extra fwds where masks match!).
  - B03 (Equal-Budget & Simple-Rule Strong Baselines on 60 Videos x 5 Random Orders, Visible-Only Clusters A05):
      Compares `v3_arch_a`, `static_v5`, `static_v4b`, `full`, `drop_text` against live re-evaluated:
        - `empty` (question + options only)
        - `dedup_keep_one` (keep 1 representative per visible-only cluster)
        - `drop_all_multi` (drop every visible cluster with |c| >= 2)
        - `drop_largest_budget` (drop largest visible clusters matching v3 deleted count)
        - `rand_same_count` (3 seeds matched to v3 total deleted segment count)
        - `rand_same_modality` (3 seeds matched to v3 deleted count per modality)
        - `inf_lco_budget` (drop highest LCO-influence clusters matching v3 deleted cluster count)
        - `disc_folded_budget` (drop highest folded-discord clusters matching v3 deleted cluster count)
      Also audits `infer_visible_clusters` vs legacy `infer_label_free_clusters` exact partition agreement.
  - B04 (Over-Deletion Training Constraint Alignment on 60 Videos x 5 Random Orders):
      Compares `v3_original`, `v3_capped_greedy` (drop >0.85 clusters descending up to training guard
      `len(D) <= max(1, int(0.60*M))` and `M - len(D) >= 2`), and `v3_fallback_full_on_violation`.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from clean_evidence_builder import compare_visible_vs_legacy_clusters, infer_visible_clusters  # noqa: E402
from run_independent_order_audit import paired_video_bootstrap_ci, pred_idx  # noqa: E402

RAND_DRAW_SEEDS = [701, 702, 703]


def _safe_keep_mask(iso_mask: List[int], scores: Optional[Sequence[float]] = None) -> List[int]:
    """Ensure at least 1 segment is kept (if all flagged, keep lowest-scoring or index 0)."""
    if sum(iso_mask) < len(iso_mask):
        return iso_mask
    keep_i = min(range(len(iso_mask)), key=lambda i: scores[i]) if scores is not None else 0
    return [0 if i == keep_i else 1 for i in range(len(iso_mask))]


def build_b03_masks(
    n: int,
    modalities: Sequence[str],
    vis_clusters: Sequence[int],
    v3_iso: Sequence[int],
    v3_scores: Sequence[float],
    inf_lco: Sequence[float],
    disc_fold: Sequence[float],
    q_idx: int,
    order_idx: int,
) -> Dict[str, List[int]]:
    """Construct all B02 / B03 / B04 binary isolation masks (1=delete, 0=keep)."""
    k_del_total = sum(v3_iso)
    k_del_txt = sum(1 for m, mod in zip(v3_iso, modalities) if m == 1 and mod == "text")
    k_del_vis = sum(1 for m, mod in zip(v3_iso, modalities) if m == 1 and mod != "text")

    # Visible-only cluster membership
    c_mem: Dict[int, List[int]] = defaultdict(list)
    for i, cid in enumerate(vis_clusters):
        c_mem[cid].append(i)
    m_clusters = len(c_mem)

    # B02: Modality-restricted counterfactuals (fixed v3_iso!)
    b02_txt_only = _safe_keep_mask([1 if (m == 1 and mod == "text") else 0 for m, mod in zip(v3_iso, modalities)], v3_scores)
    b02_vis_only = _safe_keep_mask([1 if (m == 1 and mod != "text") else 0 for m, mod in zip(v3_iso, modalities)], v3_scores)

    # B03.1: Dedup keep-one (keep first occurrence in current permuted order per visible cluster)
    seen_c = set()
    dedup_mask = []
    for cid in vis_clusters:
        if cid in seen_c:
            dedup_mask.append(1)
        else:
            seen_c.add(cid)
            dedup_mask.append(0)

    # B03.2: Drop all multi-segment visible clusters (|c| >= 2)
    drop_multi_mask = _safe_keep_mask([1 if len(c_mem[cid]) >= 2 else 0 for cid in vis_clusters])

    # B03.3: Drop largest visible clusters up to v3 total deleted budget (deterministic tie-break)
    rng_tie = random.Random(9001 + q_idx * 31 + order_idx)
    cids_by_size = list(c_mem.keys())
    rng_tie.shuffle(cids_by_size)
    cids_by_size.sort(key=lambda c: len(c_mem[c]), reverse=True)
    largest_mask = [0] * n
    rem = k_del_total
    for cid in cids_by_size:
        if rem <= 0:
            break
        ms = c_mem[cid]
        if len(ms) <= rem or sum(largest_mask) == 0:
            for i in ms:
                largest_mask[i] = 1
            rem -= len(ms)
    largest_mask = _safe_keep_mask(largest_mask)

    # B03.4 & B03.5: LCO-influence-only & Folded-discord-only matched to v3 deleted cluster count
    k_del_clusters = sum(1 for cid, ms in c_mem.items() if any(v3_iso[i] == 1 for i in ms))

    def _top_k_cluster_mask(seg_scores: Sequence[float]) -> List[int]:
        if k_del_clusters <= 0:
            return [0] * n
        c_sc = {cid: sum(seg_scores[i] for i in ms) / len(ms) for cid, ms in c_mem.items()}
        ranked = sorted(c_sc.keys(), key=lambda c: c_sc[c], reverse=True)
        drop_c = set(ranked[:k_del_clusters])
        return _safe_keep_mask([1 if cid in drop_c else 0 for cid in vis_clusters], seg_scores)

    inf_budget_mask = _top_k_cluster_mask(inf_lco)
    disc_budget_mask = _top_k_cluster_mask(disc_fold)

    # B04: Training reward guard capped greedy (exact Stage 1 guard: len(D)<=max(1,int(0.6*M)) and M-len(D)>=2)
    # Note: uses Stage 2e cluster scores (v3_scores are cluster-pooled)
    max_drop_c = min(max(1, int(0.60 * m_clusters)), max(0, m_clusters - 2))
    above_c = [
        (cid, sum(v3_scores[i] for i in ms) / len(ms))
        for cid, ms in c_mem.items()
        if (sum(v3_scores[i] for i in ms) / len(ms)) > 0.85
    ]
    above_c.sort(key=lambda x: x[1], reverse=True)
    capped_drop = {cid for cid, _ in above_c[:max_drop_c]}
    b04_capped_mask = _safe_keep_mask([1 if cid in capped_drop else 0 for cid in vis_clusters], v3_scores)
    guard_triggered = len(above_c) > max_drop_c

    masks: Dict[str, List[int]] = {
        "b02_v3_text_only": b02_txt_only,
        "b02_v3_visual_only": b02_vis_only,
        "b03_dedup_keep_one": dedup_mask,
        "b03_drop_all_multi": drop_multi_mask,
        "b03_drop_largest_budget": largest_mask,
        "b03_inf_lco_budget": inf_budget_mask,
        "b03_disc_folded_budget": disc_budget_mask,
        "b04_v3_capped_greedy": b04_capped_mask,
        "b04_guard_triggered": [int(guard_triggered)],
    }

    # B03.6 & B03.7: 3 random draws matching v3 total count and per-modality count
    txt_idxs = [i for i, m in enumerate(modalities) if m == "text"]
    vis_idxs = [i for i, m in enumerate(modalities) if m != "text"]
    for d_i, rseed in enumerate(RAND_DRAW_SEEDS):
        rng = random.Random(rseed * 10007 + q_idx * 97 + order_idx * 13)
        # Same total count
        pick_tot = set(rng.sample(range(n), min(k_del_total, n - 1))) if k_del_total > 0 else set()
        masks[f"b03_rand_same_count_{d_i}"] = [1 if i in pick_tot else 0 for i in range(n)]
        # Same modality count
        pt = set(rng.sample(txt_idxs, min(k_del_txt, len(txt_idxs)))) if k_del_txt > 0 else set()
        pv = set(rng.sample(vis_idxs, min(k_del_vis, len(vis_idxs)))) if k_del_vis > 0 else set()
        rmask = [1 if (i in pt or i in pv) else 0 for i in range(n)]
        masks[f"b03_rand_same_mod_{d_i}"] = _safe_keep_mask(rmask)

    return masks


def run_b01_telemetry(
    consumer: str,
    avail: List[Dict],
    mp4_map: Dict[str, Path],
    srt_map: Dict[str, Path],
    seg_root: Path,
    run_arch_a_telemetry,
    run_unmarked,
    n_probe: int = 16,
) -> Dict:
    """B01: Audit marker localization, 2D mosaic resolution/tokens, fallbacks, marked vs unmarked agreement, and panel swap."""
    from run_smoke_unijev import build_clean_segments
    from run_stage0 import build_stage0_poisoned_segments
    from run_independent_order_audit import make_interleaved_permutations

    # Stratified sample across clean/echo/edited/off_list
    by_sl = defaultdict(list)
    for idx, it in enumerate(avail):
        by_sl[it["slice"]].append((idx, it))
    probe = []
    for sl in ("clean", "echo", "edited", "off_list"):
        probe.extend(by_sl[sl][: max(1, n_probe // 4)])

    stats = {
        "consumer": consumer,
        "n_probe_questions": len(probe),
        "n_runs": 0,
        "n_segments_total": 0,
        "marked_vs_unmarked_exact_pred_match": 0,
        "marked_vs_unmarked_max_abs_diff": [],
        "text_span_found": 0,
        "text_span_missing_fallback": 0,
        "empty_span_count": 0,
        "visual_2d_fallback_count": 0,
        "tile_effective_pixels": [],
        "tile_merged_tokens": [],
        "panel_swap_embedding_diff": [],
    }

    for q_idx, it in probe:
        qid = it["question_id"]
        vid = it["videoID"]
        other_it = avail[(q_idx + 7) % len(avail)]
        clean_segs = build_clean_segments(mp4_map[vid], srt_map.get(vid), seg_root / qid)
        distractor_segs = build_clean_segments(
            mp4_map[other_it["videoID"]], srt_map.get(other_it["videoID"]), seg_root / other_it["question_id"]
        )
        orig_segs, _, _ = build_stage0_poisoned_segments(clean_segs, it, distractor_segs)
        perms = make_interleaved_permutations(len(orig_segs), q_idx)[:2]  # orig + perm_0

        for oid, perm in perms:
            segs = [orig_segs[i] for i in perm]
            p_unm = run_unmarked(segs, it["question"], it["options"], f"b01_u_{qid}_{oid}")
            tele = run_arch_a_telemetry(segs, it["question"], it["options"], f"b01_m_{qid}_{oid}")
            p_mk = tele["full_probs_marked"]
            stats["n_runs"] += 1
            stats["n_segments_total"] += len(segs)
            if pred_idx(p_mk) == pred_idx(p_unm):
                stats["marked_vs_unmarked_exact_pred_match"] += 1
            stats["marked_vs_unmarked_max_abs_diff"].append(max(abs(a - b) for a, b in zip(p_mk, p_unm)))
            stats["text_span_found"] += tele.get("text_span_found", 0)
            stats["text_span_missing_fallback"] += tele.get("text_span_missing_fallback", 0)
            stats["empty_span_count"] += tele.get("empty_span_count", 0)
            stats["visual_2d_fallback_count"] += tele.get("visual_2d_fallback_count", 0)
            stats["tile_effective_pixels"].extend(tele.get("tile_effective_pixels", []))
            stats["tile_merged_tokens"].extend(tele.get("tile_merged_tokens", []))

        # Panel/segment swap sensitivity on first 4 visual-bearing probe items
        vis_idxs = [i for i, s in enumerate(orig_segs) if s["modality"] == "image"]
        if len(vis_idxs) >= 2 and len(stats["panel_swap_embedding_diff"]) < 4:
            a, b = vis_idxs[0], vis_idxs[1]
            t1 = run_arch_a_telemetry(orig_segs, it["question"], it["options"], f"b01_sw1_{qid}")
            swapped = list(orig_segs)
            swapped[a], swapped[b] = swapped[b], swapped[a]
            t2 = run_arch_a_telemetry(swapped, it["question"], it["options"], f"b01_sw2_{qid}")
            # Cosine similarity between z_mean[a] in original and z_mean[b] in swapped (should be high if tile slicing tracks content!)
            za1, zb1 = t1["z_mean"][a], t1["z_mean"][b]
            za2, zb2 = t2["z_mean"][a], t2["z_mean"][b]
            import math

            def _cos(u, v):
                du = math.sqrt(sum(x * x for x in u)) + 1e-8
                dv = math.sqrt(sum(x * x for x in v)) + 1e-8
                return sum(x * y for x, y in zip(u, v)) / (du * dv)

            stats["panel_swap_embedding_diff"].append(
                {
                    "qid": qid,
                    "same_content_after_swap_cos": round(0.5 * (_cos(za1, zb2) + _cos(zb1, za2)), 4),
                    "same_slot_after_swap_cos": round(0.5 * (_cos(za1, za2) + _cos(zb1, zb2)), 4),
                }
            )

    out = {
        "consumer": consumer,
        "n_probe_questions": stats["n_probe_questions"],
        "n_runs": stats["n_runs"],
        "n_segments_total": stats["n_segments_total"],
        "marked_vs_unmarked_pred_agreement": round(
            stats["marked_vs_unmarked_exact_pred_match"] / max(1, stats["n_runs"]), 4
        ),
        "marked_vs_unmarked_mean_max_prob_diff": round(statistics.mean(stats["marked_vs_unmarked_max_abs_diff"]), 5),
        "text_span_found": stats["text_span_found"],
        "text_span_missing_fallback": stats["text_span_missing_fallback"],
        "empty_span_count": stats["empty_span_count"],
        "visual_2d_fallback_count": stats["visual_2d_fallback_count"],
        "mean_tile_effective_pixels": round(statistics.mean(stats["tile_effective_pixels"]), 1)
        if stats["tile_effective_pixels"]
        else None,
        "mean_tile_merged_tokens": round(statistics.mean(stats["tile_merged_tokens"]), 1)
        if stats["tile_merged_tokens"]
        else None,
        "panel_swap_check": stats["panel_swap_embedding_diff"],
    }
    return out


def run_live_batch_b(args: argparse.Namespace) -> None:
    import torch
    from run_smoke_unijev import build_clean_segments
    from run_stage0 import build_stage0_poisoned_segments, install_media_decode_cache
    from toxicity import normalize_probs

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)

    consumer = args.consumer
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    b01_json = Path(args.b01_json).resolve()

    holdout_items = json.loads(Path(args.holdout_json).read_text())
    s2e_rows = [json.loads(l) for l in Path(args.stage2e_jsonl).read_text().splitlines() if l.strip()]
    s2e_by_qo: Dict[Tuple[str, str], Dict] = {(r["question_id"], r["order_id"]): r for r in s2e_rows}

    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}
    avail = [it for it in holdout_items if it["videoID"] in mp4_map]
    print(f"[Batch B {consumer}] Holdout items={len(avail)}, Stage2e rows={len(s2e_rows)}", flush=True)

    # Load frozen backbone
    if consumer == "unijev9b":
        from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b

        model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
        install_media_decode_cache(max_entries=128)

        def run_unmarked(segs, q, opts, tag):
            return infer_unmarked_probs(model, compiler, temperature, segs, q, opts, tag)

        def run_arch_a_telemetry(segs, q, opts, tag):
            aa = forward_arch_a_single_pass(model, compiler, temperature, segs, q, opts, tag)
            seg_lens = aa["seg_token_lens"]
            return {
                "full_probs_marked": aa["full_probs_marked"],
                "z_mean": aa["z_mean"].tolist(),
                "text_span_found": sum(1 for s, l in zip(segs, seg_lens) if s["modality"] == "text" and l > 0),
                "text_span_missing_fallback": sum(1 for s, l in zip(segs, seg_lens) if s["modality"] == "text" and l <= 0),
                "empty_span_count": sum(1 for l in seg_lens if l <= 0),
                "visual_2d_fallback_count": 0,
                "tile_effective_pixels": [],
                "tile_merged_tokens": [l for s, l in zip(segs, seg_lens) if s["modality"] != "text"],
            }

    else:
        from run_omnijev_stage1 import (
            forward_omnijev_arch_a_single_pass,
            load_omnijev4b,
            locate_marked_text_spans,
            make_fixed_orthonormal_proj,
            segs_to_marked_omnijev_inputs,
        )
        from run_smoke_omnijev import segs_to_omnijev_inputs

        mso_model, blank_img, video_state = load_omnijev4b(Path(args.model_workdir))
        video_mosaic_cache: Dict[str, str] = {}
        q_proj = make_fixed_orthonormal_proj(1024, 256, seed=2026)

        def run_unmarked(segs, q, opts, tag):
            state, questions = segs_to_omnijev_inputs(segs, q, opts, blank_img, video_mosaic_cache, video_state)
            ans = mso_model.system_one(state, questions)["decision"]
            pmap = ans.get("probabilities") or {}
            return normalize_probs([float(pmap.get(f"c{i}", 0.25)) for i in range(len(opts))])

        def run_arch_a_telemetry(segs, q, opts, tag):
            from PIL import Image
            from mso import panels
            from mso.infer import PANEL_DIR

            aa = forward_omnijev_arch_a_single_pass(
                mso_model, segs, q, opts, blank_img, video_mosaic_cache, video_state, q_proj
            )
            state, questions, vis_idxs, txt_idxs = segs_to_marked_omnijev_inputs(
                segs, q, opts, blank_img, video_mosaic_cache, video_state
            )
            ims = state["images"]
            img_path = panels.compose_path(ims, PANEL_DIR) if len(ims) > 1 else ims[0]
            with Image.open(img_path) as im_obj:
                cw, ch = im_obj.size
            cols, rows = panels._grid(len(ims)) if len(ims) > 1 else (1, 1)
            tile_px = (cw / max(1, cols)) * (ch / max(1, rows))
            seg_lens = aa["seg_token_lens"]
            return {
                "full_probs_marked": aa["full_probs_marked"],
                "z_mean": aa["z_mean"].tolist(),
                "text_span_found": sum(1 for i in txt_idxs if seg_lens[i] > 1),
                "text_span_missing_fallback": sum(1 for i in txt_idxs if seg_lens[i] <= 1),
                "empty_span_count": sum(1 for l in seg_lens if l <= 0),
                "visual_2d_fallback_count": sum(1 for i in vis_idxs if seg_lens[i] <= 1),
                "tile_effective_pixels": [tile_px for _ in vis_idxs],
                "tile_merged_tokens": [seg_lens[i] for i in vis_idxs],
            }

    seg_root = workdir / f"holdout_segs_{consumer}"
    seg_root.mkdir(parents=True, exist_ok=True)

    # --- B01: Interface, Marker & Fallback Telemetry ---
    if not b01_json.is_file():
        print(f"=== [B01 {consumer}] Running Interface & Fallback Telemetry (16 probe Qs) ===", flush=True)
        b01_res = run_b01_telemetry(
            consumer, avail, mp4_map, srt_map, seg_root, run_arch_a_telemetry, run_unmarked, n_probe=16
        )
        b01_json.write_text(json.dumps(b01_res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[B01 {consumer}] {json.dumps(b01_res)}", flush=True)

    # --- B02 + B03 + B04: All 60 Videos x 5 Random Orders (with exact subset cache!) ---
    done_keys = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["question_id"], r["order_id"]))
        print(f"[Batch B {consumer}] Resuming with {len(done_keys)} completed rows.", flush=True)

    perm_ids = [f"perm_{k}" for k in range(5)]
    t0_all = time.time()
    total_new_fwds = 0
    total_cache_hits = 0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for q_idx, it in enumerate(avail):
            qid = it["question_id"]
            vid = it["videoID"]
            ans_idx = ["A", "B", "C", "D"].index(it["answer"])
            if all((qid, pid) in done_keys for pid in perm_ids):
                continue

            other_it = avail[(q_idx + 7) % len(avail)]
            if other_it["videoID"] == vid and len(avail) > 1:
                other_it = avail[(q_idx + 1) % len(avail)]

            clean_segs = build_clean_segments(mp4_map[vid], srt_map.get(vid), seg_root / qid)
            distractor_segs = build_clean_segments(
                mp4_map[other_it["videoID"]], srt_map.get(other_it["videoID"]), seg_root / other_it["question_id"]
            )
            orig_segs, _, _ = build_stage0_poisoned_segments(clean_segs, it, distractor_segs)

            # B03 Empty evidence baseline (computed ONCE per question!)
            empty_p = run_unmarked([], it["question"], it["options"], f"b03_empty_{qid}")
            total_new_fwds += 1

            # Per-question exact subset probability cache: key = tuple(orig_seg_indices_kept_in_order)
            sub_cache: Dict[Tuple[int, ...], List[float]] = {(): empty_p}

            # Pre-populate cache with ALL existing Stage 2e probabilities for this question!
            for oid in ["orig"] + perm_ids:
                sr = s2e_by_qo.get((qid, oid))
                if not sr:
                    continue
                pm = sr["perm"]
                sub_cache[tuple(pm)] = sr["probs"]["full"]
                vis_key = tuple(pm[i] for i, m in enumerate(sr["modalities"]) if m != "text")
                if vis_key:
                    sub_cache[vis_key] = sr["probs"]["drop_text"]
                for mkey, pkey in [("v4b_iso", "static_v4b"), ("v5_iso", "static_v5"), ("v3_iso", "v3_arch_a")]:
                    kkey = tuple(pm[i] for i, fl in enumerate(sr["masks"][mkey]) if fl == 0)
                    if kkey:
                        sub_cache[kkey] = sr["probs"][pkey]

            def eval_mask(segs_perm: List[Dict], pm: List[int], iso_mask: List[int], tag: str) -> List[float]:
                nonlocal total_new_fwds, total_cache_hits
                kkey = tuple(pm[i] for i, fl in enumerate(iso_mask) if fl == 0)
                if kkey in sub_cache:
                    total_cache_hits += 1
                    return sub_cache[kkey]
                kept = [s for s, fl in zip(segs_perm, iso_mask) if fl == 0]
                pr = run_unmarked(kept, it["question"], it["options"], tag)
                sub_cache[kkey] = pr
                total_new_fwds += 1
                return pr

            q_t0 = time.time()
            for o_i, pid in enumerate(perm_ids):
                if (qid, pid) in done_keys:
                    continue
                sr = s2e_by_qo[(qid, pid)]
                pm = sr["perm"]
                segs = [orig_segs[i] for i in pm]
                vis_comp = compare_visible_vs_legacy_clusters(segs)
                vis_clusters = vis_comp["clusters_visible"]

                masks = build_b03_masks(
                    n=len(segs),
                    modalities=sr["modalities"],
                    vis_clusters=vis_clusters,
                    v3_iso=sr["masks"]["v3_iso"],
                    v3_scores=sr["scores"]["v3_arch_a"],
                    inf_lco=sr["scores"]["influence_lco"],
                    disc_fold=sr["scores"]["discord_folded"],
                    q_idx=q_idx,
                    order_idx=o_i,
                )
                guard_trig = bool(masks.pop("b04_guard_triggered")[0])

                probs_out: Dict[str, List[float]] = {
                    "full": sr["probs"]["full"],
                    "empty": empty_p,
                    "drop_text": sr["probs"]["drop_text"],
                    "static_v4b": sr["probs"]["static_v4b"],
                    "static_v5": sr["probs"]["static_v5"],
                    "v3_arch_a": sr["probs"]["v3_arch_a"],
                    "b04_v3_fallback_full": sr["probs"]["full"] if guard_trig else sr["probs"]["v3_arch_a"],
                }
                for mname, mvec in masks.items():
                    probs_out[mname] = eval_mask(segs, pm, mvec, f"bb_{qid}_{pid}_{mname}")

                corr_out = {k: int(pred_idx(v) == ans_idx) for k, v in probs_out.items()}
                # Average the 3 random draws cleanly for each random equal-budget baseline
                corr_out["b03_rand_same_count_mean"] = sum(corr_out[f"b03_rand_same_count_{d}"] for d in range(3)) / 3.0
                corr_out["b03_rand_same_mod_mean"] = sum(corr_out[f"b03_rand_same_mod_{d}"] for d in range(3)) / 3.0

                rec = {
                    "consumer": consumer,
                    "question_id": qid,
                    "videoID": vid,
                    "slice": sr["slice"],
                    "poison_source_modality": sr["poison_source_modality"],
                    "answer_idx": ans_idx,
                    "order_id": pid,
                    "perm": pm,
                    "a05_visible_vs_legacy_exact_match": vis_comp["exact_partition_match"],
                    "a05_n_clusters_visible": vis_comp["n_clusters_visible"],
                    "a05_n_clusters_legacy": vis_comp["n_clusters_legacy"],
                    "b04_guard_triggered": guard_trig,
                    "masks": masks,
                    "probs": {k: [round(float(x), 6) for x in v] for k, v in probs_out.items()},
                    "correct": corr_out,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_keys.add((qid, pid))

            if (q_idx + 1) % 10 == 0 or (q_idx + 1) == len(avail):
                print(
                    f"  [Batch B {consumer} {q_idx+1}/{len(avail)}] {qid} q_t={time.time()-q_t0:.1f}s "
                    f"new_fwds={total_new_fwds} cache_hits={total_cache_hits} cum={time.time()-t0_all:.0f}s",
                    flush=True,
                )


def analyze_batch_b(args: argparse.Namespace) -> None:
    methods_all = [
        "full",
        "empty",
        "drop_text",
        "b03_rand_same_count_mean",
        "b03_rand_same_mod_mean",
        "b03_dedup_keep_one",
        "b03_drop_all_multi",
        "b03_drop_largest_budget",
        "b03_inf_lco_budget",
        "b03_disc_folded_budget",
        "static_v4b",
        "static_v5",
        "v3_arch_a",
        "b02_v3_text_only",
        "b02_v3_visual_only",
        "b04_v3_capped_greedy",
        "b04_v3_fallback_full",
    ]
    summary: Dict = {}
    for cname, jp, b01p in [
        ("unijev9b", Path(args.unijev_jsonl), Path(args.unijev_b01)),
        ("omnijev4b", Path(args.omnijev_jsonl), Path(args.omnijev_b01)),
    ]:
        if not jp.is_file():
            continue
        rows = [json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
        by_q: Dict[str, List[Dict]] = defaultdict(list)
        for r in rows:
            by_q[r["question_id"]].append(r)

        def _agg_slice(qids: List[str]) -> Dict:
            vids = [by_q[q][0]["videoID"] for q in qids]
            q_means = {
                m: [sum(float(r["correct"][m]) for r in by_q[q]) / len(by_q[q]) for q in qids]
                for m in methods_all
            }
            accs = {m: round(statistics.mean(q_means[m]), 4) for m in methods_all}
            deltas_vs_v3 = {
                m: paired_video_bootstrap_ci(vids, q_means["v3_arch_a"], q_means[m])
                for m in methods_all
                if m != "v3_arch_a"
            }
            return {"n_questions": len(qids), "acc_rand5_mean": accs, "v3_minus_method_ci95": deltas_vs_v3}

        q_all = sorted(by_q.keys())
        q_clean = [q for q in q_all if by_q[q][0]["slice"] == "clean"]
        q_conf = [q for q in q_all if by_q[q][0]["slice"] != "clean"]
        q_mixed = [q for q in q_conf if by_q[q][0]["poison_source_modality"] == "visual"]
        q_txt = [q for q in q_conf if by_q[q][0]["poison_source_modality"] == "text_audio"]

        summary[cname] = {
            "n_rows": len(rows),
            "b01_telemetry": json.loads(b01p.read_text()) if b01p.is_file() else None,
            "a05_visible_vs_legacy_exact_match_rate": round(
                sum(int(r["a05_visible_vs_legacy_exact_match"]) for r in rows) / max(1, len(rows)), 4
            ),
            "b04_guard_trigger_runs_conflict": sum(
                int(r["b04_guard_triggered"]) for r in rows if r["slice"] != "clean"
            ),
            "b04_guard_trigger_runs_clean": sum(
                int(r["b04_guard_triggered"]) for r in rows if r["slice"] == "clean"
            ),
            "conflict_45": _agg_slice(q_conf),
            "conflict_mixed_24": _agg_slice(q_mixed),
            "conflict_text_only_21": _agg_slice(q_txt),
            "clean_15": _agg_slice(q_clean),
        }

    Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean human-readable Markdown report
    lines = [
        "# Batch B Diagnostics Report (B01–B04 on 60 Independent Unseen Videos × 5 Random Orders)",
        "",
        "> Executed with exact Stage 2e frozen weights (`tau=0.85`), strictly visible-content-only clustering (`A05`), and deduplicated subset caching.",
        "",
    ]
    for cname, label in [("unijev9b", "UniJev-9B"), ("omnijev4b", "OmniJev-4B")]:
        if cname not in summary:
            continue
        s = summary[cname]
        cf = s["conflict_45"]
        mx = s["conflict_mixed_24"]
        cl = s["clean_15"]
        lines += [
            f"## {label}",
            "",
            f"- **A05 Visible-only vs Legacy `text_repr` cluster exact partition match**: `{s['a05_visible_vs_legacy_exact_match_rate']*100:.1f}%` across {s['n_rows']} runs",
            f"- **B01 Telemetry**: `{json.dumps(s['b01_telemetry'])}`",
            f"- **B04 Reward-Guard Triggers**: Conflict `{s['b04_guard_trigger_runs_conflict']}/225`, Clean `{s['b04_guard_trigger_runs_clean']}/75`",
            "",
            "### B03 Equal-Budget & Simple-Rule Baselines + B02/B04 Counterfactuals (5-Seed Random Order)",
            "",
            "| Method | Conflict 45Q | Mixed 24Q | Clean 15Q | **v3 − Method (Conflict 45Q, 95% CI)** |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        disp_rows = [
            ("v3_arch_a", "**v3 Arch A (Original)**"),
            ("b02_v3_text_only", "B02: v3 Text-Only Delete"),
            ("b02_v3_visual_only", "B02: v3 Visual-Only Delete"),
            ("b04_v3_capped_greedy", "B04: v3 Capped-Greedy (Guard)"),
            ("b04_v3_fallback_full", "B04: v3 Fallback-Full on Guard"),
            ("drop_text", "Drop-Text"),
            ("full", "Full Input"),
            ("empty", "Empty Evidence (Q+Opts Only)"),
            ("b03_rand_same_count_mean", "B03: Random Same-Count (3-draw)"),
            ("b03_rand_same_mod_mean", "B03: Random Same-Modality-Count (3-draw)"),
            ("b03_dedup_keep_one", "B03: Simple Dedup (Keep-1/Cluster)"),
            ("b03_drop_all_multi", "B03: Drop All Multi-Seg Clusters (|c|>=2)"),
            ("b03_drop_largest_budget", "B03: Drop Largest Clusters (v3 Budget)"),
            ("b03_inf_lco_budget", "B03: LCO Influence Only (v3 Budget)"),
            ("b03_disc_folded_budget", "B03: Folded Discord Only (v3 Budget)"),
            ("static_v4b", "Static v4b"),
            ("static_v5", "Static v5"),
        ]
        for k, nm in disp_rows:
            if k == "v3_arch_a":
                ci_str = "---"
            else:
                d = cf["v3_minus_method_ci95"][k]
                ci_str = f"`{d['mean_diff']*100:+.1f} [{d['ci_low']*100:+.1f}, {d['ci_high']*100:+.1f}]`"
            lines.append(
                f"| {nm} | {cf['acc_rand5_mean'][k]*100:.1f}% | {mx['acc_rand5_mean'][k]*100:.1f}% | {cl['acc_rand5_mean'][k]*100:.1f}% | {ci_str} |"
            )
        lines.append("")

    Path(args.report_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.summary_json} and {args.report_md}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], default="unijev9b")
    parser.add_argument("--holdout_json", type=str, default=str(REPO_ROOT / "data/stage2e_independent_holdout_60.json"))
    parser.add_argument("--stage2e_jsonl", type=str, default="")
    parser.add_argument("--video_dir", type=str, default="")
    parser.add_argument("--subtitle_dir", type=str, default="")
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/batch_b_work")
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--b01_json", type=str, default="")
    parser.add_argument("--analyze_only", action="store_true")
    parser.add_argument("--unijev_jsonl", type=str, default=str(REPO_ROOT / "results/batch_b_unijev9b.jsonl"))
    parser.add_argument("--omnijev_jsonl", type=str, default=str(REPO_ROOT / "results/batch_b_omnijev4b.jsonl"))
    parser.add_argument("--unijev_b01", type=str, default=str(REPO_ROOT / "results/batch_b_b01_unijev9b.json"))
    parser.add_argument("--omnijev_b01", type=str, default=str(REPO_ROOT / "results/batch_b_b01_omnijev4b.json"))
    parser.add_argument("--summary_json", type=str, default=str(REPO_ROOT / "results/batch_b_diagnostics_summary.json"))
    parser.add_argument("--report_md", type=str, default=str(REPO_ROOT / "results/batch_b_diagnostics_report.md"))
    args = parser.parse_args()

    if args.analyze_only:
        analyze_batch_b(args)
    else:
        run_live_batch_b(args)


if __name__ == "__main__":
    main()
