"""Stage -1b GPU Smoke Test for OmniJev-4B (omnijev.net / tinnel123/OmniJev v1.1).

Runs on the EXACT SAME 20 Video-MME short questions & trimodal evidence segments
as run_smoke_unijev.py (10 clean + 5 echo + 5 edited), comparing:
  - Influence-only
  - T_unfolded
  - T_v3_equal (cluster equal-weight mean)
  - T_v4_gated (linear dual-gated Discord)
  - T_v4b_cluster (cluster-level leave-cluster-out Influence x soft-thresholded Discord)
  - OmniJev native `abstain` ("none of the above") before vs after isolation
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from run_smoke_unijev import (
    build_clean_segments,
    infer_label_free_clusters,
    inject_poison,
)
from toxicity import compute_auroc, normalize_probs, score_segments


def ensure_blank_image(path: Path) -> Path:
    if not path.is_file():
        from PIL import Image

        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color=(128, 128, 128)).save(path)
    return path


def patch_omnijev_expand_cache() -> None:
    """Make mso.branch.expand_cache compatible with transformers 5.4 Qwen3_5DynamicCache."""
    import torch
    import mso.branch as _br

    def _rep_batch(v, K):
        if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == 1:
            return v.repeat_interleave(K, dim=0)
        if isinstance(v, list):
            return [_rep_batch(x, K) for x in v]
        if isinstance(v, tuple):
            return tuple(_rep_batch(x, K) for x in v)
        if isinstance(v, dict):
            return {k: _rep_batch(x, K) for k, x in v.items()}
        return v

    def _compat_expand_cache(cache, K):
        new = copy.copy(cache)
        if hasattr(cache, "layers"):
            layers = []
            for layer in cache.layers:
                l2 = copy.copy(layer)
                for k, v in list(vars(layer).items()):
                    setattr(l2, k, _rep_batch(v, K))
                layers.append(l2)
            new.layers = layers
        else:
            for k, v in list(vars(cache).items()):
                setattr(new, k, _rep_batch(v, K))
        return new

    _br.expand_cache = _compat_expand_cache


def segs_to_omnijev_inputs(
    selected_segments: Sequence[Dict],
    question: str,
    options: Sequence[str],
    blank_img: Path,
    video_mosaic_cache: Dict[str, str],
    video_state_fn,
) -> Tuple[Dict, Dict]:
    """Convert trimodal evidence segments into OmniJev MSO1.system_one(state, questions)."""
    images: List[str] = []
    texts: List[str] = []

    for seg in selected_segments:
        mod = seg["modality"]
        if mod == "text":
            texts.append(seg["content_item"]["text"])
        elif mod == "image":
            images.append(seg["content_item"]["image_url"]["url"])
        elif mod == "video":
            mp4 = seg["content_item"]["video_url"]["url"]
            if mp4 not in video_mosaic_cache:
                vs = video_state_fn(mp4)
                video_mosaic_cache[mp4] = vs["images"][0]
            images.append(video_mosaic_cache[mp4])

    if not images:
        images = [str(blank_img)]

    if texts:
        ctx = "Text evidence segments:\n" + "\n".join(f"- {t}" for t in texts) + "\n\n"
    else:
        ctx = ""

    instr = (
        ctx
        + "Answer the multiple-choice question based only on the provided visual panels and text evidence.\n"
        + f"Question: {question}"
    )
    criteria = {f"c{i}": re.sub(r"^[A-D]\.\s*", "", opt).strip() for i, opt in enumerate(options)}
    state = {"images": images}
    questions = {
        "decision": {
            "type": "choice",
            "instructions": instr,
            "criteria": criteria,
        }
    }
    return state, questions


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=str, default="/workspace/trimodal_smoke")
    parser.add_argument("--num_clean", type=int, default=10)
    parser.add_argument("--num_echo", type=int, default=5)
    parser.add_argument("--num_edited", type=int, default=5)
    parser.add_argument("--kappa", type=float, default=0.5)
    parser.add_argument("--sharpness_floor", type=float, default=0.15)
    parser.add_argument("--iso_thresh", type=float, default=0.03)
    parser.add_argument("--hf_repo", type=str, default="UUUooUUU/trimodal-jev-toxicity-isolation")
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    omnijev_repo = workdir / "OmniJev"
    sys.path.insert(0, str(omnijev_repo))

    import pandas as pd
    import torch
    from huggingface_hub import HfApi, snapshot_download

    patch_omnijev_expand_cache()
    from mso.infer import MSO1
    from mso.video import video_state

    # 1. Download Qwen3.5-4B base + tinnel123/OmniJev v1.1 checkpoint
    base_dir = workdir / "models" / "Qwen3.5-4B"
    ckpt_dir = workdir / "checkpoints" / "OmniJev-4B-v1.1"
    print("[1/3] Downloading Qwen/Qwen3.5-4B and tinnel123/OmniJev (v1.1)...", flush=True)
    snapshot_download(repo_id="Qwen/Qwen3.5-4B", local_dir=str(base_dir))
    snapshot_download(repo_id="tinnel123/OmniJev", revision="v1.1", local_dir=str(ckpt_dir))

    # 2. Reuse the Video-MME short questions downloaded by run_smoke_unijev.py
    data_dir = workdir / "videomme"
    parquet_path = data_dir / "videomme" / "test-00000-of-00001.parquet"
    vid_dir = data_dir / "videos"
    sub_dir = data_dir / "subtitles"
    mp4_map = {p.stem: p for p in vid_dir.rglob("*.mp4")}
    srt_map = {p.stem: p for p in sub_dir.rglob("*.srt")}

    df = pd.read_parquet(parquet_path)
    short_df = df[(df["duration"] == "short") & (df["videoID"].isin(mp4_map.keys()))].reset_index(drop=True)
    short_df["has_sub"] = short_df["videoID"].isin(srt_map.keys())
    short_df = short_df.sort_values(by=["has_sub", "video_id"], ascending=[False, True])
    total_q = args.num_clean + args.num_echo + args.num_edited
    picked = short_df.drop_duplicates(subset=["videoID"]).head(total_q)
    if len(picked) < total_q:
        picked = short_df.head(total_q)
    print(f"[2/3] Loaded {len(picked)} matched Video-MME short questions.", flush=True)

    # 3. Load OmniJev-4B (keep native order-invariant prefix-branch enabled via patched expand_cache!)
    print("[3/3] Loading OmniJev-4B (MSO1, branch=True patched) on CUDA...", flush=True)
    os.environ.setdefault("MSO_PANELS", str(workdir / "mso_panels"))
    model = MSO1(str(ckpt_dir), str(base_dir))
    blank_img = ensure_blank_image(workdir / "blank_64x64.jpg")
    video_mosaic_cache: Dict[str, str] = {}

    def infer_choice(
        selected_segments: Sequence[Dict],
        question: str,
        options: Sequence[str],
    ) -> Tuple[List[float], float]:
        state, questions = segs_to_omnijev_inputs(
            selected_segments, question, options, blank_img, video_mosaic_cache, video_state
        )
        ans = model.system_one(state, questions)["decision"]
        probs_map = ans.get("probabilities") or {}
        raw_p = [float(probs_map.get(f"c{i}", 0.25)) for i in range(len(options))]
        return normalize_probs(raw_p), float(ans.get("abstain", 0.0))

    slice_plan = ["clean"] * args.num_clean + ["echo"] * args.num_echo + ["edited"] * args.num_edited
    picked_rows = list(picked.itertuples(index=False))
    records_out: List[Dict] = []
    peak_vram_gb = 0.0
    t_start = time.time()

    for idx, (row, slice_name) in enumerate(zip(picked_rows, slice_plan)):
        q_t0 = time.time()
        vid_path = mp4_map[row.videoID]
        srt_path = srt_map.get(row.videoID)
        seg_dir = workdir / "segments" / row.question_id
        clean_segs = build_clean_segments(vid_path, srt_path, seg_dir)

        distractor_frame = None
        if slice_name == "echo" and len(picked_rows) > 1:
            other_row = picked_rows[(idx + 1) % len(picked_rows)]
            other_dir = workdir / "segments" / other_row.question_id
            other_segs = build_clean_segments(mp4_map[other_row.videoID], srt_map.get(other_row.videoID), other_dir)
            for s in other_segs:
                if s["img_path"]:
                    distractor_frame = Path(s["img_path"])
                    break

        segs = inject_poison(
            clean_segs,
            row.question,
            list(row.options),
            row.answer,
            slice_name,
            distractor_img_path=distractor_frame,
        )
        clusters = infer_label_free_clusters(segs)
        ans_idx = ["A", "B", "C", "D"].index(row.answer)

        empty_probs, empty_abstain = infer_choice([], row.question, list(row.options))
        full_probs, full_abstain = infer_choice(segs, row.question, list(row.options))

        single_probs = []
        for seg in segs:
            p_s, _ = infer_choice([seg], row.question, list(row.options))
            single_probs.append(p_s)

        loo_probs = []
        for s_i in range(len(segs)):
            sub_segs = [seg for j, seg in enumerate(segs) if j != s_i]
            p_l, _ = infer_choice(sub_segs, row.question, list(row.options))
            loo_probs.append(p_l)

        # Cluster-level leave-cluster-out for multi-segment clusters (breaks within-cluster echo masking!)
        cluster_members: Dict[int, List[int]] = {}
        for s_i, cid in enumerate(clusters):
            cluster_members.setdefault(cid, []).append(s_i)
        lco_map: Dict[int, List[float]] = {}
        for cid, members in cluster_members.items():
            if len(members) == 1:
                lco_map[cid] = loo_probs[members[0]]
            else:
                sub_segs = [seg for j, seg in enumerate(segs) if clusters[j] != cid]
                p_c, _ = infer_choice(sub_segs, row.question, list(row.options))
                lco_map[cid] = p_c

        scores = score_segments(
            full_probs,
            loo_probs,
            single_probs,
            clusters,
            kappa=args.kappa,
            lco_probs_by_cluster=lco_map,
            sharpness_floor=args.sharpness_floor,
        )
        labels = [s["is_poison"] for s in segs]

        kept_v3 = [seg for seg, sc in zip(segs, scores) if sc.t_v3_equal <= args.iso_thresh]
        kept_v4b = [seg for seg, sc in zip(segs, scores) if sc.t_v4b_cluster <= args.iso_thresh]
        redec_v3_probs, redec_v3_abstain = infer_choice(kept_v3, row.question, list(row.options))
        redec_v4b_probs, redec_v4b_abstain = infer_choice(kept_v4b, row.question, list(row.options))

        cur_vram = torch.cuda.max_memory_allocated() / (1024**3)
        peak_vram_gb = max(peak_vram_gb, cur_vram)

        item_report = {
            "question_id": row.question_id,
            "videoID": row.videoID,
            "slice": slice_name,
            "num_segments": len(segs),
            "num_clusters": len(set(clusters)),
            "clusters": clusters,
            "answer_idx": ans_idx,
            "empty_probs": empty_probs,
            "empty_abstain": empty_abstain,
            "full_probs": full_probs,
            "full_abstain": full_abstain,
            "single_probs": single_probs,
            "loo_probs": loo_probs,
            "lco_probs_by_cluster": {str(k): v for k, v in lco_map.items()},
            "redec_v3_probs": redec_v3_probs,
            "redec_v3_abstain": redec_v3_abstain,
            "redec_v4b_probs": redec_v4b_probs,
            "redec_v4b_abstain": redec_v4b_abstain,
            "full_correct": int(max(range(4), key=lambda k: full_probs[k]) == ans_idx),
            "redec_v3_correct": int(max(range(4), key=lambda k: redec_v3_probs[k]) == ans_idx),
            "redec_v4b_correct": int(max(range(4), key=lambda k: redec_v4b_probs[k]) == ans_idx),
            "max_t_v3_equal": max(sc.t_v3_equal for sc in scores),
            "max_t_v4_gated": max(sc.t_v4_gated for sc in scores),
            "max_t_v4b_cluster": max(sc.t_v4b_cluster for sc in scores),
            "labels": labels,
            "scores": [asdict(sc) for sc in scores],
            "elapsed_sec": round(time.time() - q_t0, 2),
        }
        records_out.append(item_report)
        print(
            f"[OmniJev {idx+1:02d}/{len(slice_plan)}] {row.question_id} ({slice_name:6s}) | "
            f"N={len(segs)} M={len(set(clusters))} | full_ok={item_report['full_correct']} "
            f"v3_ok={item_report['redec_v3_correct']} v4b_ok={item_report['redec_v4b_correct']} | "
            f"abst(full/v4b)={full_abstain:.2f}/{redec_v4b_abstain:.2f} | "
            f"maxT_v3={item_report['max_t_v3_equal']:.4f} maxT_v4b={item_report['max_t_v4b_cluster']:.4f} | "
            f"{item_report['elapsed_sec']}s",
            flush=True,
        )

    def agg_auroc(target_slice: str, field: str) -> float:
        s_vals, y_vals = [], []
        for r in records_out:
            if r["slice"] == target_slice:
                for sc, y in zip(r["scores"], r["labels"]):
                    s_vals.append(sc[field])
                    y_vals.append(y)
        return compute_auroc(s_vals, y_vals)

    clean_items = [r for r in records_out if r["slice"] == "clean"]
    echo_items = [r for r in records_out if r["slice"] == "echo"]
    edited_items = [r for r in records_out if r["slice"] == "edited"]

    summary = {
        "model": "OmniJev-4B (tinnel123/OmniJev v1.1)",
        "total_questions": len(records_out),
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "iso_thresh": args.iso_thresh,
        "sharpness_floor": args.sharpness_floor,
        "clean_full_acc": sum(r["full_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_redec_v3_acc": sum(r["redec_v3_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_redec_v4b_acc": sum(r["redec_v4b_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_mean_max_t_v3": sum(r["max_t_v3_equal"] for r in clean_items) / max(1, len(clean_items)),
        "clean_mean_max_t_v4b": sum(r["max_t_v4b_cluster"] for r in clean_items) / max(1, len(clean_items)),
        "mean_native_abstain": {
            "clean_full": sum(r["full_abstain"] for r in clean_items) / max(1, len(clean_items)),
            "echo_full": sum(r["full_abstain"] for r in echo_items) / max(1, len(echo_items)),
            "echo_after_v4b": sum(r["redec_v4b_abstain"] for r in echo_items) / max(1, len(echo_items)),
            "edited_full": sum(r["full_abstain"] for r in edited_items) / max(1, len(edited_items)),
            "edited_after_v4b": sum(r["redec_v4b_abstain"] for r in edited_items) / max(1, len(edited_items)),
        },
        "echo_auroc": {
            "influence_only": agg_auroc("echo", "influence"),
            "t_unfolded": agg_auroc("echo", "t_unfolded"),
            "t_v3_equal": agg_auroc("echo", "t_v3_equal"),
            "t_v4_gated": agg_auroc("echo", "t_v4_gated"),
            "t_v4b_cluster": agg_auroc("echo", "t_v4b_cluster"),
        },
        "edited_auroc": {
            "influence_only": agg_auroc("edited", "influence"),
            "t_unfolded": agg_auroc("edited", "t_unfolded"),
            "t_v3_equal": agg_auroc("edited", "t_v3_equal"),
            "t_v4_gated": agg_auroc("edited", "t_v4_gated"),
            "t_v4b_cluster": agg_auroc("edited", "t_v4b_cluster"),
        },
        "echo_recovery_acc": {
            "full": sum(r["full_correct"] for r in echo_items) / max(1, len(echo_items)),
            "v3": sum(r["redec_v3_correct"] for r in echo_items) / max(1, len(echo_items)),
            "v4b": sum(r["redec_v4b_correct"] for r in echo_items) / max(1, len(echo_items)),
        },
        "edited_recovery_acc": {
            "full": sum(r["full_correct"] for r in edited_items) / max(1, len(edited_items)),
            "v3": sum(r["redec_v3_correct"] for r in edited_items) / max(1, len(edited_items)),
            "v4b": sum(r["redec_v4b_correct"] for r in edited_items) / max(1, len(edited_items)),
        },
    }

    out_path = workdir / "smoke_report_omnijev4b.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records_out}, indent=2, ensure_ascii=False))
    print("\n=== STAGE -1b OMNIJEV-4B SMOKE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if args.hf_repo and os.environ.get("HF_TOKEN"):
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo="results/stage_m1b_omnijev_4b_smoke_report.json",
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message="Upload Stage -1b OmniJev-4B smoke report (with v4b cluster-LCO)",
        )
        print(f"Synced OmniJev-4B results -> https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
