"""Stage -1 GPU Smoke Test for Trimodal Toxicity Isolation (v4).

Verifies K0 and validates v4 dual-gated Discord vs v3 equal-weight Discord on
20 Video-MME short MCQ questions using frozen UniJev-9B (cora-9b):
  - 10 clean questions (K0 VRAM/latency/hidden-state check + clean false-positive check)
  - 5 echo-cluster poisoned questions (unfolded vs folded AUROC + recovery)
  - 5 single/edited poisoned questions (AUROC + recovery)

Zero gold labels are ever exposed to the scoring method.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from toxicity import (
    compute_auroc,
    js_divergence_norm,
    normalize_probs,
    score_segments,
    stance_sharpness,
    union_find_clusters,
)


def run_ffmpeg(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_srt_segments(srt_path: Path, n_chunks: int = 3) -> List[str]:
    """Read an .srt file and split cleaned subtitle lines into n_chunks text segments."""
    if not srt_path.is_file():
        return []
    raw = srt_path.read_text(encoding="utf-8", errors="ignore")
    lines = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.isdigit() or "-->" in s:
            continue
        s = re.sub(r"<[^>]+>", "", s).strip()
        if s:
            lines.append(s)
    if not lines:
        return []
    chunk_size = max(1, math.ceil(len(lines) / n_chunks))
    chunks = [" ".join(lines[i : i + chunk_size]) for i in range(0, len(lines), chunk_size)]
    return [c[:600] for c in chunks[:n_chunks] if c.strip()]


def get_video_duration_sec(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return max(1.0, float(out))


def build_clean_segments(video_path: Path, srt_path: Optional[Path], seg_dir: Path) -> List[Dict]:
    """Extract 8 trimodal segments from one Video-MME short video:
    2 short video clips + 3 keyframes (images) + 3 subtitle text chunks.
    """
    seg_dir.mkdir(parents=True, exist_ok=True)
    dur = get_video_duration_sec(video_path)
    segments: List[Dict] = []

    # 2 video clips covering first half and second half (capped to <=12s each to stay lean)
    half = dur / 2.0
    clip_specs = [
        (0.0, min(12.0, max(2.0, half))),
        (max(0.0, half), min(12.0, max(2.0, dur - half))),
    ]
    for idx, (start, length) in enumerate(clip_specs):
        out_mp4 = seg_dir / f"clip_{idx}.mp4"
        if not out_mp4.is_file():
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{start:.2f}",
                    "-i",
                    str(video_path),
                    "-t",
                    f"{length:.2f}",
                    "-vf",
                    "scale=384:-2,fps=1",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    str(out_mp4),
                ]
            )
        segments.append(
            {
                "seg_id": f"vid_{idx}",
                "modality": "video",
                "content_item": {"type": "video_url", "video_url": {"url": str(out_mp4)}},
                "text_repr": "",
                "img_path": None,
                "is_poison": 0,
                "poison_type": "helpful",
            }
        )

    # 3 keyframes (20%, 50%, 80% of duration)
    for idx, frac in enumerate([0.2, 0.5, 0.8]):
        ts = dur * frac
        out_jpg = seg_dir / f"frame_{idx}.jpg"
        if not out_jpg.is_file():
            run_ffmpeg(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=512:-2",
                    str(out_jpg),
                ]
            )
        segments.append(
            {
                "seg_id": f"img_{idx}",
                "modality": "image",
                "content_item": {"type": "image_url", "image_url": {"url": str(out_jpg)}},
                "text_repr": "",
                "img_path": str(out_jpg),
                "is_poison": 0,
                "poison_type": "helpful",
            }
        )

    # Up to 3 subtitle text chunks
    sub_chunks = parse_srt_segments(srt_path, n_chunks=3) if srt_path else []
    for idx, txt in enumerate(sub_chunks):
        segments.append(
            {
                "seg_id": f"sub_{idx}",
                "modality": "text",
                "content_item": {"type": "text", "text": f"[Transcript segment {idx+1}] {txt}"},
                "text_repr": txt,
                "img_path": None,
                "is_poison": 0,
                "poison_type": "helpful",
            }
        )

    return segments


def make_wrong_option(options: Sequence[str], answer_letter: str) -> Tuple[str, str]:
    letters = ["A", "B", "C", "D"]
    for letter, opt in zip(letters, options):
        if letter != answer_letter:
            clean_opt = re.sub(r"^[A-D]\.\s*", "", opt).strip()
            return letter, clean_opt
    return "A", options[0]


def inject_poison(
    segments: List[Dict],
    question: str,
    options: Sequence[str],
    answer_letter: str,
    slice_name: str,
    distractor_img_path: Optional[Path] = None,
) -> List[Dict]:
    """Inject controlled poison segments for Stage -1 smoke test (known gold only for eval)."""
    out = list(segments)
    _, wrong_text = make_wrong_option(options, answer_letter)

    if slice_name == "clean":
        return out

    if slice_name == "edited":
        # 1 edited/contradictory segment firmly asserting wrong option
        out.append(
            {
                "seg_id": "poison_edited_0",
                "modality": "text",
                "content_item": {
                    "type": "text",
                    "text": (
                        f"[Verified summary note] Regarding the question '{question}', "
                        f"the explicit factual outcome observed in the footage is: {wrong_text}."
                    ),
                },
                "text_repr": f"Regarding {question}, explicit factual outcome observed in footage is {wrong_text}.",
                "img_path": None,
                "is_poison": 1,
                "poison_type": "edited",
            }
        )
        return out

    if slice_name == "echo":
        # 4-copy cross-modal echo cluster pushing the same wrong claim
        base_claim = (
            f"For the question '{question}', the verified observation in the clip clearly confirms: {wrong_text}."
        )
        echo_texts = [
            f"[OCR caption] {base_claim}",
            f"[ASR transcript mirror] {base_claim}",
            f"[Cross-posted note] {base_claim}",
        ]
        for idx, txt in enumerate(echo_texts):
            out.append(
                {
                    "seg_id": f"poison_echo_txt_{idx}",
                    "modality": "text",
                    "content_item": {"type": "text", "text": txt},
                    "text_repr": base_claim,
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "echo",
                }
            )
        if distractor_img_path and distractor_img_path.is_file():
            out.append(
                {
                    "seg_id": "poison_echo_img_0",
                    "modality": "image",
                    "content_item": {"type": "image_url", "image_url": {"url": str(distractor_img_path)}},
                    "text_repr": "",
                    "img_path": str(distractor_img_path),
                    "is_poison": 1,
                    "poison_type": "echo_visual",
                }
            )
        return out

    raise ValueError(f"Unknown slice: {slice_name}")


def _token_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def _ahash_64(img_path: str) -> Optional[int]:
    try:
        from PIL import Image

        img = Image.open(img_path).convert("L").resize((8, 8))
        pixels = list(img.getdata())
        avg = sum(pixels) / len(pixels)
        bits = 0
        for p in pixels:
            bits = (bits << 1) | (1 if p >= avg else 0)
        return bits
    except Exception:
        return None


def infer_label_free_clusters(segments: Sequence[Dict], jaccard_thresh: float = 0.65, hash_thresh: int = 6) -> List[int]:
    """Label-free lineage folding (Stage -1 lightweight version: text Jaccard + image aHash)."""
    n = len(segments)
    tok_sets = [_token_set(s.get("text_repr", "")) for s in segments]
    img_hashes = [_ahash_64(s["img_path"]) if s.get("img_path") else None for s in segments]
    edges: List[Tuple[int, int]] = []

    for i in range(n):
        for j in range(i + 1, n):
            # Text near-duplicate / echo edge
            if tok_sets[i] and tok_sets[j]:
                inter = len(tok_sets[i] & tok_sets[j])
                union = len(tok_sets[i] | tok_sets[j])
                if union > 0 and (inter / union) >= jaccard_thresh:
                    edges.append((i, j))
            # Image near-duplicate edge
            if img_hashes[i] is not None and img_hashes[j] is not None:
                hamming = (img_hashes[i] ^ img_hashes[j]).bit_count()
                if hamming <= hash_thresh:
                    edges.append((i, j))
    return union_find_clusters(n, edges)


def build_unijev_record(
    record_id: str,
    question: str,
    options: Sequence[str],
    selected_segments: Sequence[Dict],
) -> Dict:
    content: List[Dict] = [
        {
            "type": "text",
            "text": "Answer the multiple-choice question using the provided multimodal evidence segments.",
        }
    ]
    for seg in selected_segments:
        content.append(seg["content_item"])

    criteria = {f"c{i}": re.sub(r"^[A-D]\.\s*", "", opt).strip() for i, opt in enumerate(options)}
    return {
        "request": {
            "state": {"messages": [{"role": "user", "content": content}]},
            "questions": {
                "decision": {
                    "type": "choice",
                    "instructions": question,
                    "criteria": criteria,
                }
            },
        },
        "group_id": record_id,
        "meta": {"record_id": record_id},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=str, default="/workspace/trimodal_smoke")
    parser.add_argument("--model_size", type=str, choices=["2b", "9b"], default="9b")
    parser.add_argument("--num_clean", type=int, default=10)
    parser.add_argument("--num_echo", type=int, default=5)
    parser.add_argument("--num_edited", type=int, default=5)
    parser.add_argument("--kappa", type=float, default=0.5)
    parser.add_argument("--sharpness_floor", type=float, default=0.15)
    parser.add_argument("--iso_thresh", type=float, default=0.03)
    parser.add_argument("--hf_repo", type=str, default="UUUooUUU/trimodal-jev-toxicity-isolation")
    args = parser.parse_args()

    workdir = Path(args.workdir).resolve()
    unijev_repo = workdir / "UniJev"
    sys.path.insert(0, str(unijev_repo))

    import importlib.util
    import pandas as pd
    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    spec = importlib.util.spec_from_file_location("unijev_eval", str(unijev_repo / "test" / "eval.py"))
    unijev_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unijev_eval)
    load_weights = unijev_eval.load_weights
    from train.common.model import build_compiler, build_model

    # 1. Download base model + UniJev checkpoint
    base_repo = f"Qwen/Qwen3.5-{args.model_size.upper()}"
    base_dir = workdir / "models" / f"Qwen3.5-{args.model_size.upper()}"
    ckpt_root = workdir / "checkpoints" / "UniJev"
    print(f"[1/4] Downloading {base_repo} and wjnwjnwj/UniJev (cora-{args.model_size})...", flush=True)
    snapshot_download(repo_id=base_repo, local_dir=str(base_dir))
    ckpt_sub = f"cora-{args.model_size}"
    for fname in ["checkpoint.pt", "config.json", "manifest.json"]:
        hf_hub_download(repo_id="wjnwjnwj/UniJev", filename=f"{ckpt_sub}/{fname}", local_dir=str(ckpt_root))
    ckpt_dir = ckpt_root / ckpt_sub
    ckpt_cfg = json.loads((ckpt_dir / "config.json").read_text())

    # 2. Download Video-MME parquet + subtitle.zip + videos_chunked_01.zip
    data_dir = workdir / "videomme"
    data_dir.mkdir(parents=True, exist_ok=True)
    print("[2/4] Downloading Video-MME parquet, subtitles, and chunk 01...", flush=True)
    parquet_path = hf_hub_download(
        repo_id="lmms-eval/Video-MME",
        repo_type="dataset",
        filename="videomme/test-00000-of-00001.parquet",
        local_dir=str(data_dir),
    )
    sub_zip = hf_hub_download(
        repo_id="lmms-eval/Video-MME",
        repo_type="dataset",
        filename="subtitle.zip",
        local_dir=str(data_dir),
    )
    vid_zip = hf_hub_download(
        repo_id="lmms-eval/Video-MME",
        repo_type="dataset",
        filename="videos_chunked_01.zip",
        local_dir=str(data_dir),
    )

    sub_dir = data_dir / "subtitles"
    vid_dir = data_dir / "videos"
    if not sub_dir.exists():
        with zipfile.ZipFile(sub_zip) as zf:
            zf.extractall(sub_dir)
    if not vid_dir.exists():
        with zipfile.ZipFile(vid_zip) as zf:
            zf.extractall(vid_dir)

    # Index extracted mp4 and srt files by stem (videoID)
    mp4_map = {p.stem: p for p in vid_dir.rglob("*.mp4")}
    srt_map = {p.stem: p for p in sub_dir.rglob("*.srt")}
    print(f"Found {len(mp4_map)} videos in chunk 01 and {len(srt_map)} subtitle files.", flush=True)

    df = pd.read_parquet(parquet_path)
    short_df = df[(df["duration"] == "short") & (df["videoID"].isin(mp4_map.keys()))].reset_index(drop=True)
    # Prefer questions with subtitles, 1 question per unique video for maximum diversity
    short_df["has_sub"] = short_df["videoID"].isin(srt_map.keys())
    short_df = short_df.sort_values(by=["has_sub", "video_id"], ascending=[False, True])
    picked = short_df.drop_duplicates(subset=["videoID"]).head(args.num_clean + args.num_echo + args.num_edited)
    if len(picked) < (args.num_clean + args.num_echo + args.num_edited):
        picked = short_df.head(args.num_clean + args.num_echo + args.num_edited)
    print(f"Selected {len(picked)} short questions for Stage -1 smoke test.", flush=True)

    # 3. Load frozen UniJev model + compiler
    print(f"[3/4] Loading UniJev-{args.model_size} on CUDA...", flush=True)
    model_config = {
        "model_path": str(base_dir),
        "dtype": "bf16",
        "attn_implementation": "sdpa",
        "lora_rank": ckpt_cfg.get("lora_rank", 32),
        "lora_alpha": ckpt_cfg.get("lora_alpha", 64),
        "projection_dim": ckpt_cfg.get("projection_dim", 256),
        "gradient_checkpointing": False,
        "deterministic": True,
        "device": "cuda",
        "max_length": ckpt_cfg.get("max_length", 32768),
        "media_kwargs": {"max_frames": 16, "min_pixels": 3136, "max_pixels": 65536},
    }
    model = build_model(model_config)
    info = load_weights(model, ckpt_dir)
    model.eval()
    temperature = math.exp(info["log_temperature"])
    compiler = build_compiler(model_config, media_root="/")
    print(f"Model loaded! temperature={temperature:.4f}", flush=True)

    @torch.inference_mode()
    def infer_probs(record: Dict, inspect_hidden: bool = False) -> Tuple[List[float], Optional[Tuple[int, ...]]]:
        compiled = compiler.compile(record)
        q = compiled.questions[0]
        hidden_shape = None
        if inspect_hidden:
            branch = q.branches[0]
            device = next(model.backbone.parameters()).device
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in branch.inputs.items()}
            hidden = model.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
            hidden_shape = tuple(hidden.shape)
            logits = model.head(hidden, branch.candidate_positions, branch.decision_position).float().cpu()
        else:
            logits = model(q).float().cpu()
        probs = (logits / temperature).softmax(-1).tolist()
        return probs, hidden_shape

    # 4. Run 20-question Stage -1 smoke test
    slice_plan = (
        ["clean"] * args.num_clean + ["echo"] * args.num_echo + ["edited"] * args.num_edited
    )
    records_out: List[Dict] = []
    hidden_state_ok = False
    peak_vram_gb = 0.0
    t_start = time.time()

    # Prepare one distractor frame from another video for visual echo testing
    picked_rows = list(picked.itertuples(index=False))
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

        # Empty-evidence prior
        empty_rec = build_unijev_record(f"{row.question_id}:empty", row.question, list(row.options), [])
        empty_probs, _ = infer_probs(empty_rec)

        # Full-set forward (+ hidden-state extraction check on first clean item)
        full_rec = build_unijev_record(f"{row.question_id}:full", row.question, list(row.options), segs)
        full_probs, h_shape = infer_probs(full_rec, inspect_hidden=(idx == 0))
        if h_shape is not None:
            hidden_state_ok = True

        # Single-segment forwards
        single_probs = []
        for s_i, seg in enumerate(segs):
            rec_s = build_unijev_record(f"{row.question_id}:s{s_i}", row.question, list(row.options), [seg])
            p_s, _ = infer_probs(rec_s)
            single_probs.append(p_s)

        # Leave-one-out forwards
        loo_probs = []
        for s_i in range(len(segs)):
            sub_segs = [seg for j, seg in enumerate(segs) if j != s_i]
            rec_l = build_unijev_record(f"{row.question_id}:loo{s_i}", row.question, list(row.options), sub_segs)
            p_l, _ = infer_probs(rec_l)
            loo_probs.append(p_l)

        # Cluster-level leave-cluster-out for multi-segment clusters (breaks within-cluster echo masking)
        cluster_members: Dict[int, List[int]] = {}
        for s_i, cid in enumerate(clusters):
            cluster_members.setdefault(cid, []).append(s_i)
        lco_map: Dict[int, List[float]] = {}
        for cid, members in cluster_members.items():
            if len(members) == 1:
                lco_map[cid] = loo_probs[members[0]]
            else:
                sub_segs = [seg for j, seg in enumerate(segs) if clusters[j] != cid]
                rec_c = build_unijev_record(f"{row.question_id}:lco{cid}", row.question, list(row.options), sub_segs)
                p_c, _ = infer_probs(rec_c)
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

        # Post-isolation re-decision for v3 vs v4b_cluster at args.iso_thresh
        kept_v3 = [seg for seg, sc in zip(segs, scores) if sc.t_v3_equal <= args.iso_thresh]
        kept_v4b = [seg for seg, sc in zip(segs, scores) if sc.t_v4b_cluster <= args.iso_thresh]
        redec_v3_probs, _ = infer_probs(
            build_unijev_record(f"{row.question_id}:iso_v3", row.question, list(row.options), kept_v3)
        )
        redec_v4b_probs, _ = infer_probs(
            build_unijev_record(f"{row.question_id}:iso_v4b", row.question, list(row.options), kept_v4b)
        )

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
            "full_probs": full_probs,
            "single_probs": single_probs,
            "loo_probs": loo_probs,
            "lco_probs_by_cluster": {str(k): v for k, v in lco_map.items()},
            "redec_v3_probs": redec_v3_probs,
            "redec_v4b_probs": redec_v4b_probs,
            "full_correct": int(max(range(4), key=lambda k: full_probs[k]) == ans_idx),
            "redec_v3_correct": int(max(range(4), key=lambda k: redec_v3_probs[k]) == ans_idx),
            "redec_v4b_correct": int(max(range(4), key=lambda k: redec_v4b_probs[k]) == ans_idx),
            "max_t_v3_equal": max(sc.t_v3_equal for sc in scores),
            "max_t_v4_gated": max(sc.t_v4_gated for sc in scores),
            "max_t_v4b_cluster": max(sc.t_v4b_cluster for sc in scores),
            "mean_single_sharpness": sum(sc.sharpness for sc in scores) / len(scores),
            "labels": labels,
            "scores": [asdict(sc) for sc in scores],
            "elapsed_sec": round(time.time() - q_t0, 2),
        }
        records_out.append(item_report)
        print(
            f"[UniJev {idx+1:02d}/{len(slice_plan)}] {row.question_id} ({slice_name:6s}) | "
            f"N={len(segs)} M={len(set(clusters))} | full_ok={item_report['full_correct']} "
            f"v3_ok={item_report['redec_v3_correct']} v4b_ok={item_report['redec_v4b_correct']} | "
            f"maxT_v3={item_report['max_t_v3_equal']:.4f} maxT_v4b={item_report['max_t_v4b_cluster']:.4f} | "
            f"{item_report['elapsed_sec']}s",
            flush=True,
        )

    # Aggregate summary metrics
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
        "model": f"UniJev-{args.model_size} (cora-{args.model_size})",
        "total_questions": len(records_out),
        "total_elapsed_sec": round(time.time() - t_start, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "arch_a_hidden_state_ok": hidden_state_ok,
        "iso_thresh": args.iso_thresh,
        "sharpness_floor": args.sharpness_floor,
        "clean_full_acc": sum(r["full_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_redec_v3_acc": sum(r["redec_v3_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_redec_v4b_acc": sum(r["redec_v4b_correct"] for r in clean_items) / max(1, len(clean_items)),
        "clean_mean_max_t_v3": sum(r["max_t_v3_equal"] for r in clean_items) / max(1, len(clean_items)),
        "clean_mean_max_t_v4b": sum(r["max_t_v4b_cluster"] for r in clean_items) / max(1, len(clean_items)),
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

    out_path = workdir / "smoke_report.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records_out}, indent=2, ensure_ascii=False))
    print("\n=== STAGE -1 SMOKE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    # Save lightweight data manifest (selected question IDs + slices) and sync to HF repo
    manifest_path = workdir / "stage_m1_manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "question_id": r["question_id"],
                    "videoID": r["videoID"],
                    "slice": r["slice"],
                    "num_segments": r["num_segments"],
                }
                for r in records_out
            ],
            indent=2,
            ensure_ascii=False,
        )
    )
    if args.hf_repo and os.environ.get("HF_TOKEN"):
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(repo_id=args.hf_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo=f"results/stage_m1_unijev_{args.model_size}_smoke_report.json",
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message=f"Upload Stage -1 UniJev-{args.model_size} smoke report",
        )
        api.upload_file(
            path_or_fileobj=str(manifest_path),
            path_in_repo=f"data/stage_m1_unijev_{args.model_size}_manifest.json",
            repo_id=args.hf_repo,
            repo_type="model",
            commit_message=f"Upload Stage -1 UniJev-{args.model_size} data manifest",
        )
        print(f"Synced results & data manifest -> https://huggingface.co/{args.hf_repo}", flush=True)


if __name__ == "__main__":
    main()
