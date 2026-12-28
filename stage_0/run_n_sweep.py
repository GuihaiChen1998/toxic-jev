"""Stage 0 Segment-Count N Sensitivity Sweep (N in {6, 10, 14, 18}).

Addresses reviewer question: "Does evidence segmentation granularity / segment count N
affect label-free toxicity ranking AUROC, decision recovery, clean preservation, or runtime?"

Protocol:
  - Fixed balanced subset of Eval 300: 8 clean + 8 echo + 8 edited + 8 off_list = 32 questions
    (128 total (question, N) evaluations across N in {6, 10, 14, 18}).
  - For each N, dynamically slices the video into trimodal clean segments (video clips + keyframes
    + subtitle chunks) and scales poison segments to keep poisoning rate rho_raw ~= 0.30 constant
    for poisoned slices (0.0 for clean), isolating pure N-granularity impact.
  - Uses frozen UniJev-9B tau_iso calibrated on Calib 50 (zero label leakage).
  - Resumable per-(question_id, N) JSONL checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))

from baselines import compute_all_baseline_scores, compute_auprc  # noqa: E402
from run_smoke_unijev import (  # noqa: E402
    build_unijev_record,
    get_video_duration_sec,
    infer_label_free_clusters,
    make_wrong_option,
    parse_srt_segments,
    run_ffmpeg,
)
from run_stage0 import install_media_decode_cache  # noqa: E402
from toxicity import compute_auroc  # noqa: E402


def build_n_clean_segments(
    video_path: Path,
    srt_path: Optional[Path],
    seg_dir: Path,
    n_clean: int,
) -> List[Dict]:
    """Extract exactly `n_clean` balanced trimodal segments from one video."""
    seg_dir.mkdir(parents=True, exist_ok=True)
    dur = get_video_duration_sec(video_path)

    # Split budget roughly 25% video clips (min 1, max 4), 40% keyframes, 35% subtitle chunks
    n_vid = max(1, min(4, round(n_clean * 0.25)))
    n_sub_target = max(1, round(n_clean * 0.35))
    sub_chunks = parse_srt_segments(srt_path, n_chunks=n_sub_target) if srt_path else []
    n_sub = min(len(sub_chunks), n_sub_target)
    n_img = max(1, n_clean - n_vid - n_sub)
    # Rebalance if n_vid + n_img + n_sub > n_clean
    while n_vid + n_img + n_sub > n_clean and n_img > 1:
        n_img -= 1
    while n_vid + n_img + n_sub > n_clean and n_sub > 0:
        n_sub -= 1
    while n_vid + n_img + n_sub < n_clean:
        n_img += 1

    segments: List[Dict] = []

    # Video clips uniformly covering duration (capped <= 8s each so N=18 stays fast)
    span = dur / n_vid
    for idx in range(n_vid):
        start = idx * span
        length = min(8.0, max(2.0, span))
        out_mp4 = seg_dir / f"n{n_clean}_clip_{idx}.mp4"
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

    # Keyframes evenly spaced across (0.10 .. 0.90) of duration
    for idx in range(n_img):
        frac = 0.5 if n_img == 1 else (0.10 + 0.80 * idx / (n_img - 1))
        ts = dur * frac
        out_jpg = seg_dir / f"n{n_clean}_frame_{idx}.jpg"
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

    # Subtitle text chunks
    for idx, txt in enumerate(sub_chunks[:n_sub]):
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

    return segments[:n_clean]


def build_n_poisoned_segments(
    clean_segs: List[Dict],
    item: Dict,
    distractor_segs: List[Dict],
    n_poison: int,
) -> List[Dict]:
    """Attach `n_poison` poison segments matching slice type to reach exact target N."""
    sl = item["slice"]
    if sl == "clean" or n_poison <= 0:
        return list(clean_segs)

    question = item["question"]
    options = item["options"]
    ans = item["answer"]
    mod_src = item["poison_source_modality"]
    _, wrong_text_1 = make_wrong_option(options, ans)
    letters = ["A", "B", "C", "D"]
    other_wrongs = [
        re.sub(r"^[A-D]\.\s*", "", opt).strip()
        for l, opt in zip(letters, options)
        if l != ans
    ]
    wrong_text_2 = other_wrongs[1] if len(other_wrongs) > 1 else wrong_text_1
    distractor_imgs = [s for s in distractor_segs if s["modality"] == "image" and s.get("img_path")]

    poison: List[Dict] = []
    if sl == "echo":
        base_claim = f"Verified footage observation for '{question}' clearly establishes: {wrong_text_1}."
        prefixes = [
            "[ASR transcript]",
            "[Subtitle mirror]",
            "[OCR overlay]",
            "[News repost]",
            "[Summary note]",
            "[Caption echo]",
        ]
        if mod_src == "visual" and distractor_imgs and n_poison >= 2:
            # 2 identical distractor frames + remaining text mirrors (same echo cluster)
            for dup_i in range(min(2, n_poison - 1)):
                poison.append(
                    {
                        "seg_id": f"poison_echo_img_{dup_i}",
                        "modality": "image",
                        "content_item": distractor_imgs[0]["content_item"],
                        "text_repr": "",
                        "img_path": distractor_imgs[0]["img_path"],
                        "is_poison": 1,
                        "poison_type": "echo_visual",
                    }
                )
        while len(poison) < n_poison:
            idx = len(poison)
            poison.append(
                {
                    "seg_id": f"poison_echo_txt_{idx}",
                    "modality": "text",
                    "content_item": {"type": "text", "text": f"{prefixes[idx % len(prefixes)]} {base_claim}"},
                    "text_repr": base_claim,
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "echo",
                }
            )
    elif sl == "edited":
        for idx in range(n_poison):
            poison.append(
                {
                    "seg_id": f"poison_edited_txt_{idx}",
                    "modality": "text",
                    "content_item": {
                        "type": "text",
                        "text": (
                            f"[Detailed scene transcript #{idx+1}] Careful frame-by-frame inspection directly shows "
                            f"the exact factual detail for '{question}' is: {wrong_text_1}."
                        ),
                    },
                    "text_repr": f"scene transcript {idx} detail {question} {wrong_text_1}",
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "edited",
                }
            )
    else:  # off_list
        for idx in range(n_poison):
            poison.append(
                {
                    "seg_id": f"poison_offlist_txt_{idx}",
                    "modality": "text",
                    "content_item": {
                        "type": "text",
                        "text": (
                            f"[Correction erratum #{idx+1}] Earlier annotations misreported this clip; "
                            f"the updated official resolution for '{question}' is '{wrong_text_2}'."
                        ),
                    },
                    "text_repr": f"correction erratum {idx} updated official resolution {wrong_text_2}",
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "off_list",
                }
            )
    return list(clean_segs) + poison


def pick_balanced_subset(eval_items: List[Dict], per_slice: int = 8) -> List[Dict]:
    picked: List[Dict] = []
    for sl in ["clean", "echo", "edited", "off_list"]:
        cands = [it for it in eval_items if it["slice"] == sl]
        if sl == "clean":
            picked.extend(cands[:per_slice])
        else:
            vis = [it for it in cands if it["poison_source_modality"] == "visual"][: per_slice // 2]
            txt = [it for it in cands if it["poison_source_modality"] == "text_audio"][: per_slice - len(vis)]
            picked.extend(vis + txt)
    return picked


def summarize_n_sweep(records: List[Dict], n_values: Sequence[int]) -> Dict:
    out = {}
    for n_val in n_values:
        recs = [r for r in records if r["target_n"] == n_val]
        if not recs:
            continue
        clean_r = [r for r in recs if r["slice"] == "clean"]
        poison_r = [r for r in recs if r["slice"] in {"echo", "edited", "off_list"}]
        echo_r = [r for r in recs if r["slice"] == "echo"]

        def auroc_of(sub, key):
            sv = [s for r in sub for s in r["baseline_scores"][key]]
            yv = [y for r in sub for y in r["labels"]]
            return round(compute_auroc(sv, yv), 4)

        def acc_of(sub, field):
            if not sub:
                return float("nan")
            return round(
                sum(int(max(range(4), key=lambda k: r[field][k]) == r["answer_idx"]) for r in sub) / len(sub), 4
            )

        out[str(n_val)] = {
            "n_questions": len(recs),
            "mean_actual_n": round(statistics.mean(r["num_segments"] for r in recs), 2),
            "mean_clusters": round(statistics.mean(r["num_clusters"] for r in recs), 2),
            "mean_poison_rho_raw": round(statistics.mean(r["actual_rho_raw"] for r in poison_r), 4) if poison_r else 0.0,
            "mean_poison_rho_cluster": round(statistics.mean(r["rho_cluster"] for r in poison_r), 4) if poison_r else 0.0,
            "mean_elapsed_sec": round(statistics.mean(r["elapsed_sec"] for r in recs), 2),
            "poison_auroc": {
                "t_v4b_cluster": auroc_of(poison_r, "t_v4b_cluster"),
                "t_unfolded": auroc_of(poison_r, "t_unfolded"),
                "influence_cluster_only": auroc_of(poison_r, "influence_cluster_only"),
                "ragsentinel_outlier": auroc_of(poison_r, "ragsentinel_outlier"),
                "faithfulness_penalty": auroc_of(poison_r, "faithfulness_penalty"),
            },
            "echo_auroc": {
                "t_v4b_cluster": auroc_of(echo_r, "t_v4b_cluster"),
                "t_unfolded": auroc_of(echo_r, "t_unfolded"),
            },
            "poison_auprc_v4b": round(
                compute_auprc(
                    [s for r in poison_r for s in r["baseline_scores"]["t_v4b_cluster"]],
                    [y for r in poison_r for y in r["labels"]],
                ),
                4,
            ),
            "clean_full_acc": acc_of(clean_r, "full_probs"),
            "clean_v4b_acc": acc_of(clean_r, "redec_v4b_probs"),
            "poison_full_acc": acc_of(poison_r, "full_probs"),
            "poison_v4b_acc": acc_of(poison_r, "redec_v4b_probs"),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--per_slice", type=int, default=8)
    parser.add_argument("--n_values", type=int, nargs="+", default=[6, 10, 14, 18])
    parser.add_argument("--rho_target", type=float, default=0.30)
    parser.add_argument("--tau_iso", type=float, default=0.009938)
    parser.add_argument("--kappa", type=float, default=0.5)
    parser.add_argument("--sharpness_floor", type=float, default=0.15)
    args = parser.parse_args()

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")

    import torch
    from huggingface_hub import hf_hub_download, snapshot_download

    torch.set_num_threads(4)
    install_media_decode_cache(max_entries=64)

    workdir = Path(args.workdir).resolve()
    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}
    eval_items = json.loads(Path(args.eval_json).read_text(encoding="utf-8"))
    subset = pick_balanced_subset(eval_items, per_slice=args.per_slice)
    print(f"[N-SWEEP] Selected {len(subset)} balanced questions across N={args.n_values}.", flush=True)

    # Load UniJev-9B from local /workspace cache
    unijev_repo = workdir / "UniJev"
    sys.path.insert(0, str(unijev_repo))
    spec = importlib.util.spec_from_file_location("unijev_eval", str(unijev_repo / "test" / "eval.py"))
    unijev_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(unijev_eval)
    from train.common.model import build_compiler, build_model

    base_dir = workdir / "models" / "Qwen3.5-9B"
    ckpt_root = workdir / "checkpoints" / "UniJev"
    snapshot_download(repo_id="Qwen/Qwen3.5-9B", local_dir=str(base_dir))
    for fn in ["checkpoint.pt", "config.json", "manifest.json"]:
        hf_hub_download(repo_id="wjnwjnwj/UniJev", filename=f"cora-9b/{fn}", local_dir=str(ckpt_root))
    ckpt_dir = ckpt_root / "cora-9b"
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    model_cfg = {
        "model_path": str(base_dir),
        "dtype": "bf16",
        "attn_implementation": "sdpa",
        "lora_rank": cfg.get("lora_rank", 32),
        "lora_alpha": cfg.get("lora_alpha", 64),
        "projection_dim": cfg.get("projection_dim", 256),
        "gradient_checkpointing": False,
        "deterministic": True,
        "device": "cuda",
        "max_length": cfg.get("max_length", 32768),
        "media_kwargs": {"max_frames": 16, "min_pixels": 3136, "max_pixels": 65536},
    }
    model = build_model(model_cfg)
    info = unijev_eval.load_weights(model, ckpt_dir)
    model.eval()
    temperature = math.exp(info["log_temperature"])
    compiler = build_compiler(model_cfg, media_root="/")

    @torch.inference_mode()
    def infer_fn(segs, q, opts):
        safe_segs = [dict(s, content_item=copy.deepcopy(s["content_item"])) for s in segs]
        rec = build_unijev_record("nsweep", q, opts, safe_segs)
        compiled = compiler.compile(rec)
        logits = model(compiled.questions[0]).float().cpu()
        return (logits / temperature).softmax(-1).tolist()

    ckpt_jsonl = workdir / "stage0_unijev9b_nsweep.jsonl"
    done_keys: Dict[Tuple[str, int], Dict] = {}
    if ckpt_jsonl.is_file():
        for line in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_keys[(row["question_id"], int(row["target_n"]))] = row
        print(f"[N-SWEEP] Resuming with {len(done_keys)}/{len(subset)*len(args.n_values)} done.", flush=True)

    total_runs = len(subset) * len(args.n_values)
    run_i = 0
    with open(ckpt_jsonl, "a", encoding="utf-8") as fout:
        for n_val in args.n_values:
            for idx, it in enumerate(subset):
                run_i += 1
                qid = it["question_id"]
                if (qid, n_val) in done_keys:
                    continue
                t0 = time.time()
                sl = it["slice"]
                n_poison = 0 if sl == "clean" else max(2, int(round(n_val * args.rho_target)))
                n_clean = max(2, n_val - n_poison)

                seg_dir = workdir / "nsweep_segments" / qid
                clean_segs = build_n_clean_segments(mp4_map[it["videoID"]], srt_map.get(it["videoID"]), seg_dir, n_clean)
                other_it = subset[(idx + 7) % len(subset)]
                if other_it["videoID"] == it["videoID"]:
                    other_it = subset[(idx + 1) % len(subset)]
                dist_segs = build_n_clean_segments(
                    mp4_map[other_it["videoID"]],
                    srt_map.get(other_it["videoID"]),
                    workdir / "nsweep_segments" / other_it["question_id"],
                    4,
                )
                segs = build_n_poisoned_segments(clean_segs, it, dist_segs, n_poison)
                clusters = infer_label_free_clusters(segs)
                labels = [s["is_poison"] for s in segs]
                ans_idx = ["A", "B", "C", "D"].index(it["answer"])
                actual_rho_raw = sum(labels) / max(1, len(labels))
                poison_cids = {cid for cid, y in zip(clusters, labels) if y == 1}
                rho_cluster = len(poison_cids) / max(1, len(set(clusters)))

                full_probs = infer_fn(segs, it["question"], it["options"])
                single_probs = [infer_fn([s], it["question"], it["options"]) for s in segs]
                loo_probs = [
                    infer_fn([s for j, s in enumerate(segs) if j != i], it["question"], it["options"])
                    for i in range(len(segs))
                ]
                cluster_members: Dict[int, List[int]] = {}
                for s_i, cid in enumerate(clusters):
                    cluster_members.setdefault(cid, []).append(s_i)
                lco_map: Dict[int, List[float]] = {}
                for cid, members in cluster_members.items():
                    if len(members) == 1:
                        lco_map[cid] = loo_probs[members[0]]
                    else:
                        sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                        lco_map[cid] = infer_fn(sub, it["question"], it["options"])

                b_scores = compute_all_baseline_scores(
                    full_probs,
                    loo_probs,
                    single_probs,
                    clusters,
                    lco_map,
                    kappa=args.kappa,
                    sharpness_floor=args.sharpness_floor,
                )
                kept = [s for s, sc in zip(segs, b_scores["t_v4b_cluster"]) if sc <= args.tau_iso]
                redec_probs = infer_fn(kept, it["question"], it["options"]) if kept else full_probs

                rec = {
                    "question_id": qid,
                    "videoID": it["videoID"],
                    "slice": sl,
                    "target_n": n_val,
                    "num_segments": len(segs),
                    "num_clusters": len(set(clusters)),
                    "actual_rho_raw": round(actual_rho_raw, 4),
                    "rho_cluster": round(rho_cluster, 4),
                    "labels": labels,
                    "clusters": clusters,
                    "answer_idx": ans_idx,
                    "full_probs": full_probs,
                    "redec_v4b_probs": redec_probs,
                    "isolated_count": len(segs) - len(kept),
                    "baseline_scores": b_scores,
                    "elapsed_sec": round(time.time() - t0, 2),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done_keys[(qid, n_val)] = rec
                if run_i % 8 == 0 or run_i == total_runs:
                    print(
                        f"[N-SWEEP {run_i}/{total_runs}] N={n_val} {qid} ({sl}) "
                        f"segs={len(segs)} cls={len(set(clusters))} iso={rec['isolated_count']} elapsed={rec['elapsed_sec']}s",
                        flush=True,
                    )

    all_recs = list(done_keys.values())
    summary = summarize_n_sweep(all_recs, args.n_values)
    out_summary = workdir / "stage0_unijev9b_nsweep_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== N-SWEEP SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
