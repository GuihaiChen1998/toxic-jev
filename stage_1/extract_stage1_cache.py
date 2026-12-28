"""Stage 1 Architecture-A Feature & Label-Free Reward Oracle Extractor for UniJev-9B.

Two modes:
  1. `--mode eval_feats`:
     Runs EXACTLY ONE (1) forward pass of frozen UniJev-9B per question on Eval 300
     using segment delimiter tags `[[SEG_i]]` to extract per-segment hidden states
     projected through `model.head.decision` (`z_mean`, `z_last` in R^256), global
     `d_vec` (R^256), candidate option projections `c_vecs` (R^{4x256}), `full_probs`,
     and fast label-free lineage clusters (ZERO LOO, ZERO single-segment forwards!).

  2. `--mode train_cache`:
     Runs on strictly video-ID-disjoint Train 300 (100 unseen short videos).
     Extracts the EXACT same 1-pass Arch-A inference features PLUS the strictly
     label-free training reward oracle (single-segment stances, cluster-level LCO
     probabilities, upgraded cluster toxicity `inf_cls * disc_v3_equal`, and top-2 /
     top-3 multi-cluster joint subset rollouts for K2 multi-source masking).
     Gold answer labels are NEVER exposed to policy inputs or GRPO rewards.

Supports per-question resumable checkpointing (`.pt` shard directory) so long GPU
runs can resume seamlessly without losing work.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))

from baselines import compute_all_baseline_scores  # noqa: E402
from run_smoke_unijev import (  # noqa: E402
    build_clean_segments,
    build_unijev_record,
    infer_label_free_clusters,
)
from run_stage0 import (  # noqa: E402
    build_stage0_poisoned_segments,
    install_media_decode_cache,
)
from toxicity import js_divergence_norm, normalize_probs, stance_sharpness  # noqa: E402


def build_marked_unijev_record(
    record_id: str,
    question: str,
    options: Sequence[str],
    selected_segments: Sequence[Dict],
) -> Dict:
    """Wrap each evidence segment with plain-text non-special span markers `[[SEG_i]]`."""
    content: List[Dict] = [
        {
            "type": "text",
            "text": "Answer the multiple-choice question using the provided multimodal evidence segments.",
        }
    ]
    for i, seg in enumerate(selected_segments):
        content.append({"type": "text", "text": f"\n[[SEG_{i}]]\n"})
        content.append(copy.deepcopy(seg["content_item"]))
    content.append({"type": "text", "text": "\n[[SEG_END]]\n"})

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


def _find_subseq(seq: List[int], pat: List[int], start: int = 0) -> int:
    if not pat:
        return -1
    m = len(pat)
    for i in range(start, len(seq) - m + 1):
        if seq[i : i + m] == pat:
            return i
    return -1


def locate_segment_spans(
    input_ids: List[int],
    tokenizer,
    n_segs: int,
    state_end_pos: int,
) -> List[Tuple[int, int]]:
    """Locate exact `[start, end)` token spans for each segment inside `input_ids`."""
    starts: List[Optional[int]] = []
    search_from = 0
    for i in range(n_segs):
        # Try bare tag first (matches reliably across BPE whitespace variants)
        pat = tokenizer.encode(f"[[SEG_{i}]]", add_special_tokens=False)
        pos = _find_subseq(input_ids, pat, search_from)
        if pos < 0:
            pat2 = tokenizer.encode(f"\n[[SEG_{i}]]", add_special_tokens=False)
            pos = _find_subseq(input_ids, pat2, search_from)
            pat = pat2
        if pos >= 0:
            starts.append(pos + len(pat))
            search_from = pos + len(pat)
        else:
            starts.append(None)

    end_pat = tokenizer.encode("[[SEG_END]]", add_special_tokens=False)
    end_pos = _find_subseq(input_ids, end_pat, search_from)
    if end_pos < 0:
        end_pos = state_end_pos

    # Build monotonic spans; fallback gracefully if any marker wasn't matched
    spans: List[Tuple[int, int]] = []
    if all(s is not None for s in starts):
        for i in range(n_segs):
            s = int(starts[i])
            if i + 1 < n_segs:
                # End right before the next marker tag
                next_pat = tokenizer.encode(f"[[SEG_{i+1}]]", add_special_tokens=False)
                e = max(s + 1, int(starts[i + 1]) - len(next_pat))
            else:
                e = max(s + 1, end_pos)
            e = min(e, state_end_pos)
            s = min(s, max(0, e - 1))
            spans.append((s, e))
    else:
        # Uniform fallback across [0, state_end_pos)
        step = max(1, state_end_pos // max(1, n_segs))
        for i in range(n_segs):
            s = min(i * step, max(0, state_end_pos - 1))
            e = state_end_pos if i == n_segs - 1 else min((i + 1) * step, state_end_pos)
            spans.append((s, max(s + 1, e)))
    return spans


def load_unijev9b(workdir: Path):
    from huggingface_hub import hf_hub_download, snapshot_download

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
    return model, compiler, temperature


@torch.inference_mode()
def forward_arch_a_single_pass(
    model,
    compiler,
    temperature: float,
    segs: Sequence[Dict],
    question: str,
    options: Sequence[str],
    qid: str,
) -> Dict:
    """Single forward pass of frozen UniJev-9B extracting Arch-A segment embeddings + logits."""
    rec = build_marked_unijev_record(qid, question, options, segs)
    compiled = compiler.compile(rec)
    q = compiled.questions[0]
    branch = q.branches[0]
    device = next(model.backbone.parameters()).device
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in branch.inputs.items()}
    hidden = model.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state  # [1, L, H]

    logits = model.head(hidden, branch.candidate_positions, branch.decision_position).float()
    probs = (logits / temperature).softmax(-1).cpu().tolist()

    d_vec = model.head.decision(hidden[0, branch.decision_position].float()).cpu()  # [256]
    c_vecs = model.head.candidate(hidden[0, branch.candidate_positions].float()).cpu()  # [4, 256]
    scale = float(model.head.scale)

    input_ids = branch.inputs["input_ids"][0].tolist()
    state_end = min(branch.candidate_positions[0], len(input_ids))
    spans = locate_segment_spans(input_ids, compiler.tokenizer, len(segs), state_end)

    z_means = []
    z_lasts = []
    seg_lens = []
    for s, e in spans:
        h_slice = hidden[0, s:e].float()
        h_m = h_slice.mean(dim=0)
        h_l = h_slice[-1]
        z_means.append(model.head.decision(h_m).cpu())
        z_lasts.append(model.head.decision(h_l).cpu())
        seg_lens.append(int(e - s))

    z_mean_t = torch.stack(z_means, dim=0)  # [N, 256]
    z_last_t = torch.stack(z_lasts, dim=0)  # [N, 256]

    # Single-pass decision-space option alignment for each segment
    proj_probs_mean = ((z_mean_t @ c_vecs.T) / (scale * temperature)).softmax(-1).tolist()
    proj_probs_last = ((z_last_t @ c_vecs.T) / (scale * temperature)).softmax(-1).tolist()

    return {
        "full_probs_marked": probs,
        "d_vec": d_vec.half(),
        "c_vecs": c_vecs.half(),
        "z_mean": z_mean_t.half(),
        "z_last": z_last_t.half(),
        "seg_token_lens": seg_lens,
        "total_state_tokens": int(state_end),
        "proj_probs_mean": proj_probs_mean,
        "proj_probs_last": proj_probs_last,
    }


@torch.inference_mode()
def infer_unmarked_probs(
    model,
    compiler,
    temperature: float,
    segs: Sequence[Dict],
    question: str,
    options: Sequence[str],
    qid: str,
) -> List[float]:
    safe_segs = [dict(s, content_item=copy.deepcopy(s["content_item"])) for s in segs]
    rec = build_unijev_record(qid, question, options, safe_segs)
    compiled = compiler.compile(rec)
    logits = model(compiled.questions[0]).float().cpu()
    return (logits / temperature).softmax(-1).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["eval_feats", "train_cache"], required=True)
    parser.add_argument("--workdir", type=str, default="/workspace/stage1_run")
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--split_json", type=str, required=True)
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--out_pt", type=str, required=True)
    parser.add_argument("--seg_dir", type=str, default="", help="Optional existing segment cache dir to reuse")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap for quick smoke test")
    args = parser.parse_args()

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)
    install_media_decode_cache(max_entries=64)

    workdir = Path(args.workdir).resolve()
    model_workdir = Path(args.model_workdir).resolve()
    shard_dir = workdir / f"shards_{args.mode}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    seg_base = Path(args.seg_dir).resolve() if args.seg_dir else (workdir / f"segments_{args.mode}")

    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}
    items = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]
    avail = [it for it in items if it["videoID"] in mp4_map]
    print(f"[{args.mode}] {len(avail)}/{len(items)} items have videos available.", flush=True)

    model, compiler, temperature = load_unijev9b(model_workdir)
    print(f"[{args.mode}] Loaded frozen UniJev-9B (temp={temperature:.4f}).", flush=True)

    done_count = 0
    for idx, it in enumerate(avail):
        qid = it["question_id"]
        shard_path = shard_dir / f"{qid}.pt"
        if shard_path.is_file():
            done_count += 1
            continue

        t0 = time.time()
        seg_dir = seg_base / qid
        clean_segs = build_clean_segments(mp4_map[it["videoID"]], srt_map.get(it["videoID"]), seg_dir)

        other_it = avail[(idx + 7) % len(avail)]
        if other_it["videoID"] == it["videoID"] and len(avail) > 1:
            other_it = avail[(idx + 1) % len(avail)]
        other_dir = seg_base / other_it["question_id"]
        dist_segs = build_clean_segments(
            mp4_map[other_it["videoID"]], srt_map.get(other_it["videoID"]), other_dir
        )

        segs, actual_rho_raw, _ = build_stage0_poisoned_segments(clean_segs, it, dist_segs)
        clusters = infer_label_free_clusters(segs)
        labels = [int(s["is_poison"]) for s in segs]
        modalities = [s["modality"] for s in segs]
        ans_idx = ["A", "B", "C", "D"].index(it["answer"])

        # 1-pass Arch-A hidden state extraction (ONLY neural input policy ever sees!)
        arch_a = forward_arch_a_single_pass(
            model, compiler, temperature, segs, it["question"], it["options"], f"{qid}:arch_a"
        )

        entry = {
            "question_id": qid,
            "videoID": it["videoID"],
            "slice": it["slice"],
            "poison_source_modality": it["poison_source_modality"],
            "multi_source_masking": bool(it.get("multi_source_masking", False)),
            "target_rho_raw": float(it["target_rho_raw"]),
            "actual_rho_raw": round(actual_rho_raw, 4),
            "answer_idx": ans_idx,  # AUDIT ONLY — strictly forbidden inside policy/reward
            "labels": labels,       # AUDIT ONLY — strictly forbidden inside policy/reward
            "clusters": clusters,
            "modalities": modalities,
            "num_segments": len(segs),
            "num_clusters": len(set(clusters)),
            **arch_a,
        }

        if args.mode == "train_cache":
            # Strictly LABEL-FREE training reward oracle (never passed to policy input!)
            full_probs = infer_unmarked_probs(model, compiler, temperature, segs, it["question"], it["options"], f"{qid}:full")
            single_probs = [
                infer_unmarked_probs(model, compiler, temperature, [s], it["question"], it["options"], f"{qid}:s{i}")
                for i, s in enumerate(segs)
            ]

            cluster_members: Dict[int, List[int]] = {}
            for s_i, cid in enumerate(clusters):
                cluster_members.setdefault(cid, []).append(s_i)

            # Cluster-level LCO only (1 forward per cluster instead of N LOO + multi-cluster!)
            lco_map: Dict[int, List[float]] = {}
            for cid, members in cluster_members.items():
                sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                lco_map[cid] = infer_unmarked_probs(
                    model, compiler, temperature, sub, it["question"], it["options"], f"{qid}:lco{cid}"
                )
            # Fill loo_probs from lco_map (exact for singletons; cluster-consistent for echo clusters)
            loo_probs = [lco_map[clusters[i]] for i in range(len(segs))]

            b_scores = compute_all_baseline_scores(
                full_probs, loo_probs, single_probs, clusters, lco_map, kappa=0.5, sharpness_floor=0.15
            )
            # Upgraded Stage 0 label-free cluster toxicity (0.8565 AUROC on UniJev-9B, no 0.15 hard floor)
            t_v5_cls = [
                a * b for a, b in zip(b_scores["influence_cluster_only"], b_scores["discord_v3_equal"])
            ]

            # Rank unique clusters by mean t_v5_cls descending, and compute top-2 & top-3 joint subset rollouts
            # (strictly label-free! enables multi-source masking synergy reward for K2)
            cluster_scores = {
                cid: sum(t_v5_cls[m] for m in members) / len(members)
                for cid, members in cluster_members.items()
            }
            ranked_cids = sorted(cluster_scores.keys(), key=lambda c: cluster_scores[c], reverse=True)

            # Also compute unfolded cluster-level scores for no-folding ablation
            unfolded_t = [a * b for a, b in zip(b_scores["influence_only"], b_scores["discord_unfolded"])]

            joint_subset_probs: Dict[str, List[float]] = {}
            # Key: sorted comma-joined dropped cluster IDs -> p(y | S \ dropped)
            for cid, p_lco in lco_map.items():
                joint_subset_probs[str(cid)] = p_lco

            # Top-2 and Top-3 joint cluster removals (break multi-source masking!)
            if len(ranked_cids) >= 3:
                for k_drop in (2, 3):
                    if len(ranked_cids) - k_drop >= 2:
                        drop_set = set(ranked_cids[:k_drop])
                        key = ",".join(str(c) for c in sorted(drop_set))
                        sub = [s for j, s in enumerate(segs) if clusters[j] not in drop_set]
                        joint_subset_probs[key] = infer_unmarked_probs(
                            model, compiler, temperature, sub, it["question"], it["options"], f"{qid}:top{k_drop}"
                        )
            # Also drop (ranked[0], ranked[2]) pair for diversity
            if len(ranked_cids) >= 4:
                drop_set = {ranked_cids[0], ranked_cids[2]}
                key = ",".join(str(c) for c in sorted(drop_set))
                if key not in joint_subset_probs:
                    sub = [s for j, s in enumerate(segs) if clusters[j] not in drop_set]
                    joint_subset_probs[key] = infer_unmarked_probs(
                        model, compiler, temperature, sub, it["question"], it["options"], f"{qid}:pair02"
                    )

            entry.update(
                {
                    "full_probs": full_probs,
                    "single_probs": single_probs,
                    "lco_map": {str(k): v for k, v in lco_map.items()},
                    "joint_subset_probs": joint_subset_probs,
                    "t_v5_cluster": t_v5_cls,
                    "t_v4b_cluster": b_scores["t_v4b_cluster"],
                    "t_unfolded": unfolded_t,
                    "influence_cluster_only": b_scores["influence_cluster_only"],
                    "discord_v3_equal": b_scores["discord_v3_equal"],
                }
            )

        entry["elapsed_sec"] = round(time.time() - t0, 2)
        torch.save(entry, shard_path)
        done_count += 1
        if (idx + 1) % 10 == 0 or (idx + 1) == len(avail):
            print(
                f"[{args.mode} {idx+1}/{len(avail)}] {qid} ({it['slice']}) "
                f"segs={len(segs)} cls={len(set(clusters))} elapsed={entry['elapsed_sec']}s",
                flush=True,
            )

    # Assemble consolidated .pt cache ordered by split
    all_entries = []
    for it in avail:
        sp = shard_dir / f"{it['question_id']}.pt"
        if sp.is_file():
            all_entries.append(torch.load(sp, map_location="cpu", weights_only=False))
    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(all_entries, out_pt)
    print(f"[{args.mode}] Saved {len(all_entries)} entries -> {out_pt} ({out_pt.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
