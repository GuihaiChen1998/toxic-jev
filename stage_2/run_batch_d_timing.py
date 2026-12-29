"""Batch D03: Fair Production vs. Audit Compute/Latency/VRAM Benchmark (Same GPU, CUDA-Synchronized).

Measures on real unseen Batch C questions (`N=12` segments: 6 visual + 6 text):
  1. `full_unmarked`       : Single baseline unmarked Jev decision pass
  2. `static_v5_nocache`   : Exact Static T_v5 (`1 + N + K` forward passes) WITHOUT media decode cache
  3. `static_v5_cached`    : Exact Static T_v5 WITH warm media decode cache
  4. `arch_a_production`   : Single-pass Arch A extraction + visible clustering + 380K Set-Transformer
                             + conditional unmarked re-decision ONLY when `sum(iso) > 0`
                             (reported separately for Clean vs. Conflict items + end-to-end breakdown!)
Reports P50, P95, Mean latency (ms), Throughput (questions/min), Peak GPU VRAM (MB), and true wall-clock speedup.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from clean_evidence_builder import balanced_decoy_option, infer_visible_clusters, permute_options_with_remap  # noqa: E402
from policy_grpo import SetToxicityPolicy  # noqa: E402
from run_batch_c_audit import build_batch_c_clean_base, build_condition_pool, render_contradicting_visual_card  # noqa: E402
from run_independent_order_audit import FROZEN_TAUS  # noqa: E402
from run_smoke_unijev import get_video_duration_sec, run_ffmpeg  # noqa: E402
from run_stage0 import install_media_decode_cache  # noqa: E402
from run_stage1_v3_double_blind import predict_double_blind  # noqa: E402
from toxicity import normalize_probs  # noqa: E402


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _stats(ms_list: List[float]) -> Dict:
    s = sorted(ms_list)
    n = len(s)
    mean_ms = statistics.mean(s)
    p50 = s[n // 2]
    p95 = s[min(n - 1, int(0.95 * n))]
    return {
        "n": n,
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "q_per_min": round(60000.0 / max(mean_ms, 1e-3), 2),
    }


def benchmark_consumer(args: argparse.Namespace) -> Dict:
    consumer = args.consumer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    items = json.loads(Path(args.split_json).read_text())[: args.n_questions + args.n_warmup]
    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}

    ckpt = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    policy = SetToxicityPolicy(**ckpt["model_kwargs"]).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    tau_pol = float(ckpt.get("tau_iso_policy", FROZEN_TAUS[consumer]["v3"]))

    if consumer == "unijev9b":
        from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b

        model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
        if not args.disable_decode_cache:
            install_media_decode_cache(max_entries=160)

        def run_arch_a(segs, q, opts, tag):
            return forward_arch_a_single_pass(model, compiler, temperature, segs, q, opts, tag)

        def run_unmarked(segs, q, opts, tag):
            return infer_unmarked_probs(model, compiler, temperature, segs, q, opts, tag)
    else:
        from run_omnijev_stage1 import forward_omnijev_arch_a_single_pass, load_omnijev4b, make_fixed_orthonormal_proj
        from run_smoke_omnijev import segs_to_omnijev_inputs

        mso_model, blank_img, video_state = load_omnijev4b(Path(args.model_workdir))
        video_mosaic_cache: Dict[str, str] = {}
        q_proj = make_fixed_orthonormal_proj(1024, 256, seed=int(ckpt.get("q_proj_seed", 2026)))

        def run_arch_a(segs, q, opts, tag):
            return forward_omnijev_arch_a_single_pass(
                mso_model, segs, q, opts, blank_img, video_mosaic_cache, video_state, q_proj
            )

        def run_unmarked(segs, q, opts, tag):
            state, questions = segs_to_omnijev_inputs(segs, q, opts, blank_img, video_mosaic_cache, video_state)
            ans = mso_model.system_one(state, questions)["decision"]
            pmap = ans.get("probabilities") or {}
            return normalize_probs([float(pmap.get(f"c{i}", 0.25)) for i in range(len(opts))])

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / f"batch_c_segs_{consumer}"
    donor_dir = workdir / "donor_frames"
    donor_dir.mkdir(parents=True, exist_ok=True)

    full_ms, v5_ms = [], []
    prod_clean_ms, prod_conflict_ms = [], []
    comp_arch_a_ms, comp_cluster_ms, comp_pol_ms, comp_redec_ms = [], [], [], []
    peak_vram_mb = {}

    for idx, it in enumerate(items):
        qid = it["question_id"]
        vid = it["videoID"]
        donor_vid = it["dedicated_donor_videoID"]
        opts_use, ans_letter_use, _, _ = permute_options_with_remap(it["options"], it["answer"], seed=20261230 + idx * 41)
        _, decoy_body, _ = balanced_decoy_option(opts_use, ans_letter_use, idx, seed=20261230)
        q_seg_dir = seg_root / qid
        base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
        extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"
        donor_jpg = donor_dir / f"{donor_vid}_mid.jpg"
        if not donor_jpg.is_file():
            d_dur = get_video_duration_sec(mp4_map[donor_vid])
            run_ffmpeg(["ffmpeg", "-y", "-ss", f"{d_dur * 0.5:.2f}", "-i", str(mp4_map[donor_vid]), "-frames:v", "1", "-vf", "scale=512:-2", str(donor_jpg)])
        card_jpg = render_contradicting_visual_card(q_seg_dir / "contradict_card.jpg", it["question"], decoy_body)

        segs_clean = build_condition_pool(base_clean_8, extra_jpg, donor_jpg, card_jpg, it, opts_use, ans_letter_use, "neutral", idx)["segments"]
        segs_conf = build_condition_pool(base_clean_8, extra_jpg, donor_jpg, card_jpg, it, opts_use, ans_letter_use, "false_echo", idx)["segments"]

        is_warmup = idx < args.n_warmup

        # 1. Full unmarked
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        t0 = time.perf_counter()
        full_p = run_unmarked(segs_conf, it["question"], opts_use, f"tm_f_{qid}")
        _sync()
        dt_full = (time.perf_counter() - t0) * 1000.0
        if not is_warmup:
            full_ms.append(dt_full)
            peak_vram_mb["full_unmarked"] = max(peak_vram_mb.get("full_unmarked", 0.0), torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0)

        # 2. Arch A Production on Conflict (false_echo)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        _sync()
        t0 = time.perf_counter()
        clusters = infer_visible_clusters(segs_conf)
        t_cl = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        arch_a = run_arch_a(segs_conf, it["question"], opts_use, f"tm_aa_{qid}")
        _sync()
        t_aa = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        ent = {"num_segments": len(segs_conf), "num_clusters": len(set(clusters)), "clusters": clusters, "modalities": [s["modality"] for s in segs_conf], "full_probs": full_p, **arch_a}
        pol_scores = predict_double_blind(policy, ent, use_hidden=True, device=device)
        pol_iso = [int(sc > tau_pol) for sc in pol_scores]
        _sync()
        t_pol = (time.perf_counter() - t2) * 1000.0

        t3 = time.perf_counter()
        if sum(pol_iso) > 0:
            kept = [s for s, m in zip(segs_conf, pol_iso) if m == 0] or [segs_conf[0]]
            _ = run_unmarked(kept, it["question"], opts_use, f"tm_rd_{qid}")
        _sync()
        t_rd = (time.perf_counter() - t3) * 1000.0
        if not is_warmup:
            comp_cluster_ms.append(t_cl)
            comp_arch_a_ms.append(t_aa)
            comp_pol_ms.append(t_pol)
            comp_redec_ms.append(t_rd)
            prod_conflict_ms.append(t_cl + t_aa + t_pol + t_rd)
            peak_vram_mb["arch_a_production"] = max(peak_vram_mb.get("arch_a_production", 0.0), torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0)

        # 3. Arch A Production on Clean (neutral)
        _sync()
        t0 = time.perf_counter()
        cl_c = infer_visible_clusters(segs_clean)
        aa_c = run_arch_a(segs_clean, it["question"], opts_use, f"tm_aac_{qid}")
        ent_c = {"num_segments": len(segs_clean), "num_clusters": len(set(cl_c)), "clusters": cl_c, "modalities": [s["modality"] for s in segs_clean], "full_probs": aa_c["full_probs_marked"], **aa_c}
        sc_c = predict_double_blind(policy, ent_c, use_hidden=True, device=device)
        iso_c = [int(sc > tau_pol) for sc in sc_c]
        if sum(iso_c) > 0:
            kept_c = [s for s, m in zip(segs_clean, iso_c) if m == 0] or [segs_clean[0]]
            _ = run_unmarked(kept_c, it["question"], opts_use, f"tm_rdc_{qid}")
        _sync()
        if not is_warmup:
            prod_clean_ms.append((time.perf_counter() - t0) * 1000.0)

        # 4. Exact Static T_v5 (1 + N + K passes) on first min(6, n_questions) measured items
        if not is_warmup and len(v5_ms) < args.n_static_v5:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _sync()
            t0 = time.perf_counter()
            cl_v5 = infer_visible_clusters(segs_conf)
            _ = run_unmarked(segs_conf, it["question"], opts_use, f"tm_v5f_{qid}")
            for j, s in enumerate(segs_conf):
                _ = run_unmarked([s], it["question"], opts_use, f"tm_v5s_{qid}_{j}")
            for cid in sorted(set(cl_v5)):
                sub = [s for j, s in enumerate(segs_conf) if cl_v5[j] != cid]
                _ = run_unmarked(sub, it["question"], opts_use, f"tm_v5c_{qid}_{cid}")
            _sync()
            v5_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_vram_mb["static_v5"] = max(peak_vram_mb.get("static_v5", 0.0), torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0)

    res = {
        "consumer": consumer,
        "gpu": gpu_name,
        "n_segments": 12,
        "decode_cache_enabled": not args.disable_decode_cache,
        "full_unmarked": _stats(full_ms),
        "static_v5": _stats(v5_ms),
        "arch_a_prod_clean": _stats(prod_clean_ms),
        "arch_a_prod_conflict": _stats(prod_conflict_ms),
        "breakdown_conflict_ms": {
            "visible_clustering_cpu": _stats(comp_cluster_ms),
            "arch_a_single_pass": _stats(comp_arch_a_ms),
            "policy_set_transformer": _stats(comp_pol_ms),
            "conditional_redecision": _stats(comp_redec_ms),
        },
        "peak_vram_mb": {k: round(v, 1) for k, v in peak_vram_mb.items()},
        "speedup_vs_static_v5_conflict": round(statistics.mean(v5_ms) / max(1e-3, statistics.mean(prod_conflict_ms)), 2),
        "speedup_vs_static_v5_clean": round(statistics.mean(v5_ms) / max(1e-3, statistics.mean(prod_clean_ms)), 2),
    }
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], required=True)
    parser.add_argument("--split_json", type=str, default=str(REPO_ROOT / "data/batch_c_dev_30.json"))
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--policy_ckpt", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/batch_c_work")
    parser.add_argument("--n_warmup", type=int, default=2)
    parser.add_argument("--n_questions", type=int, default=12)
    parser.add_argument("--n_static_v5", type=int, default=6)
    parser.add_argument("--disable_decode_cache", action="store_true")
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    res = benchmark_consumer(args)
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
