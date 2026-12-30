"""Shared core helpers for Stage 3 Final Freeze (v2.0-Lite, Plan A).

Provides:
  - GPU hot-optimization initializer (TF32, SDPA FlashAttention, fla-core / causal-conv1d telemetry)
  - Exact static scoring suite including TRUE LOO, LCO, Single, 4-cell folding ablation,
    and the Page-6 `Weight-only` control (`D_weight_only`: exclude target cluster, equal-weight remaining segments)
  - Strict native v4 executor (tau=0.45, collapse guard, earliest-slot tie-break, fallback-to-Full audit)
  - Strict native v5 executor (unrounded group-mean + native rounded segment threshold)
  - Full-precision `logp`, `H(A)`, and content-hash cache signature utilities
"""

from __future__ import annotations

import hashlib
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from toxicity import (  # noqa: E402
    EPS,
    _weighted_mean_dist,
    js_divergence_norm,
    normalize_probs,
    stance_sharpness,
)

TAU_V4_LOCKED = 0.45
TAU_V5_NATIVE = {
    "unijev9b": 0.024405,
    "omnijev4b": 0.043135,
}
V4_MASK_IDXS = (0, 1, 2, 3, 4, 5, 6, 7, 8)


def enable_hot_optimizations() -> Dict[str, object]:
    """Enable safe in-place GPU runtime optimizations (TF32, SDPA Flash, fla/causal-conv1d check)."""
    import torch

    info: Dict[str, object] = {
        "cuda_available": torch.cuda.is_available(),
        "torch_version": torch.__version__,
    }
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["tf32_enabled"] = True
    for mod_name in ("fla", "causal_conv1d", "flash_attn"):
        try:
            __import__(mod_name)
            info[f"has_{mod_name}"] = True
        except Exception as exc:
            info[f"has_{mod_name}"] = False
            info[f"{mod_name}_err"] = str(exc)[:120]
    return info


def exact_logp(probs: Sequence[float], ans_idx: int) -> float:
    """Page 6 exact H(A) log-prob: floor 1e-12 -> normalize -> floor 1e-12 -> natural log."""
    p = normalize_probs(probs)
    return math.log(max(float(p[ans_idx]), 1e-12))


def pred_argmax(probs: Sequence[float]) -> int:
    return max(range(len(probs)), key=lambda i: probs[i])


def seg_content_sig(seg: Dict) -> str:
    """Order- and content-sensitive cache signature for a single evidence segment."""
    ci = seg["content_item"]
    t = ci["type"]
    if t == "text":
        h = hashlib.sha1(ci["text"].encode("utf-8")).hexdigest()[:16]
        return f"T:{h}"
    if t == "image_url":
        p = Path(ci["image_url"]["url"])
        st = p.stat() if p.is_file() else None
        sz = st.st_size if st else 0
        return f"I:{p.name}:{sz}:{hashlib.sha1(str(p).encode()).hexdigest()[:10]}"
    if t == "video_url":
        p = Path(ci["video_url"]["url"])
        st = p.stat() if p.is_file() else None
        sz = st.st_size if st else 0
        return f"V:{p.name}:{sz}:{hashlib.sha1(str(p).encode()).hexdigest()[:10]}"
    return hashlib.sha1(str(ci).encode("utf-8")).hexdigest()[:16]


def mask_to_bitstr(mask: Sequence[int]) -> str:
    return "".join("1" if int(x) else "0" for x in mask)


def compute_v2_static_signals(
    full_probs: Sequence[float],
    loo_probs: Sequence[Sequence[float]],
    lco_probs_by_cluster: Dict[int, Sequence[float]],
    single_probs: Sequence[Sequence[float]],
    clusters: Sequence[int],
) -> Dict[str, object]:
    """Compute TRUE LOO/LCO static signals, 4-cell folding ablation, Weight-only control, and native v5.

    Page 6 exact definitions:
      - `I_item[i]  = JS(Full, LOO[i])`   (TRUE leave-one-segment-out!)
      - `I_group[i] = JS(Full, LCO[c_i])` (leave-one-cluster-out!)
      - `D_raw[i]   = JS(single[i], mean_{j != i} single[j])`
      - `D_folded[i]= JS(single[i], mean_{c' != c_i} (mean_{j in c'} single[j]))`
      - `D_weight_only[i] = JS(single[i], mean_{j not in c_i} single[j])`
        (excludes entire target cluster c_i, then equal-weights all remaining segments!)
      - Four cells (item-level product, then group-averaged per visible cluster):
          1. `I_item * D_raw`         (`cell_ii_dr`)
          2. `I_item * D_folded`      (`cell_ii_df`)
          3. `I_group * D_raw`        (`cell_ig_dr`)
          4. `I_group * D_folded`     (`cell_ig_df`, unrounded v5!)
        Plus `I_group * D_weight_only` (`cell_ig_dw`)!
    """
    n = len(single_probs)
    p_full = normalize_probs(full_probs)
    p_loo = [normalize_probs(p) for p in loo_probs]
    p_lco = {cid: normalize_probs(p) for cid, p in lco_probs_by_cluster.items()}
    p_single = [normalize_probs(p) for p in single_probs]
    k = len(p_full)

    c_mem: Dict[int, List[int]] = defaultdict(list)
    for i, cid in enumerate(clusters):
        c_mem[cid].append(i)
    # Ordered by earliest appearance in permuted order (exact tie-break rule!)
    ordered_cids = list(c_mem.keys())

    cluster_mean_single = {
        cid: _weighted_mean_dist([p_single[j] for j in mems], [1.0] * len(mems))
        for cid, mems in c_mem.items()
    }

    i_item: List[float] = []
    i_group: List[float] = []
    d_raw: List[float] = []
    d_folded: List[float] = []
    d_weight_only: List[float] = []
    sharpnesses: List[float] = [stance_sharpness(p) for p in p_single]

    for i in range(n):
        cid = clusters[i]
        i_item.append(js_divergence_norm(p_full, p_loo[i]))
        i_group.append(js_divergence_norm(p_full, p_lco[cid]))

        # D_raw: all j != i
        others_raw = [p_single[j] for j in range(n) if j != i]
        if others_raw:
            q_raw = _weighted_mean_dist(others_raw, [1.0] * len(others_raw))
            d_raw.append(js_divergence_norm(p_single[i], q_raw))
        else:
            d_raw.append(0.0)

        # D_folded: equal-weight cluster means over c' != cid
        other_cids = [c for c in ordered_cids if c != cid]
        if other_cids:
            q_fold = _weighted_mean_dist([cluster_mean_single[c] for c in other_cids], [1.0] * len(other_cids))
            d_folded.append(js_divergence_norm(p_single[i], q_fold))
        else:
            d_folded.append(0.0)

        # D_weight_only: exclude ENTIRE target cluster cid, then equal-weight all remaining segments!
        others_wo = [p_single[j] for j in range(n) if clusters[j] != cid]
        if others_wo:
            q_wo = _weighted_mean_dist(others_wo, [1.0] * len(others_wo))
            d_weight_only.append(js_divergence_norm(p_single[i], q_wo))
        else:
            d_weight_only.append(0.0)

    # Item-level products (unrounded)
    item_ii_dr = [a * b for a, b in zip(i_item, d_raw)]
    item_ii_df = [a * b for a, b in zip(i_item, d_folded)]
    item_ig_dr = [a * b for a, b in zip(i_group, d_raw)]
    item_ig_df = [a * b for a, b in zip(i_group, d_folded)]
    item_ig_dw = [a * b for a, b in zip(i_group, d_weight_only)]

    # Legacy native v5 rounded step (reproducing old run_batch_c_audit.py lines 595-597!)
    item_v5_native_rounded = [round(round(a, 6) * round(b, 6), 6) for a, b in zip(i_group, d_folded)]

    def _grp_mean(vals: Sequence[float]) -> Dict[int, float]:
        return {cid: sum(vals[j] for j in c_mem[cid]) / len(c_mem[cid]) for cid in ordered_cids}

    return {
        "ordered_cids": ordered_cids,
        "c_mem": dict(c_mem),
        "sharpnesses": sharpnesses,
        "item": {
            "I_item": i_item,
            "I_group": i_group,
            "D_raw": d_raw,
            "D_folded": d_folded,
            "D_weight_only": d_weight_only,
            "ii_dr": item_ii_dr,
            "ii_df": item_ii_df,
            "ig_dr": item_ig_dr,
            "ig_df": item_ig_df,
            "ig_dw": item_ig_dw,
            "v5_native_rounded": item_v5_native_rounded,
        },
        "group": {
            "I_item": _grp_mean(i_item),
            "I_group": _grp_mean(i_group),
            "D_raw": _grp_mean(d_raw),
            "D_folded": _grp_mean(d_folded),
            "D_weight_only": _grp_mean(d_weight_only),
            "ii_dr": _grp_mean(item_ii_dr),
            "ii_df": _grp_mean(item_ii_df),
            "ig_dr": _grp_mean(item_ig_dr),
            "ig_df": _grp_mean(item_ig_df),
            "ig_dw": _grp_mean(item_ig_dw),
        },
    }


def apply_group_threshold_executor(
    group_scores: Dict[int, float],
    clusters: Sequence[int],
    tau: float,
) -> Dict[str, object]:
    """Page 5 exact executor: select strictly > tau, cap at min(max(1, floor(0.6G)), max(0, G-2)), tie earliest."""
    c_first: Dict[int, int] = {}
    for i, cid in enumerate(clusters):
        if cid not in c_first:
            c_first[cid] = i
    n_c = len(c_first)
    max_drop_c = min(max(1, int(0.60 * n_c)), max(0, n_c - 2))
    above = [cid for cid in c_first if group_scores[cid] > tau]
    # Descending score, tie-break by earliest first appearance in permuted order
    above.sort(key=lambda cid: (-group_scores[cid], c_first[cid]))
    hit_cap = len(above) > max_drop_c
    selected_cids = above[:max_drop_c]
    sel_set = set(selected_cids)
    iso = [1 if cid in sel_set else 0 for cid in clusters]
    return {
        "iso": iso,
        "selected_cids": selected_cids,
        "n_groups_above": len(above),
        "n_groups_dropped": len(selected_cids),
        "max_drop_c": max_drop_c,
        "hit_cap": hit_cap,
        "fallback_full_iso": [0] * len(clusters) if hit_cap else iso,
    }


def apply_topk_groups(
    group_scores: Dict[int, float],
    clusters: Sequence[int],
    k_groups: int,
) -> List[int]:
    """Select exact top-`k_groups` clusters (descending score, tie earliest first appearance)."""
    if k_groups <= 0:
        return [0] * len(clusters)
    c_first: Dict[int, int] = {}
    for i, cid in enumerate(clusters):
        if cid not in c_first:
            c_first[cid] = i
    ranked = sorted(c_first.keys(), key=lambda cid: (-group_scores[cid], c_first[cid]))
    # Never drop ALL segments
    k_eff = min(k_groups, max(0, len(ranked) - 1))
    sel = set(ranked[:k_eff])
    return [1 if cid in sel else 0 for cid in clusters]


def apply_native_v5_executor(
    item_scores_rounded: Sequence[float],
    tau_v5: float,
) -> Dict[str, object]:
    """Page 5 native static v5 executor: item > tau_v5, keeping lowest-score item if all dropped."""
    iso = [1 if sc > tau_v5 else 0 for sc in item_scores_rounded]
    degenerate_all_drop = sum(iso) == len(iso)
    if degenerate_all_drop:
        bi = min(range(len(item_scores_rounded)), key=lambda i: item_scores_rounded[i])
        iso = [0 if i == bi else 1 for i in range(len(item_scores_rounded))]
    return {"iso": iso, "degenerate_all_drop": degenerate_all_drop}


def load_backbone_runner(consumer: str, model_workdir: Path, decode_cache_size: int = 512):
    """Load frozen UniJev-9B or OmniJev-4B with hot optimizations and return `(run_arch_a, run_unmarked, clear_cache_fn)`."""
    if consumer == "unijev9b":
        import copy as _copy
        from collections import OrderedDict
        import transformers.image_utils as _iu
        import transformers.processing_utils as _pu
        import transformers.video_utils as _vu
        from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b

        model, compiler, temperature = load_unijev9b(model_workdir)
        vid_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        img_cache: "OrderedDict[str, object]" = OrderedDict()

        if decode_cache_size > 0:
            orig_load_video = _vu.load_video
            orig_load_image = _iu.load_image

            def cached_load_video(video, *args, **kwargs):
                if isinstance(video, (str, Path)):
                    key = (str(video), args, tuple(sorted(kwargs.items())))
                    if key in vid_cache:
                        vid_cache.move_to_end(key)
                        arr, meta = vid_cache[key]
                        return (arr.copy() if hasattr(arr, "copy") else arr), _copy.deepcopy(meta)
                    res = orig_load_video(video, *args, **kwargs)
                    if isinstance(res, tuple) and len(res) == 2:
                        arr, meta = res
                        vid_cache[key] = (arr.copy() if hasattr(arr, "copy") else arr, _copy.deepcopy(meta))
                        if len(vid_cache) > decode_cache_size:
                            vid_cache.popitem(last=False)
                    return res
                return orig_load_video(video, *args, **kwargs)

            def cached_load_image(image, *args, **kwargs):
                if isinstance(image, (str, Path)) and not args and not kwargs:
                    key = str(image)
                    if key in img_cache:
                        img_cache.move_to_end(key)
                        im = img_cache[key]
                        return im.copy() if hasattr(im, "copy") else im
                    im = orig_load_image(image, *args, **kwargs)
                    img_cache[key] = im.copy() if hasattr(im, "copy") else im
                    if len(img_cache) > decode_cache_size * 2:
                        img_cache.popitem(last=False)
                    return im
                return orig_load_image(image, *args, **kwargs)

            _vu.load_video = cached_load_video
            if hasattr(_pu, "load_video"):
                _pu.load_video = cached_load_video
            _iu.load_image = cached_load_image
            if hasattr(_pu, "load_image"):
                _pu.load_image = cached_load_image

        def run_arch_a(segs, q, opts, tag):
            return forward_arch_a_single_pass(model, compiler, temperature, segs, q, opts, tag)

        def run_unmarked(segs, q, opts, tag):
            return infer_unmarked_probs(model, compiler, temperature, segs, q, opts, tag)

        def clear_media_cache():
            vid_cache.clear()
            img_cache.clear()

        return run_arch_a, run_unmarked, clear_media_cache

    from run_omnijev_stage1 import forward_omnijev_arch_a_single_pass, load_omnijev4b, make_fixed_orthonormal_proj
    from run_smoke_omnijev import segs_to_omnijev_inputs

    mso_model, blank_img, video_state = load_omnijev4b(model_workdir)
    video_mosaic_cache: Dict[str, str] = {}
    q_proj = make_fixed_orthonormal_proj(1024, 256, seed=2026)

    def run_arch_a(segs, q, opts, tag):
        return forward_omnijev_arch_a_single_pass(
            mso_model, segs, q, opts, blank_img, video_mosaic_cache, video_state, q_proj
        )

    def run_unmarked(segs, q, opts, tag):
        state, questions = segs_to_omnijev_inputs(segs, q, opts, blank_img, video_mosaic_cache, video_state)
        ans = mso_model.system_one(state, questions)["decision"]
        pmap = ans.get("probabilities") or {}
        return normalize_probs([float(pmap.get(f"c{i}", 0.25)) for i in range(len(opts))])

    def clear_media_cache():
        video_mosaic_cache.clear()

    return run_arch_a, run_unmarked, clear_media_cache
