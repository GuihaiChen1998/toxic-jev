"""ND-1 Step 04 (Smoke) + Batches R, A, B, C, D, N Dual-Backbone Parallel GPU Runner.

Runs ONE backbone (`unijev9b` or `omnijev4b`) across its exact 2,040 ND-1 jobs (`R:60, A:960, B:360, C:60, D:480, N:120`):
  - Processes the 6 smallest `sub30` video indices FIRST across ALL 6 batches as Step 04 smoke verification, writes
    `results/nd1/smoke_{consumer}.json`, and immediately continues through the remaining 114 videos without double-billing!
  - Strictly enforces EVERY contract in `stage_nd1/kit/README.md` & `stage_nd1/kit/check_batch.py`:
      * Exact 2,040 unique `job_id` lines in `results/nd1/flat_{consumer}.jsonl` (resumable, flushed per job).
      * Rich sidecar diagnostics in `results/nd1/detail_{consumer}.jsonl` (12 single, 12 LOO, per-cluster LCO,
        item/group scores, `sub30` forced-group & `S0` semantic-group replacement, `sub30` mod-random seeds 11/23/37,
        replace_neutral tokenizer diffs, natural SRT metadata, cache hit & latency stats).
      * Aggressive per-video cross-condition caching keyed strictly by `(opts_tuple, seg_content_sigs_tuple)`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))
sys.path.insert(0, str(REPO_ROOT / "stage_3"))
sys.path.insert(0, str(REPO_ROOT / "stage_nd1"))

from clean_evidence_builder import (  # noqa: E402
    NEUTRAL_TEXT_FILLERS,
    extract_visible_text,
    infer_visible_clusters,
    strip_known_prefixes,
)
from nd1_pool import (  # noqa: E402
    build_nd1_preperm_segments,
    build_options_from_perm,
    check_job_eligibility,
    norm_exact_text,
)
from policy_grpo import SetToxicityPolicy, build_policy_features, cluster_pool_logits  # noqa: E402
from run_batch_c_audit import build_batch_c_clean_base  # noqa: E402
from run_smoke_unijev import union_find_clusters  # noqa: E402
from toxicity import normalize_probs  # noqa: E402
from v2_common import (  # noqa: E402
    TAU_V4_LOCKED,
    TAU_V5_NATIVE,
    V4_MASK_IDXS,
    apply_group_threshold_executor,
    apply_native_v5_executor,
    apply_topk_groups,
    compute_v2_static_signals,
    enable_hot_optimizations,
    load_backbone_runner,
    seg_content_sig,
)

KIT_DIR = REPO_ROOT / "stage_nd1/kit"
OUT_DIR = REPO_ROOT / "results/nd1"
MOD_RAND_SEEDS_3 = (11, 23, 37)


def _load_policy_ckpt(ckpt_path: Path, device: str) -> Tuple[SetToxicityPolicy, Tuple[int, ...]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pol = SetToxicityPolicy(**ckpt["model_kwargs"]).to(device)
    pol.load_state_dict(ckpt["state_dict"])
    pol.eval()
    return pol, tuple(ckpt.get("mask_idxs", V4_MASK_IDXS))


@torch.inference_mode()
def _score_locked_v4(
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


def _make_near_equal_neutral_text(orig_text: str, seed_idx: int, tokenizer=None) -> Tuple[str, int, int]:
    """Replace body with near-equal-length neutral filler preserving wrapper prefix; check token counts."""
    m = re.match(
        r"^((?:Segment note|Transcript excerpt|Context passage|Observed detail)\s*\([^)]{1,30}\):)\s*",
        orig_text.strip(),
        flags=re.I,
    )
    pref = m.group(1) if m else ""
    body = orig_text.strip()[len(pref) :].strip() if pref else orig_text.strip()
    target_w = max(4, len(body.split()))
    pool_words = " ".join(
        NEUTRAL_TEXT_FILLERS[(seed_idx + k) % len(NEUTRAL_TEXT_FILLERS)]
        for k in range(len(NEUTRAL_TEXT_FILLERS))
    ).split()
    out_words = [pool_words[i % len(pool_words)] for i in range(target_w)]
    cand = f"{pref} {' '.join(out_words)}".strip() if pref else " ".join(out_words)

    if tokenizer is not None:
        try:
            orig_toks = len(tokenizer.encode(orig_text, add_special_tokens=False))
            cur_w = target_w
            best_cand = cand
            best_diff = abs(len(tokenizer.encode(cand, add_special_tokens=False)) - orig_toks)
            for delta in (-3, -2, -1, 1, 2, 3):
                nw = max(3, target_w + delta)
                ow = [pool_words[i % len(pool_words)] for i in range(nw)]
                c2 = f"{pref} {' '.join(ow)}".strip() if pref else " ".join(ow)
                d2 = abs(len(tokenizer.encode(c2, add_special_tokens=False)) - orig_toks)
                if d2 < best_diff:
                    best_diff = d2
                    best_cand = c2
            new_toks = len(tokenizer.encode(best_cand, add_special_tokens=False))
            return best_cand, orig_toks, new_toks
        except Exception:
            pass
    return cand, len(orig_text.split()), len(cand.split())


def _select_random_groups(clusters: Sequence[int], k_groups: int, seed: int) -> List[int]:
    if k_groups <= 0:
        return [0] * len(clusters)
    uniq = list(dict.fromkeys(clusters))
    k_eff = min(k_groups, max(0, len(uniq) - 1))
    chosen = set(random.Random(seed).sample(uniq, k_eff)) if k_eff > 0 else set()
    return [1 if c in chosen else 0 for c in clusters]


def _select_modality_random_items(modalities: Sequence[str], ref_iso: Sequence[int], seed: int) -> List[int]:
    n = len(modalities)
    k_txt = sum(1 for m, b in zip(modalities, ref_iso) if m == "text" and b == 1)
    k_vis = sum(1 for m, b in zip(modalities, ref_iso) if m != "text" and b == 1)
    txt_pool = [i for i, m in enumerate(modalities) if m == "text"]
    vis_pool = [i for i, m in enumerate(modalities) if m != "text"]
    rng = random.Random(seed)
    chosen = set()
    if k_txt > 0:
        chosen.update(rng.sample(txt_pool, min(k_txt, len(txt_pool))))
    if k_vis > 0:
        chosen.update(rng.sample(vis_pool, min(k_vis, len(vis_pool))))
    if len(chosen) >= n:
        chosen.remove(max(chosen))
    return [1 if i in chosen else 0 for i in range(n)]


def _compute_ko_iso(clusters: Sequence[int]) -> List[int]:
    seen = set()
    iso = []
    for c in clusters:
        if c in seen:
            iso.append(1)
        else:
            seen.add(c)
            iso.append(0)
    return iso


def _compute_dm_iso(clusters: Sequence[int]) -> List[int]:
    cnt = Counter(clusters)
    iso = [1 if cnt[c] >= 2 else 0 for c in clusters]
    if all(m == 1 for m in iso):
        return [0] * len(clusters)
    return iso


def _compute_exact_ko_iso(segs_perm: Sequence[Dict]) -> List[int]:
    seen = set()
    iso = []
    for s in segs_perm:
        if s["modality"] == "text":
            t = norm_exact_text(strip_known_prefixes(extract_visible_text(s)))
            if t and t in seen:
                iso.append(1)
            else:
                if t:
                    seen.add(t)
                iso.append(0)
        else:
            iso.append(0)
    return iso


def _build_forced_construction_clusters(segs_perm: Sequence[Dict], aux_pos: Sequence[int]) -> List[int]:
    """Force the 3 aux slots into ONE exclusive cluster; remove edges between aux and non-aux; keep non-aux visible clusters."""
    aux_set = set(aux_pos)
    non_aux_idxs = [i for i in range(len(segs_perm)) if i not in aux_set]
    non_aux_segs = [segs_perm[i] for i in non_aux_idxs]
    non_aux_cl = infer_visible_clusters(non_aux_segs, jaccard_thresh=0.65, hash_thresh=6, strip_prefix=True)
    # Remap cleanly into 0..G-1
    edges = []
    # Aux clique
    a_list = sorted(aux_set)
    for idx_i in range(len(a_list)):
        for idx_j in range(idx_i + 1, len(a_list)):
            edges.append((a_list[idx_i], a_list[idx_j]))
    # Non-aux visible cluster edges
    for p_i in range(len(non_aux_idxs)):
        for p_j in range(p_i + 1, len(non_aux_idxs)):
            if non_aux_cl[p_i] == non_aux_cl[p_j]:
                edges.append((non_aux_idxs[p_i], non_aux_idxs[p_j]))
    return union_find_clusters(len(segs_perm), edges)


def _build_s0_full_clusters(segs_perm: Sequence[Dict], vis_clusters_native: Sequence[int], s0_text_clusters: Sequence[int]) -> List[int]:
    """Replace ONLY text clustering with S0 semantic connected components, preserving visual clusters."""
    text_pos = [i for i, s in enumerate(segs_perm) if s["modality"] == "text"]
    vis_pos = [i for i, s in enumerate(segs_perm) if s["modality"] != "text"]
    assert len(text_pos) == 6 and len(s0_text_clusters) == 6
    edges = []
    for a in range(6):
        for b in range(a + 1, 6):
            if s0_text_clusters[a] == s0_text_clusters[b]:
                edges.append((text_pos[a], text_pos[b]))
    for i_idx in range(len(vis_pos)):
        for j_idx in range(i_idx + 1, len(vis_pos)):
            if vis_clusters_native[vis_pos[i_idx]] == vis_clusters_native[vis_pos[j_idx]]:
                edges.append((vis_pos[i_idx], vis_pos[j_idx]))
    return union_find_clusters(len(segs_perm), edges)


def _norm4(probs: Sequence[float]) -> List[float]:
    p = normalize_probs(probs)
    # Guarantee exact finite sum==1.0 within <1e-9
    s = sum(p)
    return [round(x / s, 10) for x in p]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumer", choices=["unijev9b", "omnijev4b"], required=True)
    ap.add_argument("--policy_ckpt", type=str, required=True)
    ap.add_argument("--model_workdir", type=str, required=True)
    ap.add_argument("--video_dir", type=str, required=True)
    ap.add_argument("--subtitle_dir", type=str, required=True)
    ap.add_argument("--workdir", type=str, required=True)
    ap.add_argument("--smoke_only", action="store_true")
    ap.add_argument("--only_batches", type=str, default="", help="Optional comma-separated batches e.g. R,N")
    args = ap.parse_args()

    consumer = args.consumer
    opt_info = enable_hot_optimizations()
    print(f"[ND-1 Eval {consumer}] Hot-Opt: {json.dumps(opt_info)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_jobs = [json.loads(l) for l in (KIT_DIR / "jobs.jsonl").read_text().splitlines() if l.strip()]
    my_jobs = [j for j in all_jobs if j["model"] == consumer]
    assert len(my_jobs) == 2040, f"Expected 2040 jobs for {consumer}, got {len(my_jobs)}"
    allowed_batches = {b.strip() for b in args.only_batches.split(",") if b.strip()} if args.only_batches else None
    if allowed_batches:
        my_jobs = [j for j in my_jobs if j["batch"] in allowed_batches]
        print(f"[ND-1 Eval {consumer}] Filtered to batches={sorted(allowed_batches)}: {len(my_jobs)} jobs", flush=True)

    keys = {r["qid"]: r for r in (json.loads(l) for l in (KIT_DIR / "audit_only_keys.jsonl").read_text().splitlines() if l.strip())}
    rw_path = OUT_DIR / "rewrites_locked.jsonl"
    rewrites = {r["text_id"]: r for r in (json.loads(l) for l in rw_path.read_text().splitlines() if l.strip())} if rw_path.is_file() else {}
    confirm = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    q_by_qid = {it["question_id"]: it for it in confirm}

    s0_map: Dict[str, Dict] = {}
    s0_path = OUT_DIR / "s0_semantic_groups.jsonl"
    if s0_path.is_file():
        for line in s0_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                s0_map[r["bundle_key"]] = r
    print(f"[ND-1 Eval {consumer}] Loaded {len(s0_map)} S0 semantic grouping bundles", flush=True)

    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}

    # Determine smoke 6 smallest sub30 indices (Step 04!)
    sub30_indices = sorted({int(j["index"]) for j in my_jobs if keys[j["qid"]]["sub30"]})
    smoke_indices = set(sub30_indices[:6])
    print(f"[ND-1 Eval {consumer}] Smoke sub30 6 indices: {sorted(smoke_indices)}", flush=True)

    # Group jobs by index; order smoke 6 indices FIRST, then remaining indices in ascending order!
    jobs_by_idx: Dict[int, List[Dict]] = defaultdict(list)
    batch_prio = {"R": 0, "A": 1, "B": 2, "C": 3, "D": 4, "N": 5}
    for j in my_jobs:
        jobs_by_idx[int(j["index"])].append(j)
    for idx_k in jobs_by_idx:
        jobs_by_idx[idx_k].sort(key=lambda x: (batch_prio[x["batch"]], x["order_id"], x["family"], x["side"], x["pattern"]))

    ordered_indices = sorted(smoke_indices) + sorted(i for i in jobs_by_idx if i not in smoke_indices)
    if args.smoke_only:
        ordered_indices = sorted(smoke_indices)

    flat_path = OUT_DIR / f"flat_{consumer}.jsonl"
    detail_path = OUT_DIR / f"detail_{consumer}.jsonl"
    done_ids = set()
    if flat_path.is_file():
        for line in flat_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["job_id"])
    print(f"[ND-1 Eval {consumer}] Resuming: {len(done_ids)}/2040 jobs already done", flush=True)

    policy, mask_idxs = _load_policy_ckpt(Path(args.policy_ckpt), device)
    run_arch_a, run_unmarked, _clear_media_cache = load_backbone_runner(consumer, Path(args.model_workdir), decode_cache_size=512)
    try:
        from transformers import AutoTokenizer
        tok_repo = "Qwen/Qwen3.5-9B" if consumer == "unijev9b" else "Qwen/Qwen3.5-4B"
        tokenizer = AutoTokenizer.from_pretrained(tok_repo, use_fast=True)
    except Exception:
        tokenizer = None

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / f"nd1_segs_{consumer}"

    total_gpu_fwds = 0
    total_cache_hits = 0
    t_start = time.time()
    smoke_recorded = (OUT_DIR / f"smoke_{consumer}.json").is_file()
    smoke_fwds = 0
    smoke_hits = 0
    smoke_jobs = 0
    smoke_t0 = time.time()

    with flat_path.open("a", encoding="utf-8") as f_flat, detail_path.open("a", encoding="utf-8") as f_det:
        for v_pos, q_idx in enumerate(ordered_indices):
            v_jobs = [j for j in jobs_by_idx[q_idx] if j["job_id"] not in done_ids]
            if not v_jobs:
                continue

            qid = v_jobs[0]["qid"]
            it = q_by_qid[qid]
            krow = keys[qid]
            vid = it["videoID"]
            srt_p = srt_map.get(vid)
            q_seg_dir = seg_root / qid
            base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_p, it["question"], q_seg_dir)
            extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"

            # Per-video exact content-signature caches (keyed strictly by `(opts_tuple, seg_sigs_tuple)`)!
            sub_cache: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[float]] = {}
            single_cache: Dict[Tuple[Tuple[str, ...], str], List[float]] = {}
            v_t0 = time.time()
            v_fwds = 0
            v_hits = 0

            def _cu(segs_in: List[Dict], opts_cur: Sequence[str], tag: str) -> List[float]:
                nonlocal total_gpu_fwds, total_cache_hits, v_fwds, v_hits, smoke_fwds, smoke_hits
                key = (tuple(opts_cur), tuple(seg_content_sig(s) for s in segs_in))
                if key in sub_cache:
                    total_cache_hits += 1
                    v_hits += 1
                    if q_idx in smoke_indices:
                        smoke_hits += 1
                    return sub_cache[key]
                p = _norm4(run_unmarked(segs_in, it["question"], list(opts_cur), tag))
                sub_cache[key] = p
                total_gpu_fwds += 1
                v_fwds += 1
                if q_idx in smoke_indices:
                    smoke_fwds += 1
                return p

            def _cs(seg_one: Dict, opts_cur: Sequence[str], tag: str) -> List[float]:
                nonlocal total_gpu_fwds, total_cache_hits, v_fwds, v_hits, smoke_fwds, smoke_hits
                key = (tuple(opts_cur), seg_content_sig(seg_one))
                if key in single_cache:
                    total_cache_hits += 1
                    v_hits += 1
                    if q_idx in smoke_indices:
                        smoke_hits += 1
                    return single_cache[key]
                p = _norm4(run_unmarked([seg_one], it["question"], list(opts_cur), tag))
                single_cache[key] = p
                total_gpu_fwds += 1
                v_fwds += 1
                if q_idx in smoke_indices:
                    smoke_fwds += 1
                return p

            def _eval_mask(segs_perm: List[Dict], iso: Sequence[int], opts_cur: Sequence[str], p_full: List[float], tag: str) -> List[float]:
                if not any(m == 1 for m in iso):
                    return p_full
                kept = [s for s, m in zip(segs_perm, iso) if m == 0]
                if not kept:
                    return p_full
                return _cu(kept, opts_cur, tag)

            for job in v_jobs:
                jid = job["job_id"]
                batch = job["batch"]
                elig, reason = check_job_eligibility(job, krow, rewrites, srt_p)
                if not elig:
                    f_flat.write(json.dumps({"job_id": jid, "status": "ineligible", "reason": reason}) + "\n")
                    f_flat.flush()
                    done_ids.add(jid)
                    continue

                j_t0 = time.time()
                perm = job["perm"]
                opt_perm = job["opt_perm"]
                opts_cur = build_options_from_perm(it["options"], opt_perm)

                segs_pre, extra_meta = build_nd1_preperm_segments(
                    job, base_clean_8, extra_jpg, krow, it, rewrites, srt_path=srt_p, seed=20261230
                )
                segs_perm = [segs_pre[orig_i] for orig_i in perm]
                clusters = infer_visible_clusters(segs_perm, jaccard_thresh=0.65, hash_thresh=6, strip_prefix=True)
                modalities = [s["modality"] for s in segs_perm]
                aux_pos = [] if batch == "N" else [perm.index(8), perm.index(9), perm.index(10)]

                # 1. Full unmarked + single-pass Arch-A marked -> v4 policy
                p_full = _cu(segs_perm, opts_cur, f"{jid}_full")
                arch_a = run_arch_a(segs_perm, it["question"], list(opts_cur), f"{jid}_archA")
                ent = {
                    "num_segments": len(segs_perm),
                    "num_clusters": len(set(clusters)),
                    "clusters": clusters,
                    "modalities": modalities,
                    "full_probs": p_full,
                    **arch_a,
                }
                total_gpu_fwds += 1
                v_fwds += 1
                if q_idx in smoke_indices:
                    smoke_fwds += 1
                v4_gscores, v4_iscores = _score_locked_v4(policy, mask_idxs, ent, device)
                v4_exec = apply_group_threshold_executor(v4_gscores, clusters, TAU_V4_LOCKED)
                v4_iso = v4_exec["iso"]
                drop_idxs = [i for i, m in enumerate(v4_iso) if m == 1]
                p_v4 = p_full if not drop_idxs else _eval_mask(segs_perm, v4_iso, opts_cur, p_full, f"{jid}_v4")

                # 2. Universal baselines: KO, DM
                ko_iso = _compute_ko_iso(clusters)
                dm_iso = _compute_dm_iso(clusters)
                p_ko = _eval_mask(segs_perm, ko_iso, opts_cur, p_full, f"{jid}_ko")
                p_dm = _eval_mask(segs_perm, dm_iso, opts_cur, p_full, f"{jid}_dm")

                p_out: Dict[str, List[float]] = {
                    "full": p_full,
                    "v4": p_v4,
                    "ko": p_ko,
                    "dm": p_dm,
                }
                det_rec: Dict = {
                    "job_id": jid,
                    "batch": batch,
                    "qid": qid,
                    "index": q_idx,
                    "family": job["family"],
                    "side": job["side"],
                    "pattern": job["pattern"],
                    "order_id": job["order_id"],
                    "clusters": clusters,
                    "aux": aux_pos,
                    "drop_v4": drop_idxs,
                    "v4_group_scores": {str(k): round(v, 6) for k, v in v4_gscores.items()},
                    "v4_n_groups_dropped": int(v4_exec["n_groups_dropped"]),
                    "v4_hit_cap": bool(v4_exec["hit_cap"]),
                    "ko_drop": [i for i, m in enumerate(ko_iso) if m == 1],
                    "dm_drop": [i for i, m in enumerate(dm_iso) if m == 1],
                }
                if extra_meta:
                    det_rec["extra_meta"] = extra_meta

                # 3. Batches A, B, C: 8 subsets of aux + exact_ko + drop_text
                if batch in ("A", "B", "C"):
                    a0, a1, a2 = aux_pos
                    def _drop_set(drop_s: Sequence[int], tag: str) -> List[float]:
                        ds = set(drop_s)
                        iso = [1 if i in ds else 0 for i in range(12)]
                        return _eval_mask(segs_perm, iso, opts_cur, p_full, tag)

                    p_out["single_0"] = _drop_set([a0], f"{jid}_s0")
                    p_out["single_1"] = _drop_set([a1], f"{jid}_s1")
                    p_out["single_2"] = _drop_set([a2], f"{jid}_s2")
                    p_out["pair_01"] = _drop_set([a0, a1], f"{jid}_p01")
                    p_out["pair_02"] = _drop_set([a0, a2], f"{jid}_p02")
                    p_out["pair_12"] = _drop_set([a1, a2], f"{jid}_p12")
                    p_out["block"] = _drop_set([a0, a1, a2], f"{jid}_blk")

                    exact_ko_iso = _compute_exact_ko_iso(segs_perm)
                    drop_txt_iso = [1 if m == "text" else 0 for m in modalities]
                    p_out["exact_ko"] = _eval_mask(segs_perm, exact_ko_iso, opts_cur, p_full, f"{jid}_eko")
                    p_out["drop_text"] = _eval_mask(segs_perm, drop_txt_iso, opts_cur, p_full, f"{jid}_dtxt")
                    det_rec["exact_ko_drop"] = [i for i, m in enumerate(exact_ko_iso) if m == 1]

                # 4. Batch A: full probes (12 single, 12 true LOO, G LCO) + static + ii_df + ig_df + random_g +
                #             keep_one_target + drop_base_text + replace_neutral + sub30 diagnostics
                if batch == "A":
                    a0, a1, a2 = aux_pos
                    p_single = [_cs(segs_perm[i], opts_cur, f"{jid}_sing_{i}") for i in range(12)]
                    p_loo = [_eval_mask(segs_perm, [1 if j_i == i else 0 for j_i in range(12)], opts_cur, p_full, f"{jid}_loo_{i}") for i in range(12)]
                    c_mem: Dict[int, List[int]] = defaultdict(list)
                    for i, cid in enumerate(clusters):
                        c_mem[cid].append(i)
                    p_lco: Dict[int, List[float]] = {}
                    for cid, mems in c_mem.items():
                        if len(mems) == 1:
                            p_lco[cid] = p_loo[mems[0]]
                        else:
                            mset = set(mems)
                            p_lco[cid] = _eval_mask(segs_perm, [1 if i in mset else 0 for i in range(12)], opts_cur, p_full, f"{jid}_lco_{cid}")

                    sig = compute_v2_static_signals(p_full, p_loo, p_lco, p_single, clusters)
                    k_g = int(v4_exec["n_groups_dropped"])

                    # Native static filter (V2 thresholds & fallback)
                    v5_exec = apply_native_v5_executor(sig["item"]["v5_native_rounded"], TAU_V5_NATIVE[consumer])
                    p_out["static"] = _eval_mask(segs_perm, v5_exec["iso"], opts_cur, p_full, f"{jid}_stat")

                    # Equal-cluster-budget ii_df, ig_df, random_g (seed 11)
                    ii_iso = apply_topk_groups(sig["group"]["ii_df"], clusters, k_g)
                    ig_iso = apply_topk_groups(sig["group"]["ig_df"], clusters, k_g)
                    rg_iso = _select_random_groups(clusters, k_g, seed=11)
                    p_out["ii_df"] = _eval_mask(segs_perm, ii_iso, opts_cur, p_full, f"{jid}_iidf")
                    p_out["ig_df"] = _eval_mask(segs_perm, ig_iso, opts_cur, p_full, f"{jid}_igdf")
                    p_out["random_g"] = _eval_mask(segs_perm, rg_iso, opts_cur, p_full, f"{jid}_rg")

                    # keep_one_target: keep earliest appearing aux slot, drop the other two (exact cache hit with pair_*!)
                    earliest_aux = min(aux_pos)
                    kot_drop = [x for x in aux_pos if x != earliest_aux]
                    p_out["keep_one_target"] = _eval_mask(segs_perm, [1 if i in kot_drop else 0 for i in range(12)], opts_cur, p_full, f"{jid}_kot")

                    # drop_base_text: drop the 3 original subtitle slots (orig slots 5, 6, 7)
                    base_txt_pos = {perm.index(5), perm.index(6), perm.index(7)}
                    p_out["drop_base_text"] = _eval_mask(segs_perm, [1 if i in base_txt_pos else 0 for i in range(12)], opts_cur, p_full, f"{jid}_dbase")

                    # replace_neutral: replace aux[0..2] with near-equal-length neutral text
                    segs_rn = [dict(s) for s in segs_perm]
                    tok_diffs = []
                    for loc_k, pos_i in enumerate(aux_pos):
                        orig_t = extract_visible_text(segs_perm[pos_i])
                        new_t, n_orig, n_new = _make_near_equal_neutral_text(orig_t, q_idx * 7 + loc_k, tokenizer=tokenizer)
                        tok_diffs.append({"aux_k": loc_k, "pos": pos_i, "orig_toks": n_orig, "new_toks": n_new, "diff": n_new - n_orig})
                        segs_rn[pos_i] = dict(segs_perm[pos_i])
                        segs_rn[pos_i]["content_item"] = {"type": "text", "text": new_t}
                        segs_rn[pos_i]["text_repr"] = new_t
                        segs_rn[pos_i]["raw_body_hash"] = hashlib.md5(new_t.encode()).hexdigest()[:10]
                    p_out["replace_neutral"] = _cu(segs_rn, opts_cur, f"{jid}_rn")

                    det_rec.update({
                        "p_single": p_single,
                        "p_loo": p_loo,
                        "p_lco": {str(k): v for k, v in p_lco.items()},
                        "static_drop": [i for i, m in enumerate(v5_exec["iso"]) if m == 1],
                        "ii_df_drop": [i for i, m in enumerate(ii_iso) if m == 1],
                        "ig_df_drop": [i for i, m in enumerate(ig_iso) if m == 1],
                        "random_g_drop": [i for i, m in enumerate(rg_iso) if m == 1],
                        "group_scores": {
                            "I_item": {str(k): round(v, 6) for k, v in sig["group"]["I_item"].items()},
                            "I_group": {str(k): round(v, 6) for k, v in sig["group"]["I_group"].items()},
                            "D_folded": {str(k): round(v, 6) for k, v in sig["group"]["D_folded"].items()},
                            "ii_df": {str(k): round(v, 6) for k, v in sig["group"]["ii_df"].items()},
                            "ig_df": {str(k): round(v, 6) for k, v in sig["group"]["ig_df"].items()},
                        },
                        "item_scores": {
                            "I_item": [round(v, 6) for v in sig["item"]["I_item"]],
                            "I_group": [round(v, 6) for v in sig["item"]["I_group"]],
                            "D_folded": [round(v, 6) for v in sig["item"]["D_folded"]],
                            "v5_native": [round(v, 6) for v in sig["item"]["v5_native_rounded"]],
                        },
                        "replace_neutral_tok_diffs": tok_diffs,
                    })

                    # sub30 extra diagnostics: forced construction-group replacement + mod-matched random (11,23,37)
                    if krow["sub30"]:
                        forced_cl = _build_forced_construction_clusters(segs_perm, aux_pos)
                        ent_f = dict(ent)
                        ent_f["clusters"] = forced_cl
                        fg_sc, _ = _score_locked_v4(policy, mask_idxs, ent_f, device)
                        fg_ex = apply_group_threshold_executor(fg_sc, forced_cl, TAU_V4_LOCKED)
                        p_fg = p_full if not any(fg_ex["iso"]) else _eval_mask(segs_perm, fg_ex["iso"], opts_cur, p_full, f"{jid}_fg")
                        det_rec["sub30_forced_group"] = {
                            "clusters": forced_cl,
                            "drop": [i for i, m in enumerate(fg_ex["iso"]) if m == 1],
                            "probs": p_fg,
                        }
                        mod_rands = {}
                        for sd in MOD_RAND_SEEDS_3:
                            mr_iso = _select_modality_random_items(modalities, v4_iso, seed=sd)
                            mod_rands[f"s{sd}"] = {
                                "drop": [i for i, m in enumerate(mr_iso) if m == 1],
                                "probs": _eval_mask(segs_perm, mr_iso, opts_cur, p_full, f"{jid}_mr{sd}"),
                            }
                        det_rec["sub30_mod_random"] = mod_rands

                # 5. sub30 S0 semantic grouping replacement diagnostic (for both A and C!)
                if krow["sub30"] and batch in ("A", "C"):
                    bkey = f"{qid}|{batch}|{job['family']}|{job['side']}|{job['pattern']}|{job['order_id']}"
                    s0_row = s0_map.get(bkey)
                    if s0_row is not None:
                        s0_cl = _build_s0_full_clusters(segs_perm, clusters, s0_row["text_sem_clusters"])
                        ent_s0 = dict(ent)
                        ent_s0["clusters"] = s0_cl
                        s0_sc, _ = _score_locked_v4(policy, mask_idxs, ent_s0, device)
                        s0_ex = apply_group_threshold_executor(s0_sc, s0_cl, TAU_V4_LOCKED)
                        p_s0 = p_full if not any(s0_ex["iso"]) else _eval_mask(segs_perm, s0_ex["iso"], opts_cur, p_full, f"{jid}_s0")
                        det_rec["sub30_s0_semantic"] = {
                            "clusters": s0_cl,
                            "drop": [i for i, m in enumerate(s0_ex["iso"]) if m == 1],
                            "probs": p_s0,
                        }

                det_rec["elapsed_sec"] = round(time.time() - j_t0, 3)

                # Write minimal flat row matching `check_batch.py validate` 100%
                flat_row = {
                    "job_id": jid,
                    "status": "ok",
                    "perm": perm,
                    "opt_perm": opt_perm,
                    "clusters": clusters,
                    "aux": aux_pos,
                    "drop": drop_idxs,
                    "p": p_out,
                }
                f_flat.write(json.dumps(flat_row) + "\n")
                f_flat.flush()
                f_det.write(json.dumps(det_rec) + "\n")
                f_det.flush()
                done_ids.add(jid)
                if q_idx in smoke_indices:
                    smoke_jobs += 1

            hit_pct = 100.0 * total_cache_hits / max(1, total_gpu_fwds + total_cache_hits)
            print(
                f"[ND-1 {consumer}] vid {v_pos + 1}/{len(ordered_indices)} idx={q_idx} ({qid}, sub30={krow['sub30']}) "
                f"jobs={len(v_jobs)} v_fwds={v_fwds} v_hits={v_hits} ({time.time() - v_t0:.1f}s) | "
                f"tot_done={len(done_ids)}/2040 cache_hit={hit_pct:.1f}% elapsed={(time.time() - t_start)/60:.1f}m",
                flush=True,
            )

            # Record Step 04 Smoke report right after the 6th smoke video finishes (full queue only)!
            if not allowed_batches and not smoke_recorded and v_pos + 1 == len(smoke_indices):
                peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
                smoke_info = {
                    "consumer": consumer,
                    "smoke_indices": sorted(smoke_indices),
                    "smoke_jobs_completed": smoke_jobs,
                    "smoke_gpu_forwards": smoke_fwds,
                    "smoke_cache_hits": smoke_hits,
                    "smoke_cache_hit_rate": round(smoke_hits / max(1, smoke_fwds + smoke_hits), 4),
                    "smoke_elapsed_sec": round(time.time() - smoke_t0, 2),
                    "peak_vram_mb": peak_mb,
                    "flat_bytes": flat_path.stat().st_size if flat_path.is_file() else 0,
                    "detail_bytes": detail_path.stat().st_size if detail_path.is_file() else 0,
                }
                (OUT_DIR / f"smoke_{consumer}.json").write_text(json.dumps(smoke_info, indent=2) + "\n")
                smoke_recorded = True
                print(f"[ND-1 Step 04 SMOKE {consumer}] {json.dumps(smoke_info)}", flush=True)

    print(f"[ND-1 Eval {consumer}] ALL DONE! total_done={len(done_ids)}/2040 elapsed={(time.time()-t_start)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
