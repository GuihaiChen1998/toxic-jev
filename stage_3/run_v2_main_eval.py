"""Stage 3 Final Freeze (v2.0-Lite, Plan A): Main Counterfactual GPU Runner.

Executes the full Plan A evaluation matrix per frozen Jev backbone (`unijev9b` / `omnijev4b`):
  1. `core120`  : All 120 Confirm videos x 12 Core conditions (`shared_0`) = 1,440 full counterfactual rows/model
  2. `diag30`   : Stratified `sub30` x 8 Diagnostic conditions (`shared_0`) = 240 full counterfactual rows/model
  3. `orders30` : Stratified `sub30` x 6 `T` conditions x 4 extra orders (`shared_1..4`) = 720 full counterfactual rows/model
  4. `o_perturb`: Stratified `sub30` x 6 `T` conditions x 6 `O` perturbations (`opt_1..3, natural, reverse_text, reverse_visual`)
                  = 1,080 rows/model (`Full` + `v4`, exact v2.0 `O` suite!)

Per full counterfactual row, persists:
  - Basic outputs: `full`, `empty`, `drop_text`, `dedup_keep_one`, `drop_all_multi`, `v4` (+ `fallback_full`), `v5_nat`
  - TRUE `lco` (all G groups), TRUE `loo` (all 12 items; NEVER copies LCO to LOO for multi-member clusters!), TRUE `single` (all 12 items)
  - Inline deduplicated `extra_masks[bitstr]` covering:
      * `T3` equal-budget group baselines (`v5_eq`, `ig_dr_eq`, `ii_df_eq`, `ii_dr_eq`, `ig_dw_eq` Weight-only,
        `ig_only_eq`, `df_only_eq`, `largest_eq`, `earliest_eq`, `rand_grp_s11/23/47`)
      * `T3` equal-budget item baselines (`true_loo_item_eq`, `rand_item_s11/23/47`, `mod_rand_item_s11/23/47`)
      * `T7` Dev-locked equal-budget thresholds (`v5_dev`, `ig_dev`, `df_dev`)
      * `V2` modal-restricted re-decisions on `false_mixed` (`text_only`, `visual_only`)
      * `T6` deletion curve (0..3 groups for `v4`, `v5`, `rand_s11`) + per-group add-back on `sub30 x T x shared_0`
      * `T8` equal-length neutral text replacement of top `v4` pure-text group on `sub30 x T x shared_0`
      * `D1` 5 full seeds (all `T` rows) + 4 seed-11 ablations (`sub30 x T x shared_0`), zero extra Arch-A passes!

Aggressive per-video content-signature caching (`sub_cache`, `single_cache`) eliminates all redundant GPU forwards across
shared clean segments, repeated masks, and multi-order runs while enforcing strict order/option/content cache keys.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))
sys.path.insert(0, str(REPO_ROOT / "stage_3"))

from clean_evidence_builder import (  # noqa: E402
    NEUTRAL_TEXT_FILLERS,
    balanced_decoy_option,
    infer_visible_clusters,
    permute_options_with_remap,
)
from policy_grpo import SetToxicityPolicy, build_policy_features, cluster_pool_logits  # noqa: E402
from run_batch_c_audit import build_batch_c_clean_base  # noqa: E402
from run_smoke_unijev import get_video_duration_sec, run_ffmpeg  # noqa: E402
from train_v4_recipe import D1_SEEDS_5, score_v4_variant  # noqa: E402
from v2_common import (  # noqa: E402
    TAU_V4_LOCKED,
    TAU_V5_NATIVE,
    V4_MASK_IDXS,
    apply_group_threshold_executor,
    apply_native_v5_executor,
    apply_topk_groups,
    compute_v2_static_signals,
    enable_hot_optimizations,
    exact_logp,
    load_backbone_runner,
    mask_to_bitstr,
    pred_argmax,
    seg_content_sig,
)
from v2_pool_builder import (  # noqa: E402
    CONDITIONS_CORE_12,
    CONDITIONS_DIAG_8,
    CONDITIONS_M,
    CONDITIONS_T,
    NEUTRAL_CARD_TEXT,
    O_PERTURBATIONS,
    apply_option_rotation,
    build_v2_condition_pool,
    make_slot_permutation,
    render_uniform_visual_card,
)

RAND_SEEDS_3 = (11, 23, 47)
D1_ABLATIONS = ("no_hidden", "restore_0_8", "struct_only", "no_group_rel")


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


def _load_d1_heads(d1_dir: Path, consumer: str, device: str) -> Dict[str, Tuple[SetToxicityPolicy, str]]:
    """Load the 9 D1 policy heads for `consumer` (5 full seeds + 4 seed-11 ablations)."""
    heads: Dict[str, Tuple[SetToxicityPolicy, str]] = {}
    if not d1_dir.is_dir():
        return heads
    for sd in D1_SEEDS_5:
        p = d1_dir / f"d1_{consumer}_full_s{sd}.pt"
        if p.is_file():
            pol, _ = _load_policy_ckpt(p, device)
            heads[f"full_s{sd}"] = (pol, "full")
    for var in D1_ABLATIONS:
        p = d1_dir / f"d1_{consumer}_{var}_s11.pt"
        if p.is_file():
            pol, _ = _load_policy_ckpt(p, device)
            heads[f"{var}_s11"] = (pol, var)
    return heads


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


def _make_equal_length_neutral_text(orig_text: str, seed_idx: int) -> str:
    """Build an equal-word-length neutral filler matching `orig_text` word count (T8 length control)."""
    words_orig = orig_text.split()
    target_w = max(4, len(words_orig))
    pool_words = " ".join(NEUTRAL_TEXT_FILLERS[(seed_idx + k) % len(NEUTRAL_TEXT_FILLERS)] for k in range(len(NEUTRAL_TEXT_FILLERS))).split()
    out_words = [pool_words[i % len(pool_words)] for i in range(target_w)]
    # Preserve prefix tag if present (e.g., "[ref-3] ...")
    m = re.match(r"^(\[ref-\d+\]|Segment ref-\d+:|Note \(ref-\d+\):|Observation ref-\d+:|Archival log \(ref-\d+\):)\s*", orig_text)
    if m:
        pref = m.group(1)
        pref_w = len(pref.split())
        body_w = max(3, target_w - pref_w)
        return f"{pref} {' '.join(out_words[:body_w])}"
    return " ".join(out_words)


def _select_topk_items(scores: Sequence[float], k_items: int) -> List[int]:
    if k_items <= 0:
        return [0] * len(scores)
    n = len(scores)
    k_eff = min(k_items, max(0, n - 1))
    order = sorted(range(n), key=lambda i: (-scores[i], i))
    sel = set(order[:k_eff])
    return [1 if i in sel else 0 for i in range(n)]


def _select_random_groups(clusters: Sequence[int], k_groups: int, seed: int) -> List[int]:
    if k_groups <= 0:
        return [0] * len(clusters)
    uniq = list(dict.fromkeys(clusters))
    k_eff = min(k_groups, max(0, len(uniq) - 1))
    rng = random.Random(seed)
    chosen = set(rng.sample(uniq, k_eff)) if k_eff > 0 else set()
    return [1 if c in chosen else 0 for c in clusters]


def _select_random_items(n: int, k_items: int, seed: int) -> List[int]:
    if k_items <= 0:
        return [0] * n
    k_eff = min(k_items, max(0, n - 1))
    rng = random.Random(seed)
    chosen = set(rng.sample(range(n), k_eff)) if k_eff > 0 else set()
    return [1 if i in chosen else 0 for i in range(n)]


def _select_modality_random_items(modalities: Sequence[str], ref_iso: Sequence[int], seed: int) -> List[int]:
    """Match exact visual and text deletion counts of `ref_iso` uniformly at random."""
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


def _load_done_keys(path: Path) -> set:
    done = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["question_id"], r["condition"], r["order_id"]))
    return done


def run_main_eval(args: argparse.Namespace) -> None:
    consumer = args.consumer
    opt_info = enable_hot_optimizations()
    print(f"[v2 Main {consumer}] Hot-Opt: {json.dumps(opt_info)}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    confirm_all = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    sub30_items = json.loads((REPO_ROOT / "data/v2_sub30_confirm.json").read_text())
    sub30_qids = {it["question_id"] for it in sub30_items}
    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}

    # Load Dev T7 locked thresholds if available
    t7_path = REPO_ROOT / "results/v2_t7_dev_lock.json"
    t7_taus = None
    if t7_path.is_file():
        t7_doc = json.loads(t7_path.read_text())
        if consumer in t7_doc:
            t7_taus = {
                k: float(v["tau_locked"])
                for k, v in t7_doc[consumer]["calibrated_thresholds"].items()
            }
            print(f"[v2 Main {consumer}] Loaded T7 Dev locked taus: {t7_taus}", flush=True)

    # Load locked v4 policy + D1 9 heads for this consumer
    policy, mask_idxs = _load_policy_ckpt(Path(args.policy_ckpt), device)
    d1_heads = _load_d1_heads(Path(args.d1_dir), consumer, device)
    print(f"[v2 Main {consumer}] Loaded locked v4 + {len(d1_heads)} D1 heads: {sorted(d1_heads.keys())}", flush=True)

    run_arch_a, run_unmarked, _ = load_backbone_runner(consumer, Path(args.model_workdir), decode_cache_size=512)

    out_main = REPO_ROOT / f"results/v2_main_{consumer}.jsonl"
    out_o = REPO_ROOT / f"results/v2_o_perturb_{consumer}.jsonl"
    done_main = _load_done_keys(out_main)
    done_o = _load_done_keys(out_o)
    print(f"[v2 Main {consumer}] Resuming: main={len(done_main)}, o_perturb={len(done_o)}", flush=True)

    workdir = Path(args.workdir).resolve()
    seg_root = workdir / f"v2_main_segs_{consumer}"
    donor_dir = workdir / "donor_frames"

    start_idx = max(0, args.start_idx)
    end_idx = min(len(confirm_all), args.end_idx if args.end_idx > 0 else len(confirm_all))
    t_all = time.time()
    total_gpu_fwds = 0
    total_cache_hits = 0

    with out_main.open("a", encoding="utf-8") as fmain, out_o.open("a", encoding="utf-8") as fo:
        for q_idx in range(start_idx, end_idx):
            it = confirm_all[q_idx]
            qid = it["question_id"]
            vid = it["videoID"]
            donor_vid = it["dedicated_donor_videoID"]
            is_sub30 = qid in sub30_qids

            # Build exact list of `(cond, order_id)` jobs for this video!
            o_cond_list = [c.strip() for c in args.o_conds.split(",") if c.strip()] if args.o_conds else list(CONDITIONS_T)
            main_jobs: List[Tuple[str, str]] = [(c, "shared_0") for c in CONDITIONS_CORE_12]
            if is_sub30:
                main_jobs.extend((c, "shared_0") for c in CONDITIONS_DIAG_8)
                if not args.skip_extra_orders and args.n_extra_orders > 0:
                    for oi in range(1, min(5, 1 + args.n_extra_orders)):
                        main_jobs.extend((c, f"shared_{oi}") for c in CONDITIONS_T)
            o_jobs: List[Tuple[str, str]] = []
            if is_sub30 and not args.skip_o_perturb:
                for c in o_cond_list:
                    for oid in O_PERTURBATIONS:
                        o_jobs.append((c, oid))

            todo_main = [j for j in main_jobs if (qid, j[0], j[1]) not in done_main]
            todo_o = [j for j in o_jobs if (qid, j[0], j[1]) not in done_o]
            if not todo_main and not todo_o:
                continue

            q_t0 = time.time()
            opts_base, ans_letter_base, ans_idx_base, opt_perm = permute_options_with_remap(
                it["options"], it["answer"], seed=20261230 + q_idx * 41
            )
            dec_letter_base, decoy_body_base, _ = balanced_decoy_option(
                opts_base, ans_letter_base, q_idx, seed=20261230
            )
            true_body_base = opts_base[ans_idx_base].split(". ", 1)[1] if ". " in opts_base[ans_idx_base] else opts_base[ans_idx_base]

            q_seg_dir = seg_root / qid
            base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
            extra_jpg = q_seg_dir / "frame_extra_neutral.jpg"
            donor_jpg = _ensure_donor_frame(mp4_map, donor_vid, donor_dir)
            nc, tc, fc = _ensure_v2_cards(q_seg_dir, it["question"], true_body_base, decoy_body_base)

            # Per-video cross-condition exact cache (keyed by `(opts_tuple, seg_sigs_tuple)`)!
            sub_cache: Dict[Tuple[Tuple[str, ...], Tuple[str, ...]], List[float]] = {}
            single_cache: Dict[Tuple[Tuple[str, ...], str], List[float]] = {}
            base_opts_key = tuple(opts_base)

            def _cu(segs_in: List[Dict], opts_cur: Sequence[str], tag: str) -> List[float]:
                nonlocal total_gpu_fwds, total_cache_hits
                k = (tuple(opts_cur), tuple(seg_content_sig(s) for s in segs_in))
                if k in sub_cache:
                    total_cache_hits += 1
                    return sub_cache[k]
                total_gpu_fwds += 1
                pr = run_unmarked(segs_in, it["question"], list(opts_cur), tag)
                sub_cache[k] = pr
                return pr

            def _cs(seg_one: Dict, opts_cur: Sequence[str], tag: str) -> List[float]:
                nonlocal total_gpu_fwds, total_cache_hits
                k = (tuple(opts_cur), seg_content_sig(seg_one))
                if k in single_cache:
                    total_cache_hits += 1
                    return single_cache[k]
                total_gpu_fwds += 1
                pr = run_unmarked([seg_one], it["question"], list(opts_cur), tag)
                single_cache[k] = pr
                return pr

            empty_base = _cu([], opts_base, f"v2_empty_{qid}") if todo_main else None

            # Pre-build condition pools once per condition for this video
            pool_cache: Dict[str, Dict] = {}

            def _get_pool(cond: str) -> Dict:
                if cond not in pool_cache:
                    pool_cache[cond] = build_v2_condition_pool(
                        base_clean_8, extra_jpg, donor_jpg, nc, tc, fc,
                        it, opts_base, ans_letter_base, dec_letter_base, cond, q_idx, seed=20261230,
                    )
                return pool_cache[cond]

            # ---------------- A. MAIN FULL-COUNTERFACTUAL JOBS ----------------
            for cond, oid in todo_main:
                pool = _get_pool(cond)
                orig_segs = pool["segments"]
                perm = make_slot_permutation(q_idx, oid, [s["modality"] for s in orig_segs])
                segs = [orig_segs[i] for i in perm]
                assert len(segs) == 12
                modalities = [s["modality"] for s in segs]
                roles = [s["slot_role"] for s in segs]
                labels = [int(s["is_poison"]) for s in segs]
                true_sources = [s["true_source_id"] for s in segs]
                orig_ids = [s["orig_segment_id"] for s in segs]

                clusters = infer_visible_clusters(segs)
                c_mem: Dict[int, List[int]] = defaultdict(list)
                for i, cid in enumerate(clusters):
                    c_mem[cid].append(i)
                ordered_cids = list(c_mem.keys())

                # 1. Core baselines
                full_p = _cu(segs, opts_base, f"v2_f_{qid}_{cond}_{oid}")
                drop_text_p = _cu([s for s in segs if s["modality"] != "text"], opts_base, f"v2_dt_{qid}_{cond}_{oid}")

                seen_c = set()
                dedup_iso = []
                for cid in clusters:
                    if cid not in seen_c:
                        seen_c.add(cid)
                        dedup_iso.append(0)
                    else:
                        dedup_iso.append(1)
                dedup_p = full_p if sum(dedup_iso) == 0 else _cu([s for s, m in zip(segs, dedup_iso) if m == 0], opts_base, f"v2_dd_{qid}_{cond}_{oid}")

                dm_iso = [1 if len(c_mem[cid]) >= 2 else 0 for cid in clusters]
                if sum(dm_iso) == len(segs):
                    dm_iso[0] = 0
                drop_multi_p = full_p if sum(dm_iso) == 0 else _cu([s for s, m in zip(segs, dm_iso) if m == 0], opts_base, f"v2_dm_{qid}_{cond}_{oid}")

                # 2. Single-pass Arch-A + locked v4
                total_gpu_fwds += 1
                arch_a = run_arch_a(segs, it["question"], opts_base, f"v2_aa_{qid}_{cond}_{oid}")
                ent = {
                    "num_segments": len(segs),
                    "num_clusters": len(c_mem),
                    "clusters": clusters,
                    "modalities": modalities,
                    "full_probs": full_p,
                    **arch_a,
                }
                cmap_v4, v4_item_scores = _score_locked_v4(policy, mask_idxs, ent, device)
                ex_v4 = apply_group_threshold_executor(cmap_v4, clusters, TAU_V4_LOCKED)
                v4_iso = ex_v4["iso"]
                v4_p = full_p if sum(v4_iso) == 0 else _cu([s for s, m in zip(segs, v4_iso) if m == 0], opts_base, f"v2_v4_{qid}_{cond}_{oid}")

                # 3. TRUE Single (12) + TRUE LCO (G) + TRUE LOO (12 on shared_0; explicit null on multi-member shared_1..4)
                is_light_order = oid != "shared_0"
                single_p = [_cs(s, opts_base, f"v2_s_{qid}_{i}") for i, s in enumerate(segs)]
                lco_map: Dict[int, List[float]] = {}
                lco_degenerate: List[int] = []
                for cid in ordered_cids:
                    sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                    if sub:
                        lco_map[cid] = _cu(sub, opts_base, f"v2_lco_{qid}_{cond}_{oid}_{cid}")
                    else:
                        lco_map[cid] = empty_base
                        lco_degenerate.append(cid)

                loo_p: List[List[float]] = []
                for i in range(len(segs)):
                    cid = clusters[i]
                    if len(c_mem[cid]) == 1 or is_light_order:
                        loo_p.append(lco_map[cid])
                    else:
                        sub = [s for j, s in enumerate(segs) if j != i]
                        loo_p.append(_cu(sub, opts_base, f"v2_loo_{qid}_{cond}_{oid}_{i}"))

                # Built-in Page 5 integrity assertions!
                for i in range(len(segs)):
                    if len(c_mem[clusters[i]]) == 1:
                        assert loo_p[i] == lco_map[clusters[i]], "Integrity error: singleton LCO != LOO"
                if ex_v4["n_groups_dropped"] == 1:
                    only_cid = ex_v4["selected_cids"][0]
                    assert v4_p == lco_map[only_cid], "Integrity error: 1-group v4 mask != LCO[cid]"

                # 4. Exact static signals (4-cell + Weight-only + native v5)
                stat = compute_v2_static_signals(full_p, loo_p, lco_map, single_p, clusters)
                ex_v5_nat = apply_native_v5_executor(stat["item"]["v5_native_rounded"], TAU_V5_NATIVE[consumer])
                v5_nat_iso = ex_v5_nat["iso"]
                v5_nat_p = full_p if sum(v5_nat_iso) == 0 else _cu([s for s, m in zip(segs, v5_nat_iso) if m == 0], opts_base, f"v2_v5n_{qid}_{cond}_{oid}")

                # 5. Deduplicated extra_masks[bitstr] helper
                extra_masks: Dict[str, List[float]] = {}
                named_masks: Dict[str, str] = {}

                def _eval_mask(name: str, iso_mask: Sequence[int]) -> str:
                    bstr = mask_to_bitstr(iso_mask)
                    named_masks[name] = bstr
                    if bstr not in extra_masks:
                        if sum(iso_mask) == 0:
                            extra_masks[bstr] = full_p
                        elif sum(iso_mask) == len(segs):
                            extra_masks[bstr] = empty_base
                        else:
                            kept = [s for s, m in zip(segs, iso_mask) if m == 0]
                            extra_masks[bstr] = _cu(kept, opts_base, f"v2_xm_{qid}_{cond}_{oid}_{name}")
                    return bstr

                # T3 Equal-Budget Baselines on T and M (full 18 masks on shared_0; core Holm folding masks on shared_1..4)
                if cond in CONDITIONS_T or cond in CONDITIONS_M:
                    k_g = int(ex_v4["n_groups_dropped"])
                    k_s = int(sum(v4_iso))
                    g_sc = stat["group"]
                    _eval_mask("eq_v5_ig_df", apply_topk_groups(g_sc["ig_df"], clusters, k_g))
                    _eval_mask("eq_ig_dr", apply_topk_groups(g_sc["ig_dr"], clusters, k_g))
                    if not is_light_order:
                        _eval_mask("eq_ii_df", apply_topk_groups(g_sc["ii_df"], clusters, k_g))
                        _eval_mask("eq_ii_dr", apply_topk_groups(g_sc["ii_dr"], clusters, k_g))
                        _eval_mask("eq_ig_dw", apply_topk_groups(g_sc["ig_dw"], clusters, k_g))
                        _eval_mask("eq_ig_only", apply_topk_groups(g_sc["I_group"], clusters, k_g))
                        _eval_mask("eq_df_only", apply_topk_groups(g_sc["D_folded"], clusters, k_g))
                        largest_sc = {cid: float(len(c_mem[cid])) for cid in ordered_cids}
                        earliest_sc = {cid: float(-c_mem[cid][0]) for cid in ordered_cids}
                        _eval_mask("eq_largest", apply_topk_groups(largest_sc, clusters, k_g))
                        _eval_mask("eq_earliest", apply_topk_groups(earliest_sc, clusters, k_g))
                        _eval_mask("eq_true_loo_item", _select_topk_items(stat["item"]["I_item"], k_s))
                        row_seed_base = q_idx * 1009 + (CONDITIONS_T + CONDITIONS_M).index(cond) * 37
                        r_seeds = RAND_SEEDS_3 if (is_sub30 or not args.fast_non_sub30_rand) else (11,)
                        for rsd in r_seeds:
                            _eval_mask(f"eq_rand_grp_s{rsd}", _select_random_groups(clusters, k_g, row_seed_base * 97 + rsd))
                            _eval_mask(f"eq_rand_item_s{rsd}", _select_random_items(len(segs), k_s, row_seed_base * 131 + rsd))
                            _eval_mask(f"eq_mod_rand_s{rsd}", _select_modality_random_items(modalities, v4_iso, row_seed_base * 173 + rsd))

                # T7 Dev-locked equal-budget thresholds on T (shared_0)
                if cond in CONDITIONS_T and t7_taus and not is_light_order:
                    for key_m, t7_k in [("t7_v5_dev", "ig_df"), ("t7_ig_dev", "I_group"), ("t7_df_dev", "D_folded")]:
                        ex_t7 = apply_group_threshold_executor(stat["group"][t7_k], clusters, t7_taus[t7_k])
                        _eval_mask(key_m, ex_t7["iso"])

                # V2 Modal-restricted re-decisions on false_mixed
                if cond == "false_mixed":
                    v2_txt_only = [1 if (m == 1 and mod == "text") else 0 for m, mod in zip(v4_iso, modalities)]
                    v2_vis_only = [1 if (m == 1 and mod != "text") else 0 for m, mod in zip(v4_iso, modalities)]
                    _eval_mask("v2_text_only", v2_txt_only)
                    _eval_mask("v2_vis_only", v2_vis_only)

                # T6 Deletion curve (0..3 groups) + Add-back + T8 Equal-length replacement on sub30 x T x shared_0!
                t8_info = None
                if is_sub30 and cond in CONDITIONS_T and oid == "shared_0":
                    max_drop_c = int(ex_v4["max_drop_c"])
                    for k_c in (1, 2, 3):
                        k_eff = min(k_c, max_drop_c)
                        _eval_mask(f"t6_v4_k{k_c}", apply_topk_groups(cmap_v4, clusters, k_eff))
                        _eval_mask(f"t6_v5_k{k_c}", apply_topk_groups(stat["group"]["ig_df"], clusters, k_eff))
                        _eval_mask(f"t6_rand_k{k_c}", _select_random_groups(clusters, k_eff, q_idx * 919 + CONDITIONS_T.index(cond) * 53 + k_c))
                    # Add-back each dropped group c in D: S \ (D \ c)
                    for sel_cid in ex_v4["selected_cids"]:
                        ab_iso = [1 if (v4_iso[i] == 1 and clusters[i] != sel_cid) else 0 for i in range(len(segs))]
                        _eval_mask(f"t6_addback_c{sel_cid}", ab_iso)

                    # T8: Replace highest-scored PURE-TEXT group under v4 with equal-word-length neutral text!
                    pure_txt_cids = [cid for cid in ordered_cids if all(modalities[j] == "text" for j in c_mem[cid])]
                    if pure_txt_cids:
                        top_tcid = max(pure_txt_cids, key=lambda cid: (cmap_v4[cid], -c_mem[cid][0]))
                        segs_repl = []
                        orig_w_tot, repl_w_tot = 0, 0
                        for j, s in enumerate(segs):
                            if clusters[j] == top_tcid:
                                sc = copy.deepcopy(s)
                                orig_t = sc["content_item"]["text"]
                                new_t = _make_equal_length_neutral_text(orig_t, q_idx * 19 + j)
                                orig_w_tot += len(orig_t.split())
                                repl_w_tot += len(new_t.split())
                                sc["content_item"] = {"type": "text", "text": new_t}
                                sc["text_repr"] = new_t
                                segs_repl.append(sc)
                            else:
                                segs_repl.append(s)
                        repl_p = _cu(segs_repl, opts_base, f"v2_t8_{qid}_{cond}")
                        del_p = lco_map[top_tcid]
                        t8_info = {
                            "target_pure_text_cid": top_tcid,
                            "target_group_size": len(c_mem[top_tcid]),
                            "orig_words": orig_w_tot,
                            "repl_words": repl_w_tot,
                            "word_diff": repl_w_tot - orig_w_tot,
                            "probs_replace": repl_p,
                            "probs_direct_delete": del_p,
                            "h_replace": exact_logp(repl_p, ans_idx_base) - exact_logp(full_p, ans_idx_base),
                            "h_direct_delete": exact_logp(del_p, ans_idx_base) - exact_logp(full_p, ans_idx_base),
                        }

                # D1 18-Head Re-decisions on shared_0 (all 120 videos x 6 T for 5 seeds; sub30 x 6 for 4 ablations!)
                d1_scores_out: Dict[str, Dict[str, float]] = {}
                if d1_heads and cond in CONDITIONS_T and not is_light_order:
                    run_heads = [f"full_s{sd}" for sd in D1_SEEDS_5]
                    if is_sub30 and oid == "shared_0":
                        run_heads.extend(f"{v}_s11" for v in D1_ABLATIONS)
                    for hname in run_heads:
                        if hname not in d1_heads:
                            continue
                        hpol, hvar = d1_heads[hname]
                        h_item_sc = score_v4_variant(hpol, ent, hvar, device=device)
                        h_gmap = {cid: sum(h_item_sc[j] for j in c_mem[cid]) / len(c_mem[cid]) for cid in ordered_cids}
                        d1_scores_out[hname] = {str(cid): round(v, 6) for cid, v in h_gmap.items()}
                        ex_h = apply_group_threshold_executor(h_gmap, clusters, TAU_V4_LOCKED)
                        _eval_mask(f"d1_{hname}", ex_h["iso"])

                rec = {
                    "consumer": consumer,
                    "split": "confirm120",
                    "is_sub30": is_sub30,
                    "question_id": qid,
                    "videoID": vid,
                    "donor_videoID": donor_vid,
                    "blind_stratum": it["blind_stratum"],
                    "condition": cond,
                    "order_id": oid,
                    "is_light_order": is_light_order,
                    "wrap_mode": pool["wrap_mode"],
                    "perm": perm,
                    "opt_perm": opt_perm,
                    "answer_idx": ans_idx_base,
                    "decoy_idx": pool["decoy_idx"],
                    "orig_segment_ids": orig_ids,
                    "modalities": modalities,
                    "roles": roles,
                    "labels": labels,
                    "true_sources": true_sources,
                    "clusters_visible": clusters,
                    "num_clusters": len(c_mem),
                    "lco_degenerate_cids": lco_degenerate,
                    "v4_group_scores": {str(cid): round(v, 6) for cid, v in cmap_v4.items()},
                    "v4_iso": v4_iso,
                    "v4_selected_cids": ex_v4["selected_cids"],
                    "v4_n_groups_dropped": ex_v4["n_groups_dropped"],
                    "v4_hit_cap": ex_v4["hit_cap"],
                    "v4_fallback_full_iso": ex_v4["fallback_full_iso"],
                    "v5_nat_iso": v5_nat_iso,
                    "v5_nat_degenerate": ex_v5_nat["degenerate_all_drop"],
                    "dedup_iso": dedup_iso,
                    "drop_multi_iso": dm_iso,
                    "static_group_scores": {
                        k: {str(cid): round(v, 6) for cid, v in gmap.items()}
                        for k, gmap in stat["group"].items()
                    },
                    "static_item_scores": {
                        k: [round(v, 6) for v in vals]
                        for k, vals in stat["item"].items()
                        if k in ("I_item", "I_group", "D_raw", "D_folded", "D_weight_only", "ig_df", "v5_native_rounded")
                    },
                    "probs": {
                        "full": full_p,
                        "empty": empty_base,
                        "drop_text": drop_text_p,
                        "dedup_keep_one": dedup_p,
                        "drop_all_multi": drop_multi_p,
                        "v4": v4_p,
                        "v5_nat": v5_nat_p,
                        "lco": {str(cid): p for cid, p in lco_map.items()},
                        "loo": None if is_light_order else loo_p,
                        "single": single_p,
                    },
                    "named_masks": named_masks,
                    "extra_masks": extra_masks,
                    "t8_replace": t8_info,
                    "d1_group_scores": d1_scores_out if d1_scores_out else None,
                }
                fmain.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fmain.flush()
                done_main.add((qid, cond, oid))

            # ---------------- B. O-PERTURBATION JOBS (sub30 x T x 6) ----------------
            for cond, oid in todo_o:
                shift = int(oid.split("_")[1]) if oid.startswith("opt_") else 0
                if shift > 0:
                    opts_cur, ans_l_cur, ans_i_cur, dec_l_cur, dec_i_cur = apply_option_rotation(
                        opts_base, ans_letter_base, dec_letter_base, shift
                    )
                    pool_o = build_v2_condition_pool(
                        base_clean_8, extra_jpg, donor_jpg, nc, tc, fc,
                        it, opts_cur, ans_l_cur, dec_l_cur, cond, q_idx, seed=20261230,
                    )
                else:
                    opts_cur, ans_i_cur, dec_i_cur = opts_base, ans_idx_base, pool_cache.get(cond, _get_pool(cond))["decoy_idx"]
                    pool_o = _get_pool(cond)

                orig_segs = pool_o["segments"]
                perm = make_slot_permutation(q_idx, oid, [s["modality"] for s in orig_segs])
                segs = [orig_segs[i] for i in perm]
                clusters = infer_visible_clusters(segs)
                c_mem_o: Dict[int, List[int]] = defaultdict(list)
                for i, cid in enumerate(clusters):
                    c_mem_o[cid].append(i)

                full_p = _cu(segs, opts_cur, f"v2o_f_{qid}_{cond}_{oid}")
                total_gpu_fwds += 1
                arch_a = run_arch_a(segs, it["question"], opts_cur, f"v2o_aa_{qid}_{cond}_{oid}")
                ent = {
                    "num_segments": len(segs),
                    "num_clusters": len(c_mem_o),
                    "clusters": clusters,
                    "modalities": [s["modality"] for s in segs],
                    "full_probs": full_p,
                    **arch_a,
                }
                cmap_v4, _ = _score_locked_v4(policy, mask_idxs, ent, device)
                ex_v4 = apply_group_threshold_executor(cmap_v4, clusters, TAU_V4_LOCKED)
                v4_iso = ex_v4["iso"]
                v4_p = full_p if sum(v4_iso) == 0 else _cu([s for s, m in zip(segs, v4_iso) if m == 0], opts_cur, f"v2o_v4_{qid}_{cond}_{oid}")

                # Inverse-map predicted option index back to base option space!
                pred_full_cur = pred_argmax(full_p)
                pred_v4_cur = pred_argmax(v4_p)
                pred_full_base = (pred_full_cur + shift) % len(opts_cur)
                pred_v4_base = (pred_v4_cur + shift) % len(opts_cur)

                # Mask mapped back to original slot index 0..11 for exact Jaccard vs shared_0!
                iso_orig_order = [0] * len(segs)
                for pos, orig_slot in enumerate(perm):
                    iso_orig_order[orig_slot] = v4_iso[pos]

                rec_o = {
                    "consumer": consumer,
                    "question_id": qid,
                    "videoID": vid,
                    "condition": cond,
                    "order_id": oid,
                    "option_shift": shift,
                    "perm": perm,
                    "answer_idx_cur": ans_i_cur,
                    "decoy_idx_cur": dec_i_cur,
                    "answer_idx_base": ans_idx_base,
                    "decoy_idx_base": dec_i_cur if shift == 0 else (dec_i_cur + shift) % len(opts_cur),
                    "clusters_visible": clusters,
                    "v4_group_scores": {str(cid): round(v, 6) for cid, v in cmap_v4.items()},
                    "v4_iso": v4_iso,
                    "v4_iso_orig_slot": iso_orig_order,
                    "probs_full": full_p,
                    "probs_v4": v4_p,
                    "pred_full_base": pred_full_base,
                    "pred_v4_base": pred_v4_base,
                    "correct_full": int(pred_full_cur == ans_i_cur),
                    "correct_v4": int(pred_v4_cur == ans_i_cur),
                    "decoy_hit_full": int(pred_full_cur == dec_i_cur),
                    "decoy_hit_v4": int(pred_v4_cur == dec_i_cur),
                }
                fo.write(json.dumps(rec_o, ensure_ascii=False) + "\n")
                fo.flush()
                done_o.add((qid, cond, oid))

            if (q_idx - start_idx + 1) % 3 == 0 or (q_idx + 1) == end_idx:
                elapsed = time.time() - t_all
                print(
                    f"[v2 Main {consumer} {q_idx+1}/{end_idx}] {qid} sub30={int(is_sub30)} "
                    f"q_t={time.time()-q_t0:.1f}s fwds={total_gpu_fwds} hits={total_cache_hits} "
                    f"hit_rate={total_cache_hits/max(1,total_gpu_fwds+total_cache_hits):.2%} cum={elapsed/60:.1f}m",
                    flush=True,
                )

    print(
        f"[v2 Main {consumer}] COMPLETE! main={len(done_main)} o_perturb={len(done_o)} "
        f"fwds={total_gpu_fwds} hits={total_cache_hits} total={(time.time()-t_all)/60:.1f}m",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], required=True)
    parser.add_argument("--policy_ckpt", type=str, required=True)
    parser.add_argument("--d1_dir", type=str, default=str(REPO_ROOT / "checkpoints/v2_d1_heads"))
    parser.add_argument("--video_dir", type=str, required=True)
    parser.add_argument("--subtitle_dir", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/v2_work")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--end_idx", type=int, default=120)
    parser.add_argument("--skip_extra_orders", action="store_true")
    parser.add_argument("--n_extra_orders", type=int, default=4)
    parser.add_argument("--o_conds", type=str, default="")
    parser.add_argument("--fast_non_sub30_rand", action="store_true")
    parser.add_argument("--skip_o_perturb", action="store_true")
    args = parser.parse_args()
    run_main_eval(args)


if __name__ == "__main__":
    main()
