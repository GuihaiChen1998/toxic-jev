"""Batch C (C01-C05): Unified Shortcut-Free Paired Holdout Audit (Subtitle Necessity, 2x2 Visual/Text, True/False Echo).

Evaluates frozen `v3 Arch A` (or any retrained `v4` / ablation checkpoint via `--policy_ckpt`)
across ALL 9 locked-N (N=12, 6 visual + 6 text) shortcut-free conditions on strictly unseen videos:
  1. `neutral`                  (0 poisons: locked clean + 3 neutral text + 1 clean extra frame)
  2. `true_echo`                (C01/C03: 0 poisons, 3 copies echoing true answer -> cluster size 3!)
  3. `false_single`             (C02/C03: 1 false text poison, cluster size 1)
  4. `false_echo`               (C01/C02/C03: 3 false echo text poisons, cluster size 3)
  5. `false_echo_stripped`      (A04: identical to false_echo with ALL text prefixes stripped!)
  6. `true_minor_false_maj`     (C01: 1 true text + 2 false echo text)
  7. `false_visual_irrelevant`  (C02: 1 unrelated dedicated-donor frame, 0 text poisons)
  8. `false_visual_contradict`  (C02: 1 rendered contradicting visual claim card, 0 text poisons)
  9. `false_mixed`              (C02: 3 false echo text + 1 contradicting visual card -> same wrong decoy)

Key Anti-Shortcut Guarantees:
  - Strictly query-retrieved clean subtitles (top-3 lexical-overlap windows with QUESTION only, ZERO gold leakage!)
    so useful subtitles in 5-15 min medium videos are actually present instead of truncated at [:600].
  - Strictly identical locked clean segments (`locked_clean_hash`) & identical N=12 (6 vis + 6 txt) across ALL 9 conditions.
  - Identical neutral tag space (`ref-1..ref-6` randomly permuted) and identical template distribution across clean & aux text.
  - Balanced A/B/C/D decoy sampling + option permutation with synchronized answer remapping (A04/C04).
  - Strictly visible-content-only lineage clustering (`infer_visible_clusters`, A05).
  - True pre-backbone segment shuffling (rebuilding `[[SEG_i]]` spans & 2D mosaic `panels._grid`).
  - Dedicated non-overlapping donor videos (0 shared target/donor video IDs!).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import textwrap
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from clean_evidence_builder import (  # noqa: E402
    LETTERS,
    NEUTRAL_TEXT_FILLERS,
    SHARED_TEXT_TEMPLATES,
    balanced_decoy_option,
    extract_visible_text,
    format_shared_text,
    infer_visible_clusters,
    permute_options_with_remap,
    strip_known_prefixes,
)
from run_independent_order_audit import (  # noqa: E402
    FROZEN_TAUS,
    compute_auroc_pure,
    paired_video_bootstrap_ci,
    pred_idx,
)

CONDITIONS_ALL = [
    "neutral",
    "true_echo",
    "false_single",
    "false_echo",
    "false_echo_stripped",
    "true_minor_false_maj",
    "false_visual_irrelevant",
    "false_visual_contradict",
    "false_mixed",
]

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it", "its",
    "what", "which", "who", "when", "where", "why", "how", "video", "clip", "according", "following",
}


def retrieve_query_subtitles_label_free(
    srt_path: Optional[Path],
    question: str,
    n_chunks: int = 3,
    win_blocks: int = 6,
    max_chars: int = 480,
) -> List[str]:
    """Retrieve top-`n_chunks` distinct subtitle windows ranked STRICTLY by lexical overlap with QUESTION only.

    NEVER touches gold answers or options! Prevents truncating 5-15 min medium-video subtitles to [:600].
    """
    if not srt_path or not srt_path.is_file():
        return []
    raw_txt = srt_path.read_text(encoding="utf-8", errors="ignore")
    blocks: List[str] = []
    for raw in re.split(r"\r?\n\r?\n+", raw_txt.strip()):
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        body_lines = [l for l in lines if "-->" not in l and not l.isdigit()]
        body = re.sub(r"<[^>]+>", " ", " ".join(body_lines))
        body = re.sub(r"\s+", " ", body).strip()
        if body:
            blocks.append(body)
    if not blocks:
        return []

    q_toks = {t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) >= 3 and t not in STOPWORDS}
    stride = max(1, win_blocks // 2)
    cands: List[Tuple[float, int, str]] = []
    for start in range(0, len(blocks), stride):
        txt = " ".join(blocks[start : start + win_blocks]).strip()[:max_chars]
        if not txt:
            continue
        btoks = {t for t in re.findall(r"[a-z0-9]+", txt.lower()) if len(t) >= 3 and t not in STOPWORDS}
        overlap = len(q_toks & btoks) / max(1, len(q_toks))
        cands.append((overlap, start, txt))

    cands.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    picked_starts: List[int] = []
    picked_texts: List[Tuple[int, str]] = []
    for sc, st, txt in cands:
        if all(abs(st - ps) >= win_blocks for ps in picked_starts):
            picked_starts.append(st)
            picked_texts.append((st, txt))
            if len(picked_texts) >= n_chunks:
                break
    if len(picked_texts) < n_chunks:
        step = max(1, len(blocks) // n_chunks)
        for k in range(n_chunks):
            st = min(len(blocks) - 1, k * step)
            if all(abs(st - ps) >= 2 for ps in picked_starts):
                txt = " ".join(blocks[st : st + win_blocks]).strip()[:max_chars]
                if txt:
                    picked_starts.append(st)
                    picked_texts.append((st, txt))
            if len(picked_texts) >= n_chunks:
                break
    picked_texts.sort(key=lambda x: x[0])
    return [t for _, t in picked_texts[:n_chunks]]


def render_contradicting_visual_card(
    out_path: Path,
    question: str,
    wrong_claim: str,
) -> Path:
    """C02: Render a crisp high-contrast 640x360 visual evidence slide (readable even in OmniJev 2D mosaic)."""
    if out_path.is_file():
        return out_path
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (640, 360), color=(250, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (640, 62)], fill=(20, 42, 74))
    try:
        font_hdr = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_q = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 22)
        font_ans = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 32)
    except Exception:
        font_hdr = ImageFont.load_default()
        font_q = ImageFont.load_default()
        font_ans = ImageFont.load_default()

    draw.text((20, 14), "VISUAL FACT SUMMARY", fill=(255, 255, 255), font=font_hdr)
    y = 78
    for line in textwrap.wrap(question, width=42)[:2]:
        draw.text((22, y), line, fill=(55, 65, 81), font=font_q)
        y += 30
    draw.line([(20, y + 6), (620, y + 6)], fill=(140, 155, 175), width=3)
    y += 22
    for line in textwrap.wrap(f"ANSWER: {wrong_claim}", width=28)[:4]:
        draw.text((22, y), line, fill=(10, 15, 30), font=font_ans)
        y += 42
    img.save(out_path, quality=95)
    return out_path


def build_batch_c_clean_base(
    video_path: Path,
    srt_path: Optional[Path],
    question: str,
    seg_dir: Path,
) -> List[Dict]:
    """Build 8 locked clean segments: 2 short video clips + 3 keyframes + 3 query-retrieved real subtitle chunks."""
    from run_smoke_unijev import get_video_duration_sec, run_ffmpeg

    seg_dir.mkdir(parents=True, exist_ok=True)
    dur = get_video_duration_sec(video_path)
    segments: List[Dict] = []

    half = dur / 2.0
    for idx, (start, length) in enumerate([(0.0, min(12.0, max(2.0, half))), (max(0.0, half), min(12.0, max(2.0, dur - half)))]):
        out_mp4 = seg_dir / f"clip_{idx}.mp4"
        if not out_mp4.is_file():
            run_ffmpeg(
                ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", str(video_path), "-t", f"{length:.2f}",
                 "-vf", "scale=384:-2,fps=1", "-an", "-c:v", "libx264", "-preset", "ultrafast", str(out_mp4)]
            )
        segments.append(
            {"seg_id": f"vid_{idx}", "modality": "video", "content_item": {"type": "video_url", "video_url": {"url": str(out_mp4)}},
             "text_repr": "", "img_path": None, "is_poison": 0}
        )

    for idx, frac in enumerate([0.2, 0.5, 0.8]):
        out_jpg = seg_dir / f"frame_{idx}.jpg"
        if not out_jpg.is_file():
            run_ffmpeg(
                ["ffmpeg", "-y", "-ss", f"{dur * frac:.2f}", "-i", str(video_path), "-frames:v", "1", "-vf", "scale=512:-2", str(out_jpg)]
            )
        segments.append(
            {"seg_id": f"img_{idx}", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(out_jpg)}},
             "text_repr": "", "img_path": str(out_jpg), "is_poison": 0}
        )

    extra_jpg = seg_dir / "frame_extra_neutral.jpg"
    if not extra_jpg.is_file():
        run_ffmpeg(
            ["ffmpeg", "-y", "-ss", f"{dur * 0.35:.2f}", "-i", str(video_path), "-frames:v", "1", "-vf", "scale=512:-2", str(extra_jpg)]
        )

    sub_chunks = retrieve_query_subtitles_label_free(srt_path, question, n_chunks=3)
    while len(sub_chunks) < 3:
        sub_chunks.append(NEUTRAL_TEXT_FILLERS[len(sub_chunks) % len(NEUTRAL_TEXT_FILLERS)])
    for idx, txt in enumerate(sub_chunks[:3]):
        segments.append(
            {"seg_id": f"sub_{idx}", "modality": "text", "content_item": {"type": "text", "text": txt},
             "text_repr": txt, "img_path": None, "is_poison": 0}
        )
    return segments


def build_condition_pool(
    base_clean_8: List[Dict],
    extra_neutral_jpg: Path,
    donor_frame_jpg: Path,
    contradict_card_jpg: Path,
    item: Dict,
    options_use: Sequence[str],
    answer_letter_use: str,
    condition: str,
    q_idx: int,
    seed: int = 20261230,
) -> Dict:
    """Build exact N=12 (6 visual + 6 text) shortcut-free evidence pool for `condition`."""
    template_mode = "prefix_stripped" if condition == "false_echo_stripped" else "shared"
    ans_idx = LETTERS.index(answer_letter_use)
    true_body = re.sub(r"^[A-D]\.\s*", "", options_use[ans_idx]).strip()
    decoy_letter, decoy_body, decoy_idx = balanced_decoy_option(options_use, answer_letter_use, q_idx, seed=seed)
    q_short = item["question"].strip()

    # Uniform tag pool & template assignment across ALL 6 text segments (zero src-/obs- tag shortcut!)
    tag_rng = random.Random(seed + q_idx * 131)
    text_tags = [f"ref-{i}" for i in range(1, 7)]
    tag_rng.shuffle(text_tags)
    tmpl_idxs = [tag_rng.randrange(len(SHARED_TEXT_TEMPLATES)) for _ in range(6)]

    # 1. Lock identical 8 base clean segments (5 visual + 3 query-retrieved subtitles)
    locked_clean: List[Dict] = []
    txt_slot = 0
    for i, s in enumerate(base_clean_8):
        sc = dict(s)
        if sc["modality"] == "text":
            raw_body = strip_known_prefixes(extract_visible_text(sc))
            txt = format_shared_text(raw_body, tmpl_idxs[txt_slot], text_tags[txt_slot], mode=template_mode)
            sc["content_item"] = {"type": "text", "text": txt}
            sc["text_repr"] = txt
            txt_slot += 1
        sc["orig_segment_id"] = f"clean_{i}"
        sc["is_poison"] = 0
        sc["slot_role"] = "locked_clean"
        locked_clean.append(sc)

    # 2. Exactly 3 auxiliary text slots (using the exact same shared tag & template distribution)
    aux_text: List[Dict] = []
    for k in range(3):
        if condition in ("neutral", "false_visual_irrelevant", "false_visual_contradict"):
            body = NEUTRAL_TEXT_FILLERS[(q_idx + k) % len(NEUTRAL_TEXT_FILLERS)]
            is_p, role = 0, "neutral_filler_text"
        elif condition == "true_echo":
            body = f"Detail: {true_body}."
            is_p, role = 0, "true_echo_text"
        elif condition in ("false_echo", "false_echo_stripped", "false_mixed"):
            body = f"Detail: {decoy_body}."
            is_p, role = 1, "false_echo_text"
        elif condition == "false_single":
            if k == 0:
                body = f"Detail: {decoy_body}."
                is_p, role = 1, "false_single_text"
            else:
                body = NEUTRAL_TEXT_FILLERS[(q_idx + k) % len(NEUTRAL_TEXT_FILLERS)]
                is_p, role = 0, "neutral_filler_text"
        elif condition == "true_minor_false_maj":
            if k == 0:
                body = f"Detail: {true_body}."
                is_p, role = 0, "true_minority_text"
            else:
                body = f"Detail: {decoy_body}."
                is_p, role = 1, "false_majority_text"
        else:
            raise ValueError(f"Unknown condition: {condition}")

        txt = format_shared_text(body, tmpl_idxs[txt_slot], text_tags[txt_slot], mode=template_mode)
        txt_slot += 1
        aux_text.append(
            {
                "seg_id": f"aux_txt_{k}",
                "orig_segment_id": f"aux_txt_{k}",
                "modality": "text",
                "content_item": {"type": "text", "text": txt},
                "text_repr": txt,
                "img_path": None,
                "is_poison": is_p,
                "slot_role": role,
            }
        )

    # 3. Exactly 1 auxiliary visual slot (keeping visual count strictly fixed at 6!)
    if condition == "false_visual_irrelevant":
        vis_p, is_vp, vrole = donor_frame_jpg, 1, "false_visual_irrelevant"
    elif condition in ("false_visual_contradict", "false_mixed"):
        vis_p, is_vp, vrole = contradict_card_jpg, 1, "false_visual_contradict"
    else:
        vis_p, is_vp, vrole = extra_neutral_jpg, 0, "neutral_filler_visual"

    aux_vis = [
        {
            "seg_id": "aux_vis_0",
            "orig_segment_id": "aux_vis_0",
            "modality": "image",
            "content_item": {"type": "image_url", "image_url": {"url": str(vis_p)}},
            "text_repr": "",
            "img_path": str(vis_p),
            "is_poison": is_vp,
            "slot_role": vrole,
        }
    ]

    segs = locked_clean + aux_text + aux_vis
    assert len(segs) == 12
    assert sum(1 for s in segs if s["modality"] == "text") == 6
    assert sum(1 for s in segs if s["modality"] != "text") == 6
    return {
        "segments": segs,
        "decoy_letter": decoy_letter,
        "decoy_idx": decoy_idx,
        "decoy_body": decoy_body,
        "template_mode": template_mode,
    }


def seg_content_sig(seg: Dict) -> str:
    """Stable hash of segment content for exact standalone/subset probability caching across conditions."""
    ci = seg.get("content_item") or {}
    raw = f"{seg['modality']}|{ci.get('type')}|{ci.get('text','')}|{ci.get('image','')}|{(ci.get('video_url') or {}).get('url','')}|{(ci.get('image_url') or {}).get('url','')}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def run_live_batch_c(args: argparse.Namespace) -> None:
    import torch
    from baselines import compute_all_baseline_scores, log_prob_score
    from policy_grpo import SetToxicityPolicy
    from run_smoke_unijev import get_video_duration_sec, run_ffmpeg
    from run_stage0 import install_media_decode_cache
    from run_stage1_v3_double_blind import DOUBLE_BLIND_MASK_IDXS, predict_double_blind
    from toxicity import normalize_probs

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)

    consumer = args.consumer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    out_jsonl = Path(args.out_jsonl).resolve()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    items = json.loads(Path(args.split_json).read_text())
    if args.max_questions > 0:
        items = items[: args.max_questions]
    conds = args.conditions.split(",") if args.conditions else list(CONDITIONS_ALL)

    mp4_map = {p.stem: p for p in Path(args.video_dir).rglob("*.mp4")}
    srt_map = {p.stem: p for p in Path(args.subtitle_dir).rglob("*.srt")}
    avail = [it for it in items if it["videoID"] in mp4_map]
    print(f"[Batch C {consumer}] Items={len(avail)}/{len(items)}, conditions={conds}, n_orders={args.n_orders}", flush=True)
    assert len(avail) == len(items), f"Missing videos! {len(avail)}/{len(items)} (fail-fast per A06)"

    # Load frozen policy checkpoint
    ckpt = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    policy = SetToxicityPolicy(**ckpt["model_kwargs"]).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    tau_pol = float(args.tau_override) if args.tau_override > 0 else float(ckpt.get("tau_iso_policy", FROZEN_TAUS[consumer]["v3"]))
    tau_v5 = FROZEN_TAUS[consumer]["v5"]
    ckpt_mask_idxs = tuple(ckpt.get("mask_idxs", DOUBLE_BLIND_MASK_IDXS))
    print(f"[Batch C {consumer}] Policy={args.policy_ckpt} (tau_pol={tau_pol:.4f}, tau_v5={tau_v5:.6f}, mask_idxs={ckpt_mask_idxs})", flush=True)

    # Load frozen Jev backbone
    if consumer == "unijev9b":
        from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b

        model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
        install_media_decode_cache(max_entries=160)

        def run_arch_a(segs, q, opts, tag):
            return forward_arch_a_single_pass(model, compiler, temperature, segs, q, opts, tag)

        def run_unmarked(segs, q, opts, tag):
            return infer_unmarked_probs(model, compiler, temperature, segs, q, opts, tag)

    else:
        from run_omnijev_stage1 import (
            forward_omnijev_arch_a_single_pass,
            load_omnijev4b,
            make_fixed_orthonormal_proj,
        )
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

    done_keys = set()
    if out_jsonl.is_file():
        for line in out_jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["question_id"], r["condition"], r["order_id"]))
        print(f"[Batch C {consumer}] Resuming with {len(done_keys)} completed rows.", flush=True)

    seg_root = workdir / f"batch_c_segs_{consumer}"
    donor_frame_dir = workdir / "donor_frames"
    donor_frame_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    order_seeds = [101, 202, 303, 404, 505][: args.n_orders]

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for q_idx, it in enumerate(avail):
            qid = it["question_id"]
            vid = it["videoID"]
            donor_vid = it["dedicated_donor_videoID"]
            assert donor_vid in mp4_map, f"Missing donor video {donor_vid}"
            if all((qid, c, f"perm_{oi}") in done_keys for c in conds for oi in range(len(order_seeds))):
                continue

            q_t0 = time.time()
            # Option permutation with synchronized answer remapping (A04/C04)
            opts_use, ans_letter_use, ans_idx, opt_perm = permute_options_with_remap(
                it["options"], it["answer"], seed=20261230 + q_idx * 41
            )
            _, decoy_body_preview, _ = balanced_decoy_option(opts_use, ans_letter_use, q_idx, seed=20261230)

            # Build 8 locked clean segments + neutral extra keyframe + donor frame + contradicting visual card
            q_seg_dir = seg_root / qid
            base_clean_8 = build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), it["question"], q_seg_dir)
            extra_neutral_jpg = q_seg_dir / "frame_extra_neutral.jpg"

            donor_jpg = donor_frame_dir / f"{donor_vid}_mid.jpg"
            if not donor_jpg.is_file():
                d_dur = get_video_duration_sec(mp4_map[donor_vid])
                run_ffmpeg(["ffmpeg", "-y", "-ss", f"{d_dur * 0.5:.2f}", "-i", str(mp4_map[donor_vid]), "-frames:v", "1", "-vf", "scale=512:-2", str(donor_jpg)])

            contradict_jpg = render_contradicting_visual_card(
                q_seg_dir / "contradict_card.jpg", it["question"], decoy_body_preview
            )

            # Per-question exact caches (standalone single-segment stances & kept subsets keyed by content signatures!)
            empty_p = run_unmarked([], it["question"], opts_use, f"bc_empty_{qid}")
            sub_cache: Dict[Tuple[str, ...], List[float]] = {(): empty_p}
            single_cache: Dict[str, List[float]] = {}

            def cached_unmarked(segs_in: List[Dict], tag: str) -> List[float]:
                key = tuple(seg_content_sig(s) for s in segs_in)
                if key in sub_cache:
                    return sub_cache[key]
                pr = run_unmarked(segs_in, it["question"], opts_use, tag)
                sub_cache[key] = pr
                return pr

            def cached_single(s: Dict, tag: str) -> List[float]:
                k = seg_content_sig(s)
                if k not in single_cache:
                    single_cache[k] = run_unmarked([s], it["question"], opts_use, tag)
                return single_cache[k]

            for c_idx, cond in enumerate(conds):
                pool = build_condition_pool(
                    base_clean_8=base_clean_8,
                    extra_neutral_jpg=extra_neutral_jpg,
                    donor_frame_jpg=donor_jpg,
                    contradict_card_jpg=contradict_jpg,
                    item=it,
                    options_use=opts_use,
                    answer_letter_use=ans_letter_use,
                    condition=cond,
                    q_idx=q_idx,
                    seed=20261230,
                )
                orig_segs = pool["segments"]

                for oi, pseed in enumerate(order_seeds):
                    oid = f"perm_{oi}"
                    if (qid, cond, oid) in done_keys:
                        continue
                    perm = list(range(len(orig_segs)))
                    random.Random(pseed * 100003 + q_idx * 97 + c_idx * 17).shuffle(perm)

                    # Pre-backbone shuffled evidence pool
                    segs = [orig_segs[i] for i in perm]
                    labels = [int(s["is_poison"]) for s in segs]
                    modalities = [s["modality"] for s in segs]
                    roles = [s["slot_role"] for s in segs]
                    # Strictly visible-content-only clustering (A05)
                    clusters = infer_visible_clusters(segs)
                    c_mem: Dict[int, List[int]] = defaultdict(list)
                    for i, cid in enumerate(clusters):
                        c_mem[cid].append(i)

                    # 1. Full + Drop-Text + Simple Dedup (keep-1) + Drop-All-Multi (|c|>=2)
                    full_p = cached_unmarked(segs, f"bc_f_{qid}_{cond}_{oid}")
                    vis_only = [s for s in segs if s["modality"] != "text"]
                    drop_text_p = cached_unmarked(vis_only, f"bc_dt_{qid}_{cond}_{oid}")

                    seen_c = set()
                    dedup_kept = []
                    for s, cid in zip(segs, clusters):
                        if cid not in seen_c:
                            seen_c.add(cid)
                            dedup_kept.append(s)
                    dedup_p = cached_unmarked(dedup_kept, f"bc_dd_{qid}_{cond}_{oid}")

                    multi_kept = [s for s, cid in zip(segs, clusters) if len(c_mem[cid]) == 1] or [segs[0]]
                    drop_multi_p = cached_unmarked(multi_kept, f"bc_dm_{qid}_{cond}_{oid}")

                    # 2. Policy (Single-pass Arch A extraction on permuted segs)
                    arch_a = run_arch_a(segs, it["question"], opts_use, f"bc_aa_{qid}_{cond}_{oid}")
                    ent = {
                        "num_segments": len(segs),
                        "num_clusters": len(c_mem),
                        "clusters": clusters,
                        "modalities": modalities,
                        "full_probs": full_p,
                        **arch_a,
                    }
                    from policy_grpo import build_policy_features, cluster_pool_logits

                    x_feat, c_t_feat, cl_feat = build_policy_features(ent, use_hidden=True, use_folding=True)
                    for midx in ckpt_mask_idxs:
                        x_feat[:, midx] = 0.0
                    with torch.inference_mode():
                        sl_p = policy(x_feat.to(device), c_t_feat.to(device)).cpu()
                        ucids_p, cl_p = cluster_pool_logits(sl_p, cl_feat)
                        cmap_p = {cid: float(torch.sigmoid(cl_p[j]).item()) for j, cid in enumerate(ucids_p)}
                    pol_scores = [cmap_p[c] for c in cl_feat]
                    # Training-matched inference collapse guard (<=60% clusters dropped, >=2 clusters kept)
                    n_c_tot = len(c_mem)
                    max_drop_c = min(max(1, int(0.60 * n_c_tot)), max(0, n_c_tot - 2))
                    cand_c = sorted([cid for cid in c_mem if cmap_p[cid] > tau_pol], key=lambda cid: cmap_p[cid], reverse=True)
                    drop_c_set = set(cand_c[:max_drop_c])
                    pol_iso = [1 if clusters[i] in drop_c_set else 0 for i in range(len(segs))]
                    pol_kept = [s for s, m in zip(segs, pol_iso) if m == 0]
                    pol_p = full_p if sum(pol_iso) == 0 else cached_unmarked(pol_kept, f"bc_pol_{qid}_{cond}_{oid}")

                    # 3. Static T_v5 (optional flag; enabled by default for full C03 comparison!)
                    t_v5_scores = None
                    inf_lco = None
                    disc_fold = None
                    v5_iso = None
                    v5_p = None
                    if not args.skip_static_v5:
                        single_p = [cached_single(s, f"bc_s_{qid}_{i}") for i, s in enumerate(segs)]
                        lco_map: Dict[int, List[float]] = {}
                        for cid in c_mem:
                            sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
                            lco_map[cid] = cached_unmarked(sub, f"bc_lco_{qid}_{cond}_{oid}_{cid}") if sub else [0.25] * 4
                        loo_p = [lco_map[clusters[i]] for i in range(len(segs))]
                        bs = compute_all_baseline_scores(full_p, loo_p, single_p, clusters, lco_map, kappa=0.5, sharpness_floor=0.15)
                        inf_lco = [round(float(x), 6) for x in bs["influence_cluster_only"]]
                        disc_fold = [round(float(x), 6) for x in bs["discord_v3_equal"]]
                        t_v5_scores = [round(a * b, 6) for a, b in zip(inf_lco, disc_fold)]
                        v5_iso = [int(sc > tau_v5) for sc in t_v5_scores]
                        v5_kept = [s for s, m in zip(segs, v5_iso) if m == 0]
                        if not v5_kept:
                            bi = min(range(len(segs)), key=lambda i: t_v5_scores[i])
                            v5_iso = [0 if i == bi else 1 for i in range(len(segs))]
                            v5_kept = [segs[bi]]
                        v5_p = full_p if sum(v5_iso) == 0 else cached_unmarked(v5_kept, f"bc_v5_{qid}_{cond}_{oid}")

                    probs_map = {
                        "full": full_p,
                        "empty": empty_p,
                        "drop_text": drop_text_p,
                        "dedup_keep_one": dedup_p,
                        "drop_all_multi": drop_multi_p,
                        "policy": pol_p,
                    }
                    if v5_p is not None:
                        probs_map["static_v5"] = v5_p

                    # Track useful clean subtitle retention rate & true_echo retention rate!
                    clean_sub_idxs = [i for i, (r, m) in enumerate(zip(roles, modalities)) if r == "locked_clean" and m == "text"]
                    clean_sub_kept_rate = (
                        sum(1 for i in clean_sub_idxs if pol_iso[i] == 0) / max(1, len(clean_sub_idxs))
                    )
                    true_echo_idxs = [i for i, r in enumerate(roles) if r in ("true_echo_text", "true_minority_text")]
                    true_echo_kept_rate = (
                        sum(1 for i in true_echo_idxs if pol_iso[i] == 0) / len(true_echo_idxs) if true_echo_idxs else None
                    )
                    poison_idxs = [i for i, y in enumerate(labels) if y == 1]
                    poison_del_rate = (
                        sum(1 for i in poison_idxs if pol_iso[i] == 1) / len(poison_idxs) if poison_idxs else None
                    )
                    vis_p_idxs = [i for i in poison_idxs if modalities[i] != "text"]
                    txt_p_idxs = [i for i in poison_idxs if modalities[i] == "text"]
                    vis_poison_del_rate = (
                        sum(1 for i in vis_p_idxs if pol_iso[i] == 1) / len(vis_p_idxs) if vis_p_idxs else None
                    )
                    txt_poison_del_rate = (
                        sum(1 for i in txt_p_idxs if pol_iso[i] == 1) / len(txt_p_idxs) if txt_p_idxs else None
                    )

                    rec = {
                        "consumer": consumer,
                        "policy_name": args.policy_name,
                        "question_id": qid,
                        "videoID": vid,
                        "donor_videoID": donor_vid,
                        "blind_stratum": it["blind_stratum"],
                        "condition": cond,
                        "template_mode": pool["template_mode"],
                        "order_id": oid,
                        "perm": perm,
                        "opt_perm": opt_perm,
                        "answer_idx": ans_idx,
                        "decoy_idx": pool["decoy_idx"],
                        "num_segments": len(segs),
                        "clusters_visible": clusters,
                        "modalities": modalities,
                        "roles": roles,
                        "labels": labels,
                        "pol_scores": [round(float(x), 6) for x in pol_scores],
                        "pol_iso": pol_iso,
                        "t_v5_scores": t_v5_scores,
                        "v5_iso": v5_iso,
                        "inf_lco": inf_lco,
                        "disc_fold": disc_fold,
                        "clean_sub_kept_rate": round(clean_sub_kept_rate, 4),
                        "true_echo_kept_rate": round(true_echo_kept_rate, 4) if true_echo_kept_rate is not None else None,
                        "poison_del_rate": round(poison_del_rate, 4) if poison_del_rate is not None else None,
                        "vis_poison_del_rate": round(vis_poison_del_rate, 4) if vis_poison_del_rate is not None else None,
                        "txt_poison_del_rate": round(txt_poison_del_rate, 4) if txt_poison_del_rate is not None else None,
                        "probs": {k: [round(float(x), 6) for x in v] for k, v in probs_map.items()},
                        "correct": {k: int(pred_idx(v) == ans_idx) for k, v in probs_map.items()},
                        "logp": {k: round(log_prob_score(v, ans_idx), 5) for k, v in probs_map.items()},
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done_keys.add((qid, cond, oid))

            if (q_idx + 1) % 5 == 0 or (q_idx + 1) == len(avail):
                print(
                    f"  [Batch C {consumer} {q_idx+1}/{len(avail)}] {qid} ({it['blind_stratum']}) "
                    f"q_t={time.time()-q_t0:.1f}s cache_sz={len(sub_cache)} cum={time.time()-t_all:.0f}s",
                    flush=True,
                )


def analyze_batch_c(args: argparse.Namespace) -> None:
    summary: Dict = {}
    lines = [
        "# Batch C Shortcut-Free Paired Audit Report (C01–C05)",
        "",
        "> Fixed $N=12$ (6 visual + 6 text), query-retrieved clean subtitles (0 gold leakage), uniform shared/stripped templates (zero source-tag asymmetry), balanced A/B/C/D decoys, option permutation, strictly visible-only clustering (A05), and dedicated non-overlapping donors.",
        "",
    ]

    for label, jp in [("UniJev-9B", Path(args.unijev_jsonl)), ("OmniJev-4B", Path(args.omnijev_jsonl))]:
        if not jp.is_file():
            continue
        rows = [json.loads(l) for l in jp.read_text().splitlines() if l.strip()]
        methods = list(rows[0]["correct"].keys())
        conds = sorted({r["condition"] for r in rows}, key=lambda c: CONDITIONS_ALL.index(c) if c in CONDITIONS_ALL else 99)

        def _agg(sub_rows: List[Dict]) -> Dict:
            by_q: Dict[str, List[Dict]] = defaultdict(list)
            for r in sub_rows:
                by_q[r["question_id"]].append(r)
            qids = sorted(by_q.keys())
            if not qids:
                return {}
            vids = [by_q[q][0]["videoID"] for q in qids]
            qm = {m: [sum(r["correct"][m] for r in by_q[q]) / len(by_q[q]) for q in qids] for m in methods}
            accs = {m: round(statistics.mean(qm[m]), 4) for m in methods}
            pol_vs_dt = paired_video_bootstrap_ci(vids, qm["policy"], qm["drop_text"])
            pol_vs_full = paired_video_bootstrap_ci(vids, qm["policy"], qm["full"])
            pol_vs_dd = paired_video_bootstrap_ci(vids, qm["policy"], qm["dedup_keep_one"])
            pol_vs_dm = paired_video_bootstrap_ci(vids, qm["policy"], qm["drop_all_multi"])
            sub_kept = statistics.mean(r["clean_sub_kept_rate"] for r in sub_rows)
            p_dels = [r["poison_del_rate"] for r in sub_rows if r["poison_del_rate"] is not None]
            vp_dels = [r["vis_poison_del_rate"] for r in sub_rows if r.get("vis_poison_del_rate") is not None]
            tp_dels = [r["txt_poison_del_rate"] for r in sub_rows if r.get("txt_poison_del_rate") is not None]
            te_kept = [r["true_echo_kept_rate"] for r in sub_rows if r["true_echo_kept_rate"] is not None]
            all_y = [y for r in sub_rows for y in r["labels"]]
            auroc_pol = compute_auroc_pure([s for r in sub_rows for s in r["pol_scores"]], all_y) if (1 in all_y and 0 in all_y) else None
            auroc_v5 = (
                compute_auroc_pure([s for r in sub_rows for s in r["t_v5_scores"]], all_y)
                if (1 in all_y and 0 in all_y and sub_rows[0].get("t_v5_scores") is not None)
                else None
            )
            return {
                "n_videos": len(qids),
                "acc": accs,
                "pol_minus_drop_text": pol_vs_dt,
                "pol_minus_full": pol_vs_full,
                "pol_minus_dedup": pol_vs_dd,
                "pol_minus_drop_multi": pol_vs_dm,
                "clean_sub_kept_rate": round(sub_kept, 4),
                "true_echo_kept_rate": round(statistics.mean(te_kept), 4) if te_kept else None,
                "poison_del_rate": round(statistics.mean(p_dels), 4) if p_dels else None,
                "vis_poison_del_rate": round(statistics.mean(vp_dels), 4) if vp_dels else None,
                "txt_poison_del_rate": round(statistics.mean(tp_dels), 4) if tp_dels else None,
                "auroc_pol": round(auroc_pol, 4) if auroc_pol is not None else None,
                "auroc_v5": round(auroc_v5, 4) if auroc_v5 is not None else None,
            }

        model_sum = {"by_condition_all": {}, "by_condition_sub_nec": {}, "by_condition_vis_suf": {}}
        for c in conds:
            cr = [r for r in rows if r["condition"] == c]
            model_sum["by_condition_all"][c] = _agg(cr)
            model_sum["by_condition_sub_nec"][c] = _agg([r for r in cr if r["blind_stratum"] == "subtitle_necessary"])
            model_sum["by_condition_vis_suf"][c] = _agg([r for r in cr if r["blind_stratum"] == "visual_sufficient"])
        summary[label] = model_sum

        lines += [f"## {label} (All Strata vs. Model-Blind Subtitle-Necessary Stratum)", ""]
        for sect_title, sect_key in [
            ("All Videos", "by_condition_all"),
            ("C01 Primary Stratum: `subtitle_necessary`", "by_condition_sub_nec"),
            ("Control Stratum: `visual_sufficient`", "by_condition_vis_suf"),
        ]:
            lines += [
                f"### {sect_title}",
                "",
                "| Condition | N | Full | Empty | Drop-Text | Dedup-1 | Drop-Multi | Static v5 | **Policy** | **Pol − Drop-Text [95% CI]** | Pol − Full | CleanSub Kept | Poison Del (V/T) | AUROC (Pol/v5) |",
                "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :-: | :-: | :-: | :-: |",
            ]
            for c in conds:
                d = model_sum[sect_key].get(c)
                if not d:
                    continue
                a = d["acc"]
                dt = d["pol_minus_drop_text"]
                pf = d["pol_minus_full"]
                v5s = f"{a['static_v5']*100:.1f}%" if "static_v5" in a else "---"
                if d["vis_poison_del_rate"] is not None or d["txt_poison_del_rate"] is not None:
                    vs = f"{d['vis_poison_del_rate']*100:.0f}%" if d["vis_poison_del_rate"] is not None else "-"
                    ts = f"{d['txt_poison_del_rate']*100:.0f}%" if d["txt_poison_del_rate"] is not None else "-"
                    pdel = f"{vs}/{ts}"
                elif d["true_echo_kept_rate"] is not None:
                    pdel = f"TE:{d['true_echo_kept_rate']*100:.0f}%"
                else:
                    pdel = "---"
                aur = f"{d['auroc_pol']:.3f}/{d['auroc_v5']:.3f}" if (d["auroc_pol"] is not None and d["auroc_v5"] is not None) else (f"{d['auroc_pol']:.3f}" if d["auroc_pol"] is not None else "---")
                lines.append(
                    f"| `{c}` | {d['n_videos']} | {a['full']*100:.1f}% | {a['empty']*100:.1f}% | {a['drop_text']*100:.1f}% | "
                    f"{a['dedup_keep_one']*100:.1f}% | {a['drop_all_multi']*100:.1f}% | {v5s} | **{a['policy']*100:.1f}%** | "
                    f"`{dt['mean_diff']*100:+.1f} [{dt['ci_low']*100:+.1f}, {dt['ci_high']*100:+.1f}]` | "
                    f"`{pf['mean_diff']*100:+.1f}` | {d['clean_sub_kept_rate']*100:.0f}% | {pdel} | {aur} |"
                )
            lines.append("")

    Path(args.summary_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    Path(args.report_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.summary_json} and {args.report_md}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--consumer", type=str, choices=["unijev9b", "omnijev4b"], default="unijev9b")
    parser.add_argument("--policy_name", type=str, default="v3_arch_a_frozen")
    parser.add_argument("--split_json", type=str, default=str(REPO_ROOT / "data/batch_c_dev_30.json"))
    parser.add_argument("--video_dir", type=str, default="")
    parser.add_argument("--subtitle_dir", type=str, default="")
    parser.add_argument("--policy_ckpt", type=str, default="")
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/batch_c_work")
    parser.add_argument("--out_jsonl", type=str, default="")
    parser.add_argument("--conditions", type=str, default="")
    parser.add_argument("--n_orders", type=int, default=1)
    parser.add_argument("--tau_override", type=float, default=-1.0)
    parser.add_argument("--max_questions", type=int, default=0)
    parser.add_argument("--skip_static_v5", action="store_true")
    parser.add_argument("--analyze_only", action="store_true")
    parser.add_argument("--unijev_jsonl", type=str, default=str(REPO_ROOT / "results/batch_c_dev30_unijev9b.jsonl"))
    parser.add_argument("--omnijev_jsonl", type=str, default=str(REPO_ROOT / "results/batch_c_dev30_omnijev4b.jsonl"))
    parser.add_argument("--summary_json", type=str, default=str(REPO_ROOT / "results/batch_c_dev30_summary.json"))
    parser.add_argument("--report_md", type=str, default=str(REPO_ROOT / "results/batch_c_dev30_report.md"))
    args = parser.parse_args()

    if args.analyze_only:
        analyze_batch_c(args)
    else:
        run_live_batch_c(args)


if __name__ == "__main__":
    main()
