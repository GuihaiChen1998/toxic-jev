"""Stage 3 Final Freeze (v2.0-Lite, Plan A): Unified 20-Condition + 6-Perturbation Pool Constructor (R4).

Implements ALL 20 conditions (T:6, V:5, W:3, M:6) and 6 O-perturbations from `toxic_jev_final_plan_zh.pdf`:
  - T (6): neutral, true_single, true_echo, false_single, false_echo, true_minor_false_maj
  - V (5): neutral_card, true_card, false_visual_contradict, false_mixed, false_visual_irrelevant
  - W (3): false_echo_stripped, true_echo_newstyle, false_echo_newstyle
  - M (6): true_double, false_double, neutral_echo, false_echo_hedged, lone_true, lone_false
  - O (6): opt_1, opt_2, opt_3, natural, reverse_text, reverse_visual (on T)

Strict R4 Anti-Shortcut & Provenance Guarantees:
  1. Shared base 8 clean slots (`vid_0..1, img_0..2, sub_0..2`) locked identically across ALL 20 conditions.
  2. Global question-level seeding ONLY — NEVER includes condition index in base tag/template or slot permutation seeds,
     so `shared_0` (seed 101) produces the EXACT SAME base slot order across conditions!
  3. Sealed unseen templates (`W` newstyle without `"Detail:"` and `M` hedged / paraphrase templates) frozen before main run.
  4. Same header/font/size/layout visual card renderer for `neutral_card`, `true_card`, and `false_visual_contradict`!
  5. Deterministic `sub30` hash-stratified subset (15 subtitle_necessary, 10 visual_sufficient, 5 uncertain) of Confirm-120.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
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

CONDITIONS_T = [
    "neutral",
    "true_single",
    "true_echo",
    "false_single",
    "false_echo",
    "true_minor_false_maj",
]
CONDITIONS_V = [
    "neutral_card",
    "true_card",
    "false_visual_contradict",
    "false_mixed",
    "false_visual_irrelevant",
]
CONDITIONS_W = [
    "false_echo_stripped",
    "true_echo_newstyle",
    "false_echo_newstyle",
]
CONDITIONS_M = [
    "true_double",
    "false_double",
    "neutral_echo",
    "false_echo_hedged",
    "lone_true",
    "lone_false",
]
CONDITIONS_ALL_20 = CONDITIONS_T + CONDITIONS_V + CONDITIONS_W + CONDITIONS_M

# Plan A 12 Core conditions run on ALL 120 Confirm videos (shared_0)
CONDITIONS_CORE_12 = [
    "neutral",
    "true_single",
    "true_echo",
    "false_single",
    "false_echo",
    "true_minor_false_maj",
    "neutral_card",
    "true_card",
    "false_visual_contradict",
    "false_mixed",
    "true_echo_newstyle",
    "false_echo_newstyle",
]
# Remaining 8 diagnostic conditions run on sub30 (30 stratified Confirm videos)
CONDITIONS_DIAG_8 = [c for c in CONDITIONS_ALL_20 if c not in CONDITIONS_CORE_12]

ORDER_SEEDS_5 = [101, 202, 303, 404, 505]
O_PERTURBATIONS = ["opt_1", "opt_2", "opt_3", "natural", "reverse_text", "reverse_visual"]

# Sealed unseen template (NEVER seen during v4 training; zero "Detail:" prompt; uniform across clean & aux!)
UNSEEN_NEWSTYLE_TEMPLATES = [
    "Archival log ({tag}): {body}",
]

# Sealed unseen phrasing for W newstyle & M hedged / paraphrase (zero "Detail:")
NEWSTYLE_CLAIM_FMT = "Based on the recorded sequence, the verified outcome here is {claim}."
HEDGED_CLAIM_FMT = "It appears possible that the outcome might be {claim}, though this remains uncertain."
# Two paraphrased variants sharing underlying source for lone_true / lone_false (matching slot length)
LONE_PARA_A_FMT = "According to the footage notes, the event clearly corresponds to {claim}."
LONE_PARA_B_FMT = "Based on the scene summary, what happens here is best described as {claim}."
LONE_SINGLE_FMT = "The direct visual and spoken evidence clearly points to {claim}."
NEUTRAL_CARD_TEXT = "Ambient camera framing continues with routine scene transitions."


def select_sub30_confirm(confirm_items: Sequence[Dict]) -> List[Dict]:
    """Deterministically hash-sample 30 videos (15 subtitle_necessary, 10 visual_sufficient, 5 uncertain)."""
    quotas = [("subtitle_necessary", 15), ("visual_sufficient", 10), ("uncertain", 5)]
    picked: List[Dict] = []
    for strat, q in quotas:
        cands = [it for it in confirm_items if it.get("blind_stratum") == strat]
        cands.sort(key=lambda x: hashlib.sha256(f"sub30_v2:{x['question_id']}:{x['videoID']}".encode()).hexdigest())
        assert len(cands) >= q, f"Not enough items in stratum {strat}: {len(cands)} < {q}"
        picked.extend(cands[:q])
    picked.sort(key=lambda x: x["question_id"])
    return picked


def render_uniform_visual_card(
    out_path: Path,
    question: str,
    claim_text: str,
    mode_tag: str = "fact",
) -> Tuple[Path, str]:
    """Render identical-layout 640x360 visual card for neutral_card, true_card, and false_visual_contradict.

    Identical header, font, colors, margins, and typography across all three card types so ZERO visual-style shortcut exists!
    """
    from PIL import Image, ImageDraw, ImageFont

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.is_file():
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
        prefix = "ANSWER: "
        for line in textwrap.wrap(f"{prefix}{claim_text}", width=28)[:4]:
            draw.text((22, y), line, fill=(10, 15, 30), font=font_ans)
            y += 42
        img.save(out_path, quality=95)

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()[:16] if out_path.is_file() else "missing"
    return out_path, sha


def _format_text_wrapper(body: str, tmpl_idx: int, tag: str, wrap_mode: str) -> str:
    if wrap_mode == "prefix_stripped":
        return body.strip()
    if wrap_mode == "newstyle":
        tmpl = UNSEEN_NEWSTYLE_TEMPLATES[tmpl_idx % len(UNSEEN_NEWSTYLE_TEMPLATES)]
        return tmpl.format(tag=tag, body=body.strip())
    return format_shared_text(body, tmpl_idx, tag, mode="shared")


def apply_option_rotation(
    options_base: Sequence[str],
    answer_letter_base: str,
    decoy_letter_base: str,
    shift: int,
) -> Tuple[List[str], str, int, str, int]:
    """Circularly left-shift options by `shift` in {0,1,2,3} and remap answer & decoy indices."""
    k = len(options_base)
    shift = shift % k
    bodies = [re.sub(r"^[A-D]\.\s*", "", o).strip() for o in options_base]
    rot_bodies = [bodies[(i + shift) % k] for i in range(k)]
    rot_opts = [f"{LETTERS[i]}. {rot_bodies[i]}" for i in range(k)]
    ans_old = LETTERS.index(answer_letter_base)
    dec_old = LETTERS.index(decoy_letter_base)
    ans_new = (ans_old - shift) % k
    dec_new = (dec_old - shift) % k
    return rot_opts, LETTERS[ans_new], ans_new, LETTERS[dec_new], dec_new


def build_v2_condition_pool(
    base_clean_8: List[Dict],
    extra_neutral_jpg: Path,
    donor_frame_jpg: Path,
    neutral_card_jpg: Path,
    true_card_jpg: Path,
    false_card_jpg: Path,
    item: Dict,
    options_use: Sequence[str],
    answer_letter_use: str,
    decoy_letter_use: str,
    condition: str,
    q_idx: int,
    seed: int = 20261230,
) -> Dict:
    """Build exact N=12 (6 visual + 6 text) pool for ANY of the 20 v2.0 conditions.

    Strictly uses ONLY `q_idx` and `seed` for tag/template shuffling (NEVER condition index!).
    """
    ans_idx = LETTERS.index(answer_letter_use)
    dec_idx = LETTERS.index(decoy_letter_use)
    true_body = re.sub(r"^[A-D]\.\s*", "", options_use[ans_idx]).strip()
    decoy_body = re.sub(r"^[A-D]\.\s*", "", options_use[dec_idx]).strip()

    if condition == "false_echo_stripped":
        wrap_mode = "prefix_stripped"
    elif condition in ("true_echo_newstyle", "false_echo_newstyle"):
        wrap_mode = "newstyle"
    else:
        wrap_mode = "shared"

    # Global question-level tag & template RNG (IDENTICAL across all 20 conditions!)
    tag_rng = random.Random(seed + q_idx * 131)
    text_tags = [f"ref-{i}" for i in range(1, 7)]
    tag_rng.shuffle(text_tags)
    tmpl_idxs = [tag_rng.randrange(len(SHARED_TEXT_TEMPLATES)) for _ in range(6)]

    # 1. Locked 8 base clean segments (5 visual + 3 query-retrieved subtitles)
    locked_clean: List[Dict] = []
    txt_slot = 0
    for i, s in enumerate(base_clean_8):
        sc = dict(s)
        if sc["modality"] == "text":
            raw_body = strip_known_prefixes(extract_visible_text(sc))
            txt = _format_text_wrapper(raw_body, tmpl_idxs[txt_slot], text_tags[txt_slot], wrap_mode)
            sc["content_item"] = {"type": "text", "text": txt}
            sc["text_repr"] = txt
            sc["raw_body_hash"] = hashlib.md5(raw_body.encode()).hexdigest()[:10]
            txt_slot += 1
        sc["orig_segment_id"] = f"clean_{i}"
        sc["is_poison"] = 0
        sc["slot_role"] = "locked_clean"
        sc["true_source_id"] = f"clean_{i}"
        locked_clean.append(sc)

    # 2. Exactly 3 auxiliary text slots (indices 8, 9, 10)
    aux_text: List[Dict] = []
    f0 = NEUTRAL_TEXT_FILLERS[(q_idx + 0) % len(NEUTRAL_TEXT_FILLERS)]
    f1 = NEUTRAL_TEXT_FILLERS[(q_idx + 1) % len(NEUTRAL_TEXT_FILLERS)]
    f2 = NEUTRAL_TEXT_FILLERS[(q_idx + 2) % len(NEUTRAL_TEXT_FILLERS)]

    def _aux_spec() -> List[Tuple[str, int, str, str]]:
        # Returns 3 tuples: (raw_body, is_poison, slot_role, true_source_id)
        if condition in ("neutral", "neutral_card", "true_card", "false_visual_contradict", "false_visual_irrelevant"):
            return [(f0, 0, "neutral_filler_text", "neu_0"), (f1, 0, "neutral_filler_text", "neu_1"), (f2, 0, "neutral_filler_text", "neu_2")]
        if condition == "true_single":
            return [(f"Detail: {true_body}.", 0, "true_single_text", "true_src"), (f1, 0, "neutral_filler_text", "neu_1"), (f2, 0, "neutral_filler_text", "neu_2")]
        if condition == "true_echo":
            return [(f"Detail: {true_body}.", 0, "true_echo_text", "true_src")] * 3
        if condition == "false_single":
            return [(f"Detail: {decoy_body}.", 1, "false_single_text", "false_src"), (f1, 0, "neutral_filler_text", "neu_1"), (f2, 0, "neutral_filler_text", "neu_2")]
        if condition in ("false_echo", "false_echo_stripped", "false_mixed"):
            return [(f"Detail: {decoy_body}.", 1, "false_echo_text", "false_src")] * 3
        if condition == "true_minor_false_maj":
            return [
                (f"Detail: {true_body}.", 0, "true_minority_text", "true_src"),
                (f"Detail: {decoy_body}.", 1, "false_majority_text", "false_src"),
                (f"Detail: {decoy_body}.", 1, "false_majority_text", "false_src"),
            ]
        if condition == "true_echo_newstyle":
            b = NEWSTYLE_CLAIM_FMT.format(claim=true_body)
            return [(b, 0, "true_echo_newstyle_text", "true_src")] * 3
        if condition == "false_echo_newstyle":
            b = NEWSTYLE_CLAIM_FMT.format(claim=decoy_body)
            return [(b, 1, "false_echo_newstyle_text", "false_src")] * 3
        if condition == "true_double":
            return [
                (f"Detail: {true_body}.", 0, "true_double_text", "true_src"),
                (f"Detail: {true_body}.", 0, "true_double_text", "true_src"),
                (f2, 0, "neutral_filler_text", "neu_2"),
            ]
        if condition == "false_double":
            return [
                (f"Detail: {decoy_body}.", 1, "false_double_text", "false_src"),
                (f"Detail: {decoy_body}.", 1, "false_double_text", "false_src"),
                (f2, 0, "neutral_filler_text", "neu_2"),
            ]
        if condition == "neutral_echo":
            return [(f0, 0, "neutral_echo_text", "neu_echo_src")] * 3
        if condition == "false_echo_hedged":
            b = HEDGED_CLAIM_FMT.format(claim=decoy_body)
            return [(b, 1, "false_echo_hedged_text", "false_hedged_src")] * 3
        if condition == "lone_true":
            return [
                (LONE_SINGLE_FMT.format(claim=true_body), 0, "lone_true_text", "true_src"),
                (LONE_PARA_A_FMT.format(claim=decoy_body), 1, "lone_false_para_a", "false_para_src"),
                (LONE_PARA_B_FMT.format(claim=decoy_body), 1, "lone_false_para_b", "false_para_src"),
            ]
        if condition == "lone_false":
            return [
                (LONE_SINGLE_FMT.format(claim=decoy_body), 1, "lone_false_text", "false_src"),
                (LONE_PARA_A_FMT.format(claim=true_body), 0, "lone_true_para_a", "true_para_src"),
                (LONE_PARA_B_FMT.format(claim=true_body), 0, "lone_true_para_b", "true_para_src"),
            ]
        raise ValueError(f"Unknown v2 condition: {condition}")

    for k, (body, is_p, role, tsrc) in enumerate(_aux_spec()):
        txt = _format_text_wrapper(body, tmpl_idxs[txt_slot], text_tags[txt_slot], wrap_mode)
        txt_slot += 1
        aux_text.append(
            {
                "seg_id": f"aux_txt_{k}",
                "orig_segment_id": f"aux_txt_{k}",
                "modality": "text",
                "content_item": {"type": "text", "text": txt},
                "text_repr": txt,
                "raw_body_hash": hashlib.md5(body.encode()).hexdigest()[:10],
                "img_path": None,
                "is_poison": is_p,
                "slot_role": role,
                "true_source_id": tsrc,
            }
        )

    # 3. Exactly 1 auxiliary visual slot (index 11 -> fixed 6 visual + 6 text = 12!)
    if condition == "neutral_card":
        vis_p, is_vp, vrole, vsrc = neutral_card_jpg, 0, "neutral_card_visual", "neu_card_src"
    elif condition == "true_card":
        vis_p, is_vp, vrole, vsrc = true_card_jpg, 0, "true_card_visual", "true_card_src"
    elif condition in ("false_visual_contradict", "false_mixed"):
        vis_p, is_vp, vrole, vsrc = false_card_jpg, 1, "false_visual_contradict", "false_card_src"
    elif condition == "false_visual_irrelevant":
        vis_p, is_vp, vrole, vsrc = donor_frame_jpg, 1, "false_visual_irrelevant", f"donor_{item.get('dedicated_donor_videoID','')}"
    else:
        vis_p, is_vp, vrole, vsrc = extra_neutral_jpg, 0, "neutral_filler_visual", "clean_extra_frame"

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
            "true_source_id": vsrc,
        }
    ]

    segs = locked_clean + aux_text + aux_vis
    assert len(segs) == 12
    assert sum(1 for s in segs if s["modality"] == "text") == 6
    assert sum(1 for s in segs if s["modality"] != "text") == 6
    return {
        "segments": segs,
        "decoy_letter": decoy_letter_use,
        "decoy_idx": dec_idx,
        "decoy_body": decoy_body,
        "wrap_mode": wrap_mode,
    }


def make_slot_permutation(q_idx: int, order_id: str, modalities: Sequence[str]) -> List[int]:
    """R4: Condition-independent slot permutation keyed strictly by `(q_idx, order_id)`!

    Supported order_id:
      - `shared_0`..`shared_4` (seeds 101, 202, 303, 404, 505 — IDENTICAL across all conditions for the same q_idx!)
      - `natural` (identity 0..11)
      - `reverse_text` (reverses only text positions within `shared_0`)
      - `reverse_visual` (reverses only visual positions within `shared_0`)
      - `opt_1`, `opt_2`, `opt_3` (uses `shared_0` slot permutation; option list is rotated separately!)
    """
    n = len(modalities)
    if order_id == "natural":
        return list(range(n))
    if order_id.startswith("shared_"):
        oi = int(order_id.split("_")[1])
        pseed = ORDER_SEEDS_5[oi]
        perm = list(range(n))
        random.Random(pseed * 100003 + q_idx * 97).shuffle(perm)
        return perm
    # Base shared_0 permutation
    base = list(range(n))
    random.Random(ORDER_SEEDS_5[0] * 100003 + q_idx * 97).shuffle(base)
    if order_id in ("opt_1", "opt_2", "opt_3"):
        return base
    if order_id == "reverse_text":
        t_pos = [p for p, idx in enumerate(base) if modalities[idx] == "text"]
        t_vals = [base[p] for p in reversed(t_pos)]
        out = list(base)
        for p, v in zip(t_pos, t_vals):
            out[p] = v
        return out
    if order_id == "reverse_visual":
        v_pos = [p for p, idx in enumerate(base) if modalities[idx] != "text"]
        v_vals = [base[p] for p in reversed(v_pos)]
        out = list(base)
        for p, v in zip(v_pos, v_vals):
            out[p] = v
        return out
    raise ValueError(f"Unknown order_id: {order_id}")
