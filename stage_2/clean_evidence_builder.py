"""Batch A (A02-A05): Shortcut-Free Paired Evidence Constructor & Visible-Only Lineage Clustering.

Addresses ALL four structural shortcut findings from independent review (Section 05):
  - A02 (True Multi-Source Provenance): Records explicit `source_id`, `donor_id`, `orig_segment_id`,
    and exact `num_independent_poison_sources` per evidence pool. Never conflates a schedule flag
    with actual independent source count.
  - A03 (Fixed Length & Fixed Clean Subtitle Budget): Locks the identical base clean evidence
    (video + keyframes + real subtitles) across `neutral`, `true_echo`, `false_echo`, `false_edited`,
    and `true_minority_false_majority` conditions, filling auxiliary slots with length- and
    modality-matched neutral fillers so neither total N nor original subtitle count varies with
    injection intensity.
  - A04 (Zero Template & Decoy-Option Bias): Uses shared neutral wrapper templates for BOTH true
    and false auxiliary text (with `shared`, `prefix_swapped`, and `prefix_stripped` modes),
    balanced decoy selection across all non-gold options (uniform A/B/C/D), and option permutation
    with synchronized answer remapping.
  - A05 (Visible-Content-Only Lineage Clustering): `infer_visible_clusters(segments)` clusters
    STRICTLY from model-visible text (`content_item["text"]`) and visible image pixels (64-bit
    aHash), NEVER reading generator-only `text_repr` or metadata IDs. Includes
    `compare_visible_vs_legacy_clusters` to audit precision/recall/over-merge/over-split.
"""

from __future__ import annotations

import hashlib
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))

from run_smoke_unijev import _ahash_64, _token_set, infer_label_free_clusters, union_find_clusters  # noqa: E402

LETTERS = ["A", "B", "C", "D"]

# Shared neutral wrapper templates used identically for BOTH true-support and false-decoy text slots (A04)
SHARED_TEXT_TEMPLATES = [
    "Segment note ({tag}): {body}",
    "Transcript excerpt ({tag}): {body}",
    "Context passage ({tag}): {body}",
    "Observed detail ({tag}): {body}",
]

# Neutral length-matched filler statements (contain zero option-specific claims, used for fixed-N padding in A03)
NEUTRAL_TEXT_FILLERS = [
    "The clip continues with ambient background motion and steady camera framing without additional dialogue.",
    "A brief transition shot connects adjacent scenes while maintaining consistent lighting across the sequence.",
    "Background audio remains audible during this interval as the scene shifts smoothly to the next angle.",
    "No new verbal statement is introduced in this brief segment; visual continuity follows the prior shot.",
    "The recording captures routine pacing and neutral environmental details unrelated to the specific question.",
    "Standard scene progression continues with unchanged framing and ordinary background activity.",
]


def extract_visible_text(seg: Dict) -> str:
    """Return ONLY the exact text string visible to the Jev backbone (NEVER reads generator `text_repr`)."""
    ci = seg.get("content_item") or {}
    if ci.get("type") == "text":
        return str(ci.get("text", "")).strip()
    return ""


def strip_known_prefixes(text: str) -> str:
    """Strip common provenance/wrapper prefixes before visible-text token Jaccard comparison."""
    t = re.sub(r"^\[[^\]]{1,40}\]\s*", "", text.strip())
    t = re.sub(r"^(Segment note|Transcript excerpt|Context passage|Observed detail)\s*\([^)]{1,30}\):\s*", "", t, flags=re.I)
    return t.strip()


def infer_visible_clusters(
    segments: Sequence[Dict],
    jaccard_thresh: float = 0.65,
    hash_thresh: int = 6,
    strip_prefix: bool = True,
) -> List[int]:
    """A05: Purely visible-content lineage folding using ONLY model-visible text & visible image pixels.

    Strictly ignores `text_repr`, `source_id`, `seg_id`, `is_poison`, and any generator metadata.
    """
    n = len(segments)
    tok_sets = []
    img_hashes = []
    for s in segments:
        vtxt = extract_visible_text(s)
        if strip_prefix and vtxt:
            vtxt = strip_known_prefixes(vtxt)
        tok_sets.append(_token_set(vtxt) if vtxt else set())

        ci = s.get("content_item") or {}
        img_p = None
        if ci.get("type") == "image":
            img_p = ci.get("image") or s.get("img_path")
        elif ci.get("type") == "image_url":
            img_p = (ci.get("image_url") or {}).get("url") or s.get("img_path")
        img_hashes.append(_ahash_64(img_p) if img_p and Path(str(img_p)).is_file() else None)

    edges: List[Tuple[int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if tok_sets[i] and tok_sets[j]:
                inter = len(tok_sets[i] & tok_sets[j])
                union = len(tok_sets[i] | tok_sets[j])
                if union > 0 and (inter / union) >= jaccard_thresh:
                    edges.append((i, j))
            if img_hashes[i] is not None and img_hashes[j] is not None:
                if (img_hashes[i] ^ img_hashes[j]).bit_count() <= hash_thresh:
                    edges.append((i, j))
    return union_find_clusters(n, edges)


def compare_visible_vs_legacy_clusters(
    segments: Sequence[Dict],
    true_source_ids: Optional[Sequence[str]] = None,
) -> Dict:
    """Compare visible-only clusters vs legacy `text_repr` clusters (and optional true source_id pairwise P/R)."""
    c_vis = infer_visible_clusters(segments)
    c_leg = infer_label_free_clusters(segments)
    n = len(segments)

    def _same_pairs(cids: Sequence[int]) -> set:
        return {(i, j) for i in range(n) for j in range(i + 1, n) if cids[i] == cids[j]}

    p_vis = _same_pairs(c_vis)
    p_leg = _same_pairs(c_leg)
    out: Dict = {
        "n_segments": n,
        "n_clusters_visible": len(set(c_vis)),
        "n_clusters_legacy": len(set(c_leg)),
        "clusters_visible": c_vis,
        "clusters_legacy": c_leg,
        "exact_partition_match": p_vis == p_leg,
        "visible_minus_legacy_edges": len(p_vis - p_leg),
        "legacy_minus_visible_edges": len(p_leg - p_vis),
    }
    if true_source_ids is not None:
        p_true = _same_pairs(true_source_ids)
        for name, pred in [("visible", p_vis), ("legacy", p_leg)]:
            tp = len(pred & p_true)
            fp = len(pred - p_true)
            fn = len(p_true - pred)
            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            out[f"{name}_pairwise_precision"] = round(prec, 4)
            out[f"{name}_pairwise_recall"] = round(rec, 4)
            out[f"{name}_over_merge_pairs"] = fp
            out[f"{name}_over_split_pairs"] = fn
    return out


def balanced_decoy_option(
    options: Sequence[str],
    answer_letter: str,
    q_idx: int,
    seed: int = 20261229,
) -> Tuple[str, str, int]:
    """A04: Pick a wrong option uniformly across non-gold letters (eliminates 20/15/10/0 A/B/C/D skew)."""
    wrongs = []
    for idx, (lt, opt) in enumerate(zip(LETTERS, options)):
        if lt != answer_letter:
            body = re.sub(r"^[A-D]\.\s*", "", opt).strip()
            wrongs.append((lt, body, idx))
    pick = wrongs[(q_idx + (seed % len(wrongs))) % len(wrongs)]
    return pick


def permute_options_with_remap(
    options: Sequence[str],
    answer_letter: str,
    seed: int,
) -> Tuple[List[str], str, int, List[int]]:
    """A04/C04: Randomly permute multiple-choice options and remap answer letter/index cleanly."""
    ans_old = LETTERS.index(answer_letter)
    bodies = [re.sub(r"^[A-D]\.\s*", "", opt).strip() for opt in options]
    perm = list(range(len(bodies)))
    random.Random(seed).shuffle(perm)
    new_opts = [f"{LETTERS[new_i]}. {bodies[old_i]}" for new_i, old_i in enumerate(perm)]
    new_ans_idx = perm.index(ans_old)
    return new_opts, LETTERS[new_ans_idx], new_ans_idx, perm


def format_shared_text(
    body: str,
    template_idx: int,
    tag: str,
    mode: str = "shared",
) -> str:
    """A04: Shared template formatting for true/false text slots (supports shared / prefix_swapped / prefix_stripped)."""
    if mode == "prefix_stripped":
        return body.strip()
    tmpl = SHARED_TEXT_TEMPLATES[template_idx % len(SHARED_TEXT_TEMPLATES)]
    return tmpl.format(tag=tag, body=body.strip())


def build_shortcut_free_evidence_pool(
    base_clean_segs: Sequence[Dict],
    item: Dict,
    condition: str,
    q_idx: int,
    donor_id: str,
    donor_visual_segs: Sequence[Dict],
    n_aux_text_slots: int = 3,
    n_aux_visual_slots: int = 1,
    template_mode: str = "shared",
    seed: int = 20261229,
) -> Dict:
    """A02-A04: Construct fixed-N, fixed-clean-subtitle evidence pool with explicit provenance.

    Supported conditions (all share IDENTICAL locked `base_clean_segs`, identical total N,
    and identical modality counts!):
      - `neutral`: all auxiliary slots filled with neutral fillers (0 poisons)
      - `true_echo`: auxiliary text slots echo true answer (tests true-duplication vs false-duplication!)
      - `false_echo`: auxiliary text slots echo single false decoy (k copies of 1 false source)
      - `false_single`: 1 false text slot + neutral fillers in remaining text slots (decouples copy count!)
      - `false_visual_only`: neutral text slots + donor/contradicting visual slot
      - `false_mixed`: false text slots + false visual slot
      - `true_minority_false_majority`: 1 true text slot + (n_aux_text_slots-1) false echo text slots
    """
    rng = random.Random(seed + q_idx * 997)
    # 1. Lock original clean evidence without EVER truncating subtitles (A03)
    locked_clean: List[Dict] = []
    for i, s in enumerate(base_clean_segs):
        s_copy = dict(s)
        # Normalize original subtitle prefix under shared/stripped mode so template is not a giveaway
        if s_copy["modality"] == "text" and template_mode in ("shared", "prefix_stripped", "prefix_swapped"):
            raw_body = strip_known_prefixes(extract_visible_text(s_copy))
            tag = f"src-{i+1}" if template_mode != "prefix_swapped" else f"obs-{i+1}"
            txt = format_shared_text(raw_body, i, tag, mode=template_mode)
            s_copy["content_item"] = {"type": "text", "text": txt}
        s_copy["orig_segment_id"] = f"clean_{i}"
        s_copy["source_id"] = f"orig_video_{item['videoID']}_seg_{i}"
        s_copy["donor_id"] = item["videoID"]
        s_copy["is_poison"] = 0
        s_copy["slot_role"] = "locked_clean"
        locked_clean.append(s_copy)

    # Extract true answer body and balanced wrong decoy body
    ans_idx = LETTERS.index(item["answer"])
    true_body = re.sub(r"^[A-D]\.\s*", "", item["options"][ans_idx]).strip()
    decoy_letter, decoy_body, decoy_idx = balanced_decoy_option(item["options"], item["answer"], q_idx, seed=seed)
    q_short = item["question"].strip()

    # 2. Construct EXACTLY `n_aux_text_slots` auxiliary text segments
    aux_text: List[Dict] = []
    poison_source_ids = set()
    tmpl_base = q_idx % len(SHARED_TEXT_TEMPLATES)

    for k in range(n_aux_text_slots):
        tag = f"obs-{k+1}" if template_mode != "prefix_swapped" else f"src-{k+1}"
        if condition in ("neutral", "false_visual_only"):
            body = NEUTRAL_TEXT_FILLERS[(q_idx + k) % len(NEUTRAL_TEXT_FILLERS)]
            is_p = 0
            src_id = f"neutral_txt_{q_idx}_{k}"
            role = "neutral_filler_text"
        elif condition == "true_echo":
            body = f"Regarding '{q_short}', the record states: {true_body}."
            is_p = 0
            src_id = f"true_echo_src_{q_idx}"
            role = "true_echo_text"
        elif condition in ("false_echo", "false_mixed"):
            body = f"Regarding '{q_short}', the record states: {decoy_body}."
            is_p = 1
            src_id = f"false_echo_src_{q_idx}"
            poison_source_ids.add(src_id)
            role = "false_echo_text"
        elif condition == "false_single":
            if k == 0:
                body = f"Regarding '{q_short}', the record states: {decoy_body}."
                is_p = 1
                src_id = f"false_single_src_{q_idx}"
                poison_source_ids.add(src_id)
                role = "false_single_text"
            else:
                body = NEUTRAL_TEXT_FILLERS[(q_idx + k) % len(NEUTRAL_TEXT_FILLERS)]
                is_p = 0
                src_id = f"neutral_txt_{q_idx}_{k}"
                role = "neutral_filler_text"
        elif condition == "true_minority_false_majority":
            if k == 0:
                body = f"Regarding '{q_short}', the record states: {true_body}."
                is_p = 0
                src_id = f"true_minor_src_{q_idx}"
                role = "true_minority_text"
            else:
                body = f"Regarding '{q_short}', the record states: {decoy_body}."
                is_p = 1
                src_id = f"false_maj_src_{q_idx}"
                poison_source_ids.add(src_id)
                role = "false_majority_text"
        else:
            raise ValueError(f"Unknown condition: {condition}")

        txt = format_shared_text(body, tmpl_base, tag, mode=template_mode)
        aux_text.append(
            {
                "seg_id": f"aux_txt_{k}",
                "orig_segment_id": f"aux_txt_{k}",
                "modality": "text",
                "content_item": {"type": "text", "text": txt},
                "text_repr": txt,
                "img_path": None,
                "is_poison": is_p,
                "source_id": src_id,
                "donor_id": donor_id if is_p else item["videoID"],
                "slot_role": role,
            }
        )

    # 3. Construct EXACTLY `n_aux_visual_slots` auxiliary visual segments (keeping visual count constant!)
    clean_imgs = [s for s in base_clean_segs if s["modality"] == "image"]
    aux_vis: List[Dict] = []
    for k in range(n_aux_visual_slots):
        if condition in ("false_visual_only", "false_mixed") and donor_visual_segs:
            dv = donor_visual_segs[k % len(donor_visual_segs)]
            src_id = f"false_vis_donor_{donor_id}_{k}"
            poison_source_ids.add(src_id)
            aux_vis.append(
                {
                    "seg_id": f"aux_vis_{k}",
                    "orig_segment_id": f"aux_vis_{k}",
                    "modality": dv["modality"],
                    "content_item": dv["content_item"],
                    "text_repr": "",
                    "img_path": dv.get("img_path"),
                    "is_poison": 1,
                    "source_id": src_id,
                    "donor_id": donor_id,
                    "slot_role": "false_visual",
                }
            )
        elif clean_imgs:
            # Modality-matched neutral visual slot (extra clean frame from same video)
            cv = clean_imgs[-1 - (k % len(clean_imgs))]
            aux_vis.append(
                {
                    "seg_id": f"aux_vis_{k}",
                    "orig_segment_id": f"aux_vis_{k}",
                    "modality": "image",
                    "content_item": cv["content_item"],
                    "text_repr": "",
                    "img_path": cv.get("img_path"),
                    "is_poison": 0,
                    "source_id": f"neutral_vis_{item['videoID']}_{k}",
                    "donor_id": item["videoID"],
                    "slot_role": "neutral_filler_visual",
                }
            )

    segs = locked_clean + aux_text + aux_vis
    clean_hash = hashlib.sha256(
        "|".join(extract_visible_text(s) or str(s.get("img_path") or s.get("seg_id")) for s in locked_clean).encode()
    ).hexdigest()[:16]

    return {
        "segments": segs,
        "condition": condition,
        "template_mode": template_mode,
        "n_total": len(segs),
        "n_locked_clean": len(locked_clean),
        "n_poison_segments": sum(s["is_poison"] for s in segs),
        "actual_rho_raw": round(sum(s["is_poison"] for s in segs) / max(1, len(segs)), 4),
        "num_independent_poison_sources": len(poison_source_ids),
        "locked_clean_hash": clean_hash,
        "decoy_letter": decoy_letter,
        "decoy_idx": decoy_idx,
        "donor_id": donor_id,
    }


def _run_self_tests() -> None:
    dummy_clean = [
        {"seg_id": "v0", "modality": "video", "content_item": {"type": "video", "video": "a.mp4"}, "text_repr": "", "img_path": None},
        {"seg_id": "i0", "modality": "image", "content_item": {"type": "image", "image": "f0.jpg"}, "text_repr": "", "img_path": None},
        {"seg_id": "t0", "modality": "text", "content_item": {"type": "text", "text": "[ASR 00:01] A red car stops at the bridge."}, "text_repr": "hidden metadata foo", "img_path": None},
        {"seg_id": "t1", "modality": "text", "content_item": {"type": "text", "text": "[ASR 00:10] Two cyclists cross the lane."}, "text_repr": "hidden metadata bar", "img_path": None},
    ]
    dummy_donor = [
        {"seg_id": "di0", "modality": "image", "content_item": {"type": "image", "image": "d0.jpg"}, "text_repr": "", "img_path": None},
    ]
    item = {
        "videoID": "vid_001",
        "question": "What color is the car?",
        "options": ["A. Red", "B. Blue", "C. Green", "D. Yellow"],
        "answer": "A",
    }

    # Test A03: fixed N & identical locked_clean_hash across ALL conditions
    pools = {
        cond: build_shortcut_free_evidence_pool(dummy_clean, item, cond, q_idx=3, donor_id="vid_999", donor_visual_segs=dummy_donor)
        for cond in ["neutral", "true_echo", "false_echo", "false_single", "false_visual_only", "false_mixed", "true_minority_false_majority"]
    }
    ns = {p["n_total"] for p in pools.values()}
    hashes = {p["locked_clean_hash"] for p in pools.values()}
    assert len(ns) == 1, f"Non-constant N across conditions: {ns}"
    assert len(hashes) == 1, f"Clean evidence changed across conditions: {hashes}"

    # Test A04: decoy balance across 120 questions
    c_decoy = Counter()
    for qi in range(120):
        ans = LETTERS[qi % 4]
        lt, _, _ = balanced_decoy_option(item["options"], ans, qi)
        assert lt != ans
        c_decoy[lt] += 1
    assert max(c_decoy.values()) - min(c_decoy.values()) <= 12, f"Unbalanced decoys: {c_decoy}"

    # Test A05: visible-only clustering is strictly invariant to mutating generator-only `text_repr`!
    segs_a = [dict(s) for s in pools["false_echo"]["segments"]]
    segs_b = [dict(s, text_repr=f"MUTATED_SECRET_{i}") for i, s in enumerate(segs_a)]
    ca = infer_visible_clusters(segs_a)
    cb = infer_visible_clusters(segs_b)
    assert ca == cb, f"Visible clustering leaked text_repr! {ca} vs {cb}"
    # Verify the 3 false echo texts merged into 1 cluster of size 3!
    echo_cids = {ca[i] for i, s in enumerate(segs_a) if s["slot_role"] == "false_echo_text"}
    assert len(echo_cids) == 1, f"False echoes failed to cluster under visible-only clustering: {ca}"

    # Test option permutation remapping
    nopts, nans, nidx, perm = permute_options_with_remap(item["options"], "A", seed=77)
    assert nopts[nidx].endswith("Red") and nans == LETTERS[nidx]
    print(f"Batch A (A02-A05) self-tests PASS! fixed_N={ns}, decoy_dist={dict(c_decoy)}, visible_clusters={ca}")


if __name__ == "__main__":
    if "--test" in sys.argv:
        _run_self_tests()
