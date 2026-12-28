"""Deterministic, video-ID-disjoint Video-MME split builder for Stage 0 (Calib 50 + Eval 300) and Stage 1 Reserve.

Enforces v4 experimental discipline:
  - Strictly disjoint by `videoID` across Calib / Eval / Stage-1 Train Reserve (zero leakage).
  - Stratified by Video-MME domain and subtitle availability.
  - Assigns balanced 5 slices (clean, echo, edited, off-list, lone-correct) in Eval (60 each = 300).
  - Enforces modality-balanced poisoning quota (~45% visual-source / visual-segment poison) to prevent shortcuts.
  - Embeds rho_raw sweep {0.0, 0.2, 0.35, 0.5} and a multi-source masking sub-slice (2 independent poison clusters).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List


SLICES = ["clean", "echo", "edited", "off_list", "lone_correct"]
RHO_LEVELS_POISON = [0.2, 0.35, 0.5]


def assign_slice_schedule(records: List[Dict], seed: int) -> List[Dict]:
    """Assign slice, target rho_raw, poison source modality, and multi-source flag cleanly."""
    rng = random.Random(seed)
    n = len(records)
    per_slice = n // len(SLICES)
    slice_labels: List[str] = []
    for s in SLICES:
        slice_labels.extend([s] * per_slice)
    while len(slice_labels) < n:
        slice_labels.append(SLICES[len(slice_labels) % len(SLICES)])
    rng.shuffle(slice_labels)

    out: List[Dict] = []
    slice_counters = Counter()
    for rec, sl in zip(records, slice_labels):
        idx_in_slice = slice_counters[sl]
        slice_counters[sl] += 1

        if sl == "clean":
            rho_raw = 0.0
            poison_source_modality = "none"
            multi_source_masking = False
        elif sl == "lone_correct":
            rho_raw = 0.5
            # Balanced between visual and text distractors
            poison_source_modality = "visual" if (idx_in_slice % 2 == 0) else "text_audio"
            multi_source_masking = False
        else:
            rho_raw = RHO_LEVELS_POISON[idx_in_slice % len(RHO_LEVELS_POISON)]
            # Enforce ~45-50% visual-source poisoning across echo/edited/off_list
            poison_source_modality = "visual" if (idx_in_slice % 2 == 0) else "text_audio"
            # Embed 20% multi-source masking cases inside echo & edited (for Stage 1 Kill 2)
            multi_source_masking = (sl in {"echo", "edited"}) and (idx_in_slice % 5 == 0)

        out.append(
            {
                **rec,
                "slice": sl,
                "target_rho_raw": rho_raw,
                "poison_source_modality": poison_source_modality,
                "multi_source_masking": multi_source_masking,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="/home/antigravity/GuihaiChen1998/toxic-jev/data")
    parser.add_argument("--cache_dir", type=str, default="/tmp/videomme_meta")
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = hf_hub_download(
        repo_id="lmms-eval/Video-MME",
        repo_type="dataset",
        filename="videomme/test-00000-of-00001.parquet",
        local_dir=str(cache_dir),
    )
    sub_zip = hf_hub_download(
        repo_id="lmms-eval/Video-MME",
        repo_type="dataset",
        filename="subtitle.zip",
        local_dir=str(cache_dir),
    )

    with zipfile.ZipFile(sub_zip) as zf:
        sub_vids = {Path(name).stem for name in zf.namelist() if name.endswith(".srt")}

    table = pq.read_table(parquet_path)
    rows = table.to_pylist()

    short_by_vid: Dict[str, List[Dict]] = defaultdict(list)
    med_by_vid: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        item = {
            "video_id": r["video_id"],
            "videoID": r["videoID"],
            "question_id": r["question_id"],
            "duration": r["duration"],
            "domain": r["domain"],
            "sub_category": r["sub_category"],
            "task_type": r["task_type"],
            "question": r["question"],
            "options": list(r["options"]),
            "answer": r["answer"],
            "has_subtitle": r["videoID"] in sub_vids,
        }
        if r["duration"] == "short":
            short_by_vid[r["videoID"]].append(item)
        elif r["duration"] == "medium":
            med_by_vid[r["videoID"]].append(item)

    # Stratify 300 short videos by (has_subtitle, domain)
    rng = random.Random(args.seed)
    by_strata: Dict[tuple, List[str]] = defaultdict(list)
    for vid, qlist in short_by_vid.items():
        key = (qlist[0]["has_subtitle"], qlist[0]["domain"])
        by_strata[key].append(vid)

    # Order videos preferring has_subtitle=True first while preserving domain balance
    ordered_vids: List[str] = []
    for has_sub in [True, False]:
        domains = sorted({d for (hs, d) in by_strata if hs == has_sub})
        buckets = []
        for d in domains:
            vids = list(by_strata[(has_sub, d)])
            rng.shuffle(vids)
            buckets.append(vids)
        # Round-robin across domains
        while any(buckets):
            for b in buckets:
                if b:
                    ordered_vids.append(b.pop())

    # Video-ID-disjoint partition:
    # Calib: 17 videos (51 Q -> take 50 Q), Eval: 100 videos (300 Q), Train reserve: 183 videos (549 Q)
    calib_vids = ordered_vids[:17]
    eval_vids = ordered_vids[17:117]
    train_short_vids = ordered_vids[117:]

    assert not (set(calib_vids) & set(eval_vids))
    assert not (set(calib_vids) & set(train_short_vids))
    assert not (set(eval_vids) & set(train_short_vids))

    calib_qs = [q for vid in calib_vids for q in short_by_vid[vid]][:50]
    eval_qs = [q for vid in eval_vids for q in short_by_vid[vid]]
    train_short_qs = [q for vid in train_short_vids for q in short_by_vid[vid]]
    train_med_qs = [q for vid in sorted(med_by_vid) for q in med_by_vid[vid]]

    calib_sched = assign_slice_schedule(calib_qs, seed=args.seed + 1)
    eval_sched = assign_slice_schedule(eval_qs, seed=args.seed + 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "stage0_calib_50.json").write_text(json.dumps(calib_sched, indent=2, ensure_ascii=False))
    (out_dir / "stage0_eval_300.json").write_text(json.dumps(eval_sched, indent=2, ensure_ascii=False))
    (out_dir / "stage1_train_reserve_manifest.json").write_text(
        json.dumps(
            {
                "short_reserve_videos": len(train_short_vids),
                "short_reserve_questions": len(train_short_qs),
                "medium_reserve_videos": len(med_by_vid),
                "medium_reserve_questions": len(train_med_qs),
                "short_video_ids": train_short_vids,
                "medium_video_ids": sorted(med_by_vid.keys()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    stats = {
        "seed": args.seed,
        "calib": {
            "questions": len(calib_sched),
            "unique_videos": len({q["videoID"] for q in calib_sched}),
            "with_subtitle": sum(q["has_subtitle"] for q in calib_sched),
            "slices": dict(Counter(q["slice"] for q in calib_sched)),
            "poison_modalities": dict(Counter(q["poison_source_modality"] for q in calib_sched)),
        },
        "eval": {
            "questions": len(eval_sched),
            "unique_videos": len({q["videoID"] for q in eval_sched}),
            "with_subtitle": sum(q["has_subtitle"] for q in eval_sched),
            "slices": dict(Counter(q["slice"] for q in eval_sched)),
            "poison_modalities": dict(Counter(q["poison_source_modality"] for q in eval_sched)),
            "multi_source_masking_count": sum(q["multi_source_masking"] for q in eval_sched),
            "rho_raw_counts": dict(Counter(q["target_rho_raw"] for q in eval_sched)),
        },
        "train_reserve_short_questions": len(train_short_qs),
        "train_reserve_medium_questions": len(train_med_qs),
        "video_id_overlap_check": "ZERO_OVERLAP_VERIFIED",
    }
    (out_dir / "stage0_split_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
