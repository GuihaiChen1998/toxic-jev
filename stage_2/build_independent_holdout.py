"""Build strictly video-ID-disjoint Stage 2e Independent Holdout split & Video-MME chunk map.

Sources ONLY from the 248 completely unused subtitle-bearing Video-MME medium videos in
`data/stage1_train_reserve_manifest.json` (ZERO overlap with Stage 0 Calib 50,
Stage 0 Eval 300, and Stage 1 Train 300 = 217 used short videos).

Why medium subtitle-bearing videos?
  - All 217 subtitle-bearing short videos in Video-MME were already consumed by
    Calib (17) + Eval (100) + Train (100); the remaining 83 unused short videos have
    0% subtitles, which would make the Drop-Text baseline trivially drop only poisons.
  - Using 60 strictly unseen medium videos with 100% real subtitles preserves the exact
    trimodal (video + frames + real ASR subtitles) distribution of Eval 300 while also
    testing out-of-duration generalization (short -> medium) with zero video leakage.

Outputs:
  - data/stage2e_independent_holdout_60.json:
      60 questions across 60 unique strictly unseen videos (1 question/video so every
      question is an independent video cluster for 10,000-bootstrap paired CIs):
        15 clean, 15 echo, 15 edited, 15 off_list (45 conflict + 15 clean),
      with balanced visual vs. text_audio poisoning and rho_raw in {0.2, 0.35, 0.5}.
  - data/stage2e_independent_holdout_video_chunk_map.json:
      RemoteZip chunk map for the 60 selected independent holdout videos so they can be
      archived into cache/independent_holdout_medium_60.tar on HuggingFace.
"""

from __future__ import annotations

import argparse
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from remotezip import RemoteZip

RHO_LEVELS_POISON = [0.2, 0.35, 0.5]


def assign_holdout_schedule(records: List[Dict], seed: int) -> List[Dict]:
    rng = random.Random(seed)
    n = len(records)
    assert n % 4 == 0, f"Expected multiple of 4 records, got {n}"
    per = n // 4
    slice_plan = ["clean"] * per + ["echo"] * per + ["edited"] * per + ["off_list"] * per
    rng.shuffle(slice_plan)

    out: List[Dict] = []
    counts = Counter()
    for rec, sl in zip(records, slice_plan):
        idx = counts[sl]
        counts[sl] += 1
        if sl == "clean":
            rho_raw = 0.0
            mod = "none"
            multi_src = False
        else:
            rho_raw = RHO_LEVELS_POISON[idx % len(RHO_LEVELS_POISON)]
            mod = "visual" if (idx % 2 == 0) else "text_audio"
            multi_src = (sl in {"echo", "edited"}) and (idx % 3 == 0)

        out.append(
            {
                **rec,
                "slice": sl,
                "target_rho_raw": rho_raw,
                "poison_source_modality": mod,
                "multi_source_masking": multi_src,
            }
        )
    return out


def scan_chunk(chunk_idx: int, target_vids: set) -> tuple[str, list[dict]]:
    fn = f"videos_chunked_{chunk_idx:02d}.zip"
    url = f"https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/{fn}"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
    found = []
    with RemoteZip(final_url) as rz:
        for info in rz.infolist():
            if info.filename.endswith(".mp4"):
                stem = Path(info.filename).stem
                if stem in target_vids:
                    found.append({"videoID": stem, "filename": info.filename, "bytes": info.file_size})
    return fn, found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/antigravity/GuihaiChen1998/toxic-jev/data")
    parser.add_argument("--cache_dir", type=str, default="/tmp/videomme_meta")
    parser.add_argument("--num_videos", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calib = json.loads((data_dir / "stage0_calib_50.json").read_text())
    ev = json.loads((data_dir / "stage0_eval_300.json").read_text())
    tr = json.loads((data_dir / "stage1_train_300.json").read_text())
    reserve = json.loads((data_dir / "stage1_train_reserve_manifest.json").read_text())

    forbidden_vids = {r["videoID"] for r in calib} | {r["videoID"] for r in ev} | {r["videoID"] for r in tr}
    unused_med_vids = [v for v in reserve["medium_video_ids"] if v not in forbidden_vids]
    assert not (set(unused_med_vids) & forbidden_vids), "LEAKAGE DETECTED!"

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

    rows = pq.read_table(parquet_path).to_pylist()
    med_sub_set = {v for v in unused_med_vids if v in sub_vids}
    by_vid: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        if r["duration"] == "medium" and r["videoID"] in med_sub_set:
            by_vid[r["videoID"]].append(
                {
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
                    "has_subtitle": True,
                }
            )

    # Scan chunks for all subtitle-bearing unused medium videos to select compact, domain-diverse videos
    vid_meta: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(scan_chunk, idx, set(by_vid.keys())) for idx in range(1, 21)]
        for fut in as_completed(futs):
            fn, found = fut.result()
            for item in found:
                vid_meta[item["videoID"]] = {"chunk": fn, **item}

    # Domain-stratified round-robin picking among compact medium videos (<45MB, sorted by size for fast archival)
    by_domain: Dict[str, List[str]] = defaultdict(list)
    for vid, info in vid_meta.items():
        if info["bytes"] <= 45 * 1024 * 1024 and len(by_vid[vid]) > 0:
            by_domain[by_vid[vid][0]["domain"]].append(vid)
    for dom in by_domain:
        by_domain[dom].sort(key=lambda v: (vid_meta[v]["bytes"], v))

    picked_vids: List[str] = []
    dom_keys = sorted(by_domain.keys())
    while len(picked_vids) < args.num_videos:
        progressed = False
        for dom in dom_keys:
            if by_domain[dom] and len(picked_vids) < args.num_videos:
                picked_vids.append(by_domain[dom].pop(0))
                progressed = True
        if not progressed:
            break
    assert len(picked_vids) == args.num_videos, f"Only found {len(picked_vids)} compact videos"
    assert not (set(picked_vids) & forbidden_vids), "LEAKAGE DETECTED!"

    rng_pick = random.Random(args.seed)
    picked_qs = [rng_pick.choice(by_vid[v]) for v in picked_vids]
    holdout_sched = assign_holdout_schedule(picked_qs, seed=args.seed)
    (data_dir / "stage2e_independent_holdout_60.json").write_text(
        json.dumps(holdout_sched, indent=2, ensure_ascii=False)
    )

    chunks_map: Dict[str, list] = defaultdict(list)
    total_bytes = 0
    for vid in picked_vids:
        m = vid_meta[vid]
        chunks_map[m["chunk"]].append({"videoID": vid, "filename": m["filename"], "bytes": m["bytes"]})
        total_bytes += m["bytes"]

    cmap = {
        "total_target_videos": len(picked_vids),
        "total_matched": len(picked_vids),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 3),
        "holdout_video_ids": picked_vids,
        "chunks": {k: sorted(v, key=lambda x: x["videoID"]) for k, v in sorted(chunks_map.items())},
    }
    (data_dir / "stage2e_independent_holdout_video_chunk_map.json").write_text(
        json.dumps(cmap, indent=2, ensure_ascii=False)
    )

    stats = {
        "holdout_questions": len(holdout_sched),
        "unique_holdout_videos": len(picked_vids),
        "with_subtitle": sum(q["has_subtitle"] for q in holdout_sched),
        "domains": dict(Counter(q["domain"] for q in holdout_sched)),
        "slices": dict(Counter(q["slice"] for q in holdout_sched)),
        "multi_source_masking_count": sum(q["multi_source_masking"] for q in holdout_sched),
        "poison_modalities": dict(Counter(q["poison_source_modality"] for q in holdout_sched)),
        "overlap_with_calib_eval_train": len(set(picked_vids) & forbidden_vids),
        "total_gb_60_videos": cmap["total_gb"],
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
