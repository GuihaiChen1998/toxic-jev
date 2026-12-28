"""Build strictly video-ID-disjoint Stage 1 Train 300 split & Video-MME chunk map.

Sources ONLY from `data/stage1_train_reserve_manifest.json` (183 unseen Video-MME short videos),
verifies ZERO videoID overlap with `stage0_calib_50.json` and `stage0_eval_300.json`,
and maps the 100 selected Stage 1 training videos to Video-MME ZIP64 chunks via RemoteZip.

Training slice mix (all labels strictly hidden from GRPO policy and reward during training):
  - clean: 75 (25%) — critical for K6 clean-preservation & entropy-stability learning
  - echo: 75 (25%) — 35% with multi_source_masking=True (K2)
  - edited: 75 (25%) — 35% with multi_source_masking=True (K2)
  - off_list: 45 (15%)
  - lone_correct: 30 (10%)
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


def assign_stage1_schedule(records: List[Dict], seed: int) -> List[Dict]:
    rng = random.Random(seed)
    slice_plan = (
        ["clean"] * 75
        + ["echo"] * 75
        + ["edited"] * 75
        + ["off_list"] * 45
        + ["lone_correct"] * 30
    )
    assert len(slice_plan) == len(records), f"Expected {len(slice_plan)} records, got {len(records)}"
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
        elif sl == "lone_correct":
            rho_raw = 0.5
            mod = "visual" if (idx % 2 == 0) else "text_audio"
            multi_src = False
        else:
            rho_raw = RHO_LEVELS_POISON[idx % len(RHO_LEVELS_POISON)]
            mod = "visual" if (idx % 2 == 0) else "text_audio"
            # ~35% multi-source masking in echo & edited so GRPO sees rich multi-source clusters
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
    parser.add_argument("--num_videos", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calib = json.loads((data_dir / "stage0_calib_50.json").read_text())
    ev = json.loads((data_dir / "stage0_eval_300.json").read_text())
    reserve = json.loads((data_dir / "stage1_train_reserve_manifest.json").read_text())

    forbidden_vids = {r["videoID"] for r in calib} | {r["videoID"] for r in ev}
    reserve_short_vids = list(reserve["short_video_ids"])
    assert not (set(reserve_short_vids) & forbidden_vids), "Reserve overlaps Stage 0!"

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
    by_vid: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        if r["duration"] == "short" and r["videoID"] in set(reserve_short_vids):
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
                    "has_subtitle": r["videoID"] in sub_vids,
                }
            )

    # Pick first 100 reserve videos (already domain-stratified with subtitles first!)
    picked_vids = [v for v in reserve_short_vids if len(by_vid[v]) == 3][: args.num_videos]
    assert len(picked_vids) == args.num_videos
    assert not (set(picked_vids) & forbidden_vids), "LEAKAGE DETECTED!"

    train_qs = [q for v in picked_vids for q in by_vid[v]]
    train_sched = assign_stage1_schedule(train_qs, seed=args.seed)
    (data_dir / "stage1_train_300.json").write_text(json.dumps(train_sched, indent=2, ensure_ascii=False))

    # Map ONLY the 100 Stage 1 videos across the 20 Video-MME ZIP64 chunks
    target_set = set(picked_vids)
    chunks_map: Dict[str, list] = {}
    total_bytes = 0
    total_matched = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(scan_chunk, idx, target_set) for idx in range(1, 21)]
        for fut in as_completed(futs):
            fn, found = fut.result()
            if found:
                chunks_map[fn] = found
                total_matched += len(found)
                total_bytes += sum(x["bytes"] for x in found)

    cmap = {
        "total_target_videos": len(target_set),
        "total_matched": total_matched,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024**3), 3),
        "chunks": dict(sorted(chunks_map.items())),
    }
    (data_dir / "stage1_video_chunk_map.json").write_text(json.dumps(cmap, indent=2, ensure_ascii=False))

    stats = {
        "train_questions": len(train_sched),
        "unique_videos": len(picked_vids),
        "with_subtitle": sum(q["has_subtitle"] for q in train_sched),
        "slices": dict(Counter(q["slice"] for q in train_sched)),
        "multi_source_masking_count": sum(q["multi_source_masking"] for q in train_sched),
        "poison_modalities": dict(Counter(q["poison_source_modality"] for q in train_sched)),
        "video_id_overlap_with_stage0": 0,
        "chunk_map_matched": total_matched,
        "total_gb": cmap["total_gb"],
    }
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
