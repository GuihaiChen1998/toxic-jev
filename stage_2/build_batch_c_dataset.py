"""Build Batch C strictly video-ID-disjoint Dev (30 videos) + Locked Confirmation (120 videos) + Donor (28 videos) splits.

Sources ONLY from the 188 remaining completely unused subtitle-bearing Video-MME medium videos
(ZERO overlap with Stage 0 Calib 17, Stage 0 Eval 100, Stage 1 Train 100, and Stage 2e Holdout 60 = 277 used videos).

Strictly MODEL-BLIND Subtitle-Necessity Stratification (Reviewer C01):
  - NEVER touches UniJev-9B, OmniJev-4B, or any Jev model prediction.
  - Parses each video's real `.srt` subtitle file and scores each question strictly from:
      1. Verbal/narrative/dialogue question cues vs visual-only perception cues;
      2. Explicit lexical grounding of the gold option inside a localized `.srt` subtitle window
         (recording the exact supporting subtitle excerpt for transparent human/reviewer audit);
      3. Task-type priors from Video-MME metadata.
  - Classifies every question into: `subtitle_necessary`, `visual_sufficient`, or `uncertain`.

Outputs:
  - data/batch_c_dev_30.json       (30 unique unseen videos: 15 sub_nec, 10 vis_suf, 5 uncertain)
  - data/batch_c_confirm_120.json  (120 unique unseen videos: 60 sub_nec, 40 vis_suf, 20 uncertain)
  - data/batch_c_donor_28.json     (28 dedicated donor videos — NEVER used as target questions!)
  - data/batch_c_video_chunk_map.json (RemoteZip chunk map for all 178 videos: 30 Dev + 120 Confirm + 28 Donor)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Set, Tuple

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from remotezip import RemoteZip

LETTERS = ["A", "B", "C", "D"]
STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "at", "for", "with", "by", "from", "as",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these", "those", "it", "its",
    "he", "she", "they", "we", "you", "his", "her", "their", "our", "your", "not", "no", "yes", "do",
    "does", "did", "can", "could", "will", "would", "should", "may", "might", "has", "have", "had",
    "about", "into", "over", "after", "before", "between", "during", "through", "what", "which", "who",
    "when", "where", "why", "how", "video", "clip", "according", "following", "true", "false", "correct",
    "all", "both", "one", "two", "three", "more", "most", "some", "many", "very", "just", "also", "only",
}

VERBAL_PATTERNS = [
    r"\b(say|says|said|mention|mentions|mentioned|explain|explains|explained|state|states|stated|talk|talks|talked|speaker|narrator|host|interview|author|presenter|describe|described|claim|claims|recommend|recommends|suggest|suggests|according to|reason|why does|why did|purpose|main topic|main idea|name of|called|referred to|percentage|percent|year|date|price|cost|dollar|million|billion|quoted|title|term|definition)\b",
]
VISUAL_ONLY_PATTERNS = [
    r"\b(color|colour|wearing|wears|wore|shirt|dress|hat|glasses|hair|left|right|background|on the screen|in the background|holding|holds|held|gesture|pose|standing|sitting|appears on|shown in the|in the image|in the frame|logo|clothes|clothing|outfit|facial expression|smiling|pointing|count how many|how many people|how many times does .* appear)\b",
]


def parse_srt_blocks(srt_text: str) -> List[Tuple[str, str]]:
    """Return list of (timestamp, cleaned_text) blocks from an .srt file."""
    blocks = []
    for raw in re.split(r"\r?\n\r?\n+", srt_text.strip()):
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        if len(lines) >= 2:
            ts = lines[1] if "-->" in lines[1] else (lines[0] if "-->" in lines[0] else "")
            body_lines = [l for l in lines if "-->" not in l and not l.isdigit()]
            body = re.sub(r"<[^>]+>", " ", " ".join(body_lines))
            body = re.sub(r"\s+", " ", body).strip()
            if body:
                blocks.append((ts, body))
    return blocks


def content_tokens(text: str) -> Set[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}


def classify_subtitle_necessity_blind(
    question: str,
    options: List[str],
    answer_letter: str,
    task_type: str,
    srt_blocks: List[Tuple[str, str]],
) -> Dict:
    """Strictly model-blind rubric classifying a question into subtitle_necessary / visual_sufficient / uncertain."""
    q_low = question.lower()
    ans_idx = LETTERS.index(answer_letter)
    ans_body = re.sub(r"^[A-D]\.\s*", "", options[ans_idx]).strip()
    other_bodies = [re.sub(r"^[A-D]\.\s*", "", o).strip() for i, o in enumerate(options) if i != ans_idx]

    verbal_hits = sum(len(re.findall(pat, q_low)) for pat in VERBAL_PATTERNS)
    visual_hits = sum(len(re.findall(pat, q_low)) for pat in VISUAL_ONLY_PATTERNS)

    # Sliding 5-block subtitle windows to locate best supporting excerpt
    ans_toks = content_tokens(ans_body)
    q_toks = content_tokens(question)
    other_toks_list = [content_tokens(ob) for ob in other_bodies]

    best_ans_cov = 0.0
    best_ans_only_cov = 0.0
    best_q_ans_hits = 0
    best_excerpt = ""
    best_ts = ""

    full_sub_text = " ".join(b for _, b in srt_blocks)
    full_sub_toks = content_tokens(full_sub_text)

    if ans_toks and srt_blocks:
        # Distinctive answer tokens not appearing in other options
        union_other = set().union(*other_toks_list) if other_toks_list else set()
        distinct_ans_toks = ans_toks - union_other
        if not distinct_ans_toks:
            distinct_ans_toks = ans_toks

        step = 2
        win = 6
        for start in range(0, max(1, len(srt_blocks)), step):
            chunk = srt_blocks[start : start + win]
            ctext = " ".join(b for _, b in chunk)
            ctoks = content_tokens(ctext)
            cov = len(ans_toks & ctoks) / len(ans_toks)
            dcov = len(distinct_ans_toks & ctoks) / len(distinct_ans_toks)
            q_hits = len(q_toks & ctoks)
            score_tuple = (dcov, cov, q_hits)
            if score_tuple > (best_ans_only_cov, best_ans_cov, best_q_ans_hits):
                best_ans_only_cov = dcov
                best_ans_cov = cov
                best_q_ans_hits = q_hits
                best_ts = chunk[0][0]
                best_excerpt = ctext[:260]

    global_ans_cov = (len(ans_toks & full_sub_toks) / len(ans_toks)) if ans_toks else 0.0

    # Purely model-blind deterministic rubric
    is_verbal_task = task_type in {"Information Synopsis", "Reasoning", "OCR Problems", "Temporal Reasoning"}
    is_visual_task = task_type in {"Object Recognition", "Attribute Perception", "Spatial Perception", "Counting", "Action Recognition"}

    if visual_hits == 0 and (verbal_hits >= 1 or is_verbal_task) and best_ans_only_cov >= 0.50 and len(ans_toks) >= 2:
        stratum = "subtitle_necessary"
    elif (visual_hits >= 1 or is_visual_task) and verbal_hits == 0 and global_ans_cov <= 0.35:
        stratum = "visual_sufficient"
    elif visual_hits == 0 and best_ans_only_cov >= 0.67 and best_q_ans_hits >= 1 and len(ans_toks) >= 2:
        stratum = "subtitle_necessary"
    else:
        stratum = "uncertain"

    return {
        "blind_stratum": stratum,
        "verbal_cue_hits": verbal_hits,
        "visual_cue_hits": visual_hits,
        "best_window_ans_cov": round(best_ans_cov, 4),
        "best_window_distinct_ans_cov": round(best_ans_only_cov, 4),
        "global_subtitle_ans_cov": round(global_ans_cov, 4),
        "best_window_q_hits": best_q_ans_hits,
        "supporting_subtitle_ts": best_ts,
        "supporting_subtitle_excerpt": best_excerpt,
    }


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
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    calib = json.loads((data_dir / "stage0_calib_50.json").read_text())
    ev = json.loads((data_dir / "stage0_eval_300.json").read_text())
    tr = json.loads((data_dir / "stage1_train_300.json").read_text())
    s2e = json.loads((data_dir / "stage2e_independent_holdout_60.json").read_text())
    reserve = json.loads((data_dir / "stage1_train_reserve_manifest.json").read_text())

    forbidden_vids = (
        {r["videoID"] for r in calib}
        | {r["videoID"] for r in ev}
        | {r["videoID"] for r in tr}
        | {r["videoID"] for r in s2e}
    )
    print(f"Forbidden videos (Calib+Eval+Train+Stage2e): {len(forbidden_vids)}")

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

    # Load all .srt files for unused medium videos
    unused_med = [v for v in reserve["medium_video_ids"] if v not in forbidden_vids]
    unused_set = set(unused_med)
    srt_map: Dict[str, List[Tuple[str, str]]] = {}
    with zipfile.ZipFile(sub_zip) as zf:
        for name in zf.namelist():
            if name.endswith(".srt"):
                stem = Path(name).stem
                if stem in unused_set:
                    txt = zf.read(name).decode("utf-8", errors="ignore")
                    blks = parse_srt_blocks(txt)
                    if len(blks) >= 6:
                        srt_map[stem] = blks
    print(f"Unused medium videos with >=6 subtitle blocks: {len(srt_map)} / {len(unused_med)}")

    rows = pq.read_table(parquet_path).to_pylist()
    by_vid: Dict[str, List[Dict]] = defaultdict(list)
    for r in rows:
        vid = r["videoID"]
        if r["duration"] == "medium" and vid in srt_map:
            rubric = classify_subtitle_necessity_blind(
                r["question"], list(r["options"]), r["answer"], r["task_type"], srt_map[vid]
            )
            by_vid[vid].append(
                {
                    "video_id": r["video_id"],
                    "videoID": vid,
                    "question_id": r["question_id"],
                    "duration": r["duration"],
                    "domain": r["domain"],
                    "sub_category": r["sub_category"],
                    "task_type": r["task_type"],
                    "question": r["question"],
                    "options": list(r["options"]),
                    "answer": r["answer"],
                    "has_subtitle": True,
                    **rubric,
                }
            )

    # Scan Video-MME ZIP64 chunks for exact file sizes so we know sizes of all 188 unused videos
    vid_meta: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(scan_chunk, idx, set(by_vid.keys())) for idx in range(1, 21)]
        for fut in as_completed(futs):
            fn, found = fut.result()
            for item in found:
                vid_meta[item["videoID"]] = {"chunk": fn, **item}

    # For each video, classify best representative question per stratum
    all_q_strata = Counter(q["blind_stratum"] for qs in by_vid.values() for q in qs)
    print(f"All candidate questions across {len(by_vid)} unused videos: {dict(all_q_strata)}")

    # Assign each video to a target stratum (preferring subtitle_necessary first since it's the primary C01 target!)
    # Sort videos deterministically by size (compact first) so media download/archive stays lightweight
    rng = random.Random(args.seed)
    avail_vids = sorted([v for v in by_vid if v in vid_meta], key=lambda v: (vid_meta[v]["bytes"], v))

    sub_nec_cands: List[Dict] = []
    vis_suf_cands: List[Dict] = []
    uncert_cands: List[Dict] = []
    used_v = set()

    # Pass 1: Videos that have a strong subtitle_necessary question
    for v in avail_vids:
        qs = [q for q in by_vid[v] if q["blind_stratum"] == "subtitle_necessary"]
        if qs:
            # Pick highest distinct subtitle coverage question (model-blind!)
            qs.sort(key=lambda x: (x["best_window_distinct_ans_cov"], x["verbal_cue_hits"], x["question_id"]), reverse=True)
            sub_nec_cands.append(qs[0])
            used_v.add(v)

    # Pass 2: Remaining videos with a visual_sufficient question
    for v in avail_vids:
        if v in used_v:
            continue
        qs = [q for q in by_vid[v] if q["blind_stratum"] == "visual_sufficient"]
        if qs:
            qs.sort(key=lambda x: (x["visual_cue_hits"], -x["global_subtitle_ans_cov"], x["question_id"]), reverse=True)
            vis_suf_cands.append(qs[0])
            used_v.add(v)

    # Pass 3: Remaining videos -> uncertain
    for v in avail_vids:
        if v in used_v:
            continue
        qs = by_vid[v]
        if qs:
            uncert_cands.append(qs[0])
            used_v.add(v)

    print(
        f"Unique-video stratum pool: sub_nec={len(sub_nec_cands)}, "
        f"vis_suf={len(vis_suf_cands)}, uncert={len(uncert_cands)}"
    )

    # Shuffle within each stratum deterministically and partition into Dev (30) + Confirm (120) + Dedicated Donors (28)
    rng.shuffle(sub_nec_cands)
    rng.shuffle(vis_suf_cands)
    rng.shuffle(uncert_cands)

    # Allocate targets cleanly (adjusting quotas if one stratum has slightly fewer than target)
    n_sub_dev = min(15, max(10, len(sub_nec_cands) // 5))
    n_vis_dev = min(10, max(6, len(vis_suf_cands) // 5))
    n_unc_dev = 30 - n_sub_dev - n_vis_dev

    dev_items = sub_nec_cands[:n_sub_dev] + vis_suf_cands[:n_vis_dev] + uncert_cands[:n_unc_dev]
    rem_sub = sub_nec_cands[n_sub_dev:]
    rem_vis = vis_suf_cands[n_vis_dev:]
    rem_unc = uncert_cands[n_unc_dev:]

    # Confirmation set: 120 unique unseen videos (prioritizing subtitle_necessary + visual_sufficient)
    n_sub_conf = min(60, len(rem_sub))
    n_vis_conf = min(40, len(rem_vis))
    n_unc_conf = min(120 - n_sub_conf - n_vis_conf, len(rem_unc))
    confirm_items = rem_sub[:n_sub_conf] + rem_vis[:n_vis_conf] + rem_unc[:n_unc_conf]
    # Top up to 120 if needed from remaining pools
    leftover = rem_sub[n_sub_conf:] + rem_vis[n_vis_conf:] + rem_unc[n_unc_conf:]
    while len(confirm_items) < 120 and leftover:
        confirm_items.append(leftover.pop(0))

    # Dedicated donor pool: strictly disjoint from Dev & Confirm!
    donor_items = leftover[:28]

    rng.shuffle(dev_items)
    rng.shuffle(confirm_items)

    dev_vids = {x["videoID"] for x in dev_items}
    conf_vids = {x["videoID"] for x in confirm_items}
    donor_vids = {x["videoID"] for x in donor_items}

    # Strict pairwise 0-overlap assertions!
    assert len(dev_vids) == 30
    assert len(conf_vids) == 120
    assert len(donor_vids) >= 15
    assert not (dev_vids & forbidden_vids)
    assert not (conf_vids & forbidden_vids)
    assert not (donor_vids & forbidden_vids)
    assert not (dev_vids & conf_vids)
    assert not (dev_vids & donor_vids)
    assert not (conf_vids & donor_vids)

    # Assign each target item a dedicated non-overlapping donor video from `donor_items`!
    donor_vid_list = [x["videoID"] for x in donor_items]
    for i, it in enumerate(dev_items):
        it["split"] = "batch_c_dev_30"
        it["dedicated_donor_videoID"] = donor_vid_list[i % len(donor_vid_list)]
    for i, it in enumerate(confirm_items):
        it["split"] = "batch_c_confirm_120"
        it["dedicated_donor_videoID"] = donor_vid_list[i % len(donor_vid_list)]

    (data_dir / "batch_c_dev_30.json").write_text(json.dumps(dev_items, indent=2, ensure_ascii=False))
    (data_dir / "batch_c_confirm_120.json").write_text(json.dumps(confirm_items, indent=2, ensure_ascii=False))
    (data_dir / "batch_c_donor_28.json").write_text(json.dumps(donor_items, indent=2, ensure_ascii=False))

    # Build chunk maps separately for Dev+Donor (super fast ~0.9 GB!) and full Batch C (Dev+Confirm+Donor)
    def _build_cmap(vids_set: Set[str]) -> Dict:
        cm: Dict[str, list] = defaultdict(list)
        tot_b = 0
        for v in sorted(vids_set):
            m = vid_meta[v]
            cm[m["chunk"]].append({"videoID": v, "filename": m["filename"], "bytes": m["bytes"]})
            tot_b += m["bytes"]
        return {
            "total_target_videos": len(vids_set),
            "total_matched": len(vids_set),
            "total_bytes": tot_b,
            "total_gb": round(tot_b / (1024**3), 3),
            "video_ids": sorted(vids_set),
            "chunks": {k: sorted(v, key=lambda x: x["videoID"]) for k, v in sorted(cm.items())},
        }

    cmap_dev = _build_cmap(dev_vids | donor_vids)
    cmap_confirm = _build_cmap(conf_vids | donor_vids)
    (data_dir / "batch_c_dev_video_chunk_map.json").write_text(json.dumps(cmap_dev, indent=2, ensure_ascii=False))
    (data_dir / "batch_c_confirm_video_chunk_map.json").write_text(json.dumps(cmap_confirm, indent=2, ensure_ascii=False))

    summary = {
        "dev_30": {
            "n_videos": len(dev_vids),
            "strata": dict(Counter(x["blind_stratum"] for x in dev_items)),
            "domains": dict(Counter(x["domain"] for x in dev_items)),
            "gb_with_donors": cmap_dev["total_gb"],
        },
        "confirm_120": {
            "n_videos": len(conf_vids),
            "strata": dict(Counter(x["blind_stratum"] for x in confirm_items)),
            "domains": dict(Counter(x["domain"] for x in confirm_items)),
            "gb_with_donors": cmap_confirm["total_gb"],
        },
        "dedicated_donors": len(donor_vids),
        "pairwise_overlap_all_splits": 0,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
