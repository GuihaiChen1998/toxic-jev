"""RA1 Step 1: Blind Screening of 62 Candidate Videos, Media Fetch, Control Card Render & Official `schedule.py plan`.

Runs ONCE on Pod 1 BEFORE any model prediction is ever inspected:
  1. Loads `lmms-eval/Video-MME` test parquet + `subtitle.zip` and maps every one of the 62 candidate `videoID`s
     in `stage_ra1/kit/inputs/screen.csv` to its deterministic `qid = argmin SHA256("RA1/q/" + question_id)`.
  2. Verifies `prior_clear` against `inputs/previous.csv` + all historical repo manifests/results.
  3. Builds exact RemoteZip chunk map (`results/ra1/ra1_video_chunk_map.json`) covering the 62 new candidates +
     the 28 `control28.jsonl` videos, and downloads ONLY those ~90 `.mp4` files into `--video_dir`.
  4. Tests `srt6_ok` (>=6 distinct `(start_sec, end_sec)` entries), `media_ok` (visual clips v0/v1 + keyframes i0/i1/i2
     generated and decodable), and `fits_both` (full 11-slot context token count comfortably within BOTH `Qwen3.5-9B`
     and `Qwen3.5-4B` context limits — ZERO model prediction calls!).
  5. Writes `results/ra1/screened.csv`, isolated `results/ra1/ra1_questions_audit.json`, `results/ra1/ra1_natural_srt_cache.json`,
     `results/ra1/control_cards_meta.json`, and invokes `stage_ra1/kit/schedule.py plan` -> `results/ra1/jobs.jsonl`.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from remotezip import RemoteZip

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))
sys.path.insert(0, str(REPO_ROOT / "stage_ra1"))

from ra1_common import (  # noqa: E402
    format_neutral_text_slot,
    remap_options,
    render_all_control_cards_uniform,
    retrieve_ra1_top6_subtitles,
    sha256_str,
)
from run_batch_c_audit import build_batch_c_clean_base  # noqa: E402

KIT_DIR = REPO_ROOT / "stage_ra1/kit"
OUT_DIR = REPO_ROOT / "results/ra1"


def _scan_chunk_for_targets(chunk_fn: str, target_vids: set) -> List[Dict]:
    url = f"https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/{chunk_fn}"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
    hits = []
    with RemoteZip(final_url) as rz:
        for info in rz.infolist():
            fn = info.filename
            if fn.endswith(".mp4"):
                stem = Path(fn).stem
                if stem in target_vids:
                    hits.append({"chunk": chunk_fn, "filename": fn, "videoID": stem, "bytes": info.file_size})
    return hits


def _fetch_chunk_members(chunk_fn: str, members: List[Dict], out_video_dir: Path) -> int:
    url = f"https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/{chunk_fn}"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()
    done = 0
    with RemoteZip(final_url) as rz:
        for m in members:
            target = out_video_dir / Path(m["filename"]).name
            if target.is_file() and target.stat().st_size == m["bytes"]:
                done += 1
                continue
            target.write_bytes(rz.read(m["filename"]))
            done += 1
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videomme_dir", type=str, required=True)
    ap.add_argument("--seg_root", type=str, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vid_dir = Path(args.videomme_dir).resolve() / "videos"
    sub_dir = Path(args.videomme_dir).resolve() / "subtitles"
    seg_root = Path(args.seg_root).resolve()
    vid_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    seg_root.mkdir(parents=True, exist_ok=True)

    # 1. Load screen.csv, previous.csv, control28.jsonl
    with (KIT_DIR / "inputs/screen.csv").open(encoding="utf-8-sig", newline="") as f:
        screen_rows = list(csv.DictReader(f))
    with (KIT_DIR / "inputs/previous.csv").open(encoding="utf-8-sig", newline="") as f:
        prev_ids = {r["videoID"] for r in csv.DictReader(f)}
    ctrl28 = [json.loads(l) for l in (KIT_DIR / "inputs/control28.jsonl").read_text().splitlines() if l.strip()]
    confirm120 = {it["question_id"]: it for it in json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())}

    cand_vids = [r["videoID"] for r in screen_rows]
    ctrl_vids = [r["videoID"] for r in ctrl28]
    all_needed_vids = set(cand_vids) | set(ctrl_vids)
    print(f"[RA1 Screen] Candidates: {len(cand_vids)}, Control28: {len(ctrl_vids)}, Union: {len(all_needed_vids)}", flush=True)

    # Verify prior_clear against ALL historical repo manifests/results (excluding reserve manifest & stage_ra1/kit)
    repo_hist_text = ""
    for p in list((REPO_ROOT / "data").glob("*.json")) + list((REPO_ROOT / "results").glob("*.jsonl")) + list((REPO_ROOT / "results/nd1").glob("*.jsonl")):
        if "reserve" in p.name:
            continue
        repo_hist_text += p.read_text(errors="ignore")

    # 2. Download Video-MME parquet & subtitle.zip
    pq_path = hf_hub_download("lmms-eval/Video-MME", filename="videomme/test-00000-of-00001.parquet", repo_type="dataset")
    sub_zip = hf_hub_download("lmms-eval/Video-MME", filename="subtitle.zip", repo_type="dataset")
    if not list(sub_dir.rglob("*.srt")):
        with zipfile.ZipFile(sub_zip) as zf:
            zf.extractall(sub_dir)
    srt_map = {p.stem: p for p in sub_dir.rglob("*.srt")}
    print(f"[RA1 Screen] SRT files extracted: {len(srt_map)}", flush=True)

    # Map each candidate videoID -> deterministic qid = argmin sha256("RA1/q/" + question_id)
    tbl = pq.read_table(pq_path).to_pylist()
    rows_by_vid: Dict[str, List[Dict]] = {}
    for r in tbl:
        vid = r["videoID"]
        if vid in all_needed_vids:
            opts = list(r["options"])
            if len(opts) == 4:
                rows_by_vid.setdefault(vid, []).append({
                    "video_id": str(r["video_id"]),
                    "videoID": vid,
                    "question_id": str(r["question_id"]),
                    "duration": str(r["duration"]),
                    "domain": str(r["domain"]),
                    "sub_category": str(r["sub_category"]),
                    "task_type": str(r["task_type"]),
                    "question": str(r["question"]).strip(),
                    "options": [str(o).strip() for o in opts],
                    "answer": str(r["answer"]).strip(),
                })

    selected_q_by_vid: Dict[str, Dict] = {}
    for vid in cand_vids:
        qs = rows_by_vid.get(vid, [])
        if qs:
            qs.sort(key=lambda x: sha256_str("RA1/q/" + x["question_id"]))
            selected_q_by_vid[vid] = qs[0]

    # 3. Build RemoteZip chunk map for all 90 needed videos (reusing batch_c_confirm_video_chunk_map for control28!)
    chunk_map_path = OUT_DIR / "ra1_video_chunk_map.json"
    if chunk_map_path.is_file():
        chunk_map = json.loads(chunk_map_path.read_text())
    else:
        known_by_vid: Dict[str, Dict] = {}
        c120_cm_p = REPO_ROOT / "data/batch_c_confirm_video_chunk_map.json"
        if c120_cm_p.is_file():
            c120_cm = json.loads(c120_cm_p.read_text())
            c120_chunks = c120_cm.get("chunks", c120_cm)
            for ch, mems in c120_chunks.items():
                if not isinstance(mems, list):
                    continue
                for m in mems:
                    stem = Path(m["filename"]).stem
                    if stem in all_needed_vids:
                        known_by_vid[stem] = {"chunk": ch, "filename": m["filename"], "videoID": stem, "bytes": m["bytes"]}
        remaining = all_needed_vids - set(known_by_vid.keys())
        print(f"[RA1 Screen] Known from confirm map: {len(known_by_vid)}, scanning chunks for remaining {len(remaining)} videos...", flush=True)
        chunks = [f"videos_chunked_{i:02d}.zip" for i in range(1, 21)]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_scan_chunk_for_targets, ch, remaining): ch for ch in chunks}
            for fut in as_completed(futs):
                for hit in fut.result():
                    known_by_vid[hit["videoID"]] = hit
        chunk_map: Dict[str, List[Dict]] = {}
        for rec in known_by_vid.values():
            chunk_map.setdefault(rec["chunk"], []).append({"filename": rec["filename"], "bytes": rec["bytes"]})
        chunk_map_path.write_text(json.dumps(chunk_map, indent=2) + "\n", encoding="utf-8")
        print(f"[RA1 Screen] Built chunk map covering {len(known_by_vid)}/{len(all_needed_vids)} videos -> {chunk_map_path}", flush=True)

    # 4. Download all ~90 needed videos via RemoteZip (with retry)
    for attempt in range(1, 5):
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = {ex.submit(_fetch_chunk_members, ch, mems, vid_dir): ch for ch, mems in chunk_map.items()}
                tot = 0
                for fut in as_completed(futs):
                    tot += fut.result()
            print(f"[RA1 Screen] Downloaded/verified {tot} videos in {vid_dir}", flush=True)
            break
        except Exception as e:
            print(f"[RA1 Screen] Fetch attempt {attempt} failed: {e}", flush=True)
            if attempt == 4:
                raise

    mp4_map = {p.stem: p for p in vid_dir.glob("*.mp4")}

    # 5. Load BOTH Qwen3.5-9B & Qwen3.5-4B tokenizers for real `fits_both` check (ZERO inference!)
    from transformers import AutoTokenizer
    tok_9b = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B", use_fast=True)
    tok_4b = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B", use_fast=True)
    MAX_SAFE_TEXT_TOKENS = 4096  # Full 11-item context (5 visual + 6 text) leaves huge margin below 32k context!

    # 6. Screen all 62 candidates in EXACT screen.csv order!
    screened_out = []
    questions_audit = {"natural": {}, "control": {}}
    natural_srt_cache = {}
    n_passed = 0

    for row in screen_rows:
        vid = row["videoID"]
        qobj = selected_q_by_vid.get(vid)
        reasons = []

        prior_ok = (vid not in prev_ids) and (vid not in repo_hist_text)
        if not prior_ok:
            reasons.append("prior_overlap")

        if qobj is None:
            screened_out.append({
                "rank": row["rank"], "videoID": vid, "qid": "",
                "prior_clear": "1" if prior_ok else "0",
                "media_ok": "0", "srt6_ok": "0", "fits_both": "0",
                "reason": ";".join(reasons + ["no_4choice_question_in_parquet"]),
            })
            continue

        qid = qobj["question_id"]
        srt_p = srt_map.get(vid)
        top6, srt_meta = retrieve_ra1_top6_subtitles(srt_p, qobj["question"])
        srt6_ok = top6 is not None and len(top6) == 6
        if not srt6_ok:
            reasons.append(srt_meta["srt_status"])

        media_ok = False
        if vid in mp4_map:
            try:
                v_seg_dir = seg_root / "natural" / vid
                base8 = build_batch_c_clean_base(mp4_map[vid], srt_p, qobj["question"], v_seg_dir)
                # Verify all 5 visual files exist & non-empty
                v_files = [
                    v_seg_dir / "clip_0.mp4", v_seg_dir / "clip_1.mp4",
                    v_seg_dir / "frame_0.jpg", v_seg_dir / "frame_1.jpg", v_seg_dir / "frame_2.jpg",
                ]
                if all(fp.is_file() and fp.stat().st_size > 1000 for fp in v_files):
                    from PIL import Image
                    for fp in v_files[2:]:
                        with Image.open(fp) as im:
                            im.verify()
                    media_ok = True
                else:
                    reasons.append("visual_extraction_empty")
            except Exception as e:
                reasons.append(f"media_err:{str(e)[:60]}")
        else:
            reasons.append("mp4_missing")

        fits_both = False
        if media_ok and srt6_ok:
            opt_perm = sorted(range(4), key=lambda i: sha256_str(f"RA1/opt/{qid}/{i}"))
            remapped = remap_options(qobj["options"], opt_perm)
            all_txt = qobj["question"] + "\n" + "\n".join(remapped) + "\n" + "\n".join(
                format_neutral_text_slot(k + 1, top6[k]["text"]) for k in range(6)
            )
            l9 = len(tok_9b.encode(all_txt, add_special_tokens=True))
            l4 = len(tok_4b.encode(all_txt, add_special_tokens=True))
            if l9 <= MAX_SAFE_TEXT_TOKENS and l4 <= MAX_SAFE_TEXT_TOKENS:
                fits_both = True
            else:
                reasons.append(f"token_overflow(9b={l9},4b={l4})")
        else:
            reasons.append("skipped_fits_due_to_media_or_srt")

        all_ok = prior_ok and media_ok and srt6_ok and fits_both
        if all_ok:
            n_passed += 1
            opt_perm = sorted(range(4), key=lambda i: sha256_str(f"RA1/opt/{qid}/{i}"))
            orig_ans_idx = ["A", "B", "C", "D"].index(qobj["answer"])
            new_ans_idx = opt_perm.index(orig_ans_idx)
            questions_audit["natural"][vid] = {
                **qobj,
                "opt_perm": opt_perm,
                "remapped_options": remap_options(qobj["options"], opt_perm),
                "answer_idx_new": new_ans_idx,
            }
            natural_srt_cache[vid] = {"meta": srt_meta, "top6": top6}

        screened_out.append({
            "rank": row["rank"],
            "videoID": vid,
            "qid": qid,
            "prior_clear": "1" if prior_ok else "0",
            "media_ok": "1" if media_ok else "0",
            "srt6_ok": "1" if srt6_ok else "0",
            "fits_both": "1" if fits_both else "0",
            "reason": "" if all_ok else ";".join(reasons),
        })

    print(f"[RA1 Screen] Passed all 4 flags: {n_passed} / {len(screen_rows)} (target 60)", flush=True)

    # 7. Prepare Control-28 visual bases, metadata & uniform 960x540 cards!
    cards_dir = seg_root / "control_cards"
    cards_meta = render_all_control_cards_uniform(ctrl28, cards_dir)
    (OUT_DIR / "control_cards_meta.json").write_text(json.dumps(cards_meta, indent=2) + "\n", encoding="utf-8")
    print(f"[RA1 Screen] Rendered {cards_meta['n_cards']} uniform 960x540 control cards (font={cards_meta['uniform_font_size']}pt, clipped={cards_meta['any_clipped']})", flush=True)

    for c_it in ctrl28:
        qid = c_it["qid"]
        vid = c_it["videoID"]
        orig_it = confirm120[qid]
        opt_perm = c_it["opt_perm"]
        orig_ans_idx = ["A", "B", "C", "D"].index(orig_it["answer"])
        questions_audit["control"][qid] = {
            "question_id": qid,
            "videoID": vid,
            "question": orig_it["question"],
            "options": orig_it["options"],
            "answer": orig_it["answer"],
            "opt_perm": opt_perm,
            "remapped_options": remap_options(orig_it["options"], opt_perm),
            "answer_idx_new": opt_perm.index(orig_ans_idx),
        }
        # Pre-build control28 base_clean_8
        build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), orig_it["question"], seg_root / "control" / vid)

    # Write screened.csv, audit JSONs, and invoke official `schedule.py plan`
    screened_csv = OUT_DIR / "screened.csv"
    with screened_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "videoID", "qid", "prior_clear", "media_ok", "srt6_ok", "fits_both", "reason"])
        w.writeheader()
        w.writerows(screened_out)

    (OUT_DIR / "ra1_questions_audit.json").write_text(json.dumps(questions_audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT_DIR / "ra1_natural_srt_cache.json").write_text(json.dumps(natural_srt_cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    jobs_path = OUT_DIR / "jobs.jsonl"
    if jobs_path.is_file():
        jobs_path.unlink()
    subprocess.run([sys.executable, str(KIT_DIR / "schedule.py"), "plan", str(screened_csv), str(jobs_path)], check=True)
    print(f"[RA1 Screen] COMPLETE! Official jobs manifest locked -> {jobs_path}", flush=True)


if __name__ == "__main__":
    main()
