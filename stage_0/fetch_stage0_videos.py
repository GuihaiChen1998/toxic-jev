"""Lean Stage 0 video & subtitle fetcher using RemoteZip HTTP Range extraction.

Downloads ONLY the 117 required Video-MME short `.mp4` files (~1-2 GB total instead of 100 GB of zip chunks)
plus `subtitle.zip` (7.5 MB).
"""

from __future__ import annotations

import argparse
import json
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from huggingface_hub import hf_hub_download
from remotezip import RemoteZip


def fetch_chunk_members(chunk_fn: str, members: list[dict], out_video_dir: Path) -> int:
    url = f"https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/{chunk_fn}"
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        final_url = r.geturl()

    downloaded = 0
    with RemoteZip(final_url) as rz:
        for m in members:
            fname = m["filename"]
            target = out_video_dir / Path(fname).name
            if target.is_file() and target.stat().st_size == m["bytes"]:
                downloaded += 1
                continue
            data = rz.read(fname)
            target.write_bytes(data)
            downloaded += 1
    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunk_map", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="/workspace/stage0_run/videomme")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--from_hf_cache", type=str, default="", help="Optional HF model repo containing cache/stage0_videomme_117.tar")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    vid_dir = out_dir / "videos"
    sub_dir = out_dir / "subtitles"
    vid_dir.mkdir(parents=True, exist_ok=True)

    # Fast path: restore pre-bundled 117-video + subtitle tar from HF cache
    if args.from_hf_cache:
        import os
        import tarfile

        tar_path = hf_hub_download(
            repo_id=args.from_hf_cache,
            repo_type="model",
            filename="cache/stage0_videomme_117.tar",
            token=os.environ.get("HF_TOKEN"),
            local_dir=str(out_dir.parent),
        )
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(out_dir.parent)
        print(f"Restored 117 videos + subtitles from HF cache {args.from_hf_cache} -> {out_dir}", flush=True)
        return

    # 1. Subtitles (7.5 MB)
    if not sub_dir.exists():
        sub_zip = hf_hub_download(
            repo_id="lmms-eval/Video-MME",
            repo_type="dataset",
            filename="subtitle.zip",
            local_dir=str(out_dir),
        )
        with zipfile.ZipFile(sub_zip) as zf:
            zf.extractall(sub_dir)
    print(f"Subtitles ready in {sub_dir}", flush=True)

    # 2. Selective byte-range extraction of ONLY the 117 needed mp4s
    cmap = json.loads(Path(args.chunk_map).read_text(encoding="utf-8"))
    chunks = cmap["chunks"]
    total_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(fetch_chunk_members, fn, members, vid_dir): fn
            for fn, members in chunks.items()
        }
        for fut in as_completed(futs):
            fn = futs[fut]
            n = fut.result()
            total_done += n
            print(f"  [chunk {fn}] extracted {n} videos (cum={total_done}/{cmap['total_matched']})", flush=True)
    print(f"ALL {total_done} Stage 0 videos ready in {vid_dir}", flush=True)


if __name__ == "__main__":
    main()
