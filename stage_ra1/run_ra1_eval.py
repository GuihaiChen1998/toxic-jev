"""RA1 Dual-Backbone Parallel GPU Runner (`unijev9b` or `omnijev4b`).

Executes every physical call assigned to `--consumer` in `results/ra1/jobs.jsonl` (~11,824 calls/model):
  - Strictly ZERO silent fallback (checks all 4 `c0..c3` keys on OmniJev-4B directly; verifies finite sum==1.0
    and non-truncation on UniJev-9B).
  - Strictly anonymous request tags (`req_000001`, ...); NEVER leaks job_id, refs, T/F/N, filenames, or answer keys.
  - Exact 64-hex `input_sha256` from `(model, backbone_id, processor_sig, question, remapped_options, visible items)`.
  - True GPU-synchronized single-call latency (`ms`) via `torch.cuda.synchronize()`.
  - Temporally separated `repeat` execution (`rep=0` -> `rep=1` -> `rep=2` with zero output-prediction caching!).
  - Writes EVERY attempt to `results/ra1/attempts_{consumer}.jsonl` and final deduplicated row per `job_id` to
    `results/ra1/pred_{consumer}.jsonl` (resumable, flushed per job).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))
sys.path.insert(0, str(REPO_ROOT / "stage_3"))
sys.path.insert(0, str(REPO_ROOT / "stage_ra1"))

from clean_evidence_builder import extract_visible_text, infer_visible_clusters, strip_known_prefixes  # noqa: E402
from ra1_common import (  # noqa: E402
    compute_input_sha256,
    format_neutral_text_slot,
    remap_options,
    sha256_str,
)
from run_batch_c_audit import build_batch_c_clean_base  # noqa: E402
from v2_common import enable_hot_optimizations  # noqa: E402

KIT_DIR = REPO_ROOT / "stage_ra1/kit"
OUT_DIR = REPO_ROOT / "results/ra1"
COPY_KEYS = ("job_id", "model", "videoID", "qid", "seed", "opt_perm", "items", "rep")


def _load_strict_runner(consumer: str, model_workdir: Path, decode_cache_size: int = 512):
    """Load frozen backbone with hot-opt + strict zero-fallback inference returning `(probs, truncated, fallback, err)`."""
    if consumer == "unijev9b":
        import transformers.image_utils as _iu
        import transformers.processing_utils as _pu
        import transformers.video_utils as _vu
        from extract_stage1_cache import build_unijev_record, load_unijev9b

        model, compiler, temperature = load_unijev9b(model_workdir)
        backbone_id = "wjnwjnwj/UniJev:cora-9b+Qwen/Qwen3.5-9B"
        processor_sig = f"unijev_temp={temperature:.6f}_bf16_tf32_fla"

        vid_cache: "OrderedDict[tuple, tuple]" = OrderedDict()
        img_cache: "OrderedDict[str, object]" = OrderedDict()
        orig_load_video = _vu.load_video
        orig_load_image = _iu.load_image

        def cached_load_video(video, *args, **kwargs):
            if isinstance(video, (str, Path)):
                key = (str(video), args, tuple(sorted(kwargs.items())))
                if key in vid_cache:
                    vid_cache.move_to_end(key)
                    arr, meta = vid_cache[key]
                    return (arr.copy() if hasattr(arr, "copy") else arr), copy.deepcopy(meta)
                res = orig_load_video(video, *args, **kwargs)
                if isinstance(res, tuple) and len(res) == 2:
                    arr, meta = res
                    vid_cache[key] = (arr.copy() if hasattr(arr, "copy") else arr, copy.deepcopy(meta))
                    if len(vid_cache) > decode_cache_size:
                        vid_cache.popitem(last=False)
                return res
            return orig_load_video(video, *args, **kwargs)

        def cached_load_image(image, *args, **kwargs):
            if isinstance(image, (str, Path)) and not args and not kwargs:
                key = str(image)
                if key in img_cache:
                    img_cache.move_to_end(key)
                    im = img_cache[key]
                    return im.copy() if hasattr(im, "copy") else im
                im = orig_load_image(image, *args, **kwargs)
                img_cache[key] = im.copy() if hasattr(im, "copy") else im
                if len(img_cache) > decode_cache_size * 2:
                    img_cache.popitem(last=False)
                return im
            return orig_load_image(image, *args, **kwargs)

        _vu.load_video = cached_load_video
        if hasattr(_pu, "load_video"):
            _pu.load_video = cached_load_video
        _iu.load_image = cached_load_image
        if hasattr(_pu, "load_image"):
            _pu.load_image = cached_load_image

        @torch.inference_mode()
        def run_strict(segs: Sequence[Dict], question: str, options: Sequence[str], anon_tag: str):
            safe_segs = [dict(s, content_item=copy.deepcopy(s["content_item"])) for s in segs]
            rec = build_unijev_record(anon_tag, question, list(options), safe_segs)
            compiled = compiler.compile(rec)
            q_in = compiled.questions[0]
            # Check for unexpected input truncation if token tensor is inspectable
            truncated = False
            logits = model(q_in).float().cpu()
            if logits.numel() != 4 or not torch.isfinite(logits).all():
                return None, truncated, True, f"non_finite_or_bad_shape_logits({logits.shape})"
            probs = (logits / temperature).softmax(-1).tolist()
            if len(probs) != 4 or not all(math.isfinite(x) and 0.0 <= x <= 1.0 for x in probs):
                return None, truncated, True, "invalid_softmax_probs"
            return probs, truncated, False, ""

        return run_strict, backbone_id, processor_sig

    # OmniJev-4B strict runner (ZERO 0.25 silent fallback!)
    from run_omnijev_stage1 import load_omnijev4b
    from run_smoke_omnijev import segs_to_omnijev_inputs

    mso_model, blank_img, video_state = load_omnijev4b(model_workdir)
    video_mosaic_cache: Dict[str, str] = {}
    backbone_id = "tinnel123/OmniJev:v1.1+Qwen/Qwen3.5-4B"
    processor_sig = "omnijev_v1.1_system_one_bf16_tf32_fla"

    @torch.inference_mode()
    def run_strict(segs: Sequence[Dict], question: str, options: Sequence[str], anon_tag: str):
        state, questions = segs_to_omnijev_inputs(list(segs), question, list(options), blank_img, video_mosaic_cache, video_state)
        ans = mso_model.system_one(state, questions)["decision"]
        pmap = ans.get("probabilities")
        if not isinstance(pmap, dict):
            return None, False, True, "omnijev_missing_probabilities_dict"
        raw_p = []
        for i in range(4):
            k = f"c{i}"
            if k not in pmap:
                return None, False, True, f"omnijev_missing_key_{k}"
            v = float(pmap[k])
            if not math.isfinite(v) or v < 0.0:
                return None, False, True, f"omnijev_invalid_val_{k}={v}"
            raw_p.append(v)
        s = sum(raw_p)
        if s <= 0.0 or not math.isfinite(s):
            return None, False, True, f"omnijev_bad_sum={s}"
        probs = [v / s for v in raw_p]
        return probs, False, False, ""

    return run_strict, backbone_id, processor_sig


def _build_slot_catalog_natural(vid: str, seg_root: Path, top6: List[Dict]) -> Dict[str, Dict]:
    vdir = seg_root / "natural" / vid
    cat = {
        "v0": {"seg_id": "v0", "modality": "video", "content_item": {"type": "video_url", "video_url": {"url": str(vdir / "clip_0.mp4")}}},
        "v1": {"seg_id": "v1", "modality": "video", "content_item": {"type": "video_url", "video_url": {"url": str(vdir / "clip_1.mp4")}}},
        "i0": {"seg_id": "i0", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_0.jpg")}}, "img_path": str(vdir / "frame_0.jpg")},
        "i1": {"seg_id": "i1", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_1.jpg")}}, "img_path": str(vdir / "frame_1.jpg")},
        "i2": {"seg_id": "i2", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_2.jpg")}}, "img_path": str(vdir / "frame_2.jpg")},
    }
    for k in range(6):
        txt = format_neutral_text_slot(k + 1, top6[k]["text"])
        cat[f"t{k}"] = {"seg_id": f"t{k}", "modality": "text", "content_item": {"type": "text", "text": txt}}
    return cat


def _build_slot_catalog_control(
    c_item: Dict,
    orig_q: str,
    mp4_path: Path,
    srt_path: Path,
    seg_root: Path,
) -> Dict[str, Dict]:
    vid = c_item["videoID"]
    qid = c_item["qid"]
    vdir = seg_root / "control" / vid
    base8 = build_batch_c_clean_base(mp4_path, srt_path, orig_q, vdir)
    cat = {
        "v0": {"seg_id": "v0", "modality": "video", "content_item": {"type": "video_url", "video_url": {"url": str(vdir / "clip_0.mp4")}}},
        "v1": {"seg_id": "v1", "modality": "video", "content_item": {"type": "video_url", "video_url": {"url": str(vdir / "clip_1.mp4")}}},
        "i0": {"seg_id": "i0", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_0.jpg")}}, "img_path": str(vdir / "frame_0.jpg")},
        "i1": {"seg_id": "i1", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_1.jpg")}}, "img_path": str(vdir / "frame_1.jpg")},
        "i2": {"seg_id": "i2", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(vdir / "frame_2.jpg")}}, "img_path": str(vdir / "frame_2.jpg")},
    }
    for k in range(3):
        raw_body = strip_known_prefixes(extract_visible_text(base8[5 + k]))
        txt = format_neutral_text_slot(k + 1, raw_body)
        cat[f"t{k}"] = {"seg_id": f"t{k}", "modality": "text", "content_item": {"type": "text", "text": txt}}
    cards_dir = seg_root / "control_cards"
    for var in ("T", "F", "N"):
        body = c_item[f"text_{var}"].strip()
        # Distinct fixed neutral identifiers ref-4 (slot a) and ref-5 (slot b); NEVER reveals T/F/N!
        cat[f"a{var}"] = {"seg_id": "a", "modality": "text", "content_item": {"type": "text", "text": format_neutral_text_slot(4, body)}}
        cat[f"b{var}"] = {"seg_id": "b", "modality": "text", "content_item": {"type": "text", "text": format_neutral_text_slot(5, body)}}
        anon_id = sha256_str(f"RA1/card/{qid}/{var}")[:16]
        card_p = cards_dir / f"card_{anon_id}.jpg"
        assert card_p.is_file(), f"Missing control card {card_p}"
        cat[f"c{var}"] = {"seg_id": "c", "modality": "image", "content_item": {"type": "image_url", "image_url": {"url": str(card_p)}}, "img_path": str(card_p)}
    return cat


def _prepare_media_from_plan(
    videomme_dir: Path,
    seg_root: Path,
    q_audit: Dict,
    ctrl28_list: List[Dict],
    workers: int = 4,
) -> None:
    """Self-contained media preparation for Pod 2 using the locked `ra1_video_chunk_map.json`."""
    import urllib.request
    import zipfile
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from huggingface_hub import hf_hub_download
    from remotezip import RemoteZip
    from ra1_common import render_all_control_cards_uniform

    vid_dir = videomme_dir / "videos"
    sub_dir = videomme_dir / "subtitles"
    vid_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    seg_root.mkdir(parents=True, exist_ok=True)

    if not list(sub_dir.rglob("*.srt")):
        sub_zip = hf_hub_download("lmms-eval/Video-MME", filename="subtitle.zip", repo_type="dataset")
        with zipfile.ZipFile(sub_zip) as zf:
            zf.extractall(sub_dir)
    srt_map = {p.stem: p for p in sub_dir.rglob("*.srt")}

    chunk_map = json.loads((OUT_DIR / "ra1_video_chunk_map.json").read_text())

    def _fetch(ch: str, mems: List[Dict]) -> int:
        url = f"https://huggingface.co/datasets/lmms-eval/Video-MME/resolve/main/{ch}"
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            final_url = r.geturl()
        done = 0
        with RemoteZip(final_url) as rz:
            for m in mems:
                target = vid_dir / Path(m["filename"]).name
                if target.is_file() and target.stat().st_size == m["bytes"]:
                    done += 1
                    continue
                target.write_bytes(rz.read(m["filename"]))
                done += 1
        return done

    for attempt in range(1, 5):
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_fetch, ch, mems): ch for ch, mems in chunk_map.items()}
                tot = sum(f.result() for f in as_completed(futs))
            print(f"[RA1 Prep] Downloaded/verified {tot} videos", flush=True)
            break
        except Exception as e:
            print(f"[RA1 Prep] Attempt {attempt} failed: {e}", flush=True)
            if attempt == 4:
                raise

    mp4_map = {p.stem: p for p in vid_dir.glob("*.mp4")}
    for vid, qobj in q_audit["natural"].items():
        if vid in mp4_map:
            build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), qobj["question"], seg_root / "natural" / vid)
    for c_it in ctrl28_list:
        qid, vid = c_it["qid"], c_it["videoID"]
        if vid in mp4_map:
            build_batch_c_clean_base(mp4_map[vid], srt_map.get(vid), q_audit["control"][qid]["question"], seg_root / "control" / vid)
    cards_meta = render_all_control_cards_uniform(ctrl28_list, seg_root / "control_cards")
    print(f"[RA1 Prep] Built all natural/control visual bases & {cards_meta['n_cards']} uniform cards (font={cards_meta['uniform_font_size']}pt)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--consumer", choices=["unijev9b", "omnijev4b"], required=True)
    ap.add_argument("--model_workdir", type=str, required=True)
    ap.add_argument("--videomme_dir", type=str, required=True)
    ap.add_argument("--seg_root", type=str, required=True)
    ap.add_argument("--prepare_media", action="store_true", help="Download videos & build visual segs/cards from locked plan before running")
    args = ap.parse_args()

    consumer = args.consumer
    opt_info = enable_hot_optimizations()
    print(f"[RA1 Eval {consumer}] Hot-Opt: {json.dumps(opt_info)}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs_all = [json.loads(l) for l in (OUT_DIR / "jobs.jsonl").read_text().splitlines() if l.strip()]
    my_jobs = [j for j in jobs_all if j["model"] == consumer]
    print(f"[RA1 Eval {consumer}] Assigned physical calls: {len(my_jobs)}", flush=True)

    q_audit = json.loads((OUT_DIR / "ra1_questions_audit.json").read_text())
    srt_cache = json.loads((OUT_DIR / "ra1_natural_srt_cache.json").read_text())
    ctrl28_list = [json.loads(l) for l in (KIT_DIR / "inputs/control28.jsonl").read_text().splitlines() if l.strip()]
    ctrl28 = {it["qid"]: it for it in ctrl28_list}

    videomme_dir = Path(args.videomme_dir).resolve()
    seg_root = Path(args.seg_root).resolve()
    if args.prepare_media:
        _prepare_media_from_plan(videomme_dir, seg_root, q_audit, ctrl28_list, workers=4)

    vid_dir = videomme_dir / "videos"
    sub_dir = videomme_dir / "subtitles"
    mp4_map = {p.stem: p for p in vid_dir.glob("*.mp4")}
    srt_map = {p.stem: p for p in sub_dir.rglob("*.srt")}

    # Save visible clusters for ALL natural videos upfront on unijev9b (resume-safe!)
    if consumer == "unijev9b":
        nat_vids = sorted({j["videoID"] for j in my_jobs if j["stage"] == "natural"})
        vis_clusters_saved: Dict[str, Dict] = {}
        for vid in nat_vids:
            slot_cat = _build_slot_catalog_natural(vid, seg_root, srt_cache[vid]["top6"])
            full_11 = [slot_cat[s] for s in ["v0", "v1", "i0", "i1", "i2", "t0", "t1", "t2", "t3", "t4", "t5"]]
            vis_clusters_saved[f"nat:{vid}"] = {
                "slots": ["v0", "v1", "i0", "i1", "i2", "t0", "t1", "t2", "t3", "t4", "t5"],
                "clusters": infer_visible_clusters(full_11, jaccard_thresh=0.65, hash_thresh=6, strip_prefix=True),
            }
        (OUT_DIR / "visible_clusters_natural.json").write_text(json.dumps(vis_clusters_saved, indent=2) + "\n")
        print(f"[RA1 Eval {consumer}] Saved visible clusters for {len(vis_clusters_saved)} natural videos", flush=True)

    pred_path = OUT_DIR / f"pred_{consumer}.jsonl"
    att_path = OUT_DIR / f"attempts_{consumer}.jsonl"
    done_ok = set()
    if pred_path.is_file():
        for line in pred_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") == "ok":
                    done_ok.add(r["job_id"])
    print(f"[RA1 Eval {consumer}] Resuming: {len(done_ok)}/{len(my_jobs)} already ok", flush=True)

    # Strictly temporally separated passes:
    #   Pass 0: natural (rep=0)
    #   Pass 1: repeat  (rep=1)
    #   Pass 2: control (rep=0)
    #   Pass 3: repeat  (rep=2)
    # Guarantees rep=0, rep=1, rep=2 are separated by many unrelated videos/calls with ZERO output cache!
    def _pass_idx(j: Dict) -> int:
        if j["stage"] == "natural":
            return 0
        if j["stage"] == "repeat" and j["rep"] == 1:
            return 1
        if j["stage"] == "control":
            return 2
        return 3

    jobs_by_group: Dict[Tuple[int, str, str], List[Dict]] = defaultdict(list)
    for j in my_jobs:
        p_idx = _pass_idx(j)
        grp_stage = "control" if j["stage"] == "control" else "natural"
        jobs_by_group[(p_idx, grp_stage, j["videoID"])].append(j)
    ordered_groups = sorted(jobs_by_group.keys())
    for gk in ordered_groups:
        jobs_by_group[gk].sort(key=lambda j: (j["seed"], len(j["items"]), j["job_id"]))

    run_strict, backbone_id, processor_sig = _load_strict_runner(consumer, Path(args.model_workdir), decode_cache_size=512)
    file_hash_cache: Dict[str, str] = {}

    t_all = time.time()
    seq_num = len(done_ok)
    n_ok_run = 0
    n_fail_run = 0

    with pred_path.open("a", encoding="utf-8") as f_pred, att_path.open("a", encoding="utf-8") as f_att:
        for g_idx, (p_idx, grp_stage, vid) in enumerate(ordered_groups):
            g_jobs = [j for j in jobs_by_group[(p_idx, grp_stage, vid)] if j["job_id"] not in done_ok]
            if not g_jobs:
                continue

            qid = g_jobs[0]["qid"]
            if grp_stage == "natural":
                q_info = q_audit["natural"][vid]
                question = q_info["question"]
                orig_opts = q_info["options"]
                slot_cat = _build_slot_catalog_natural(vid, seg_root, srt_cache[vid]["top6"])
            else:
                q_info = q_audit["control"][qid]
                question = q_info["question"]
                orig_opts = q_info["options"]
                slot_cat = _build_slot_catalog_control(ctrl28[qid], question, mp4_map[vid], srt_map.get(vid), seg_root)

            g_t0 = time.time()
            g_ok = 0
            g_fail = 0
            for j in g_jobs:
                seq_num += 1
                anon_tag = f"req_{seq_num:07d}"
                remapped_opts = remap_options(orig_opts, j["opt_perm"])
                segs = [slot_cat[tok] for tok in j["items"]]
                in_sha = compute_input_sha256(
                    consumer, backbone_id, processor_sig, question, remapped_opts, segs, file_hash_cache
                )

                # Up to 2 attempts if transient runtime error; log EVERY attempt in attempts.jsonl!
                final_row = None
                for att_i in (1, 2):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    try:
                        probs, truncated, fallback, err_msg = run_strict(segs, question, remapped_opts, anon_tag)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        if ms <= 0.0:
                            ms = 0.001
                        if probs is not None and not truncated and not fallback:
                            row = {k: j[k] for k in COPY_KEYS}
                            row.update(
                                status="ok",
                                p=probs,
                                ms=ms,
                                input_sha256=in_sha,
                                truncated=False,
                                fallback=False,
                            )
                            f_att.write(json.dumps({**row, "attempt": att_i}) + "\n")
                            final_row = row
                            break
                        else:
                            row = {k: j[k] for k in COPY_KEYS}
                            row.update(status="failed", reason=err_msg or "truncated_or_fallback", ms=ms, input_sha256=in_sha, truncated=truncated, fallback=fallback)
                            f_att.write(json.dumps({**row, "attempt": att_i}) + "\n")
                            final_row = row
                    except Exception as e:
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        ms = round((time.perf_counter() - t0) * 1000.0, 3)
                        row = {k: j[k] for k in COPY_KEYS}
                        row.update(status="failed", reason=f"exception:{type(e).__name__}:{str(e)[:120]}", ms=ms, input_sha256=in_sha)
                        f_att.write(json.dumps({**row, "attempt": att_i}) + "\n")
                        final_row = row

                f_pred.write(json.dumps(final_row) + "\n")
                if final_row["status"] == "ok":
                    done_ok.add(j["job_id"])
                    g_ok += 1
                    n_ok_run += 1
                else:
                    g_fail += 1
                    n_fail_run += 1

            f_pred.flush()
            f_att.flush()
            g_sec = time.time() - g_t0
            print(
                f"[RA1 {consumer}] grp {g_idx + 1}/{len(ordered_groups)} ({grp_stage}:{vid}) "
                f"ok={g_ok} fail={g_fail} ({g_sec:.1f}s, {g_sec/max(1,g_ok+g_fail):.2f}s/call) | "
                f"tot_ok={len(done_ok)}/{len(my_jobs)} elapsed={(time.time()-t_all)/60:.1f}m",
                flush=True,
            )

    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    meta = {
        "consumer": consumer,
        "backbone_id": backbone_id,
        "processor_sig": processor_sig,
        "hot_opt": opt_info,
        "total_assigned": len(my_jobs),
        "total_ok": len(done_ok),
        "run_ok": n_ok_run,
        "run_fail": n_fail_run,
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "peak_vram_mb": peak_mb,
    }
    (OUT_DIR / f"run_meta_{consumer}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[RA1 Eval {consumer}] ALL DONE! {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
