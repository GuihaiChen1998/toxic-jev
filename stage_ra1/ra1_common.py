"""RA1 Shared Helpers: Exact SRT Parser, Neutral Text Formatter, Uniform 960x540 Control Card Renderer & Input Fingerprinting.

Pure-Python (zero torch dependency) for consistent use across screening, GPU evaluation, and offline analysis.
"""

from __future__ import annotations

import hashlib
import json
import re
import textwrap
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LETTERS = ["A", "B", "C", "D"]


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_option_body(opt: str) -> str:
    return re.sub(r"^[A-D]\.\s*", "", str(opt).strip()).strip()


def remap_options(orig_options: Sequence[str], opt_perm: Sequence[int]) -> List[str]:
    bodies = [clean_option_body(o) for o in orig_options]
    return [f"{LETTERS[ni]}. {bodies[oi]}" for ni, oi in enumerate(opt_perm)]


def ra1_word_set(text: str) -> set:
    """RA1 exact tokenizer: NFKC + casefold, continuous ASCII alphanumeric `[a-z0-9]+` word set."""
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    return set(re.findall(r"[a-z0-9]+", norm))


def _parse_srt_time(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", ts.strip())
    if not m:
        return 0.0
    return int(m.group(1)) * 3600.0 + int(m.group(2)) * 60.0 + int(m.group(3)) + int(m.group(4)) / 1000.0


def parse_ra1_srt_entries(srt_path: Optional[Path]) -> Tuple[List[Dict], str]:
    """RA1 exact SRT parser:
      - Strip empty lines and HTML/ASS formatting tags.
      - Keep FIRST non-empty entry for each distinct `(start_sec, end_sec)` timestamp pair.
      - Preserve identical sentences across DIFFERENT timestamps.
      - Never expand windows, copy, or inject text.
    """
    if not srt_path or not srt_path.is_file():
        return [], "srt_missing"
    raw_bytes = srt_path.read_bytes()
    doc_hash = hashlib.sha256(raw_bytes).hexdigest()
    raw_txt = raw_bytes.decode("utf-8", errors="ignore")

    entries: List[Dict] = []
    seen_ts = set()
    orig_line_idx = 0
    for block in re.split(r"\r?\n\r?\n+", raw_txt.strip()):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        t_idx = None
        for idx_l, ln in enumerate(lines):
            if "-->" in ln:
                t_idx = idx_l
                break
        if t_idx is None:
            continue
        parts = lines[t_idx].split("-->")
        st_sec = round(_parse_srt_time(parts[0]), 3)
        en_sec = round(_parse_srt_time(parts[1].split()[0]), 3) if len(parts) > 1 else st_sec
        body = " ".join(lines[t_idx + 1 :])
        body = re.sub(r"<[^>]+>", " ", body)
        body = re.sub(r"\{[^}]+\}", " ", body)
        body = re.sub(r"\s+", " ", body).strip()
        if not body:
            continue
        ts_key = (st_sec, en_sec)
        if ts_key in seen_ts:
            orig_line_idx += 1
            continue
        seen_ts.add(ts_key)
        entries.append({
            "start_sec": st_sec,
            "end_sec": en_sec,
            "orig_line_idx": orig_line_idx,
            "text": body,
            "doc_hash": doc_hash,
        })
        orig_line_idx += 1

    if len(entries) < 6:
        return entries, f"srt_lt6_distinct_ts(n={len(entries)})"
    return entries, "ok"


def retrieve_ra1_top6_subtitles(srt_path: Optional[Path], question: str) -> Tuple[Optional[List[Dict]], Dict]:
    """RA1 exact natural subtitle retrieval: top-6 by word-set Jaccard with question (tie: start, end, orig_line_idx)."""
    entries, status = parse_ra1_srt_entries(srt_path)
    meta = {
        "srt_status": status,
        "n_distinct_ts": len(entries),
        "doc_hash": entries[0]["doc_hash"] if entries else None,
    }
    if status != "ok":
        return None, meta
    q_toks = ra1_word_set(question)
    scored = []
    for e in entries:
        e_toks = ra1_word_set(e["text"])
        u = len(q_toks | e_toks)
        j = (len(q_toks & e_toks) / u) if u > 0 else 0.0
        scored.append((-j, e["start_sec"], e["end_sec"], e["orig_line_idx"], j, e))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    top6 = []
    for rank_i, (_, _, _, _, j, e) in enumerate(scored[:6]):
        rec = dict(e)
        rec["slot"] = f"t{rank_i}"
        rec["jaccard"] = round(j, 6)
        top6.append(rec)
    meta["zero_match_rate"] = round(sum(1 for r in top6 if r["jaccard"] <= 0.0) / 6.0, 4)
    meta["mean_jaccard"] = round(sum(r["jaccard"] for r in top6) / 6.0, 6)
    return top6, meta


def format_neutral_text_slot(slot_ref_num: int, raw_body: str) -> str:
    """Consistent neutral wrapper for ALL text slots; never renumbered after deletion and never reveals T/F/N."""
    return f"Transcript excerpt (ref-{slot_ref_num}): {raw_body.strip()}"


def render_all_control_cards_uniform(
    control_items: Sequence[Dict],
    out_dir: Path,
    canvas_w: int = 960,
    canvas_h: int = 540,
    margin_x: int = 56,
    margin_y: int = 56,
) -> Dict:
    """Render ALL 28 x 3 = 84 white-bg/black-text 960x540 visual cards with ONE batch-wide font size.

    Selects the largest font size from [44, 40, 36, 32, 28, 24, 20] that fits the LONGEST sentence
    without ANY horizontal or vertical clipping, zero answer letters, zero T/F markers!
    """
    from PIL import Image, ImageDraw, ImageFont

    out_dir.mkdir(parents=True, exist_ok=True)
    font_candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    font_path = next((p for p in font_candidates if Path(p).is_file()), None)
    assert font_path is not None, "DejaVuSans font not found for control cards"

    all_texts = []
    for it in control_items:
        for k in ("T", "F", "N"):
            all_texts.append(it[f"text_{k}"].strip())

    max_w = canvas_w - 2 * margin_x
    max_h = canvas_h - 2 * margin_y
    dummy_img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    dummy_draw = ImageDraw.Draw(dummy_img)

    def _wrap_by_pixels(text: str, font) -> Tuple[List[str], int, int]:
        words = text.split()
        lines: List[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            bb = dummy_draw.textbbox((0, 0), cand, font=font)
            if (bb[2] - bb[0]) <= max_w or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        # Measure total height and max line width
        line_h = int((dummy_draw.textbbox((0, 0), "Ag", font=font)[3] - dummy_draw.textbbox((0, 0), "Ag", font=font)[1]) * 1.32)
        tot_h = line_h * len(lines)
        widest = max((dummy_draw.textbbox((0, 0), ln, font=font)[2] - dummy_draw.textbbox((0, 0), ln, font=font)[0]) for ln in lines) if lines else 0
        return lines, widest, tot_h

    chosen_size = None
    for sz in (44, 40, 36, 32, 28, 24, 20, 18):
        fnt = ImageFont.truetype(font_path, sz)
        ok_all = True
        for txt in all_texts:
            _, widest, tot_h = _wrap_by_pixels(txt, fnt)
            if widest > max_w or tot_h > max_h:
                ok_all = False
                break
        if ok_all:
            chosen_size = sz
            break
    assert chosen_size is not None, "Even 18pt font could not fit longest control sentence!"

    font = ImageFont.truetype(font_path, chosen_size)
    line_h = int((dummy_draw.textbbox((0, 0), "Ag", font=font)[3] - dummy_draw.textbbox((0, 0), "Ag", font=font)[1]) * 1.32)

    cards_meta = []
    for it in control_items:
        vid = it["videoID"]
        qid = it["qid"]
        for k in ("T", "F", "N"):
            txt = it[f"text_{k}"].strip()
            # Anonymous filename hash so T/F/N never appears in file path seen by any processor/log!
            anon_id = sha256_str(f"RA1/card/{qid}/{k}")[:16]
            out_p = out_dir / f"card_{anon_id}.jpg"
            lines, widest, tot_h = _wrap_by_pixels(txt, font)
            clipped = (widest > max_w) or (tot_h > max_h)
            assert not clipped, f"Card clipped for {qid}/{k}"
            if not out_p.is_file():
                img = Image.new("RGB", (canvas_w, canvas_h), color=(255, 255, 255))
                draw = ImageDraw.Draw(img)
                y0 = (canvas_h - tot_h) // 2
                for li, ln in enumerate(lines):
                    draw.text((margin_x, y0 + li * line_h), ln, fill=(0, 0, 0), font=font)
                img.save(out_p, quality=95)
            cards_meta.append({
                "qid": qid,
                "videoID": vid,
                "variant": k,
                "anon_filename": out_p.name,
                "n_lines": len(lines),
                "max_line_px": widest,
                "total_h_px": tot_h,
                "clipped": clipped,
                "sha256": sha256_file(out_p),
            })

    return {
        "canvas": [canvas_w, canvas_h],
        "margins": [margin_x, margin_y],
        "font_path": font_path,
        "uniform_font_size": chosen_size,
        "longest_text_chars": max(len(t) for t in all_texts),
        "n_cards": len(cards_meta),
        "any_clipped": any(c["clipped"] for c in cards_meta),
        "cards": cards_meta,
    }


def compute_input_sha256(
    model: str,
    backbone_id: str,
    processor_sig: str,
    question: str,
    remapped_options: Sequence[str],
    segs_ordered: Sequence[Dict],
    file_hash_cache: Dict[str, str],
) -> str:
    """Compute exact 64-hex input fingerprint covering model, processor, question, options, and ordered visible media/text.

    Strictly EXCLUDES job_id, rep, timing, stage, refs, or T/F metadata!
    """
    items_sig = []
    for s in segs_ordered:
        mod = s["modality"]
        ci = s["content_item"]
        if mod == "text":
            items_sig.append({"mod": "text", "text": str(ci.get("text", ""))})
        else:
            p = (ci.get("video_url") or {}).get("url") or (ci.get("image_url") or {}).get("url") or ci.get("image") or ci.get("video") or ""
            p_str = str(p)
            if p_str not in file_hash_cache:
                file_hash_cache[p_str] = sha256_file(Path(p_str))
            items_sig.append({"mod": mod, "media_sha256": file_hash_cache[p_str]})

    payload = {
        "model": model,
        "backbone_id": backbone_id,
        "processor_sig": processor_sig,
        "question": question,
        "options": list(remapped_options),
        "items": items_sig,
    }
    return sha256_str(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
