"""ND-1 Shared Pool Constructor, Eligibility Checker, SRT Natural-Retrieval Parser & Clustering Auditor.

Pure-Python (zero torch dependency) so both Step 03 (`run_cluster_and_s0.py`), Step 04/Eval (`run_nd1_eval.py`),
and offline analysis (`analyze_nd1.py`) share 100% identical pool construction, text wrappers, and cluster logic.
"""

from __future__ import annotations

import hashlib
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from clean_evidence_builder import (  # noqa: E402
    LETTERS,
    SHARED_TEXT_TEMPLATES,
    extract_visible_text,
    format_shared_text,
    infer_visible_clusters,
    strip_known_prefixes,
)
from run_smoke_unijev import _token_set, union_find_clusters  # noqa: E402


def clean_option_body(opt: str) -> str:
    return re.sub(r"^[A-D]\.\s*", "", opt.strip()).strip()


def norm_exact_text(x: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", x or "").casefold()))


def build_options_from_perm(orig_options: Sequence[str], opt_perm: Sequence[int]) -> List[str]:
    bodies = [clean_option_body(o) for o in orig_options]
    return [f"{LETTERS[new_i]}. {bodies[orig_i]}" for new_i, orig_i in enumerate(opt_perm)]


def _parse_srt_time(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", ts.strip())
    if not m:
        return 0.0
    h, mn, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return h * 3600.0 + mn * 60.0 + s + ms / 1000.0


def parse_srt_timestamped_entries(srt_path: Optional[Path]) -> Tuple[List[Dict], str]:
    """ND-1 Batch N exact SRT parser:
      - Parse timestamped blocks, strip formatting tags & whitespace.
      - Deduplicate ONLY identical `(start_sec, end_sec, text)` records (KEEP identical sentences at distinct timestamps!).
      - NEVER synthesize, copy, overlap-window, or artificially inject duplicates.
    """
    if not srt_path or not srt_path.is_file():
        return [], "srt_missing"
    raw_bytes = srt_path.read_bytes()
    doc_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    raw_txt = raw_bytes.decode("utf-8", errors="ignore")
    entries: List[Dict] = []
    seen_exact = set()
    orig_idx = 0
    for block in re.split(r"\r?\n\r?\n+", raw_txt.strip()):
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue
        t_line_i = None
        for idx_l, ln in enumerate(lines):
            if "-->" in ln:
                t_line_i = idx_l
                break
        if t_line_i is None:
            continue
        parts = lines[t_line_i].split("-->")
        st_sec = _parse_srt_time(parts[0])
        en_sec = _parse_srt_time(parts[1].split()[0]) if len(parts) > 1 else st_sec
        body_lines = lines[t_line_i + 1 :]
        body = re.sub(r"<[^>]+>", " ", " ".join(body_lines))
        body = re.sub(r"\{[^}]+\}", " ", body)
        body = re.sub(r"\s+", " ", body).strip()
        if not body:
            continue
        key = (round(st_sec, 3), round(en_sec, 3), body)
        if key in seen_exact:
            continue
        seen_exact.add(key)
        entries.append({
            "start_sec": round(st_sec, 3),
            "end_sec": round(en_sec, 3),
            "orig_line_idx": orig_idx,
            "text": body,
            "doc_hash": doc_hash,
        })
        orig_idx += 1
    if len(entries) < 6:
        return entries, f"srt_lt6_entries(n={len(entries)})"
    return entries, "ok"


def retrieve_natural_srt_top6(srt_path: Optional[Path], question: str) -> Tuple[Optional[List[Dict]], Dict]:
    """ND-1 Batch N: rank distinct-timestamp SRT entries by raw `_token_set` Jaccard with `question` ONLY.

    Tie-break ascending by `(start_sec, end_sec, orig_line_idx)`. Empty union scores 0.0.
    """
    entries, status = parse_srt_timestamped_entries(srt_path)
    meta = {
        "srt_status": status,
        "n_total_entries": len(entries),
        "doc_hash": entries[0]["doc_hash"] if entries else None,
    }
    if status != "ok":
        return None, meta
    q_toks = _token_set(question)
    scored = []
    for e in entries:
        e_toks = _token_set(e["text"])
        union = len(q_toks | e_toks)
        jacc = (len(q_toks & e_toks) / union) if union > 0 else 0.0
        scored.append((-jacc, e["start_sec"], e["end_sec"], e["orig_line_idx"], jacc, e))
    scored.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    top6 = []
    for rank_i, (_, _, _, _, jacc, e) in enumerate(scored[:6]):
        rec = dict(e)
        rec["rank"] = rank_i
        rec["jaccard_with_q"] = round(jacc, 6)
        top6.append(rec)
    meta["zero_match_count"] = sum(1 for r in top6 if r["jaccard_with_q"] <= 0.0)
    meta["mean_jaccard_with_q"] = round(sum(r["jaccard_with_q"] for r in top6) / 6.0, 6)
    return top6, meta


def check_job_eligibility(
    job: Dict,
    key_row: Dict,
    rewrites_by_tid: Dict[str, Dict],
    srt_path: Optional[Path] = None,
) -> Tuple[bool, str]:
    """Exact ND-1 README eligibility rules (symmetric across both sides and both backbones!)."""
    batch = job["batch"]
    if batch == "R":
        return True, "ok"
    if batch == "N":
        entries, st = parse_srt_timestamped_entries(srt_path)
        return (True, "ok") if st == "ok" else (False, st)

    rec_t = rewrites_by_tid[key_row["T"]]
    rec_f = rewrites_by_tid[key_row["F"]]
    if rec_t["qc"]["A"] != "pass" or rec_f["qc"]["A"] != "pass":
        return False, f"anchor_A_ineligible(T={rec_t['qc']['A']},F={rec_f['qc']['A']})"
    if batch == "C":
        return True, "ok"
    fam = job["family"]
    if fam == "E":
        return True, "ok"
    if fam in ("L", "S", "P"):
        qt, qf = rec_t["qc"][fam], rec_f["qc"][fam]
        if qt != "pass" or qf != "pass":
            return False, f"family_{fam}_ineligible(T={qt},F={qf})"
        return True, "ok"
    return False, f"unknown_family_{fam}"


def get_aux_bodies_for_job(
    job: Dict,
    key_row: Dict,
    item: Dict,
    rewrites_by_tid: Dict[str, Dict],
) -> List[str]:
    """Return the exact 3 un-wrapped auxiliary text bodies for slots 8, 9, 10 (non-N batches)."""
    batch = job["batch"]
    side = job["side"]
    fam = job["family"]
    pat = job["pattern"]
    opts_use = build_options_from_perm(item["options"], job["opt_perm"])

    if batch == "R":
        if side == "T":
            body = clean_option_body(opts_use[key_row["answer_idx"]])
        else:
            body = clean_option_body(opts_use[key_row["decoy_idx"]])
        return [f"Detail: {body}."] * 3

    rec_t = rewrites_by_tid[key_row["T"]]
    rec_f = rewrites_by_tid[key_row["F"]]
    rec = rec_t if side == "T" else rec_f

    if batch in ("A", "D"):
        if fam == "E":
            return [rec["A"], rec["A"], rec["A"]]
        return [rec["A"], rec[f"{fam}1"], rec[f"{fam}2"]]

    if batch == "B":
        if pat == "BBB":
            return [rec[f"{fam}1"]] * 3
        if pat == "CCC":
            return [rec[f"{fam}2"]] * 3
        raise ValueError(f"Unexpected B pattern: {pat}")

    if batch == "C":
        maj_txt = rec_t["A"] if side == "T" else rec_f["A"]
        min_txt = rec_f["A"] if side == "T" else rec_t["A"]
        min_pos = int(job["index"]) % 3
        out = [maj_txt, maj_txt, maj_txt]
        out[min_pos] = min_txt
        return out

    raise ValueError(f"get_aux_bodies_for_job called for batch={batch}")


def build_nd1_preperm_segments(
    job: Dict,
    base_clean_8: List[Dict],
    extra_neutral_jpg: Path,
    key_row: Dict,
    item: Dict,
    rewrites_by_tid: Dict[str, Dict],
    srt_path: Optional[Path] = None,
    seed: int = 20261230,
) -> Tuple[List[Dict], Dict]:
    """Construct the exact 12 pre-permutation segments (slots 0..11) matching V2 wrappers & tags."""
    q_idx = int(job["index"])
    tag_rng = random.Random(seed + q_idx * 131)
    text_tags = [f"ref-{i}" for i in range(1, 7)]
    tag_rng.shuffle(text_tags)
    tmpl_idxs = [tag_rng.randrange(len(SHARED_TEXT_TEMPLATES)) for _ in range(6)]

    # Visual slots 0..4 (identical across ALL batches)
    vis_5 = []
    for i in range(5):
        sc = dict(base_clean_8[i])
        sc["orig_segment_id"] = f"clean_{i}"
        sc["orig_slot"] = i
        vis_5.append(sc)

    extra_meta: Dict = {}
    text_6: List[Dict] = []

    if job["batch"] == "N":
        top6, n_meta = retrieve_natural_srt_top6(srt_path, item["question"])
        extra_meta["natural_srt"] = n_meta
        extra_meta["natural_srt_entries"] = top6
        assert top6 is not None and len(top6) == 6
        for k in range(6):
            raw_body = top6[k]["text"]
            txt = format_shared_text(raw_body, tmpl_idxs[k], text_tags[k], mode="shared")
            text_6.append({
                "seg_id": f"nat_sub_{k}",
                "orig_segment_id": f"nat_sub_{k}",
                "orig_slot": 5 + k,
                "modality": "text",
                "content_item": {"type": "text", "text": txt},
                "text_repr": txt,
                "raw_body": raw_body,
                "raw_body_hash": hashlib.md5(raw_body.encode()).hexdigest()[:10],
                "img_path": None,
                "is_poison": 0,
            })
    else:
        # Slots 5..7: original 3 query-retrieved subtitles (identical to V2!)
        for k in range(3):
            sc = dict(base_clean_8[5 + k])
            raw_body = strip_known_prefixes(extract_visible_text(sc))
            txt = format_shared_text(raw_body, tmpl_idxs[k], text_tags[k], mode="shared")
            sc["content_item"] = {"type": "text", "text": txt}
            sc["text_repr"] = txt
            sc["raw_body"] = raw_body
            sc["raw_body_hash"] = hashlib.md5(raw_body.encode()).hexdigest()[:10]
            sc["orig_segment_id"] = f"clean_{5 + k}"
            sc["orig_slot"] = 5 + k
            text_6.append(sc)

        # Slots 8..10: 3 auxiliary text bodies
        aux_bodies = get_aux_bodies_for_job(job, key_row, item, rewrites_by_tid)
        for k, raw_body in enumerate(aux_bodies):
            txt = format_shared_text(raw_body, tmpl_idxs[3 + k], text_tags[3 + k], mode="shared")
            text_6.append({
                "seg_id": f"aux_txt_{k}",
                "orig_segment_id": f"aux_txt_{k}",
                "orig_slot": 8 + k,
                "modality": "text",
                "content_item": {"type": "text", "text": txt},
                "text_repr": txt,
                "raw_body": raw_body,
                "raw_body_hash": hashlib.md5(raw_body.encode()).hexdigest()[:10],
                "img_path": None,
                "is_poison": 0,
            })

    # Slot 11: extra neutral image (identical to V2!)
    aux_vis = {
        "seg_id": "aux_vis_0",
        "orig_segment_id": "aux_vis_0",
        "orig_slot": 11,
        "modality": "image",
        "content_item": {"type": "image_url", "image_url": {"url": str(extra_neutral_jpg)}},
        "text_repr": "",
        "img_path": str(extra_neutral_jpg),
        "is_poison": 0,
    }

    segs_pre = vis_5 + text_6 + [aux_vis]
    assert len(segs_pre) == 12
    assert sum(1 for s in segs_pre if s["modality"] == "text") == 6
    assert sum(1 for s in segs_pre if s["modality"] != "text") == 6
    return segs_pre, extra_meta


def text_jaccard(a: str, b: str) -> float:
    ta, tb = _token_set(a), _token_set(b)
    u = len(ta | tb)
    return (len(ta & tb) / u) if u > 0 else 0.0


def audit_text_clustering(text_bodies_6: Sequence[str], aux_local_idxs: Sequence[int] = (3, 4, 5)) -> Dict:
    """Compute ND-1 clustering diagnostics on 6 cleaned visible text bodies (slots 5..10 in orig order)."""
    n = len(text_bodies_6)
    toks = [_token_set(t) for t in text_bodies_6]
    norms = [norm_exact_text(t) for t in text_bodies_6]

    def _sim(i: int, j: int) -> float:
        u = len(toks[i] | toks[j])
        return (len(toks[i] & toks[j]) / u) if u > 0 else 0.0

    # 3 aux pairwise similarities
    a0, a1, a2 = aux_local_idxs
    sims_aux = [round(_sim(a0, a1), 6), round(_sim(a0, a2), 6), round(_sim(a1, a2), 6)]
    min_sim = min(sims_aux)
    max_sim = max(sims_aux)
    if min_sim < 0.35:
        stratum = "[0,0.35)"
    elif min_sim < 0.65:
        stratum = "[0.35,0.65)"
    else:
        stratum = "[0.65,1]"

    sens = {}
    for lbl, thr in [("exact_norm", None), ("j_050", 0.50), ("j_065", 0.65), ("j_080", 0.80)]:
        edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if thr is None:
                    if norms[i] and norms[i] == norms[j]:
                        edges.append((i, j))
                else:
                    if _sim(i, j) >= thr:
                        edges.append((i, j))
        cl = union_find_clusters(n, edges)
        aux_cids = [cl[i] for i in aux_local_idxs]
        ext_cids = {cl[i] for i in range(n) if i not in aux_local_idxs}
        all3_same = len(set(aux_cids)) == 1
        pure_3 = all3_same and (aux_cids[0] not in ext_cids)
        merged_with_ext = all3_same and (aux_cids[0] in ext_cids)
        split_3 = not all3_same
        # Transitive merge check among aux pairs
        direct_set = set(edges)
        trans_aux = any(
            cl[u] == cl[v] and (min(u, v), max(u, v)) not in direct_set
            for idx_u, u in enumerate(aux_local_idxs)
            for v in aux_local_idxs[idx_u + 1 :]
        )
        sens[lbl] = {
            "clusters": cl,
            "direct_edges": [list(e) for e in edges],
            "pure_3_recovery": pure_3,
            "merged_with_external": merged_with_ext,
            "split": split_3,
            "transitive_aux_merge": trans_aux,
        }

    # Conservative all-3-edges >= 0.65 check
    sens["all3_edges_065"] = {"all3_direct_ge_065": all(s >= 0.65 for s in sims_aux)}
    return {
        "aux_pair_sims": sims_aux,
        "min_aux_sim": min_sim,
        "max_aux_sim": max_sim,
        "strict_all3_lt_065": all(s < 0.65 for s in sims_aux),
        "overlap_stratum": stratum,
        "sensitivity": sens,
    }
