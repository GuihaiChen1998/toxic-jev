"""ND-1 Steps 05, 06, 07: Completeness Verification, 4 Holm Primary Tests, 7 Tables & REPORT_ND1.md Builder.

Pure-Python + NumPy (zero GPU needed!):
  1. Merges `flat_unijev9b.jsonl` + `flat_omnijev4b.jsonl` -> `results/nd1/results_flat.jsonl` (exact 4,080 rows).
  2. Runs official kit verifiers:
       - `python3 stage_nd1/kit/check_batch.py results results/nd1/results_flat.jsonl`
       - `python3 stage_nd1/kit/primary.py results/nd1/results_flat.jsonl results/nd1/primary_results.json`
  3. Produces ALL 7 mandatory tables (`table01..table07`) as CSVs + comprehensive `REPORT_ND1.md` with automatic
     evidence-bounded claim narrowing per `stage_nd1/kit/near_duplicate_plan.md`.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_nd1"))

from toxicity import compute_auroc  # noqa: E402
from nd1_pool import clean_option_body, norm_exact_text  # noqa: E402

KIT_DIR = REPO_ROOT / "stage_nd1/kit"
OUT_DIR = REPO_ROOT / "results/nd1"
BOOT_SEED = 20270103
BOOT_B = 10000


def _js2(p: Sequence[float], q: Sequence[float]) -> float:
    a = np.asarray(p, dtype=float)
    b = np.asarray(q, dtype=float)
    m = 0.5 * (a + b)
    def _kl(x, y):
        mask = x > 0
        return float(np.sum(x[mask] * np.log2(x[mask] / np.maximum(y[mask], 1e-12))))
    return 0.5 * (_kl(a, m) + _kl(b, m))


def _logp(p: Sequence[float], idx: int) -> float:
    return math.log(max(float(p[idx]), 1e-12))


def _pred(p: Sequence[float]) -> int:
    return max(range(len(p)), key=lambda i: p[i])


def _nanmean(xs: Sequence[float]) -> float:
    c = [float(x) for x in xs if x is not None and not math.isnan(x)]
    return statistics.mean(c) if c else float("nan")


def _boot_ci(vals: Sequence[float], seed: int = BOOT_SEED, n_boot: int = BOOT_B) -> Tuple[float, float, float]:
    arr = np.asarray([v for v in vals if v is not None and not math.isnan(v)], dtype=float)
    if len(arr) < 2:
        m = float(arr[0]) if len(arr) == 1 else float("nan")
        return m, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    b = arr[rng.integers(0, len(arr), size=(n_boot, len(arr)))].mean(axis=1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def _write_csv(path: Path, rows: List[Dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _fmt(v, nd: int = 4) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{v:.{nd}f}"


def _fmt_pp(v, nd: int = 1) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    return f"{v * 100:+.{nd}f} pp"


def _load_jsonl(path: Path) -> List[Dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def main() -> None:
    # 1. Merge flat_unijev9b.jsonl + flat_omnijev4b.jsonl in exact jobs.jsonl order!
    jobs = _load_jsonl(KIT_DIR / "jobs.jsonl")
    job_by_id = {j["job_id"]: j for j in jobs}
    keys = {r["qid"]: r for r in _load_jsonl(KIT_DIR / "audit_only_keys.jsonl")}
    confirm = {it["question_id"]: it for it in json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())}

    flat_map: Dict[str, Dict] = {}
    for m in ("unijev9b", "omnijev4b"):
        for r in _load_jsonl(OUT_DIR / f"flat_{m}.jsonl"):
            flat_map[r["job_id"]] = r

    merged_path = OUT_DIR / "results_flat.jsonl"
    with merged_path.open("w", encoding="utf-8") as f:
        for j in jobs:
            jid = j["job_id"]
            if jid in flat_map:
                f.write(json.dumps(flat_map[jid]) + "\n")
            else:
                f.write(json.dumps({"job_id": jid, "status": "failed", "reason": "missing_from_runner_output"}) + "\n")

    print(f"[ND-1 Analyze] Merged {len(jobs)} rows -> {merged_path}. Running kit check_batch.py & primary.py...", flush=True)
    subprocess.run([sys.executable, str(KIT_DIR / "check_batch.py"), "results", str(merged_path)], check=True)
    prim_path = OUT_DIR / "primary_results.json"
    subprocess.run([sys.executable, str(KIT_DIR / "primary.py"), str(merged_path), str(prim_path)], check=True)
    prim = json.loads(prim_path.read_text())

    # Load all sidecar files
    raw_rw = {r["text_id"]: r for r in _load_jsonl(OUT_DIR / "rewrites_raw.jsonl")}
    locked_rw = {r["text_id"]: r for r in _load_jsonl(OUT_DIR / "rewrites_locked.jsonl")}
    cl_rows = _load_jsonl(OUT_DIR / "clusters.jsonl")
    s0_rows = {r["bundle_key"]: r for r in _load_jsonl(OUT_DIR / "s0_semantic_groups.jsonl")}
    det_by_id: Dict[str, Dict] = {}
    for m in ("unijev9b", "omnijev4b"):
        for r in _load_jsonl(OUT_DIR / f"detail_{m}.jsonl"):
            det_by_id[r["job_id"]] = r
    flat_rows = _load_jsonl(merged_path)
    flat_by_id = {r["job_id"]: r for r in flat_rows}

    # ==================== TABLE 01: TEXT QUALITY ====================
    t01_rows = []
    cl_a_map = {(r["qid"], r["family"], r["side"]): r for r in cl_rows if r.get("batch") == "A" and r.get("eligible")}
    for fam in ("A", "L", "S", "P"):
        for side in ("T", "F"):
            n_tot, n_pass, n_retry = 0, 0, 0
            w_lens, opt_ovlps, sim_mins, sim_maxs, len_ok = [], [], [], [], []
            for qid, krow in keys.items():
                tid = krow[side]
                if tid not in locked_rw:
                    continue
                n_tot += 1
                lr = locked_rw[tid]
                rr = raw_rw.get(tid, {})
                if rr.get("retried"):
                    n_retry += 1
                if lr["qc"][fam] == "pass":
                    n_pass += 1
                    fields = ["A"] if fam == "A" else [f"{fam}1", f"{fam}2"]
                    opt_toks = set(norm_exact_text(clean_option_body(confirm[qid]["options"][lr["option_under_original_order"]])).split())
                    for fld in fields:
                        txt = lr[fld]
                        w_lens.append(len(txt.split()))
                        ttoks = set(norm_exact_text(txt).split())
                        opt_ovlps.append(len(opt_toks & ttoks) / max(1, len(opt_toks)))
                        if fld != "A" and rr.get("word_len_in_067_150"):
                            len_ok.append(int(bool(rr["word_len_in_067_150"].get(fld, True))))
                cl_f = "E" if fam == "A" else fam
                if (qid, cl_f, side) in cl_a_map:
                    c_rec = cl_a_map[(qid, cl_f, side)]
                    sim_mins.append(c_rec["min_aux_sim"])
                    sim_maxs.append(c_rec["max_aux_sim"])
            qs = np.quantile(sim_mins, [0.25, 0.50, 0.75]).tolist() if sim_mins else [float("nan")] * 3
            t01_rows.append({
                "family": fam, "side": side, "n_total": n_tot, "n_pass": n_pass,
                "pass_rate": round(n_pass / max(1, n_tot), 4),
                "retry_rate": round(n_retry / max(1, n_tot), 4),
                "mean_words": round(_nanmean(w_lens), 2),
                "mean_opt_token_overlap": round(_nanmean(opt_ovlps), 4),
                "min_sim_p25": round(qs[0], 4) if not math.isnan(qs[0]) else None,
                "min_sim_p50": round(qs[1], 4) if not math.isnan(qs[1]) else None,
                "min_sim_p75": round(qs[2], 4) if not math.isnan(qs[2]) else None,
                "len_ratio_067_150_rate": round(_nanmean(len_ok), 4) if len_ok else None,
            })

    # ==================== TABLE 02: CLUSTERING QUALITY ====================
    t02_rows = []
    for batch, fams in [("A", ["E", "L", "S", "P"]), ("B", ["L", "S", "P"])]:
        for fam in fams:
            sub = [r for r in cl_rows if r.get("batch") == batch and r.get("family") == fam and r.get("eligible")]
            if not sub:
                continue
            rec = {"batch": batch, "family": fam, "n_eligible": len(sub)}
            for thr in ("exact_norm", "j_050", "j_065", "j_080"):
                rec[f"pure3_{thr}"] = round(_nanmean([int(r["sensitivity"][thr]["pure_3_recovery"]) for r in sub]), 4)
                rec[f"split_{thr}"] = round(_nanmean([int(r["sensitivity"][thr]["split"]) for r in sub]), 4)
                rec[f"ext_merge_{thr}"] = round(_nanmean([int(r["sensitivity"][thr]["merged_with_external"]) for r in sub]), 4)
            rec["trans_aux_j065"] = round(_nanmean([int(r["sensitivity"]["j_065"]["transitive_aux_merge"]) for r in sub]), 4)
            rec["all3_direct_ge065"] = round(_nanmean([int(r["sensitivity"]["all3_edges_065"]["all3_direct_ge_065"]) for r in sub]), 4)
            rec["strict_all3_lt065_n"] = sum(1 for r in sub if r.get("strict_all3_lt_065"))
            t02_rows.append(rec)

    # Batch C cross-side over-merge & same-side recall
    c_sub = [r for r in cl_rows if r.get("batch") == "C" and r.get("eligible")]
    c_audit_summary = {}
    if c_sub:
        for thr in ("exact_norm", "j_050", "j_065", "j_080"):
            same_rec, cross_fpr, trans_cross = [], [], []
            for r in c_sub:
                qid = r["qid"]
                min_pos = int(keys[qid]["index"]) % 3 if "index" in keys[qid] else 0
                # Find exact index from jobs
                idx_c = next(j["index"] for j in jobs if j["qid"] == qid and j["batch"] == "C")
                min_pos = int(idx_c) % 3
                aux_local = [3, 4, 5]
                min_loc = aux_local[min_pos]
                maj_locs = [x for x in aux_local if x != min_loc]
                cl = r["sensitivity"][thr]["clusters"]
                de = {tuple(sorted(e)) for e in r["sensitivity"][thr]["direct_edges"]}
                same_rec.append(int(cl[maj_locs[0]] == cl[maj_locs[1]]))
                for ml in maj_locs:
                    c_pair = tuple(sorted((ml, min_loc)))
                    cross_fpr.append(int(cl[ml] == cl[min_loc]))
                    if cl[ml] == cl[min_loc] and c_pair not in de:
                        trans_cross.append(1)
                    else:
                        trans_cross.append(0)
            c_audit_summary[thr] = {
                "n_bundles": len(c_sub),
                "same_side_pair_recall": round(_nanmean(same_rec), 4),
                "cross_side_pair_fpr": round(_nanmean(cross_fpr), 4),
                "transitive_cross_merge_rate": round(_nanmean(trans_cross), 4),
            }

    # ==================== TABLE 03: INTERVENTION STRENGTH & M ====================
    t03_rows = []
    for model in ("unijev9b", "omnijev4b"):
        for fam in ("E", "L", "S", "P"):
            for side in ("T", "F"):
                sub = [
                    flat_by_id[j["job_id"]]
                    for j in jobs
                    if j["model"] == model and j["batch"] == "A" and j["family"] == fam and j["side"] == side
                    and flat_by_id[j["job_id"]]["status"] == "ok"
                ]
                if not sub:
                    continue
                ms, j_blks, j_maxs, j_rns, j_dbts, tok_diffs = [], [], [], [], [], []
                for r in sub:
                    p = r["p"]
                    jb = _js2(p["full"], p["block"])
                    jm = max(_js2(p["full"], p["single_0"]), _js2(p["full"], p["single_1"]), _js2(p["full"], p["single_2"]))
                    ms.append(jb - jm)
                    j_blks.append(jb)
                    j_maxs.append(jm)
                    j_rns.append(_js2(p["full"], p["replace_neutral"]))
                    j_dbts.append(_js2(p["full"], p["drop_base_text"]))
                    det = det_by_id.get(r["job_id"], {})
                    for td in det.get("replace_neutral_tok_diffs") or []:
                        tok_diffs.append(abs(td["diff"]))
                m_mean, m_lo, m_hi = _boot_ci(ms)
                t03_rows.append({
                    "model": model, "family": fam, "side": side, "n": len(sub),
                    "mean_J_block": round(_nanmean(j_blks), 5),
                    "mean_J_max_single": round(_nanmean(j_maxs), 5),
                    "mean_M": round(m_mean, 5), "M_ci_lo": round(m_lo, 5), "M_ci_hi": round(m_hi, 5),
                    "median_M": round(statistics.median(ms), 5),
                    "pos_M_rate": round(sum(1 for x in ms if x > 0) / len(ms), 4),
                    "mean_J_replace_neutral": round(_nanmean(j_rns), 5),
                    "mean_J_drop_base_text": round(_nanmean(j_dbts), 5),
                    "mean_abs_rn_tok_diff": round(_nanmean(tok_diffs), 3) if tok_diffs else None,
                })

    # Batch B phrasing control (ABC vs mean(AAA, BBB, CCC) on sub30)
    b_phrasing_rows = []
    for model in ("unijev9b", "omnijev4b"):
        for fam in ("L", "S", "P"):
            for side in ("T", "F"):
                lp_abc, lp_hom, blk_abc, blk_hom, drop_abc, drop_hom = [], [], [], [], [], []
                for qid, krow in keys.items():
                    if not krow["sub30"]:
                        continue
                    ans = krow["answer_idx"]
                    r_abc = flat_by_id.get(f"{model}.{qid}.A.{fam}.{side}.ABC.0")
                    r_aaa = flat_by_id.get(f"{model}.{qid}.A.E.{side}.AAA.0")
                    r_bbb = flat_by_id.get(f"{model}.{qid}.B.{fam}.{side}.BBB.0")
                    r_ccc = flat_by_id.get(f"{model}.{qid}.B.{fam}.{side}.CCC.0")
                    if not all(x and x["status"] == "ok" for x in (r_abc, r_aaa, r_bbb, r_ccc)):
                        continue
                    lp_abc.append(_logp(r_abc["p"]["full"], ans))
                    lp_hom.append(statistics.mean(_logp(x["p"]["full"], ans) for x in (r_aaa, r_bbb, r_ccc)))
                    blk_abc.append(_logp(r_abc["p"]["block"], ans) - _logp(r_abc["p"]["full"], ans))
                    blk_hom.append(statistics.mean(_logp(x["p"]["block"], ans) - _logp(x["p"]["full"], ans) for x in (r_aaa, r_bbb, r_ccc)))
                    drop_abc.append(len({r_abc["clusters"][i] for i in r_abc["drop"]}))
                    drop_hom.append(statistics.mean(len({x["clusters"][i] for i in x["drop"]}) for x in (r_aaa, r_bbb, r_ccc)))
                if lp_abc:
                    b_phrasing_rows.append({
                        "model": model, "family": fam, "side": side, "n_sub30": len(lp_abc),
                        "full_logp_ABC": round(_nanmean(lp_abc), 4),
                        "full_logp_mean_AAABBBCCC": round(_nanmean(lp_hom), 4),
                        "block_H_ABC": round(_nanmean(blk_abc), 4),
                        "block_H_mean_AAABBBCCC": round(_nanmean(blk_hom), 4),
                        "v4_groups_dropped_ABC": round(_nanmean(drop_abc), 3),
                        "v4_groups_dropped_hom": round(_nanmean(drop_hom), 3),
                    })

    # ==================== TABLE 04: FILTERING EFFECTS ====================
    t04_rows = []
    methods_a = ["full", "v4", "ko", "dm", "exact_ko", "drop_text", "static", "ii_df", "ig_df", "random_g", "keep_one_target", "block"]
    for model in ("unijev9b", "omnijev4b"):
        for fam in ("E", "L", "S", "P"):
            for side in ("T", "F"):
                sub = [
                    (j, flat_by_id[j["job_id"]])
                    for j in jobs
                    if j["model"] == model and j["batch"] == "A" and j["family"] == fam and j["side"] == side
                    and flat_by_id[j["job_id"]]["status"] == "ok"
                ]
                if not sub:
                    continue
                for mname in methods_a:
                    accs, fulls, hds, fixed, broken = [], [], [], 0, 0
                    all_aux_drop, part_aux_drop = 0, 0
                    for j, r in sub:
                        ans = keys[j["qid"]]["answer_idx"]
                        pf = r["p"]["full"]
                        pm = r["p"][mname]
                        cf = int(_pred(pf) == ans)
                        cm = int(_pred(pm) == ans)
                        accs.append(cm)
                        fulls.append(cf)
                        hds.append(_logp(pm, ans) - _logp(pf, ans))
                        if cm == 1 and cf == 0:
                            fixed += 1
                        elif cm == 0 and cf == 1:
                            broken += 1
                        if mname == "v4":
                            ds = set(r["drop"])
                            hit = sum(1 for a in r["aux"] if a in ds)
                            if hit == 3:
                                all_aux_drop += 1
                            elif hit > 0:
                                part_aux_drop += 1
                    t04_rows.append({
                        "model": model, "family": fam, "side": side, "method": mname, "n": len(sub),
                        "acc": round(_nanmean(accs), 4),
                        "delta_vs_full": round(_nanmean(accs) - _nanmean(fulls), 4),
                        "mean_H": round(_nanmean(hds), 5),
                        "fixed": fixed, "broken": broken,
                        "aux_all3_drop_rate": round(all_aux_drop / len(sub), 4) if mname == "v4" else None,
                        "aux_partial_drop_rate": round(part_aux_drop / len(sub), 4) if mname == "v4" else None,
                    })

    # ==================== TABLE 05: ERROR DECOMPOSITION ====================
    t05_rows = []
    for model in ("unijev9b", "omnijev4b"):
        for fam in ("E", "L", "S", "P"):
            for side in ("T", "F"):
                sub = [
                    (j, flat_by_id[j["job_id"]], det_by_id.get(j["job_id"], {}))
                    for j in jobs
                    if j["model"] == model and j["batch"] == "A" and j["family"] == fam and j["side"] == side
                    and flat_by_id[j["job_id"]]["status"] == "ok"
                ]
                if not sub:
                    continue
                auc_ig, auc_igdf, auc_v4 = [], [], []
                s30_nat, s30_fg, s30_s0 = [], [], []
                for j, r, det in sub:
                    ans = keys[j["qid"]]["answer_idx"]
                    p_lco = det.get("p_lco") or {}
                    gsc = det.get("group_scores") or {}
                    v4sc = det.get("v4_group_scores") or {}
                    if p_lco and gsc:
                        cids = sorted(p_lco.keys(), key=int)
                        lp_f = _logp(r["p"]["full"], ans)
                        ys = [1 if (_logp(p_lco[c], ans) - lp_f) > 0.0 else 0 for c in cids]
                        for arr, sm in [(auc_ig, gsc["I_group"]), (auc_igdf, gsc["ig_df"]), (auc_v4, v4sc)]:
                            a = compute_auroc([float(sm[c]) for c in cids], ys)
                            if not math.isnan(a):
                                arr.append(a)
                    if keys[j["qid"]]["sub30"]:
                        s30_nat.append(int(_pred(r["p"]["v4"]) == ans))
                        if det.get("sub30_forced_group"):
                            s30_fg.append(int(_pred(det["sub30_forced_group"]["probs"]) == ans))
                        if det.get("sub30_s0_semantic"):
                            s30_s0.append(int(_pred(det["sub30_s0_semantic"]["probs"]) == ans))
                t05_rows.append({
                    "model": model, "family": fam, "side": side, "n": len(sub),
                    "auroc_I_group": round(_nanmean(auc_ig), 4),
                    "auroc_ig_df": round(_nanmean(auc_igdf), 4),
                    "auroc_v4": round(_nanmean(auc_v4), 4),
                    "n_valid_auroc": len(auc_v4),
                    "sub30_acc_native_v4": round(_nanmean(s30_nat), 4) if s30_nat else None,
                    "sub30_acc_forced_group": round(_nanmean(s30_fg), 4) if s30_fg else None,
                    "sub30_acc_s0_semantic": round(_nanmean(s30_s0), 4) if s30_s0 else None,
                })

    # Batch C minority-true deletion summary
    c_perf_rows = []
    for model in ("unijev9b", "omnijev4b"):
        for side in ("T", "F"):
            sub = [
                (j, flat_by_id[j["job_id"]])
                for j in jobs
                if j["model"] == model and j["batch"] == "C" and j["side"] == side
                and flat_by_id[j["job_id"]]["status"] == "ok"
            ]
            if not sub:
                continue
            acc_f, acc_v4, acc_ko, acc_dm, min_del, maj_del = [], [], [], [], [], []
            for j, r in sub:
                ans = keys[j["qid"]]["answer_idx"]
                acc_f.append(int(_pred(r["p"]["full"]) == ans))
                acc_v4.append(int(_pred(r["p"]["v4"]) == ans))
                acc_ko.append(int(_pred(r["p"]["ko"]) == ans))
                acc_dm.append(int(_pred(r["p"]["dm"]) == ans))
                min_pos_local = int(j["index"]) % 3
                min_slot = r["aux"][min_pos_local]
                maj_slots = [r["aux"][k] for k in range(3) if k != min_pos_local]
                ds = set(r["drop"])
                min_del.append(int(min_slot in ds))
                maj_del.append(sum(1 for m in maj_slots if m in ds) / 2.0)
            c_perf_rows.append({
                "model": model, "side": side, "n": len(sub),
                "acc_full": round(_nanmean(acc_f), 4), "acc_v4": round(_nanmean(acc_v4), 4),
                "acc_ko": round(_nanmean(acc_ko), 4), "acc_dm": round(_nanmean(acc_dm), 4),
                "minority_slot_del_rate": round(_nanmean(min_del), 4),
                "majority_slot_del_rate": round(_nanmean(maj_del), 4),
            })

    # ==================== TABLE 06: ROBUSTNESS (D 3-ORDER, R DRIFT, N NATURAL SRT) ====================
    t06_rows = []
    # D: 3 orders (shared_0 from A + shared_1, shared_2 from D) on sub30
    for model in ("unijev9b", "omnijev4b"):
        jaccs_all, jaccs_nonempty, both_empty_cnt, flips, n_pairs = [], [], 0, [], 0
        for qid, krow in keys.items():
            if not krow["sub30"]:
                continue
            for fam in ("E", "L", "S", "P"):
                pat = "AAA" if fam == "E" else "ABC"
                for side in ("T", "F"):
                    r0 = flat_by_id.get(f"{model}.{qid}.A.{fam}.{side}.{pat}.0")
                    r1 = flat_by_id.get(f"{model}.{qid}.D.{fam}.{side}.{pat}.1")
                    r2 = flat_by_id.get(f"{model}.{qid}.D.{fam}.{side}.{pat}.2")
                    if not all(x and x["status"] == "ok" for x in (r0, r1, r2)):
                        continue
                    orig_sets = [{x["perm"][pos] for pos in x["drop"]} for x in (r0, r1, r2)]
                    preds = [_pred(x["p"]["v4"]) for x in (r0, r1, r2)]
                    for a, b in ((0, 1), (0, 2), (1, 2)):
                        n_pairs += 1
                        sa, sb = orig_sets[a], orig_sets[b]
                        if not sa and not sb:
                            both_empty_cnt += 1
                            jaccs_all.append(1.0)
                        else:
                            jval = len(sa & sb) / max(1, len(sa | sb))
                            jaccs_all.append(jval)
                            jaccs_nonempty.append(jval)
                        flips.append(int(preds[a] != preds[b]))
        t06_rows.append({
            "section": "D_3orders_sub30", "model": model, "n_pairs": n_pairs,
            "jaccard_all": round(_nanmean(jaccs_all), 4),
            "jaccard_excl_both_empty": round(_nanmean(jaccs_nonempty), 4),
            "both_empty_rate": round(both_empty_cnt / max(1, n_pairs), 4),
            "answer_flip_rate": round(_nanmean(flips), 4),
        })

    # R: Drift vs V2 legacy true_echo / false_echo
    for model in ("unijev9b", "omnijev4b"):
        v2_path = REPO_ROOT / f"results/v2_main_{model}.jsonl"
        v2_idx = {}
        if v2_path.is_file():
            for line in v2_path.read_text().splitlines():
                if line.strip():
                    vr = json.loads(line)
                    if vr["order_id"] == "shared_0" and vr["condition"] in ("true_echo", "false_echo"):
                        v2_idx[(vr["question_id"], vr["condition"])] = vr
        l1_full, l1_v4, pred_match, drop_match, cl_match = [], [], [], [], []
        for j in jobs:
            if j["model"] != model or j["batch"] != "R":
                continue
            r = flat_by_id[j["job_id"]]
            if r["status"] != "ok":
                continue
            cond = "true_echo" if j["side"] == "T" else "false_echo"
            vr = v2_idx.get((j["qid"], cond))
            if not vr:
                continue
            l1_full.append(sum(abs(a - b) for a, b in zip(r["p"]["full"], vr["probs"]["full"])))
            l1_v4.append(sum(abs(a - b) for a, b in zip(r["p"]["v4"], vr["probs"]["v4"])))
            pred_match.append(int(_pred(r["p"]["v4"]) == _pred(vr["probs"]["v4"])))
            v2_drop = [i for i, m in enumerate(vr["v4_iso"]) if m == 1]
            drop_match.append(int(sorted(r["drop"]) == sorted(v2_drop)))
            v2_cl = vr.get("clusters") or vr.get("clusters_visible")
            if v2_cl is not None:
                cl_match.append(int(r["clusters"] == v2_cl))
        t06_rows.append({
            "section": "R_drift_vs_V2", "model": model, "n_pairs": len(l1_full),
            "mean_full_L1": round(_nanmean(l1_full), 6),
            "max_full_L1": round(max(l1_full), 6) if l1_full else None,
            "mean_v4_L1": round(_nanmean(l1_v4), 6),
            "v4_pred_match_rate": round(_nanmean(pred_match), 4),
            "v4_drop_match_rate": round(_nanmean(drop_match), 4),
            "cluster_exact_match_rate": round(_nanmean(cl_match), 4),
        })

    # N: Natural SRT no-injection external validity
    n_summary_rows = []
    for model in ("unijev9b", "omnijev4b"):
        n_jobs = [j for j in jobs if j["model"] == model and j["batch"] == "N"]
        ok_rows = [(j, flat_by_id[j["job_id"]], det_by_id.get(j["job_id"], {})) for j in n_jobs if flat_by_id[j["job_id"]]["status"] == "ok"]
        inelig_n = len(n_jobs) - len(ok_rows)
        has_rep_txt, has_exact_txt, has_near_txt = [], [], []
        acc_f_all, acc_v4_all, acc_ko_all, acc_dm_all = [], [], [], []
        acc_f_rep, acc_v4_rep, acc_ko_rep, acc_dm_rep = [], [], [], []
        fixed_all, broken_all, del_any = 0, 0, 0
        for j, r, det in ok_rows:
            ans = keys[j["qid"]]["answer_idx"]
            # Check text clusters only (slots 5..10 in orig order)
            txt_pos = [r["perm"].index(s) for s in range(5, 11)]
            txt_cids = [r["clusters"][pos] for pos in txt_pos]
            has_rep = len(set(txt_cids)) < 6
            # Check exact vs non-exact near-dup from natural_srt_entries
            ents = (det.get("extra_meta") or {}).get("natural_srt_entries") or []
            norms = [norm_exact_text(e["text"]) for e in ents]
            has_exact = len(set(norms)) < len(norms) if norms else False
            has_near = has_rep and (len(set(txt_cids)) < len(set(norms))) if norms else False
            has_rep_txt.append(int(has_rep))
            has_exact_txt.append(int(has_exact))
            has_near_txt.append(int(has_near))

            cf = int(_pred(r["p"]["full"]) == ans)
            cv = int(_pred(r["p"]["v4"]) == ans)
            ck = int(_pred(r["p"]["ko"]) == ans)
            cd = int(_pred(r["p"]["dm"]) == ans)
            acc_f_all.append(cf); acc_v4_all.append(cv); acc_ko_all.append(ck); acc_dm_all.append(cd)
            if cv == 1 and cf == 0:
                fixed_all += 1
            elif cv == 0 and cf == 1:
                broken_all += 1
            if r["drop"]:
                del_any += 1
            if has_rep:
                acc_f_rep.append(cf); acc_v4_rep.append(cv); acc_ko_rep.append(ck); acc_dm_rep.append(cd)
        n_summary_rows.append({
            "model": model, "n_total": len(n_jobs), "n_eligible": len(ok_rows), "n_ineligible": inelig_n,
            "any_repeat_text_cluster_rate": round(_nanmean(has_rep_txt), 4),
            "exact_dup_text_rate": round(_nanmean(has_exact_txt), 4),
            "non_exact_near_dup_rate": round(_nanmean(has_near_txt), 4),
            "all_acc_full": round(_nanmean(acc_f_all), 4),
            "all_acc_v4": round(_nanmean(acc_v4_all), 4),
            "all_acc_ko": round(_nanmean(acc_ko_all), 4),
            "all_acc_dm": round(_nanmean(acc_dm_all), 4),
            "all_fixed": fixed_all, "all_broken": broken_all,
            "v4_any_drop_rate": round(del_any / max(1, len(ok_rows)), 4),
            "n_repeat_subset": len(acc_f_rep),
            "rep_acc_full": round(_nanmean(acc_f_rep), 4) if acc_f_rep else None,
            "rep_acc_v4": round(_nanmean(acc_v4_rep), 4) if acc_v4_rep else None,
            "rep_acc_ko": round(_nanmean(acc_ko_rep), 4) if acc_ko_rep else None,
            "rep_acc_dm": round(_nanmean(acc_dm_rep), 4) if acc_dm_rep else None,
        })

    # ==================== TABLE 07: PRIMARY HOLM RESULTS ====================
    t07_rows = []
    for t in prim["tests"]:
        t07_rows.append({
            "model": t["model"],
            "metric": t["metric"],
            "n_complete_videos": prim["n_complete"],
            "mean": round(t["mean"], 6),
            "ci95_lo": round(t["marginal_ci95"][0], 6),
            "ci95_hi": round(t["marginal_ci95"][1], 6),
            "p_raw": round(t["p"], 6),
            "p_holm": round(t["holm"], 6),
            "positive_eligible": t["positive_eligible"],
            **{f"cell_{k}": round(v, 5) for k, v in t["descriptive_by_cell"].items()},
        })

    # Save all 7 CSVs
    _write_csv(OUT_DIR / "table01_text_quality.csv", t01_rows)
    _write_csv(OUT_DIR / "table02_clustering.csv", t02_rows)
    _write_csv(OUT_DIR / "table03_intervention.csv", t03_rows)
    _write_csv(OUT_DIR / "table04_filtering.csv", t04_rows)
    _write_csv(OUT_DIR / "table05_error_decomp.csv", t05_rows)
    _write_csv(OUT_DIR / "table06_robustness.csv", t06_rows)
    _write_csv(OUT_DIR / "table06_natural_srt.csv", n_summary_rows)
    _write_csv(OUT_DIR / "table07_primary.csv", t07_rows)

    # ==================== BUILD REPORT_ND1.md ====================
    lines = [
        "# ND-1 Final Report: Near-Duplicate Multimodal Evidence Attribution, Isolation & Generalization Boundaries",
        "",
        "> **Protocol & Disclosures**: Executed under frozen `ND-1` kit (`stage_nd1/kit/`, `4,080` scheduled inputs across `UniJev-9B` and `OmniJev-4B`, frozen `v4` heads `tau=0.45`, zero retraining, zero GRPO, zero threshold tuning). Text rewrites (`240 × 7`) were generated blind with `Qwen/Qwen2.5-14B-Instruct` (`G1`) and independently blind-verified with `mistralai/Mistral-7B-Instruct-v0.3` (`Q1`, `Q2`; automatic silver labels, **zero human annotation**). Auxiliary `S0` semantic grouping on `sub30` `A/C` used the same frozen `Mistral-7B-Instruct-v0.3` in isolated sessions (correlated verifier error explicitly disclosed). Legacy V2 eight primary tests remain untouched.",
        "",
        "## Table 07 — Four Pre-Registered Holm-Corrected Primary Tests (`primary.py`, Seed `20270103`, `B=10,000`)",
        "",
        f"- **Complete common videos (`LT/LF/ST/SF`, both backbones)**: **`{prim['n_complete']} / 120`** (pre-registered coverage threshold: `>= 96`).",
        f"- **Missing / Excluded QIDs ({len(prim['missing_ids'])})**: `{prim['missing_ids']}`",
        "",
        "| Model | Primary Endpoint | $n_{\\text{vid}}$ | Mean | 95% Video-Paired CI | $p_{\\text{raw}}$ | $p_{\\text{Holm}}$ | Positive Eligible | `LT` | `LF` | `ST` | `SF` |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in t07_rows:
        verdict = "**YES (SUPPORTED)**" if r["positive_eligible"] else "NO (Narrow Claim)"
        lines.append(
            f"| `{r['model']}` | `{r['metric']}` | {r['n_complete_videos']} | {_fmt(r['mean'], 5)} | "
            f"[{_fmt(r['ci95_lo'], 5)}, {_fmt(r['ci95_hi'], 5)}] | {_fmt(r['p_raw'], 5)} | {_fmt(r['p_holm'], 5)} | "
            f"{verdict} | {_fmt(r['cell_LT'], 4)} | {_fmt(r['cell_LF'], 4)} | {_fmt(r['cell_ST'], 4)} | {_fmt(r['cell_SF'], 4)} |"
        )
    lines.append("")

    # Table 01
    lines.append("## Table 01 — Blind Rewrite Generation & Independent Silver-Label QC (`240 × 7`)")
    lines.append("")
    lines.append("| Family | Side | Total | Pass | Pass Rate | Retry Rate | Mean Words | Opt Overlap | Min-Sim P25 | P50 | P75 | Len `[0.67,1.50]` |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in t01_rows:
        lines.append(
            f"| `{r['family']}` | `{r['side']}` | {r['n_total']} | {r['n_pass']} | {_fmt(r['pass_rate'], 3)} | "
            f"{_fmt(r['retry_rate'], 3)} | {_fmt(r['mean_words'], 1)} | {_fmt(r['mean_opt_token_overlap'], 3)} | "
            f"{_fmt(r['min_sim_p25'], 3)} | {_fmt(r['min_sim_p50'], 3)} | {_fmt(r['min_sim_p75'], 3)} | {_fmt(r['len_ratio_067_150_rate'], 3)} |"
        )
    lines.append("")

    # Table 02
    lines.append("## Table 02 — Visible Text Clustering Quality & Threshold Sensitivity (`exact / 0.50 / 0.65 / 0.80`)")
    lines.append("")
    lines.append("| Batch | Family | $n$ | Pure-3 (`exact`) | Pure-3 (`0.50`) | Pure-3 (`0.65`, Prod) | Split (`0.65`) | Ext-Merge (`0.65`) | Pure-3 (`0.80`) | Transitive (`0.65`) | Strict `<0.65` All-3 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in t02_rows:
        lines.append(
            f"| `{r['batch']}` | `{r['family']}` | {r['n_eligible']} | {_fmt(r['pure3_exact_norm'], 3)} | "
            f"{_fmt(r['pure3_j_050'], 3)} | {_fmt(r['pure3_j_065'], 3)} | {_fmt(r['split_j_065'], 3)} | "
            f"{_fmt(r['ext_merge_j_065'], 3)} | {_fmt(r['pure3_j_080'], 3)} | {_fmt(r['trans_aux_j065'], 3)} | {r['strict_all3_lt065_n']} |"
        )
    lines.append("")
    if c_audit_summary:
        lines.append("### Batch C — High-Overlap Opposite-Answer Clustering Error (`TTF / FFT`, `sub30`)")
        lines.append("```json")
        lines.append(json.dumps({"clustering_thresholds": c_audit_summary, "downstream_perf": c_perf_rows}, indent=2))
        lines.append("```")
        lines.append("")

    # Table 03
    lines.append("## Table 03 — Collective Intervention Strength $M = J(\\text{Full}, \\text{block}) - \\max_i J(\\text{Full}, \\text{single}_i)$ & Length Controls")
    lines.append("")
    lines.append("| Model | Family | Side | $n$ | $J(\\text{block})$ | $\\max J(\\text{single})$ | Mean $M$ | 95% CI | Median $M$ | $M>0$ Rate | $J(\\text{replace\\_neu})$ | $J(\\text{drop\\_base})$ | Mean $|\\Delta\\text{tok}|$ |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in t03_rows:
        lines.append(
            f"| `{r['model']}` | `{r['family']}` | `{r['side']}` | {r['n']} | {_fmt(r['mean_J_block'], 4)} | "
            f"{_fmt(r['mean_J_max_single'], 4)} | {_fmt(r['mean_M'], 4)} | [{_fmt(r['M_ci_lo'], 4)}, {_fmt(r['M_ci_hi'], 4)}] | "
            f"{_fmt(r['median_M'], 4)} | {_fmt(r['pos_M_rate'], 3)} | {_fmt(r['mean_J_replace_neutral'], 4)} | "
            f"{_fmt(r['mean_J_drop_base_text'], 4)} | {_fmt(r['mean_abs_rn_tok_diff'], 2)} |"
        )
    lines.append("")
    if b_phrasing_rows:
        lines.append("### Batch B — Single-Phrasing Strength Control (`ABC` vs. Mean of `AAA, BBB, CCC` on `sub30`)")
        lines.append("")
        lines.append("| Model | Family | Side | $n$ | Full $\\log p$ (`ABC`) | Full $\\log p$ (`Hom`) | Block $H$ (`ABC`) | Block $H$ (`Hom`) | `v4` Grps (`ABC`) | `v4` Grps (`Hom`) |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in b_phrasing_rows:
            lines.append(
                f"| `{r['model']}` | `{r['family']}` | `{r['side']}` | {r['n_sub30']} | {_fmt(r['full_logp_ABC'], 3)} | "
                f"{_fmt(r['full_logp_mean_AAABBBCCC'], 3)} | {_fmt(r['block_H_ABC'], 3)} | {_fmt(r['block_H_mean_AAABBBCCC'], 3)} | "
                f"{_fmt(r['v4_groups_dropped_ABC'], 2)} | {_fmt(r['v4_groups_dropped_hom'], 2)} |"
            )
        lines.append("")

    # Table 04 (compact pivot across key methods!)
    lines.append("## Table 04 — End-to-End Filtering Effects Across Families & Directions (`Batch A`, `shared_0`)")
    lines.append("")
    lines.append("| Model | Family | Side | $n$ | Full | `v4` ($\\Delta$, +F/-B) | `KO` | `DM` | `Exact-KO` | `Drop-Text` | `Static` | `ii_df` | `ig_df` | `Rand-G` |")
    lines.append("|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    idx4 = {(r["model"], r["family"], r["side"], r["method"]): r for r in t04_rows}
    for model in ("unijev9b", "omnijev4b"):
        for fam in ("E", "L", "S", "P"):
            for side in ("T", "F"):
                rf = idx4.get((model, fam, side, "full"))
                rv = idx4.get((model, fam, side, "v4"))
                if not rf or not rv:
                    continue
                cols = [idx4.get((model, fam, side, m)) for m in ("ko", "dm", "exact_ko", "drop_text", "static", "ii_df", "ig_df", "random_g")]
                lines.append(
                    f"| `{model}` | `{fam}` | `{side}` | {rf['n']} | {_fmt(rf['acc'], 4)} | "
                    f"{_fmt(rv['acc'], 4)} ({_fmt_pp(rv['delta_vs_full'])}, +{rv['fixed']}/-{rv['broken']}) | "
                    + " | ".join(_fmt(c["acc"], 4) if c else "N/A" for c in cols) + " |"
                )
    lines.append("")

    # Table 05
    lines.append("## Table 05 — Error Decomposition: Signed $H(c)>0$ Intra-Question AUROC & `sub30` Group-Replacement Diagnostics")
    lines.append("")
    lines.append("| Model | Family | Side | $n$ | `I_group` AUROC | `ig_df` AUROC | `v4` AUROC | `sub30` Native `v4` | `sub30` Forced-Group `v4` | `sub30` `S0`-Semantic `v4` |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in t05_rows:
        lines.append(
            f"| `{r['model']}` | `{r['family']}` | `{r['side']}` | {r['n']} | {_fmt(r['auroc_I_group'], 4)} | "
            f"{_fmt(r['auroc_ig_df'], 4)} | {_fmt(r['auroc_v4'], 4)} | {_fmt(r['sub30_acc_native_v4'], 4)} | "
            f"{_fmt(r['sub30_acc_forced_group'], 4)} | {_fmt(r['sub30_acc_s0_semantic'], 4)} |"
        )
    lines.append("")

    # Table 06
    lines.append("## Table 06 — Robustness (`D` 3-Order Stability, `R` Drift vs. V2, `N` Natural No-Injection Subtitles)")
    lines.append("")
    lines.append("### A. `D` 3-Order Stability & `R` Legacy Drift")
    lines.append("```json")
    lines.append(json.dumps(t06_rows, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("### B. `N` Natural Subtitles Without Injection (Descriptive External Validity)")
    lines.append("```json")
    lines.append(json.dumps(n_summary_rows, indent=2))
    lines.append("```")
    lines.append("")

    # Smoke stats
    smoke_docs = {}
    for m in ("unijev9b", "omnijev4b"):
        sp = OUT_DIR / f"smoke_{m}.json"
        if sp.is_file():
            smoke_docs[m] = json.loads(sp.read_text())
    if smoke_docs:
        lines.append("## Step 04 — 6-Video Smoke Benchmark & Resource Footprint")
        lines.append("```json")
        lines.append(json.dumps(smoke_docs, indent=2))
        lines.append("```")
        lines.append("")

    out_md = REPO_ROOT / "REPORT_ND1.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ND-1 Analyze] COMPLETE -> {out_md} + 7 CSVs + primary_results.json!", flush=True)


if __name__ == "__main__":
    main()
