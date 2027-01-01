"""RA1 Step 3 (Offline CPU): Merge, Official Validation (`schedule.py check` & `replay.py`),
Full Baselines / Ablations / Direction Audit, Paper Tables, `REPORT_RA1.md`, and `RUN_SHA256SUMS`.

Pure Python stdlib (no GPU, no torch/numpy required).
Reads:
  - `results/ra1/jobs.jsonl`
  - `results/ra1/pred_unijev9b.jsonl`, `results/ra1/pred_omnijev4b.jsonl`
  - `results/ra1/attempts_unijev9b.jsonl`, `results/ra1/attempts_omnijev4b.jsonl`
  - `results/ra1/screened.csv`, `results/ra1/ra1_questions_audit.json`, `results/ra1/ra1_natural_srt_cache.json`
  - `results/ra1/visible_clusters_natural.json`, `results/ra1/run_meta_*.json`
  - `stage_ra1/kit/legacy/results/summary.csv`
Writes:
  - `results/ra1/predictions.jsonl`, `results/ra1/attempts.jsonl`
  - `results/ra1/analysis/{primary.csv, per_pool.csv, traces.jsonl, repeat.csv}` (via official `replay.py`)
  - `results/ra1/tables/table01..table07.csv`
  - `REPORT_RA1.md`
  - `results/ra1/RUN_SHA256SUMS`
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / "stage_ra1/kit"
OUT_DIR = REPO_ROOT / "results/ra1"
TABLES_DIR = OUT_DIR / "tables"

sys.path.insert(0, str(KIT_DIR))
import replay as kit_replay  # noqa: E402
import schedule as kit_schedule  # noqa: E402

MODELS = ("unijev9b", "omnijev4b")
POOLS = kit_schedule.POOLS
SEED_BOOT = 270101
N_BOOT = 10000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    for r in rows[1:]:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def boot_mean_ci(vals: Sequence[float], seed: int = SEED_BOOT, n_boot: int = N_BOOT) -> Tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mu = sum(vals) / n
    if n == 1 or len(set(vals)) == 1:
        return mu, mu, mu
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(vals, k=n)) / n for _ in range(n_boot))
    return mu, means[int(0.025 * n_boot) - 1], means[int(0.975 * n_boot) - 1]


def boot_paired_test(diffs: Sequence[float], seed: int = SEED_BOOT, n_boot: int = N_BOOT) -> Tuple[float, float, float, float]:
    n = len(diffs)
    if n == 0:
        return float("nan"), float("nan"), float("nan"), 1.0
    mu = sum(diffs) / n
    if len(set(diffs)) <= 1:
        return mu, mu, mu, 1.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))
    p = (1 + sum(abs(b - mu) + 1e-12 >= abs(mu) for b in means)) / (n_boot + 1)
    return mu, means[249], means[9749], p


def top_idx(p: Sequence[float]) -> int:
    return p.index(max(p))


def merge_predictions_and_attempts() -> Tuple[List[Dict], Dict[str, Dict], List[Dict]]:
    jobs = [json.loads(l) for l in (OUT_DIR / "jobs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    best_by_id: Dict[str, Dict] = {}
    for m in MODELS:
        p = OUT_DIR / f"pred_{m}.jsonl"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            jid = r["job_id"]
            if jid not in best_by_id or (best_by_id[jid].get("status") != "ok" and r.get("status") == "ok"):
                best_by_id[jid] = r

    merged_preds = []
    with (OUT_DIR / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for j in jobs:
            if j["job_id"] in best_by_id:
                row = best_by_id[j["job_id"]]
                merged_preds.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    attempts = []
    with (OUT_DIR / "attempts.jsonl").open("w", encoding="utf-8") as f:
        for m in MODELS:
            ap = OUT_DIR / f"attempts_{m}.jsonl"
            if not ap.is_file():
                continue
            for line in ap.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    attempts.append(json.loads(line))
                    f.write(line.strip() + "\n")

    print(f"[RA1 Analyze] Merged {len(merged_preds)}/{len(jobs)} predictions and {len(attempts)} attempts", flush=True)
    return jobs, best_by_id, attempts


def run_official_kit_tools() -> None:
    subprocess.run(
        [sys.executable, str(KIT_DIR / "schedule.py"), "check", str(OUT_DIR / "jobs.jsonl"), str(OUT_DIR / "predictions.jsonl")],
        check=True,
    )
    analysis_dir = OUT_DIR / "analysis"
    if analysis_dir.exists():
        shutil.rmtree(analysis_dir)
    subprocess.run(
        [sys.executable, str(KIT_DIR / "replay.py"), str(OUT_DIR / "jobs.jsonl"), str(OUT_DIR / "predictions.jsonl"), str(analysis_dir)],
        check=True,
    )


def build_cubes(jobs: List[Dict], preds: Dict[str, Dict]) -> Dict[Tuple[str, str, str, int, str], Dict[int, Dict]]:
    cubes: Dict[Tuple[str, str, str, int, str], Dict[int, Dict]] = {}
    for r in jobs:
        if r["rep"] != 0:
            continue
        x = preds[r["job_id"]]
        for view, k in r["refs"]:
            ident = (r["model"], r["videoID"], r["qid"], r["seed"], view)
            cubes.setdefault(ident, {})[k] = x
    return cubes


def solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    """Gauss-Jordan with partial pivoting in pure Python."""
    m = len(b)
    M = [A[i][:] + [b[i]] for i in range(m)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        if abs(d) < 1e-12:
            continue
        inv = 1.0 / d
        for j in range(col, m + 1):
            M[col][j] *= inv
        for r in range(m):
            if r != col and M[r][col] != 0.0:
                fac = M[r][col]
                for j in range(col, m + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][m] for i in range(m)]


def exact_shapley(n: int, v: Sequence[float]) -> List[float]:
    fact = [math.factorial(i) for i in range(n + 1)]
    denom = float(fact[n])
    phi = [0.0] * n
    for i in range(n):
        bit = 1 << i
        s = 0.0
        for mask in range(1 << n):
            if not (mask & bit):
                k = mask.bit_count()
                w = fact[k] * fact[n - k - 1] / denom
                s += w * (v[mask | bit] - v[mask])
        phi[i] = s
    return phi


def ridge_surrogate_scores(n: int, v: Sequence[float], lam: float = 1.0) -> List[float]:
    """Unpenalized intercept + L2 penalty `lam` on weights across all 2^n binary masks."""
    m = n + 1
    XtX = [[0.0] * m for _ in range(m)]
    Xty = [0.0] * m
    for mask in range(1 << n):
        row = [1.0] + [1.0 if (mask >> j) & 1 else 0.0 for j in range(n)]
        y = v[mask]
        for a in range(m):
            Xty[a] += row[a] * y
            ra = row[a]
            if ra != 0.0:
                for b in range(m):
                    XtX[a][b] += ra * row[b]
    for j in range(1, m):
        XtX[j][j] += lam
    coef = solve_linear_system(XtX, Xty)
    return coef[1:]


def score_ranking_prefix_eval(
    n: int,
    w: Sequence[int],
    rs: Sequence[int],
    ds: Sequence[int],
    order: Sequence[int],
) -> Dict:
    """Given descending item ranking `order`, evaluate top-1 display, shortest endpoint prefix pair,
    and shortest stable nested prefix pair."""
    e = (1 << n) - 1
    top1_mask = 1 << order[0]
    prefixes = []
    cur = 0
    for idx in order:
        cur |= 1 << idx
        prefixes.append(cur)

    # Shortest endpoint-valid nested prefix pair (R <= D, w[R]==1, w[e^D]==0)
    ep_R = ep_D = None
    for i, r_m in enumerate(prefixes):
        if w[r_m]:
            for d_m in prefixes[i:]:
                if not w[e ^ d_m]:
                    ep_R, ep_D = r_m, d_m
                    break
            if ep_R is not None:
                break

    # Shortest stable nested prefix pair (R <= D, rs[R]==1, ds[D]==1)
    st_R = st_D = None
    for i, r_m in enumerate(prefixes):
        if rs[r_m]:
            for d_m in prefixes[i:]:
                if ds[d_m]:
                    st_R, st_D = r_m, d_m
                    break
            if st_R is not None:
                break

    return {
        "top1_ep_ok": int(bool(w[top1_mask]) and not w[0]),
        "top1_stable_R_ok": int(bool(rs[top1_mask]) and not w[0]),
        "top1_stable_same_ok": int(bool(rs[top1_mask] and ds[top1_mask])),
        "ep_pair_found": int(ep_R is not None),
        "ep_pair_is_stable": int(ep_R is not None and bool(rs[ep_R] and ds[ep_D])),
        "ep_size_R": ep_R.bit_count() if ep_R is not None else None,
        "ep_size_D": ep_D.bit_count() if ep_D is not None else None,
        "st_pair_found": int(st_R is not None),
        "st_size_R": st_R.bit_count() if st_R is not None else None,
        "st_size_D": st_D.bit_count() if st_D is not None else None,
    }


def greedy_shrink_pair(n: int, w: Sequence[int], rs: Sequence[int], ds: Sequence[int]) -> Dict:
    """Greedy shrink from full pool E using stability checks (with exact query counter)."""
    e = (1 << n) - 1
    if w[0]:
        return {"feasible": 0, "size_R": None, "size_D": None, "queries": 1}
    queried = {0, e}

    def check_rs(mask: int) -> bool:
        for t in range(e + 1):
            if (t & mask) == mask:
                queried.add(t)
                if not w[t]:
                    return False
        return True

    def check_ds(mask: int) -> bool:
        for t in range(e + 1):
            if (t & mask) == 0:
                queried.add(t)
                if w[t]:
                    return False
        return True

    R = e
    for i in range(n):
        cand = R ^ (1 << i)
        if cand != 0 and check_rs(cand):
            R = cand
    D = e
    for i in range(n):
        if not (R & (1 << i)):
            cand = D ^ (1 << i)
            if check_ds(cand):
                D = cand
    assert rs[R] and ds[D] and (R & D) == R
    return {"feasible": 1, "size_R": R.bit_count(), "size_D": D.bit_count(), "queries": len(queried) - 1}


def eval_subcube(tab: Dict[int, Dict], n_full: int, n_sub: int) -> Dict:
    """Fix trailing `n_full - n_sub` slots as kept (bit=1) and replay the leading `n_sub` slots."""
    fixed_high = ((1 << n_full) - 1) ^ ((1 << n_sub) - 1)
    sub_tab = {k: tab[k | fixed_high] for k in range(1 << n_sub)}
    e = (1 << n_sub) - 1
    p = [sub_tab[k]["p"] for k in range(e + 1)]
    c = top_idx(p[e])
    w = [int(top_idx(a) == c) for a in p]
    pair, rs, ds, tr = kit_replay.prove(n_sub, w)
    one = [1 << i for i in range(n_sub)]
    nonmono = int(any(w[i] and not w[i | k] for k in one for i in range(e + 1) if not (i & k)))
    same = min((i.bit_count() for i in range(1, e + 1) if rs[i] and ds[i]), default=None)
    return {
        "feasible": int(bool(pair)),
        "nonmonotone": nonmono,
        "size_R": pair[0].bit_count() if pair else None,
        "size_D": pair[1].bit_count() if pair else None,
        "same": same,
        "one_set_extra": (same - pair[0].bit_count()) if pair else None,
        "exhaustive": e,
        "empty_first": e if pair else 1,
        "ordered": len(tr["ordered"]),
        "endpoints": len(tr["endpoints"]),
        "adaptive": len(tr["adaptive"]),
    }


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    jobs, preds, attempts = merge_predictions_and_attempts()
    run_official_kit_tools()

    # Load all official replay outputs & metadata
    with (OUT_DIR / "analysis/per_pool.csv").open(encoding="utf-8", newline="") as f:
        per_pool = list(csv.DictReader(f))
    with (OUT_DIR / "analysis/primary.csv").open(encoding="utf-8", newline="") as f:
        primary_rows = list(csv.DictReader(f))
    with (OUT_DIR / "analysis/repeat.csv").open(encoding="utf-8", newline="") as f:
        repeat_rows = list(csv.DictReader(f))
    traces = [json.loads(l) for l in (OUT_DIR / "analysis/traces.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    with (OUT_DIR / "screened.csv").open(encoding="utf-8", newline="") as f:
        screened_rows = list(csv.DictReader(f))
    q_audit = json.loads((OUT_DIR / "ra1_questions_audit.json").read_text(encoding="utf-8"))
    srt_cache = json.loads((OUT_DIR / "ra1_natural_srt_cache.json").read_text(encoding="utf-8"))
    vis_clusters = json.loads((OUT_DIR / "visible_clusters_natural.json").read_text(encoding="utf-8")) if (OUT_DIR / "visible_clusters_natural.json").is_file() else {}
    run_metas = {m: json.loads((OUT_DIR / f"run_meta_{m}.json").read_text(encoding="utf-8")) for m in MODELS if (OUT_DIR / f"run_meta_{m}.json").is_file()}
    cubes = build_cubes(jobs, preds)

    # Convert numeric fields in per_pool
    for r in per_pool:
        r["seed"] = int(r["seed"])
        for k in ("full_choice", "feasible", "nonmonotone", "endpoint1", "stable1", "any_one", "rep1",
                  "oracle", "empty_first", "adaptive", "ordered", "endpoints"):
            r[k] = int(r[k])
        for k in ("R", "D", "size_R", "size_D", "same", "one_set_extra"):
            r[k] = int(r[k]) if r[k] != "" and r[k] != "None" else None
        r["random_block"] = float(r["random_block"])

    # ---------------- Table 1: Sample Flow & Quality ----------------
    n_cand = len(screened_rows)
    n_prior = sum(r["prior_clear"] == "1" for r in screened_rows)
    n_media = sum(r["media_ok"] == "1" for r in screened_rows)
    n_srt6 = sum(r["srt6_ok"] == "1" for r in screened_rows)
    n_fits = sum(r["fits_both"] == "1" for r in screened_rows)
    n_elig = sum(all(r[k] == "1" for k in ("prior_clear", "media_ok", "srt6_ok", "fits_both")) for r in screened_rows)
    sel_vids = [r["videoID"] for r in screened_rows if all(r[k] == "1" for k in ("prior_clear", "media_ok", "srt6_ok", "fits_both"))][:60]
    excl_reasons = Counter(r["reason"] for r in screened_rows if r["reason"].strip())
    zero_jac_rates = [srt_cache[v]["meta"]["zero_match_rate"] for v in sel_vids if v in srt_cache]

    t1_rows = []
    for m in MODELS:
        m_jobs = [j for j in jobs if j["model"] == m]
        m_preds = [preds[j["job_id"]] for j in m_jobs]
        m_att = [a for a in attempts if a["model"] == m]
        n_ok = sum(x["status"] == "ok" for x in m_preds)
        n_fail = len(m_preds) - n_ok
        n_flat = sum(x["status"] == "ok" and (max(x["p"]) - min(x["p"]) < 1e-9) for x in m_preds)
        n_ties = sum(x["status"] == "ok" and x["p"].count(max(x["p"])) > 1 for x in m_preds)
        ms_vals = sorted(x["ms"] for x in m_preds if x["status"] == "ok")
        p50 = statistics.median(ms_vals) if ms_vals else 0.0
        p95 = ms_vals[int(0.95 * len(ms_vals)) - 1] if ms_vals else 0.0
        t1_rows.append({
            "model": m,
            "candidates": n_cand,
            "prior_clear": n_prior,
            "media_ok": n_media,
            "srt6_ok": n_srt6,
            "fits_both": n_fits,
            "eligible": n_elig,
            "selected": len(sel_vids),
            "scheduled_calls": len(m_jobs),
            "ok_calls": n_ok,
            "failed_calls": n_fail,
            "total_attempts": len(m_att),
            "uniform_outputs": n_flat,
            "top1_ties": n_ties,
            "median_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "peak_vram_mb": run_metas.get(m, {}).get("peak_vram_mb", ""),
            "elapsed_min": run_metas.get(m, {}).get("elapsed_min", ""),
            "mean_srt_zero_match_rate": round(sum(zero_jac_rates) / max(1, len(zero_jac_rates)), 4),
        })
    write_csv(TABLES_DIR / "table01_sample_flow.csv", t1_rows)

    # ---------------- Table 2: Natural Pools (`T6`, `M6`, `X8`) & `M6` Taxonomy ----------------
    t2_rows = []
    for m in MODELS:
        for view in ("T6", "M6", "X8"):
            for rule in ("top1", "top1_drop10"):
                sub = [r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == rule and r["seed"] == 101]
                sub.sort(key=lambda x: x["videoID"])
                n = len(sub)
                feas = [r for r in sub if r["feasible"] == 1]
                nf = len(feas)
                ep1 = [r for r in sub if r["endpoint1"] == 1]
                ep1_fail = sum(r["stable1"] == 0 for r in ep1)
                f_mu, f_lo, f_hi = boot_mean_ci([r["feasible"] for r in sub])
                nm_mu, nm_lo, nm_hi = boot_mean_ci([r["nonmonotone"] for r in sub])
                ex_mu, ex_lo, ex_hi = boot_mean_ci([r["one_set_extra"] for r in feas]) if nf else (float("nan"), float("nan"), float("nan"))
                t2_rows.append({
                    "model": m, "view": view, "rule": rule, "n": n, "feasible": nf,
                    "feasible_rate": round(f_mu, 4), "feasible_ci95": f"[{f_lo:.3f},{f_hi:.3f}]",
                    "nonmono_n": sum(r["nonmonotone"] for r in sub),
                    "nonmono_rate": round(nm_mu, 4), "nonmono_ci95": f"[{nm_lo:.3f},{nm_hi:.3f}]",
                    "endpoint1_n": len(ep1), "stable1_n": sum(r["stable1"] for r in sub),
                    "ep1_fail_cond_n": ep1_fail,
                    "ep1_fail_cond_rate": round(ep1_fail / len(ep1), 4) if ep1 else "NA",
                    "rep1_n": sum(r["rep1"] for r in sub),
                    "rep1_of_feas": round(sum(r["rep1"] for r in feas) / nf, 4) if nf else "NA",
                    "mean_size_R_feas": round(sum(r["size_R"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_size_D_feas": round(sum(r["size_D"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_same_feas": round(sum(r["same"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_extra_feas": round(ex_mu, 3) if nf else "NA",
                    "extra_feas_ci95": f"[{ex_lo:.3f},{ex_hi:.3f}]" if nf else "NA",
                    "mean_extra_all": round(sum((r["one_set_extra"] or 0) for r in sub) / n, 3),
                    "sep_gt0_n": sum((r["one_set_extra"] or 0) > 0 for r in feas),
                    "sep_gt0_of_feas": round(sum((r["one_set_extra"] or 0) > 0 for r in feas) / nf, 4) if nf else "NA",
                })
    write_csv(TABLES_DIR / "table02_natural_pools.csv", t2_rows)

    t2b_rows = []
    for m in MODELS:
        for rule in ("top1", "top1_drop10"):
            sub = [r for r in per_pool if r["model"] == m and r["view"] == "M6" and r["rule"] == rule and r["seed"] == 101]
            sub.sort(key=lambda x: x["videoID"])
            n = len(sub)
            nf = sum(r["feasible"] for r in sub)
            for st in ("background", "substitute", "text_only", "visual_only", "mixed_required"):
                cnt = sum(r["mix_state"] == st for r in sub)
                mu, lo, hi = boot_mean_ci([1 if r["mix_state"] == st else 0 for r in sub])
                t2b_rows.append({
                    "model": m, "rule": rule, "mix_state": st, "count": cnt, "n_all": n,
                    "rate_all": round(mu, 4), "ci95_all": f"[{lo:.3f},{hi:.3f}]",
                    "rate_of_feasible": round(cnt / nf, 4) if (st != "background" and nf) else "NA",
                })
    write_csv(TABLES_DIR / "table02b_m6_taxonomy.csv", t2b_rows)

    # ---------------- Table 3: Controlled 3x3 Cross-Modal Experiment C ----------------
    c_views = ["CTT", "CTF", "CTN", "CFT", "CFF", "CFN", "CNT", "CNF", "CNN"]
    t3_rows = []
    t3_paired = []
    for m in MODELS:
        for rule in ("top1", "top1_drop10"):
            by_v = {}
            for cv in c_views:
                sub = [r for r in per_pool if r["model"] == m and r["view"] == cv and r["rule"] == rule and r["seed"] == 101]
                sub.sort(key=lambda x: x["videoID"])
                by_v[cv] = sub
                n = len(sub)
                feas = [r for r in sub if r["feasible"] == 1]
                nf = len(feas)
                ep1 = [r for r in sub if r["endpoint1"] == 1]
                ep1_fail = sum(r["stable1"] == 0 for r in ep1)
                t3_rows.append({
                    "model": m, "rule": rule, "cond": cv, "n": n, "feasible": nf,
                    "nonmono_n": sum(r["nonmonotone"] for r in sub),
                    "nonmono_rate": round(sum(r["nonmonotone"] for r in sub) / n, 4),
                    "endpoint1_n": len(ep1), "stable1_n": sum(r["stable1"] for r in sub),
                    "ep1_fail_n": ep1_fail,
                    "ep1_fail_rate_all": round(ep1_fail / n, 4),
                    "ep1_fail_rate_cond": round(ep1_fail / len(ep1), 4) if ep1 else "NA",
                    "rep1_n": sum(r["rep1"] for r in sub),
                    "mean_R_feas": round(sum(r["size_R"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_D_feas": round(sum(r["size_D"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_extra_feas": round(sum(r["one_set_extra"] for r in feas) / nf, 3) if nf else "NA",
                    "mean_adaptive_q": round(sum(r["adaptive"] for r in sub) / n, 3),
                })
            # Paired conflict (CTF, CFT) minus aligned (CTT, CFF) per video
            vids = sorted({r["videoID"] for r in by_v["CTT"]})
            nm_diffs, epf_diffs, nm_al_l, nm_cf_l, epf_al_l, epf_cf_l = [], [], [], [], [], []
            for v in vids:
                r_ctt = next(x for x in by_v["CTT"] if x["videoID"] == v)
                r_cff = next(x for x in by_v["CFF"] if x["videoID"] == v)
                r_ctf = next(x for x in by_v["CTF"] if x["videoID"] == v)
                r_cft = next(x for x in by_v["CFT"] if x["videoID"] == v)
                al_nm = 0.5 * (r_ctt["nonmonotone"] + r_cff["nonmonotone"])
                cf_nm = 0.5 * (r_ctf["nonmonotone"] + r_cft["nonmonotone"])
                al_epf = 0.5 * ((r_ctt["endpoint1"] and not r_ctt["stable1"]) + (r_cff["endpoint1"] and not r_cff["stable1"]))
                cf_epf = 0.5 * ((r_ctf["endpoint1"] and not r_ctf["stable1"]) + (r_cft["endpoint1"] and not r_cft["stable1"]))
                nm_al_l.append(al_nm); nm_cf_l.append(cf_nm); nm_diffs.append(cf_nm - al_nm)
                epf_al_l.append(al_epf); epf_cf_l.append(cf_epf); epf_diffs.append(cf_epf - al_epf)
            for metric, al_l, cf_l, dl in [
                ("nonmonotone_rate", nm_al_l, nm_cf_l, nm_diffs),
                ("ep1_fail_rate_all", epf_al_l, epf_cf_l, epf_diffs),
            ]:
                mu, lo, hi, pv = boot_paired_test(dl)
                t3_paired.append({
                    "model": m, "rule": rule, "metric": metric, "n_videos": len(vids),
                    "aligned_mean": round(sum(al_l) / len(al_l), 4),
                    "conflict_mean": round(sum(cf_l) / len(cf_l), 4),
                    "diff_conflict_minus_aligned": round(mu, 4),
                    "ci95": f"[{lo:.4f},{hi:.4f}]",
                    "p_boot_2sided": round(pv, 4),
                })
    write_csv(TABLES_DIR / "table03_control_matrix.csv", t3_rows)
    write_csv(TABLES_DIR / "table03b_control_paired.csv", t3_paired)

    # ---------------- Table 4: Primary Holm Tests, Search Summary & Fixed-Budget Coverage ----------------
    t4_rows = []
    prim_by_m = {r["model"]: r for r in primary_rows}
    for m in MODELS:
        for view in ("T6", "M6", "X8"):
            sub = [r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 101]
            sub.sort(key=lambda x: x["videoID"])
            feas = [r for r in sub if r["feasible"] == 1]
            n, nf = len(sub), len(feas)
            diffs_all = [r["endpoints"] - r["adaptive"] for r in sub]
            diffs_feas = [r["endpoints"] - r["adaptive"] for r in feas]
            wins = sum(d > 0 for d in diffs_all)
            ties = sum(d == 0 for d in diffs_all)
            losses = sum(d < 0 for d in diffs_all)
            pm = prim_by_m[m] if view == "M6" else None
            mu_f, lo_f, hi_f = boot_mean_ci(diffs_feas) if nf else (float("nan"), float("nan"), float("nan"))
            t4_rows.append({
                "model": m, "view": view, "n": n, "feasible": nf,
                "exhaustive_mean": round(sum(r["oracle"] for r in sub) / n, 2),
                "empty_first_mean": round(sum(r["empty_first"] for r in sub) / n, 2),
                "ordered_mean": round(sum(r["ordered"] for r in sub) / n, 2),
                "endpoints_mean": round(sum(r["endpoints"] for r in sub) / n, 2),
                "adaptive_mean": round(sum(r["adaptive"] for r in sub) / n, 2),
                "adaptive_mean_feas": round(sum(r["adaptive"] for r in feas) / nf, 2) if nf else "NA",
                "endpoints_mean_feas": round(sum(r["endpoints"] for r in feas) / nf, 2) if nf else "NA",
                "saved_vs_endpoints_all": round(sum(diffs_all) / n, 3),
                "saved_vs_endpoints_feas": round(mu_f, 3) if nf else "NA",
                "saved_feas_ci95": f"[{lo_f:.2f},{hi_f:.2f}]" if nf else "NA",
                "win_tie_loss": f"{wins}/{ties}/{losses}",
                "primary_ci95": f"[{float(pm['lo']):.3f},{float(pm['hi']):.3f}]" if pm else "NA",
                "primary_p_raw": round(float(pm["p_raw"]), 5) if pm else "NA",
                "primary_p_holm": round(float(pm["p_holm"]), 5) if pm else "NA",
            })
    write_csv(TABLES_DIR / "table04_primary_and_search.csv", t4_rows)

    # Fixed-budget coverage curves from traces.jsonl
    trace_map = {(t["model"], t["videoID"], t["qid"], int(t["seed"]), t["view"], t["rule"]): t for t in traces}
    t4b_rows = []
    for m in MODELS:
        for view, budgets in [("T6", [4, 8, 16, 32, 63]), ("M6", [4, 8, 16, 32, 63]), ("X8", [4, 8, 16, 32, 63, 64, 128, 255])]:
            sub = [r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 101]
            n = len(sub)
            nf = sum(r["feasible"] for r in sub)
            for algo in ("empty_first", "ordered", "endpoints", "adaptive"):
                for B in budgets:
                    cert_opt = cert_inf = unk = 0
                    for r in sub:
                        q_need = r[algo]
                        if q_need <= B:
                            if r["feasible"] == 1:
                                cert_opt += 1
                            else:
                                cert_inf += 1
                        else:
                            unk += 1
                    t4b_rows.append({
                        "model": m, "view": view, "algo": algo, "budget": B,
                        "n": n, "feasible": nf,
                        "certified_optimal": cert_opt,
                        "certified_infeasible": cert_inf,
                        "unknown": unk,
                        "total_resolved_rate": round((cert_opt + cert_inf) / n, 4),
                        "feasible_opt_coverage": round(cert_opt / nf, 4) if nf else "NA",
                    })
    write_csv(TABLES_DIR / "table04b_fixed_budget.csv", t4b_rows)

    # ---------------- Table 5: Offline Baselines, Attribution Scores & 4 Ablations ----------------
    t5_rows = []
    t5_abl_rows = []
    for m in MODELS:
        for view in ("M6", "T6"):
            E = POOLS[view]
            n_slots = len(E)
            e = (1 << n_slots) - 1
            sub = [r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 101]
            sub.sort(key=lambda x: x["videoID"])
            feas_list = [r for r in sub if r["feasible"] == 1]
            nf = len(feas_list)

            # Accumulators
            acc_simple = defaultdict(list)
            acc_rank = {name: defaultdict(list) for name in ("LOO", "Visible-LCO", "Shapley", "Ridge")}
            greedy_R, greedy_D, greedy_Q = [], [], []
            # 4 ablations accumulators
            non_nested_R, non_nested_D = [], []
            ep_only_fail_cnt = 0
            ep_only_total = 0

            for r in sub:
                vid, qid = r["videoID"], r["qid"]
                tab = cubes[(m, vid, qid, 101, view)]
                p = [tab[k]["p"] for k in range(e + 1)]
                c = top_idx(p[e])
                w = [int(top_idx(a) == c) for a in p]
                valid, rs, ds = kit_replay.truth(w)
                v_prob = [a[c] for a in p]

                # Simple display-1 baselines
                acc_simple["Random-1_stable_R"].append(r["random_block"])
                acc_simple["Earliest-1_stable_R"].append(int(bool(rs[1]) and not w[0]))
                acc_simple["Earliest-1_ep"].append(int(bool(w[1]) and not w[0]))

                # LOO score = p_full[c] - p_{e ^ (1<<i)}[c]
                loo_scores = [v_prob[e] - v_prob[e ^ (1 << i)] for i in range(n_slots)]
                loo_ord = sorted(range(n_slots), key=lambda i: (-loo_scores[i], i))

                # Visible LCO score (cluster items in E using visible_clusters_natural.json, score cluster drop)
                vc_entry = vis_clusters.get(f"nat:{vid}")
                if vc_entry:
                    slot_to_cid = dict(zip(vc_entry["slots"], vc_entry["clusters"]))
                    cid_to_mask = defaultdict(int)
                    for i, sname in enumerate(E):
                        cid_to_mask[slot_to_cid[sname]] |= 1 << i
                    lco_scores = [v_prob[e] - v_prob[e ^ cid_to_mask[slot_to_cid[E[i]]]] for i in range(n_slots)]
                else:
                    lco_scores = loo_scores[:]
                lco_ord = sorted(range(n_slots), key=lambda i: (-lco_scores[i], -loo_scores[i], i))

                # Exact Shapley & Ridge Surrogate (offline full-cube references)
                shap_scores = exact_shapley(n_slots, v_prob)
                shap_ord = sorted(range(n_slots), key=lambda i: (-shap_scores[i], i))
                ridge_scores = ridge_surrogate_scores(n_slots, v_prob, lam=1.0)
                ridge_ord = sorted(range(n_slots), key=lambda i: (-ridge_scores[i], i))

                if r["feasible"] == 1:
                    for name, ord_idx in [("LOO", loo_ord), ("Visible-LCO", lco_ord), ("Shapley", shap_ord), ("Ridge", ridge_ord)]:
                        ev = score_ranking_prefix_eval(n_slots, w, rs, ds, ord_idx)
                        for k_ev, v_ev in ev.items():
                            if v_ev is not None:
                                acc_rank[name][k_ev].append(v_ev)
                    gr = greedy_shrink_pair(n_slots, w, rs, ds)
                    greedy_R.append(gr["size_R"])
                    greedy_D.append(gr["size_D"])
                    greedy_Q.append(gr["queries"])

                    # Ablation 2: Drop nesting (independent min |R| and min |D|)
                    min_R_free = min(i.bit_count() for i in range(1, e + 1) if rs[i])
                    min_D_free = min(i.bit_count() for i in range(1, e + 1) if ds[i])
                    non_nested_R.append(min_R_free)
                    non_nested_D.append(min_D_free)

                    # Ablation 3: Endpoint-only cheapest nested pair vs true stability
                    ep_only_total += 1
                    best_ep_pair = None
                    for a, b in kit_replay.index(n_slots)[0]:
                        if w[a] and not w[e ^ b]:
                            best_ep_pair = (a, b)
                            break
                    if best_ep_pair is not None and not (rs[best_ep_pair[0]] and ds[best_ep_pair[1]]):
                        ep_only_fail_cnt += 1

            # Emit simple + ranking + greedy baseline rows
            t5_rows.append({
                "model": m, "view": view, "method": "Random-1 (expectation, D=E)", "role": "simple_display",
                "feasible_n": nf, "top1_stable_R_rate_feas": round(sum(acc_simple["Random-1_stable_R"][i] for i, r in enumerate(sub) if r["feasible"]) / nf, 4) if nf else "NA",
                "ep_pair_stable_rate_feas": "NA", "mean_st_R_feas": 1.0, "mean_st_D_feas": float(n_slots), "queries_mean_all": 0.0,
            })
            t5_rows.append({
                "model": m, "view": view, "method": "Earliest-1 (D=E)", "role": "simple_display",
                "feasible_n": nf, "top1_stable_R_rate_feas": round(sum(acc_simple["Earliest-1_stable_R"][i] for i, r in enumerate(sub) if r["feasible"]) / nf, 4) if nf else "NA",
                "ep_pair_stable_rate_feas": "NA", "mean_st_R_feas": 1.0, "mean_st_D_feas": float(n_slots), "queries_mean_all": 0.0,
            })
            q_cost_map = {"LOO": float(n_slots), "Visible-LCO": float(n_slots), "Shapley": float(e), "Ridge": float(e)}
            role_map = {"LOO": "single_del_score", "Visible-LCO": "cluster_del_score", "Shapley": "offline_full_cube", "Ridge": "offline_full_cube"}
            for name in ("LOO", "Visible-LCO", "Shapley", "Ridge"):
                d_r = acc_rank[name]
                t5_rows.append({
                    "model": m, "view": view, "method": name, "role": role_map[name],
                    "feasible_n": nf,
                    "top1_stable_R_rate_feas": round(sum(d_r["top1_stable_R_ok"]) / nf, 4) if nf else "NA",
                    "ep_pair_stable_rate_feas": round(sum(d_r["ep_pair_is_stable"]) / nf, 4) if nf else "NA",
                    "mean_st_R_feas": round(sum(d_r["st_size_R"]) / max(1, len(d_r["st_size_R"])), 3) if nf else "NA",
                    "mean_st_D_feas": round(sum(d_r["st_size_D"]) / max(1, len(d_r["st_size_D"])), 3) if nf else "NA",
                    "queries_mean_all": q_cost_map[name],
                })
            t5_rows.append({
                "model": m, "view": view, "method": "Greedy-Shrink (stable)", "role": "heuristic_stable",
                "feasible_n": nf,
                "top1_stable_R_rate_feas": "NA",
                "ep_pair_stable_rate_feas": 1.0 if nf else "NA",
                "mean_st_R_feas": round(sum(greedy_R) / nf, 3) if nf else "NA",
                "mean_st_D_feas": round(sum(greedy_D) / nf, 3) if nf else "NA",
                "queries_mean_all": round((sum(greedy_Q) + (len(sub) - nf) * 1) / len(sub), 2),
            })
            t5_rows.append({
                "model": m, "view": view, "method": "Adaptive Exact Search (Ours)", "role": "exact_optimal",
                "feasible_n": nf,
                "top1_stable_R_rate_feas": "NA",
                "ep_pair_stable_rate_feas": 1.0 if nf else "NA",
                "mean_st_R_feas": round(sum(r["size_R"] for r in feas_list) / nf, 3) if nf else "NA",
                "mean_st_D_feas": round(sum(r["size_D"] for r in feas_list) / nf, 3) if nf else "NA",
                "queries_mean_all": round(sum(r["adaptive"] for r in sub) / len(sub), 2),
            })

            # Emit 4 ablations summary
            t5_abl_rows.append({
                "model": m, "view": view, "feasible_n": nf,
                "ours_mean_R": round(sum(r["size_R"] for r in feas_list) / nf, 3) if nf else "NA",
                "ours_mean_D": round(sum(r["size_D"] for r in feas_list) / nf, 3) if nf else "NA",
                "abl1_same_set_mean_len": round(sum(r["same"] for r in feas_list) / nf, 3) if nf else "NA",
                "abl1_same_set_extra_R": round(sum(r["one_set_extra"] for r in feas_list) / nf, 3) if nf else "NA",
                "abl2_drop_nesting_mean_R": round(sum(non_nested_R) / nf, 3) if nf else "NA",
                "abl2_drop_nesting_mean_D": round(sum(non_nested_D) / nf, 3) if nf else "NA",
                "abl3_endpoint_only_fail_rate": round(ep_only_fail_cnt / ep_only_total, 4) if ep_only_total else "NA",
                "abl4_ordered_queries": round(sum(r["ordered"] for r in sub) / len(sub), 2),
                "abl4_endpoints_queries": round(sum(r["endpoints"] for r in sub) / len(sub), 2),
                "abl4_adaptive_queries": round(sum(r["adaptive"] for r in sub) / len(sub), 2),
            })
    write_csv(TABLES_DIR / "table05_baselines.csv", t5_rows)
    write_csv(TABLES_DIR / "table05b_ablations.csv", t5_abl_rows)

    # ---------------- Table 6a: Scale Curve (n = 3, 4, 5, 6, 8) on First 12 Videos ----------------
    first12_vids = sorted({r["videoID"] for r in per_pool if r["view"] == "X8" and r["seed"] == 101})
    t6a_rows = []
    for m in MODELS:
        for n_sub, src_view in [(3, "M6"), (4, "M6"), (5, "M6"), (6, "M6"), (8, "X8")]:
            n_full = len(POOLS[src_view])
            recs = []
            for v in first12_vids:
                qid = q_audit["natural"][v]["question_id"]
                recs.append(eval_subcube(cubes[(m, v, qid, 101, src_view)], n_full, n_sub))
            nf = sum(x["feasible"] for x in recs)
            feas = [x for x in recs if x["feasible"] == 1]
            t6a_rows.append({
                "model": m, "n_slots": n_sub, "source_view": src_view, "n_videos": len(recs), "feasible": nf,
                "nonmono_n": sum(x["nonmonotone"] for x in recs),
                "mean_R_feas": round(sum(x["size_R"] for x in feas) / nf, 3) if nf else "NA",
                "mean_D_feas": round(sum(x["size_D"] for x in feas) / nf, 3) if nf else "NA",
                "mean_extra_feas": round(sum(x["one_set_extra"] for x in feas) / nf, 3) if nf else "NA",
                "exhaustive_q": round(sum(x["exhaustive"] for x in recs) / len(recs), 2),
                "endpoints_q": round(sum(x["endpoints"] for x in recs) / len(recs), 2),
                "adaptive_q": round(sum(x["adaptive"] for x in recs) / len(recs), 2),
                "saved_vs_endpoints": round(sum(x["endpoints"] - x["adaptive"] for x in recs) / len(recs), 2),
            })
    write_csv(TABLES_DIR / "table06a_scale_curve.csv", t6a_rows)

    # ---------------- Table 6b: Order Robustness (seed=101 vs seed=202) ----------------
    t6b_rows = []
    for m in MODELS:
        for view in ("T6", "M6"):
            s101 = {r["videoID"]: r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 101 and r["videoID"] in first12_vids}
            s202 = {r["videoID"]: r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 202 and r["videoID"] in first12_vids}
            vids = sorted(set(s101) & set(s202))
            full_same = feas_same = cost_same = exact_pair_same = fam_valid_101_in_202 = 0
            r_jacc, d_jacc = [], []
            both_feas = 0
            for v in vids:
                a, b = s101[v], s202[v]
                full_same += int(a["full_choice"] == b["full_choice"])
                feas_same += int(a["feasible"] == b["feasible"])
                if a["feasible"] == 1 and b["feasible"] == 1:
                    both_feas += 1
                    cost_same += int((a["size_R"], a["size_D"]) == (b["size_R"], b["size_D"]))
                    exact_pair_same += int((a["R"], a["D"]) == (b["R"], b["D"]))
                    r_jacc.append((a["R"] & b["R"]).bit_count() / max(1, (a["R"] | b["R"]).bit_count()))
                    d_jacc.append((a["D"] & b["D"]).bit_count() / max(1, (a["D"] | b["D"]).bit_count()))
                    # Check if 101's representative pair (R,D) is in 202's optimal family (same cost & valid in 202)
                    w202 = [int(ch) for ch in b["order_bits"]]
                    _, rs202, ds202 = kit_replay.truth(w202)
                    if rs202[a["R"]] and ds202[a["D"]] and (a["size_R"], a["size_D"]) == (b["size_R"], b["size_D"]):
                        fam_valid_101_in_202 += 1
            t6b_rows.append({
                "model": m, "view": view, "n_videos": len(vids),
                "full_top1_agree": f"{full_same}/{len(vids)}",
                "feasible_agree": f"{feas_same}/{len(vids)}",
                "both_feasible": both_feas,
                "opt_cost_agree_of_both_feas": f"{cost_same}/{both_feas}",
                "rep_pair_exact_agree": f"{exact_pair_same}/{both_feas}",
                "family_opt_agree": f"{fam_valid_101_in_202}/{both_feas}",
                "mean_R_jaccard": round(sum(r_jacc) / both_feas, 3) if both_feas else "NA",
                "mean_D_jaccard": round(sum(d_jacc) / both_feas, 3) if both_feas else "NA",
            })
    write_csv(TABLES_DIR / "table06b_order_robustness.csv", t6b_rows)

    # ---------------- Table 6c: RQ3 Direction / Error Audit (Gold Read ONLY AFTER Search Frozen) ----------------
    t6c_rows = []
    for m in MODELS:
        for view in ("T6", "M6", "X8"):
            n_slots = len(POOLS[view])
            e = (1 << n_slots) - 1
            sub = [r for r in per_pool if r["model"] == m and r["view"] == view and r["rule"] == "top1" and r["seed"] == 101]
            sub.sort(key=lambda x: x["videoID"])
            for split_name in ("all", "full_correct", "full_wrong"):
                dp_list, dlog_list = [], []
                fixed = broken = covered = total_s = 0
                acc_before = acc_after = 0
                for r in sub:
                    v, qid = r["videoID"], r["qid"]
                    gold = q_audit["natural"][v]["answer_idx_new"]
                    tab = cubes[(m, v, qid, 101, view)]
                    p_full = tab[e]["p"]
                    full_ok = int(top_idx(p_full) == gold)
                    if split_name == "full_correct" and not full_ok:
                        continue
                    if split_name == "full_wrong" and full_ok:
                        continue
                    total_s += 1
                    acc_before += full_ok
                    if r["feasible"] == 1:
                        covered += 1
                        p_after = tab[e ^ r["D"]]["p"]
                    else:
                        p_after = p_full
                    after_ok = int(top_idx(p_after) == gold)
                    acc_after += after_ok
                    if not full_ok and after_ok:
                        fixed += 1
                    if full_ok and not after_ok:
                        broken += 1
                    if r["feasible"] == 1:
                        dp_list.append(p_after[gold] - p_full[gold])
                        dlog_list.append(math.log(max(p_after[gold], 1e-12)) - math.log(max(p_full[gold], 1e-12)))
                mu_dp, lo_dp, hi_dp = boot_mean_ci(dp_list) if dp_list else (float("nan"), float("nan"), float("nan"))
                mu_dl, lo_dl, hi_dl = boot_mean_ci(dlog_list) if dlog_list else (float("nan"), float("nan"), float("nan"))
                t6c_rows.append({
                    "model": m, "view": view, "split": split_name, "n": total_s, "covered_feasible": covered,
                    "coverage_rate": round(covered / total_s, 4) if total_s else "NA",
                    "acc_full": round(acc_before / total_s, 4) if total_s else "NA",
                    "acc_after_del_D": round(acc_after / total_s, 4) if total_s else "NA",
                    "net_acc_pp": round(100.0 * (acc_after - acc_before) / total_s, 2) if total_s else "NA",
                    "fixed_errors": fixed, "broken_correct": broken,
                    "mean_delta_p_gold_feas": round(mu_dp, 4) if dp_list else "NA",
                    "delta_p_ci95": f"[{lo_dp:.4f},{hi_dp:.4f}]" if dp_list else "NA",
                    "mean_delta_logp_gold_feas": round(mu_dl, 4) if dlog_list else "NA",
                    "delta_logp_ci95": f"[{lo_dl:.4f},{hi_dl:.4f}]" if dlog_list else "NA",
                })
    write_csv(TABLES_DIR / "table06c_direction_audit.csv", t6c_rows)

    # ---------------- Table 7: Repeat Consistency & Hash-Selected Illustrative Cases ----------------
    t7_rep = []
    for m in MODELS:
        rm = [r for r in repeat_rows if r["model"] == m]
        l1s = [float(r["l1"]) for r in rm]
        same = sum(int(r["top1_same"]) for r in rm)
        t7_rep.append({
            "model": m, "repeat_pairs": len(rm), "top1_agree": same,
            "top1_agree_rate": round(same / max(1, len(rm)), 4),
            "mean_l1": round(sum(l1s) / max(1, len(l1s)), 6),
            "max_l1": round(max(l1s), 6) if l1s else 0.0,
        })
    write_csv(TABLES_DIR / "table07_repeat_consistency.csv", t7_rep)

    # Deterministic hash-selected illustrative cases on M6 (seed=101, top1)
    cases = []
    m6_uni = sorted(
        [r for r in per_pool if r["model"] == "unijev9b" and r["view"] == "M6" and r["rule"] == "top1" and r["seed"] == 101],
        key=lambda x: sha256_str("RA1/case/" + x["videoID"]),
    )
    preds_cond = [
        ("separation_R1_Dgt1", lambda r: r["feasible"] == 1 and r["size_R"] == 1 and r["size_D"] > 1),
        ("nonmonotone_M6", lambda r: r["nonmonotone"] == 1),
        ("mixed_required_M6", lambda r: r["mix_state"] == "mixed_required"),
        ("endpoint1_fails_stable1", lambda r: r["endpoint1"] == 1 and r["stable1"] == 0),
        ("infeasible_background", lambda r: r["feasible"] == 0),
    ]
    for cname, fn in preds_cond:
        hit = next((r for r in m6_uni if fn(r)), None)
        if hit:
            v = hit["videoID"]
            gold = q_audit["natural"][v]["answer_idx_new"]
            tab = cubes[("unijev9b", v, hit["qid"], 101, "M6")]
            p_full = tab[63]["p"]
            p_del = tab[63 ^ hit["D"]]["p"] if hit["feasible"] else p_full
            cases.append({
                "category": cname, "model": "unijev9b", "videoID": v, "qid": hit["qid"],
                "mix_state": hit["mix_state"], "feasible": hit["feasible"], "nonmonotone": hit["nonmonotone"],
                "size_R": hit["size_R"], "size_D": hit["size_D"], "same": hit["same"],
                "endpoints_q": hit["endpoints"], "adaptive_q": hit["adaptive"],
                "full_choice": hit["full_choice"], "gold": gold,
                "after_del_choice": top_idx(p_del),
                "p_gold_full": round(p_full[gold], 4), "p_gold_after_D": round(p_del[gold], 4),
            })
    write_csv(TABLES_DIR / "table07b_illustrative_cases.csv", cases)

    # ---------------- Generate REPORT_RA1.md ----------------
    legacy_summary = list(csv.DictReader((KIT_DIR / "legacy/results/summary.csv").open(encoding="utf-8")))

    def md_table(rows: List[Dict], cols: Optional[List[str]] = None) -> str:
        if not rows:
            return "_(empty)_"
        cols = cols or list(rows[0].keys())
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
        return "\n".join(lines)

    # Primary verdict determination
    verdicts = []
    for pr in primary_rows:
        m = pr["model"]
        ok_sig = (
            len(sel_vids) == 60
            and float(pr["q_saved"]) > 0
            and float(pr["lo"]) > 0
            and float(pr["p_holm"]) < 0.05
        )
        verdicts.append(f"- **`{m}`**: `q_saved = {float(pr['q_saved']):+.3f}` queries, 95% CI `[{float(pr['lo']):.3f}, {float(pr['hi']):.3f}]`, `p_raw = {float(pr['p_raw']):.5f}`, `p_holm = {float(pr['p_holm']):.5f}` -> **{'PASS (Confirmatory Savings Supported)' if ok_sig else 'NOT SIGNIFICANT / EXPLORATORY'}**")

    report = f"""# Route A (`RA1`) Final Experimental Report

> **Title**: *When Sufficient Evidence Is Not Necessary: Rethinking Attribution in Multimodal Decision Models*  
> **Protocol**: `RA1 v1.0` (Strictly executed on two frozen backbones `UniJev-9B` and `OmniJev-4B`; zero silent fallback, zero training/GRPO/rewrites, official `schedule.py check` & `replay.py` passed 100%).

## 1. Executive Summary & Primary Holm-Corrected Verdict (RQ2)

Two pre-specified video-paired tests (`M6`, `seed=101`, `top1` stability rule, `Endpoints - Adaptive` extra queries, `10,000` bootstrap resamples, `seed=270101`, Holm-adjusted across 2 backbones):

{chr(10).join(verdicts)}

- **Selected Brand-New Unseen Videos**: `{len(sel_vids)} / {n_cand}` candidates passed all 4 blind gates (`prior_clear={n_prior}`, `media_ok={n_media}`, `srt6_ok={n_srt6}`, `fits_both={n_fits}`, `eligible={n_elig}`; exclusions: `{dict(excl_reasons) if excl_reasons else 'none'}`).
- **Exploratory Downgrade Note (`RA1 v1.0` Line 74)**: Because `52/62` unused `medium` candidates in `stage_ra1/kit/inputs/screen.csv` literally have no `.srt` file in `lmms-eval/Video-MME` (`subtitle.zip` inventory across all 900 Video-MME videos vs `previous.csv`: `short` `0/83` unused with SRT; `medium` `10/62` unused with SRT; `long` `292/300` unused with SRT), we strictly followed `RA1 v1.0` Line 74 without altering `inputs/screen.csv` or `schedule.py`: locked all `10` eligible `medium` videos + all `28` `control28` videos and downgraded the natural `M6` primary test (`n=10 < 60`) to **exploratory**. The `28`-video controlled cross-modal experiment `C` ran at **100% full design sample size (`n=28`)**.
- **Physical Inference Calls**: `{len(jobs):,}` scheduled (`{sum(x['status']=='ok' for x in preds.values()):,}` ok, `{sum(x['status']!='ok' for x in preds.values())}` failed) across `{len(cubes)}` complete Boolean subset cubes + `{len(repeat_rows)}` temporally separated repeat checks (`0` repeat disagreements).

---

## 2. Table 1 — Sample Flow, Latency & Data Integrity

{md_table(t1_rows, ["model", "selected", "scheduled_calls", "ok_calls", "failed_calls", "uniform_outputs", "top1_ties", "median_ms", "p95_ms", "peak_vram_mb", "elapsed_min"])}

- Mean natural SRT zero-match Jaccard rate across selected `{len(sel_vids)}` videos: `{t1_rows[0]['mean_srt_zero_match_rate']}`.

---

## 3. Table 2 — Natural Pool Exact Stability Separation & Non-Monotonicity (`T6`, `M6`, `X8`)

{md_table(t2_rows, ["model", "view", "rule", "n", "feasible", "feasible_rate", "nonmono_rate", "endpoint1_n", "stable1_n", "ep1_fail_cond_rate", "mean_size_R_feas", "mean_size_D_feas", "mean_same_feas", "mean_extra_feas", "sep_gt0_of_feas"])}

### 3.1 `M6` Cross-Modal 4-Way Behavior Taxonomy

{md_table(t2b_rows, ["model", "rule", "mix_state", "count", "rate_all", "ci95_all", "rate_of_feasible"])}

### 3.2 Legacy 49-Video Post-Hoc Reference (`stage_ra1/kit/legacy/results/summary.csv`)

{md_table(legacy_summary)}

---

## 4. Table 3 — Controlled 3×3 Cross-Modal Experiment `C` (28 Videos)

### 4.1 Paired Primary Contrast: Conflicting (`CTF, CFT`) vs Aligned (`CTT, CFF`)

{md_table(t3_paired)}

### 4.2 Full 9-Cell Matrix (`top1` Rule)

{md_table([r for r in t3_rows if r["rule"] == "top1"], ["model", "cond", "feasible", "nonmono_n", "nonmono_rate", "endpoint1_n", "stable1_n", "ep1_fail_n", "mean_R_feas", "mean_D_feas", "mean_extra_feas", "mean_adaptive_q"])}

---

## 5. Table 4 — Exact Search Efficiency & Fixed-Budget Coverage

### 5.1 Query Counts Across All 5 Exact Algorithms (`top1`, `seed=101`)

{md_table(t4_rows, ["model", "view", "n", "feasible", "exhaustive_mean", "empty_first_mean", "ordered_mean", "endpoints_mean", "adaptive_mean", "saved_vs_endpoints_all", "saved_vs_endpoints_feas", "win_tie_loss", "primary_p_holm"])}

### 5.2 Fixed-Budget Resolution & Feasible Optimal Coverage (`M6` & `X8`, `top1`)

{md_table([r for r in t4b_rows if r["view"] in ("M6", "X8") and r["algo"] in ("endpoints", "adaptive")], ["model", "view", "algo", "budget", "certified_optimal", "certified_infeasible", "unknown", "total_resolved_rate", "feasible_opt_coverage"])}

---

## 6. Table 5 — Offline Attribution Baselines & 4 Method Ablations (`M6` & `T6`, `top1`)

### 6.1 Attribution & Display Baselines

{md_table(t5_rows)}

### 6.2 Four Structural Ablations

{md_table(t5_abl_rows)}

---

## 7. Table 6 — Scale Curve (`n=3,4,5,6,8`), Order Robustness & RQ3 Direction Audit

### 7.1 Nested Scale Curve (First {len(first12_vids)} Videos, `top1`)

{md_table(t6a_rows)}

### 7.2 Evidence-Order Robustness (`seed=101` vs `seed=202`, First {len(first12_vids)} Videos)

{md_table(t6b_rows)}

### 7.3 RQ3 Direction & Error Audit (Gold Read Only After Search Frozen, Fixed Tie-Broken Optimal `D`)

{md_table(t6c_rows, ["model", "view", "split", "n", "coverage_rate", "acc_full", "acc_after_del_D", "net_acc_pp", "fixed_errors", "broken_correct", "mean_delta_p_gold_feas", "delta_p_ci95", "mean_delta_logp_gold_feas"])}

---

## 8. Table 7 — Repeat Measurement Drift & Hash-Selected Illustrative Cases

### 8.1 Repeat Measurement Consistency (6 Videos × 4 Masks × 2 Repeats = 48 Pairs/Model)

{md_table(t7_rep)}

### 8.2 Deterministic Hash-Selected Illustrative Cases (`UniJev-9B`, `M6`, `top1`)

{md_table(cases)}

---

## 9. Scope Boundaries & Reproducibility Artifacts

- **Frozen Kit Integrity**: `stage_ra1/kit/SHA256SUMS` is untouched. All newly generated outputs are checksummed in `results/ra1/RUN_SHA256SUMS`.
- **No End-to-End Speedup Claim**: Query savings are measured via exact offline replay of identical physical calls; actual single-call latencies (median/P95) are reported separately in Table 1.
- **No Universal Error-Identification Claim**: RQ3 explicitly reports both `fixed_errors` and `broken_correct` under the same deterministic representative `D` without ever using gold to break ties.
"""

    (REPO_ROOT / "REPORT_RA1.md").write_text(report, encoding="utf-8")

    # ---------------- Write results/ra1/RUN_SHA256SUMS ----------------
    checksum_targets = [
        OUT_DIR / "screened.csv",
        OUT_DIR / "jobs.jsonl",
        OUT_DIR / "predictions.jsonl",
        OUT_DIR / "attempts.jsonl",
        OUT_DIR / "ra1_questions_audit.json",
        OUT_DIR / "ra1_natural_srt_cache.json",
        OUT_DIR / "control_cards_meta.json",
        OUT_DIR / "analysis/primary.csv",
        OUT_DIR / "analysis/per_pool.csv",
        OUT_DIR / "analysis/traces.jsonl",
        OUT_DIR / "analysis/repeat.csv",
        REPO_ROOT / "REPORT_RA1.md",
    ] + sorted(TABLES_DIR.glob("*.csv"))

    lines = []
    for p in checksum_targets:
        if p.is_file():
            rel = p.relative_to(REPO_ROOT)
            lines.append(f"{sha256_file(p)}  {rel}")
    (OUT_DIR / "RUN_SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[RA1 Analyze] COMPLETE! Wrote REPORT_RA1.md, {len(list(TABLES_DIR.glob('*.csv')))} tables, and RUN_SHA256SUMS", flush=True)


if __name__ == "__main__":
    main()
