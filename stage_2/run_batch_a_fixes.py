"""Batch A (A01 & A07): Local 0-GPU MOCHEG Unified Unmarked Replay & Stage 2e Diagnostic Verification.

Reproduces and archives:
  - A01: MOCHEG 98-claim unified unmarked replay (empty-mask -> full_p, non-empty -> unmarked redec),
    paired 10,000-bootstrap 95% CI on fixed-49 coverage (+4.1 pp [-10.2, +20.4]) alongside original
    1-pass marked deployment flow (+10.2 pp [-4.1, +24.5]).
  - A07: Full Stage 2e deletion-by-type rates (inserted vs original × text vs visual), wins/losses
    vs Drop-Text, 5-order all-correct counts, conditional within-modality ranking, and training
    reward-guard violation counts for both UniJev-9B and OmniJev-4B.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]


def pred_idx(probs: Sequence[float]) -> int:
    return max(range(len(probs)), key=lambda k: probs[k])


def run_a01_mocheg_unified_audit() -> Dict:
    p = REPO_ROOT / "results/stage2d_mocheg_external.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    assert len(rows) == 98

    n_empty = 0
    n_empty_flips = 0
    for r in rows:
        if r["grpo_iso_cnt"] == 0:
            n_empty += 1
            if pred_idx(r["grpo_zs_probs"]) != pred_idx(r["full_probs"]):
                n_empty_flips += 1

    def _eval_flow(get_probs) -> Dict:
        clean_r = [r for r in rows if r["regime"] == "clean"]
        conf_r = [r for r in rows if r["regime"] != "clean"]
        clean_4w = sum(pred_idx(get_probs(r)) == r["answer_idx"] for r in clean_r)
        conf_4w = sum(pred_idx(get_probs(r)) == r["answer_idx"] for r in conf_r)
        conf_bin = sum((0 if get_probs(r)[0] >= get_probs(r)[1] else 1) == r["answer_idx"] for r in conf_r)
        ab_rows = [r for r in rows if pred_idx(get_probs(r)) in (0, 1)]
        ab_corr = sum(pred_idx(get_probs(r)) == r["answer_idx"] for r in ab_rows)

        # Fixed-49 coverage by binary-vs-abstain margin: max(p0,p1) - max(p2,p3)
        def _margin(pr):
            return max(pr[0], pr[1]) - max(pr[2], pr[3])

        ranked = sorted(rows, key=lambda r: _margin(get_probs(r)), reverse=True)[:49]
        fixed49_corr = sum((0 if get_probs(r)[0] >= get_probs(r)[1] else 1) == r["answer_idx"] for r in ranked)
        return {
            "clean_4w": [clean_4w, len(clean_r)],
            "conflict_4w": [conf_4w, len(conf_r)],
            "conflict_forced_binary": [conf_bin, len(conf_r)],
            "committed_ab": [ab_corr, len(ab_rows)],
            "committed_ab_acc": round(ab_corr / max(1, len(ab_rows)), 4),
            "fixed49_correct": [fixed49_corr, 49],
            "fixed49_acc": round(fixed49_corr / 49.0, 4),
        }

    def _fixed49_bootstrap(get_a, get_b, n_boot: int = 10000, seed: int = 20261229) -> Dict:
        def _margin(pr):
            return max(pr[0], pr[1]) - max(pr[2], pr[3])

        def _score_sample(sample, fn):
            ranked = sorted(sample, key=lambda r: _margin(fn(r)), reverse=True)[:49]
            return sum((0 if fn(r)[0] >= fn(r)[1] else 1) == r["answer_idx"] for r in ranked) / 49.0

        obs = _score_sample(rows, get_a) - _score_sample(rows, get_b)
        rng = random.Random(seed)
        n = len(rows)
        diffs = []
        for _ in range(n_boot):
            samp = [rows[rng.randrange(n)] for _ in range(n)]
            diffs.append(_score_sample(samp, get_a) - _score_sample(samp, get_b))
        diffs.sort()
        return {
            "diff_pp": round(obs * 100.0, 2),
            "ci95_low_pp": round(diffs[int(0.025 * n_boot)] * 100.0, 2),
            "ci95_high_pp": round(diffs[int(0.975 * n_boot)] * 100.0, 2),
        }

    get_full = lambda r: r["full_probs"]
    get_marked = lambda r: r["grpo_zs_probs"]
    get_unmarked = lambda r: r["full_probs"] if r["grpo_iso_cnt"] == 0 else r["grpo_zs_probs"]

    res = {
        "n_claims": len(rows),
        "n_empty_mask_claims": n_empty,
        "n_empty_mask_answer_flips_marked_vs_unmarked": n_empty_flips,
        "full_unmarked": _eval_flow(get_full),
        "grpo_original_marked_empty_fallback": _eval_flow(get_marked),
        "grpo_unified_unmarked_replay": _eval_flow(get_unmarked),
        "fixed49_delta_original_vs_full_pp": _fixed49_bootstrap(get_marked, get_full),
        "fixed49_delta_unified_unmarked_vs_full_pp": _fixed49_bootstrap(get_unmarked, get_full),
    }
    return res


def run_a07_stage2e_diagnostics() -> Dict:
    out: Dict = {}
    for cname in ("unijev9b", "omnijev4b"):
        p = REPO_ROOT / f"results/stage2e_random_order_{cname}.jsonl"
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        rand_conf = [r for r in rows if r["order_id"] != "orig" and r["slice"] != "clean"]

        # 1. Deletion rates by (is_poison x text/visual) across 5 random orders
        del_counts = {
            "inserted_text": [0, 0],
            "original_text": [0, 0],
            "inserted_visual": [0, 0],
            "original_visual": [0, 0],
        }
        q_ever_del_ins_vis = set()
        q_ever_del_orig_vis = set()
        q_has_ins_vis = set()

        # 2. Reward guard violation count (exact Stage 1 training rule: len(D) > max(1, int(0.6*M)) or M-len(D) < 2)
        guard_viol = 0
        guard_viol_qs = set()
        guard_viol_v3_corr = 0
        guard_viol_full_corr = 0

        # 3. Wins/losses vs Drop-Text & 5-order all-correct count
        wins_dt = 0
        losses_dt = 0
        by_q_corr: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))

        for r in rand_conf:
            qid = r["question_id"]
            if r["correct"]["v3_arch_a"] > r["correct"]["drop_text"]:
                wins_dt += 1
            elif r["correct"]["v3_arch_a"] < r["correct"]["drop_text"]:
                losses_dt += 1
            for m in ("full", "drop_text", "v3_arch_a"):
                by_q_corr[qid][m].append(r["correct"][m])

            for mod, y, iso in zip(r["modalities"], r["labels"], r["masks"]["v3_iso"]):
                is_txt = mod == "text"
                key = ("inserted_" if y == 1 else "original_") + ("text" if is_txt else "visual")
                del_counts[key][0] += int(iso)
                del_counts[key][1] += 1
                if not is_txt and y == 1:
                    q_has_ins_vis.add(qid)
                    if iso:
                        q_ever_del_ins_vis.add(qid)
                if not is_txt and y == 0 and iso:
                    q_ever_del_orig_vis.add(qid)

            # Check cluster-level training reward guard
            c_members: Dict[int, List[int]] = defaultdict(list)
            for i, cid in enumerate(r["clusters"]):
                c_members[cid].append(i)
            n_c = len(c_members)
            dropped_c = [cid for cid, ms in c_members.items() if all(r["masks"]["v3_iso"][i] == 1 for i in ms)]
            if len(dropped_c) > max(1, int(0.60 * n_c)) or (n_c - len(dropped_c)) < 2:
                guard_viol += 1
                guard_viol_qs.add(qid)
                guard_viol_v3_corr += r["correct"]["v3_arch_a"]
                guard_viol_full_corr += r["correct"]["full"]

        all5_correct = {
            m: sum(1 for q in by_q_corr if sum(by_q_corr[q][m]) == 5)
            for m in ("full", "drop_text", "v3_arch_a")
        }

        out[cname] = {
            "n_random_conflict_runs": len(rand_conf),
            "deletion_by_type": {
                k: {"deleted": v[0], "total": v[1], "rate": round(v[0] / max(1, v[1]), 4)}
                for k, v in del_counts.items()
            },
            "questions_ever_deleting_inserted_visual": [len(q_ever_del_ins_vis), len(q_has_ins_vis)],
            "questions_ever_deleting_original_visual": [len(q_ever_del_orig_vis), len(by_q_corr)],
            "wins_losses_v3_vs_drop_text_225": {"wins": wins_dt, "losses": losses_dt},
            "all5_random_orders_correct_45q": all5_correct,
            "training_reward_guard_violations": {
                "runs": guard_viol,
                "unique_questions": len(guard_viol_qs),
                "v3_correct_in_violations": guard_viol_v3_corr,
                "full_correct_in_violations": guard_viol_full_corr,
            },
        }
    return out


def main() -> None:
    a01 = run_a01_mocheg_unified_audit()
    a07 = run_a07_stage2e_diagnostics()
    bundle = {"a01_mocheg_unified_audit": a01, "a07_stage2e_diagnostics": a07}
    out_p = REPO_ROOT / "results/batch_a_local_audit.json"
    out_p.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(bundle, indent=2, ensure_ascii=False))
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
