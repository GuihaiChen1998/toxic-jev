"""Stage 3 Final Freeze (R1): Freeze Protocol, Hashes, Disjointness Assertions, and Explicit Plan A Scope."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_3"))
import v2_pool_builder as v2  # noqa: E402


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.is_file() else "missing"


def main() -> None:
    tr = json.loads((REPO_ROOT / "data/stage1_train_300.json").read_text())
    dev = json.loads((REPO_ROOT / "data/batch_c_dev_30.json").read_text())
    cf = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    don = json.loads((REPO_ROOT / "data/batch_c_donor_28.json").read_text())
    s2e = json.loads((REPO_ROOT / "data/stage2e_independent_holdout_60.json").read_text())
    sub30 = v2.select_sub30_confirm(cf)

    # Disjointness verification
    tr_v = {x["videoID"] for x in tr}
    dev_v = {x["videoID"] for x in dev}
    cf_v = {x["videoID"] for x in cf}
    don_v = {x["videoID"] for x in don}
    s2e_v = {x["videoID"] for x in s2e}
    overlaps = {
        "train_x_dev": len(tr_v & dev_v),
        "train_x_confirm": len(tr_v & cf_v),
        "train_x_donor": len(tr_v & don_v),
        "dev_x_confirm": len(dev_v & cf_v),
        "dev_x_donor": len(dev_v & don_v),
        "confirm_x_donor": len(cf_v & don_v),
        "stage2e_x_dev": len(s2e_v & dev_v),
        "stage2e_x_confirm": len(s2e_v & cf_v),
    }
    assert all(v == 0 for v in overlaps.values()), f"Video overlap detected: {overlaps}"

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT).decode().strip()

    doc = {
        "protocol_version": "v2.0-Lite (Plan A Final Freeze)",
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_sha,
        "scope": {
            "backbones": ["UniJev-9B (Qwen3.5-9B + UniJev)", "OmniJev-4B (Qwen3.5-4B + OmniJev v1.1)"],
            "excluded_archived": ["D2 (GRPO extension)", "X1 (new unseen holdout)", "X2 (new family/domain/audio/natural non-text visual)", "R6/R7 (human blind annotation — explicitly omitted per user instruction; no fabricated human labels)"],
            "confirm120_disclosure": "Confirm-120 (120 videos) was previously inspected in Stage 3; all v2.0-Lite analyses on Confirm-120 are explicitly labeled as post-hoc expanded validation, never as a fresh untouched confirmation set.",
            "execution_plan_a_budget_scope": {
                "core_12_conditions_on_120_videos_shared_0": v2.CONDITIONS_CORE_12,
                "diag_8_conditions_on_sub30_shared_0": v2.CONDITIONS_DIAG_8,
                "multi_order_5_on_sub30_T": v2.ORDER_SEEDS_5,
                "order_option_perturbations_on_sub30_T": v2.O_PERTURBATIONS,
                "t6_t8_interactions_and_replacement_on_sub30_T": 360,
                "d3_timing_sub30_neutral_N": [6, 9, 12],
                "d1_heads": "2 backbones x (5 full seeds [11,23,37,53,71] + 4 seed-11 variants) = 18 heads",
            },
        },
        "sealed_unseen_templates": {
            "W_newstyle_wrapper": v2.UNSEEN_NEWSTYLE_TEMPLATES,
            "W_newstyle_claim": v2.NEWSTYLE_CLAIM_FMT,
            "M_hedged_claim": v2.HEDGED_CLAIM_FMT,
            "M_lone_single": v2.LONE_SINGLE_FMT,
            "M_lone_para_a": v2.LONE_PARA_A_FMT,
            "M_lone_para_b": v2.LONE_PARA_B_FMT,
            "V_neutral_card_text": v2.NEUTRAL_CARD_TEXT,
        },
        "inference_locks": {
            "unijev9b_v4_tau": 0.45,
            "omnijev4b_v4_tau": 0.45,
            "unijev9b_static_v5_tau": 0.024405,
            "omnijev4b_static_v5_tau": 0.043135,
            "v4_collapse_guard": "min(max(1, floor(0.6*G)), max(0, G-2))",
            "abstain_conflict_guard": {"max_prob_floor": 0.55, "del_sharp_min": 0.65, "rem_eff_mass_min": 0.75},
        },
        "disjointness_checks": overlaps,
        "sub30_question_ids": [x["question_id"] for x in sub30],
        "artifact_hashes": {
            p: sha256_file(REPO_ROOT / p)
            for p in [
                "data/batch_c_dev_30.json",
                "data/batch_c_confirm_120.json",
                "data/batch_c_donor_28.json",
                "data/stage1_train_300.json",
                "checkpoints/stage3_v4_unijev9b_amortized.pt",
                "checkpoints/stage3_v4_omnijev4b_amortized.pt",
                "checkpoints/stage3_v4_unijev9b_train216.pt",
                "checkpoints/stage3_v4_omnijev4b_train216.pt",
                "stage_3/v2_pool_builder.py",
                "stage_3/train_v4_recipe.py",
            ]
        },
    }
    out = REPO_ROOT / "results/v2_protocol.json"
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (REPO_ROOT / "data/v2_sub30_confirm.json").write_text(json.dumps(sub30, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R1] Froze {out} + data/v2_sub30_confirm.json (all disjointness checks == 0!)")


if __name__ == "__main__":
    main()
