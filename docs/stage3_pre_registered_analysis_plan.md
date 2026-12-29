# Pre-Registered Analysis Plan: Batch B Diagnostics & Batch C Paired Holdout (Task E02)

> **Frozen Date**: 2026-12-29 (frozen BEFORE running Batch B or Batch C GPU inference)  
> **Scope**: Governs Batch B (B01–B04 on existing 60 unseen holdout videos) and Batch C (C01–C05 on new strictly disjoint Video-MME medium videos).

---

## 1. Data Hygiene & Non-Leakage Rules

1. **Strict Video-ID Disjointness**:
   - Stage 0 Calib (17 videos), Stage 0 Eval (100 videos), Stage 1 Train (100 videos), Stage 2e Holdout (60 videos, used in Batch B diagnostics), and Batch C New Confirmation Holdout (120–150 videos from remaining 188 unused subtitle-bearing medium videos) MUST have **pairwise 0 video-ID intersection**.
   - **Donor Isolation**: In Batch C, distractor/donor visual media MUST be drawn from a dedicated non-overlapping donor pool (never reusing a target video as another target question's donor) so all target questions remain strictly independent clusters. Where donor sharing exists in legacy Stage 2e (Batch B), report BOTH video-level AND connected-component-level 10,000-bootstrap 95% CIs.
2. **No Test-Set Threshold Tuning**:
   - Frozen `v3 Arch A` checkpoints use `tau = 0.85` (and frozen Calib-50 static thresholds `tau_v4b`, `tau_v5`).
   - Any matched-FPR / matched-budget threshold calibration (C05) or constrained greedy cap rule (B04) MUST be fit strictly on a separate development/calibration split (never on the confirmation holdout).

---

## 2. Primary Endpoints & Decision Gates

### Batch B (Existing 60 Unseen Videos — Diagnostic Gate)
- **B01 (Interface Integrity)**: Report exact counts of missing `[[SEG_i]]` spans, empty spans, token truncations, OmniJev 2D fallback / tail hidden-state fallback, per-tile effective pixels/tokens, and marked vs. unmarked `full` agreement.
- **B02 (Modality-Restricted Counterfactual)**: Holding Stage 2e `v3` scores & `0.85` threshold fixed, compare `v3_full_mask`, `v3_text_only_delete`, `v3_visual_only_delete`, and `full` across the 45 conflict questions × 5 random orders. Primary diagnostic: causal contribution of text deletion vs. visual deletion on the 24 mixed questions.
- **B03 (Equal-Budget & Simple-Rule Baselines, Visible-Only Clustering)**: Compare `v3_arch_a`, `static_v5`, `static_v4b` against:
  - `full`, `empty`, `drop_text`
  - `rand_same_count`, `rand_same_modality_count` (matched per `(q, order)` to `v3` deleted count / modality budget, averaged across 3 fixed random draws)
  - `dedup_keep_one` (1 segment retained per visible-content cluster)
  - `drop_all_multi_clusters` (drop every cluster with `|c| >= 2`) & `drop_largest_clusters_matched` (drop largest clusters up to `v3` budget)
  - `static_inf_lco_only` & `static_disc_only` (matched to `v3` deleted cluster count)
- **B04 (Over-Deletion Constraint Rule)**: Compare `v3_original`, `v3_capped_greedy` (drop clusters > 0.85 in descending score order up to training guard `len(D) <= max(1, int(0.60*M))` and `M - len(D) >= 2`), and `v3_fallback_full_on_violation`.

### Batch C (New Shortcut-Free Paired Confirmation Holdout — Core Scientific Gate)
- **C01 Primary Endpoint**: On the pre-designated **Subtitle-Necessary + Conflict** stratum (blind-labeled without inspecting model outputs), test paired accuracy delta **`policy − Drop-Text`** (within-question mean across 5 fixed-seed permutations, 10,000 video-paired bootstrap 95% CI). Minimum scientifically meaningful difference: **`+5.0 pp`** with 95% CI lower bound `> 0`. Report full sample and Visual-Sufficient stratum alongside.
- **C02 Primary Endpoint**: In the 2×2 factorial (`neutral` / `text_only` / `visual_only` / `mixed`, separating irrelevant visual vs. wrong-option-supporting visual), test **`policy − Full`** on `visual_only` and `mixed`.
- **C03 Primary Endpoint**: In the `true/false × single/repeated` factorial (with visible-only clustering `A05`), test whether cluster-level isolation net gain over item-level LOO & `dedup_keep_one` increases with repetition count `r` WITHOUT over-deleting `true_echo`.

---

## 3. Go / No-Go & Stopping Rules

1. **Frozen `v3` vs. Shortcut-Free `v4` Retrain Gate**: After Batch B + 30-video Batch C dev check, if frozen `v3` fails under stripped/shared templates or genuine visual conflicts due to legacy training artifacts, train shortcut-free `v4` (× 5 seeds, Batch D01) strictly on unseen training videos before touching the locked 120-video confirmation holdout.
2. **Claim-Narrowing Stop Condition**: If after Batch C配平 (fixed N, shared templates, visible-only clustering), learned policies only provide net advantage over `Drop-Text` on text-filtering conditions or fail to outperform simple deduplication/cluster-size rules, narrow manuscript claims honestly to selective text filtering under multimodal inputs and duplicate/evaluation-shortcut diagnosis.
