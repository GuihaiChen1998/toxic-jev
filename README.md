---
tags:
  - multimodal
  - decision-model
  - jev
  - evidence-isolation
  - research
---

# Trimodal Jev Toxicity Isolation (`UUUooUUU/trimodal-jev-toxicity-isolation`)

Research artifact, code, checkpoints, datasets, paper source, and experimental results repository for **Lineage-Aware Relational Toxicity Isolation for Multimodal Decision Models (Jev)**.

---

## 🎯 Latest (Route A / `RA1`): When Sufficient Evidence Is Not Necessary — Exact Subset Attribution & Adaptive Search

> **Complete Route A (`RA1`) Report (14 Tables + Official `replay.py` Primary Tests + RQ3 Direction Audit)**: [**`REPORT_RA1.md`**](./REPORT_RA1.md)  
> *(Frozen `RA1 v1.0` kit `stage_ra1/kit/` — `SHA256SUMS` untouched and verified 100% OK. Pure frozen unmarked inference across `UniJev-9B` & `OmniJev-4B`, zero silent fallback, zero training/GRPO/rewrites. Verified by untouched `schedule.py check` & `replay.py`: `10,496 / 10,496 ok`, `0` missing, `0` failed, `0` uniform, `0/96` repeat disagreements.)*

- **Key RA1 Artifacts (`results/ra1/`)**:
  - Blind screening, locked manifest & audit keys: `screened.csv`, `jobs.jsonl`, `ra1_questions_audit.json`, `ra1_natural_srt_cache.json`, `ra1_video_chunk_map.json`, `control_cards_meta.json`
  - Complete predictions, attempts & checksums: `predictions.jsonl` (`10,496` rows), `attempts.jsonl`, `visible_clusters_natural.json`, `run_meta_*.json`, `RUN_SHA256SUMS`
  - Official `replay.py` outputs (`results/ra1/analysis/`): `primary.csv`, `per_pool.csv`, `traces.jsonl`, `repeat.csv`
  - All 14 paper CSV tables (`results/ra1/tables/`): `table01_sample_flow.csv` through `table07b_illustrative_cases.csv`
- **Headline RA1 Findings**:
  - **Blind Screening & Video-MME Subtitle Inventory (`RA1 v1.0` Line 74)**: All `62/62` unseen `medium` candidates in `inputs/screen.csv` passed `prior_clear` and `media_ok`, but `52/62` have no `.srt` file in `lmms-eval/Video-MME` `subtitle.zip` (across all 900 Video-MME videos vs `previous.csv`: `short 0/83`, `medium 10/62`, `long 292/300` unused with SRT). Strictly following `RA1 v1.0` Line 74 without modifying `screen.csv` or `schedule.py`, all `10` eligible `medium` videos + all `28` `control28` videos were locked (`10,496` calls, `604` complete Boolean cubes), downgrading the natural `M6` primary Holm test (`n=10 < 60`) to **exploratory** (`UniJev-9B`: `q_saved = -0.400`, `p_holm = 0.6255`; `OmniJev-4B`: `q_saved = +6.000`, `p_holm = 0.2190`). At larger `X8` (`n=8`, `255` oracle masks), `Adaptive` saves `+8.2` (`+20.5` feasible) on `UniJev-9B` and `+41.0` (`+82.0` feasible; `5/5` certified optimal at budget 128 vs `0/5` for `Endpoints`) on `OmniJev-4B`.
  - **Full-Sample Controlled 3×3 Cross-Modal Experiment `C` (`n=28` paired videos)**: Conflicting text-vs-card claims (`CTF, CFT`) drastically increase **non-monotonicity** vs aligned (`CTT, CFF`) on BOTH backbones (`UniJev-9B`: `1.8% → 64.3%`, **`+62.5 pp`**, `p=0.0001`; `OmniJev-4B`: `5.4% → 62.5%`, **`+57.1 pp`**, `p=0.0001`) and **single-item endpoint failure** (`UniJev-9B`: **`+41.1 pp`**, `p=0.0001`; `OmniJev-4B`: **`+30.4 pp`**, `p=0.0001`), while aligned `CTT`/`CFF` confirm clear display-vs-deletion separation (`|R| ≈ 1.0–1.1` vs `|D| ≈ 2.5–3.0`).
  - **Exact Repeat Stability & RQ3 Direction Audit**: `96/96` temporally separated repeats achieve **`100%` top-1 agreement (`max L1 = 0.000000`)**. Reading gold only after search freeze confirms that structural deletion both fixes errors and breaks correct Full answers (e.g., `M6`: `UniJev-9B` `1 fixed / 1 broken`, `OmniJev-4B` `2 fixed / 1 broken`).

---

## 🧪 Prior (ND-1 Final Supplement): Near-Duplicate Evidence Attribution, Isolation & Generalization Boundaries

> **Complete ND-1 Report (7 Tables + 4 Holm Primary Tests + Natural SRT Audit)**: [**`REPORT_ND1.md`**](./REPORT_ND1.md)  
> *(Frozen `ND-1` kit `stage_nd1/kit/`, `4,080` scheduled inputs across `UniJev-9B` & `OmniJev-4B`, frozen `v4` heads `tau=0.45`, zero retraining, zero GRPO, zero human annotation. Verified by official kit `check_batch.py results` and `primary.py`: `2,888 ok`, `1,192 ineligible`, `0 failed`.)*

- **Key ND-1 Artifacts (`results/nd1/`)**:
  - Locked protocol & blind silver-label rewrites: `protocol_nd1.json`, `rewrites_raw.jsonl`, `qc_log.jsonl`, `rewrites_locked.jsonl` (`Qwen2.5-14B-Instruct` generator + `Mistral-7B-Instruct-v0.3` independent blind `Q1/Q2` verifier)
  - Clustering audit & `S0` semantic grouping (`sub30` A/C): `clusters.jsonl`, `s0_semantic_groups.jsonl`, `s0_meta.json`
  - Complete predictions & sidecar probes (`4,080` rows): `results_flat.jsonl`, `flat_*.jsonl`, `detail_*.jsonl`, `smoke_*.json`
  - Primary Holm tests & 7 mandatory tables: `primary_results.json`, `table01_text_quality.csv` through `table07_primary.csv`, `table06_natural_srt.csv`
- **Headline ND-1 Findings**:
  - **Collective Masking Generalizes Across All Near-Duplicate Families (`E / L / S / P`)**: Removing all 3 passages shifts decisions far more than the strongest single removal (`M > 0` on `91.4%–100.0%` of questions across both backbones and directions; primary common-set `n=49`: `UniJev-9B` `M = +0.3243 [0.2790, 0.3718]`, `p_Holm = 0.0004`; `OmniJev-4B` `M = +0.3827 [0.3273, 0.4363]`, `p_Holm = 0.0004`; note `positive_eligible = false` solely due to strict silver-label coverage `49 < 96`). Near-equal-length neutral replacement (`<1.2` mean token diff) reproduces the full shift.
  - **Lexical Clustering Boundary (`Jaccard ≥ 0.65`) & Opposite-Answer Over-Merge (`Batch C`)**: Production `Jaccard ≥ 0.65` recovers `100%` of `E`, `37.1%` of `S`, `12.3%` of `L`, and `3.6%` of `P` (proving it is lexical/syntactic rather than general semantic clustering), and incurs a `35.7%` cross-side false-merge rate on `TTF/FFT`.
  - **Amortized `v4` vs. Exact/Keep-One Dedup (`Table 04` & `Primary Test 2`)**: On `UniJev-9B` false near-duplicates where `Exact-KO` fails completely, `v4` still recovers `+21.1 pp` (`L`), `+31.4 pp` (`S`), and `+17.1 pp` (`P`) from hidden states—yet symmetrically loses `-10.0 to -27.9 pp` on true near-duplicates, leaving equal-weight `log_v4 - log_KO` non-significant (`UniJev +0.141`, `p_Holm = 0.178`; `OmniJev -0.093`, `p_Holm = 0.796`).
  - **Natural No-Injection Subtitles (`Batch N`, `120/120` eligible)**: Pure query-Jaccard timestamped SRT retrieval exhibits `6.67%` (`8/120`) natural repeat text clusters (`5.0%` exact, `2.5%` non-exact near-duplicate), with neutral overall accuracy change (`UniJev 53.3% → 53.3%`, `+4/-4`; `OmniJev 46.7% → 45.8%`, `+5/-6`).

---

## 🏁 Prior (v2.0-Lite Final Freeze): Stage 3 Final Freeze v2.0-Lite (Plan A)

> **Start here for the complete Final Freeze v2.0-Lite evaluation & honest claim-narrowing audit**: [**`REPORT_V2_FINAL.md`**](./REPORT_V2_FINAL.md)  
> *(Supersedes prior exploratory Stage 3 drafts for manuscript claims. All Confirm-120 results are explicitly labeled as **post-hoc extended validation**; human annotations `R6/R7` were skipped per user instruction and are NEVER fabricated.)*

- **Complete Reproducible Suite (`stage_3/`) & Raw Counterfactual Artifacts**:
  - Protocol & Stratification (`R1`): `results/v2_protocol.json`, `data/v2_sub30_confirm.json`
  - Bit-Exact `v4` Recipe Recovery (`0.000000` max score diff) & 18 New `D1` Heads (`R2 + D1`): `results/v2_r2_recipe.json`, `results/v2_d1_train_runs.csv`, `checkpoints/v2_d1_heads/*.pt` (20 `.pt` heads hosted on HuggingFace)
  - Historical `OmniJev-4B` Drift Audit (`R3`): `results/v2_r3_drift.csv`, `results/v2_r3_drift_summary.json`
  - Dev-30 Interface Audit & Exact Equal-Budget Lock (`R5 + T7`, `528` rows): `results/v2_r5_dev_*.jsonl`, `results/v2_t7_dev_lock.json`
  - Raw Dual-Backbone Counterfactual Evaluations (`T/V/W/M/T6/T8/O`): `results/v2_main_omnijev4b.jsonl` (`2,400` rows), `results/v2_main_unijev9b.jsonl` (`1,776` rows), `results/v2_o_perturb_omnijev4b.jsonl` (`1,080` rows), `results/v2_o_perturb_unijev9b.jsonl` (`408` rows)
  - End-to-End Production Timing (`D3`, NVIDIA L40 + `fla-core` Triton + TF32, `N=6,9,12`): `results/v2_d3_timing.csv`, `results/v2_d3_timing.json`
  - Statistical Tables & Holm Gate (`T4/T5/M2/M3/D4`): `results/v2_t4_harm.csv`, `results/v2_t4_harm_by_cond.csv`, `results/v2_t5_effects.csv`, `results/v2_m2_folding.csv`, `results/v2_m3_abstain.csv`, `results/v2_d4_fidelity.csv`, `results/v2_holm_primary.json`

- **Headline Final Freeze Findings (Strict Pre-Registered Claim Narrowing)**:
  - **Pre-Registered 8 Holm-Corrected Tests (`Confirm-120 shared_0`)**: **`0 / 8` supported** — formally requiring narrowing all four broad claims.
  - **Core Mechanistic Finding (`false_*` vs. `true_*` Symmetry)**: Without gold labels, `I × D` acts as an **unsigned high-influence/high-discord outlier filter**, NOT a truth oracle. On `UniJev-9B`, native `v4` recovers strongly on **every adversarial condition** with zero template/card-style shortcut (`false_single` `+12.5 pp`, `false_echo` `+20.0 pp`, `false_echo_newstyle` `+24.2 pp`, `false_visual_contradict` **`+35.0 pp`**, `false_mixed` **`+35.0 pp`**; `neutral` / `neutral_card` / `neutral_echo` untouched within `±0.8 pp`), beating `Drop-Multi` by `+13.4 to +34.2 pp` on single-source & visual-card contradictions—but symmetrically degrades on strong true-outlier injections (`true_single` `-19.2 pp`, `true_echo` `-20.0 pp`, `true_card` `-42.5 pp`), averaging balanced-`T` signed $H(c)$ AUROC to `~0.49–0.51`.
  - **4-Cell Folding Decomposition (`M2`)**: Cluster-level counterfactual removal (`I_group` LCO vs. item-level `I_item` LOO) drives the entire `+20.0 to +23.3 pp` echo gain on `UniJev-9B`, whereas discord re-weighting (`D_folded` vs. `D_raw`) adds `~0 pp` once `I_group` is used.
  - **Amortization Fidelity, Backbone Asymmetry & Efficiency (`D1/D4/D3`)**: On `UniJev-9B`, 5-seed `D1` heads stably amortize `v5` (`Spearman 0.29–0.36`, `Eq-Budget Jaccard 0.68`; removing hidden states collapses `Spearman` to `-0.100`), whereas `OmniJev-4B` shows weak teacher fidelity (`Spearman 0.06–0.08`). End-to-end production timing at `N=12` reduces backbone counterfactual forwards from $O(N)$ (`25.3`) to constant (`1.33–1.40`), achieving **`13.3×`** (`UniJev-9B`) and **`19.7×`** (`OmniJev-4B`) speedup.

---

## 📦 Prior: Stage 3 Initial Audit Response (Batches A–D + 120-Video Locked Confirmation)

> **Prior Stage 3 exploratory audit**: [**`INDEPENDENT_REVIEW_STAGE3.md`**](./INDEPENDENT_REVIEW_STAGE3.md)

- **Shortcut-Free, Cluster-Size-Blind `v4_amortized` Checkpoints & Train Caches**:
  - `checkpoints/stage3_v4_unijev9b_amortized.pt` + `checkpoints/stage3_v4_unijev9b_amortized_config.json` + `checkpoints/stage3_v4_unijev9b_train216.pt`
  - `checkpoints/stage3_v4_omnijev4b_amortized.pt` + `checkpoints/stage3_v4_omnijev4b_amortized_config.json` + `checkpoints/stage3_v4_omnijev4b_train216.pt`
- **Headline Locked Confirm-120 Results (`UniJev-9B v4_amortized`, `N=120` strictly unseen videos, locked `tau=0.45`, fixed `N=12`, zero cluster-size/modality/template shortcuts)**:
  - **Clean Subtitle Retention**: `96%–99%` across all conflict conditions (`neutral`: `53.3%` vs `Full 54.2%`, `66.7% = 100%` of Full on `subtitle_necessary`).
  - **Beats `Drop-Text` (95% CIs > 0)**: `false_echo` **`+10.8 pt [+1.7, +20.0]`** (`+15.0 pt` sub_nec, AUROC `0.984`), `false_echo_stripped` (ALL prefixes stripped) **`+9.2 pt [+0.8, +18.3]`** (`+16.7 pt [+5.0, +30.0]` sub_nec, **AUROC `0.981`/`0.987`**), `true_echo` **`+14.2 pt [+5.8, +22.5]`**.
  - **Cross-Modal Visual & Mixed Conflicts**: `false_visual_contradict` **`60.8%`** (**`100%` visual poison deleted, `AUROC = 1.000`**, **`+51.7 pt [+42.5, +60.8]`** vs `Drop-Text`, **`+37.5 pt`** vs `Full`/`Drop-Multi`); `false_mixed` **`48.3%`** (**`+40.0 pt [+30.8, +49.2]`** vs `Drop-Text`/`Full`, **`+27.5 pt`** vs `Drop-Multi`, AUROC `0.973`).
  - **Beats `Dedup-1` & `Drop-Multi`**: `false_single` (`r=1`) **`+15.0 pt [+9.2, +21.7]`** vs `Dedup-1` and **`+11.7 pt [+5.0, +18.3]`** vs `Drop-Multi` (**AUROC `0.970`**).
  - **Honest `OmniJev-4B` Architectural Boundary & Batch D**: D01 (8 variants × 5 seeds) proves `UniJev-9B` succeeds from pure hidden states (`hidden_only_no_struct = 0.8351`), whereas `OmniJev-4B`'s prefix-only `prefix_h` caps single-pass AUROC at `0.58–0.67` while black-box `Static T_v5` achieves **`0.976` AUROC** (`+42.5 pt` vs `Drop-Text` on Confirm-40). D03 L40 CUDA timing: **`6.39×–9.78×`** speedup (`UniJev-9B`, `+19 MB` VRAM) and **`13.2×–25.1×`** (`OmniJev-4B`).

---

## 🔍 Prior: Independent Reviewer Package (Stage 2e Unseen-Video & Random-Order Audit)

> **Stage 2e audit**: [**`INDEPENDENT_REVIEW_STAGE2E.md`**](./INDEPENDENT_REVIEW_STAGE2E.md)

All resources requested for independent reproduction and position-shortcut auditing are uploaded and verified:

- **Frozen v3 Arch A Policy Checkpoints & Run Configs**:
  - `checkpoints/stage1_v3_grpo_arch_a_double_blind.pt` + `checkpoints/stage1_v3_unijev9b_config.json` (**UniJev-9B**, `tau=0.85`, Double-Blind masked)
  - `checkpoints/stage2c_omnijev4b_grpo_arch_a_double_blind.pt` + `checkpoints/stage2c_omnijev4b_config.json` (**OmniJev-4B**, `tau=0.85`, `q_proj_seed=2026`, Double-Blind masked)
- **Strictly Unseen Independent Video Holdout (0 overlap with Calib/Eval/Train, 100% real subtitles)**:
  - `cache/independent_holdout_medium_60.tar` (1.37 GB: 60 unseen Video-MME medium MP4s + 60 matched `.srt` files)
  - `data/stage2e_independent_holdout_60.json` & `data/stage2e_independent_holdout_video_chunk_map.json`
- **Pre-Backbone 5-Seed Random-Order Audit Results (720 Live Runs: 60 unseen videos × 6 orders × 2 models)**:
  - `stage_2/run_independent_order_audit.py` (live inference + 2-second CPU `--analyze_only` verifier)
  - `results/stage2e_random_order_unijev9b.jsonl` (360 live runs) & `results/stage2e_random_order_omnijev4b.jsonl` (360 live runs)
  - `results/stage2e_random_order_summary.json` (10,000 video-paired bootstrap CIs) & `results/stage2e_random_order_report.md`

### Key Stage 2e Headlines (60 Unseen Videos, 5 Fixed-Seed Pre-Backbone Permutations)

| Model | Pos. Sanity AUROC (Orig → Rand-5) | v3 Arch A Merged AUROC (Orig → Rand-5) | v3 Arch A Matched AUROC (Orig → Rand-5) | Conflict Rand-5 v3 Acc | v3 − Full [95% CI] | v3 − Drop-Text [95% CI] | Clean Loss (Rand-5) | 6-Order Iso. Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UniJev-9B** | `0.988 → 0.512` | **`0.813 → 0.803`** (`-0.010`) | **`0.652 → 0.643`** (`-0.009`) | **51.6%** (±1.7) | **`+26.2 pt [+14.7, +37.8]`** | `-0.4 pt [-11.6, +9.8]` | `-1.3 pt [-4.0, +0.0]` | **`0.9005`** |
| **OmniJev-4B** | `0.988 → 0.512` | **`0.697 → 0.716`** (`+0.020`) | **`0.441 → 0.477`** (`+0.035`) | **31.6%** (±2.9) | **`+15.1 pt [+6.7, +24.4]`** | `-12.0 pt [-23.6, +0.0]` | **`0.0 pt [0.0, 0.0]`** | **`0.8339`** |

*(See [`INDEPENDENT_REVIEW_STAGE2E.md`](./INDEPENDENT_REVIEW_STAGE2E.md) for all-conflict 45Q tables, visual vs. text/audio breakdowns, SHA-256 checksums, and one-command verification scripts.)*

---

## Repository Layout

- `INDEPENDENT_REVIEW_STAGE2E.md` — Dedicated reviewer walkthrough for Stage 2e random-order & holdout audit.
- `paper/` — ACL 2027 manuscript source (`acl2027_toxic_jev/`), vector figure generator (`generate_figures.py`), compiled PDF (`acl2027_toxic_jev_compiled.pdf`), and Overleaf-ready archive (`acl2027_toxic_jev_overleaf.zip`).
- `checkpoints/` — All 9 `.pt` trained policies & feature caches (including UniJev-9B & OmniJev-4B v3 Arch A) + JSON run configs.
- `cache/` — Pre-bundled video archives (`stage0_videomme_117.tar` and `independent_holdout_medium_60.tar`).
- `data/` — Video-ID-disjoint split manifests (`stage0_calib_50.json`, `stage0_eval_300.json`, `stage1_train_300.json`, `stage2e_independent_holdout_60.json`).
- `stage_m1/`, `stage_0/`, `stage_1/`, `stage_2/` — Complete reproducible pipeline scripts (including `OmniJev-4B` AURC fix in `stage_2/run_omnijev_stage1.py`).
- `results/` — Per-question JSONL logs, summary JSONs, and Markdown reports across all stages (Stage 0, Stage 1 v2/v3, Stage 2a–2e).
- `docs/` — Research design documents (`design_trimodal_v4.md`) and environment/reproducibility guide (`environment_and_reproducibility.md`).

## Syncing Experiment Artifacts

```bash
python3 sync_to_hf.py --repo_id UUUooUUU/trimodal-jev-toxicity-isolation --local_dir .
```
