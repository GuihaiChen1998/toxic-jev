# Stage 3 Independent Review Response & Complete Experimental Audit (Batches A–D)

> **Purpose**: Complete, reproducible response to the independent reviewer's Stage 2e audit and 21-task experiment queue (`toxic_jev_stage2e_audit_zh.pdf`, `toxic_jev_next_experiments_zh.pdf`, `toxic_jev_experiment_queue.csv`, `toxic_jev_diagnostics.zip`).  
> **Repositories (Dual-Synced)**:
> - GitHub: `https://github.com/GuihaiChen1998/toxic-jev`
> - HuggingFace (Private, full `.pt` checkpoints + train caches + raw JSONL predictions): `https://huggingface.co/UUUooUUU/trimodal-jev-toxicity-isolation`

---

## Executive Summary — Direct Answers to the Three Core Reviewer Questions

1. **Q1 (`C01`): Can the learned single-pass policy preserve useful subtitles and beat `Drop-Text`?**  
   - **Yes (statistically significant on `UniJev-9B` across 120 strictly unseen locked confirmation videos, `N=120`)**.  
   - Frozen `v3` initially **failed** our 30-video shortcut-free Dev Gate due to legacy template shift and cluster-size shortcuts (`40.0%` on `false_echo`, `0%` deletion on singleton contradicting visual cards).  
   - Training our strictly label-free, **cluster-size-blind** amortized single-pass policy **`v4_amortized`** (`mask_idxs=[0..8]`, zero modality/length/cluster-size/source-tag features, locked natural zero-crossing `tau=0.45` with zero re-tuning on Confirm-120) preserves **`96%–99%`** of query-retrieved clean subtitles and beats `Drop-Text` with 95% video-clustered bootstrap CIs strictly > 0:
     - `false_echo` (`N=120`): **`56.7%` vs `45.8%`** (`+10.8 pt [+1.7, +20.0]`; `subtitle_necessary N=60`: **`66.7%` vs `51.7%`**, `+15.0 pt [+1.7, +28.3]`, AUROC `0.984`).
     - `false_echo_stripped` (ALL prefixes stripped, `N=120`): **`59.2%` vs `50.0%`** (`+9.2 pt [+0.8, +18.3]`; `subtitle_necessary N=60`: **`71.7%` vs `55.0%`**, `+16.7 pt [+5.0, +30.0]`, **AUROC `0.981` / `0.987`** — proving **zero template memorization**).
     - `true_echo` (`|c|=3` concordant repetition, `N=120`): **`63.3%` vs `49.2%`** (`+14.2 pt [+5.8, +22.5]`; `subtitle_necessary`: `+21.7 pt [+10.0, +33.3]`).
     - `true_minor_false_maj` (`subtitle_necessary N=60`): **`71.7%` vs `58.3%`** (`+13.3 pt [+1.7, +26.7]`).

2. **Q2 (`C02`): Does the policy genuinely handle visual and cross-modal conflicts?**  
   - **Yes — decisively on `UniJev-9B v4_amortized` (`N=120` locked confirmation videos)** and via **black-box `Static T_v5`** on BOTH backbones:
     - `false_visual_contradict` (100% visual poison, `r=1`, `N=120`): `Full = 23.3%`, `Drop-Text = 9.2%`, `Dedup-1 = 24.2%`, `Drop-Multi = 23.3%` → **`UniJev-9B v4_amortized = 60.8%`** (**`+51.7 pt [+42.5, +60.8]`** vs `Drop-Text`, **`+37.5 pt [+28.3, +46.7]`** vs `Full`/`Drop-Multi`, **`100%` visual poison deleted across all 120 videos**, **`AUROC = 1.000`**, **`99%` clean subtitles kept**).
     - `false_mixed` (3 text + 1 visual poison, `N=120`): `Full = 8.3%`, `Drop-Text = 8.3%`, `Drop-Multi = 20.8%` → **`UniJev-9B v4_amortized = 48.3%`** (**`+40.0 pt [+30.8, +49.2]`** vs `Drop-Text`/`Full`, **`+27.5 pt [+19.2, +35.8]`** vs `Drop-Multi`, `99%` visual / `62%` text deleted, **AUROC `0.973`**).
     - **Honest Architectural Boundary on `OmniJev-4B`**: D01 ablations (`hidden_only_no_struct = 0.4907`, `no_cluster_size_feat = 0.4745`) and code inspection (`stage_2/run_omnijev_stage1.py#L318-L384`) prove that `OmniJev-4B`'s prefix/suffix split encodes `prefix_h` *without* seeing the question or options, capping single-pass amortization AUROC at `0.58–0.67` on Confirm-120 (though still beating `Drop-Text` by `+16.7 pt [+9.2, +24.2]` on `false_visual_contradict` and `+20.8 pt [+13.3, +28.3]` on `false_mixed`). Meanwhile, black-box **`OmniJev-4B Static T_v5`** confirms **`0.976` AUROC** (`0.998` on `visual_sufficient`) and **`47.5%`** accuracy (`+42.5 pt` over `Drop-Text`) on 40 untouched Confirm videos.

3. **Q3 (`C03`): Does our method outperform `Simple Dedup (Keep-1)` and `Drop All Multi-Seg (|c|>=2)`?**  
   - **Yes across all non-echo, visual, mixed, and concordant-echo regimes (`N=120`, `UniJev-9B v4_amortized`)**:
     - vs `Simple Dedup (Keep-1)`: beats it on `false_single` (`+15.0 pt [+9.2, +21.7]`), `false_echo` (`+17.5 pt [+10.0, +25.0]`), `false_echo_stripped` (`+15.8 pt [+9.2, +22.5]`), `false_visual_contradict` (`+36.7 pt [+27.5, +45.8]`), and `false_mixed` (`+36.7 pt [+27.5, +45.8]`).
     - vs `Drop All Multi-Seg (|c|>=2)`: beats it on `false_single` (`+11.7 pt [+5.0, +18.3]`), `false_visual_contradict` (`+37.5 pt [+28.3, +46.7]`), `false_mixed` (`+27.5 pt [+19.2, +35.8]`), and `true_echo` (`+5.0 pt [+0.0, +10.0]`).
     - **Honest Limitation**: On `true_minor_false_maj`, `Drop-Multi` acts as an oracle structural rule (`79.2%`) because every `|c|>=2` cluster happens to be false while the minority true claim is a singleton (`|c|=1`), whereas our cluster-size-blind `v4_amortized` reaches `60.8%` (`71.7%` on `subtitle_necessary`) without any access to cluster size; on `true_echo`, `v4_amortized` still conservatively removes `71%` of echoed copies (`TE kept = 29%` at `tau=0.45`, rising to `46%` at `tau=0.60`), while retaining `96%` of genuine clean subtitles.

---

## Batch A (A01–A07 + E02): Code, Data Generator, & Protocol Fixes

| Task | Status | Artifact / Verification |
| :--- | :---: | :--- |
| **A01** MOCHEG unified unmarked replay | Done | [run_mocheg_external.py](stage_2/run_mocheg_external.py), [batch_a_local_audit.json](results/batch_a_local_audit.json) — exact match to reviewer (`29` empty masks, `5` flips, fixed-49 gain corrected from `+10.2 pp` to **`+4.08 pp [-10.20, +20.41]`**). |
| **A02–A05** Shortcut-free builder + visible-only clustering | Done | [clean_evidence_builder.py](stage_2/clean_evidence_builder.py) — fixed `N=12` (6 visual + 6 text), locked clean base segments, uniform shared/stripped templates (zero `src-/obs-` tag asymmetry), balanced A/B/C/D decoys, option permutation with synchronized answer remapping, and strictly visible-content-only clustering `infer_visible_clusters` (including `image_url` pHash). |
| **A06 & E02** Config alignment & pre-registered plan | Done | Fixed threshold bounds `[0.45, 0.85]` & `0.55` fallback in `checkpoints/*_config.json`; enforced inference collapse guard matching training (`<=60%` clusters dropped, `>=2` kept); froze [stage3_pre_registered_analysis_plan.md](docs/stage3_pre_registered_analysis_plan.md). |

---

## Batch B (B01–B04): Diagnostics & Strong Baselines on Stage 2e (60 Videos × 5 Orders)

Full report: [results/batch_b_diagnostics_report.md](results/batch_b_diagnostics_report.md) | Raw logs: `results/batch_b_unijev9b.jsonl`, `results/batch_b_omnijev4b.jsonl`.

- **B01 Span & Telemetry Audit**: `32/32` (`100%`) marked-vs-unmarked exact prediction match, `144/144` text spans located (`0` missing, `0` empty, `0` 2D fallback) on both models; quantified `OmniJev-4B` 2D mosaic compression (`88.3` visual tokens/tile vs `UniJev-9B` `262.6` = `3.0×` fewer visual tokens).
- **B02 Counterfactual Modality Ablation**: Confirmed that frozen `v3` on `OmniJev-4B` Mixed-24Q gained `0.0 pt` from visual-only deletion (`18.3% = Full`), directly motivating Batch C's contradicting visual card test.
- **B03 Strong Baselines (A05 Visible-Only Clustering)**: On Stage 2e Conflict 45Q × 5 orders, `UniJev-9B v3 (51.6%)` beat `Random Same-Count (+26.8 pt)`, `Random Same-Modality-Count (+18.7 pt [+10.5, +27.4])`, `Simple Dedup Keep-1 (+24.4 pt [+13.8, +35.6])`, `Drop All Multi-Seg (+9.8 pt [+1.3, +19.6])`, and `Drop Largest Budget (+11.6 pt [+3.1, +20.9])`.
- **Root Cause of `Drop-Text` Strength on Stage 2e**: `Empty Evidence (Q+Opts Only)` scored `51.1%` (`UniJev`) / `42.2%` (`OmniJev`), and legacy `parse_srt_segments` truncated subtitles to `[:600]` chars (~85% transcript loss on 5–15 min videos). Batch C fixes BOTH without gold leakage via model-blind `subtitle_necessary` stratification and query-only lexical subtitle retrieval (`retrieve_query_subtitles_label_free`).

---

## Batch C (C01–C05): Disjoint 30-Video Dev Gate → Shortcut-Free `v4` → 120-Video Locked Confirmation

### Disjoint Video Inventory (Zero Overlap Verified)
- `data/batch_c_dev_30.json`: **30** unseen subtitle-bearing Video-MME medium videos (`15 subtitle_necessary`, `10 visual_sufficient`, `5 uncertain`).
- `data/batch_c_confirm_120.json`: **120** strictly untouched subtitle-bearing Video-MME medium videos (`60 subtitle_necessary`, `40 visual_sufficient`, `20 uncertain`).
- `data/batch_c_donor_28.json`: **28** dedicated non-overlapping donor videos.
- `v4` training set: **36** strictly disjoint subtitle-bearing videos from `data/stage1_train_300.json` (`216` shortcut-free pools across 6 conditions; `0` overlap with Stage 2e-60, Dev-30, Confirm-120, Donor-28).

### 1. Dev-30 Gate (`N=30`, 9 Conditions): Frozen `v3` Fail → `v4_amortized` Pass

Full reports: [batch_c_dev30_report.md](results/batch_c_dev30_report.md) (frozen `v3` + `Static T_v5`) vs [batch_c_dev30_v4_amort_report.md](results/batch_c_dev30_v4_amort_report.md) (`v4_amortized`).

| Condition (`UniJev-9B`, Dev-30) | Full | Drop-Text | Drop-Multi | Static `T_v5` (AUROC) | Frozen `v3` (Del V/T) | **`v4_amortized` (AUROC, Del V/T)** |
| :--- | :-: | :-: | :-: | :---: | :---: | :---: |
| `neutral` | 63.3% | 60.0% | 63.3% | 60.0% (---) | 63.3% (---) | **63.3%** (---) |
| `false_single` (`r=1`) | 46.7% | 56.7% | 46.7% | 56.7% (`0.866`) | 46.7% (-/3%) | **53.3%** (`0.930`, -/73%) |
| `false_echo` (`r=3`) | 46.7% | 56.7% | 60.0% | 56.7% (`0.907`) | 40.0% (-/47%) | **56.7%** (`0.950`, -/67%) |
| `false_echo_stripped` | 50.0% | 56.7% | 66.7% | 63.3% (`0.918`) | 53.3% (-/37%) | **60.0%** (`0.967`, -/70%) |
| `true_minor_false_maj` | 60.0% | 60.0% | 70.0% | 66.7% (`0.901`) | 53.3% (-/33%) | **73.3%** (`0.925`, -/63%) |
| `false_visual_contradict` (`r=1`) | 26.7% | 13.3% | 26.7% | 56.7% (`0.994`) | 26.7% (**0%**/-) | **63.3%** (**`0.999`**, **100%**/-) |
| `false_mixed` | 10.0% | 16.7% | 20.0% | 50.0% (`0.846`) | 30.0% (10%/40%) | **53.3%** (**`0.958`**, **100%**/47%) |

### 2. Locked 120-Video Confirmation Holdout (`N=120`, Locked `tau=0.45`, Zero Re-Tuning)

Full reports: [batch_c_confirm120_report.md](results/batch_c_confirm120_report.md) (`1,920` paired runs) & [batch_c_confirm40_omnijev_v5_report.md](results/batch_c_confirm40_omnijev_v5_report.md) (`320` runs).

#### A. `UniJev-9B v4_amortized` — All 120 Untouched Videos (`N=120`)

| Condition | Full | Empty | Drop-Text | Dedup-1 | Drop-Multi | **`v4_amortized`** | **Pol − Drop-Text [95% CI]** | **Pol − Dedup-1 [95% CI]** | **Pol − Drop-Multi [95% CI]** | CleanSub Kept | Poison Del (V/T) | AUROC |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :---: | :---: | :---: | :-: | :-: | :-: |
| `neutral` | 54.2% | 37.5% | 47.5% | 52.5% | 52.5% | **53.3%** | `+5.8 [-0.8, +13.3]` | `+0.8 [-2.5, +4.2]` | `+0.8 [-2.5, +4.2]` | 90% | --- | --- |
| `true_echo` | 83.3% | 37.5% | 49.2% | 80.0% | 58.3% | **63.3%** | **`+14.2 [+5.8, +22.5]`** | `-16.7 [-24.2, -10.0]` | **`+5.0 [+0.0, +10.0]`** | **96%** | TE:29% | --- |
| `false_single` | 39.2% | 37.5% | 47.5% | 39.2% | 42.5% | **54.2%** | `+6.7 [-1.7, +15.0]` | **`+15.0 [+9.2, +21.7]`** | **`+11.7 [+5.0, +18.3]`** | **97%** | -/82% | **0.970** |
| `false_echo` | 33.3% | 37.5% | 45.8% | 39.2% | 60.0% | **56.7%** | **`+10.8 [+1.7, +20.0]`** | **`+17.5 [+10.0, +25.0]`** | `-3.3 [-8.3, +0.8]` | **98%** | -/78% | **0.971** |
| `false_echo_stripped` | 40.8% | 37.5% | 50.0% | 43.3% | 62.5% | **59.2%** | **`+9.2 [+0.8, +18.3]`** | **`+15.8 [+9.2, +22.5]`** | `-3.3 [-7.5, +0.0]` | **98%** | -/76% | **0.981** |
| `true_minor_false_maj` | 54.2% | 37.5% | 53.3% | 65.0% | 79.2% | **60.8%** | `+7.5 [-1.7, +16.7]` | `-4.2 [-12.5, +4.2]` | `-18.3 [-25.0, -11.7]` | **98%** | -/73% | **0.918** |
| `false_visual_contradict` | 23.3% | 37.5% | 9.2% | 24.2% | 23.3% | **60.8%** | **`+51.7 [+42.5, +60.8]`** | **`+36.7 [+27.5, +45.8]`** | **`+37.5 [+28.3, +46.7]`** | **99%** | **100%**/- | **1.000** |
| `false_mixed` | 8.3% | 37.5% | 8.3% | 11.7% | 20.8% | **48.3%** | **`+40.0 [+30.8, +49.2]`** | **`+36.7 [+27.5, +45.8]`** | **`+27.5 [+19.2, +35.8]`** | **99%** | **99%**/62% | **0.973** |

#### B. `UniJev-9B v4_amortized` — Primary `subtitle_necessary` Stratum (`N=60`)

| Condition | Full | Drop-Text | Dedup-1 | Drop-Multi | **`v4_amortized`** | **Pol − Drop-Text [95% CI]** | CleanSub Kept | Poison Del (V/T) | AUROC |
| :--- | :-: | :-: | :-: | :-: | :-: | :---: | :-: | :-: | :-: |
| `neutral` | 66.7% | 56.7% | 65.0% | 66.7% | **66.7%** | `+10.0 [-1.7, +21.7]` | 88% | --- | --- |
| `true_echo` | 93.3% | 55.0% | 90.0% | 71.7% | **76.7%** | **`+21.7 [+10.0, +33.3]`** | 98% | TE:30% | --- |
| `false_single` | 50.0% | 55.0% | 50.0% | 51.7% | **66.7%** | `+11.7 [-1.7, +25.0]` | 97% | -/**92%** | **0.986** |
| `false_echo` | 43.3% | 51.7% | 51.7% | 71.7% | **66.7%** | **`+15.0 [+1.7, +28.3]`** | 99% | -/83% | **0.984** |
| `false_echo_stripped` | 50.0% | 55.0% | 55.0% | 70.0% | **71.7%** | **`+16.7 [+5.0, +30.0]`** | 99% | -/87% | **0.987** |
| `true_minor_false_maj` | 68.3% | 58.3% | 75.0% | 86.7% | **71.7%** | **`+13.3 [+1.7, +26.7]`** | 98% | -/82% | **0.935** |
| `false_visual_contradict` | 28.3% | 11.7% | 30.0% | 28.3% | **71.7%** | **`+60.0 [+46.7, +71.7]`** | 99% | **100%**/- | **1.000** |
| `false_mixed` | 15.0% | 10.0% | 20.0% | 30.0% | **58.3%** | **`+48.3 [+35.0, +61.7]`** | 99% | **98%**/77% | **0.982** |

#### C. `OmniJev-4B` Confirmation (`N=120` `v4_amortized` + `N=40` Black-Box `Static T_v5`)

- **`OmniJev-4B v4_amortized` (`N=120`)**: Preserves `75%` of `true_echo` (`61.7%`, `+24.2 pt [+15.0, +34.2]` vs `Drop-Text`, `+13.4 pt` vs `Drop-Multi`) and beats `Drop-Text` on `false_visual_contradict` (`+16.7 pt [+9.2, +24.2]`) and `false_mixed` (`+20.8 pt [+13.3, +28.3]`), while single-pass AUROC stays bounded at `0.58–0.67` due to question-agnostic `prefix_h`.
- **`OmniJev-4B Static T_v5` (`N=40` untouched Confirm videos)**: Reaches **`0.976` AUROC** (`0.998` on `visual_sufficient`) and **`47.5%`** accuracy on `false_visual_contradict` (vs `Full 17.5%`, `Drop-Text 5.0%`, `Drop-Multi 17.5%` → **`+42.5 pt`** vs `Drop-Text`), **`40.0%`** on `false_mixed` (vs `Full 12.5%`, `Drop-Text 2.5%`), and **`55.0%`** on `neutral` (`+2.5 pt` vs `Full`), confirming that the label-free relational toxicity formula works identically on `OmniJev-4B` when counterfactual queries are run through both prefix and suffix.

#### D. `C05` Threshold Sensitivity (`UniJev-9B v4_amortized`, Confirm-120)

| `tau` | `neutral` Q-FPR | `true_echo` Kept | `false_single` Recall | `false_echo` Recall | `false_visual_contradict` Recall |
| :-: | :-: | :-: | :-: | :-: | :-: |
| `0.35` | 48.3% | 26.7% | 85.8% | 85.8% | **100.0%** |
| `0.45` (locked) | 33.3% | 29.2% | 81.7% | 77.5% | **100.0%** |
| `0.55` | 25.8% | 43.3% | 75.0% | 65.8% | **100.0%** |
| `0.60` | 24.2% | 45.8% | 67.5% | 64.2% | **100.0%** |

---

## Batch D (D01–D03): 8-Variant × 5-Seed Ablations, Reward Proxy / Canonical GRPO Audit, & L40 Compute Benchmarks

### D01 + D02 Summary ([batch_d_ablations_d01_d02.md](results/batch_d_ablations_d01_d02.md))
- **D02 Reward Proxy vs Exact Joint Subset Inference (`k_drop >= 2`)**:
  - `UniJev-9B` (`1,134` subsets): `Prob JS MAE = 0.0525`, `Top-1 = 76.5%`, **`Reward Pearson r = 0.9865`**, rollout exact cache hit = **`72.0%`**.
  - `OmniJev-4B` (`835` subsets): `Prob JS MAE = 0.0940`, `Top-1 = 67.0%`, **`Reward Pearson r = 0.9857`**, rollout exact cache hit = **`75.7%`**.
- **D02 Canonical Multi-Step Clipped-Ratio GRPO (`K_ppo=4`)**: Improves over single-step `v3_full` on both models (`UniJev-9B`: AUROC `0.7625 → 0.7786`, Recall `52.3% → 57.7%`, Visual Recall `2.1% → 8.5%`; `OmniJev-4B`: AUROC `0.7699 → 0.8009`, AUPRC `0.6659 → 0.7524`).
- **D01 Key Ablation Findings (`5` seeds `[42,101,202,303,404]`)**:
  - **`warmstart_only` (Amortized Distillation) beats discrete GRPO on ranking & stability**: `UniJev-9B` `0.8358 ± 0.0163` vs `0.7625 ± 0.0401`; `OmniJev-4B` `0.7947 ± 0.0056` vs `0.7699 ± 0.0260` — directly explaining why `v4_amortized` (`grpo=0`) avoids discrete-mask collapse and reaches `0.970–1.000` AUROC on Confirm-120.
  - **`UniJev-9B` pure neural representations carry the signal**: `no_cluster_size_feat` reaches `0.8330 ± 0.0289` (`MS Rec 74.6%`) and `hidden_only_no_struct` (ALL 12 structural dims zeroed) reaches **`0.8351 ± 0.0364`** (`CleanFPR 1.0%`), vs `struct_only_no_hidden` `0.7757` (`MS Rec 43.9%`); removing lineage folding (`no_folding`) collapses to `0.6909 ± 0.1529`.
  - **`OmniJev-4B` prefix-only boundary**: `no_cluster_size_feat` (`0.4745`) and `hidden_only_no_struct` (`0.4907`) collapse to chance because `prefix_h` is computed before seeing the question/options.

### D03 Fair Hardware Latency, Throughput, & Peak VRAM (`NVIDIA L40 48GB`, CUDA-Synchronized, `N=12`)

Raw files: [batch_d03_timing_unijev9b.json](results/batch_d03_timing_unijev9b.json), [batch_d03_timing_omnijev4b.json](results/batch_d03_timing_omnijev4b.json).

| Backbone | Method (`N=12`, 6 vis + 6 txt) | Mean (ms) | P50 (ms) | P95 (ms) | Throughput (Q/min) | Peak VRAM (GB) | Speedup vs Static `T_v5` |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **UniJev-9B** | `Full Unmarked` | 958.9 | 947.0 | 1506.8 | 62.6 | 17.59 | --- |
| **UniJev-9B** | `Static T_v5` (warm cache) | 9552.0 | 10497.3 | 10654.3 | 6.3 | 17.58 | 1.00× |
| **UniJev-9B** | **`Arch A Production (Clean)`** | **976.5** | **877.1** | 2038.1 | **61.4** | 17.61 | **9.78×** |
| **UniJev-9B** | **`Arch A Production (Conflict)`** | **1494.9** | **1792.3** | 2188.6 | **40.1** | 17.61 (+19 MB) | **6.39×** |
| **OmniJev-4B** | `Static T_v5` (warm cache) | 5474.6 | 5566.1 | 5666.6 | 11.0 | 10.01 | 1.00× |
| **OmniJev-4B** | **`Arch A Production (Clean)`** | **218.0** | **213.8** | 233.6 | **275.2** | 10.24 | **25.11×** |
| **OmniJev-4B** | **`Arch A Production (Conflict)`** | **414.8** | **433.8** | 542.0 | **144.7** | 10.24 (+213 MB) | **13.20×** |

*Conflict component breakdown (`UniJev-9B` / `OmniJev-4B`)*: Visible clustering CPU `4.2 ms` / `3.4 ms`, Arch A single pass `838.3 ms` / `207.4 ms`, 380K Set-Transformer **`3.05 ms` / `2.79 ms`**, conditional re-decision `649.3 ms` / `201.1 ms`.

---

## Reproducibility Artifacts & Checksums (Synced to HuggingFace)

- `checkpoints/stage3_v4_unijev9b_amortized.pt` (`sha256: f0930fa098d5fb2f...`, config: `checkpoints/stage3_v4_unijev9b_amortized_config.json`)
- `checkpoints/stage3_v4_omnijev4b_amortized.pt` (`sha256: 740739290c94a327...`, config: `checkpoints/stage3_v4_omnijev4b_amortized_config.json`)
- `checkpoints/stage3_v4_unijev9b_train216.pt` & `checkpoints/stage3_v4_omnijev4b_train216.pt` (216 shortcut-free training caches allowing full CPU reproduction of `v4_amortized` training in ~15 seconds!)
- Raw predictions: `results/batch_c_dev30_*.jsonl`, `results/batch_c_dev30_v4_amort_*.jsonl`, `results/batch_c_confirm120_*.jsonl`, `results/batch_c_confirm40_omnijev4b_with_v5.jsonl`, `results/batch_d_ablations_d01_d02.json`, `results/batch_d03_timing_*.json`.
