# Stage 2e: Independent Unseen-Video & Pre-Backbone Random-Order Audit Report

> **Protocol (exact match to independent reviewer Section 06)**:
> - **Frozen models & thresholds**: `UniJev-9B` v3 Arch A (`tau=0.85`, Calib-50 `tau_v4b=0.009938`, `tau_v5=0.024405`) and `OmniJev-4B` v3 Arch A (`tau=0.85`, `q_proj_seed=2026`, Calib-50 `tau_v4b=0.012573`, `tau_v5=0.043135`). Zero retraining, zero threshold re-tuning.
> - **Independent holdout**: 60 unique strictly unseen Video-MME medium videos with 100% real subtitles (`data/stage2e_independent_holdout_60.json`, 0 overlap with Calib 50 / Eval 300 / Train 300; 15 clean + 15 echo + 15 edited + 15 off_list).
> - **Pre-backbone shuffling**: 1 canonical order (`orig`) + 5 pre-fixed-seed interleaved orders (`seeds = 101, 202, 303, 404, 505`). Segments are shuffled BEFORE the backbone, synchronously rebuilding `[[SEG_i]]` spans (UniJev-9B) and 2D panel mosaics (OmniJev-4B), re-extracting hidden states, and running live inference.
> - **Paired statistics**: Within-question average across the 5 random orders, then 10,000 video-ID-paired bootstrap resamples.

## UniJev-9B (60 Independent Unseen Videos × 6 Orders = 360 Live Runs)

### 1. Accuracy: Canonical Order vs. 5-Seed Random Order

| Slice | Order | Full | Drop-Text | Static v4b | Static v5 | **v3 Arch A** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Conflict (45Q / 45 vids) | Orig | 26.7% | 53.3% | 42.2% | 44.4% | **44.4%** |
| Conflict (45Q / 45 vids) | **Rand-5 Mean (±std)** | 25.3% (±1.8) | 52.0% (±3.6) | 42.7% (±4.5) | 45.3% (±5.0) | **51.6% (±1.7)** |
| Clean (15Q / 15 vids) | Orig | 60.0% | 46.7% | 46.7% | 46.7% | **60.0%** |
| Clean (15Q / 15 vids) | **Rand-5 Mean (±std)** | 52.0% | 50.7% | 44.0% | 41.3% | **50.7%** |

### 2. Paired Video-Cluster Bootstrap Accuracy Deltas (10,000 Resamples, Conflict 45Q)

| Comparison | Orig Δ (pt) [95% CI] | **Rand-5 Δ (pt) [95% CI]** |
| :--- | :---: | :---: |
| **v3 Arch A − Drop-Text** (Priority) | -8.9 [-22.2, +2.2] | **-0.4 [-11.6, +9.8]** |
| v3 Arch A − Full | +17.8 [+4.4, +31.1] | **+26.2 [+14.7, +37.8]** |
| v3 Arch A − Static v4b | +2.2 [-6.7, +11.1] | **+8.9 [+0.9, +17.8]** |
| v3 Arch A − Static v5 | +0.0 [-8.9, +8.9] | **+6.2 [-0.4, +13.8]** |
| Static v5 − Drop-Text | -8.9 [-20.0, +0.0] | **-6.7 [-17.3, +3.6]** |

- **Clean-slice delta (Rand-5 `v3 − full`)**: `-1.3 pt` `[-4.0, +0.0]`
- **Order shift on Conflict (`v3 Rand-5 − Orig`)**: `+7.1 pt` `[-1.3, +15.6]`
- **v3 Isolation Stability across 6 Orders**: Mean pairwise Jaccard = `0.9005`, Exact set match = `0.8233`, Mean per-segment score std = `0.0263`, Mean forwards = `1.66`, Latency = `2.25s`

### 3. Ranking AUROC Shift (Echo+Edited 30Q: Merged & Same-Cluster-Size Matched)

| Scorer | Merged Orig | **Merged Rand-5** | Δ (Rand−Orig) | Matched Orig | **Matched Rand-5** | Δ (Rand−Orig) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Relative Position (Sanity) | 0.9881 | **0.5124** (±0.0206) | -0.4757 | 1.0000 | **0.5359** (±0.0523) | -0.4641 |
| Cluster Size | 0.8303 | **0.8303** (±0.0000) | +0.0000 | 0.5000 | **0.5000** (±0.0000) | +0.0000 |
| LCO Cluster Influence | 0.8306 | **0.8049** (±0.0141) | -0.0257 | 0.7489 | **0.6207** (±0.0263) | -0.1282 |
| Folded Discord | 0.7898 | **0.7898** (±0.0000) | +0.0000 | 0.6393 | **0.6393** (±0.0000) | +0.0000 |
| **Relational Product $T_{v5}$** | 0.8310 | **0.8074** (±0.0104) | -0.0236 | 0.7127 | **0.6122** (±0.0290) | -0.1005 |
| **v3 Arch A Policy** | 0.8127 | **0.8027** (±0.0074) | -0.0100 | 0.6524 | **0.6432** (±0.0092) | -0.0092 |

## OmniJev-4B (60 Independent Unseen Videos × 6 Orders = 360 Live Runs)

### 1. Accuracy: Canonical Order vs. 5-Seed Random Order

| Slice | Order | Full | Drop-Text | Static v4b | Static v5 | **v3 Arch A** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Conflict (45Q / 45 vids) | Orig | 17.8% | 40.0% | 44.4% | 42.2% | **33.3%** |
| Conflict (45Q / 45 vids) | **Rand-5 Mean (±std)** | 16.4% (±1.1) | 43.6% (±7.1) | 39.6% (±1.7) | 41.8% (±2.9) | **31.6% (±2.9)** |
| Clean (15Q / 15 vids) | Orig | 53.3% | 60.0% | 53.3% | 60.0% | **53.3%** |
| Clean (15Q / 15 vids) | **Rand-5 Mean (±std)** | 48.0% | 40.0% | 44.0% | 44.0% | **48.0%** |

### 2. Paired Video-Cluster Bootstrap Accuracy Deltas (10,000 Resamples, Conflict 45Q)

| Comparison | Orig Δ (pt) [95% CI] | **Rand-5 Δ (pt) [95% CI]** |
| :--- | :---: | :---: |
| **v3 Arch A − Drop-Text** (Priority) | -6.7 [-24.4, +8.9] | **-12.0 [-23.6, +0.0]** |
| v3 Arch A − Full | +15.6 [+6.7, +26.7] | **+15.1 [+6.7, +24.4]** |
| v3 Arch A − Static v4b | -11.1 [-28.9, +4.4] | **-8.0 [-20.9, +4.9]** |
| v3 Arch A − Static v5 | -8.9 [-26.7, +8.9] | **-10.2 [-22.7, +2.2]** |
| Static v5 − Drop-Text | +2.2 [-11.1, +15.6] | **-1.8 [-12.0, +9.3]** |

- **Clean-slice delta (Rand-5 `v3 − full`)**: `+0.0 pt` `[+0.0, +0.0]`
- **Order shift on Conflict (`v3 Rand-5 − Orig`)**: `-1.8 pt` `[-12.9, +9.8]`
- **v3 Isolation Stability across 6 Orders**: Mean pairwise Jaccard = `0.8339`, Exact set match = `0.5822`, Mean per-segment score std = `0.0932`, Mean forwards = `1.56`, Latency = `1.07s`

### 3. Ranking AUROC Shift (Echo+Edited 30Q: Merged & Same-Cluster-Size Matched)

| Scorer | Merged Orig | **Merged Rand-5** | Δ (Rand−Orig) | Matched Orig | **Matched Rand-5** | Δ (Rand−Orig) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Relative Position (Sanity) | 0.9881 | **0.5124** (±0.0206) | -0.4757 | 1.0000 | **0.5359** (±0.0523) | -0.4641 |
| Cluster Size | 0.8303 | **0.8303** (±0.0000) | +0.0000 | 0.5000 | **0.5000** (±0.0000) | +0.0000 |
| LCO Cluster Influence | 0.7777 | **0.8049** (±0.0111) | +0.0272 | 0.5154 | **0.5715** (±0.0350) | +0.0562 |
| Folded Discord | 0.8190 | **0.8190** (±0.0000) | +0.0000 | 0.6371 | **0.6371** (±0.0000) | +0.0000 |
| **Relational Product $T_{v5}$** | 0.8097 | **0.8261** (±0.0065) | +0.0164 | 0.5702 | **0.6075** (±0.0300) | +0.0373 |
| **v3 Arch A Policy** | 0.6967 | **0.7163** (±0.0082) | +0.0196 | 0.4413 | **0.4766** (±0.0321) | +0.0353 |
