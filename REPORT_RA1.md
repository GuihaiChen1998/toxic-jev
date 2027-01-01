# Route A (`RA1`) Final Experimental Report

> **Title**: *When Sufficient Evidence Is Not Necessary: Rethinking Attribution in Multimodal Decision Models*  
> **Protocol**: `RA1 v1.0` (Strictly executed on two frozen backbones `UniJev-9B` and `OmniJev-4B`; zero silent fallback, zero training/GRPO/rewrites, official `schedule.py check` & `replay.py` passed 100%).

## 1. Executive Summary & Primary Holm-Corrected Verdict (RQ2)

Two pre-specified video-paired tests (`M6`, `seed=101`, `top1` stability rule, `Endpoints - Adaptive` extra queries, `10,000` bootstrap resamples, `seed=270101`, Holm-adjusted across 2 backbones):

- **`unijev9b`**: `q_saved = -0.400` queries, 95% CI `[-1.800, 0.600]`, `p_raw = 0.62554`, `p_holm = 0.62554` -> **NOT SIGNIFICANT / EXPLORATORY**
- **`omnijev4b`**: `q_saved = +6.000` queries, 95% CI `[-0.200, 14.400]`, `p_raw = 0.10949`, `p_holm = 0.21898` -> **NOT SIGNIFICANT / EXPLORATORY**

- **Selected Brand-New Unseen Videos**: `10 / 62` candidates passed all 4 blind gates (`prior_clear=62`, `media_ok=62`, `srt6_ok=10`, `fits_both=10`, `eligible=10`; exclusions: `{'srt_missing;skipped_fits_due_to_media_or_srt': 52}`).
- **Exploratory Downgrade Note (`RA1 v1.0` Line 74)**: Because `52/62` unused `medium` candidates in `stage_ra1/kit/inputs/screen.csv` literally have no `.srt` file in `lmms-eval/Video-MME` (`subtitle.zip` inventory across all 900 Video-MME videos vs `previous.csv`: `short` `0/83` unused with SRT; `medium` `10/62` unused with SRT; `long` `292/300` unused with SRT), we strictly followed `RA1 v1.0` Line 74 without altering `inputs/screen.csv` or `schedule.py`: locked all `10` eligible `medium` videos + all `28` `control28` videos and downgraded the natural `M6` primary test (`n=10 < 60`) to **exploratory**. The `28`-video controlled cross-modal experiment `C` ran at **100% full design sample size (`n=28`)**.
- **Physical Inference Calls**: `10,496` scheduled (`10,496` ok, `0` failed) across `604` complete Boolean subset cubes + `96` temporally separated repeat checks (`0` repeat disagreements).

---

## 2. Table 1 — Sample Flow, Latency & Data Integrity

| model | selected | scheduled_calls | ok_calls | failed_calls | uniform_outputs | top1_ties | median_ms | p95_ms | peak_vram_mb | elapsed_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | 10 | 5248 | 5248 | 0 | 0 | 0 | 616.12 | 808.11 | 16785.4 | 51.45 |
| omnijev4b | 10 | 5248 | 5248 | 0 | 0 | 1 | 295.33 | 353.63 | 9642.6 | 27.79 |

- Mean natural SRT zero-match Jaccard rate across selected `10` videos: `0.1`.

---

## 3. Table 2 — Natural Pool Exact Stability Separation & Non-Monotonicity (`T6`, `M6`, `X8`)

| model | view | rule | n | feasible | feasible_rate | nonmono_rate | endpoint1_n | stable1_n | ep1_fail_cond_rate | mean_size_R_feas | mean_size_D_feas | mean_same_feas | mean_extra_feas | sep_gt0_of_feas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | T6 | top1 | 10 | 2 | 0.2 | 0.2 | 1 | 1 | 0.0 | 1.5 | 2.5 | 2.5 | 1.0 | 0.5 |
| unijev9b | T6 | top1_drop10 | 10 | 5 | 0.5 | 0.5 | 4 | 1 | 0.75 | 1.6 | 2.2 | 2.2 | 0.6 | 0.4 |
| unijev9b | M6 | top1 | 10 | 3 | 0.3 | 0.5 | 1 | 1 | 0.0 | 1.333 | 2.0 | 2.0 | 0.667 | 0.3333 |
| unijev9b | M6 | top1_drop10 | 10 | 6 | 0.6 | 0.7 | 2 | 0 | 1.0 | 1.667 | 2.0 | 2.0 | 0.333 | 0.3333 |
| unijev9b | X8 | top1 | 10 | 4 | 0.4 | 0.5 | 3 | 1 | 0.6667 | 1.75 | 3.5 | 3.5 | 1.75 | 0.5 |
| unijev9b | X8 | top1_drop10 | 10 | 6 | 0.6 | 1.0 | 3 | 0 | 1.0 | 2.333 | 3.0 | 3.0 | 0.667 | 0.5 |
| omnijev4b | T6 | top1 | 10 | 5 | 0.5 | 0.6 | 4 | 1 | 0.75 | 1.8 | 3.4 | 3.4 | 1.6 | 0.6 |
| omnijev4b | T6 | top1_drop10 | 10 | 6 | 0.6 | 0.7 | 3 | 1 | 0.6667 | 2.0 | 3.333 | 3.333 | 1.333 | 0.5 |
| omnijev4b | M6 | top1 | 10 | 4 | 0.4 | 0.7 | 1 | 0 | 1.0 | 3.75 | 4.25 | 4.25 | 0.5 | 0.25 |
| omnijev4b | M6 | top1_drop10 | 10 | 5 | 0.5 | 0.8 | 2 | 0 | 1.0 | 3.8 | 4.2 | 4.2 | 0.4 | 0.2 |
| omnijev4b | X8 | top1 | 10 | 5 | 0.5 | 0.9 | 1 | 0 | 1.0 | 4.2 | 5.0 | 5.0 | 0.8 | 0.4 |
| omnijev4b | X8 | top1_drop10 | 10 | 7 | 0.7 | 0.9 | 2 | 0 | 1.0 | 4.143 | 5.571 | 5.571 | 1.429 | 0.5714 |

### 3.1 `M6` Cross-Modal 4-Way Behavior Taxonomy

| model | rule | mix_state | count | rate_all | ci95_all | rate_of_feasible |
| --- | --- | --- | --- | --- | --- | --- |
| unijev9b | top1 | background | 7 | 0.7 | [0.400,1.000] | NA |
| unijev9b | top1 | substitute | 0 | 0.0 | [0.000,0.000] | 0.0 |
| unijev9b | top1 | text_only | 0 | 0.0 | [0.000,0.000] | 0.0 |
| unijev9b | top1 | visual_only | 3 | 0.3 | [0.000,0.600] | 1.0 |
| unijev9b | top1 | mixed_required | 0 | 0.0 | [0.000,0.000] | 0.0 |
| unijev9b | top1_drop10 | background | 4 | 0.4 | [0.100,0.700] | NA |
| unijev9b | top1_drop10 | substitute | 0 | 0.0 | [0.000,0.000] | 0.0 |
| unijev9b | top1_drop10 | text_only | 2 | 0.2 | [0.000,0.500] | 0.3333 |
| unijev9b | top1_drop10 | visual_only | 4 | 0.4 | [0.100,0.700] | 0.6667 |
| unijev9b | top1_drop10 | mixed_required | 0 | 0.0 | [0.000,0.000] | 0.0 |
| omnijev4b | top1 | background | 6 | 0.6 | [0.300,0.900] | NA |
| omnijev4b | top1 | substitute | 0 | 0.0 | [0.000,0.000] | 0.0 |
| omnijev4b | top1 | text_only | 1 | 0.1 | [0.000,0.300] | 0.25 |
| omnijev4b | top1 | visual_only | 0 | 0.0 | [0.000,0.000] | 0.0 |
| omnijev4b | top1 | mixed_required | 3 | 0.3 | [0.000,0.600] | 0.75 |
| omnijev4b | top1_drop10 | background | 5 | 0.5 | [0.200,0.800] | NA |
| omnijev4b | top1_drop10 | substitute | 0 | 0.0 | [0.000,0.000] | 0.0 |
| omnijev4b | top1_drop10 | text_only | 1 | 0.1 | [0.000,0.300] | 0.2 |
| omnijev4b | top1_drop10 | visual_only | 0 | 0.0 | [0.000,0.000] | 0.0 |
| omnijev4b | top1_drop10 | mixed_required | 4 | 0.4 | [0.100,0.700] | 0.8 |

### 3.2 Legacy 49-Video Post-Hoc Reference (`stage_ra1/kit/legacy/results/summary.csv`)

| model | rule | subset | videos | inputs | feasible | infeasible | invariant | nonmonotone | any_one | any_two | mixed_singletons | single_same_endpoint | single_same_stable | single_rep_stable | shorter_display | smaller_deletion_than_block | random_rep_with_block_expected_count | queries_adaptive | queries_block_first | queries_adaptive_feasible |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | top1 | A_LS_common | 49 | 196 | 113 | 83 | 81 | 2 | 85 | 7 | 10 | 3 | 2 | 97 | 95 | 27 | 91.667 | 3.8367 | 4.4592 | 5.9204 |
| unijev9b | top1 | A_E | 111 | 222 | 123 | 99 | 97 | 2 | 103 | 4 | 13 | 1 | 0 | 116 | 116 | 20 | 109.0 | 3.7838 | 4.3243 | 6.0244 |
| unijev9b | top1 | A_L | 57 | 114 | 63 | 51 | 50 | 1 | 47 | 3 | 7 | 3 | 2 | 56 | 54 | 15 | 52.0 | 3.7456 | 4.3158 | 5.9683 |
| unijev9b | top1 | A_S | 70 | 140 | 79 | 61 | 60 | 1 | 58 | 6 | 8 | 1 | 1 | 67 | 66 | 21 | 63.0 | 3.7786 | 4.3857 | 5.9241 |
| unijev9b | top1 | A_P | 70 | 140 | 73 | 67 | 66 | 2 | 55 | 3 | 9 | 4 | 3 | 67 | 64 | 18 | 61.0 | 3.6214 | 4.1286 | 6.0274 |
| unijev9b | top1 | B | 24 | 240 | 119 | 121 | 121 | 2 | 93 | 2 | 15 | 5 | 3 | 113 | 110 | 25 | 104.0 | 3.5083 | 3.975 | 6.0588 |
| unijev9b | top1 | C | 28 | 56 | 20 | 36 | 13 | 34 | 0 | 0 | 4 | 29 | 5 | 17 | 12 | 19 | 7.0 | 3.0536 | 3.1429 | 6.75 |
| unijev9b | top1_and_drop_lt_10pp | A_LS_common | 49 | 196 | 153 | 43 | 40 | 7 | 66 | 9 | 44 | 11 | 5 | 117 | 112 | 85 | 89.667 | 4.9643 | 5.6837 | 6.0784 |
| unijev9b | top1_and_drop_lt_10pp | A_E | 111 | 222 | 166 | 56 | 52 | 7 | 101 | 8 | 37 | 7 | 2 | 143 | 141 | 60 | 122.667 | 4.7748 | 5.4865 | 6.0482 |
| unijev9b | top1_and_drop_lt_10pp | A_L | 57 | 114 | 84 | 30 | 28 | 7 | 34 | 5 | 25 | 10 | 3 | 65 | 62 | 49 | 47.667 | 4.7719 | 5.4211 | 6.119 |
| unijev9b | top1_and_drop_lt_10pp | A_S | 70 | 140 | 110 | 30 | 28 | 4 | 50 | 8 | 27 | 5 | 3 | 81 | 78 | 59 | 65.333 | 4.9357 | 5.7143 | 6.0091 |
| unijev9b | top1_and_drop_lt_10pp | A_P | 70 | 140 | 105 | 35 | 34 | 3 | 51 | 7 | 24 | 9 | 6 | 82 | 76 | 52 | 65.0 | 4.8214 | 5.5 | 6.0952 |
| unijev9b | top1_and_drop_lt_10pp | B | 24 | 240 | 159 | 81 | 80 | 4 | 106 | 7 | 25 | 11 | 8 | 141 | 133 | 52 | 123.667 | 4.3708 | 4.975 | 6.0881 |
| unijev9b | top1_and_drop_lt_10pp | C | 28 | 56 | 28 | 28 | 3 | 41 | 0 | 0 | 3 | 44 | 9 | 20 | 11 | 28 | 7.333 | 3.8929 | 4 | 6.7857 |
| omnijev4b | top1 | A_LS_common | 49 | 196 | 113 | 83 | 80 | 8 | 78 | 5 | 18 | 8 | 4 | 101 | 99 | 32 | 91.0 | 3.898 | 4.4592 | 6.0265 |
| omnijev4b | top1 | A_E | 111 | 222 | 125 | 97 | 88 | 17 | 100 | 1 | 10 | 13 | 2 | 115 | 114 | 23 | 107.667 | 3.8423 | 4.3784 | 6.048 |
| omnijev4b | top1 | A_L | 57 | 114 | 63 | 51 | 49 | 5 | 45 | 3 | 8 | 6 | 3 | 58 | 56 | 15 | 51.667 | 3.7895 | 4.3158 | 6.0476 |
| omnijev4b | top1 | A_S | 70 | 140 | 81 | 59 | 56 | 9 | 53 | 2 | 12 | 10 | 3 | 69 | 67 | 24 | 61.333 | 3.9571 | 4.4714 | 6.1111 |
| omnijev4b | top1 | A_P | 70 | 140 | 78 | 62 | 58 | 7 | 55 | 1 | 11 | 8 | 2 | 69 | 69 | 19 | 62.333 | 3.8357 | 4.3429 | 6.0897 |
| omnijev4b | top1 | B | 24 | 240 | 128 | 112 | 106 | 9 | 96 | 1 | 13 | 16 | 10 | 122 | 112 | 31 | 106.667 | 3.7375 | 4.2 | 6.1328 |
| omnijev4b | top1 | C | 28 | 56 | 25 | 31 | 4 | 41 | 2 | 0 | 5 | 29 | 4 | 16 | 12 | 23 | 8.0 | 3.5357 | 3.6786 | 6.68 |
| omnijev4b | top1_and_drop_lt_10pp | A_LS_common | 49 | 196 | 157 | 39 | 34 | 15 | 80 | 7 | 34 | 15 | 4 | 121 | 121 | 65 | 103.0 | 5.0612 | 5.8061 | 6.0701 |
| omnijev4b | top1_and_drop_lt_10pp | A_E | 111 | 222 | 171 | 51 | 41 | 29 | 109 | 5 | 15 | 31 | 8 | 141 | 137 | 51 | 123.333 | 4.9234 | 5.6216 | 6.0936 |
| omnijev4b | top1_and_drop_lt_10pp | A_L | 57 | 114 | 88 | 26 | 23 | 9 | 48 | 4 | 17 | 7 | 0 | 67 | 69 | 34 | 58.333 | 4.8947 | 5.6316 | 6.0455 |
| omnijev4b | top1_and_drop_lt_10pp | A_S | 70 | 140 | 111 | 29 | 24 | 17 | 51 | 3 | 23 | 20 | 6 | 84 | 81 | 46 | 69.0 | 5.1 | 5.7571 | 6.1712 |
| omnijev4b | top1_and_drop_lt_10pp | A_P | 70 | 140 | 110 | 30 | 26 | 10 | 58 | 6 | 23 | 11 | 2 | 87 | 86 | 45 | 72.333 | 5 | 5.7143 | 6.0909 |
| omnijev4b | top1_and_drop_lt_10pp | B | 24 | 240 | 181 | 59 | 47 | 27 | 108 | 9 | 23 | 29 | 12 | 150 | 139 | 65 | 126.333 | 4.8792 | 5.525 | 6.1436 |
| omnijev4b | top1_and_drop_lt_10pp | C | 28 | 56 | 35 | 21 | 0 | 46 | 0 | 0 | 4 | 40 | 5 | 16 | 11 | 35 | 6.667 | 4.5536 | 4.75 | 6.6857 |

---

## 4. Table 3 — Controlled 3×3 Cross-Modal Experiment `C` (28 Videos)

### 4.1 Paired Primary Contrast: Conflicting (`CTF, CFT`) vs Aligned (`CTT, CFF`)

| model | rule | metric | n_videos | aligned_mean | conflict_mean | diff_conflict_minus_aligned | ci95 | p_boot_2sided |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | top1 | nonmonotone_rate | 28 | 0.0179 | 0.6429 | 0.625 | [0.4643,0.7857] | 0.0001 |
| unijev9b | top1 | ep1_fail_rate_all | 28 | 0.0179 | 0.4286 | 0.4107 | [0.2857,0.5357] | 0.0001 |
| unijev9b | top1_drop10 | nonmonotone_rate | 28 | 0.0357 | 0.6964 | 0.6607 | [0.5000,0.8036] | 0.0001 |
| unijev9b | top1_drop10 | ep1_fail_rate_all | 28 | 0.0357 | 0.5893 | 0.5536 | [0.4107,0.6964] | 0.0001 |
| omnijev4b | top1 | nonmonotone_rate | 28 | 0.0536 | 0.625 | 0.5714 | [0.4464,0.6964] | 0.0001 |
| omnijev4b | top1 | ep1_fail_rate_all | 28 | 0.0536 | 0.3571 | 0.3036 | [0.1607,0.4464] | 0.0001 |
| omnijev4b | top1_drop10 | nonmonotone_rate | 28 | 0.0893 | 0.5536 | 0.4643 | [0.3036,0.6250] | 0.0001 |
| omnijev4b | top1_drop10 | ep1_fail_rate_all | 28 | 0.0714 | 0.375 | 0.3036 | [0.1607,0.4464] | 0.0002 |

### 4.2 Full 9-Cell Matrix (`top1` Rule)

| model | cond | feasible | nonmono_n | nonmono_rate | endpoint1_n | stable1_n | ep1_fail_n | mean_R_feas | mean_D_feas | mean_extra_feas | mean_adaptive_q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | CTT | 12 | 0 | 0.0 | 0 | 0 | 0 | 1.0 | 3.0 | 2.0 | 3.143 |
| unijev9b | CTF | 9 | 18 | 0.6429 | 10 | 2 | 8 | 1.222 | 1.778 | 0.556 | 2.786 |
| unijev9b | CTN | 12 | 0 | 0.0 | 0 | 0 | 0 | 1.0 | 2.167 | 1.167 | 3.143 |
| unijev9b | CFT | 13 | 18 | 0.6429 | 20 | 4 | 16 | 1.231 | 1.692 | 0.462 | 3.714 |
| unijev9b | CFF | 21 | 1 | 0.0357 | 2 | 1 | 1 | 1.143 | 2.619 | 1.476 | 4.786 |
| unijev9b | CFN | 18 | 4 | 0.1429 | 3 | 2 | 1 | 1.111 | 1.889 | 0.778 | 4.286 |
| unijev9b | CNT | 12 | 0 | 0.0 | 9 | 9 | 0 | 1.0 | 1.417 | 0.417 | 3.5 |
| unijev9b | CNF | 16 | 6 | 0.2143 | 21 | 15 | 6 | 1.062 | 1.062 | 0.0 | 4.429 |
| unijev9b | CNN | 4 | 1 | 0.0357 | 1 | 0 | 1 | 1.25 | 2.75 | 1.5 | 1.679 |
| omnijev4b | CTT | 12 | 2 | 0.0714 | 3 | 1 | 2 | 1.0 | 2.667 | 1.667 | 3.25 |
| omnijev4b | CTF | 10 | 18 | 0.6429 | 16 | 8 | 8 | 1.3 | 1.3 | 0.0 | 3.143 |
| omnijev4b | CTN | 8 | 6 | 0.2143 | 4 | 0 | 4 | 1.0 | 2.125 | 1.125 | 2.464 |
| omnijev4b | CFT | 7 | 17 | 0.6071 | 16 | 4 | 12 | 1.143 | 1.429 | 0.286 | 2.429 |
| omnijev4b | CFF | 20 | 1 | 0.0357 | 6 | 5 | 1 | 1.05 | 2.45 | 1.4 | 4.75 |
| omnijev4b | CFN | 15 | 4 | 0.1429 | 1 | 0 | 1 | 1.067 | 2.133 | 1.067 | 3.714 |
| omnijev4b | CNT | 12 | 1 | 0.0357 | 12 | 11 | 1 | 1.0 | 1.083 | 0.083 | 3.571 |
| omnijev4b | CNF | 19 | 4 | 0.1429 | 19 | 18 | 1 | 1.105 | 1.105 | 0.0 | 5.071 |
| omnijev4b | CNN | 6 | 2 | 0.0714 | 5 | 3 | 2 | 1.167 | 1.5 | 0.333 | 2.25 |

---

## 5. Table 4 — Exact Search Efficiency & Fixed-Budget Coverage

### 5.1 Query Counts Across All 5 Exact Algorithms (`top1`, `seed=101`)

| model | view | n | feasible | exhaustive_mean | empty_first_mean | ordered_mean | endpoints_mean | adaptive_mean | saved_vs_endpoints_all | saved_vs_endpoints_feas | win_tie_loss | primary_p_holm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | T6 | 10 | 2 | 63.0 | 13.4 | 11.5 | 11.0 | 10.7 | 0.3 | 1.5 | 1/9/0 | NA |
| unijev9b | M6 | 10 | 3 | 63.0 | 19.6 | 15.6 | 15.6 | 16.0 | -0.4 | -1.333 | 1/8/1 | 0.62554 |
| unijev9b | X8 | 10 | 4 | 255.0 | 102.6 | 70.0 | 73.9 | 65.7 | 8.2 | 20.5 | 3/7/0 | NA |
| omnijev4b | T6 | 10 | 5 | 63.0 | 32.0 | 24.9 | 27.4 | 22.8 | 4.6 | 9.2 | 3/7/0 | NA |
| omnijev4b | M6 | 10 | 4 | 63.0 | 25.8 | 22.5 | 21.7 | 15.7 | 6.0 | 15.0 | 3/6/1 | 0.21898 |
| omnijev4b | X8 | 10 | 5 | 255.0 | 128.0 | 95.8 | 90.8 | 49.8 | 41.0 | 82.0 | 5/5/0 | NA |

### 5.2 Fixed-Budget Resolution & Feasible Optimal Coverage (`M6` & `X8`, `top1`)

| model | view | algo | budget | certified_optimal | certified_infeasible | unknown | total_resolved_rate | feasible_opt_coverage |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | M6 | endpoints | 4 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | endpoints | 8 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | endpoints | 16 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | endpoints | 32 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | endpoints | 63 | 3 | 7 | 0 | 1.0 | 1.0 |
| unijev9b | M6 | adaptive | 4 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | adaptive | 8 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | adaptive | 16 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | adaptive | 32 | 0 | 7 | 3 | 0.7 | 0.0 |
| unijev9b | M6 | adaptive | 63 | 3 | 7 | 0 | 1.0 | 1.0 |
| unijev9b | X8 | endpoints | 4 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 8 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 16 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 32 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 63 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 64 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 128 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | endpoints | 255 | 4 | 6 | 0 | 1.0 | 1.0 |
| unijev9b | X8 | adaptive | 4 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 8 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 16 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 32 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 63 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 64 | 0 | 6 | 4 | 0.6 | 0.0 |
| unijev9b | X8 | adaptive | 128 | 2 | 6 | 2 | 0.8 | 0.5 |
| unijev9b | X8 | adaptive | 255 | 4 | 6 | 0 | 1.0 | 1.0 |
| omnijev4b | M6 | endpoints | 4 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | endpoints | 8 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | endpoints | 16 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | endpoints | 32 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | endpoints | 63 | 4 | 6 | 0 | 1.0 | 1.0 |
| omnijev4b | M6 | adaptive | 4 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | adaptive | 8 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | adaptive | 16 | 0 | 6 | 4 | 0.6 | 0.0 |
| omnijev4b | M6 | adaptive | 32 | 1 | 6 | 3 | 0.7 | 0.25 |
| omnijev4b | M6 | adaptive | 63 | 4 | 6 | 0 | 1.0 | 1.0 |
| omnijev4b | X8 | endpoints | 4 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 8 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 16 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 32 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 63 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 64 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 128 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | endpoints | 255 | 5 | 5 | 0 | 1.0 | 1.0 |
| omnijev4b | X8 | adaptive | 4 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 8 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 16 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 32 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 63 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 64 | 0 | 5 | 5 | 0.5 | 0.0 |
| omnijev4b | X8 | adaptive | 128 | 5 | 5 | 0 | 1.0 | 1.0 |
| omnijev4b | X8 | adaptive | 255 | 5 | 5 | 0 | 1.0 | 1.0 |

---

## 6. Table 5 — Offline Attribution Baselines & 4 Method Ablations (`M6` & `T6`, `top1`)

### 6.1 Attribution & Display Baselines

| model | view | method | role | feasible_n | top1_stable_R_rate_feas | ep_pair_stable_rate_feas | mean_st_R_feas | mean_st_D_feas | queries_mean_all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | M6 | Random-1 (expectation, D=E) | simple_display | 3 | 0.1667 | NA | 1.0 | 6.0 | 0.0 |
| unijev9b | M6 | Earliest-1 (D=E) | simple_display | 3 | 0.0 | NA | 1.0 | 6.0 | 0.0 |
| unijev9b | M6 | LOO | single_del_score | 3 | 0.6667 | 1.0 | 1.333 | 3.0 | 6.0 |
| unijev9b | M6 | Visible-LCO | cluster_del_score | 3 | 0.6667 | 1.0 | 1.333 | 3.0 | 6.0 |
| unijev9b | M6 | Shapley | offline_full_cube | 3 | 0.6667 | 1.0 | 1.333 | 2.333 | 63.0 |
| unijev9b | M6 | Ridge | offline_full_cube | 3 | 0.6667 | 1.0 | 1.333 | 2.333 | 63.0 |
| unijev9b | M6 | Greedy-Shrink (stable) | heuristic_stable | 3 | NA | 1.0 | 1.333 | 2.333 | 13.8 |
| unijev9b | M6 | Adaptive Exact Search (Ours) | exact_optimal | 3 | NA | 1.0 | 1.333 | 2.0 | 16.0 |
| unijev9b | T6 | Random-1 (expectation, D=E) | simple_display | 2 | 0.0833 | NA | 1.0 | 6.0 | 0.0 |
| unijev9b | T6 | Earliest-1 (D=E) | simple_display | 2 | 0.0 | NA | 1.0 | 6.0 | 0.0 |
| unijev9b | T6 | LOO | single_del_score | 2 | 0.5 | 0.5 | 2.5 | 2.5 | 6.0 |
| unijev9b | T6 | Visible-LCO | cluster_del_score | 2 | 0.5 | 0.5 | 2.5 | 2.5 | 6.0 |
| unijev9b | T6 | Shapley | offline_full_cube | 2 | 0.5 | 0.5 | 2.5 | 2.5 | 63.0 |
| unijev9b | T6 | Ridge | offline_full_cube | 2 | 0.5 | 0.5 | 2.5 | 2.5 | 63.0 |
| unijev9b | T6 | Greedy-Shrink (stable) | heuristic_stable | 2 | NA | 1.0 | 1.5 | 3.0 | 9.7 |
| unijev9b | T6 | Adaptive Exact Search (Ours) | exact_optimal | 2 | NA | 1.0 | 1.5 | 2.5 | 10.7 |
| omnijev4b | M6 | Random-1 (expectation, D=E) | simple_display | 4 | 0.0417 | NA | 1.0 | 6.0 | 0.0 |
| omnijev4b | M6 | Earliest-1 (D=E) | simple_display | 4 | 0.0 | NA | 1.0 | 6.0 | 0.0 |
| omnijev4b | M6 | LOO | single_del_score | 4 | 0.25 | 0.5 | 4.0 | 5.0 | 6.0 |
| omnijev4b | M6 | Visible-LCO | cluster_del_score | 4 | 0.25 | 0.5 | 4.0 | 5.0 | 6.0 |
| omnijev4b | M6 | Shapley | offline_full_cube | 4 | 0.25 | 0.5 | 4.0 | 5.0 | 63.0 |
| omnijev4b | M6 | Ridge | offline_full_cube | 4 | 0.25 | 0.5 | 4.0 | 5.0 | 63.0 |
| omnijev4b | M6 | Greedy-Shrink (stable) | heuristic_stable | 4 | NA | 1.0 | 3.75 | 4.25 | 7.7 |
| omnijev4b | M6 | Adaptive Exact Search (Ours) | exact_optimal | 4 | NA | 1.0 | 3.75 | 4.25 | 15.7 |
| omnijev4b | T6 | Random-1 (expectation, D=E) | simple_display | 5 | 0.2667 | NA | 1.0 | 6.0 | 0.0 |
| omnijev4b | T6 | Earliest-1 (D=E) | simple_display | 5 | 0.2 | NA | 1.0 | 6.0 | 0.0 |
| omnijev4b | T6 | LOO | single_del_score | 5 | 0.6 | 0.6 | 1.8 | 3.4 | 6.0 |
| omnijev4b | T6 | Visible-LCO | cluster_del_score | 5 | 0.6 | 0.6 | 1.8 | 3.4 | 6.0 |
| omnijev4b | T6 | Shapley | offline_full_cube | 5 | 0.6 | 0.6 | 1.8 | 3.4 | 63.0 |
| omnijev4b | T6 | Ridge | offline_full_cube | 5 | 0.6 | 0.6 | 2.0 | 3.4 | 63.0 |
| omnijev4b | T6 | Greedy-Shrink (stable) | heuristic_stable | 5 | NA | 1.0 | 1.8 | 3.4 | 19.8 |
| omnijev4b | T6 | Adaptive Exact Search (Ours) | exact_optimal | 5 | NA | 1.0 | 1.8 | 3.4 | 22.8 |

### 6.2 Four Structural Ablations

| model | view | feasible_n | ours_mean_R | ours_mean_D | abl1_same_set_mean_len | abl1_same_set_extra_R | abl2_drop_nesting_mean_R | abl2_drop_nesting_mean_D | abl3_endpoint_only_fail_rate | abl4_ordered_queries | abl4_endpoints_queries | abl4_adaptive_queries |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | M6 | 3 | 1.333 | 2.0 | 2.0 | 0.667 | 1.333 | 2.0 | 0.3333 | 15.6 | 15.6 | 16.0 |
| unijev9b | T6 | 2 | 1.5 | 2.5 | 2.5 | 1.0 | 1.5 | 2.5 | 0.5 | 11.5 | 11.0 | 10.7 |
| omnijev4b | M6 | 4 | 3.75 | 4.25 | 4.25 | 0.5 | 3.75 | 1.75 | 0.75 | 22.5 | 21.7 | 15.7 |
| omnijev4b | T6 | 5 | 1.8 | 3.4 | 3.4 | 1.6 | 1.8 | 3.0 | 0.6 | 24.9 | 27.4 | 22.8 |

---

## 7. Table 6 — Scale Curve (`n=3,4,5,6,8`), Order Robustness & RQ3 Direction Audit

### 7.1 Nested Scale Curve (First 10 Videos, `top1`)

| model | n_slots | source_view | n_videos | feasible | nonmono_n | mean_R_feas | mean_D_feas | mean_extra_feas | exhaustive_q | endpoints_q | adaptive_q | saved_vs_endpoints |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | 3 | M6 | 10 | 1 | 0 | 1.0 | 3.0 | 2.0 | 7.0 | 1.6 | 1.5 | 0.1 |
| unijev9b | 4 | M6 | 10 | 2 | 0 | 1.0 | 3.0 | 2.0 | 15.0 | 3.5 | 3.1 | 0.4 |
| unijev9b | 5 | M6 | 10 | 2 | 1 | 1.0 | 3.0 | 2.0 | 31.0 | 5.7 | 5.1 | 0.6 |
| unijev9b | 6 | M6 | 10 | 3 | 5 | 1.333 | 2.0 | 0.667 | 63.0 | 15.6 | 16.0 | -0.4 |
| unijev9b | 8 | X8 | 10 | 4 | 5 | 1.75 | 3.5 | 1.75 | 255.0 | 73.9 | 65.7 | 8.2 |
| omnijev4b | 3 | M6 | 10 | 3 | 2 | 1.0 | 2.333 | 1.333 | 7.0 | 2.7 | 2.5 | 0.2 |
| omnijev4b | 4 | M6 | 10 | 3 | 4 | 2.0 | 2.333 | 0.333 | 15.0 | 4.6 | 4.2 | 0.4 |
| omnijev4b | 5 | M6 | 10 | 3 | 6 | 3.667 | 3.667 | 0.0 | 31.0 | 8.8 | 6.6 | 2.2 |
| omnijev4b | 6 | M6 | 10 | 4 | 7 | 3.75 | 4.25 | 0.5 | 63.0 | 21.7 | 15.7 | 6.0 |
| omnijev4b | 8 | X8 | 10 | 5 | 9 | 4.2 | 5.0 | 0.8 | 255.0 | 90.8 | 49.8 | 41.0 |

### 7.2 Evidence-Order Robustness (`seed=101` vs `seed=202`, First 10 Videos)

| model | view | n_videos | full_top1_agree | feasible_agree | both_feasible | opt_cost_agree_of_both_feas | rep_pair_exact_agree | family_opt_agree | mean_R_jaccard | mean_D_jaccard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | T6 | 10 | 8/10 | 7/10 | 0 | 0/0 | 0/0 | 0/0 | NA | NA |
| unijev9b | M6 | 10 | 8/10 | 8/10 | 2 | 1/2 | 1/2 | 1/2 | 0.75 | 0.667 |
| omnijev4b | T6 | 10 | 8/10 | 8/10 | 4 | 2/4 | 1/4 | 1/4 | 0.583 | 0.646 |
| omnijev4b | M6 | 10 | 8/10 | 8/10 | 2 | 1/2 | 0/2 | 0/2 | 0.55 | 0.5 |

### 7.3 RQ3 Direction & Error Audit (Gold Read Only After Search Frozen, Fixed Tie-Broken Optimal `D`)

| model | view | split | n | coverage_rate | acc_full | acc_after_del_D | net_acc_pp | fixed_errors | broken_correct | mean_delta_p_gold_feas | delta_p_ci95 | mean_delta_logp_gold_feas |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| unijev9b | T6 | all | 10 | 0.2 | 0.4 | 0.3 | -10.0 | 0 | 1 | 0.0341 | [-0.1138,0.1819] | 0.3721 |
| unijev9b | T6 | full_correct | 4 | 0.25 | 1.0 | 0.75 | -25.0 | 0 | 1 | -0.1138 | [-0.1138,-0.1138] | -0.2674 |
| unijev9b | T6 | full_wrong | 6 | 0.1667 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0.1819 | [0.1819,0.1819] | 1.0117 |
| unijev9b | M6 | all | 10 | 0.3 | 0.4 | 0.4 | 0.0 | 1 | 1 | 0.1685 | [-0.0819,0.4499] | 0.8143 |
| unijev9b | M6 | full_correct | 4 | 0.25 | 1.0 | 0.75 | -25.0 | 0 | 1 | -0.0819 | [-0.0819,-0.0819] | -0.185 |
| unijev9b | M6 | full_wrong | 6 | 0.3333 | 0.0 | 0.1667 | 16.67 | 1 | 0 | 0.2938 | [0.1376,0.4499] | 1.314 |
| unijev9b | X8 | all | 10 | 0.4 | 0.4 | 0.5 | 10.0 | 2 | 1 | 0.1477 | [-0.0570,0.3524] | 0.815 |
| unijev9b | X8 | full_correct | 4 | 0.25 | 1.0 | 0.75 | -25.0 | 0 | 1 | -0.1266 | [-0.1266,-0.1266] | -0.3026 |
| unijev9b | X8 | full_wrong | 6 | 0.5 | 0.0 | 0.3333 | 33.33 | 2 | 0 | 0.2391 | [0.0126,0.4499] | 1.1876 |
| omnijev4b | T6 | all | 10 | 0.5 | 0.3 | 0.4 | 10.0 | 2 | 1 | 0.1057 | [0.0057,0.2056] | 0.4301 |
| omnijev4b | T6 | full_correct | 3 | 0.3333 | 1.0 | 0.6667 | -33.33 | 0 | 1 | -0.0674 | [-0.0674,-0.0674] | -0.1618 |
| omnijev4b | T6 | full_wrong | 7 | 0.5714 | 0.0 | 0.2857 | 28.57 | 2 | 0 | 0.1489 | [0.0673,0.2306] | 0.5781 |
| omnijev4b | M6 | all | 10 | 0.4 | 0.3 | 0.4 | 10.0 | 2 | 1 | 0.0091 | [-0.2663,0.2440] | -0.0347 |
| omnijev4b | M6 | full_correct | 3 | 0.3333 | 1.0 | 0.6667 | -33.33 | 0 | 1 | -0.3887 | [-0.3887,-0.3887] | -1.2024 |
| omnijev4b | M6 | full_wrong | 7 | 0.4286 | 0.0 | 0.2857 | 28.57 | 2 | 0 | 0.1417 | [-0.0014,0.3258] | 0.3545 |
| omnijev4b | X8 | all | 10 | 0.5 | 0.3 | 0.4 | 10.0 | 2 | 1 | 0.0073 | [-0.2082,0.1759] | 0.0655 |
| omnijev4b | X8 | full_correct | 3 | 0.3333 | 1.0 | 0.6667 | -33.33 | 0 | 1 | -0.3887 | [-0.3887,-0.3887] | -1.2024 |
| omnijev4b | X8 | full_wrong | 7 | 0.5714 | 0.0 | 0.2857 | 28.57 | 2 | 0 | 0.1063 | [0.0262,0.2094] | 0.3824 |

---

## 8. Table 7 — Repeat Measurement Drift & Hash-Selected Illustrative Cases

### 8.1 Repeat Measurement Consistency (6 Videos × 4 Masks × 2 Repeats = 48 Pairs/Model)

| model | repeat_pairs | top1_agree | top1_agree_rate | mean_l1 | max_l1 |
| --- | --- | --- | --- | --- | --- |
| unijev9b | 48 | 48 | 1.0 | 0.0 | 0.0 |
| omnijev4b | 48 | 48 | 1.0 | 0.0 | 0.0 |

### 8.2 Deterministic Hash-Selected Illustrative Cases (`UniJev-9B`, `M6`, `top1`)

| category | model | videoID | qid | mix_state | feasible | nonmonotone | size_R | size_D | same | endpoints_q | adaptive_q | full_choice | gold | after_del_choice | p_gold_full | p_gold_after_D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| separation_R1_Dgt1 | unijev9b | 2Gg4OQo7-zA | 456-2 | visual_only | 1 | 1 | 1 | 3 | 3 | 47 | 53 | 3 | 0 | 1 | 0.1039 | 0.2415 |
| nonmonotone_M6 | unijev9b | 0ag_Qi5OEd0 | 522-1 | background | 0 | 1 | None | None | None | 1 | 1 | 1 | 1 | 1 | 0.4849 | 0.4849 |
| infeasible_background | unijev9b | 0ag_Qi5OEd0 | 522-1 | background | 0 | 1 | None | None | None | 1 | 1 | 1 | 1 | 1 | 0.4849 | 0.4849 |

---

## 9. Scope Boundaries & Reproducibility Artifacts

- **Frozen Kit Integrity**: `stage_ra1/kit/SHA256SUMS` is untouched. All newly generated outputs are checksummed in `results/ra1/RUN_SHA256SUMS`.
- **No End-to-End Speedup Claim**: Query savings are measured via exact offline replay of identical physical calls; actual single-call latencies (median/P95) are reported separately in Table 1.
- **No Universal Error-Identification Claim**: RQ3 explicitly reports both `fixed_errors` and `broken_correct` under the same deterministic representative `D` without ever using gold to break ties.
