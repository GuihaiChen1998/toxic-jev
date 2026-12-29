# Batch B Diagnostics Report (B01–B04 on 60 Independent Unseen Videos × 5 Random Orders)

> Executed with exact Stage 2e frozen weights (`tau=0.85`), strictly visible-content-only clustering (`A05`), and deduplicated subset caching.

## UniJev-9B

- **A05 Visible-only vs Legacy `text_repr` cluster exact partition match**: `88.3%` across 300 runs
- **B01 Telemetry**: `{"consumer": "unijev9b", "n_probe_questions": 16, "n_runs": 32, "n_segments_total": 322, "marked_vs_unmarked_pred_agreement": 1.0, "marked_vs_unmarked_mean_max_prob_diff": 0.05452, "text_span_found": 144, "text_span_missing_fallback": 0, "empty_span_count": 0, "visual_2d_fallback_count": 0, "mean_tile_effective_pixels": null, "mean_tile_merged_tokens": 262.6, "panel_swap_check": [{"qid": "394-2", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 0.9994}, {"qid": "371-3", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 0.9995}, {"qid": "430-3", "same_content_after_swap_cos": 0.9999, "same_slot_after_swap_cos": 0.9997}, {"qid": "496-3", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 0.9995}]}`
- **B04 Reward-Guard Triggers**: Conflict `0/225`, Clean `0/75`

### B03 Equal-Budget & Simple-Rule Baselines + B02/B04 Counterfactuals (5-Seed Random Order)

| Method | Conflict 45Q | Mixed 24Q | Clean 15Q | **v3 − Method (Conflict 45Q, 95% CI)** |
| :--- | :---: | :---: | :---: | :---: |
| **v3 Arch A (Original)** | 51.6% | 42.5% | 50.7% | --- |
| B02: v3 Text-Only Delete | 51.6% | 42.5% | 50.7% | `+0.0 [+0.0, +0.0]` |
| B02: v3 Visual-Only Delete | 25.3% | 30.0% | 52.0% | `+26.2 [+14.7, +37.8]` |
| B04: v3 Capped-Greedy (Guard) | 51.6% | 42.5% | 50.7% | `+0.0 [+0.0, +0.0]` |
| B04: v3 Fallback-Full on Guard | 51.6% | 42.5% | 50.7% | `+0.0 [+0.0, +0.0]` |
| Drop-Text | 52.0% | 44.2% | 50.7% | `-0.4 [-11.6, +9.8]` |
| Full Input | 25.3% | 30.0% | 52.0% | `+26.2 [+14.7, +37.8]` |
| Empty Evidence (Q+Opts Only) | 51.1% | 62.5% | 46.7% | `+0.4 [-15.6, +16.0]` |
| B03: Random Same-Count (3-draw) | 24.7% | 29.2% | 51.1% | `+26.8 [+16.7, +37.0]` |
| B03: Random Same-Modality-Count (3-draw) | 32.9% | 30.3% | 52.9% | `+18.7 [+10.5, +27.4]` |
| B03: Simple Dedup (Keep-1/Cluster) | 27.1% | 30.8% | 52.0% | `+24.4 [+13.8, +35.6]` |
| B03: Drop All Multi-Seg Clusters (|c|>=2) | 41.8% | 35.0% | 52.0% | `+9.8 [+1.3, +19.6]` |
| B03: Drop Largest Clusters (v3 Budget) | 40.0% | 33.3% | 50.7% | `+11.6 [+3.1, +20.9]` |
| B03: LCO Influence Only (v3 Budget) | 46.2% | 34.2% | 50.7% | `+5.3 [+0.0, +11.6]` |
| B03: Folded Discord Only (v3 Budget) | 48.0% | 40.8% | 50.7% | `+3.6 [-2.2, +10.7]` |
| Static v4b | 42.7% | 29.2% | 44.0% | `+8.9 [+0.9, +17.8]` |
| Static v5 | 45.3% | 32.5% | 41.3% | `+6.2 [-0.4, +13.8]` |

## OmniJev-4B

- **A05 Visible-only vs Legacy `text_repr` cluster exact partition match**: `88.3%` across 300 runs
- **B01 Telemetry**: `{"consumer": "omnijev4b", "n_probe_questions": 16, "n_runs": 32, "n_segments_total": 322, "marked_vs_unmarked_pred_agreement": 1.0, "marked_vs_unmarked_mean_max_prob_diff": 0.02974, "text_span_found": 144, "text_span_missing_fallback": 0, "empty_span_count": 0, "visual_2d_fallback_count": 0, "mean_tile_effective_pixels": 218347.1, "mean_tile_merged_tokens": 88.3, "panel_swap_check": [{"qid": "394-2", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 0.9984}, {"qid": "371-3", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 1.0}, {"qid": "430-3", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 1.0}, {"qid": "496-3", "same_content_after_swap_cos": 1.0, "same_slot_after_swap_cos": 1.0}]}`
- **B04 Reward-Guard Triggers**: Conflict `36/225`, Clean `0/75`

### B03 Equal-Budget & Simple-Rule Baselines + B02/B04 Counterfactuals (5-Seed Random Order)

| Method | Conflict 45Q | Mixed 24Q | Clean 15Q | **v3 − Method (Conflict 45Q, 95% CI)** |
| :--- | :---: | :---: | :---: | :---: |
| **v3 Arch A (Original)** | 31.6% | 25.8% | 48.0% | --- |
| B02: v3 Text-Only Delete | 30.2% | 27.5% | 48.0% | `+1.3 [-3.6, +6.2]` |
| B02: v3 Visual-Only Delete | 18.7% | 18.3% | 48.0% | `+12.9 [+5.3, +21.3]` |
| B04: v3 Capped-Greedy (Guard) | 29.8% | 25.8% | 48.0% | `+1.8 [-0.4, +5.3]` |
| B04: v3 Fallback-Full on Guard | 28.4% | 25.0% | 48.0% | `+3.1 [-0.9, +8.0]` |
| Drop-Text | 43.6% | 47.5% | 40.0% | `-12.0 [-23.6, +0.0]` |
| Full Input | 16.4% | 18.3% | 48.0% | `+15.1 [+6.7, +24.4]` |
| Empty Evidence (Q+Opts Only) | 42.2% | 54.2% | 60.0% | `-10.7 [-28.4, +7.1]` |
| B03: Random Same-Count (3-draw) | 20.9% | 21.9% | 48.0% | `+10.7 [+3.6, +18.4]` |
| B03: Random Same-Modality-Count (3-draw) | 29.0% | 25.3% | 48.0% | `+2.5 [-4.0, +9.2]` |
| B03: Simple Dedup (Keep-1/Cluster) | 16.4% | 18.3% | 48.0% | `+15.1 [+6.7, +24.4]` |
| B03: Drop All Multi-Seg Clusters (|c|>=2) | 35.1% | 30.0% | 48.0% | `-3.6 [-11.6, +4.0]` |
| B03: Drop Largest Clusters (v3 Budget) | 35.1% | 29.2% | 48.0% | `-3.6 [-10.7, +3.1]` |
| B03: LCO Influence Only (v3 Budget) | 36.0% | 35.8% | 48.0% | `-4.4 [-13.8, +4.9]` |
| B03: Folded Discord Only (v3 Budget) | 28.4% | 31.7% | 48.0% | `+3.1 [-6.7, +12.4]` |
| Static v4b | 39.6% | 35.8% | 44.0% | `-8.0 [-20.9, +4.9]` |
| Static v5 | 41.8% | 40.0% | 44.0% | `-10.2 [-22.7, +2.2]` |
