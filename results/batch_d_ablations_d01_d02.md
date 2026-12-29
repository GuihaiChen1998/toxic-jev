# Batch D01 + D02: v3 Double-Blind Ablation Matrix (5 Seeds) & Reward Proxy / Canonical GRPO Audit

> Evaluated on strictly video-ID-disjoint 420-item Train caches and 300-item Eval caches across 5 independent training seeds `[42, 101, 202, 303, 404]`, with inference-time collapse guard matched to training.

## UniJev-9B

### D02 — Reward Proxy vs. Exact Joint Subset Inference (`k_drop >= 2`)
- Multi-cluster subsets audited: **1134** | Prob JS MAE: **0.0525** (P90 `0.1413`) | Top-1 Exact Agreement: **76.5%** | Reward MAE: **0.0653** (Pearson $r = 0.9865$).

### D01 — 8 Single-Variable Ablations × 5 Seeds (Mean ± SD on Eval 300)

| Variant | AUROC | AUPRC | Clean FPR | Poison Recall | Vis Poison Rec | Txt Poison Rec | MS Poison Rec | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3_full` | 0.7625±0.0401 | 0.7612±0.0249 | 3.7±3.2% | 52.3±3.6% | 2.1±4.8% | 72.4±4.1% | 62.6±5.8% | cache_hit=72.0% |
| `warmstart_only` | 0.8358±0.0163 | 0.8229±0.0182 | 1.0±2.2% | 46.2±6.2% | 0.3±0.7% | 64.6±8.3% | 59.4±5.9% |  |
| `no_joint_reward` | 0.7974±0.0197 | 0.7883±0.0207 | 2.0±2.2% | 50.8±3.8% | 0.0±0.0% | 71.0±5.3% | 62.6±6.8% | cache_hit=75.8% |
| `no_folding` | 0.6909±0.1529 | 0.6546±0.2060 | 2.7±2.5% | 36.2±22.1% | 2.4±2.8% | 49.7±30.1% | 54.6±31.4% | cache_hit=24.3% |
| `no_cluster_size_feat` | 0.8330±0.0289 | 0.8314±0.0198 | 2.7±2.5% | 57.9±3.0% | 0.3±0.7% | 80.9±4.1% | 74.6±2.3% | cache_hit=76.7% |
| `struct_only_no_hidden` | 0.7757±0.0309 | 0.7521±0.0300 | 3.3±2.0% | 43.8±7.2% | 2.0±2.2% | 60.5±9.5% | 43.9±9.9% | cache_hit=83.8% |
| `hidden_only_no_struct` | 0.8351±0.0364 | 0.8189±0.0321 | 1.0±2.2% | 51.9±4.7% | 0.9±1.9% | 72.2±6.4% | 70.9±4.1% | cache_hit=77.1% |
| `grpo_canonical_multistep` | 0.7786±0.0388 | 0.7564±0.0434 | 4.7±3.8% | 57.7±3.4% | 8.5±7.1% | 77.3±2.6% | 66.3±4.5% | K_ppo=4, clip_frac=0.350 |

## OmniJev-4B

### D02 — Reward Proxy vs. Exact Joint Subset Inference (`k_drop >= 2`)
- Multi-cluster subsets audited: **835** | Prob JS MAE: **0.0940** (P90 `0.2488`) | Top-1 Exact Agreement: **67.0%** | Reward MAE: **0.1075** (Pearson $r = 0.9857$).

### D01 — 8 Single-Variable Ablations × 5 Seeds (Mean ± SD on Eval 300)

| Variant | AUROC | AUPRC | Clean FPR | Poison Recall | Vis Poison Rec | Txt Poison Rec | MS Poison Rec | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `v3_full` | 0.7699±0.0260 | 0.6659±0.0902 | 4.7±2.2% | 51.7±3.7% | 16.7±5.2% | 65.7±4.3% | 64.1±3.2% | cache_hit=75.7% |
| `warmstart_only` | 0.7947±0.0056 | 0.7698±0.0111 | 1.7±1.2% | 41.1±6.5% | 8.9±2.7% | 53.9±8.1% | 55.0±12.0% |  |
| `no_joint_reward` | 0.7796±0.0195 | 0.7016±0.0942 | 4.0±3.8% | 50.3±7.0% | 15.2±7.5% | 64.3±7.3% | 61.3±5.7% | cache_hit=66.8% |
| `no_folding` | 0.5179±0.0739 | 0.3541±0.0721 | 2.0±2.7% | 5.1±7.0% | 1.5±2.1% | 6.5±8.9% | 5.4±7.5% | cache_hit=71.2% |
| `no_cluster_size_feat` | 0.4745±0.0216 | 0.3070±0.0152 | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | cache_hit=86.4% |
| `struct_only_no_hidden` | 0.7755±0.0652 | 0.7248±0.0411 | 5.3±2.2% | 59.5±6.0% | 12.9±4.7% | 78.1±6.6% | 60.0±8.1% | cache_hit=77.2% |
| `hidden_only_no_struct` | 0.4907±0.0475 | 0.3156±0.0351 | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | 0.0±0.0% | cache_hit=86.3% |
| `grpo_canonical_multistep` | 0.8009±0.0160 | 0.7524±0.0126 | 10.0±2.9% | 54.1±3.1% | 14.2±0.7% | 70.1±4.2% | 64.1±2.4% | K_ppo=4, clip_frac=0.033 |
