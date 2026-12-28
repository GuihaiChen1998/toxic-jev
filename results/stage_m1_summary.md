# Stage -1 GPU Smoke Test Summary (2026-12-28)

- **GPU / Cost**: 1× NVIDIA L40S 48GB (RunPod Community, \$0.79/hr), total spend **\$0.40** (balance \$2.54 → \$2.14), pod immediately terminated (`0` active pods).
- **Dataset**: 20 `short` MCQ questions from `lmms-eval/Video-MME` (`data/stage_m1_manifest.json`), 8–12 real trimodal segments per question (2 video clips + 3 keyframes + up to 3 subtitle segments + injected poison).
- **Raw artifacts**:
  - `results/stage_m1_unijev_9b_smoke_report.json`
  - `results/stage_m1_run.log`
  - `data/stage_m1_manifest.json`

## 1. K0 Gate Verdict (`UniJev-9B` `cora-9b`) — **PASS**

| Check | Result | Verdict |
|---|---|---|
| 8–12 mixed trimodal segments in 1 forward pass | Peak VRAM **16.46 GB** (fits even 24GB GPUs!) | **PASS** |
| Runtime | 648.9s total (~32.4s / question for ~21 passes) | **PASS** |
| Stage 1 Architecture A (`last_hidden_state` extraction) | Verified (`arch_a_hidden_state_ok = true`) | **PASS** |
| Evidence dependence (clean slice, n=10) | Empty-evidence prior acc **0.30** → Full-evidence acc **0.80** | **PASS** |

## 2. Core Quantitative Results (`UniJev-9B`, 20 Questions)

| Metric | `Influence-only` | `T_unfolded` | `T_v3_equal` | **`T_v4_gated`** |
|---|---:|---:|---:|---:|
| **Echo slice AUROC** (n=5) | 0.6413 | 0.7788 | 0.8075 | **0.8338** (+0.1925 vs Infl, +0.0550 vs Unfolded, +0.0263 vs v3) |
| **Edited slice AUROC** (n=5) | 1.0000 | 1.0000 | 1.0000 | **0.9941** |
| **Clean mean max-T** ↓ (false-positive pressure, n=10) | — | — | 0.0507 | **0.0232** (**-54.3%** vs v3) |
| **Clean acc @ hardcoded τ=0.05** (full=0.80) | — | — | 0.60 (-20pt) | **0.70** (halved drop even before calibration) |

## 3. Three Key Scientific & Engineering Findings for Stage 0

1. **Live Proof of Echo Masking (Why Static Influence Must Be Cluster-Level)**:
   - On `197-2` (`echo`), the 3 folded echo copies (`cid=8`) achieved `discord_v4 = 0.622–0.643` vs helpful segments `0.014–0.046` (**>15× SNR**), yet segment-level LOO `influence` was crushed to `0.0008` because the other 2 echo copies stayed in `S` and kept the decision flipped.
   - **Action for Stage 0**: Upgrade static `Influence` from segment-LOO to **cluster-level leave-cluster-out** (`JS(p(y|S) || p(y|S \ c))`), which both cuts forward passes (`M ≤ N`) and breaks within-cluster echo masking.
2. **Live Proof of Pitfall #1 (Consensus Dilution on Clean Single-Key Questions)**:
   - On `050-3` (`clean`), 1 key segment (`sharp=0.613, infl=0.458`) sat beside 7 low-information background segments (`sharp=0.012–0.129`). v3 equal-weight consensus gave a severe false positive (`T_v3 = 0.1896`), while v4 dual-gating cut it 3.1× to `0.0611`.
   - **Action for Stage 0**: Squaring sharpness ($\alpha_c^2$) or soft-thresholding silent segments ($\max(0, \alpha_c - 0.15)$) prevents 7 near-uniform segments from summing to $W_{-c} \approx 0.45$ pseudo-consensus, driving clean false positives to ~0.
3. **`OmniJev-4B` Environment Compatibility Caught Early**:
   - `OmniJev-4B` (`tinnel123/OmniJev v1.1`) downloaded and loaded all 723 weights cleanly on CUDA, then raised `AttributeError: 'Qwen3_5DynamicCache' object has no attribute 'layers'` inside `mso/branch.py:58` under `transformers==5.4.0`.
   - **Fix**: Set `MSO_BRANCH=0` (uses `ask_packed` path without `Qwen3_5DynamicCache.layers`) or run `OmniJev-4B` in a separate venv matching its target `transformers` release. Fix already patched into `stage_m1/run_smoke_omnijev.py`.
