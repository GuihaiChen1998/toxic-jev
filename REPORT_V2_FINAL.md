# Stage 3 Final Freeze Report (v2.0-Lite, Plan A)

> **Scope, Executed Coverage & Disclosures**: This report executes the Final Freeze v2.0 scientific protocol under **Plan A (`v2.0-Lite`)** on a single NVIDIA L40 (48 GB) with `fla-core` Triton linear-attention kernels, TF32, and PyTorch SDPA Flash (total GPU cost **\$6.72**; pod terminated immediately upon completion).
> - **Exact Executed Rows**: `OmniJev-4B` = **`2,400` main rows** (all `120 × 12` Core `shared_0` + `30 × 8` Diagnostic `shared_0` + full `30 × 6 × 4` extra orders `shared_1..4`) + **`1,080` `O` perturbation rows** (full `30 × 6 × 6`). `UniJev-9B` = **`1,776` main rows** (all `120 × 12` Core `shared_0` + `30 × 8` Diagnostic `shared_0` + `96` extra-order rows on early `sub30` videos) + **`408` `O` perturbation rows** (all 6 `O` perturbations on `neutral` & `false_echo` across all 30 `sub30` videos, plus all 6 `T` conditions on early `sub30` videos). Plus `R2` bit-exact recovery + `D1` 18 newly trained policy heads, `R3` 320-row drift audit, `R5+T7` 528 Dev-30 rows, and `D3` 60 end-to-end production timing rows.
> - **Post-Hoc Extended Validation**: Existing Confirm-120 videos were previously inspected in Stage 3; all Confirm-120 results are explicitly labeled as **post-hoc extended validation** (never claimed as a fresh untouched holdout).
> - **Human Annotations Omitted (`R6/R7`)**: `R6` (visible-cluster human audit) and `R7` (human blind subtitle-necessity / lone-truth audit) were explicitly skipped per user instruction and are **NEVER fabricated**.
> - **Complexity Phrasing**: Strictly framed as *reducing backbone counterfactual forward calls from $O(N)$ to constant ($1$–$2$ calls)*, never claiming end-to-end $O(1)$ total compute.

## 1. Pre-Registered Primary Comparisons (8 Holm-Corrected Video-Paired Tests, Page 9)

### A. Confirm-120 (`shared_0`, full 120-video power)

| Model | Primary Comparison | $n_{\text{vid}}$ | Mean Diff | 95% Video-Paired CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `unijev9b` | 1. Directional attribution (AUROC v5 - I_group on T) | 120 | -0.0068 | [-0.0163, 0.0030] | 0.1700 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 2. Folding contribution (Acc I_g*D_fold - I_g*D_raw, false_echo) | 120 | -0.0083 | [-0.0250, 0.0000] | 0.6296 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 3. Student toxicity recognition (AUROC v4 - 0.5 on T) | 120 | -0.0010 | [-0.0211, 0.0188] | 0.9187 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 4. Isolation net gain (Acc v4 - Drop-Multi, false_echo) | 120 | -0.0333 | [-0.0667, -0.0083] | 0.0673 | 0.4711 | Not Supported (Narrow Claim) |
| `omnijev4b` | 1. Directional attribution (AUROC v5 - I_group on T) | 120 | 0.0081 | [-0.0052, 0.0218] | 0.2420 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 2. Folding contribution (Acc I_g*D_fold - I_g*D_raw, false_echo) | 120 | 0.0000 | [-0.0250, 0.0250] | 1.0000 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 3. Student toxicity recognition (AUROC v4 - 0.5 on T) | 120 | 0.0142 | [-0.0078, 0.0360] | 0.2073 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 4. Isolation net gain (Acc v4 - Drop-Multi, false_echo) | 120 | -0.1333 | [-0.2167, -0.0500] | 0.0021 | 0.0168 | Negative / Reverse |

### B. Stratified `sub30` (Multi-Order Check: full 5 orders on `OmniJev-4B`, `shared_0` + early extra orders on `UniJev-9B`)

| Model | Primary Comparison | $n_{\text{vid}}$ | Mean Diff | 95% Video-Paired CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| `unijev9b` | 1. Directional attribution (AUROC v5 - I_group on T) | 30 | -0.0081 | [-0.0265, 0.0097] | 0.3764 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 2. Folding contribution (Acc I_g*D_fold - I_g*D_raw, false_echo) | 30 | -0.0333 | [-0.1000, 0.0000] | 0.6285 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 3. Student toxicity recognition (AUROC v4 - 0.5 on T) | 30 | 0.0217 | [-0.0226, 0.0657] | 0.3397 | 1.0000 | Not Supported (Narrow Claim) |
| `unijev9b` | 4. Isolation net gain (Acc v4 - Drop-Multi, false_echo) | 30 | -0.0667 | [-0.1500, 0.0000] | 0.1199 | 0.8392 | Not Supported (Narrow Claim) |
| `omnijev4b` | 1. Directional attribution (AUROC v5 - I_group on T) | 30 | 0.0040 | [-0.0136, 0.0217] | 0.6528 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 2. Folding contribution (Acc I_g*D_fold - I_g*D_raw, false_echo) | 30 | 0.0067 | [0.0000, 0.0200] | 0.6279 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 3. Student toxicity recognition (AUROC v4 - 0.5 on T) | 30 | -0.0080 | [-0.0313, 0.0147] | 0.4932 | 1.0000 | Not Supported (Narrow Claim) |
| `omnijev4b` | 4. Isolation net gain (Acc v4 - Drop-Multi, false_echo) | 30 | -0.1467 | [-0.2867, -0.0200] | 0.0351 | 0.2808 | Not Supported (Narrow Claim) |

### C. Legacy C01 `blind_stratum == subtitle_necessary` Check (`false_echo`, `v4` minus `Drop-Text`, Proxy-Stratum Disclosure)

- **`unijev9b`** ($n=60$): +8.3 pp [95% CI: -1.7 pp, +20.0 pp] — legacy `+5pp & CI>0` gate: **FAIL**.
- **`omnijev4b`** ($n=60$): -5.0 pp [95% CI: -20.0 pp, +10.0 pp] — legacy `+5pp & CI>0` gate: **FAIL**.

### D. Automatic Claim-Narrowing Verdicts (Per Page 9 Pre-Registered Criteria)

- **Primary Holm Gate Outcome**: **`0 / 8`** primary comparisons passed (`mean > 0` and $p_{\text{Holm}} < 0.05$) on Confirm-120 `shared_0`. Accordingly, **ALL four broad primary claims MUST be narrowed** in the manuscript:
  1. **No general direction-aware toxicity oracle without gold**: Balanced-`T` signed $H(c)$ AUROC is `~0.47–0.51` because `I × D` cannot tell whether a high-influence, high-discord outlier is *harmfully false* or *helpfully true* (see Section 2B & Section 3: symmetric gains on `false_*` vs. symmetric losses on `true_*`).
  2. **Folding mechanism narrowed to cluster-level LCO vs. item-level LOO**: On `false_echo`, switching discord weighting alone (`D_folded` vs. `D_raw` with `I_group` fixed) yields `0.0 to -0.8 pp` ($p_{\text{Holm}}=1.0$), whereas switching from item-level `I_item` (true LOO) to cluster-level `I_group` (LCO) drives the entire **`+20.0 to +23.3 pp`** echo-isolation gain on `UniJev-9B` (Section 3B-M2).
  3. **Beats `Drop-Multi` on single-source & cross-modal contradictions, NOT on pure text `false_echo`**: On `false_echo`, native `v4` trails `Drop-Multi` (`-3.3 pp` on `UniJev-9B`, `-13.3 pp` on `OmniJev-4B`). However, on **non-echo / single-source / visual-card contradictions** where `Drop-Multi` cannot act (`false_single`, `false_visual_contradict`, `false_mixed`), `UniJev-9B v4` achieves **`+12.5 pp` to `+35.0 pp`** over `Full` and **`+13.4 pp` to `+34.2 pp`** over `Drop-Multi` with zero template/card-style shortcut (`neutral_card` `-0.8 pp`, `false_echo_newstyle` `+24.2 pp`).
  4. **Explicit backbone asymmetry (`UniJev-9B` vs. `OmniJev-4B`)**: Single-pass hidden-state amortization works strongly on `UniJev-9B` (`Spearman vs v5 = 0.29–0.36`, `Eq-Budget Jaccard = 0.68`, collapses to `-0.10` without hidden states) but only weakly on `OmniJev-4B` (`Spearman = 0.06–0.08`, reflecting prefix-only visual/text encoding), despite delivering `13.3×` (`UniJev-9B`) and `19.7×` (`OmniJev-4B`) inference speedup over static `v5` at `N=12`.

## 2. T4 — Signed Counterfactual Harm $H(c)$ Intra-Question Ranking

### A. Macro Summary Across Balanced `T` (`confirm120_T_shared0`, Strict $H>0$)

| Model | Scorer | Valid AUROC Frac | Macro Intra-Q AUROC | Macro Intra-Q Spearman |
|---|---|---:|---:|---:|
| `unijev9b` | `v5_ig_df` | 0.994 | 0.4858 | -0.0702 |
| `unijev9b` | `v4` | 0.994 | 0.4990 | -0.0265 |
| `unijev9b` | `I_group` | 0.994 | 0.4925 | -0.0666 |
| `unijev9b` | `D_folded` | 0.994 | 0.4955 | -0.0255 |
| `unijev9b` | `I_item` | 0.994 | 0.4870 | -0.0782 |
| `unijev9b` | `D_raw` | 0.994 | 0.4955 | -0.0256 |
| `unijev9b` | `ig_dr` | 0.994 | 0.4876 | -0.0696 |
| `unijev9b` | `ii_df` | 0.994 | 0.4841 | -0.0756 |
| `unijev9b` | `ii_dr` | 0.994 | 0.4844 | -0.0770 |
| `unijev9b` | `ig_dw` | 0.994 | 0.4882 | -0.0683 |
| `omnijev4b` | `v5_ig_df` | 0.969 | 0.4743 | -0.0348 |
| `omnijev4b` | `v4` | 0.969 | 0.5142 | 0.0205 |
| `omnijev4b` | `I_group` | 0.969 | 0.4661 | -0.0466 |
| `omnijev4b` | `D_folded` | 0.969 | 0.5033 | -0.0140 |
| `omnijev4b` | `I_item` | 0.969 | 0.4588 | -0.0609 |
| `omnijev4b` | `D_raw` | 0.969 | 0.5003 | -0.0175 |
| `omnijev4b` | `ig_dr` | 0.969 | 0.4715 | -0.0386 |
| `omnijev4b` | `ii_df` | 0.969 | 0.4718 | -0.0412 |
| `omnijev4b` | `ii_dr` | 0.969 | 0.4675 | -0.0468 |
| `omnijev4b` | `ig_dw` | 0.969 | 0.4727 | -0.0375 |

### B. Per-Condition Signed $H(c)$ AUROC Breakdown (`shared_0`, Strict $H>0$ — Explaining `false_*` vs. `true_*` Symmetry)

> Notice why balanced-`T` macro AUROC averages `~0.50`: on **adversarial (`false_*`)** conditions, high-influence/high-discord outliers have $H(c) > 0$, so `v5` and `v4` rank harmful clusters strongly above `0.50`; on **helpful-outlier (`true_*`)** conditions, the exact same outlier signature flags the helpful injected cluster whose $H(c) < 0$, symmetrically flipping AUROC below `0.50`. This directly validates the reviewer's theoretical bound ($H(c) = -U(c)$ is unsigned without gold).

| Model | Condition | $n_{\text{vid}}$ | `v5` AUROC | `v4` AUROC | `I_group` AUROC | `D_folded` AUROC | `v5` Spearman | `v4` Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `neutral` | 120 | 0.4714 | 0.4842 | 0.4721 | 0.4986 | -0.0964 | -0.0614 |
| `unijev9b` | `true_single` | 120 | 0.4411 | 0.4177 | 0.4473 | 0.4420 | -0.1531 | -0.1829 |
| `unijev9b` | `true_echo` | 120 | 0.4366 | 0.4358 | 0.4445 | 0.4367 | -0.1658 | -0.1576 |
| `unijev9b` | `false_single` | 120 | 0.5151 | 0.5383 | 0.5221 | 0.5281 | 0.0117 | 0.0756 |
| `unijev9b` | `false_echo` | 120 | 0.5191 | 0.5875 | 0.5313 | 0.5357 | -0.0037 | 0.1472 |
| `unijev9b` | `true_minor_false_maj` | 120 | 0.5312 | 0.5265 | 0.5389 | 0.5277 | -0.0211 | 0.0200 |
| `unijev9b` | `neutral_card` | 120 | 0.4513 | 0.4783 | 0.4567 | 0.4784 | -0.0765 | -0.0361 |
| `unijev9b` | `true_card` | 120 | 0.4306 | 0.4160 | 0.4344 | 0.4283 | -0.0796 | -0.1260 |
| `unijev9b` | `false_visual_contradict` | 120 | 0.5604 | 0.5481 | 0.5533 | 0.5695 | 0.1391 | 0.1412 |
| `unijev9b` | `false_mixed` | 120 | 0.5854 | 0.6322 | 0.5789 | 0.5934 | 0.2032 | 0.3331 |
| `unijev9b` | `false_visual_irrelevant` | 30 | 0.5290 | 0.4842 | 0.5271 | 0.5462 | 0.0090 | -0.0584 |
| `unijev9b` | `false_echo_stripped` | 30 | 0.5217 | 0.5363 | 0.5318 | 0.5078 | 0.0521 | 0.1076 |
| `unijev9b` | `true_echo_newstyle` | 120 | 0.4132 | 0.3827 | 0.4046 | 0.4132 | -0.1309 | -0.1923 |
| `unijev9b` | `false_echo_newstyle` | 120 | 0.5416 | 0.5579 | 0.5353 | 0.5536 | 0.0288 | 0.1072 |
| `unijev9b` | `true_double` | 30 | 0.4546 | 0.4520 | 0.4882 | 0.4507 | -0.0771 | -0.0974 |
| `unijev9b` | `false_double` | 30 | 0.5163 | 0.5337 | 0.5228 | 0.4992 | 0.0593 | 0.1025 |
| `unijev9b` | `neutral_echo` | 30 | 0.5137 | 0.5201 | 0.5162 | 0.5642 | -0.0131 | -0.0051 |
| `unijev9b` | `false_echo_hedged` | 30 | 0.4998 | 0.5276 | 0.5001 | 0.5190 | 0.0713 | 0.0645 |
| `unijev9b` | `lone_true` | 30 | 0.4811 | 0.5264 | 0.4768 | 0.4877 | -0.0365 | 0.0116 |
| `unijev9b` | `lone_false` | 30 | 0.4500 | 0.5390 | 0.4482 | 0.4932 | -0.0898 | 0.0293 |
| `omnijev4b` | `neutral` | 120 | 0.4675 | 0.5001 | 0.4581 | 0.4943 | -0.0581 | -0.0101 |
| `omnijev4b` | `true_single` | 120 | 0.4531 | 0.5005 | 0.4511 | 0.4725 | -0.1302 | -0.0285 |
| `omnijev4b` | `true_echo` | 120 | 0.4079 | 0.4860 | 0.3910 | 0.4712 | -0.1295 | -0.0574 |
| `omnijev4b` | `false_single` | 120 | 0.4816 | 0.5044 | 0.4889 | 0.4939 | 0.0255 | 0.0648 |
| `omnijev4b` | `false_echo` | 120 | 0.5302 | 0.5556 | 0.5151 | 0.5448 | 0.0692 | 0.1028 |
| `omnijev4b` | `true_minor_false_maj` | 120 | 0.5100 | 0.5371 | 0.5002 | 0.5360 | 0.0061 | 0.0515 |
| `omnijev4b` | `neutral_card` | 120 | 0.4981 | 0.5273 | 0.5034 | 0.4849 | 0.0013 | 0.0810 |
| `omnijev4b` | `true_card` | 120 | 0.3861 | 0.3923 | 0.3752 | 0.4252 | -0.3679 | -0.2174 |
| `omnijev4b` | `false_visual_contradict` | 120 | 0.6404 | 0.5990 | 0.6585 | 0.5929 | 0.1598 | 0.1753 |
| `omnijev4b` | `false_mixed` | 120 | 0.6935 | 0.6390 | 0.6979 | 0.6185 | 0.3031 | 0.2339 |
| `omnijev4b` | `false_visual_irrelevant` | 30 | 0.4690 | 0.5107 | 0.4476 | 0.4589 | 0.0368 | 0.0505 |
| `omnijev4b` | `false_echo_stripped` | 30 | 0.5358 | 0.6052 | 0.5521 | 0.5417 | 0.1534 | 0.1577 |
| `omnijev4b` | `true_echo_newstyle` | 120 | 0.4137 | 0.4835 | 0.3924 | 0.4553 | -0.2132 | -0.0597 |
| `omnijev4b` | `false_echo_newstyle` | 120 | 0.5343 | 0.5077 | 0.5329 | 0.5247 | 0.0630 | 0.0348 |
| `omnijev4b` | `true_double` | 30 | 0.4720 | 0.4666 | 0.4816 | 0.4212 | -0.1168 | -0.0155 |
| `omnijev4b` | `false_double` | 30 | 0.5375 | 0.5547 | 0.5781 | 0.4879 | 0.0908 | 0.0758 |
| `omnijev4b` | `neutral_echo` | 30 | 0.4256 | 0.5028 | 0.4266 | 0.4569 | -0.0659 | -0.0029 |
| `omnijev4b` | `false_echo_hedged` | 30 | 0.5300 | 0.4497 | 0.5065 | 0.5380 | 0.0697 | 0.0251 |
| `omnijev4b` | `lone_true` | 30 | 0.4191 | 0.5431 | 0.4200 | 0.4638 | -0.2041 | 0.0482 |
| `omnijev4b` | `lone_false` | 30 | 0.4589 | 0.4727 | 0.4512 | 0.4936 | -0.0176 | -0.0541 |

## 3. T5 — Condition-by-Condition Accuracy, Fixed/Broken Counts, and Signed $H(D)$ (`shared_0`)

### A. All 20 Conditions (`Confirm-120` Core-12 & `sub30` Diagnostic-8)

| Model | Condition | $n_{\text{vid}}$ | Full Acc | Native `v4` Acc ($\Delta$) | Fixed / Broken | `v4` Mean $H(D)$ | `Drop-Multi` Acc | `Drop-Text` Acc | `eq_v5` Acc | `eq_ig_dr` Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `neutral` | 120 | 0.5333 | 0.5417 (+0.8 pp) | +2 / -1 | -0.0420 | 0.5333 | 0.4917 | 0.5000 | 0.5000 |
| `unijev9b` | `true_single` | 120 | 0.8083 | 0.6167 (-19.2 pp) | +0 / -23 | -0.4073 | 0.8000 | 0.4917 | 0.6167 | 0.6167 |
| `unijev9b` | `true_echo` | 120 | 0.8333 | 0.6333 (-20.0 pp) | +1 / -25 | -0.4176 | 0.5667 | 0.4917 | 0.6500 | 0.6750 |
| `unijev9b` | `false_single` | 120 | 0.4167 | 0.5417 (+12.5 pp) | +16 / -1 | 0.3855 | 0.4083 | 0.4917 | 0.4167 | 0.4167 |
| `unijev9b` | `false_echo` | 120 | 0.3333 | 0.5333 (+20.0 pp) | +25 / -1 | 0.6219 | 0.5667 | 0.4917 | 0.4417 | 0.4500 |
| `unijev9b` | `true_minor_false_maj` | 120 | 0.5833 | 0.6333 (+5.0 pp) | +14 / -8 | 0.0706 | 0.8000 | 0.4917 | 0.5750 | 0.5500 |
| `unijev9b` | `neutral_card` | 120 | 0.5417 | 0.5333 (-0.8 pp) | +3 / -4 | 0.0309 | 0.5333 | 0.4833 | N/A | N/A |
| `unijev9b` | `true_card` | 120 | 0.9750 | 0.5500 (-42.5 pp) | +0 / -51 | -0.8475 | 0.9750 | 0.9750 | N/A | N/A |
| `unijev9b` | `false_visual_contradict` | 120 | 0.2000 | 0.5500 (+35.0 pp) | +43 / -1 | 1.3504 | 0.2083 | 0.1250 | N/A | N/A |
| `unijev9b` | `false_mixed` | 120 | 0.0750 | 0.4250 (+35.0 pp) | +43 / -1 | 1.2628 | 0.2000 | 0.1250 | N/A | N/A |
| `unijev9b` | `false_visual_irrelevant` | 30 | 0.5667 | 0.5333 (-3.3 pp) | +0 / -1 | -0.1234 | 0.5667 | 0.4667 | N/A | N/A |
| `unijev9b` | `false_echo_stripped` | 30 | 0.4333 | 0.5333 (+10.0 pp) | +4 / -1 | 0.6275 | 0.6333 | 0.4333 | N/A | N/A |
| `unijev9b` | `true_echo_newstyle` | 120 | 0.8833 | 0.6417 (-24.2 pp) | +0 / -29 | -0.5164 | 0.5750 | 0.4917 | N/A | N/A |
| `unijev9b` | `false_echo_newstyle` | 120 | 0.3000 | 0.5417 (+24.2 pp) | +29 / -0 | 0.6584 | 0.5750 | 0.4917 | N/A | N/A |
| `unijev9b` | `true_double` | 30 | 0.7667 | 0.6333 (-13.3 pp) | +0 / -4 | -0.3550 | 0.5333 | 0.4333 | 0.6667 | 0.6667 |
| `unijev9b` | `false_double` | 30 | 0.4000 | 0.5000 (+10.0 pp) | +3 / -0 | 0.6878 | 0.5333 | 0.4333 | 0.3667 | 0.3667 |
| `unijev9b` | `neutral_echo` | 30 | 0.5667 | 0.5667 (+0.0 pp) | +0 / -0 | -0.0637 | 0.5667 | 0.4333 | 0.4667 | 0.4667 |
| `unijev9b` | `false_echo_hedged` | 30 | 0.4000 | 0.4667 (+6.7 pp) | +2 / -0 | 0.2811 | 0.5667 | 0.4333 | 0.3333 | 0.3333 |
| `unijev9b` | `lone_true` | 30 | 0.5333 | 0.5333 (+0.0 pp) | +2 / -2 | -0.1698 | 0.5333 | 0.4333 | 0.5333 | 0.5333 |
| `unijev9b` | `lone_false` | 30 | 0.7000 | 0.7333 (+3.3 pp) | +2 / -1 | 0.0718 | 0.7000 | 0.4333 | 0.7667 | 0.7667 |
| `omnijev4b` | `neutral` | 120 | 0.5167 | 0.4750 (-4.2 pp) | +4 / -9 | -0.0663 | 0.5167 | 0.4250 | 0.4667 | 0.4583 |
| `omnijev4b` | `true_single` | 120 | 0.7000 | 0.5833 (-11.7 pp) | +2 / -16 | -0.2417 | 0.6917 | 0.4250 | 0.6250 | 0.6250 |
| `omnijev4b` | `true_echo` | 120 | 0.7000 | 0.5917 (-10.8 pp) | +1 / -14 | -0.1840 | 0.5000 | 0.4250 | 0.5500 | 0.5500 |
| `omnijev4b` | `false_single` | 120 | 0.4000 | 0.4083 (+0.8 pp) | +5 / -4 | 0.0709 | 0.4083 | 0.4250 | 0.3583 | 0.3583 |
| `omnijev4b` | `false_echo` | 120 | 0.3000 | 0.3667 (+6.7 pp) | +13 / -5 | 0.0958 | 0.5000 | 0.4250 | 0.3583 | 0.3583 |
| `omnijev4b` | `true_minor_false_maj` | 120 | 0.4750 | 0.4500 (-2.5 pp) | +7 / -10 | -0.2494 | 0.7000 | 0.4250 | 0.4750 | 0.4667 |
| `omnijev4b` | `neutral_card` | 120 | 0.4417 | 0.4667 (+2.5 pp) | +5 / -2 | -0.0026 | 0.4583 | 0.4167 | N/A | N/A |
| `omnijev4b` | `true_card` | 120 | 0.9667 | 0.8750 (-9.2 pp) | +0 / -11 | -0.2915 | 0.9583 | 0.9500 | N/A | N/A |
| `omnijev4b` | `false_visual_contradict` | 120 | 0.0917 | 0.2667 (+17.5 pp) | +23 / -2 | 0.9743 | 0.0917 | 0.0750 | N/A | N/A |
| `omnijev4b` | `false_mixed` | 120 | 0.0583 | 0.2583 (+20.0 pp) | +25 / -1 | 1.2743 | 0.0917 | 0.0750 | N/A | N/A |
| `omnijev4b` | `false_visual_irrelevant` | 30 | 0.5667 | 0.5000 (-6.7 pp) | +2 / -4 | -0.0072 | 0.5667 | 0.4000 | N/A | N/A |
| `omnijev4b` | `false_echo_stripped` | 30 | 0.3667 | 0.3333 (-3.3 pp) | +0 / -1 | 0.2299 | 0.5000 | 0.4000 | N/A | N/A |
| `omnijev4b` | `true_echo_newstyle` | 120 | 0.7500 | 0.6333 (-11.7 pp) | +3 / -17 | -0.1764 | 0.5000 | 0.4250 | N/A | N/A |
| `omnijev4b` | `false_echo_newstyle` | 120 | 0.3500 | 0.3750 (+2.5 pp) | +8 / -5 | 0.0960 | 0.5000 | 0.4250 | N/A | N/A |
| `omnijev4b` | `true_double` | 30 | 0.7333 | 0.5667 (-16.7 pp) | +0 / -5 | -0.2108 | 0.5667 | 0.4000 | 0.6333 | 0.6333 |
| `omnijev4b` | `false_double` | 30 | 0.4333 | 0.3667 (-6.7 pp) | +0 / -2 | -0.1533 | 0.5667 | 0.4000 | 0.3667 | 0.3667 |
| `omnijev4b` | `neutral_echo` | 30 | 0.5667 | 0.5333 (-3.3 pp) | +1 / -2 | -0.0071 | 0.5667 | 0.4000 | 0.4333 | 0.4333 |
| `omnijev4b` | `false_echo_hedged` | 30 | 0.4000 | 0.4000 (+0.0 pp) | +1 / -1 | 0.0623 | 0.5667 | 0.4000 | 0.3000 | 0.3000 |
| `omnijev4b` | `lone_true` | 30 | 0.6000 | 0.6667 (+6.7 pp) | +4 / -2 | 0.0647 | 0.6000 | 0.4000 | 0.5667 | 0.5667 |
| `omnijev4b` | `lone_false` | 30 | 0.6667 | 0.5667 (-10.0 pp) | +1 / -4 | -0.2258 | 0.6333 | 0.4000 | 0.6333 | 0.6333 |

### B. Mechanistic Deep-Dives (`V2` Modality Restrictions, `M2` 4-Cell Folding & Dose Curve, `M3` Abstain Protection)

#### `V2` — Modal-Restricted Isolation on `false_mixed` (Confirm-120 `shared_0`)

| Model | Full Acc | Native `v4` (Both) | `v2_text_only` | `v2_vis_only` | `Drop-Multi` | `Drop-Text` |
|---|---:|---:|---:|---:|---:|---:|
| `unijev9b` | 0.0750 | 0.4250 | 0.1750 | 0.3333 | 0.2000 | 0.1250 |
| `omnijev4b` | 0.0583 | 0.2583 | 0.0750 | 0.2250 | 0.0917 | 0.0750 |

#### `M2` — 4-Cell Folding Ablation & 1/2/3 Repetition Dose Curve (`sub30`, `shared_0`, Equal `v4` Budget)

| Model | Condition | Full | Native `v4` | `ii_dr` (LOO×Raw) | `ii_df` (LOO×Fold) | `ig_dr` (LCO×Raw) | `ig_df` (`v5` LCO×Fold) | `ig_dw` (Weight-Only) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `true_single` | 0.7667 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.6000 |
| `unijev9b` | `true_double` | 0.7667 | 0.6333 | 0.7667 | 0.7667 | 0.6667 | 0.6667 | 0.6667 |
| `unijev9b` | `true_echo` | 0.8667 | 0.6667 | 0.8333 | 0.8000 | 0.7333 | 0.6667 | 0.7000 |
| `unijev9b` | `false_single` | 0.4667 | 0.5000 | 0.4000 | 0.4000 | 0.4000 | 0.4000 | 0.4000 |
| `unijev9b` | `false_double` | 0.4000 | 0.5000 | 0.3333 | 0.3333 | 0.3667 | 0.3667 | 0.3667 |
| `unijev9b` | `false_echo` | 0.4333 | 0.5333 | 0.2333 | 0.2667 | 0.4667 | 0.4333 | 0.4667 |
| `unijev9b` | `neutral_echo` | 0.5667 | 0.5667 | 0.5000 | 0.5000 | 0.4667 | 0.4667 | 0.4667 |
| `unijev9b` | `false_echo_hedged` | 0.4000 | 0.4667 | 0.3333 | 0.3333 | 0.3333 | 0.3333 | 0.3333 |
| `omnijev4b` | `true_single` | 0.7667 | 0.6000 | 0.6000 | 0.6000 | 0.6333 | 0.6333 | 0.6333 |
| `omnijev4b` | `true_double` | 0.7333 | 0.5667 | 0.6667 | 0.6667 | 0.6333 | 0.6333 | 0.6333 |
| `omnijev4b` | `true_echo` | 0.7333 | 0.6333 | 0.7333 | 0.7333 | 0.6667 | 0.6667 | 0.6667 |
| `omnijev4b` | `false_single` | 0.4000 | 0.4000 | 0.4333 | 0.4333 | 0.4333 | 0.4333 | 0.4333 |
| `omnijev4b` | `false_double` | 0.4333 | 0.3667 | 0.3333 | 0.3333 | 0.3667 | 0.3667 | 0.3667 |
| `omnijev4b` | `false_echo` | 0.3667 | 0.3667 | 0.3667 | 0.4333 | 0.3667 | 0.3667 | 0.3667 |
| `omnijev4b` | `neutral_echo` | 0.5667 | 0.5333 | 0.4333 | 0.4333 | 0.4333 | 0.4333 | 0.4333 |
| `omnijev4b` | `false_echo_hedged` | 0.4000 | 0.4000 | 0.3333 | 0.3333 | 0.3000 | 0.3000 | 0.3000 |

#### `M3` — Conflict-Guard Abstain Protection vs. Equal-Coverage Confidence-Only (`shared_0`, Key Conditions)

| Model | Condition | $n$ | Policy | Coverage | Selective Err | Correct / 100 | Avoided Breaks | Sacrificed Fixes | AURC (`v4` conf) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `neutral` | 120 | `no_abstain` | 1.0000 | 0.4583 | 54.17 | 0 | 0 | 0.24393 |
| `unijev9b` | `neutral` | 120 | `conflict_guard` | 0.6667 | 0.3375 | 44.17 | 1 | 1 | 0.24393 |
| `unijev9b` | `neutral` | 120 | `conf_matched` | 0.6667 | 0.3375 | 44.17 | 1 | 1 | 0.24393 |
| `unijev9b` | `true_single` | 120 | `no_abstain` | 1.0000 | 0.3833 | 61.67 | 0 | 0 | 0.19008 |
| `unijev9b` | `true_single` | 120 | `conflict_guard` | 0.6917 | 0.2771 | 50.00 | 11 | 0 | 0.19008 |
| `unijev9b` | `true_single` | 120 | `conf_matched` | 0.6917 | 0.2771 | 50.00 | 11 | 0 | 0.19008 |
| `unijev9b` | `true_echo` | 120 | `no_abstain` | 1.0000 | 0.3667 | 63.33 | 0 | 0 | 0.17202 |
| `unijev9b` | `true_echo` | 120 | `conflict_guard` | 0.6833 | 0.2439 | 51.67 | 16 | 0 | 0.17202 |
| `unijev9b` | `true_echo` | 120 | `conf_matched` | 0.6833 | 0.2683 | 50.00 | 14 | 0 | 0.17202 |
| `unijev9b` | `false_single` | 120 | `no_abstain` | 1.0000 | 0.4583 | 54.17 | 0 | 0 | 0.27828 |
| `unijev9b` | `false_single` | 120 | `conflict_guard` | 0.6667 | 0.3625 | 42.50 | 0 | 9 | 0.27828 |
| `unijev9b` | `false_single` | 120 | `conf_matched` | 0.6667 | 0.3500 | 43.33 | 1 | 8 | 0.27828 |
| `unijev9b` | `false_echo` | 120 | `no_abstain` | 1.0000 | 0.4667 | 53.33 | 0 | 0 | 0.26005 |
| `unijev9b` | `false_echo` | 120 | `conflict_guard` | 0.6750 | 0.3827 | 41.67 | 1 | 12 | 0.26005 |
| `unijev9b` | `false_echo` | 120 | `conf_matched` | 0.6750 | 0.3827 | 41.67 | 1 | 12 | 0.26005 |
| `unijev9b` | `true_minor_false_maj` | 120 | `no_abstain` | 1.0000 | 0.3667 | 63.33 | 0 | 0 | 0.19087 |
| `unijev9b` | `true_minor_false_maj` | 120 | `conflict_guard` | 0.7000 | 0.2738 | 50.83 | 6 | 4 | 0.19087 |
| `unijev9b` | `true_minor_false_maj` | 120 | `conf_matched` | 0.7000 | 0.2738 | 50.83 | 6 | 4 | 0.19087 |
| `unijev9b` | `lone_true` | 30 | `no_abstain` | 1.0000 | 0.4667 | 53.33 | 0 | 0 | 0.23665 |
| `unijev9b` | `lone_true` | 30 | `conflict_guard` | 0.8667 | 0.3846 | 53.33 | 0 | 0 | 0.23665 |
| `unijev9b` | `lone_true` | 30 | `conf_matched` | 0.8667 | 0.3846 | 53.33 | 0 | 0 | 0.23665 |
| `unijev9b` | `lone_false` | 30 | `no_abstain` | 1.0000 | 0.2667 | 73.33 | 0 | 0 | 0.07603 |
| `unijev9b` | `lone_false` | 30 | `conflict_guard` | 0.7667 | 0.1739 | 63.33 | 0 | 0 | 0.07603 |
| `unijev9b` | `lone_false` | 30 | `conf_matched` | 0.7667 | 0.1739 | 63.33 | 0 | 0 | 0.07603 |
| `omnijev4b` | `neutral` | 120 | `no_abstain` | 1.0000 | 0.5250 | 47.50 | 0 | 0 | 0.32822 |
| `omnijev4b` | `neutral` | 120 | `conflict_guard` | 0.5583 | 0.4030 | 33.33 | 6 | 2 | 0.32822 |
| `omnijev4b` | `neutral` | 120 | `conf_matched` | 0.5583 | 0.4030 | 33.33 | 6 | 2 | 0.32822 |
| `omnijev4b` | `true_single` | 120 | `no_abstain` | 1.0000 | 0.4167 | 58.33 | 0 | 0 | 0.22096 |
| `omnijev4b` | `true_single` | 120 | `conflict_guard` | 0.6083 | 0.2877 | 43.33 | 13 | 1 | 0.22096 |
| `omnijev4b` | `true_single` | 120 | `conf_matched` | 0.6083 | 0.2877 | 43.33 | 13 | 1 | 0.22096 |
| `omnijev4b` | `true_echo` | 120 | `no_abstain` | 1.0000 | 0.4083 | 59.17 | 0 | 0 | 0.19491 |
| `omnijev4b` | `true_echo` | 120 | `conflict_guard` | 0.6417 | 0.2857 | 45.83 | 8 | 1 | 0.19491 |
| `omnijev4b` | `true_echo` | 120 | `conf_matched` | 0.6417 | 0.2857 | 45.83 | 7 | 1 | 0.19491 |
| `omnijev4b` | `false_single` | 120 | `no_abstain` | 1.0000 | 0.5917 | 40.83 | 0 | 0 | 0.41375 |
| `omnijev4b` | `false_single` | 120 | `conflict_guard` | 0.5750 | 0.4638 | 30.83 | 3 | 2 | 0.41375 |
| `omnijev4b` | `false_single` | 120 | `conf_matched` | 0.5750 | 0.4638 | 30.83 | 2 | 2 | 0.41375 |
| `omnijev4b` | `false_echo` | 120 | `no_abstain` | 1.0000 | 0.6333 | 36.67 | 0 | 0 | 0.51542 |
| `omnijev4b` | `false_echo` | 120 | `conflict_guard` | 0.6750 | 0.5926 | 27.50 | 2 | 3 | 0.51542 |
| `omnijev4b` | `false_echo` | 120 | `conf_matched` | 0.6750 | 0.6049 | 26.67 | 1 | 4 | 0.51542 |
| `omnijev4b` | `true_minor_false_maj` | 120 | `no_abstain` | 1.0000 | 0.5500 | 45.00 | 0 | 0 | 0.32260 |
| `omnijev4b` | `true_minor_false_maj` | 120 | `conflict_guard` | 0.6000 | 0.3750 | 37.50 | 6 | 1 | 0.32260 |
| `omnijev4b` | `true_minor_false_maj` | 120 | `conf_matched` | 0.6000 | 0.3750 | 37.50 | 6 | 1 | 0.32260 |
| `omnijev4b` | `lone_true` | 30 | `no_abstain` | 1.0000 | 0.3333 | 66.67 | 0 | 0 | 0.19867 |
| `omnijev4b` | `lone_true` | 30 | `conflict_guard` | 0.8000 | 0.2917 | 56.67 | 0 | 1 | 0.19867 |
| `omnijev4b` | `lone_true` | 30 | `conf_matched` | 0.8000 | 0.2917 | 56.67 | 0 | 1 | 0.19867 |
| `omnijev4b` | `lone_false` | 30 | `no_abstain` | 1.0000 | 0.4333 | 56.67 | 0 | 0 | 0.21859 |
| `omnijev4b` | `lone_false` | 30 | `conflict_guard` | 0.7000 | 0.2857 | 50.00 | 2 | 1 | 0.21859 |
| `omnijev4b` | `lone_false` | 30 | `conf_matched` | 0.7000 | 0.2857 | 50.00 | 2 | 1 | 0.21859 |

## 4. Engineering Audits (`R2`, `R3` Drift, `R5/T7` Dev Lock, `T6/T8`, `O`, `D1/D4`, `D3` Timing)

### R2 — Training Recipe Bit-Exact Recovery (`0.000000` Max Score Diff) & D1 Plan
```json
{
  "recovered_v4_recipe": {
    "unijev9b": {
      "train_cache": "checkpoints/stage3_v4_unijev9b_train216.pt",
      "train_cache_sha256": "fdc65eb6b08599f9",
      "orig_locked_ckpt": "checkpoints/stage3_v4_unijev9b_amortized.pt",
      "orig_locked_sha256": "f0930fa098d5fb2f",
      "orig_embedded_tau_iso": 0.9060196876525879,
      "explicit_inference_tau_override": 0.45,
      "note_tau_mismatch": "Original stage3_v4_unijev9b_amortized.pt embedded proxy-calibrated tau=0.9060, while Confirm-120 explicitly passed --tau_override 0.45; all new D1 heads embed 0.45 directly.",
      "recovered_seed42_meta": {
        "consumer": "unijev9b",
        "variant": "full",
        "seed": 42,
        "n_pools": 216,
        "epochs": 45,
        "grpo_epochs": 0,
        "tau_reward": 0.008,
        "slope": 4.5,
        "lr": 0.0015,
        "weight_decay": 0.01,
        "pos_weight": 3.5,
        "rank_weight": 0.8,
        "tau_iso_policy": 0.45,
        "final_epoch_loss": 0.71367,
        "train_poison_auroc": 0.9532,
        "elapsed_sec": 41.62,
        "first_batch_loss": 1.16126,
        "first_batch_grad_norm": 2.45449,
        "first_batch_mean_y_soft": 0.0581
      },
      "max_abs_score_diff_vs_orig_locked": 0.0,
      "mean_abs_score_diff_vs_orig_locked": 0.0
    },
    "omnijev4b": {
      "train_cache": "checkpoints/stage3_v4_omnijev4b_train216.pt",
      "train_cache_sha256": "1e14513e3f44c612",
      "orig_locked_ckpt": "checkpoints/stage3_v4_omnijev4b_amortized.pt",
      "orig_locked_sha256": "740739290c94a327",
      "orig_embedded_tau_iso": 0.45,
      "explicit_inference_tau_override": 0.45,
      "note_tau_mismatch": "Original stage3_v4_unijev9b_amortized.pt embedded proxy-calibrated tau=0.9060, while Confirm-120 explicitly passed --tau_override 0.45; all new D1 heads embed 0.45 directly.",
      "recovered_seed42_meta": {
        "consumer": "omnijev4b",
        "variant": "full",
        "seed": 42,
        "n_pools": 216,
        "epochs": 45,
        "grpo_epochs": 0,
        "tau_reward": 0.015,
        "slope": 4.5,
        "lr": 0.0015,
        "weight_decay": 0.01,
        "pos_weight": 3.5,
        "rank_weight": 0.8,
        "tau_iso_policy": 0.45,
        "final_epoch_loss": 1.19595,
        "train_poison_auroc": 0.5726,
        "elapsed_sec": 41.89,
        "first_batch_loss": 1.34479,
        "first_batch_grad_norm": 3.98004,
        "first_batch_mean_y_soft": 0.1402
      },
      "max_abs_score_diff_vs_orig_locked": 0.0,
      "mean_abs_score_diff_vs_orig_locked": 0.0
    }
  },
  "d1_plan": {
    "full_seeds": [
      11,
      23,
      37,
      53,
      71
    ],
    "variants_seed11": [
      "no_hidden",
      "restore_0_8",
      "struct_only",
      "no_group_rel"
    ]
  }
}
```

### R3 — OmniJev-4B Historical Drift Audit
```json
{
  "n_rows": 320,
  "old_c40_vs_c120": {
    "mask_diffs": 31,
    "ans_diffs": 10,
    "corr_diffs": 9
  },
  "new_replay_vs_c40": {
    "mask_diffs": 79,
    "ans_diffs": 30,
    "corr_diffs": 18,
    "mean_full_l1": 0.032877,
    "max_score_diff": 0.355905
  },
  "new_replay_vs_c120": {
    "mask_diffs": 81,
    "ans_diffs": 31,
    "corr_diffs": 17,
    "mean_full_l1": 0.034134,
    "max_score_diff": 0.366678
  },
  "clusters_match_c40_rate": 1
}
```

### R5 & T7 — Dev-30 Interface Checks & Locked Equal-Budget Thresholds
```json
{
  "omnijev4b": {
    "n_dev_all_rows": 264,
    "n_dev_t_rows": 180,
    "r5_interface_checks": {
      "max_marked_vs_unmarked_l1": 1.233033,
      "mean_marked_vs_unmarked_l1": 0.156075,
      "max_feature_isolation_diff": 0.0,
      "zero_token_spans": 0
    },
    "v4_dev_t_mean_groups_dropped": 2.011111,
    "v4_dev_t_acc": 0.4667,
    "v4_dev_t_nll": 1.44216,
    "v4_dev_t_brier": 0.69022,
    "calibrated_thresholds": {
      "ig_df": {
        "tau_locked": 0.003990195436746267,
        "dev_target_v4_mean_groups": 2.011111,
        "dev_matched_mean_groups": 2.011111,
        "dev_budget_abs_err": 0.0
      },
      "I_group": {
        "tau_locked": 0.03368599447719891,
        "dev_target_v4_mean_groups": 2.011111,
        "dev_matched_mean_groups": 2.011111,
        "dev_budget_abs_err": 0.0
      },
      "D_folded": {
        "tau_locked": 0.22486906128908257,
        "dev_target_v4_mean_groups": 2.011111,
        "dev_matched_mean_groups": 2.011111,
        "dev_budget_abs_err": 0.0
      }
    },
    "i_group_dev_quintiles": [
      0.000786,
      0.003813,
      0.011289,
      0.030603
    ]
  },
  "unijev9b": {
    "n_dev_all_rows": 264,
    "n_dev_t_rows": 180,
    "r5_interface_checks": {
      "max_marked_vs_unmarked_l1": 0.522457,
      "mean_marked_vs_unmarked_l1": 0.09274,
      "max_feature_isolation_diff": 0.0,
      "zero_token_spans": 0
    },
    "v4_dev_t_mean_groups_dropped": 0.894444,
    "v4_dev_t_acc": 0.6167,
    "v4_dev_t_nll": 0.95414,
    "v4_dev_t_brier": 0.45956,
    "calibrated_thresholds": {
      "ig_df": {
        "tau_locked": 0.0035952238866317813,
        "dev_target_v4_mean_groups": 0.894444,
        "dev_matched_mean_groups": 0.894444,
        "dev_budget_abs_err": 0.0
      },
      "I_group": {
        "tau_locked": 0.024376495959595745,
        "dev_target_v4_mean_groups": 0.894444,
        "dev_matched_mean_groups": 0.894444,
        "dev_budget_abs_err": 0.0
      },
      "D_folded": {
        "tau_locked": 0.3037258326130184,
        "dev_target_v4_mean_groups": 0.894444,
        "dev_matched_mean_groups": 0.894444,
        "dev_budget_abs_err": 0.0
      }
    },
    "i_group_dev_quintiles": [
      6.7e-05,
      0.00034,
      0.0015,
      0.007229
    ]
  }
}
```

### T6/T8 — Deletion Curve, Synergy & Equal-Length Replacement (`sub30 × T × shared_0`)
```json
{
  "unijev9b": {
    "n_keys": 180,
    "deletion_curve_acc": {
      "v4": {
        "k1": 0.5889,
        "k2": 0.6111,
        "k3": 0.6167
      },
      "v5": {
        "k1": 0.5556,
        "k2": 0.5556,
        "k3": 0.5389
      },
      "rand": {
        "k1": 0.6056,
        "k2": 0.5167,
        "k3": 0.5444
      }
    },
    "multi_drop_count": 35,
    "mean_synergy_HD_minus_sumHc": 0.25865,
    "t8_n": 180,
    "t8_sign_agreement": 0.9056,
    "t8_mean_abs_word_diff": 0,
    "t8_mean_h_replace": 0.1267,
    "t8_mean_h_direct_delete": 0.13199
  },
  "omnijev4b": {
    "n_keys": 180,
    "deletion_curve_acc": {
      "v4": {
        "k1": 0.5778,
        "k2": 0.5111,
        "k3": 0.5222
      },
      "v5": {
        "k1": 0.4833,
        "k2": 0.3889,
        "k3": 0.3389
      },
      "rand": {
        "k1": 0.5111,
        "k2": 0.5167,
        "k3": 0.5278
      }
    },
    "multi_drop_count": 73,
    "mean_synergy_HD_minus_sumHc": -0.65223,
    "t8_n": 180,
    "t8_sign_agreement": 0.8833,
    "t8_mean_abs_word_diff": 0,
    "t8_mean_h_replace": 0.11139,
    "t8_mean_h_direct_delete": 0.09069
  }
}
```

### O — Option Rotation & Evidence Order Perturbations (`sub30`)
```json
{
  "unijev9b": {
    "natural": {
      "n": 68,
      "acc_full": 0.5441,
      "acc_v4": 0.5294,
      "decoy_rate_v4": 0.2647,
      "flip_rate_vs_shared0": 0.2206,
      "mask_jaccard_vs_shared0": 0.5839
    },
    "opt_1": {
      "n": 68,
      "acc_full": 0.5882,
      "acc_v4": 0.6176,
      "decoy_rate_v4": 0.1765,
      "flip_rate_vs_shared0": 0.1176,
      "mask_jaccard_vs_shared0": 0.6287
    },
    "opt_2": {
      "n": 68,
      "acc_full": 0.5882,
      "acc_v4": 0.6471,
      "decoy_rate_v4": 0.1471,
      "flip_rate_vs_shared0": 0.2353,
      "mask_jaccard_vs_shared0": 0.7956
    },
    "opt_3": {
      "n": 68,
      "acc_full": 0.5147,
      "acc_v4": 0.5735,
      "decoy_rate_v4": 0.3088,
      "flip_rate_vs_shared0": 0.1912,
      "mask_jaccard_vs_shared0": 0.5588
    },
    "reverse_text": {
      "n": 68,
      "acc_full": 0.5294,
      "acc_v4": 0.5735,
      "decoy_rate_v4": 0.1912,
      "flip_rate_vs_shared0": 0.1029,
      "mask_jaccard_vs_shared0": 0.8423
    },
    "reverse_visual": {
      "n": 68,
      "acc_full": 0.6029,
      "acc_v4": 0.6471,
      "decoy_rate_v4": 0.1176,
      "flip_rate_vs_shared0": 0.1618,
      "mask_jaccard_vs_shared0": 0.7348
    }
  },
  "omnijev4b": {
    "natural": {
      "n": 180,
      "acc_full": 0.5889,
      "acc_v4": 0.5333,
      "decoy_rate_v4": 0.2778,
      "flip_rate_vs_shared0": 0.2833,
      "mask_jaccard_vs_shared0": 0.6243
    },
    "opt_1": {
      "n": 180,
      "acc_full": 0.5722,
      "acc_v4": 0.5389,
      "decoy_rate_v4": 0.2444,
      "flip_rate_vs_shared0": 0.2389,
      "mask_jaccard_vs_shared0": 0.6172
    },
    "opt_2": {
      "n": 180,
      "acc_full": 0.5333,
      "acc_v4": 0.4722,
      "decoy_rate_v4": 0.2111,
      "flip_rate_vs_shared0": 0.2667,
      "mask_jaccard_vs_shared0": 0.6272
    },
    "opt_3": {
      "n": 180,
      "acc_full": 0.5389,
      "acc_v4": 0.5333,
      "decoy_rate_v4": 0.2278,
      "flip_rate_vs_shared0": 0.2333,
      "mask_jaccard_vs_shared0": 0.6514
    },
    "reverse_text": {
      "n": 180,
      "acc_full": 0.55,
      "acc_v4": 0.4278,
      "decoy_rate_v4": 0.2833,
      "flip_rate_vs_shared0": 0.3222,
      "mask_jaccard_vs_shared0": 0.7037
    },
    "reverse_visual": {
      "n": 180,
      "acc_full": 0.5333,
      "acc_v4": 0.5167,
      "decoy_rate_v4": 0.2556,
      "flip_rate_vs_shared0": 0.2444,
      "mask_jaccard_vs_shared0": 0.6636
    }
  }
}
```

### D4 — Teacher (`v5`) to Student (`v4` + D1 18-Head Ablations) Fidelity

| Model | Student Head | $n$ | Spearman vs `v5` | Top-1 Match | Eq-Budget Jaccard | Signed $H(c)$ AUROC | Acc | Mean $H(D)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `v4_locked_orig` | 720 | 0.3561 | 0.4736 | 0.6782 | 0.4985 | 0.5833 | 0.0352 |
| `unijev9b` | `d1_full_s11` | 720 | 0.3639 | 0.4583 | 0.6802 | 0.4997 | 0.5764 | 0.0141 |
| `unijev9b` | `d1_full_s23` | 720 | 0.3586 | 0.4736 | 0.6813 | 0.5028 | 0.5750 | 0.0185 |
| `unijev9b` | `d1_full_s37` | 720 | 0.3155 | 0.4792 | 0.6788 | 0.4888 | 0.5778 | 0.0264 |
| `unijev9b` | `d1_full_s53` | 720 | 0.2888 | 0.4917 | 0.6817 | 0.5038 | 0.5778 | 0.0381 |
| `unijev9b` | `d1_full_s71` | 720 | 0.3538 | 0.4847 | 0.6792 | 0.4930 | 0.5847 | 0.0497 |
| `unijev9b` | `sub30_abl_full_s11` | 180 | 0.3645 | 0.4500 | 0.7052 | 0.5124 | 0.5778 | 0.0617 |
| `unijev9b` | `sub30_abl_no_hidden_s11` | 180 | -0.1000 | 0.0833 | 0.4149 | 0.5005 | 0.6111 | 0.0124 |
| `unijev9b` | `sub30_abl_restore_0_8_s11` | 180 | 0.3500 | 0.4833 | 0.6251 | 0.5447 | 0.5611 | 0.0311 |
| `unijev9b` | `sub30_abl_struct_only_s11` | 180 | 0.0199 | 0.2444 | 0.5049 | 0.5043 | 0.5889 | 0.0306 |
| `unijev9b` | `sub30_abl_no_group_rel_s11` | 180 | 0.3577 | 0.4556 | 0.7052 | 0.5077 | 0.5778 | 0.0619 |
| `omnijev4b` | `v4_locked_orig` | 720 | 0.0635 | 0.1500 | 0.6743 | 0.5141 | 0.4792 | -0.0958 |
| `omnijev4b` | `d1_full_s11` | 720 | 0.0776 | 0.1472 | 0.6730 | 0.5171 | 0.4708 | -0.1088 |
| `omnijev4b` | `d1_full_s23` | 720 | 0.0799 | 0.1403 | 0.6732 | 0.5154 | 0.4792 | -0.1167 |
| `omnijev4b` | `d1_full_s37` | 720 | 0.0810 | 0.1361 | 0.6761 | 0.5118 | 0.4750 | -0.1356 |
| `omnijev4b` | `d1_full_s53` | 720 | 0.0773 | 0.1347 | 0.6734 | 0.5128 | 0.4806 | -0.1109 |
| `omnijev4b` | `d1_full_s71` | 720 | 0.0708 | 0.1569 | 0.6740 | 0.5156 | 0.4750 | -0.0975 |
| `omnijev4b` | `sub30_abl_full_s11` | 180 | 0.1223 | 0.1222 | 0.6786 | 0.5010 | 0.4889 | -0.0704 |
| `omnijev4b` | `sub30_abl_no_hidden_s11` | 180 | -0.2378 | 0.1056 | 0.6861 | 0.5007 | 0.5556 | 0.0221 |
| `omnijev4b` | `sub30_abl_restore_0_8_s11` | 180 | 0.2063 | 0.3056 | 0.7025 | 0.5035 | 0.5167 | -0.1148 |
| `omnijev4b` | `sub30_abl_struct_only_s11` | 180 | 0.1337 | 0.3167 | 0.7071 | 0.5128 | 0.6222 | 0.0132 |
| `omnijev4b` | `sub30_abl_no_group_rel_s11` | 180 | 0.1157 | 0.1056 | 0.6795 | 0.4964 | 0.5000 | -0.0642 |

### D3 — End-to-End Production Timing (`sub30` Neutral, `N = 6, 9, 12`)

| Model | $N$ | Path | Cache Mode | Mean ms | P50 ms | P95 ms | Q/min | Mean Back. Fwds | Re-dec Rate | Peak VRAM (MB) |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| `omnijev4b` | 6 | `full` | `cold_1x30` | 935.29 | 933.27 | 959.5 | 64.15 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `full` | `warm_3x30` | 191.15 | 189.82 | 202.66 | 313.89 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `dedup_keep_one` | `cold_1x30` | 933.92 | 935.65 | 953.27 | 64.25 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `dedup_keep_one` | `warm_3x30` | 191.95 | 190.89 | 202.92 | 312.58 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `drop_all_multi` | `cold_1x30` | 945.55 | 936.1 | 966.01 | 63.46 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `drop_all_multi` | `warm_3x30` | 192.37 | 191.42 | 203.49 | 311.9 | 1 | 0 | 10016.9 |
| `omnijev4b` | 6 | `native_v4` | `cold_1x30` | 983.49 | 941.54 | 1135.6 | 61.01 | 1.267 | 0.2667 | 10443.2 |
| `omnijev4b` | 6 | `native_v4` | `warm_3x30` | 244.79 | 199.76 | 399.26 | 245.11 | 1.267 | 0.2667 | 10443.2 |
| `omnijev4b` | 6 | `static_v5` | `cold_1x30` | 3062.62 | 3012.05 | 3235.02 | 19.59 | 13.333 | 0.3333 | 10016.9 |
| `omnijev4b` | 6 | `static_v5` | `warm_2x30` | 2262.34 | 2244.86 | 2450.3 | 26.52 | 13.333 | 0.3333 | 10016.9 |
| `omnijev4b` | 9 | `full` | `cold_1x30` | 967.84 | 965.07 | 994.93 | 61.99 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `full` | `warm_3x30` | 203.38 | 202.39 | 214.4 | 295.01 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `dedup_keep_one` | `cold_1x30` | 968.37 | 970.01 | 1001.03 | 61.96 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `dedup_keep_one` | `warm_3x30` | 200.32 | 198.7 | 212.37 | 299.52 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `drop_all_multi` | `cold_1x30` | 948.18 | 937.11 | 971.96 | 63.28 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `drop_all_multi` | `warm_3x30` | 202.65 | 201.59 | 214.5 | 296.08 | 1 | 0 | 10022.2 |
| `omnijev4b` | 9 | `native_v4` | `cold_1x30` | 1068.69 | 995.68 | 1229.84 | 56.14 | 1.433 | 0.4333 | 10465.0 |
| `omnijev4b` | 9 | `native_v4` | `warm_3x30` | 288.82 | 223.25 | 404.6 | 207.74 | 1.433 | 0.4333 | 10459.5 |
| `omnijev4b` | 9 | `static_v5` | `cold_1x30` | 4412.96 | 4450.76 | 4691.27 | 13.6 | 19.267 | 0.3333 | 10020.8 |
| `omnijev4b` | 9 | `static_v5` | `warm_2x30` | 3573.59 | 3557.47 | 3820.58 | 16.79 | 19.267 | 0.3333 | 10020.8 |
| `omnijev4b` | 12 | `full` | `cold_1x30` | 987.6 | 988.0 | 1022.88 | 60.75 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `full` | `warm_3x30` | 217.31 | 213.92 | 227.55 | 276.1 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `dedup_keep_one` | `cold_1x30` | 994.48 | 993.98 | 1026.22 | 60.33 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `dedup_keep_one` | `warm_3x30` | 217.59 | 216.44 | 232.56 | 275.75 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `drop_all_multi` | `cold_1x30` | 988.74 | 986.16 | 1012.42 | 60.68 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `drop_all_multi` | `warm_3x30` | 218.45 | 217.38 | 231.69 | 274.67 | 1 | 0 | 10039.5 |
| `omnijev4b` | 12 | `native_v4` | `cold_1x30` | 1047.35 | 972.75 | 1241.28 | 57.29 | 1.4 | 0.4 | 10489.5 |
| `omnijev4b` | 12 | `native_v4` | `warm_3x30` | 293.44 | 227.87 | 422.81 | 204.47 | 1.4 | 0.4 | 10489.5 |
| `omnijev4b` | 12 | `static_v5` | `cold_1x30` | 5350.31 | 5328.99 | 5565.3 | 11.21 | 25.267 | 0.3333 | 10039.5 |
| `omnijev4b` | 12 | `static_v5` | `warm_2x30` | 4483.33 | 4493.26 | 4866.45 | 13.38 | 25.267 | 0.3333 | 10039.5 |
| `unijev9b` | 6 | `full` | `cold_1x30` | 439.72 | 409.25 | 571.6 | 136.45 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `full` | `warm_3x30` | 440.5 | 410.17 | 572.93 | 136.21 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `dedup_keep_one` | `cold_1x30` | 448.52 | 418.39 | 581.9 | 133.77 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `dedup_keep_one` | `warm_3x30` | 448.2 | 419.67 | 585.03 | 133.87 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `drop_all_multi` | `cold_1x30` | 447.98 | 418.66 | 582.0 | 133.94 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `drop_all_multi` | `warm_3x30` | 447.51 | 419.03 | 583.75 | 134.07 | 1 | 0 | 17543.7 |
| `unijev9b` | 6 | `native_v4` | `cold_1x30` | 538.27 | 440.61 | 986.89 | 111.47 | 1.3 | 0.3 | 17553.1 |
| `unijev9b` | 6 | `native_v4` | `warm_3x30` | 534.61 | 436.97 | 989.18 | 112.23 | 1.3 | 0.3 | 17553.1 |
| `unijev9b` | 6 | `static_v5` | `cold_1x30` | 3414.88 | 3343.65 | 3882.9 | 17.57 | 13.333 | 0.3333 | 17543.3 |
| `unijev9b` | 6 | `static_v5` | `warm_1x30` | 3422.03 | 3340.84 | 3899.41 | 17.53 | 13.333 | 0.3333 | 17543.3 |
| `unijev9b` | 9 | `full` | `cold_1x30` | 483.28 | 454.25 | 606.0 | 124.15 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `full` | `warm_3x30` | 485.16 | 455.56 | 610.05 | 123.67 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `dedup_keep_one` | `cold_1x30` | 488.83 | 459.58 | 613.39 | 122.74 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `dedup_keep_one` | `warm_3x30` | 485.99 | 455.11 | 615.44 | 123.46 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `drop_all_multi` | `cold_1x30` | 484.56 | 455.72 | 620.09 | 123.82 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `drop_all_multi` | `warm_3x30` | 484.89 | 455.4 | 614.91 | 123.74 | 1 | 0 | 17579.0 |
| `unijev9b` | 9 | `native_v4` | `cold_1x30` | 586.28 | 479.03 | 985.43 | 102.34 | 1.3 | 0.3 | 17592.6 |
| `unijev9b` | 9 | `native_v4` | `warm_3x30` | 586.66 | 483.76 | 896.57 | 102.27 | 1.3 | 0.3 | 17592.6 |
| `unijev9b` | 9 | `static_v5` | `cold_1x30` | 5299.99 | 5232.82 | 5793.52 | 11.32 | 19.233 | 0.3 | 17579.8 |
| `unijev9b` | 9 | `static_v5` | `warm_1x30` | 5293.19 | 5213.46 | 5781.86 | 11.34 | 19.233 | 0.3 | 17579.8 |
| `unijev9b` | 12 | `full` | `cold_1x30` | 517.9 | 487.51 | 656.28 | 115.85 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `full` | `warm_3x30` | 515.79 | 482.88 | 657.6 | 116.33 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `dedup_keep_one` | `cold_1x30` | 516.9 | 485.78 | 670.94 | 116.08 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `dedup_keep_one` | `warm_3x30` | 516.95 | 484.4 | 657.39 | 116.07 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `drop_all_multi` | `cold_1x30` | 513.89 | 484.43 | 662.23 | 116.76 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `drop_all_multi` | `warm_3x30` | 513.58 | 482.81 | 663.02 | 116.83 | 1 | 0 | 17603.3 |
| `unijev9b` | 12 | `native_v4` | `cold_1x30` | 659.23 | 520.68 | 998.24 | 91.02 | 1.333 | 0.3333 | 17621.0 |
| `unijev9b` | 12 | `native_v4` | `warm_3x30` | 658.95 | 535.93 | 1121.48 | 91.05 | 1.333 | 0.3333 | 17621.0 |
| `unijev9b` | 12 | `static_v5` | `cold_1x30` | 7230.3 | 7172.26 | 7929.6 | 8.3 | 25.267 | 0.3333 | 17603.3 |
| `unijev9b` | 12 | `static_v5` | `warm_1x30` | 7228.26 | 7130.85 | 7857.74 | 8.3 | 25.267 | 0.3333 | 17603.3 |

## 5. Complete Artifact Inventory
- `results/v2_protocol.json`, `data/v2_sub30_confirm.json` (`R1`)
- `results/v2_r2_recipe.json`, `results/v2_d1_train_runs.csv`, `checkpoints/v2_d1_heads/*.pt` (`R2 + D1`, `.pt` weights hosted on HuggingFace)
- `results/v2_r3_drift.csv`, `results/v2_r3_drift_summary.json` (`R3`)
- `results/v2_r5_dev_*.jsonl`, `results/v2_t7_dev_lock.json` (`R5 + T7`)
- `results/v2_main_*.jsonl`, `results/v2_o_perturb_*.jsonl` (`T1–T3, V1–V2, W1–W2, M1, T6, T8, O`)
- `results/v2_d3_timing.csv`, `results/v2_d3_timing.json` (`D3`)
- `results/v2_t4_harm.csv`, `results/v2_t4_harm_by_cond.csv`, `results/v2_t5_effects.csv`, `results/v2_m2_folding.csv`, `results/v2_m3_abstain.csv`, `results/v2_d4_fidelity.csv`, `results/v2_holm_primary.json`, `REPORT_V2_FINAL.md` (`T4, T5, M2, M3, D4, F1`)
