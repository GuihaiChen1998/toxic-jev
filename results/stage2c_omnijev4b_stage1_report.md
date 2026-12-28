# Stage 2c: Symmetric Stage 1 v3 Double-Blind GRPO Replication on `OmniJev-4B`

**Model**: `OmniJev-4B` (`tinnel123/OmniJev` `v1.1`, `Qwen/Qwen3.5-4B` base, `OptionScorer` FiLM head + native `"none of the above"` abstain head; Beijing Zhongguancun Academy × CASIA × ZVEO).
**Pipeline**: `stage_2/run_omnijev_stage1.py` — symmetric replication of the strictly label-free, strictly video-ID-disjoint 420-question Double-Blind (`DOUBLE_BLIND_MASK_IDXS = (0, 1, 2, 4, 6, 7, 8)`) GRPO pipeline from `UniJev-9B`, using single-pass 2D mosaic tile slicing (`panels._grid`) + `[[SEG_i]]` text span pooling projected through `OmniJev`'s frozen `OptionScorer` FiLM head (`1024 → 256` fixed orthonormal JL projection, zero extra forward passes).

---

## 1. Suite A — Full Eval 300 Head-to-Head vs Stage 0 Static (`OmniJev-4B`) — All 6/6 Kill Lines PASS

| Method (`OmniJev-4B`) | Fwds/Q | Speedup | Clean Acc ($\Delta$) | Poison Acc ($\Delta$ vs Full) | Multi-Src Acc (**K2**) | Lone-Correct Acc | All-300 Log-P (**K4**) | Brier | Precision / Recall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Unfiltered Full | 1.00 | — | 60.00% | 24.44% | — | 20.00% | -3.333* | — | — |
| Stage 0 Static `T_v4b` | 21.82 | 1.00× | 56.67% (-3.33 pt) | 41.67% (+17.23 pt) | 41.67% | 33.33% | -1.7611 | — | — |
| `arch_b_double_blind` (No Hidden) | 1.51 | 14.48× | 60.00% (0.00 pt) | 38.33% (+13.89 pt) | 37.50% | 55.00% | -1.9627 (-0.202) | 0.8161 | 96.9% / 51.0% |
| **`arch_a_double_blind` (Ours, 1-Pass FiLM)** | **1.68** | **13.01×** | **60.00% (0.00 pt, K6 PASS)** | **46.11% (+21.67 pt, K3 PASS)** | **58.33% (+16.67 pt vs S0, K2 PASS)** | **46.67% (+26.67 pt)** | **-1.5494 (+0.2117 vs S0, K4 PASS)** | **0.7146** | **63.3% / 70.3%** |

**Symmetric Dual-Consumer Verdict (`UniJev-9B` + `OmniJev-4B`)**:
- **K6 PASS**: Zero clean accuracy loss (`60.00% → 60.00%`, `0.00 pt` drop, only `10/477` clean segments isolated), completely eliminating Stage 0's `-3.33 pt` static scalar penalty.
- **K2 PASS**: Multi-source masking accuracy jumps **`+16.67 pt`** over 22-pass Stage 0 Static (`41.67% → 58.33%`), beating hidden-ablated `Arch B` (`37.50%`) by **`+20.83 pt`**.
- **K3 & K4 PASS**: Overall poison recovery improves **`+21.67 pt`** (`24.44% → 46.11%`, `+4.44 pt` over Static S0, `+7.78 pt` over `Arch B`), and All-300 Log-P improves **`+0.2117`** over Static S0 (`-1.7611 → -1.5494`) and **`+0.4133`** over `Arch B` (`-1.9627`), at **`13.01×` faster inference** (`1.68` vs `21.82` forwards/Q).

---

## 2. Suite B (Fixed-$N=10$, 120Q) & Suite C (100% Image-Only Hard-Visual, 60Q)

| Stress Suite (`OmniJev-4B`) | Unfiltered Full | Drop-Text-Only | Static `T_v5` (22f) | `arch_b_double_blind` | **`arch_a_double_blind` (Ours)** |
|---|---:|---:|---:|---:|---:|
| **Suite B: Fixed-$N=10$ Clean (40Q)** | 65.00% | — | — | 65.00% | 62.50% |
| **Suite B: Fixed-$N=10$ Poison (80Q)** | 21.25% | — | — | 45.00% (AUROC 0.884) | **46.25% (+25.0 pt, AUROC 0.882, Rec 96.7%)** |
| **Suite C: `hv_echo` (30Q, 100% Image)** | 16.67% | 10.00% | 60.00% (AUROC 0.983) | **60.00% (AUROC 0.995)** | 50.00% (+33.3 pt, Rec 100.0%, Log-P -1.245) |
| **Suite C: `hv_edited` (30Q, 2 Visual Singletons)** | 10.00% | 10.00% | 13.33% (AUROC 0.776) | 13.33% (AUROC 0.496, Log-P -6.512) | **16.67% (AUROC 0.517, Log-P -5.486)** |
| **Suite C: All Hard-Visual (60Q)** | 13.33% | 10.00% | 36.67% (AUROC 0.902) | 36.67% (Log-P -3.712) | 33.33% (**Log-P -3.366**) |

### Mechanistic Cross-Architecture Insight (`UniJev-9B` vs `OmniJev-4B` on Hard-Visual Singletons)
- While both consumers achieve full 6/6 Kill-Line passage and ~13× speedup on Eval 300 + strong length-blind recovery on Fixed-$N=10$ (`+36.3 pt` / `+25.0 pt`), **Suite C (`hv_edited`) reveals an informative architectural difference**:
  - `UniJev-9B` encodes each image independently in its own ViT pass, allowing single-pass `Arch A` to achieve **`0.7939` AUROC** on distinct singleton visual text-cards (`+0.299` over `Arch B 0.4949`).
  - `OmniJev-4B` tiles all visual segments into a **single 3×4 mosaic canvas (`panels.compose`, `max_pixels=768×28×28`)**, severely compressing per-panel pixel resolution and coupling all tiles inside one 2D ViT window. As a result, `OmniJev-4B` itself drops to `10.0%` accuracy on `hv_edited`, and single-pass mosaic-sliced hidden states carry noisier per-tile text semantics (`0.517` AUROC, though still improving `Log-P` by `+1.025` over `Arch B` and `+0.346` overall on Hard-Visual). By contrast, Static 22-pass `T_v5_cluster` re-encodes each panel individually at full resolution (`0.7764` AUROC on `hv_edited`, `0.9834` on `hv_echo`), confirming that per-segment encoding resolution governs single-pass visual singleton separability.

**Artifacts**: `results/stage2c_omnijev4b_stage1_summary.json`, `results/stage2c_omnijev4b_eval300.jsonl`, `checkpoints/stage2c_omnijev4b_{grpo_arch_a_double_blind,train_420,eval_feats}.pt` (on HF).
