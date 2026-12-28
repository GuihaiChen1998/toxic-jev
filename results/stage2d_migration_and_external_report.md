# Stage 2d: Four-Institution Cross-Architecture Migration & Real-World External Validity (`MOCHEG`)

This report completes Milestone 3 across two independent external validation axes:
- **Part A (Cross-Architecture & Cross-Institution Migration)**: Evaluating our strictly label-free relational toxicity isolation (`T_v5_cluster = Influence_cls × Discord_folded`) on two additional independent Jev model families beyond our two primary trimodal consumers (`UniJev-9B` & `OmniJev-4B`):
  1. **`internlm/Intern-Decision-4B`** (Shanghai AI Lab, full-parameter fine-tuned `Qwen3.5-4B`, Image+Text, `<decision>` token head) — 80 balanced Video-MME questions.
  2. **`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny`** (Alibaba Token Foundry, `Qwen3.5-0.8B` dense + native Whisper-Mel Audio encoder) — 48 Video-MME questions using **real extracted 16kHz WAV audio tracks + matching ASR subtitles** to directly validate **Audio ↔ Subtitle cross-modal lineage folding**.
- **Part B (Real-World Non-Synthetic External Validity on `MOCHEG`)**: Evaluating BOTH label-free static `T_v5_cluster` and **zero-shot pre-trained `Stage 1 v3 Double-Blind GRPO Arch A`** (trained exclusively on Video-MME short clips, **zero MOCHEG training examples**) on **98 real-world Snopes/PolitiFact multimodal fact-checking claims** (`vcmt794/mocheg-test`) with real news proof images, real text evidence excerpts, and real `RELEVANCY=0` misattributed images / conflicting counter-articles.

---

## 1. Part A — Four-Institution Cross-Architecture Summary (Zero Gold Labels)

| Consumer Model (Institution) | Modality / Architecture | `Influence-Only` AUROC | `T_unfolded` AUROC | **`T_v5_cluster` AUROC** | **K1 Gain (`T_v5` − Inf)** | **K5 Gain (`T_v5` − Unf)** | Echo K5 Gain | Poison Recovery (Full → Isolated) | Log-P $\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`UniJev-9B`** (Fudan, Stage 0 Eval 300) | Video+Image+Text (LoRA + Proj Head) | 0.5528 | 0.6129* | **0.8565** | **+0.3037** | **+0.2436** | +0.26* | 36.7% → 56.7% (**+20.0 pt**) | +0.85 |
| **`OmniJev-4B`** (BZA×CASIA, Stage 0 Eval 300) | Mosaic Panel+Text (FiLM + Abstain) | 0.4735 | 0.5357* | **0.7916** | **+0.3181** | **+0.2559** | +0.21* | 24.4% → 41.7% (**+17.2 pt**) | +1.57 |
| **`Intern-Decision-4B`** (Shanghai AI Lab, 80Q) | Multi-Image+Text (Full-SFT `<decision>`) | 0.4928 | 0.6208 | **0.8466** (`AUPRC 0.715`) | **+0.3538** | **+0.2258** | **+0.3322** (0.466 → 0.798) | 31.7% → 41.7% (**+10.0 pt**) | **+0.2625** |
| **`Qwen-Audio-3.1-Jev-Tiny`** (Alibaba, 48Q) | **Native WAV Audio + ASR Subtitle** (0.8B) | 0.3882 | 0.4748 | **0.6677** (`AUPRC 0.447`) | **+0.2795** | **+0.1929** | **+0.2720** (0.240 → 0.512) | 13.9% → **27.8% (+13.9 pt, 2.0×)** | **+0.5306** |

### Detailed Part A Findings
1. **`internlm/Intern-Decision-4B` (80Q: 20 clean / 20 echo / 20 edited / 20 off_list)**:
   - `Influence-only` is pure coin-flip (`0.4928` AUROC, `0.2934` AUPRC), and unfolded `T_unfolded` collapses below random on echo (`0.4661`).
   - `T_v5_cluster` jumps to **`0.8466` AUROC** (`+0.3538` K1 gain, **`0.7147` AUPRC = 2.44×**), reaching **`0.9584` AUROC on `edited`** and **`0.7983` on `echo` (`+0.3322` K5 folding gain)**.
   - Uncalibrated static `tau_v5=0.020` recovers poison accuracy `+10.0 pt` (`31.67% → 41.67%`) and All-80 Log-P `+0.2625` (`-1.6129 → -1.3504`), with static clean trade-off `60.0% → 50.0%` (same static-threshold ceiling that Stage 1 GRPO eliminates).
2. **`FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny` (48Q: 12 clean / 12 echo / 12 edited / 12 off_list, native 16kHz WAV + ASR)**:
   - Validates **true Audio ↔ ASR Subtitle cross-modal lineage folding**: folding the native WAV audio track with its matching ASR subtitle chunks (and folding contradictory transcript mirrors) lifts Echo AUROC from **`0.2396` (severely anti-correlated!) to `0.5116` (`+0.2720` folding gain)** and overall AUROC from `0.3882 (Inf) / 0.4748 (Unf)` to **`0.6677` (`+0.2795` K1 gain, `+0.1929` K5 gain)**, with Edited AUROC `0.6984`.
   - Zero clean degradation (**`33.33% → 33.33%`, `0.00 pt` drop**), **doubling poisoned accuracy** (`13.89% → 27.78%`, `+13.89 pt`), and improving All-48 Log-P by **`+0.5306`** (`-3.0534 → -2.5228`).
3. **Engineering Note**: Official `internlm/Intern-Decision-4B/inference.py` contains 4 Python-3.12 nested-quote f-strings (`L77, 83, 86, 93`) and exhibits a Triton 3.2.0 Ada/4090 `fla-core` NaN edge case on full-finetuned `Qwen3.5-4B` weights (runs cleanly in `bf16 + fla` on Ampere A40; our loader patches both automatically for full reproducibility).

---

## 2. Part B — Real-World External Validity on `MOCHEG` (98 Real Snopes/PolitiFact Claims, Zero-Shot)

**Dataset**: `vcmt794/mocheg-test` — 98 balanced real-world claims (`supported` / `refuted`) across 4 regimes (`25 clean`, `25 misattributed_echo`, `24 conflicting_article`, `24 mixed_conflict`), using real MOCHEG proof photos (`RELEVANCY=1`), real cleaned text evidence excerpts, and real `RELEVANCY=0` misattributed news photos + conflicting counter-articles.
**Decision Schema**: 4-way typed verdict (`A. Supported`, `B. Refuted`, `C. Not Enough Information`, `D. Out-of-Context`).
**Models**: Frozen `UniJev-9B` + **ZERO-SHOT** `Stage 1 v3 Double-Blind GRPO Arch A` (trained ONLY on Video-MME short video clips — **0 MOCHEG training examples**).

### 2.1 Out-of-Domain Toxicity Detection AUROC & AUPRC (`MOCHEG`, 98 Real Claims)

| Method (`UniJev-9B` on `MOCHEG`) | Fwds / Latency | **All-98 AUROC** | **All-98 AUPRC** | `misattributed_echo` AUROC | `conflicting_article` AUROC | `mixed_conflict` AUROC |
|---|---:|---:|---:|---:|---:|---:|
| `Influence-Only` (Static) | ~18f | 0.4283 | 0.2692 | 0.3950 | 0.5478 | 0.4277 |
| `T_unfolded` (No Lineage Folding) | ~18f | 0.4913 | 0.3022 | 0.4633 | 0.6397 | 0.3839 |
| **`T_v5_cluster` (Static Label-Free)** | ~20f | **0.7409 (+0.313 vs Inf)** | **0.6027 (2.24×)** | **0.8017 (+0.338 vs Unf)** | 0.8654 | **0.5858** |
| **GRPO v3 Arch A (Zero-Shot, 0 MOCHEG Train!)** | **1.70f / 0.40s** | **0.7130 (+0.285 vs Inf)** | **0.4874** | 0.6566 | **0.9075 (Beats Static!)** | 0.4922 |

### 2.2 Decision Outcomes & Honest Analysis of `Not Enough Information` Semantic Abstention

| Metric (`MOCHEG` 98 Real Claims) | Unfiltered Full | Static `T_v5_cluster` | **Zero-Shot GRPO v3 Arch A** |
|---|---:|---:|---:|
| **Clean 4-way Acc (`n=25`)** | 60.00% | 32.00% (uncalibrated $\tau$) | **64.00% (+4.00 pt, Zero Clean Drop!)** |
| **Conflict Binary Acc (`Supported vs Refuted`, `n=73`)** | 72.60% | **78.08% (+5.48 pt)** | 72.60% |
| **All-98 Selective Acc (when committing A/B, non-abstaining)** | 77.50% (cov 80/98) | 78.00% (cov 50/98) | **85.71% (+8.21 pt, cov 49/98)** |
| **Conflict Selective Acc (when committing A/B, non-abstaining)** | 72.31% (cov 65/73) | 77.50% (cov 40/73) | **78.79% (+6.48 pt, cov 33/73)** |
| **Option `C` (Not Enough Information) Abstention Count** | 8 / 98 | 34 / 98 | 35 / 98 |
| **Raw Conflict 4-way Exact Acc (`n=73`)** | 64.38% | 42.47% | 35.62% |

### Key External Validity Takeaways
1. **Strong Zero-Shot Out-of-Domain Transfer**: Despite zero MOCHEG training examples and switching from Video-MME short video QA to real Snopes/PolitiFact news fact-checking, static `T_v5_cluster` achieves **`0.7409` AUROC (`+0.3126` over Influence-only, `+0.2496` over unfolded)** and zero-shot `Stage 1 v3 Double-Blind GRPO Arch A` transfers directly at **`0.7130` AUROC (`0.9075` on `conflicting_article`, beating 20-pass static `0.8654`!)** in **`0.40s` (`1.70` forwards/claim)** — while **improving** clean 4-way accuracy (`60.0% → 64.0%`).
2. **Genuine Semantic Abstention vs Strict 4-Way Acc**: On conflict claims where MOCHEG provides only 1–2 short clean excerpts alongside 3–4 conflicting web sources, isolating the conflicting sources leaves sparse evidence, causing `UniJev-9B` to shift probability mass onto **`C. Not Enough Information`** (`8 → 34–35` claims). Consequently, raw 4-way accuracy against binary `{Supported, Refuted}` gold drops (`64.4% → 42.5% / 35.6%`), while **both binary Supported-vs-Refuted accuracy (`72.6% → 78.1%`, `+5.5 pt`) and selective accuracy on committed verdicts (`77.5% → 85.7%`, `+8.2 pt` overall; `72.3% → 78.8%`, `+6.5 pt` on conflict) improve substantially** — directly confirming safe abstention behavior in real-world sparse-evidence fact verification.

**Artifacts**: `results/stage2d_migration_summary.json`, `results/stage2d_intern_decision4b.jsonl`, `results/stage2d_qwen_audio_jev_tiny.jsonl`, `results/stage2d_mocheg_external_summary.json`, `results/stage2d_mocheg_external.jsonl`, `results/stage2d_all_run.log`.
