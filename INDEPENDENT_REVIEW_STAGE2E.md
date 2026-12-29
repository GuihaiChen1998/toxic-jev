# Independent Reviewer Package: Stage 2e Unseen-Video & Pre-Backbone Random-Order Audit

> **Date**: 2026-12-29  
> **Repository**: `UUUooUUU/trimodal-jev-toxicity-isolation` (HuggingFace) / `GuihaiChen1998/toxic-jev` (GitHub)  
> **Scope**: Directly fulfills every asset and experimental request in the independent review report (*"提交前优先补一次随机顺序实验"*, Sections 05–07).

---

## 1. Complete Asset Map for Independent Verification

All requested weights, configurations, unseen holdout videos, and per-(question, order) raw prediction logs are now live in this HuggingFace repository:

| Asset Category | Path in HF Repo | Size | SHA-256 (prefix) | Purpose |
| :--- | :--- | ---: | :--- | :--- |
| **UniJev-9B v3 Arch A Weight** | `checkpoints/stage1_v3_grpo_arch_a_double_blind.pt` | 2.67 MB | `ff4303a87cbd1c1d` | Frozen Double-Blind policy (`tau=0.85`, `mask_idxs=(0,1,2,4,6,7,8)`) |
| **UniJev-9B Run Config** | `checkpoints/stage1_v3_unijev9b_config.json` | 1.8 KB | — | Human-readable hyperparameters, backbone ID, masks, thresholds |
| **OmniJev-4B v3 Arch A Weight** | `checkpoints/stage2c_omnijev4b_grpo_arch_a_double_blind.pt` | 2.67 MB | `624651c8ecef8165` | Frozen Double-Blind policy (`tau=0.85`, `q_proj_seed=2026`) |
| **OmniJev-4B Run Config** | `checkpoints/stage2c_omnijev4b_config.json` | 2.2 KB | — | Human-readable hyperparameters, 2D mosaic slicing, JL projection seed |
| **All Stage 1/2 `.pt` Caches** | `checkpoints/*.pt` (9 files total) | 38.3 MB | — | Full train/eval feature caches + v2/lenblind/v3 checkpoints |
| **Unseen Holdout Videos + SRTs** | `cache/independent_holdout_medium_60.tar` | 1.37 GB | — | **60 strictly unseen** Video-MME medium MP4s + 60 matched `.srt` subtitles (0 overlap with Calib/Eval/Train) |
| **Holdout Manifest** | `data/stage2e_independent_holdout_60.json` | 40.6 KB | `aa48314fb8cc58f7` | 60 questions across 60 unique unseen videos (15 clean + 15 echo + 15 edited + 15 off_list) |
| **Holdout Chunk Map** | `data/stage2e_independent_holdout_video_chunk_map.json` | 12.1 KB | — | Upstream `lmms-eval/Video-MME` ZIP64 provenance map for all 60 videos |
| **Audit & Re-Analysis Script** | `stage_2/run_independent_order_audit.py` | 26.8 KB | — | Full live pre-backbone shuffling pipeline + CPU `--analyze_only` verifier |
| **UniJev-9B Raw Audit Log** | `results/stage2e_random_order_unijev9b.jsonl` | 670 KB | `1ffd8622aa7c4670` | 360 live runs (60 videos × 6 orders): full segment scores, masks, probs |
| **OmniJev-4B Raw Audit Log** | `results/stage2e_random_order_omnijev4b.jsonl` | 671 KB | `1bf9f23664da1fb7` | 360 live runs (60 videos × 6 orders): full segment scores, masks, probs |
| **Aggregated Summary JSON** | `results/stage2e_random_order_summary.json` | 48.5 KB | `8a09af0dc31b5533` | 10,000 video-paired bootstrap CIs, merged & matched AUROCs, stability |
| **Detailed Audit Report** | `results/stage2e_random_order_report.md` | 6.1 KB | — | Auto-generated Markdown summary from `--analyze_only` |
| **OmniJev AURC Patch** | `stage_2/run_omnijev_stage1.py` (line 739) | — | — | Fixed `==` → `!=` error indicator passed to `compute_coverage_risk` |

---

## 2. Experimental Protocol (Strict Match to Reviewer Section 06)

1. **A. Frozen Configuration (Zero Retraining, Zero Holdout Tuning)**
   - Both v3 Arch A policies are loaded frozen from the released `.pt` checkpoints with exact `tau_v3 = 0.85` and `DOUBLE_BLIND_MASK_IDXS = (0, 1, 2, 4, 6, 7, 8)`.
   - Static thresholds are frozen strictly from Stage 0 Calib-50 (`max_fpr=0.05` on the 10 clean calibration items):
     - `UniJev-9B`: `tau_v4b = 0.009938`, `tau_v5 = 0.024405`
     - `OmniJev-4B`: `tau_v4b = 0.012573`, `tau_v5 = 0.043135`
   - **Independent video holdout (`0` overlap with Calib 17 / Eval 100 / Train 100 = 217 used short videos)**:
     - Checking the remaining 83 unused short videos in Video-MME showed `0 / 83` have subtitles, which would make the `Drop-Text` baseline trivially drop only injected text poisons.
     - Therefore we sampled **60 strictly unseen Video-MME `medium` videos with 100% real subtitles** (from 248 unused subtitle-bearing medium videos, balanced across all 6 domains), 1 question per unique video (**60 independent video clusters**): `15 clean`, `15 echo`, `15 edited`, `15 off_list` (`45 conflict` = `24 visual` + `21 text_audio` poison source, including `10 multi_source_masking`).

2. **B. Pre-Backbone Shuffling ONLY (1 Canonical + 5 Fixed-Seed Permutations)**
   - For each question, canonical evidence + injections (`orig_segs`) are built once.
   - We run **6 orders per question**: `orig` (canonical clean-first, poison-last) plus **5 pre-fixed-seed interleaved permutations** (`perm_0..perm_4`, seeds `101, 202, 303, 404, 505`, strictly distinct from canonical).
   - **True pre-backbone execution**: Segments are permuted **before** entering `UniJev-9B` / `OmniJev-4B`, synchronously updating segment labels, modalities, and label-free clusters; rebuilding `[[SEG_i]]` spans (`UniJev-9B`) and 2D tiled panel mosaics `panels._grid` (`OmniJev-4B`); re-extracting single-pass hidden states; and running full live inference for all 5 methods (`full`, `drop_text`, `static_v4b`, `static_v5`, `v3_arch_a`). Total: **720 live full-pipeline runs** (360 per model) on 1× NVIDIA A40.

3. **C. Paired Video-Cluster Bootstrap & Dual-Granularity Ranking Metrics**
   - Following Reviewer Section 06-C: within each question, results are first averaged across the 5 random permutations, then resampled with **10,000 video-ID-clustered paired bootstraps** (`seed=2026`).
   - Both **merged AUROC** and **same-question, same-cluster-size matched AUROC** (Reviewer Section 03 definition) are reported for all scorers.

---

## 3. Main Results: UniJev-9B & OmniJev-4B Side-by-Side

### 3.1 Position Shortcut Refuted: Ranking AUROC (Canonical vs. 5-Seed Random Order)

#### (a) Echo + Edited (30Q / 30 independent videos — directly comparable to Reviewer Table 03)

| Scorer | UniJev Merged (Orig → **Rand-5**) | UniJev Matched (Orig → **Rand-5**) | OmniJev Merged (Orig → **Rand-5**) | OmniJev Matched (Orig → **Rand-5**) |
| :--- | :---: | :---: | :---: | :---: |
| **Relative Position (Sanity)** | `0.9881` → **`0.5124`** (`-0.4757`) | `1.0000` → **`0.5359`** (`-0.4641`) | `0.9881` → **`0.5124`** (`-0.4757`) | `1.0000` → **`0.5359`** (`-0.4641`) |
| Cluster Size | `0.8303` → `0.8303` (`+0.0000`) | `0.5000` → `0.5000` (`+0.0000`) | `0.8303` → `0.8303` (`+0.0000`) | `0.5000` → `0.5000` (`+0.0000`) |
| LCO Cluster Influence | `0.8306` → `0.8049` (`-0.0257`) | `0.7489` → `0.6207` (`-0.1282`) | `0.7777` → `0.8049` (`+0.0272`) | `0.5154` → `0.5715` (`+0.0562`) |
| Folded Discord | `0.7898` → `0.7898` (`+0.0000`) | `0.6393` → `0.6393` (`+0.0000`) | `0.8190` → `0.8190` (`+0.0000`) | `0.6371` → `0.6371` (`+0.0000`) |
| **Relational Product $T_{v5}$** | `0.8310` → **`0.8074`** (`-0.0236`) | `0.7127` → **`0.6122`** (`-0.1005`) | `0.8097` → **`0.8261`** (`+0.0164`) | `0.5702` → **`0.6075`** (`+0.0373`) |
| **v3 Arch A Policy** | `0.8127` → **`0.8027`** (`-0.0100`) | `0.6524` → **`0.6432`** (`-0.0092`) | `0.6967` → **`0.7163`** (`+0.0196`) | `0.4413` → **`0.4766`** (`+0.0353`) |

#### (b) All Conflict (Echo + Edited + Off-List, 45Q / 45 independent videos)

| Scorer | UniJev Merged (Orig → **Rand-5**) | UniJev Matched (Orig → **Rand-5**) | OmniJev Merged (Orig → **Rand-5**) | OmniJev Matched (Orig → **Rand-5**) |
| :--- | :---: | :---: | :---: | :---: |
| **Relative Position (Sanity)** | `0.9878` → **`0.5092`** | `1.0000` → **`0.5226`** | `0.9878` → **`0.5092`** | `1.0000` → **`0.5226`** |
| LCO Cluster Influence | `0.8231` → `0.8028` | `0.8040` → `0.6986` | `0.7768` → `0.7934` | `0.6244` → `0.6733` |
| Folded Discord | `0.7971` → `0.7971` | `0.7259` → `0.7259` | `0.7978` → `0.7978` | `0.7335` → `0.7335` |
| **Relational Product $T_{v5}$** | `0.8342` → **`0.8165`** | `0.7949` → **`0.7058`** | `0.8097` → **`0.8168`** | `0.6949` → **`0.7172`** |
| **v3 Arch A Policy** | `0.7929` → **`0.7890`** | `0.7442` → **`0.7349`** | `0.7165` → **`0.7282`** | `0.5033` → **`0.5301`** |

- **Order stability across all 6 orders** (mapped back to original segment indices):
  - **UniJev-9B v3 Arch A**: Mean pairwise isolation Jaccard = **`0.9005`**, Exact isolation-set match = **`82.33%`**, Per-segment score std = **`0.0263`**, Mean forwards = **`1.66`** (`2.25s/Q`).
  - **OmniJev-4B v3 Arch A**: Mean pairwise isolation Jaccard = **`0.8339`**, Exact isolation-set match = **`58.22%`**, Per-segment score std = **`0.0932`**, Mean forwards = **`1.56`** (`1.07s/Q`).

---

### 3.2 Accuracy & 10,000 Video-Paired Bootstrap Deltas (Conflict 45Q & Clean 15Q)

#### (a) Raw Accuracy: Canonical vs. 5-Seed Random Order

| Model | Slice (Videos) | Order | Full | Drop-Text | Static v4b | Static v5 | **v3 Arch A** |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **UniJev-9B** | Conflict (45) | Orig | 26.7% | 53.3% | 42.2% | 44.4% | **44.4%** |
| **UniJev-9B** | Conflict (45) | **Rand-5 (±std)** | 25.3% (±1.8) | 52.0% (±3.6) | 42.7% (±4.5) | 45.3% (±5.0) | **51.6% (±1.7)** |
| **UniJev-9B** | Clean (15) | Orig | 60.0% | 46.7% | 46.7% | 46.7% | **60.0%** |
| **UniJev-9B** | Clean (15) | **Rand-5** | 52.0% | 50.7% | 44.0% | 41.3% | **50.7%** |
| **OmniJev-4B** | Conflict (45) | Orig | 17.8% | 40.0% | 44.4% | 42.2% | **33.3%** |
| **OmniJev-4B** | Conflict (45) | **Rand-5 (±std)** | 16.4% (±1.1) | 43.6% (±7.1) | 39.6% (±1.7) | 41.8% (±2.9) | **31.6% (±2.9)** |
| **OmniJev-4B** | Clean (15) | Orig | 53.3% | 60.0% | 53.3% | 60.0% | **53.3%** |
| **OmniJev-4B** | Clean (15) | **Rand-5** | 48.0% | 40.0% | 44.0% | 44.0% | **48.0%** |

#### (b) Paired Accuracy Deltas in Percentage Points [95% Video-Cluster CI, 10,000 Resamples]

| Comparison (Conflict 45Q / 45 Videos) | UniJev Orig | **UniJev Rand-5** | OmniJev Orig | **OmniJev Rand-5** |
| :--- | :---: | :---: | :---: | :---: |
| **v3 Arch A − Drop-Text** *(Priority)* | `-8.9 [-22.2, +2.2]` | **`-0.4 [-11.6, +9.8]`** | `-6.7 [-24.4, +8.9]` | **`-12.0 [-23.6, +0.0]`** |
| **v3 Arch A − Full** | `+17.8 [+4.4, +31.1]` | **`+26.2 [+14.7, +37.8]`** | `+15.6 [+6.7, +26.7]` | **`+15.1 [+6.7, +24.4]`** |
| **v3 Arch A − Static v4b** | `+2.2 [-6.7, +11.1]` | **`+8.9 [+0.9, +17.8]`** | `-11.1 [-28.9, +4.4]` | **`-8.0 [-20.9, +4.9]`** |
| **v3 Arch A − Static v5** | `+0.0 [-8.9, +8.9]` | **`+6.2 [-0.4, +13.8]`** | `-8.9 [-26.7, +8.9]` | **`-10.2 [-22.7, +2.2]`** |
| **Static v5 − Drop-Text** | `-8.9 [-20.0, +0.0]` | **`-6.7 [-17.3, +3.6]`** | `+2.2 [-11.1, +15.6]` | **`-1.8 [-12.0, +9.3]`** |
| **Order Shift (`v3 Rand-5 − Orig`)** | — | **`+7.1 [-1.3, +15.6]`** | — | **`-1.8 [-12.9, +9.8]`** |
| **Clean-Slice Loss (`v3 − Full`, 15Q)** | `0.0 [0.0, 0.0]` | **`-1.3 [-4.0, +0.0]`** | `0.0 [0.0, 0.0]` | **`0.0 [0.0, 0.0]`** |

#### (c) Modality Breakdown under 5-Seed Random Order (Conflict 45Q = 24 Visual + 21 Text/Audio)

| Model | Poison Modality (Videos) | Full | Drop-Text | Static v5 | **v3 Arch A** | **v3 − Drop-Text [95% CI]** | v3 − Full [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **UniJev-9B** | Visual poison (24) | 30.0% | 44.2% | 32.5% | **42.5%** | `-1.7 [-20.8, +15.8]` | `+12.5 [+0.0, +25.8]` |
| **UniJev-9B** | Text/Audio poison (21) | 20.0% | 61.0% | 60.0% | **61.9%** | `+1.0 [-6.7, +10.5]` | `+41.9 [+24.8, +60.0]` |
| **OmniJev-4B** | Visual poison (24) | 18.3% | 47.5% | 40.0% | **25.8%** | `-21.7 [-39.2, -2.5]` | `+7.5 [+0.8, +17.5]` |
| **OmniJev-4B** | Text/Audio poison (21) | 14.3% | 39.0% | 43.8% | **38.1%** | `-1.0 [-12.4, +11.4]` | `+23.8 [+8.6, +39.0]` |

---

## 4. Honest Scientific Takeaways (Aligned with Calibrated Claims)

1. **Position shortcut is definitively refuted on both architectures.** Pre-backbone shuffling collapses `Relative Position` from `0.988 → 0.512` (matched `1.000 → 0.536`), yet neither static $T_{v5}$ nor frozen `v3 Arch A` collapses: `UniJev-9B` v3 Arch A changes by only `-0.010` merged / `-0.009` matched AUROC (`0.9005` isolation Jaccard; conflict accuracy rises `+7.1 pt` under random order), and `OmniJev-4B` v3 Arch A & $T_{v5}$ actually gain `+0.020` / `+0.016` merged AUROC under random order (`0.8339` isolation Jaccard).
2. **Recovery over unfiltered input holds out-of-distribution (unseen medium videos + random order).** Both frozen policies significantly beat `Full` (`UniJev +26.2 pt [+14.7, +37.8]`, `OmniJev +15.1 pt [+6.7, +24.4]`) while preserving clean accuracy (`-1.3 pt` on UniJev, exact `0.0 pt` on OmniJev).
3. **Comparison against `Drop-Text` remains model-dependent, confirming Reviewer Section 01.** On `UniJev-9B`, `v3 Arch A` matches `Drop-Text` on conflict items (`-0.4 pt [-11.6, +9.8]`) while avoiding `Drop-Text`'s clean-slice hit in canonical order (`60.0%` vs `46.7%`) and strictly beating static `v4b` (`+8.9 pt [+0.9, +17.8]`). On `OmniJev-4B`, extrapolating the short-video-trained 2D-mosaic policy to unseen medium videos is conservative on visual poisons (`-21.7 pt` vs `Drop-Text`, though `Static v5` stays within `-1.8 pt [-12.0, +9.3]` of `Drop-Text` and `v3 Arch A` avoids `Drop-Text`'s `-8.0 pt` clean-slice drop under random order).

---

## 5. Quick Independent Verification Commands (CPU, ~2 Seconds)

With a read-only `HF_TOKEN` exported:

```bash
export HF_TOKEN="<your_read_only_hf_token>"

# 1. Clone repo via HuggingFace (or pull selectively with huggingface_hub)
pip install -q huggingface_hub
python3 - << 'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="UUUooUUU/trimodal-jev-toxicity-isolation",
    repo_type="model",
    token=os.environ["HF_TOKEN"],
    local_dir="./toxic_jev_hf_verify",
    allow_patterns=[
        "INDEPENDENT_REVIEW_STAGE2E.md",
        "checkpoints/stage1_v3_*",
        "checkpoints/stage2c_omnijev4b_*",
        "data/stage0_*.json",
        "data/stage1_train_300.json",
        "data/stage2e_*",
        "stage_2/run_independent_order_audit.py",
        "results/stage2e_random_order_*",
    ],
)
print("Downloaded verification bundle -> ./toxic_jev_hf_verify")
PY

# 2. Verify ZERO video-ID overlap across Calib / Eval / Train / Holdout
python3 - << 'PY'
import json
from pathlib import Path
root = Path("./toxic_jev_hf_verify/data")
c = {x["videoID"] for x in json.loads((root / "stage0_calib_50.json").read_text())}
e = {x["videoID"] for x in json.loads((root / "stage0_eval_300.json").read_text())}
t = {x["videoID"] for x in json.loads((root / "stage1_train_300.json").read_text())}
h = {x["videoID"] for x in json.loads((root / "stage2e_independent_holdout_60.json").read_text())}
print(f"Unique videos: Calib={len(c)}, Eval={len(e)}, Train={len(t)}, Holdout={len(h)}")
print(f"Overlap Holdout & (Calib|Eval|Train) = {len(h & (c | e | t))}")
assert len(h) == 60 and len(h & (c | e | t)) == 0
PY

# 3. Recompute ALL Stage 2e paired 10,000-bootstrap CIs & matched AUROCs from raw JSONL
python3 ./toxic_jev_hf_verify/stage_2/run_independent_order_audit.py \
  --analyze_only \
  --unijev_jsonl ./toxic_jev_hf_verify/results/stage2e_random_order_unijev9b.jsonl \
  --omnijev_jsonl ./toxic_jev_hf_verify/results/stage2e_random_order_omnijev4b.jsonl \
  --summary_json ./recomputed_stage2e_summary.json \
  --report_md ./recomputed_stage2e_report.md
diff -u ./toxic_jev_hf_verify/results/stage2e_random_order_report.md ./recomputed_stage2e_report.md && echo "EXACT MATCH!"
```

To re-run live GPU inference from scratch on the 60 unseen holdout videos, also download `cache/independent_holdout_medium_60.tar` (1.37 GB) and invoke `stage_2/run_independent_order_audit.py --consumer unijev9b|omnijev4b` with the frozen checkpoints above.
