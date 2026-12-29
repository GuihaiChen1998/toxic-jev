---
tags:
  - multimodal
  - decision-model
  - jev
  - evidence-isolation
  - research
---

# Trimodal Jev Toxicity Isolation (`UUUooUUU/trimodal-jev-toxicity-isolation`)

Research artifact, code, checkpoints, datasets, paper source, and experimental results repository for **Lineage-Aware Relational Toxicity Isolation for Multimodal Decision Models (Jev)**.

---

## 🚀 Latest: Stage 3 Full Audit Response (Batches A–D + 120-Video Locked Confirmation)

> **Start here for the complete Stage 3 reviewer audit (Batches A, B, C Dev-30, C Locked Confirm-120, D01–D03)**: [**`INDEPENDENT_REVIEW_STAGE3.md`**](./INDEPENDENT_REVIEW_STAGE3.md)

- **Shortcut-Free, Cluster-Size-Blind `v4_amortized` Checkpoints & Train Caches**:
  - `checkpoints/stage3_v4_unijev9b_amortized.pt` + `checkpoints/stage3_v4_unijev9b_amortized_config.json` + `checkpoints/stage3_v4_unijev9b_train216.pt`
  - `checkpoints/stage3_v4_omnijev4b_amortized.pt` + `checkpoints/stage3_v4_omnijev4b_amortized_config.json` + `checkpoints/stage3_v4_omnijev4b_train216.pt`
- **Headline Locked Confirm-120 Results (`UniJev-9B v4_amortized`, `N=120` strictly unseen videos, locked `tau=0.45`, fixed `N=12`, zero cluster-size/modality/template shortcuts)**:
  - **Clean Subtitle Retention**: `96%–99%` across all conflict conditions (`neutral`: `53.3%` vs `Full 54.2%`, `66.7% = 100%` of Full on `subtitle_necessary`).
  - **Beats `Drop-Text` (95% CIs > 0)**: `false_echo` **`+10.8 pt [+1.7, +20.0]`** (`+15.0 pt` sub_nec, AUROC `0.984`), `false_echo_stripped` (ALL prefixes stripped) **`+9.2 pt [+0.8, +18.3]`** (`+16.7 pt [+5.0, +30.0]` sub_nec, **AUROC `0.981`/`0.987`**), `true_echo` **`+14.2 pt [+5.8, +22.5]`**.
  - **Cross-Modal Visual & Mixed Conflicts**: `false_visual_contradict` **`60.8%`** (**`100%` visual poison deleted, `AUROC = 1.000`**, **`+51.7 pt [+42.5, +60.8]`** vs `Drop-Text`, **`+37.5 pt`** vs `Full`/`Drop-Multi`); `false_mixed` **`48.3%`** (**`+40.0 pt [+30.8, +49.2]`** vs `Drop-Text`/`Full`, **`+27.5 pt`** vs `Drop-Multi`, AUROC `0.973`).
  - **Beats `Dedup-1` & `Drop-Multi`**: `false_single` (`r=1`) **`+15.0 pt [+9.2, +21.7]`** vs `Dedup-1` and **`+11.7 pt [+5.0, +18.3]`** vs `Drop-Multi` (**AUROC `0.970`**).
  - **Honest `OmniJev-4B` Architectural Boundary & Batch D**: D01 (8 variants × 5 seeds) proves `UniJev-9B` succeeds from pure hidden states (`hidden_only_no_struct = 0.8351`), whereas `OmniJev-4B`'s prefix-only `prefix_h` caps single-pass AUROC at `0.58–0.67` while black-box `Static T_v5` achieves **`0.976` AUROC** (`+42.5 pt` vs `Drop-Text` on Confirm-40). D03 L40 CUDA timing: **`6.39×–9.78×`** speedup (`UniJev-9B`, `+19 MB` VRAM) and **`13.2×–25.1×`** (`OmniJev-4B`).

---

## 🔍 Prior: Independent Reviewer Package (Stage 2e Unseen-Video & Random-Order Audit)

> **Stage 2e audit**: [**`INDEPENDENT_REVIEW_STAGE2E.md`**](./INDEPENDENT_REVIEW_STAGE2E.md)

All resources requested for independent reproduction and position-shortcut auditing are uploaded and verified:

- **Frozen v3 Arch A Policy Checkpoints & Run Configs**:
  - `checkpoints/stage1_v3_grpo_arch_a_double_blind.pt` + `checkpoints/stage1_v3_unijev9b_config.json` (**UniJev-9B**, `tau=0.85`, Double-Blind masked)
  - `checkpoints/stage2c_omnijev4b_grpo_arch_a_double_blind.pt` + `checkpoints/stage2c_omnijev4b_config.json` (**OmniJev-4B**, `tau=0.85`, `q_proj_seed=2026`, Double-Blind masked)
- **Strictly Unseen Independent Video Holdout (0 overlap with Calib/Eval/Train, 100% real subtitles)**:
  - `cache/independent_holdout_medium_60.tar` (1.37 GB: 60 unseen Video-MME medium MP4s + 60 matched `.srt` files)
  - `data/stage2e_independent_holdout_60.json` & `data/stage2e_independent_holdout_video_chunk_map.json`
- **Pre-Backbone 5-Seed Random-Order Audit Results (720 Live Runs: 60 unseen videos × 6 orders × 2 models)**:
  - `stage_2/run_independent_order_audit.py` (live inference + 2-second CPU `--analyze_only` verifier)
  - `results/stage2e_random_order_unijev9b.jsonl` (360 live runs) & `results/stage2e_random_order_omnijev4b.jsonl` (360 live runs)
  - `results/stage2e_random_order_summary.json` (10,000 video-paired bootstrap CIs) & `results/stage2e_random_order_report.md`

### Key Stage 2e Headlines (60 Unseen Videos, 5 Fixed-Seed Pre-Backbone Permutations)

| Model | Pos. Sanity AUROC (Orig → Rand-5) | v3 Arch A Merged AUROC (Orig → Rand-5) | v3 Arch A Matched AUROC (Orig → Rand-5) | Conflict Rand-5 v3 Acc | v3 − Full [95% CI] | v3 − Drop-Text [95% CI] | Clean Loss (Rand-5) | 6-Order Iso. Jaccard |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **UniJev-9B** | `0.988 → 0.512` | **`0.813 → 0.803`** (`-0.010`) | **`0.652 → 0.643`** (`-0.009`) | **51.6%** (±1.7) | **`+26.2 pt [+14.7, +37.8]`** | `-0.4 pt [-11.6, +9.8]` | `-1.3 pt [-4.0, +0.0]` | **`0.9005`** |
| **OmniJev-4B** | `0.988 → 0.512` | **`0.697 → 0.716`** (`+0.020`) | **`0.441 → 0.477`** (`+0.035`) | **31.6%** (±2.9) | **`+15.1 pt [+6.7, +24.4]`** | `-12.0 pt [-23.6, +0.0]` | **`0.0 pt [0.0, 0.0]`** | **`0.8339`** |

*(See [`INDEPENDENT_REVIEW_STAGE2E.md`](./INDEPENDENT_REVIEW_STAGE2E.md) for all-conflict 45Q tables, visual vs. text/audio breakdowns, SHA-256 checksums, and one-command verification scripts.)*

---

## Repository Layout

- `INDEPENDENT_REVIEW_STAGE2E.md` — Dedicated reviewer walkthrough for Stage 2e random-order & holdout audit.
- `paper/` — ACL 2027 manuscript source (`acl2027_toxic_jev/`), vector figure generator (`generate_figures.py`), compiled PDF (`acl2027_toxic_jev_compiled.pdf`), and Overleaf-ready archive (`acl2027_toxic_jev_overleaf.zip`).
- `checkpoints/` — All 9 `.pt` trained policies & feature caches (including UniJev-9B & OmniJev-4B v3 Arch A) + JSON run configs.
- `cache/` — Pre-bundled video archives (`stage0_videomme_117.tar` and `independent_holdout_medium_60.tar`).
- `data/` — Video-ID-disjoint split manifests (`stage0_calib_50.json`, `stage0_eval_300.json`, `stage1_train_300.json`, `stage2e_independent_holdout_60.json`).
- `stage_m1/`, `stage_0/`, `stage_1/`, `stage_2/` — Complete reproducible pipeline scripts (including `OmniJev-4B` AURC fix in `stage_2/run_omnijev_stage1.py`).
- `results/` — Per-question JSONL logs, summary JSONs, and Markdown reports across all stages (Stage 0, Stage 1 v2/v3, Stage 2a–2e).
- `docs/` — Research design documents (`design_trimodal_v4.md`) and environment/reproducibility guide (`environment_and_reproducibility.md`).

## Syncing Experiment Artifacts

```bash
python3 sync_to_hf.py --repo_id UUUooUUU/trimodal-jev-toxicity-isolation --local_dir .
```
