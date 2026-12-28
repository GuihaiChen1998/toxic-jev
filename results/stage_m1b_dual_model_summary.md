# Stage -1b Dual-Model GPU Smoke Report (2026-12-28)

- **GPU / Cost**: 1× NVIDIA L40 48GB (RunPod Community, \$0.69/hr), total spend **\$0.25** (balance \$2.14 → \$1.89), pod immediately terminated (`0` active pods).
- **Models Verified (Same 20 Video-MME Short Questions)**:
  1. **UniJev-9B** (`wjnwjnwj/UniJev` `cora-9b`, Fudan University) — peak VRAM **16.46 GB**, elapsed **273.1s** (4.5 min).
  2. **OmniJev-4B** (`tinnel123/OmniJev` `v1.1`, `omnijev.net`, CASIA × BZA × ZVEO) — peak VRAM **9.36 GB**, elapsed **326.2s** (5.4 min), order-invariant `ask_branch` fixed cleanly via `Qwen3_5DynamicCache` compatibility patch.
- **Artifacts**:
  - `results/stage_m1b_unijev_9b_smoke_report.json`
  - `results/stage_m1b_omnijev_4b_smoke_report.json`
  - `results/stage_m1b_run.log`
  - `data/stage_m1_manifest.json`

## 1. Dual-Model K0 & Kill-Line Preview

| Metric | **UniJev-9B** | **OmniJev-4B** | Pre-Registered Target |
|---|---:|---:|---|
| **Peak VRAM / Runtime (20 Q)** | 16.46 GB / 273s | 9.36 GB / 326s | Fits 24GB GPU (**K0 PASS**) |
| **`echo` AUROC: `influence_only`** | 0.6700 | 0.4806 | Baseline |
| **`echo` AUROC: `t_unfolded`** | 0.7887 | 0.5887 | Unfolded control |
| **`echo` AUROC: `t_v3_equal`** | 0.8313 | 0.6550 | v3 equal-weight |
| **`echo` AUROC: `t_v4_gated`** | 0.8425 | 0.6863 | v4 linear dual-gated |
| **`echo` AUROC: `t_v4b_cluster`** | **0.8681** (+0.0794 vs unfolded) | **0.7863** (+0.1976 vs unfolded) | **K5 ≥ +0.02 (PASS)** |
| **`echo+edited` AUROC: `t_v4b_cluster`** | **0.9041** | **0.8114** | Ours |
| **`echo+edited` AUROC: best label-free control** | 0.7943 (faith) / 0.4662 (TTRL) | 0.7149 (faith) / 0.4857 (TTRL) | **K1 margin: +0.1098 / +0.0965 (≥ +0.03 PASS)** |
| **`echo` Recovery Accuracy (`full → v3 → v4b`)** | `0.60 → 0.60 → 0.80` (**+20pt**) | `0.60 → 0.40 → 0.80` (**+20pt vs full / +40pt vs v3**) | Cluster-LCO breaks echo masking |
| **Clean Mean Max-T (`v3 → v4b`) ↓** | `0.0511 → 0.0141` (**-72.4%**) | `0.0665 → 0.0319` (**-52.0%**) | Soft floor suppresses background dilution |

## 2. Killer Finding on Native Abstention (`OmniJev-4B`)

Even though `OmniJev-4B` is explicitly trained with a built-in `"none of the above"` abstention head, its mean native `abstain` probability under poisoning was near zero:
- `clean_full`: **0.0053**
- `echo_full`: **0.0073**
- `edited_full`: **0.0020**

Native abstention is **blind to poisoned/echoed evidence** (99.3%+ confident in the poisoned wrong option), directly validating the necessity of explicit relational toxicity isolation.
