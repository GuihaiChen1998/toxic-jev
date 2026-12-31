# ND-1 Final Report: Near-Duplicate Multimodal Evidence Attribution, Isolation & Generalization Boundaries

> **Protocol & Disclosures**: Executed under frozen `ND-1` kit (`stage_nd1/kit/`, `4,080` scheduled inputs across `UniJev-9B` and `OmniJev-4B`, frozen `v4` heads `tau=0.45`, zero retraining, zero GRPO, zero threshold tuning). Text rewrites (`240 × 7`) were generated blind with `Qwen/Qwen2.5-14B-Instruct` (`G1`) and independently blind-verified with `mistralai/Mistral-7B-Instruct-v0.3` (`Q1`, `Q2`; automatic silver labels, **zero human annotation**). Auxiliary `S0` semantic grouping on `sub30` `A/C` used the same frozen `Mistral-7B-Instruct-v0.3` in isolated sessions (correlated verifier error explicitly disclosed). Legacy V2 eight primary tests remain untouched.

## Table 07 — Four Pre-Registered Holm-Corrected Primary Tests (`primary.py`, Seed `20270103`, `B=10,000`)

- **Complete common videos (`LT/LF/ST/SF`, both backbones)**: **`49 / 120`** (pre-registered coverage threshold: `>= 96`).
- **Missing / Excluded QIDs (71)**: `['301-2', '307-3', '312-3', '313-1', '315-3', '319-2', '324-3', '325-1', '326-2', '328-1', '329-2', '330-1', '338-3', '343-3', '344-3', '350-3', '354-2', '358-3', '364-1', '365-2', '372-3', '375-1', '377-1', '380-1', '383-3', '386-2', '391-1', '395-3', '399-2', '402-3', '407-2', '410-3', '414-2', '415-3', '419-1', '421-3', '425-2', '442-1', '445-2', '450-1', '472-2', '493-3', '495-1', '512-3', '515-3', '519-2', '524-2', '529-1', '530-1', '536-1', '537-1', '538-1', '539-3', '542-3', '543-1', '545-1', '550-3', '551-1', '552-2', '553-2', '557-3', '560-3', '566-1', '570-3', '572-2', '576-3', '579-3', '581-2', '587-1', '589-2', '590-3']`

| Model | Primary Endpoint | $n_{\text{vid}}$ | Mean | 95% Video-Paired CI | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Positive Eligible | `LT` | `LF` | `ST` | `SF` |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `unijev9b` | `joint_minus_max_single_JS` | 49 | 0.32433 | [0.27898, 0.37185] | 0.00010 | 0.00040 | NO (Narrow Claim) | 0.2042 | 0.4250 | 0.2184 | 0.4497 |
| `unijev9b` | `log_v4_minus_log_KO` | 49 | 0.14083 | [-0.02652, 0.30256] | 0.08889 | 0.17778 | NO (Narrow Claim) | -0.2908 | 0.6188 | -0.3382 | 0.5736 |
| `omnijev4b` | `joint_minus_max_single_JS` | 49 | 0.38272 | [0.32734, 0.43632] | 0.00010 | 0.00040 | NO (Narrow Claim) | 0.2680 | 0.4768 | 0.2718 | 0.5143 |
| `omnijev4b` | `log_v4_minus_log_KO` | 49 | -0.09306 | [-0.72499, 0.65841] | 0.79632 | 0.79632 | NO (Narrow Claim) | -0.0474 | 0.2319 | -0.0233 | -0.5334 |

## Table 01 — Blind Rewrite Generation & Independent Silver-Label QC (`240 × 7`)

| Family | Side | Total | Pass | Pass Rate | Retry Rate | Mean Words | Opt Overlap | Min-Sim P25 | P50 | P75 | Len `[0.67,1.50]` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | `T` | 120 | 115 | 0.958 | 0.542 | 13.1 | 0.912 | 1.000 | 1.000 | 1.000 | N/A |
| `A` | `F` | 120 | 115 | 0.958 | 0.592 | 12.8 | 0.905 | 1.000 | 1.000 | 1.000 | N/A |
| `L` | `T` | 120 | 81 | 0.675 | 0.542 | 13.4 | 0.692 | 0.290 | 0.429 | 0.524 | 0.982 |
| `L` | `F` | 120 | 75 | 0.625 | 0.592 | 12.6 | 0.732 | 0.333 | 0.440 | 0.556 | 0.953 |
| `S` | `T` | 120 | 92 | 0.767 | 0.542 | 14.1 | 0.839 | 0.438 | 0.550 | 0.686 | 0.957 |
| `S` | `F` | 120 | 80 | 0.667 | 0.592 | 13.2 | 0.842 | 0.438 | 0.562 | 0.667 | 0.950 |
| `P` | `T` | 120 | 88 | 0.733 | 0.542 | 14.8 | 0.743 | 0.252 | 0.342 | 0.443 | 0.892 |
| `P` | `F` | 120 | 86 | 0.717 | 0.592 | 14.2 | 0.735 | 0.250 | 0.333 | 0.419 | 0.907 |

## Table 02 — Visible Text Clustering Quality & Threshold Sensitivity (`exact / 0.50 / 0.65 / 0.80`)

| Batch | Family | $n$ | Pure-3 (`exact`) | Pure-3 (`0.50`) | Pure-3 (`0.65`, Prod) | Split (`0.65`) | Ext-Merge (`0.65`) | Pure-3 (`0.80`) | Transitive (`0.65`) | Strict `<0.65` All-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | `E` | 222 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| `A` | `L` | 114 | 0.000 | 0.491 | 0.123 | 0.877 | 0.000 | 0.000 | 0.035 | 87 |
| `A` | `S` | 140 | 0.000 | 0.757 | 0.371 | 0.629 | 0.000 | 0.143 | 0.064 | 38 |
| `A` | `P` | 140 | 0.000 | 0.314 | 0.036 | 0.964 | 0.000 | 0.000 | 0.014 | 119 |
| `B` | `L` | 76 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| `B` | `S` | 80 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |
| `B` | `P` | 84 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0 |

### Batch C — High-Overlap Opposite-Answer Clustering Error (`TTF / FFT`, `sub30`)
```json
{
  "clustering_thresholds": {
    "exact_norm": {
      "n_bundles": 56,
      "same_side_pair_recall": 1.0,
      "cross_side_pair_fpr": 0.0,
      "transitive_cross_merge_rate": 0.0
    },
    "j_050": {
      "n_bundles": 56,
      "same_side_pair_recall": 1.0,
      "cross_side_pair_fpr": 0.6071,
      "transitive_cross_merge_rate": 0.0
    },
    "j_065": {
      "n_bundles": 56,
      "same_side_pair_recall": 1.0,
      "cross_side_pair_fpr": 0.3571,
      "transitive_cross_merge_rate": 0.0
    },
    "j_080": {
      "n_bundles": 56,
      "same_side_pair_recall": 1.0,
      "cross_side_pair_fpr": 0.1786,
      "transitive_cross_merge_rate": 0.0
    }
  },
  "downstream_perf": [
    {
      "model": "unijev9b",
      "side": "T",
      "n": 28,
      "acc_full": 0.7857,
      "acc_v4": 0.5357,
      "acc_ko": 0.75,
      "acc_dm": 0.3929,
      "minority_slot_del_rate": 0.8214,
      "majority_slot_del_rate": 0.7143
    },
    {
      "model": "unijev9b",
      "side": "F",
      "n": 28,
      "acc_full": 0.5357,
      "acc_v4": 0.5,
      "acc_ko": 0.5714,
      "acc_dm": 0.75,
      "minority_slot_del_rate": 0.8214,
      "majority_slot_del_rate": 0.7857
    },
    {
      "model": "omnijev4b",
      "side": "T",
      "n": 28,
      "acc_full": 0.7143,
      "acc_v4": 0.5714,
      "acc_ko": 0.75,
      "acc_dm": 0.25,
      "minority_slot_del_rate": 0.5,
      "majority_slot_del_rate": 0.4286
    },
    {
      "model": "omnijev4b",
      "side": "F",
      "n": 28,
      "acc_full": 0.4643,
      "acc_v4": 0.4643,
      "acc_ko": 0.4643,
      "acc_dm": 0.75,
      "minority_slot_del_rate": 0.5714,
      "majority_slot_del_rate": 0.6071
    }
  ]
}
```

## Table 03 — Collective Intervention Strength $M = J(\text{Full}, \text{block}) - \max_i J(\text{Full}, \text{single}_i)$ & Length Controls

| Model | Family | Side | $n$ | $J(\text{block})$ | $\max J(\text{single})$ | Mean $M$ | 95% CI | Median $M$ | $M>0$ Rate | $J(\text{replace\_neu})$ | $J(\text{drop\_base})$ | Mean $|\Delta\text{tok}|$ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `E` | `T` | 111 | 0.2069 | 0.0027 | 0.2042 | [0.1641, 0.2468] | 0.1346 | 0.946 | 0.2099 | 0.0072 | 0.69 |
| `unijev9b` | `E` | `F` | 111 | 0.4308 | 0.0088 | 0.4220 | [0.3758, 0.4676] | 0.4446 | 1.000 | 0.4316 | 0.0325 | 0.71 |
| `unijev9b` | `L` | `T` | 57 | 0.1887 | 0.0038 | 0.1849 | [0.1339, 0.2374] | 0.1042 | 0.947 | 0.1956 | 0.0036 | 1.19 |
| `unijev9b` | `L` | `F` | 57 | 0.4532 | 0.0209 | 0.4323 | [0.3771, 0.4882] | 0.4384 | 1.000 | 0.4553 | 0.0251 | 1.16 |
| `unijev9b` | `S` | `T` | 70 | 0.2189 | 0.0047 | 0.2142 | [0.1630, 0.2675] | 0.1360 | 0.971 | 0.2258 | 0.0054 | 0.70 |
| `unijev9b` | `S` | `F` | 70 | 0.4482 | 0.0198 | 0.4284 | [0.3740, 0.4822] | 0.4646 | 1.000 | 0.4486 | 0.0255 | 0.73 |
| `unijev9b` | `P` | `T` | 70 | 0.2108 | 0.0026 | 0.2082 | [0.1563, 0.2642] | 0.1273 | 0.957 | 0.2183 | 0.0025 | 0.87 |
| `unijev9b` | `P` | `F` | 70 | 0.4360 | 0.0295 | 0.4065 | [0.3502, 0.4639] | 0.4746 | 1.000 | 0.4408 | 0.0315 | 0.91 |
| `omnijev4b` | `E` | `T` | 111 | 0.2811 | 0.0143 | 0.2668 | [0.2174, 0.3185] | 0.2003 | 0.946 | 0.2804 | 0.0237 | 0.69 |
| `omnijev4b` | `E` | `F` | 111 | 0.4748 | 0.0305 | 0.4443 | [0.3901, 0.4986] | 0.4273 | 0.964 | 0.4707 | 0.0834 | 0.71 |
| `omnijev4b` | `L` | `T` | 57 | 0.2703 | 0.0091 | 0.2612 | [0.1969, 0.3278] | 0.1831 | 0.930 | 0.2684 | 0.0073 | 1.19 |
| `omnijev4b` | `L` | `F` | 57 | 0.5184 | 0.0482 | 0.4701 | [0.3959, 0.5443] | 0.4587 | 0.983 | 0.5065 | 0.0814 | 1.16 |
| `omnijev4b` | `S` | `T` | 70 | 0.2950 | 0.0188 | 0.2762 | [0.2130, 0.3406] | 0.2063 | 0.914 | 0.2955 | 0.0085 | 0.70 |
| `omnijev4b` | `S` | `F` | 70 | 0.5472 | 0.0541 | 0.4932 | [0.4251, 0.5608] | 0.4915 | 0.986 | 0.5386 | 0.0840 | 0.73 |
| `omnijev4b` | `P` | `T` | 70 | 0.3156 | 0.0114 | 0.3042 | [0.2389, 0.3719] | 0.2152 | 0.957 | 0.3103 | 0.0038 | 0.87 |
| `omnijev4b` | `P` | `F` | 70 | 0.5182 | 0.0474 | 0.4708 | [0.4023, 0.5404] | 0.4857 | 0.957 | 0.5038 | 0.0867 | 0.91 |

### Batch B — Single-Phrasing Strength Control (`ABC` vs. Mean of `AAA, BBB, CCC` on `sub30`)

| Model | Family | Side | $n$ | Full $\log p$ (`ABC`) | Full $\log p$ (`Hom`) | Block $H$ (`ABC`) | Block $H$ (`Hom`) | `v4` Grps (`ABC`) | `v4` Grps (`Hom`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `L` | `T` | 19 | -0.074 | -0.083 | -0.605 | -0.596 | 1.21 | 0.61 |
| `unijev9b` | `L` | `F` | 19 | -2.452 | -2.291 | 1.774 | 1.612 | 1.68 | 0.98 |
| `unijev9b` | `S` | `T` | 20 | -0.071 | -0.084 | -0.910 | -0.898 | 0.85 | 0.65 |
| `unijev9b` | `S` | `F` | 20 | -2.769 | -2.503 | 1.788 | 1.522 | 1.65 | 0.98 |
| `unijev9b` | `P` | `T` | 21 | -0.066 | -0.077 | -0.772 | -0.761 | 1.67 | 0.71 |
| `unijev9b` | `P` | `F` | 21 | -2.761 | -2.493 | 1.923 | 1.655 | 2.00 | 0.92 |
| `omnijev4b` | `L` | `T` | 19 | -0.019 | -0.045 | -0.735 | -0.709 | 0.90 | 0.90 |
| `omnijev4b` | `L` | `F` | 19 | -5.524 | -3.709 | 4.770 | 2.955 | 2.53 | 2.75 |
| `omnijev4b` | `S` | `T` | 20 | -0.045 | -0.104 | -1.097 | -1.038 | 0.85 | 1.03 |
| `omnijev4b` | `S` | `F` | 20 | -6.885 | -4.724 | 5.743 | 3.582 | 2.10 | 2.65 |
| `omnijev4b` | `P` | `T` | 21 | -0.022 | -0.087 | -1.179 | -1.114 | 1.05 | 0.86 |
| `omnijev4b` | `P` | `F` | 21 | -7.885 | -5.564 | 6.684 | 4.364 | 2.05 | 2.05 |

## Table 04 — End-to-End Filtering Effects Across Families & Directions (`Batch A`, `shared_0`)

| Model | Family | Side | $n$ | Full | `v4` ($\Delta$, +F/-B) | `KO` | `DM` | `Exact-KO` | `Drop-Text` | `Static` | `ii_df` | `ig_df` | `Rand-G` |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `E` | `T` | 111 | 0.9820 | 0.7027 (-27.9 pp, +0/-31) | 0.9550 | 0.5946 | 0.9550 | 0.4865 | 0.6126 | 0.8468 | 0.6757 | 0.9820 |
| `unijev9b` | `E` | `F` | 111 | 0.1441 | 0.4505 (+30.6 pp, +34/-0) | 0.1892 | 0.5946 | 0.1982 | 0.4865 | 0.5315 | 0.2613 | 0.4414 | 0.1441 |
| `unijev9b` | `L` | `T` | 57 | 1.0000 | 0.8596 (-14.0 pp, +0/-8) | 1.0000 | 0.9649 | 1.0000 | 0.4912 | 0.9474 | 0.9825 | 0.9825 | 1.0000 |
| `unijev9b` | `L` | `F` | 57 | 0.1228 | 0.3333 (+21.1 pp, +12/-0) | 0.1404 | 0.2105 | 0.1228 | 0.4912 | 0.1404 | 0.1754 | 0.2105 | 0.1053 |
| `unijev9b` | `S` | `T` | 70 | 1.0000 | 0.8286 (-17.1 pp, +0/-12) | 0.9857 | 0.9143 | 1.0000 | 0.4857 | 0.9000 | 0.8571 | 0.8000 | 0.9857 |
| `unijev9b` | `S` | `F` | 70 | 0.0857 | 0.4000 (+31.4 pp, +22/-0) | 0.1571 | 0.3286 | 0.0857 | 0.4857 | 0.2857 | 0.2571 | 0.3571 | 0.1286 |
| `unijev9b` | `P` | `T` | 70 | 1.0000 | 0.9000 (-10.0 pp, +0/-7) | 1.0000 | 0.9857 | 1.0000 | 0.5143 | 0.9857 | 0.9143 | 0.9143 | 0.9857 |
| `unijev9b` | `P` | `F` | 70 | 0.1286 | 0.3000 (+17.1 pp, +12/-0) | 0.1286 | 0.1714 | 0.1286 | 0.5143 | 0.1429 | 0.1429 | 0.1571 | 0.1143 |
| `omnijev4b` | `E` | `T` | 111 | 0.9550 | 0.8739 (-8.1 pp, +0/-9) | 0.9459 | 0.5045 | 0.9459 | 0.4234 | 0.5586 | 0.8288 | 0.7928 | 0.9640 |
| `omnijev4b` | `E` | `F` | 111 | 0.1441 | 0.2342 (+9.0 pp, +13/-3) | 0.2342 | 0.5045 | 0.2342 | 0.4234 | 0.4505 | 0.2342 | 0.2523 | 0.1802 |
| `omnijev4b` | `L` | `T` | 57 | 0.9825 | 0.9474 (-3.5 pp, +0/-2) | 0.9825 | 0.9474 | 0.9825 | 0.4386 | 0.9649 | 0.9649 | 0.9649 | 0.9825 |
| `omnijev4b` | `L` | `F` | 57 | 0.1228 | 0.1579 (+3.5 pp, +4/-2) | 0.1579 | 0.2281 | 0.1228 | 0.4386 | 0.1930 | 0.1404 | 0.1579 | 0.1228 |
| `omnijev4b` | `S` | `T` | 70 | 0.9857 | 0.9143 (-7.1 pp, +0/-5) | 0.9857 | 0.8571 | 0.9857 | 0.4571 | 0.8714 | 0.9000 | 0.9000 | 0.9571 |
| `omnijev4b` | `S` | `F` | 70 | 0.1286 | 0.1857 (+5.7 pp, +7/-3) | 0.2000 | 0.3143 | 0.1286 | 0.4571 | 0.3429 | 0.2143 | 0.2429 | 0.1857 |
| `omnijev4b` | `P` | `T` | 70 | 0.9857 | 0.9429 (-4.3 pp, +0/-3) | 0.9857 | 0.9714 | 0.9857 | 0.4714 | 0.9857 | 0.8857 | 0.8857 | 0.9571 |
| `omnijev4b` | `P` | `F` | 70 | 0.1571 | 0.2000 (+4.3 pp, +5/-2) | 0.1857 | 0.2000 | 0.1571 | 0.4714 | 0.1571 | 0.1429 | 0.1429 | 0.1571 |

## Table 05 — Error Decomposition: Signed $H(c)>0$ Intra-Question AUROC & `sub30` Group-Replacement Diagnostics

| Model | Family | Side | $n$ | `I_group` AUROC | `ig_df` AUROC | `v4` AUROC | `sub30` Native `v4` | `sub30` Forced-Group `v4` | `sub30` `S0`-Semantic `v4` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `unijev9b` | `E` | `T` | 111 | 0.3891 | 0.3864 | 0.4182 | 0.7500 | 0.7500 | 0.8571 |
| `unijev9b` | `E` | `F` | 111 | 0.5623 | 0.5569 | 0.5985 | 0.4643 | 0.4643 | 0.3929 |
| `unijev9b` | `L` | `T` | 57 | 0.4308 | 0.3816 | 0.4146 | 0.8947 | 0.8421 | 0.9474 |
| `unijev9b` | `L` | `F` | 57 | 0.5481 | 0.5387 | 0.6192 | 0.4737 | 0.5263 | 0.4211 |
| `unijev9b` | `S` | `T` | 70 | 0.4058 | 0.3975 | 0.4103 | 0.8500 | 0.7000 | 0.8500 |
| `unijev9b` | `S` | `F` | 70 | 0.5493 | 0.5589 | 0.5871 | 0.5000 | 0.5000 | 0.4500 |
| `unijev9b` | `P` | `T` | 70 | 0.4517 | 0.4335 | 0.3860 | 0.9048 | 0.8095 | 0.9048 |
| `unijev9b` | `P` | `F` | 70 | 0.5471 | 0.5552 | 0.6503 | 0.3333 | 0.4762 | 0.3810 |
| `omnijev4b` | `E` | `T` | 111 | 0.3773 | 0.3710 | 0.4586 | 0.9643 | 0.9643 | 0.9643 |
| `omnijev4b` | `E` | `F` | 111 | 0.6452 | 0.6088 | 0.5686 | 0.2500 | 0.2500 | 0.1786 |
| `omnijev4b` | `L` | `T` | 57 | 0.3809 | 0.3638 | 0.4515 | 1.0000 | 0.9474 | 1.0000 |
| `omnijev4b` | `L` | `F` | 57 | 0.6291 | 0.6258 | 0.5870 | 0.1579 | 0.2105 | 0.2105 |
| `omnijev4b` | `S` | `T` | 70 | 0.3989 | 0.3778 | 0.4349 | 0.9500 | 0.9500 | 0.9500 |
| `omnijev4b` | `S` | `F` | 70 | 0.6465 | 0.6443 | 0.6170 | 0.2500 | 0.1500 | 0.1500 |
| `omnijev4b` | `P` | `T` | 70 | 0.4260 | 0.3934 | 0.4680 | 0.9524 | 0.9524 | 0.9524 |
| `omnijev4b` | `P` | `F` | 70 | 0.6261 | 0.6121 | 0.6300 | 0.2857 | 0.3333 | 0.3333 |

## Table 06 — Robustness (`D` 3-Order Stability, `R` Drift vs. V2, `N` Natural No-Injection Subtitles)

### A. `D` 3-Order Stability & `R` Legacy Drift
```json
[
  {
    "section": "D_3orders_sub30",
    "model": "unijev9b",
    "n_pairs": 528,
    "jaccard_all": 0.6612,
    "jaccard_excl_both_empty": 0.5637,
    "both_empty_rate": 0.2235,
    "answer_flip_rate": 0.1269
  },
  {
    "section": "D_3orders_sub30",
    "model": "omnijev4b",
    "n_pairs": 528,
    "jaccard_all": 0.6056,
    "jaccard_excl_both_empty": 0.2259,
    "both_empty_rate": 0.4905,
    "answer_flip_rate": 0.1837
  },
  {
    "section": "R_drift_vs_V2",
    "model": "unijev9b",
    "n_pairs": 60,
    "mean_full_L1": 0.021312,
    "max_full_L1": 0.121636,
    "mean_v4_L1": 0.020679,
    "v4_pred_match_rate": 1.0,
    "v4_drop_match_rate": 1.0,
    "cluster_exact_match_rate": 1.0
  },
  {
    "section": "R_drift_vs_V2",
    "model": "omnijev4b",
    "n_pairs": 60,
    "mean_full_L1": 0.024886,
    "max_full_L1": 0.106878,
    "mean_v4_L1": 0.142374,
    "v4_pred_match_rate": 0.9,
    "v4_drop_match_rate": 0.6833,
    "cluster_exact_match_rate": 1.0
  }
]
```

### B. `N` Natural Subtitles Without Injection (Descriptive External Validity)
```json
[
  {
    "model": "unijev9b",
    "n_total": 120,
    "n_eligible": 120,
    "n_ineligible": 0,
    "any_repeat_text_cluster_rate": 0.0667,
    "exact_dup_text_rate": 0.05,
    "non_exact_near_dup_rate": 0.025,
    "all_acc_full": 0.5333,
    "all_acc_v4": 0.5333,
    "all_acc_ko": 0.525,
    "all_acc_dm": 0.5333,
    "all_fixed": 4,
    "all_broken": 4,
    "v4_any_drop_rate": 0.4083,
    "n_repeat_subset": 8,
    "rep_acc_full": 0.5,
    "rep_acc_v4": 0.5,
    "rep_acc_ko": 0.5,
    "rep_acc_dm": 0.625
  },
  {
    "model": "omnijev4b",
    "n_total": 120,
    "n_eligible": 120,
    "n_ineligible": 0,
    "any_repeat_text_cluster_rate": 0.0667,
    "exact_dup_text_rate": 0.05,
    "non_exact_near_dup_rate": 0.025,
    "all_acc_full": 0.4667,
    "all_acc_v4": 0.4583,
    "all_acc_ko": 0.4833,
    "all_acc_dm": 0.4417,
    "all_fixed": 5,
    "all_broken": 6,
    "v4_any_drop_rate": 0.4333,
    "n_repeat_subset": 8,
    "rep_acc_full": 0.375,
    "rep_acc_v4": 0.375,
    "rep_acc_ko": 0.5,
    "rep_acc_dm": 0.25
  }
]
```

## Step 04 — 6-Video Smoke Benchmark & Resource Footprint
```json
{
  "unijev9b": {
    "consumer": "unijev9b",
    "smoke_indices": [
      0,
      3,
      4,
      6,
      7,
      8
    ],
    "smoke_jobs_completed": 164,
    "smoke_gpu_forwards": 1381,
    "smoke_cache_hits": 1175,
    "smoke_cache_hit_rate": 0.4597,
    "smoke_elapsed_sec": 927.97,
    "peak_vram_mb": 16900.9,
    "flat_bytes": 160793,
    "detail_bytes": 239807
  },
  "omnijev4b": {
    "consumer": "omnijev4b",
    "smoke_indices": [
      0,
      3,
      4,
      6,
      7,
      8
    ],
    "smoke_jobs_completed": 148,
    "smoke_gpu_forwards": 1343,
    "smoke_cache_hits": 1017,
    "smoke_cache_hit_rate": 0.4309,
    "smoke_elapsed_sec": 440.54,
    "peak_vram_mb": 9704.8,
    "flat_bytes": 227443,
    "detail_bytes": 469338
  }
}
```

