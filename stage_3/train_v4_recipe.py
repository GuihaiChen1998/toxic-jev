"""Stage 3 Final Freeze (R2 + D1): Deterministic v4_amortized Training Recipe & 18-Head Ablation Suite.

Recovers the EXACT winning `v4_amortized` training recipe used for `stage3_v4_*_amortized.pt`
(`216` pools, `45` epochs cosine LR `1.5e-3`, `weight_decay=1e-2`, `slope=4.5`, `grpo_epochs=0`,
`mask_idxs=[0..8]`, `tau_reward=0.008` UniJev / `0.015` OmniJev, explicit `tau_iso_policy=0.45`)
and trains the full D1 suite of 18 new policy heads (`2` models x [`5` full seeds + `4` seed-11 ablations]):
  - Full 5 seeds: `11, 23, 37, 53, 71`
  - 4 Seed-11 single-variable variants:
      1. `no_hidden`    : `use_hidden=False` (zeros neural + decision-space features)
      2. `restore_0_8`  : unmasks explicit features `0..8` (modality, length, cluster size)
      3. `struct_only`  : ONLY grouping/size/position (`use_hidden=False`, `mask_idxs=()` + relative pos!)
      4. `no_group_rel` : disables cluster-aware attention (`cluster_ids=arange(N)`) and masks cluster features,
                          averaging per-segment outputs outside the network by visible group!
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from policy_grpo import SetToxicityPolicy, build_policy_features, cluster_pool_logits  # noqa: E402
from toxicity import compute_auroc  # noqa: E402

V4_MASK_IDXS = (0, 1, 2, 3, 4, 5, 6, 7, 8)
D1_SEEDS_5 = [11, 23, 37, 53, 71]
MODEL_KWARGS = dict(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15)


def prepare_variant_features(
    entry: Dict,
    variant: str,
) -> Tuple[torch.Tensor, torch.Tensor, List[int]]:
    """Build policy input tensor `(x, c_t_attn, clusters_eval)` according to variant specification."""
    n = int(entry["num_segments"])
    if variant == "full":
        x, c_t, cl = build_policy_features(entry, use_hidden=True, use_folding=True)
        for idx in V4_MASK_IDXS:
            x[:, idx] = 0.0
        return x, c_t, cl
    if variant == "no_hidden":
        x, c_t, cl = build_policy_features(entry, use_hidden=False, use_folding=True)
        for idx in V4_MASK_IDXS:
            x[:, idx] = 0.0
        return x, c_t, cl
    if variant == "restore_0_8":
        x, c_t, cl = build_policy_features(entry, use_hidden=True, use_folding=True)
        return x, c_t, cl
    if variant == "struct_only":
        # Only grouping, size, and relative position (zero modality 0..2, zero token_len 7, zero hidden)
        x, c_t, cl = build_policy_features(entry, use_hidden=False, use_folding=True)
        for idx in (0, 1, 2, 7):
            x[:, idx] = 0.0
        # Inject normalized slot position into masked dim 0 solely for struct_only diagnostic
        for i in range(n):
            x[i, 0] = i / max(1, n - 1)
        return x, c_t, cl
    if variant == "no_group_rel":
        # Disable same-cluster attention & cluster features; run with singleton c_t_attn, then average by visible cl outside!
        x, _, cl = build_policy_features(entry, use_hidden=True, use_folding=False)
        for idx in V4_MASK_IDXS:
            x[:, idx] = 0.0
        c_t_singleton = torch.arange(n, dtype=torch.long)
        return x, c_t_singleton, list(entry["clusters"])
    raise ValueError(f"Unknown D1 variant: {variant}")


@torch.inference_mode()
def score_v4_variant(policy: SetToxicityPolicy, entry: Dict, variant: str, device: str = "cpu") -> List[float]:
    x, c_t_attn, cl_eval = prepare_variant_features(entry, variant)
    sl = policy(x.to(device), c_t_attn.to(device)).cpu()
    if variant == "no_group_rel":
        # Average per-segment probabilities outside the network across visible cluster members
        seg_p = torch.sigmoid(sl).tolist()
        cmap: Dict[int, List[float]] = {}
        for c, p in zip(cl_eval, seg_p):
            cmap.setdefault(c, []).append(p)
        cmean = {c: sum(vs) / len(vs) for c, vs in cmap.items()}
        return [cmean[c] for c in cl_eval]
    uc, clg = cluster_pool_logits(sl, cl_eval)
    cmap_f = {cid: float(torch.sigmoid(clg[j]).item()) for j, cid in enumerate(uc)}
    return [cmap_f[c] for c in cl_eval]


def train_v4_amortized_head(
    entries: List[Dict],
    consumer: str,
    variant: str,
    seed: int,
    epochs: int = 45,
    slope: float = 4.5,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    pos_weight: float = 3.5,
    rank_weight: float = 0.8,
) -> Tuple[SetToxicityPolicy, Dict]:
    torch.set_num_threads(2)
    random.seed(seed)
    torch.manual_seed(seed)

    tau_reward = 0.008 if consumer == "unijev9b" else 0.015
    feats = [prepare_variant_features(e, variant) for e in entries]
    pol = SetToxicityPolicy(**MODEL_KWARGS)
    idxs = list(range(len(entries)))
    opt = torch.optim.AdamW(pol.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    first_batch_log = {}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        random.shuffle(idxs)
        pol.train()
        opt.zero_grad()
        bc = 0
        ep_losses = []
        for idx in idxs:
            e = entries[idx]
            x, c_t_attn, cl_eval = feats[idx]
            ts = e["t_v5_cluster"]
            sl = pol(x, c_t_attn)
            uc, clg = cluster_pool_logits(sl, cl_eval)
            ctox = torch.tensor(
                [sum(ts[m] for m in [i for i, c in enumerate(cl_eval) if c == cid]) / max(1, sum(1 for c in cl_eval if c == cid)) for cid in uc],
                dtype=torch.float32,
            )
            z = (torch.log1p(ctox / tau_reward) - math.log(2.0)) * slope
            ys = torch.sigmoid(z)
            pw = torch.where(ctox > tau_reward, torch.full_like(ctox, pos_weight), torch.ones_like(ctox))
            bce = (F.binary_cross_entropy_with_logits(clg, ys, reduction="none") * pw).mean()
            dt = ctox.unsqueeze(1) - ctox.unsqueeze(0)
            dl = clg.unsqueeze(1) - clg.unsqueeze(0)
            m = dt > (0.4 * tau_reward)
            rl = F.softplus(-dl[m]).mean() if m.any() else torch.tensor(0.0)
            loss = bce + rank_weight * rl
            (loss / 16.0).backward()
            ep_losses.append(float(loss.item()))
            bc += 1
            if bc >= 16:
                gn = float(torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0).item())
                if not first_batch_log:
                    first_batch_log = {
                        "first_batch_loss": round(statistics.mean(ep_losses), 5),
                        "first_batch_grad_norm": round(gn, 5),
                        "first_batch_mean_y_soft": round(float(ys.mean().item()), 5),
                    }
                opt.step()
                opt.zero_grad()
                bc = 0
        if bc > 0:
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        sched.step()

    pol.eval()
    # Quick train-set AUROC check (on poisoned slices)
    all_s, all_y = [], []
    for e in entries:
        if sum(e["labels"]) > 0:
            all_s.extend(score_v4_variant(pol, e, variant))
            all_y.extend(e["labels"])
    meta = {
        "consumer": consumer,
        "variant": variant,
        "seed": seed,
        "n_pools": len(entries),
        "epochs": epochs,
        "grpo_epochs": 0,
        "tau_reward": tau_reward,
        "slope": slope,
        "lr": lr,
        "weight_decay": weight_decay,
        "pos_weight": pos_weight,
        "rank_weight": rank_weight,
        "tau_iso_policy": 0.45,
        "final_epoch_loss": round(statistics.mean(ep_losses), 5),
        "train_poison_auroc": round(compute_auroc(all_s, all_y), 4),
        "elapsed_sec": round(time.time() - t0, 2),
        **first_batch_log,
    }
    return pol, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "checkpoints/v2_d1_heads"))
    parser.add_argument("--recipe_json", type=str, default=str(REPO_ROOT / "results/v2_r2_recipe.json"))
    parser.add_argument("--runs_csv", type=str, default=str(REPO_ROOT / "results/v2_d1_train_runs.csv"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("unijev9b", REPO_ROOT / "checkpoints/stage3_v4_unijev9b_train216.pt", REPO_ROOT / "checkpoints/stage3_v4_unijev9b_amortized.pt"),
        ("omnijev4b", REPO_ROOT / "checkpoints/stage3_v4_omnijev4b_train216.pt", REPO_ROOT / "checkpoints/stage3_v4_omnijev4b_amortized.pt"),
    ]

    recipe_doc = {"recovered_v4_recipe": {}, "d1_plan": {"full_seeds": D1_SEEDS_5, "variants_seed11": ["no_hidden", "restore_0_8", "struct_only", "no_group_rel"]}}
    csv_rows = []

    for consumer, cache_pt, orig_pt in specs:
        entries = torch.load(cache_pt, map_location="cpu", weights_only=False)
        orig_ckpt = torch.load(orig_pt, map_location="cpu", weights_only=False)
        # 1. R2: Verify exact seed-42 recipe recovery & log original locked checkpoint discrepancy
        pol42, meta42 = train_v4_amortized_head(entries, consumer, "full", seed=42)
        rec_path = out_dir / f"v4_recovered_seed42_{consumer}.pt"
        torch.save(
            {"consumer": consumer, "variant": "full", "seed": 42, "mask_idxs": list(V4_MASK_IDXS),
             "q_proj_seed": 2026 if consumer == "omnijev4b" else None, "tau_iso_policy": 0.45,
             "model_kwargs": MODEL_KWARGS, "state_dict": pol42.state_dict(), "meta": meta42},
            rec_path,
        )
        # Compare recovered seed-42 scores vs original locked checkpoint on the 216 train pools
        orig_pol = SetToxicityPolicy(**orig_ckpt["model_kwargs"])
        orig_pol.load_state_dict(orig_ckpt["state_dict"])
        orig_pol.eval()
        diffs = []
        for e in entries:
            s_new = score_v4_variant(pol42, e, "full")
            s_old = score_v4_variant(orig_pol, e, "full")
            diffs.extend(abs(a - b) for a, b in zip(s_new, s_old))
        recipe_doc["recovered_v4_recipe"][consumer] = {
            "train_cache": str(cache_pt.relative_to(REPO_ROOT)),
            "train_cache_sha256": hashlib.sha256(cache_pt.read_bytes()).hexdigest()[:16],
            "orig_locked_ckpt": str(orig_pt.relative_to(REPO_ROOT)),
            "orig_locked_sha256": hashlib.sha256(orig_pt.read_bytes()).hexdigest()[:16],
            "orig_embedded_tau_iso": float(orig_ckpt.get("tau_iso_policy", -1.0)),
            "explicit_inference_tau_override": 0.45,
            "note_tau_mismatch": "Original stage3_v4_unijev9b_amortized.pt embedded proxy-calibrated tau=0.9060, while Confirm-120 explicitly passed --tau_override 0.45; all new D1 heads embed 0.45 directly.",
            "recovered_seed42_meta": meta42,
            "max_abs_score_diff_vs_orig_locked": round(max(diffs), 6),
            "mean_abs_score_diff_vs_orig_locked": round(statistics.mean(diffs), 6),
        }
        print(f"[R2 {consumer}] Recovered seed-42 vs orig locked: mean_diff={statistics.mean(diffs):.6f}, max_diff={max(diffs):.6f}", flush=True)

        # 2. D1: Train 5 full seeds + 4 seed-11 variants = 9 heads per backbone (18 total!)
        jobs = [("full", sd) for sd in D1_SEEDS_5] + [(v, 11) for v in ("no_hidden", "restore_0_8", "struct_only", "no_group_rel")]
        for variant, sd in jobs:
            pol, meta = train_v4_amortized_head(entries, consumer, variant, seed=sd)
            out_p = out_dir / f"d1_{consumer}_{variant}_s{sd}.pt"
            torch.save(
                {"consumer": consumer, "variant": variant, "seed": sd,
                 "mask_idxs": list(V4_MASK_IDXS) if variant in ("full", "no_hidden", "no_group_rel") else [],
                 "q_proj_seed": 2026 if consumer == "omnijev4b" else None, "tau_iso_policy": 0.45,
                 "model_kwargs": MODEL_KWARGS, "state_dict": pol.state_dict(), "meta": meta},
                out_p,
            )
            meta["ckpt_path"] = str(out_p.relative_to(REPO_ROOT))
            meta["ckpt_sha256"] = hashlib.sha256(out_p.read_bytes()).hexdigest()[:16]
            csv_rows.append(meta)
            print(f"  [D1 {consumer:9s}] {variant:13s} s={sd:2d} loss={meta['final_epoch_loss']:.4f} tr_auroc={meta['train_poison_auroc']:.4f} ({meta['elapsed_sec']}s)", flush=True)

    Path(args.recipe_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.recipe_json).write_text(json.dumps(recipe_doc, indent=2), encoding="utf-8")
    with Path(args.runs_csv).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"[R2+D1] Saved {len(csv_rows)} heads -> {args.recipe_json} & {args.runs_csv}", flush=True)


if __name__ == "__main__":
    main()
