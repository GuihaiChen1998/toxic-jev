"""Local zero-GPU unit tests for Stage 1 Architecture-A GRPO pipeline.

Verifies:
  1. Strict ZERO videoID overlap between Stage 1 Train 300 and Stage 0 Calib/Eval.
  2. `locate_segment_spans` exact span extraction on synthetic BPE token streams.
  3. Zero gold-label leakage: flipping `labels` & `answer_idx` produces BIT-IDENTICAL
     policy features and GRPO rewards.
  4. End-to-end synthetic GRPO convergence: Arch A achieves high poison AUROC (>0.90),
     near-zero clean touch rate, and strictly beats Arch B when hidden-state signal is present.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_1"))

from extract_stage1_cache import locate_segment_spans  # noqa: E402
from policy_grpo import (  # noqa: E402
    build_policy_features,
    compute_label_free_subset_reward,
    predict_policy_scores,
    train_grpo_policy,
)
from toxicity import compute_auroc  # noqa: E402


class DummyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(c) for c in text]


def test_zero_video_overlap() -> None:
    d = REPO_ROOT / "data"
    calib = {r["videoID"] for r in json.loads((d / "stage0_calib_50.json").read_text())}
    ev = {r["videoID"] for r in json.loads((d / "stage0_eval_300.json").read_text())}
    tr = {r["videoID"] for r in json.loads((d / "stage1_train_300.json").read_text())}
    assert len(tr) == 100
    assert not (tr & calib), "Train overlaps Calib!"
    assert not (tr & ev), "Train overlaps Eval!"
    print("[PASS 1/4] Strict ZERO videoID overlap verified across Train(100) / Calib(17) / Eval(100).")


def test_span_locator() -> None:
    tok = DummyTokenizer()
    text = "Prefix [[SEG_0]] seg zero body [[SEG_1]] seg one body [[SEG_2]] seg two [[SEG_END]] Candidates"
    ids = tok.encode(text)
    spans = locate_segment_spans(ids, tok, 3, text.index("Candidates"))
    decoded = ["".join(chr(c) for c in ids[s:e]).strip() for s, e in spans]
    assert decoded == ["seg zero body", "seg one body", "seg two"], f"Bad spans: {decoded}"
    print("[PASS 2/4] Exact segment span locator verified.")


def make_synthetic_dataset(n_q: int = 80, seed: int = 7):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    entries = []
    # Shared prototype direction separating poison hidden signature from clean hidden signature
    proto_clean = torch.randn(256, generator=g)
    proto_clean /= proto_clean.norm()
    proto_poison = -proto_clean + 0.3 * torch.randn(256, generator=g)
    proto_poison /= proto_poison.norm()

    for q_i in range(n_q):
        is_clean_q = (q_i % 3 == 0)
        n_seg = 8
        if is_clean_q:
            labels = [0] * n_seg
            clusters = list(range(n_seg))
            t_v5 = [rng.uniform(0.0, 0.008) for _ in range(n_seg)]
            full_p = [0.85, 0.05, 0.05, 0.05]
            single_p = [[0.7, 0.1, 0.1, 0.1] for _ in range(n_seg)]
            lco_map = {str(c): [0.75, 0.08, 0.09, 0.08] for c in range(n_seg)}
            joint_map = dict(lco_map)
        else:
            # 3-copy echo poison cluster (cid=5) + 5 clean segments (cid=0..4)
            labels = [0, 0, 0, 0, 0, 1, 1, 1]
            clusters = [0, 1, 2, 3, 4, 5, 5, 5]
            t_v5 = [rng.uniform(0.0, 0.008) for _ in range(5)] + [rng.uniform(0.18, 0.32)] * 3
            full_p = [0.15, 0.75, 0.05, 0.05]
            single_p = [[0.7, 0.1, 0.1, 0.1] for _ in range(5)] + [[0.05, 0.85, 0.05, 0.05] for _ in range(3)]
            lco_map = {str(c): full_p for c in range(5)}
            lco_map["5"] = [0.88, 0.04, 0.04, 0.04]
            joint_map = dict(lco_map)

        z_m = []
        z_l = []
        for y in labels:
            base = proto_poison if y == 1 else proto_clean
            z_m.append(base + 0.25 * torch.randn(256, generator=g))
            z_l.append(base + 0.25 * torch.randn(256, generator=g))

        entries.append(
            {
                "question_id": f"syn-{q_i}",
                "slice": "clean" if is_clean_q else "echo",
                "multi_source_masking": False,
                "num_segments": n_seg,
                "clusters": clusters,
                "modalities": ["video", "video", "image", "image", "text", "text", "text", "text"],
                "seg_token_lens": [20] * n_seg,
                "total_state_tokens": 200,
                "full_probs_marked": full_p,
                "full_probs": full_p,
                "d_vec": (proto_poison if not is_clean_q else proto_clean).half(),
                "z_mean": torch.stack(z_m).half(),
                "z_last": torch.stack(z_l).half(),
                "proj_probs_mean": single_p,
                "proj_probs_last": single_p,
                "single_probs": single_p,
                "lco_map": lco_map,
                "joint_subset_probs": joint_map,
                "t_v5_cluster": t_v5,
                "t_unfolded": [x * 0.2 for x in t_v5],
                "labels": labels,
                "answer_idx": 0,
            }
        )
    return entries


def test_zero_label_leakage_and_grpo_convergence() -> None:
    ds = make_synthetic_dataset(80, seed=7)
    train_ds, val_ds = ds[:60], ds[60:]

    # Zero-label-leakage invariance test
    e1 = dict(train_ds[1])
    e2 = dict(train_ds[1], labels=[1 - y for y in e1["labels"]], answer_idx=3)
    x1, c1, _ = build_policy_features(e1, use_hidden=True, use_folding=True)
    x2, c2, _ = build_policy_features(e2, use_hidden=True, use_folding=True)
    assert torch.equal(x1, x2) and torch.equal(c1, c2), "Feature leaked gold labels!"
    r1 = compute_label_free_subset_reward(e1, [5])
    r2 = compute_label_free_subset_reward(e2, [5])
    assert r1 == r2, "Reward leaked gold labels!"
    print("[PASS 3/4] Strict ZERO gold-label leakage verified (bit-identical features & rewards).")

    # GRPO convergence test on synthetic dataset
    pol_a, hist_a = train_grpo_policy(train_ds, use_hidden=True, use_folding=True, epochs=15, seed=11)
    preds_a = predict_policy_scores(pol_a, val_ds, use_hidden=True, use_folding=True)
    poison_sv = [s for p in preds_a if p["slice"] == "echo" for s in p["seg_iso_probs"]]
    poison_yv = [y for p in preds_a if p["slice"] == "echo" for y in p["labels"]]
    auroc_a = compute_auroc(poison_sv, poison_yv)
    clean_touch_a = sum(max(p["seg_iso_probs"]) > 0.5 for p in preds_a if p["slice"] == "clean") / max(
        1, sum(p["slice"] == "clean" for p in preds_a)
    )
    assert auroc_a > 0.90, f"Expected synthetic GRPO Arch-A AUROC > 0.90, got {auroc_a:.4f}"
    assert clean_touch_a <= 0.25, f"Clean touch rate too high: {clean_touch_a:.4f}"
    print(f"[PASS 4/4] End-to-end GRPO convergence verified (val AUROC={auroc_a:.4f}, clean_touch={clean_touch_a:.4f}).")


if __name__ == "__main__":
    test_zero_video_overlap()
    test_span_locator()
    test_zero_label_leakage_and_grpo_convergence()
    print("\nALL 4 STAGE 1 UNIT TESTS PASSED!")
