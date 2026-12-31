"""ND-1 Step 00: Lock complete ND-1 protocol, SHA-256 checksums, prompts, and thresholds."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / "stage_nd1/kit"
OUT_PATH = REPO_ROOT / "results/nd1/protocol_nd1.json"

GEN_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
VERIFIER_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"


def _sha256_file(p: Path) -> str:
    if not p.is_file():
        return "MISSING"
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    files_to_hash = [
        "stage_nd1/kit/SHA256SUMS",
        "stage_nd1/kit/jobs.jsonl",
        "stage_nd1/kit/audit_only_keys.jsonl",
        "stage_nd1/kit/rewrite_template.jsonl",
        "stage_nd1/kit/prompts.md",
        "stage_nd1/kit/check_batch.py",
        "stage_nd1/kit/primary.py",
        "data/batch_c_confirm_120.json",
        "data/v2_sub30_confirm.json",
        "checkpoints/stage3_v4_unijev9b_amortized.pt",
        "checkpoints/stage3_v4_omnijev4b_amortized.pt",
    ]
    hashes = {rel: _sha256_file(REPO_ROOT / rel) for rel in files_to_hash}
    sub30 = json.loads((REPO_ROOT / "data/v2_sub30_confirm.json").read_text())
    confirm = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    qid_to_idx = {it["question_id"]: i for i, it in enumerate(confirm)}
    sub30_indices = sorted(qid_to_idx[it["question_id"]] for it in sub30)

    proto = {
        "protocol_version": "ND-1-Final",
        "git_head": _git_head(),
        "file_sha256": hashes,
        "frozen_models": {
            "unijev9b": {
                "backbone_repo": "OmniJev/UniJev-9B",
                "policy_ckpt": "checkpoints/stage3_v4_unijev9b_amortized.pt",
                "tau_v4": 0.45,
                "tau_static_native": 0.024405,
            },
            "omnijev4b": {
                "backbone_repo": "OmniJev/OmniJev-4B",
                "policy_ckpt": "checkpoints/stage3_v4_omnijev4b_amortized.pt",
                "tau_v4": 0.45,
                "tau_static_native": 0.043135,
            },
        },
        "rewrite_and_qc_models": {
            "generator": GEN_MODEL_ID,
            "independent_verifier": VERIFIER_MODEL_ID,
            "decoding": {"do_sample": False, "temperature": 0.0},
            "human_annotation": False,
            "silver_label_disclosure": "Automatic Q1/Q2 blind verification with an independent model family (Mistral-7B-Instruct-v0.3 vs Qwen2.5-14B-Instruct generator); zero human annotation.",
            "s0_shared_verifier_disclosure": "S0 semantic grouping uses the same frozen Mistral-7B-Instruct-v0.3 verifier in a fresh isolated session; correlated error with Q2 is explicitly disclosed.",
        },
        "clustering_rules": {
            "text_jaccard_thresh": 0.65,
            "image_ahash_hamming_thresh": 6,
            "video_rule": "singleton",
            "strip_known_prefixes": True,
            "sensitivity_thresholds": ["exact_norm", 0.50, 0.65, 0.80, "all3_edges_065"],
        },
        "execution_rules": {
            "max_drop_clusters_formula": "min(max(1, floor(0.6 * G)), max(0, G - 2))",
            "empty_drop_v4_reuses_unmarked_full": True,
            "random_g_seed": 11,
            "sub30_mod_random_seeds": [11, 23, 37],
            "bootstrap_seed": 20270103,
            "bootstrap_B": 10000,
            "smoke_sub30_6_indices": sub30_indices[:6],
        },
    }
    OUT_PATH.write_text(json.dumps(proto, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ND-1 Step 00] Locked protocol -> {OUT_PATH}")
    print(f"[ND-1 Step 00] Smoke sub30 6 indices: {sub30_indices[:6]}")


if __name__ == "__main__":
    main()
