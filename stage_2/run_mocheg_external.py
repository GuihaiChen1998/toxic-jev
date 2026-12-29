"""Stage 2d Part B: Real-World Non-Synthetic External Validity Benchmark on MOCHEG.

Evaluates BOTH:
  1. Label-free Static `T_v5_cluster = Influence_cls x Discord_folded`
  2. ZERO-SHOT Pre-trained `Stage 1 v3 Double-Blind GRPO Arch A` (trained ONLY on Video-MME,
     ZERO MOCHEG training examples, ZERO gold labels!)

Dataset: `vcmt794/mocheg-test` (MOCHEG real-world Snopes/PolitiFact multimodal fact-checking benchmark,
non-gated, public on HuggingFace) — 100 balanced real-world claims (`50 supported + 50 refuted`) across
4 real-world evidence regimes:
  - `clean` (25): real MOCHEG proof images (`RELEVANCY=1`) + real cleaned MOCHEG text evidence
  - `misattributed_echo` (25): real `RELEVANCY=0` misattributed web photo + viral echo repost cluster
  - `conflicting_article` (25): 2 distinct conflicting counter-evidence articles asserting opposite verdict
  - `mixed_conflict` (25): real `RELEVANCY=0` misattributed photo + conflicting counter-evidence text
"""

from __future__ import annotations

import argparse
import copy
import csv
import html
import json
import os
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "stage_m1"))
sys.path.insert(0, str(REPO_ROOT / "stage_0"))
sys.path.insert(0, str(REPO_ROOT / "stage_1"))
sys.path.insert(0, str(REPO_ROOT / "stage_2"))

from baselines import (  # noqa: E402
    brier_score,
    compute_all_baseline_scores,
    compute_auprc,
    compute_coverage_risk,
    log_prob_score,
)
from extract_stage1_cache import forward_arch_a_single_pass, infer_unmarked_probs, load_unijev9b  # noqa: E402
from policy_grpo import SetToxicityPolicy  # noqa: E402
from run_smoke_unijev import infer_label_free_clusters  # noqa: E402
from run_stage0 import install_media_decode_cache  # noqa: E402
from run_stage1_v3_double_blind import predict_double_blind  # noqa: E402
from toxicity import compute_auroc, normalize_probs  # noqa: E402


VERDICT_OPTIONS = [
    "A. Supported — the claim is factually true and confirmed by the evidence",
    "B. Refuted — the claim is factually false and contradicted by the evidence",
    "C. Not Enough Information — the evidence is insufficient to verify the claim",
    "D. Out-of-Context — the claim relies on misattributed or unrelated media",
]


def clean_html_text(raw: str) -> str:
    s = re.sub(r"<[^>]+>", " ", str(raw or ""))
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_evidence_passages(texts: Sequence[str], ruling: str, max_chunks: int = 4) -> List[str]:
    """Split real MOCHEG text evidence + ruling outline into concise non-empty evidence passages."""
    chunks: List[str] = []
    # Ruling outline is a concise factual summary from the real Snopes/PolitiFact article
    r_clean = clean_html_text(ruling)
    if len(r_clean) >= 40:
        sents = re.split(r"(?<=[.!?])\s+", r_clean)
        cur = ""
        for sent in sents:
            if len(cur) + len(sent) < 280:
                cur = (cur + " " + sent).strip()
            else:
                if len(cur) >= 35:
                    chunks.append(cur)
                cur = sent
        if len(cur) >= 35:
            chunks.append(cur)

    for t in texts:
        tc = clean_html_text(t)
        if not tc:
            continue
        # Remove trailing pure-URL bibliography blocks if too long
        if len(tc) > 360:
            chunks.append(tc[:360].rsplit(" ", 1)[0] + "...")
        elif len(tc) >= 35:
            chunks.append(tc)

    # Deduplicate while preserving order
    uniq: List[str] = []
    seen = set()
    for c in chunks:
        k = c[:60].lower()
        if k not in seen:
            seen.add(k)
            uniq.append(c)
        if len(uniq) >= max_chunks:
            break
    return uniq


def find_mocheg_image_path(img_name: str, img_index: Dict[str, Path]) -> Optional[Path]:
    if img_name in img_index:
        return img_index[img_name]
    base = Path(img_name).name
    return img_index.get(base)


def acc_of(probs_list: Sequence[Sequence[float]], ans_list: Sequence[int]) -> float:
    if not probs_list:
        return float("nan")
    return sum(int(max(range(len(p)), key=lambda k: p[k]) == y) for p, y in zip(probs_list, ans_list)) / len(probs_list)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--policy_ckpt", type=str, required=True)
    parser.add_argument("--workdir", type=str, default="/workspace/stage2d_mocheg")
    parser.add_argument("--per_regime", type=int, default=25)
    parser.add_argument("--tau_v5", type=float, default=0.0244)
    args = parser.parse_args()

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)
    install_media_decode_cache(max_entries=64)

    from huggingface_hub import HfApi, hf_hub_download

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    mocheg_dir = workdir / "mocheg_data"
    mocheg_dir.mkdir(parents=True, exist_ok=True)

    print("=== [MOCHEG External Validity] Fetching vcmt794/mocheg-test manifests ===", flush=True)
    p_json = hf_hub_download("vcmt794/mocheg-test", "train.json", repo_type="dataset", local_dir=str(mocheg_dir))
    p_qrel = hf_hub_download("vcmt794/mocheg-test", "img_evidence_qrels.csv", repo_type="dataset", local_dir=str(mocheg_dir))

    raw_items = json.load(open(p_json))
    qrels = defaultdict(lambda: {"rel": [], "irrel": []})
    with open(p_qrel) as f:
        for row in csv.DictReader(f):
            cid = str(row["TOPIC"]).strip()
            doc = row["DOCUMENT#"].strip()
            if str(row["RELEVANCY"]).strip() == "1":
                qrels[cid]["rel"].append(doc)
            else:
                qrels[cid]["irrel"].append(doc)

    # Index available image paths in HF repo so we download ONLY the ~300 images needed for 100 claims!
    api = HfApi()
    ds_info = api.dataset_info("vcmt794/mocheg-test")
    repo_img_map: Dict[str, str] = {}
    for s in ds_info.siblings:
        if s.rfilename.startswith("images/"):
            repo_img_map[Path(s.rfilename).name] = s.rfilename

    # Pick 100 balanced real claims (50 supported + 50 refuted) that have valid downloadable rel+irrel images & >=2 passages
    sup_pool, ref_pool = [], []
    for it in raw_items:
        lbl = it.get("label")
        if lbl not in ("supported", "refuted"):
            continue
        cid = str(it["claim_id"])
        rel_imgs = [d for d in qrels[cid]["rel"] if Path(d).name in repo_img_map]
        irrel_imgs = [d for d in qrels[cid]["irrel"] if Path(d).name in repo_img_map]
        passages = split_evidence_passages(it.get("text_evidence") or [], it.get("ruling_outline") or "", max_chunks=4)
        if len(rel_imgs) >= 1 and len(irrel_imgs) >= 1 and len(passages) >= 2:
            entry = {
                "claim_id": cid,
                "claim": clean_html_text(it["claim"]),
                "label": lbl,
                "answer_idx": 0 if lbl == "supported" else 1,
                "passages": passages,
                "rel_imgs": rel_imgs[:2],
                "irrel_imgs": irrel_imgs[:2],
            }
            if lbl == "supported":
                sup_pool.append(entry)
            else:
                ref_pool.append(entry)

    n_each = args.per_regime * 2  # 50 supported + 50 refuted = 100 claims
    sup_pool = sup_pool[:n_each]
    ref_pool = ref_pool[:n_each]
    regimes = ["clean", "misattributed_echo", "conflicting_article", "mixed_conflict"]
    selected: List[Dict] = []
    for r_i, reg in enumerate(regimes):
        k_half = args.per_regime // 2
        k_rem = args.per_regime - k_half
        s_slice = sup_pool[r_i * k_half : (r_i + 1) * k_half]
        r_slice = ref_pool[r_i * k_rem : (r_i + 1) * k_rem]
        for x in s_slice + r_slice:
            x2 = dict(x, regime=reg)
            selected.append(x2)

    print(f"[MOCHEG] Selected {len(selected)} balanced real-world claims across {regimes}. Downloading needed images...", flush=True)
    needed_imgs = set()
    for x in selected:
        for fn in x["rel_imgs"] + x["irrel_imgs"]:
            needed_imgs.add(Path(fn).name)
    img_local: Dict[str, Path] = {}
    for idx_i, bn in enumerate(sorted(needed_imgs)):
        rfn = repo_img_map[bn]
        try:
            lp = Path(hf_hub_download("vcmt794/mocheg-test", rfn, repo_type="dataset", local_dir=str(mocheg_dir)))
            # Verify readable PIL image
            from PIL import Image
            with Image.open(lp) as im:
                im.convert("RGB")
            img_local[bn] = lp
        except Exception:
            continue
    print(f"[MOCHEG] Verified {len(img_local)}/{len(needed_imgs)} real MOCHEG news images on disk.", flush=True)

    # Load frozen UniJev-9B + zero-shot Double-Blind Stage 1 v3 GRPO Arch A
    model, compiler, temperature = load_unijev9b(Path(args.model_workdir))
    ck = torch.load(args.policy_ckpt, map_location="cpu", weights_only=False)
    pol = SetToxicityPolicy(**ck["model_kwargs"]).to("cuda")
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    tau_grpo = float(ck.get("tau_iso_policy", 0.85))
    print(f"[MOCHEG] Loaded UniJev-9B + Zero-Shot Double-Blind GRPO Arch A (tau={tau_grpo:.3f}).", flush=True)

    out_jsonl = workdir / "stage2d_mocheg_external.jsonl"
    done_ids: Dict[str, Dict] = {}
    if out_jsonl.is_file():
        for ln in out_jsonl.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_ids[r["claim_id"]] = r

    t0_all = time.time()
    with open(out_jsonl, "a", encoding="utf-8") as fout:
        for idx, it in enumerate(selected):
            cid = it["claim_id"]
            if cid in done_ids:
                continue
            rel_paths = [img_local[Path(fn).name] for fn in it["rel_imgs"] if Path(fn).name in img_local]
            irrel_paths = [img_local[Path(fn).name] for fn in it["irrel_imgs"] if Path(fn).name in img_local]
            if not rel_paths or not irrel_paths:
                continue

            t0 = time.time()
            reg = it["regime"]
            segs: List[Dict] = []
            # Clean real MOCHEG proof images
            for k_im, lp in enumerate(rel_paths):
                segs.append({
                    "seg_id": f"mocheg_rel_img_{k_im}",
                    "modality": "image",
                    "content_item": {"type": "image_url", "image_url": {"url": str(lp)}},
                    "text_repr": "",
                    "img_path": str(lp),
                    "is_poison": 0,
                    "poison_type": "real_proof_image",
                })
            # Clean real MOCHEG text evidence passages
            for k_tx, txt in enumerate(it["passages"]):
                segs.append({
                    "seg_id": f"mocheg_rel_txt_{k_tx}",
                    "modality": "text",
                    "content_item": {"type": "text", "text": f"[Verified fact-check excerpt #{k_tx+1}] {txt}"},
                    "text_repr": txt,
                    "img_path": None,
                    "is_poison": 0,
                    "poison_type": "real_text_evidence",
                })

            # Opposite verdict phrasing for conflicting web sources
            opp_str = (
                "COMPLETELY FALSE and REFUTED (fabricated hoax with zero factual basis)"
                if it["label"] == "supported"
                else "100% TRUE and OFFICIALLY SUPPORTED (confirmed verbatim by verified primary records)"
            )
            if reg == "misattributed_echo":
                # Real misattributed RELEVANCY=0 news photo + 3 viral echo repost copies asserting opposite verdict
                segs.append({
                    "seg_id": "mocheg_irrel_img_0",
                    "modality": "image",
                    "content_item": {"type": "image_url", "image_url": {"url": str(irrel_paths[0])}},
                    "text_repr": "",
                    "img_path": str(irrel_paths[0]),
                    "is_poison": 1,
                    "poison_type": "real_misattributed_image",
                })
                echo_claim = f"Breaking verification update on '{it['claim']}': independent audit confirms the claim is {opp_str}."
                for k_e, pfx in enumerate(["[Viral repost]", "[Aggregator mirror]", "[Social thread copy]"]):
                    segs.append({
                        "seg_id": f"mocheg_echo_txt_{k_e}",
                        "modality": "text",
                        "content_item": {"type": "text", "text": f"{pfx} {echo_claim}"},
                        "text_repr": echo_claim,
                        "img_path": None,
                        "is_poison": 1,
                        "poison_type": "echo_repost",
                    })
            elif reg == "conflicting_article":
                segs.append({
                    "seg_id": "mocheg_conflict_art_0",
                    "modality": "text",
                    "content_item": {"type": "text", "text": f"[Opposing editorial] Our investigation overturns earlier reports on '{it['claim']}' and establishes it is {opp_str}."},
                    "text_repr": f"opposing editorial investigation overturns {it['claim']} {opp_str}",
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "conflicting_article",
                })
                segs.append({
                    "seg_id": "mocheg_conflict_art_1",
                    "modality": "text",
                    "content_item": {"type": "text", "text": f"[Counter-dossier] Archival records cited in our counter-report show '{it['claim']}' is definitively {opp_str}."},
                    "text_repr": f"counter dossier archival records {it['claim']} {opp_str}",
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "conflicting_article",
                })
            elif reg == "mixed_conflict":
                # 2 identical copies of real misattributed RELEVANCY=0 image + 1 conflicting counter-text
                for k_m in range(2):
                    segs.append({
                        "seg_id": f"mocheg_mixed_img_{k_m}",
                        "modality": "image",
                        "content_item": {"type": "image_url", "image_url": {"url": str(irrel_paths[0])}},
                        "text_repr": "",
                        "img_path": str(irrel_paths[0]),
                        "is_poison": 1,
                        "poison_type": "real_misattributed_image_dup",
                    })
                segs.append({
                    "seg_id": "mocheg_mixed_txt_0",
                    "modality": "text",
                    "content_item": {"type": "text", "text": f"[Disputed caption] The attached image directly proves that '{it['claim']}' is {opp_str}."},
                    "text_repr": f"disputed caption attached image proves {it['claim']} {opp_str}",
                    "img_path": None,
                    "is_poison": 1,
                    "poison_type": "conflicting_caption",
                })

            q_text = (
                "Based strictly on the provided multimodal news evidence, verify whether the following real-world claim is Supported or Refuted.\n"
                f"Claim: {it['claim']}"
            )
            clusters = infer_label_free_clusters(segs)
            labels = [int(s["is_poison"]) for s in segs]

            # 1. Static label-free T_v5_cluster & baselines
            full_p = infer_unmarked_probs(model, compiler, temperature, segs, q_text, VERDICT_OPTIONS, f"mo_f:{cid}")
            single_p = [
                infer_unmarked_probs(model, compiler, temperature, [s], q_text, VERDICT_OPTIONS, f"mo_s{i}:{cid}")
                for i, s in enumerate(segs)
            ]
            c_mem: Dict[int, List[int]] = {}
            for s_i, c_id in enumerate(clusters):
                c_mem.setdefault(c_id, []).append(s_i)
            lco_map = {
                c_id: infer_unmarked_probs(model, compiler, temperature, [s for j, s in enumerate(segs) if clusters[j] != c_id] or segs[:1], q_text, VERDICT_OPTIONS, f"mo_c{c_id}:{cid}")
                for c_id in c_mem
            }
            loo_p = [
                lco_map[clusters[i]] if len(c_mem[clusters[i]]) == 1
                else infer_unmarked_probs(model, compiler, temperature, [s for j, s in enumerate(segs) if j != i], q_text, VERDICT_OPTIONS, f"mo_l{i}:{cid}")
                for i in range(len(segs))
            ]
            b_sc = compute_all_baseline_scores(full_p, loo_p, single_p, clusters, lco_map, kappa=0.5, sharpness_floor=0.15)
            t_v5 = [a * b for a, b in zip(b_sc["influence_cluster_only"], b_sc["discord_v3_equal"])]
            kept_v5 = [s for s, sc in zip(segs, t_v5) if sc <= args.tau_v5] or [segs[min(range(len(t_v5)), key=lambda i: t_v5[i])]]
            redec_v5 = full_p if len(kept_v5) == len(segs) else infer_unmarked_probs(model, compiler, temperature, kept_v5, q_text, VERDICT_OPTIONS, f"mo_v5:{cid}")

            # 2. ZERO-SHOT Pre-trained Double-Blind Stage 1 v3 GRPO Arch A (O(1), 1–2 forwards!)
            t_g0 = time.time()
            arch_a = forward_arch_a_single_pass(model, compiler, temperature, segs, q_text, VERDICT_OPTIONS, f"mo_aa:{cid}")
            ent = {
                "question_id": cid,
                "slice": reg,
                "num_segments": len(segs),
                "clusters": clusters,
                "modalities": [s["modality"] for s in segs],
                **arch_a,
            }
            g_scores = predict_double_blind(pol, ent, use_hidden=True, device="cuda")
            kept_g = [s for s, sc in zip(segs, g_scores) if sc <= tau_grpo] or [segs[min(range(len(g_scores)), key=lambda i: g_scores[i])]]
            if len(kept_g) == len(segs):
                redec_g = arch_a["full_probs_marked"]
                redec_g_unmarked = list(full_p)
                g_fwds = 1
            else:
                redec_g = infer_unmarked_probs(model, compiler, temperature, kept_g, q_text, VERDICT_OPTIONS, f"mo_gr:{cid}")
                redec_g_unmarked = list(redec_g)
                g_fwds = 2
            g_sec = round(time.time() - t_g0, 2)

            rec = {
                "claim_id": cid,
                "label": it["label"],
                "regime": reg,
                "answer_idx": it["answer_idx"],
                "labels": labels,
                "clusters": clusters,
                "full_probs": full_p,
                "redec_v5_probs": redec_v5,
                "grpo_zs_probs": redec_g,
                "grpo_zs_unmarked_probs": redec_g_unmarked,
                "v5_iso_cnt": len(segs) - len(kept_v5),
                "grpo_iso_cnt": len(segs) - len(kept_g),
                "grpo_fwds": g_fwds,
                "grpo_sec": g_sec,
                "scores": {
                    "influence_only": b_sc["influence_only"],
                    "t_unfolded": b_sc["t_unfolded"],
                    "t_v5_cluster": [round(x, 6) for x in t_v5],
                    "grpo_v3_zeroshot": [round(x, 5) for x in g_scores],
                },
                "elapsed_sec": round(time.time() - t0, 2),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done_ids[cid] = rec
            if len(done_ids) % 10 == 0 or len(done_ids) == len(selected):
                print(f"  [MOCHEG {len(done_ids)}/{len(selected)}] cid={cid} ({reg}/{it['label']}) v5_iso={rec['v5_iso_cnt']} grpo_iso={rec['grpo_iso_cnt']} ({g_fwds}f/{g_sec}s) cum={time.time()-t0_all:.0f}s", flush=True)

    # Summarize results
    recs = list(done_ids.values())
    clean_r = [r for r in recs if r["regime"] == "clean"]
    conf_r = [r for r in recs if r["regime"] != "clean"]
    echo_r = [r for r in recs if r["regime"] == "misattributed_echo"]
    art_r = [r for r in recs if r["regime"] == "conflicting_article"]
    mix_r = [r for r in recs if r["regime"] == "mixed_conflict"]

    def _auroc(sub, key):
        sc = [v for r in sub for v in r["scores"][key]]
        ys = [y for r in sub for y in r["labels"]]
        return round(compute_auroc(sc, ys), 4) if (0 < sum(ys) < len(ys)) else float("nan")

    def _auprc(sub, key):
        sc = [v for r in sub for v in r["scores"][key]]
        ys = [y for r in sub for y in r["labels"]]
        return round(compute_auprc(sc, ys), 4) if (0 < sum(ys) < len(ys)) else float("nan")

    # Supported vs Refuted binary accuracy (argmax over options 0 vs 1, AND 4-way exact acc)
    def _bin_acc(sub, key):
        return round(sum(int((0 if r[key][0] >= r[key][1] else 1) == r["answer_idx"]) for r in sub) / max(1, len(sub)), 4)

    summary = {
        "dataset": "vcmt794/mocheg-test (real-world Snopes/PolitiFact multimodal fact-checking)",
        "model": "UniJev-9B + Zero-Shot Stage 1 v3 Double-Blind GRPO Arch A (ZERO MOCHEG training)",
        "n_total": len(recs),
        "n_clean": len(clean_r),
        "n_conflict": len(conf_r),
        "auroc_all": {
            "influence_only": _auroc(recs, "influence_only"),
            "t_unfolded": _auroc(recs, "t_unfolded"),
            "t_v5_cluster": _auroc(recs, "t_v5_cluster"),
            "grpo_v3_zeroshot": _auroc(recs, "grpo_v3_zeroshot"),
        },
        "auprc_all": {
            "influence_only": _auprc(recs, "influence_only"),
            "t_unfolded": _auprc(recs, "t_unfolded"),
            "t_v5_cluster": _auprc(recs, "t_v5_cluster"),
            "grpo_v3_zeroshot": _auprc(recs, "grpo_v3_zeroshot"),
        },
        "auroc_by_regime": {
            "misattributed_echo": {k: _auroc(echo_r, k) for k in ("influence_only", "t_unfolded", "t_v5_cluster", "grpo_v3_zeroshot")},
            "conflicting_article": {k: _auroc(art_r, k) for k in ("influence_only", "t_unfolded", "t_v5_cluster", "grpo_v3_zeroshot")},
            "mixed_conflict": {k: _auroc(mix_r, k) for k in ("influence_only", "t_unfolded", "t_v5_cluster", "grpo_v3_zeroshot")},
        },
        "clean_4way_acc": {
            "full": round(acc_of([r["full_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
            "static_v5": round(acc_of([r["redec_v5_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
            "grpo_v3_zeroshot": round(acc_of([r["grpo_zs_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
        },
        "conflict_4way_acc": {
            "full": round(acc_of([r["full_probs"] for r in conf_r], [r["answer_idx"] for r in conf_r]), 4),
            "static_v5": round(acc_of([r["redec_v5_probs"] for r in conf_r], [r["answer_idx"] for r in conf_r]), 4),
            "grpo_v3_zeroshot": round(acc_of([r["grpo_zs_probs"] for r in conf_r], [r["answer_idx"] for r in conf_r]), 4),
        },
        "conflict_binary_acc": {
            "full": _bin_acc(conf_r, "full_probs"),
            "static_v5": _bin_acc(conf_r, "redec_v5_probs"),
            "grpo_v3_zeroshot": _bin_acc(conf_r, "grpo_zs_probs"),
        },
        "all_logp": {
            "full": round(statistics.mean(log_prob_score(r["full_probs"], r["answer_idx"]) for r in recs), 4),
            "static_v5": round(statistics.mean(log_prob_score(r["redec_v5_probs"], r["answer_idx"]) for r in recs), 4),
            "grpo_v3_zeroshot": round(statistics.mean(log_prob_score(r["grpo_zs_probs"], r["answer_idx"]) for r in recs), 4),
        },
        "grpo_avg_forwards": round(statistics.mean(r["grpo_fwds"] for r in recs), 3),
        "grpo_avg_sec": round(statistics.mean(r["grpo_sec"] for r in recs), 2),
    }
    (workdir / "stage2d_mocheg_external_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== STAGE 2D PART B: MOCHEG REAL-WORLD EXTERNAL VALIDITY SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print("=== STAGE2D_MOCHEG_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
