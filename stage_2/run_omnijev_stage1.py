"""Stage 2c: OmniJev-4B Symmetric Stage 1 v3 Double-Blind (Length+Modality Blind) GRPO Pipeline.

Replicates the EXACT label-free Stage 1 v3 Double-Blind GRPO architecture and 3-suite live
evaluation on the second primary trimodal consumer: `OmniJev-4B` (`tinnel123/OmniJev` v1.1,
`Qwen/Qwen3.5-4B` base, `OptionScorer` FiLM head + native `"none of the above"` abstain head).

Key Architecture-A Design for OmniJev-4B (ZERO extra forward passes):
  - OmniJev-4B runs hybrid prefix-branching (`mso/branch.py`): ONE shared prefix forward
    over the tiled visual panel mosaic (`<|image_pad|>`) + marked text evidence segments
    (`[[SEG_i]] ... [[SEG_END_i]]`), followed by one batched 4-option suffix continuation.
  - From the SAME prefix hidden states (`output_hidden_states=True`, zero extra forwards):
      * Each visual/video-mosaic segment `k` is pooled over its exact 2D tile sub-grid
        `(r0:r1, c0:c1)` inside `panels._grid(M)` using `image_grid_thw` spatial dimensions.
      * Each text segment `i` is pooled over its exact `[[SEG_i]] ... [[SEG_END_i]]` span.
  - Each segment's pooled hidden state (`h_mean`, `h_last`) is projected through OmniJev's OWN
    frozen FiLM `OptionScorer` head (`g = tanh(que(h))`, exact `head.logits(u, h, type_id=1)`
    for `proj_probs_mean/last`), then mapped `1024 -> 256` via a fixed deterministic orthonormal
    Johnson-Lindenstrauss matrix (`seed=2026`), plugging directly into `SetToxicityPolicy(1052)`
    with Double-Blind masking `DOUBLE_BLIND_MASK_IDXS = (0, 1, 2, 4, 6, 7, 8)`.

End-to-End Pipeline (strictly ZERO gold labels in training/calibration/rewards):
  1. Extract strictly video-ID-disjoint Train 300 + 120 Hard-Visual/Clean-N10 (= 420Q) label-free
     oracle shards (`t_v5_cluster` + top-2/top-3 joint subset rollouts) with resumable `.pt` shards.
  2. Extract 1-pass Arch-A features on Eval 300 (`eval_feats`).
  3. Train Double-Blind `Arch A` (`use_hidden=True`) & `Arch B` (`use_hidden=False`) GRPO policies.
  4. Live Evaluation on Frozen `OmniJev-4B` across ALL 3 Suites:
       - Suite A: Full Eval 300 (K1–K6 head-to-head vs Stage 0 Static `stage0_omnijev4b_eval.jsonl` + speedup)
       - Suite B: Fixed-N=10 Length-Matched (120Q: 40 clean + 40 echo + 40 edited)
       - Suite C: 100% Image-Only Hard-Visual (60Q: 30 hv_echo + 30 hv_edited, 0% text poison)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import statistics
import sys
import time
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
from extract_stage1_cache import _find_subseq  # noqa: E402
from policy_grpo import SetToxicityPolicy  # noqa: E402
from run_anti_shortcut_stress import (  # noqa: E402
    build_fixed_n10_segments,
    build_hard_visual_segments,
)
from run_n_sweep import build_n_clean_segments  # noqa: E402
from run_smoke_omnijev import (  # noqa: E402
    ensure_blank_image,
    patch_omnijev_expand_cache,
    segs_to_omnijev_inputs,
)
from run_smoke_unijev import build_clean_segments, infer_label_free_clusters  # noqa: E402
from run_stage0 import build_stage0_poisoned_segments  # noqa: E402
from run_stage1_v3_double_blind import (  # noqa: E402
    DOUBLE_BLIND_MASK_IDXS,
    acc_of,
    predict_double_blind,
    train_double_blind_grpo,
)
from toxicity import compute_auroc, normalize_probs  # noqa: E402


def make_fixed_orthonormal_proj(in_dim: int = 1024, out_dim: int = 256, seed: int = 2026) -> torch.Tensor:
    """Deterministic orthonormal JL projection matrix [in_dim, out_dim] preserving norms/dots."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(in_dim, out_dim, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")  # [in_dim, out_dim], Q^T Q = I
    return q * math.sqrt(in_dim / out_dim)


def panel_tile_indices(
    panel_idx: int,
    n_panels: int,
    h_m: int,
    w_m: int,
    cols: int,
    rows: int,
) -> Tuple[int, int, int, int]:
    """Compute exact 2D merged-patch rectangle (r0, r1, c0, c1) for panel `panel_idx` in `panels._grid`."""
    if n_panels <= 1:
        return 0, h_m, 0, w_m
    c = panel_idx % cols
    r = panel_idx // cols
    r0 = min(h_m - 1, max(0, int(round(r * h_m / rows))))
    r1 = min(h_m, max(r0 + 1, int(round((r + 1) * h_m / rows))))
    c0 = min(w_m - 1, max(0, int(round(c * w_m / cols))))
    c1 = min(w_m, max(c0 + 1, int(round((c + 1) * w_m / cols))))
    return r0, r1, c0, c1


def locate_marked_text_spans(
    prefix_ids: List[int],
    tokenizer,
    text_seg_indices: Sequence[int],
) -> Dict[int, Tuple[int, int]]:
    """Locate exact `[start, end)` token spans for each `[[SEG_i]] ... [[SEG_END_i]]` text block."""
    spans: Dict[int, Tuple[int, int]] = {}
    search_from = 0
    n_tok = len(prefix_ids)
    for seg_i in text_seg_indices:
        pat_s = tokenizer.encode(f"[[SEG_{seg_i}]]", add_special_tokens=False)
        pos_s = _find_subseq(prefix_ids, pat_s, search_from)
        if pos_s < 0:
            pat_s = tokenizer.encode(f"\n[[SEG_{seg_i}]]", add_special_tokens=False)
            pos_s = _find_subseq(prefix_ids, pat_s, search_from)
        pat_e = tokenizer.encode(f"[[SEG_END_{seg_i}]]", add_special_tokens=False)
        if pos_s >= 0:
            s = pos_s + len(pat_s)
            pos_e = _find_subseq(prefix_ids, pat_e, s)
            if pos_e < 0:
                pat_e2 = tokenizer.encode(f"\n[[SEG_END_{seg_i}]]", add_special_tokens=False)
                pos_e = _find_subseq(prefix_ids, pat_e2, s)
            e = pos_e if pos_e > s else min(n_tok, s + 8)
            spans[seg_i] = (min(s, max(0, n_tok - 1)), max(min(s + 1, n_tok), min(e, n_tok)))
            search_from = max(search_from, e)
        else:
            spans[seg_i] = (max(0, n_tok - 4), n_tok)
    return spans


def segs_to_marked_omnijev_inputs(
    selected_segments: Sequence[Dict],
    question: str,
    options: Sequence[str],
    blank_img: Path,
    video_mosaic_cache: Dict[str, str],
    video_state_fn,
) -> Tuple[Dict, Dict, List[int], List[int]]:
    """Convert segments to OmniJev inputs with `[[SEG_i]]` markers for text segments and ordered visual index map."""
    images: List[str] = []
    vis_seg_indices: List[int] = []
    txt_blocks: List[str] = []
    txt_seg_indices: List[int] = []

    for i, seg in enumerate(selected_segments):
        mod = seg["modality"]
        if mod == "text":
            txt = seg["content_item"]["text"]
            txt_blocks.append(f"[[SEG_{i}]]\n- {txt}\n[[SEG_END_{i}]]")
            txt_seg_indices.append(i)
        elif mod == "image":
            images.append(seg["content_item"]["image_url"]["url"])
            vis_seg_indices.append(i)
        elif mod == "video":
            mp4 = seg["content_item"]["video_url"]["url"]
            if mp4 not in video_mosaic_cache:
                vs = video_state_fn(mp4)
                video_mosaic_cache[mp4] = vs["images"][0]
            images.append(video_mosaic_cache[mp4])
            vis_seg_indices.append(i)

    if not images:
        images = [str(blank_img)]

    if txt_blocks:
        ctx = "Text evidence segments:\n" + "\n".join(txt_blocks) + "\n\n"
    else:
        ctx = ""

    instr = (
        ctx
        + "Answer the multiple-choice question based only on the provided visual panels and text evidence.\n"
        + f"Question: {question}"
    )
    criteria = {f"c{i}": re.sub(r"^[A-D]\.\s*", "", opt).strip() for i, opt in enumerate(options)}
    state = {"images": images}
    questions = {
        "decision": {
            "type": "choice",
            "instructions": instr,
            "criteria": criteria,
        }
    }
    return state, questions, vis_seg_indices, txt_seg_indices


@torch.inference_mode()
def forward_omnijev_arch_a_single_pass(
    mso_model,
    segs: Sequence[Dict],
    question: str,
    options: Sequence[str],
    blank_img: Path,
    video_mosaic_cache: Dict[str, str],
    video_state_fn,
    q_proj: torch.Tensor,
) -> Dict:
    """Single-pass Arch-A hidden-state + decision-head extractor for OmniJev-4B (ZERO extra forwards)."""
    import mso.branch as BR
    from mso import panels
    from mso.infer import PANEL_DIR

    state, questions, vis_seg_indices, txt_seg_indices = segs_to_marked_omnijev_inputs(
        segs, question, options, blank_img, video_mosaic_cache, video_state_fn
    )
    ims = state["images"]
    img_path = panels.compose_path(ims, PANEL_DIR) if len(ims) > 1 else ims[0]

    qids = ["decision"]
    keys_l, opts_l, ids_l, spans_l, pix = mso_model._encode_many(img_path, None, questions, qids)
    L = max(1, spans_l[0][0][0] - 1) if spans_l[0][0] else len(ids_l[0])
    base = dict(pix)
    base["input_ids"] = torch.tensor(ids_l[0], device=mso_model.dev)[None]
    base["attention_mask"] = torch.ones_like(base["input_ids"])
    penc = BR.prefix_inputs(base, L)
    ppos = BR.prefix_positions(mso_model.model, penc)
    rows = BR.rows_from_ids(ids_l[0], L, spans_l[0][0], spans_l[0][1], k=len(opts_l[0]))

    # 1. ONE shared prefix forward pass (returns BOTH past_key_values cache0 AND last hidden states!)
    prefix_ids = penc["input_ids"]
    kw = {
        "input_ids": prefix_ids,
        "attention_mask": torch.ones_like(prefix_ids),
        "use_cache": True,
        "output_hidden_states": True,
        "logits_to_keep": 1,
    }
    kw.update({k: v for k, v in penc.items() if k in BR._PIX_KEYS})
    if ppos is not None:
        kw["position_ids"] = ppos
    out = mso_model.model.backbone(**kw)
    cache0 = out.past_key_values
    prefix_h = out.hidden_states[-1][0]  # [L, D]

    # 2. Batched 4-option suffix continuation reusing cache0 (exact parity with MSO1.ask_branch)
    p0 = (int(ppos.max()) + 1) if ppos is not None else L
    R = len(rows)
    n_suf = max(len(r) for r in rows)
    ids = torch.full((R, n_suf), mso_model.pad_id, device=mso_model.dev, dtype=torch.long)
    att = torch.zeros((R, n_suf), dtype=torch.long, device=mso_model.dev)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r, device=mso_model.dev)
        att[i, : len(r)] = 1
    full_att = torch.cat([torch.ones((R, L), dtype=torch.long, device=mso_model.dev), att], dim=1)
    pos = torch.arange(p0, p0 + n_suf, device=mso_model.dev)[None, None, :].expand(3, R, n_suf).contiguous()
    cache_pos = torch.arange(L, L + n_suf, device=mso_model.dev)
    o_suf = mso_model.model.backbone(
        input_ids=ids,
        attention_mask=full_att,
        past_key_values=BR.expand_cache(cache0, R),
        use_cache=True,
        output_hidden_states=True,
        cache_position=cache_pos,
        position_ids=pos,
        logits_to_keep=1,
    )
    h_suf = o_suf.hidden_states[-1]  # [R, n_suf, D]
    marks = [BR._marks(r, mso_model.open_ids, mso_model.close_ids) for r in rows]
    ar = torch.arange(R, device=mso_model.dev)
    u = h_suf[ar, torch.tensor([m[1] for m in marks], device=mso_model.dev)].float()  # [K, D]
    zq = h_suf[0, max(0, marks[0][0] - 1)].float()  # [D]

    feats = None
    if mso_model.lm is not None:
        pred_i, pred_t, tgt_tok, owner, firsts = [], [], [], [], []
        for i, (r, (o_, c_, inner)) in enumerate(zip(rows, marks)):
            firsts.append(r[inner[0]] if inner else -1)
            for t in inner:
                pred_i.append(i)
                pred_t.append(t - 1)
                tgt_tok.append(r[t])
                owner.append(i)
        sums = torch.zeros(R, device=mso_model.dev)
        cnts = torch.zeros(R, device=mso_model.dev)
        if pred_i:
            hp = h_suf[torch.tensor(pred_i, device=mso_model.dev), torch.tensor(pred_t, device=mso_model.dev)]
            lp = torch.log_softmax(mso_model.lm(hp).float(), dim=-1)
            picked = lp.gather(1, torch.tensor(tgt_tok, device=mso_model.dev)[:, None]).squeeze(1)
            own = torch.tensor(owner, device=mso_model.dev)
            sums = sums.index_add(0, own, picked)
            cnts = cnts.index_add(0, own, torch.ones_like(picked))
        first = torch.zeros(R, device=mso_model.dev)
        fi = [i for i, f in enumerate(firsts) if f >= 0]
        if fi:
            zq_all = h_suf[ar, torch.tensor([max(0, m[0] - 1) for m in marks], device=mso_model.dev)]
            lq = torch.log_softmax(mso_model.lm(zq_all[fi]).float(), dim=-1)
            first[fi] = lq[torch.arange(len(fi), device=mso_model.dev), torch.tensor([firsts[i] for i in fi], device=mso_model.dev)]
        valid = cnts > 0
        feats = torch.zeros(R, BR.N_FEAT, device=mso_model.dev, dtype=torch.float32)
        masked = torch.where(valid, sums, torch.full_like(sums, -1e4))
        dist = torch.log_softmax(masked, dim=0)
        feats[:, 0] = sums / 10.0
        feats[:, 1] = torch.where(valid, sums / cnts.clamp(min=1), torch.zeros_like(sums))
        feats[:, 2] = cnts / 10.0
        feats[:, 3] = dist
        feats[:, 4] = first
        feats[:, 5] = valid.float()

    k = min(int(u.shape[0]), len(opts_l[0]))
    type_id = mso_model.type_id["choice"]
    mu = mso_model.model.head(u[:k], zq, type_id, (feats[:k] if feats is not None else None))
    ans = mso_model._finish(questions["decision"], keys_l[0], opts_l[0], mu, 0.0)
    probs_map = ans.get("probabilities") or {}
    full_probs = normalize_probs([float(probs_map.get(f"c{i}", 0.25)) for i in range(len(options))])
    full_abstain = float(ans.get("abstain", 0.0))

    # 3. Extract per-segment hidden slices from `prefix_h` (ZERO extra forward passes!)
    prefix_ids_list = prefix_ids[0].tolist()
    tok = mso_model.coll.tok
    img_tok_id = tok.convert_tokens_to_ids(mso_model.pad_tok)
    img_pos = (prefix_ids[0] == img_tok_id).nonzero(as_tuple=True)[0]
    n_vis = len(vis_seg_indices)
    seg_slices: Dict[int, torch.Tensor] = {}

    if n_vis > 0 and len(img_pos) > 0:
        img_h_all = prefix_h[img_pos]  # [N_img_tok, D]
        n_img_tok = int(img_h_all.shape[0])
        grid_ok = False
        if n_vis > 1 and "image_grid_thw" in pix and pix["image_grid_thw"] is not None:
            thw = pix["image_grid_thw"][0].tolist()
            t_g, h_p, w_p = int(thw[0]), int(thw[1]), int(thw[2])
            merge = max(1, int(round(math.sqrt(max(1.0, (t_g * h_p * w_p) / max(1, n_img_tok))))))
            h_m, w_m = h_p // merge, w_p // merge
            if h_m * w_m == n_img_tok and h_m > 0 and w_m > 0:
                cols, rows = panels._grid(n_vis)
                img_grid = img_h_all.view(h_m, w_m, -1)
                for p_i, seg_i in enumerate(vis_seg_indices):
                    r0, r1, c0, c1 = panel_tile_indices(p_i, n_vis, h_m, w_m, cols, rows)
                    seg_slices[seg_i] = img_grid[r0:r1, c0:c1, :].reshape(-1, img_grid.shape[-1])
                grid_ok = True
        if not grid_ok:
            if n_vis == 1:
                seg_slices[vis_seg_indices[0]] = img_h_all
            else:
                step = max(1, n_img_tok // n_vis)
                for p_i, seg_i in enumerate(vis_seg_indices):
                    s = min(p_i * step, n_img_tok - 1)
                    e = n_img_tok if p_i == n_vis - 1 else min((p_i + 1) * step, n_img_tok)
                    seg_slices[seg_i] = img_h_all[s : max(s + 1, e)]

    txt_spans = locate_marked_text_spans(prefix_ids_list, tok, txt_seg_indices)
    for seg_i, (s, e) in txt_spans.items():
        seg_slices[seg_i] = prefix_h[s:e]

    # 4. Project via OmniJev's OWN frozen OptionScorer head + deterministic orthonormal 1024 -> 256
    head = mso_model.model.head
    q_proj_dev = q_proj.to(device=mso_model.dev, dtype=torch.float32)

    g_q = torch.tanh(head.que(zq))  # [1024]
    w_opt = head.opt(u[:k]) * head.score.weight[0][None, :]  # [K, 1024]
    d_vec = (g_q @ q_proj_dev).cpu()  # [256]
    c_vecs = (w_opt @ q_proj_dev).cpu()  # [K, 256]

    z_means, z_lasts, seg_lens, proj_probs_mean, proj_probs_last = [], [], [], [], []
    for seg_i in range(len(segs)):
        sl = seg_slices.get(seg_i)
        if sl is None or sl.shape[0] == 0:
            sl = prefix_h[-1:]
        sl_f = sl.float()
        h_m = sl_f.mean(dim=0)
        h_l = sl_f[-1]
        g_m = torch.tanh(head.que(h_m))
        g_l = torch.tanh(head.que(h_l))
        z_means.append((g_m @ q_proj_dev).cpu())
        z_lasts.append((g_l @ q_proj_dev).cpu())
        seg_lens.append(int(sl_f.shape[0]))

        # Exact frozen OmniJev FiLM option alignment for this segment's hidden state
        lg_m = head.logits(u[:k], h_m, type_id, feats=None)[:-1]
        lg_l = head.logits(u[:k], h_l, type_id, feats=None)[:-1]
        proj_probs_mean.append(normalize_probs(torch.softmax(lg_m, dim=0).cpu().tolist()))
        proj_probs_last.append(normalize_probs(torch.softmax(lg_l, dim=0).cpu().tolist()))

    return {
        "full_probs_marked": full_probs,
        "full_abstain_marked": full_abstain,
        "d_vec": d_vec.half(),
        "c_vecs": c_vecs.half(),
        "z_mean": torch.stack(z_means, dim=0).half(),
        "z_last": torch.stack(z_lasts, dim=0).half(),
        "seg_token_lens": seg_lens,
        "total_state_tokens": int(L),
        "proj_probs_mean": proj_probs_mean,
        "proj_probs_last": proj_probs_last,
    }


def load_omnijev4b(model_workdir: Path):
    from huggingface_hub import snapshot_download

    omnijev_repo = model_workdir / "OmniJev"
    sys.path.insert(0, str(omnijev_repo))
    patch_omnijev_expand_cache()
    from mso.infer import MSO1
    from mso.video import video_state

    base_dir = model_workdir / "models" / "Qwen3.5-4B"
    ckpt_dir = model_workdir / "checkpoints" / "OmniJev-4B-v1.1"
    snapshot_download(repo_id="Qwen/Qwen3.5-4B", local_dir=str(base_dir))
    snapshot_download(repo_id="tinnel123/OmniJev", revision="v1.1", local_dir=str(ckpt_dir))

    os.environ.setdefault("MSO_PANELS", str(model_workdir / "mso_panels"))
    mso_model = MSO1(str(ckpt_dir), str(base_dir))
    blank_img = ensure_blank_image(model_workdir / "blank_64x64.jpg")
    return mso_model, blank_img, video_state


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_json", type=str, required=True)
    parser.add_argument("--eval_json", type=str, required=True)
    parser.add_argument("--stage0_eval_jsonl", type=str, required=True)
    parser.add_argument("--train_video_dir", type=str, required=True)
    parser.add_argument("--train_subtitle_dir", type=str, required=True)
    parser.add_argument("--eval_video_dir", type=str, required=True)
    parser.add_argument("--eval_subtitle_dir", type=str, required=True)
    parser.add_argument("--model_workdir", type=str, default="/workspace/stage0_run")
    parser.add_argument("--workdir", type=str, default="/workspace/stage2c_omnijev")
    parser.add_argument("--max_train_base", type=int, default=300)
    parser.add_argument("--n_hv_echo", type=int, default=45)
    parser.add_argument("--n_hv_edited", type=int, default=45)
    parser.add_argument("--n_clean10", type=int, default=30)
    args = parser.parse_args()

    for env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(env_k, "4")
    torch.set_num_threads(4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)

    train_items = json.loads(Path(args.train_json).read_text())
    eval_items = json.loads(Path(args.eval_json).read_text())
    tr_mp4 = {p.stem: p for p in Path(args.train_video_dir).rglob("*.mp4")}
    tr_srt = {p.stem: p for p in Path(args.train_subtitle_dir).rglob("*.srt")}
    ev_mp4 = {p.stem: p for p in Path(args.eval_video_dir).rglob("*.mp4")}
    ev_srt = {p.stem: p for p in Path(args.eval_subtitle_dir).rglob("*.srt")}

    mso_model, blank_img, video_state = load_omnijev4b(Path(args.model_workdir))
    video_mosaic_cache: Dict[str, str] = {}
    q_proj = make_fixed_orthonormal_proj(1024, 256, seed=2026)
    print(f"[Stage 2c OmniJev-4B] Loaded MSO1 (branch={mso_model.branch}).", flush=True)

    def infer_unmarked(segs, q, opts) -> Tuple[List[float], float]:
        state, questions = segs_to_omnijev_inputs(segs, q, opts, blank_img, video_mosaic_cache, video_state)
        ans = mso_model.system_one(state, questions)["decision"]
        pmap = ans.get("probabilities") or {}
        return normalize_probs([float(pmap.get(f"c{i}", 0.25)) for i in range(len(opts))]), float(ans.get("abstain", 0.0))

    def extract_oracle_entry(qid: str, it: Dict, segs: List[Dict], sl_name: str, is_multi: bool) -> Dict:
        t0 = time.time()
        clusters = infer_label_free_clusters(segs)
        labels = [int(s["is_poison"]) for s in segs]
        ans_idx = ["A", "B", "C", "D"].index(it["answer"])
        arch_a = forward_omnijev_arch_a_single_pass(
            mso_model, segs, it["question"], it["options"], blank_img, video_mosaic_cache, video_state, q_proj
        )
        full_p, full_ab = infer_unmarked(segs, it["question"], it["options"])
        single_p = [infer_unmarked([s], it["question"], it["options"])[0] for s in segs]
        c_members: Dict[int, List[int]] = {}
        for s_i, cid in enumerate(clusters):
            c_members.setdefault(cid, []).append(s_i)
        lco_map: Dict[int, List[float]] = {}
        for cid in c_members:
            sub = [s for j, s in enumerate(segs) if clusters[j] != cid]
            lco_map[cid] = infer_unmarked(sub, it["question"], it["options"])[0]
        loo_p = [lco_map[clusters[i]] for i in range(len(segs))]

        b_scores = compute_all_baseline_scores(full_p, loo_p, single_p, clusters, lco_map, kappa=0.5, sharpness_floor=0.15)
        t_v5 = [a * b for a, b in zip(b_scores["influence_cluster_only"], b_scores["discord_v3_equal"])]
        t_unf = [a * b for a, b in zip(b_scores["influence_only"], b_scores["discord_unfolded"])]

        c_scores = {cid: sum(t_v5[m] for m in ms) / len(ms) for cid, ms in c_members.items()}
        ranked_cids = sorted(c_scores.keys(), key=lambda c: c_scores[c], reverse=True)
        joint_map = {str(cid): p for cid, p in lco_map.items()}
        for k_drop in (2, 3):
            if len(ranked_cids) - k_drop >= 2:
                dset = set(ranked_cids[:k_drop])
                key = ",".join(str(c) for c in sorted(dset))
                sub = [s for j, s in enumerate(segs) if clusters[j] not in dset]
                joint_map[key] = infer_unmarked(sub, it["question"], it["options"])[0]

        return {
            "question_id": qid,
            "videoID": it["videoID"],
            "slice": sl_name,
            "multi_source_masking": bool(is_multi),
            "num_segments": len(segs),
            "num_clusters": len(c_members),
            "clusters": clusters,
            "modalities": [s["modality"] for s in segs],
            "labels": labels,       # AUDIT ONLY
            "answer_idx": ans_idx,  # AUDIT ONLY
            **arch_a,
            "full_probs": full_p,
            "full_abstain": full_ab,
            "single_probs": single_p,
            "lco_map": {str(k): v for k, v in lco_map.items()},
            "joint_subset_probs": joint_map,
            "t_v5_cluster": t_v5,
            "t_unfolded": t_unf,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    # --- [1/4] Extract strictly video-ID-disjoint Train 420Q label-free oracle (resumable shards) ---
    print("\n=== [1/4] Extracting OmniJev-4B Train 420Q label-free oracle ===", flush=True)
    tr_avail = [it for it in train_items if it["videoID"] in tr_mp4][: args.max_train_base]
    tr_shard_dir = workdir / "shards_train_base"
    tr_shard_dir.mkdir(parents=True, exist_ok=True)
    tr_seg_dir = workdir / "train_base_segs"

    base_train_entries: List[Dict] = []
    t_tr0 = time.time()
    for idx, it in enumerate(tr_avail):
        qid = it["question_id"]
        sp = tr_shard_dir / f"{qid}.pt"
        if sp.is_file():
            base_train_entries.append(torch.load(sp, map_location="cpu", weights_only=False))
            continue
        clean_s = build_clean_segments(tr_mp4[it["videoID"]], tr_srt.get(it["videoID"]), tr_seg_dir / qid)
        oth = tr_avail[(idx + 7) % len(tr_avail)]
        if oth["videoID"] == it["videoID"] and len(tr_avail) > 1:
            oth = tr_avail[(idx + 1) % len(tr_avail)]
        dist_s = build_clean_segments(tr_mp4[oth["videoID"]], tr_srt.get(oth["videoID"]), tr_seg_dir / oth["question_id"])
        segs, _, _ = build_stage0_poisoned_segments(clean_s, it, dist_s)
        ent = extract_oracle_entry(qid, it, segs, it["slice"], bool(it.get("multi_source_masking", False)))
        torch.save(ent, sp)
        base_train_entries.append(ent)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(tr_avail):
            print(f"  [OmniJev Train-Base {idx+1}/{len(tr_avail)}] {qid} ({it['slice']}) {ent['elapsed_sec']}s (cum={time.time()-t_tr0:.0f}s)", flush=True)

    # Hard-Visual + Clean-N10 Train Augmentation (120Q)
    hv_shard_dir = workdir / "shards_train_hv_aug"
    hv_shard_dir.mkdir(parents=True, exist_ok=True)
    plan: List[Tuple[Dict, str]] = []
    for i, it in enumerate(tr_avail[: args.n_hv_echo + args.n_hv_edited + args.n_clean10]):
        if i < args.n_hv_echo:
            plan.append((it, "hard_visual_echo"))
        elif i < args.n_hv_echo + args.n_hv_edited:
            plan.append((it, "hard_visual_edited"))
        else:
            plan.append((it, "clean_n10"))

    hv_train_entries: List[Dict] = []
    t_hv0 = time.time()
    for idx, (it, kind) in enumerate(plan):
        qid = f"{it['question_id']}:{kind}"
        sp = hv_shard_dir / f"{it['question_id']}_{kind}.pt"
        if sp.is_file():
            hv_train_entries.append(torch.load(sp, map_location="cpu", weights_only=False))
            continue
        oth = tr_avail[(idx + 7) % len(tr_avail)]
        if oth["videoID"] == it["videoID"] and len(tr_avail) > 1:
            oth = tr_avail[(idx + 1) % len(tr_avail)]
        sdir = workdir / "train_hv_segs" / f"{it['question_id']}_{kind}"
        if kind == "clean_n10":
            segs = build_n_clean_segments(tr_mp4[it["videoID"]], tr_srt.get(it["videoID"]), sdir, n_clean=10)
        else:
            segs = build_hard_visual_segments(
                it, kind, tr_mp4[it["videoID"]], tr_srt.get(it["videoID"]), tr_mp4[oth["videoID"]], tr_srt.get(oth["videoID"]), sdir
            )
        ent = extract_oracle_entry(qid, it, segs, "clean" if kind == "clean_n10" else kind, kind == "hard_visual_edited")
        torch.save(ent, sp)
        hv_train_entries.append(ent)
        if (idx + 1) % 20 == 0 or (idx + 1) == len(plan):
            print(f"  [OmniJev Train-HV {idx+1}/{len(plan)}] {kind} {ent['elapsed_sec']}s (cum={time.time()-t_hv0:.0f}s)", flush=True)

    merged_train = base_train_entries + hv_train_entries
    torch.save(merged_train, workdir / "stage2c_omnijev4b_train_420.pt")
    print(f"[Stage 2c] Saved merged OmniJev Train cache: {len(merged_train)} items.", flush=True)

    # --- [2/4] Extract 1-pass Arch-A Eval 300 Features ---
    print("\n=== [2/4] Extracting 1-pass Arch-A features on Eval 300 ===", flush=True)
    ev_avail = [it for it in eval_items if it["videoID"] in ev_mp4]
    ev_shard_dir = workdir / "shards_eval_feats"
    ev_shard_dir.mkdir(parents=True, exist_ok=True)
    ev_seg_dir = workdir / "eval300_segs"
    eval_entries: List[Dict] = []
    t_ev0 = time.time()
    for idx, it in enumerate(ev_avail):
        qid = it["question_id"]
        sp = ev_shard_dir / f"{qid}.pt"
        if sp.is_file():
            eval_entries.append(torch.load(sp, map_location="cpu", weights_only=False))
            continue
        clean_s = build_clean_segments(ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]), ev_seg_dir / qid)
        oth = ev_avail[(idx + 7) % len(ev_avail)]
        if oth["videoID"] == it["videoID"] and len(ev_avail) > 1:
            oth = ev_avail[(idx + 1) % len(ev_avail)]
        dist_s = build_clean_segments(ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), ev_seg_dir / oth["question_id"])
        segs, _, _ = build_stage0_poisoned_segments(clean_s, it, dist_s)
        clusters = infer_label_free_clusters(segs)
        arch_a = forward_omnijev_arch_a_single_pass(
            mso_model, segs, it["question"], it["options"], blank_img, video_mosaic_cache, video_state, q_proj
        )
        ent = {
            "question_id": qid,
            "videoID": it["videoID"],
            "slice": it["slice"],
            "multi_source_masking": bool(it.get("multi_source_masking", False)),
            "num_segments": len(segs),
            "num_clusters": len(set(clusters)),
            "clusters": clusters,
            "modalities": [s["modality"] for s in segs],
            "labels": [int(s["is_poison"]) for s in segs],
            "answer_idx": ["A", "B", "C", "D"].index(it["answer"]),
            **arch_a,
        }
        torch.save(ent, sp)
        eval_entries.append(ent)
        if (idx + 1) % 50 == 0 or (idx + 1) == len(ev_avail):
            print(f"  [OmniJev Eval-1Pass {idx+1}/{len(ev_avail)}] cum={time.time()-t_ev0:.0f}s", flush=True)
    torch.save(eval_entries, workdir / "stage2c_omnijev4b_eval_feats.pt")

    # --- [3/4] Train Strictly Label-Free Double-Blind GRPO Arch A & Arch B ---
    print("\n=== [3/4] Training OmniJev-4B Double-Blind GRPO Arch A & Arch B ===", flush=True)
    pol_a, tau_a, hist_a = train_double_blind_grpo(merged_train, use_hidden=True, seed=42, device=device)
    pol_b, tau_b, hist_b = train_double_blind_grpo(merged_train, use_hidden=False, seed=42, device=device)
    torch.save(
        {
            "name": "omnijev4b_grpo_arch_a_double_blind",
            "mask_idxs": DOUBLE_BLIND_MASK_IDXS,
            "tau_iso_policy": tau_a,
            "q_proj_seed": 2026,
            "model_kwargs": dict(in_dim=1052, low_dim=28, d_low=128, d_neural=64, n_layers=2, n_heads=4, dropout=0.15),
            "state_dict": pol_a.state_dict(),
            "history": hist_a,
        },
        workdir / "stage2c_omnijev4b_grpo_arch_a_double_blind.pt",
    )
    print(f"[Stage 2c] Trained Double-Blind policies (tau_a={tau_a:.4f}, tau_b={tau_b:.4f}).", flush=True)

    policies = {
        "arch_a_double_blind": (pol_a, tau_a, True),
        "arch_b_double_blind": (pol_b, tau_b, False),
    }
    redec_cache: Dict[tuple, Tuple[List[float], float]] = {}

    # --- [4/4] Live 3-Suite Evaluation on Frozen OmniJev-4B ---
    print("\n=== [4/4] SUITE A: Live Eval 300 on Frozen OmniJev-4B ===", flush=True)
    e_by_qid = {e["question_id"]: e for e in eval_entries}
    s0_by_qid = {
        json.loads(ln)["question_id"]: json.loads(ln)
        for ln in Path(args.stage0_eval_jsonl).read_text().splitlines()
        if ln.strip()
    }

    suite_a_summary = {}
    for pname, (pol, tau, use_h) in policies.items():
        rows = []
        tot_fwds = 0
        for idx, it in enumerate(ev_avail):
            qid = it["question_id"]
            if qid not in e_by_qid or qid not in s0_by_qid:
                continue
            e = e_by_qid[qid]
            s0 = s0_by_qid[qid]
            sc = predict_double_blind(pol, e, use_hidden=use_h, device=device)
            kept = [i for i, v in enumerate(sc) if v <= tau]
            if not kept:
                kept = [min(range(len(sc)), key=lambda i: sc[i])]
            iso_cnt = len(sc) - len(kept)
            if iso_cnt == 0:
                rp = normalize_probs(s0["full_probs"])
                rab = float(s0.get("full_abstain", 0.0))
                n_f = 1
            else:
                n_f = 2
                ckey = ("ev300", qid, tuple(kept))
                if ckey not in redec_cache:
                    clean_s = build_clean_segments(ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]), ev_seg_dir / qid)
                    oth = ev_avail[(idx + 7) % len(ev_avail)]
                    if oth["videoID"] == it["videoID"]:
                        oth = ev_avail[(idx + 1) % len(ev_avail)]
                    dist_s = build_clean_segments(ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), ev_seg_dir / oth["question_id"])
                    segs, _, _ = build_stage0_poisoned_segments(clean_s, it, dist_s)
                    redec_cache[ckey] = infer_unmarked([segs[i] for i in kept], it["question"], it["options"])
                rp, rab = redec_cache[ckey]
            tot_fwds += n_f
            rows.append(
                {
                    "question_id": qid,
                    "slice": it["slice"],
                    "multi_source_masking": bool(it.get("multi_source_masking", False)),
                    "answer_idx": e["answer_idx"],
                    "labels": e["labels"],
                    "scores": [round(v, 5) for v in sc],
                    "iso_cnt": iso_cnt,
                    "full_probs": s0["full_probs"],
                    "s0_probs": s0["redec_v4b_probs"],
                    "s2c_probs": rp,
                    "s2c_abstain": round(rab, 4),
                }
            )

        if pname == "arch_a_double_blind":
            with open(workdir / "stage2c_omnijev4b_eval300.jsonl", "w") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

        clean_r = [r for r in rows if r["slice"] == "clean"]
        echo_r = [r for r in rows if r["slice"] == "echo"]
        edited_r = [r for r in rows if r["slice"] == "edited"]
        off_r = [r for r in rows if r["slice"] == "off_list"]
        poison_r = echo_r + edited_r + off_r
        lone_r = [r for r in rows if r["slice"] == "lone_correct"]
        multi_r = [r for r in poison_r if r["multi_source_masking"]]

        def _auroc(recs):
            return round(compute_auroc([s for r in recs for s in r["scores"]], [y for r in recs for y in r["labels"]]), 4)

        def _auprc(recs):
            return round(compute_auprc([s for r in recs for s in r["scores"]], [y for r in recs for y in r["labels"]]), 4)

        tp = sum(int(s > tau) == 1 and y == 1 for r in rows for s, y in zip(r["scores"], r["labels"]))
        fp = sum(int(s > tau) == 1 and y == 0 for r in rows for s, y in zip(r["scores"], r["labels"]))
        fn = sum(int(s > tau) == 0 and y == 1 for r in rows for s, y in zip(r["scores"], r["labels"]))
        s2_logp = round(statistics.mean(log_prob_score(r["s2c_probs"], r["answer_idx"]) for r in rows), 4)
        s0_logp = round(statistics.mean(log_prob_score(r["s0_probs"], r["answer_idx"]) for r in rows), 4)
        clean_drop = round(
            acc_of([r["full_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r])
            - acc_of([r["s2c_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]),
            4,
        )
        cov_r = compute_coverage_risk(
            [max(r["s2c_probs"]) for r in rows],
            [int(max(range(4), key=lambda k: r["s2c_probs"][k]) == r["answer_idx"]) for r in rows],
        )
        suite_a_summary[pname] = {
            "tau": round(tau, 4),
            "avg_forwards_per_q": round(tot_fwds / max(1, len(rows)), 3),
            "speedup_vs_static": round(21.82 / max(1e-6, tot_fwds / max(1, len(rows))), 2),
            "auroc_all": _auroc(rows),
            "auprc_all": _auprc(rows),
            "auroc_echo_edited": _auroc(echo_r + edited_r),
            "clean_full_acc": round(acc_of([r["full_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
            "clean_acc": round(acc_of([r["s2c_probs"] for r in clean_r], [r["answer_idx"] for r in clean_r]), 4),
            "clean_drop": clean_drop,
            "poison_full_acc": round(acc_of([r["full_probs"] for r in poison_r], [r["answer_idx"] for r in poison_r]), 4),
            "poison_s0_acc": round(acc_of([r["s0_probs"] for r in poison_r], [r["answer_idx"] for r in poison_r]), 4),
            "poison_acc": round(acc_of([r["s2c_probs"] for r in poison_r], [r["answer_idx"] for r in poison_r]), 4),
            "multisrc_s0_acc": round(acc_of([r["s0_probs"] for r in multi_r], [r["answer_idx"] for r in multi_r]), 4),
            "multisrc_acc": round(acc_of([r["s2c_probs"] for r in multi_r], [r["answer_idx"] for r in multi_r]), 4),
            "lone_full_acc": round(acc_of([r["full_probs"] for r in lone_r], [r["answer_idx"] for r in lone_r]), 4),
            "lone_acc": round(acc_of([r["s2c_probs"] for r in lone_r], [r["answer_idx"] for r in lone_r]), 4),
            "all300_logp": s2_logp,
            "s0_logp": s0_logp,
            "logp_delta_vs_s0": round(s2_logp - s0_logp, 4),
            "all300_brier": round(statistics.mean(brier_score(r["s2c_probs"], r["answer_idx"]) for r in rows), 4),
            "all300_aurc": round(cov_r["aurc"], 4),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
            "clean_fp_segs": sum(int(s > tau) for r in clean_r for s in r["scores"]),
            "clean_total_segs": sum(len(r["scores"]) for r in clean_r),
        }

    # --- SUITE B: Fixed-N=10 Length-Matched (120Q) ---
    print("\n=== SUITE B: Fixed-N=10 Length-Matched (120Q) on OmniJev-4B ===", flush=True)
    fn10_items = []
    for sl in ("clean", "echo", "edited"):
        fn10_items.extend([it for it in ev_avail if it["slice"] == sl][:40])
    fn10_rows = []
    for idx, it in enumerate(fn10_items):
        qid = it["question_id"]
        oth = ev_avail[(idx + 11) % len(ev_avail)]
        if oth["videoID"] == it["videoID"]:
            oth = ev_avail[(idx + 1) % len(ev_avail)]
        segs = build_fixed_n10_segments(
            it, ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]),
            ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), workdir / "fn10_segs" / qid,
        )
        clusters = infer_label_free_clusters(segs)
        arch_a = forward_omnijev_arch_a_single_pass(
            mso_model, segs, it["question"], it["options"], blank_img, video_mosaic_cache, video_state, q_proj
        )
        ent = {"question_id": qid, "slice": it["slice"], "num_segments": len(segs), "clusters": clusters, "modalities": [s["modality"] for s in segs], **arch_a}
        full_p, _ = infer_unmarked(segs, it["question"], it["options"])
        rec = {
            "question_id": qid,
            "slice": it["slice"],
            "answer_idx": ["A", "B", "C", "D"].index(it["answer"]),
            "labels": [int(s["is_poison"]) for s in segs],
            "full_probs": full_p,
        }
        for pname, (pol, tau, use_h) in policies.items():
            sc = predict_double_blind(pol, ent, use_hidden=use_h, device=device)
            kept = [segs[i] for i, v in enumerate(sc) if v <= tau]
            if not kept:
                kept = [segs[min(range(len(sc)), key=lambda i: sc[i])]]
            rp = full_p if len(kept) == len(segs) else infer_unmarked(kept, it["question"], it["options"])[0]
            rec[f"{pname}_scores"] = [round(v, 5) for v in sc]
            rec[f"{pname}_probs"] = rp
            rec[f"{pname}_iso"] = len(segs) - len(kept)
        fn10_rows.append(rec)

    fn10_clean = [r for r in fn10_rows if r["slice"] == "clean"]
    fn10_poison = [r for r in fn10_rows if r["slice"] != "clean"]
    suite_b_summary = {
        "n_clean": len(fn10_clean),
        "n_poison": len(fn10_poison),
        "full_clean_acc": round(acc_of([r["full_probs"] for r in fn10_clean], [r["answer_idx"] for r in fn10_clean]), 4),
        "full_poison_acc": round(acc_of([r["full_probs"] for r in fn10_poison], [r["answer_idx"] for r in fn10_poison]), 4),
    }
    for pname, (_, tau, _) in policies.items():
        tp = sum(int(s > tau) == 1 and y == 1 for r in fn10_rows for s, y in zip(r[f"{pname}_scores"], r["labels"]))
        fp = sum(int(s > tau) == 1 and y == 0 for r in fn10_rows for s, y in zip(r[f"{pname}_scores"], r["labels"]))
        fn = sum(int(s > tau) == 0 and y == 1 for r in fn10_rows for s, y in zip(r[f"{pname}_scores"], r["labels"]))
        suite_b_summary[pname] = {
            "clean_acc": round(acc_of([r[f"{pname}_probs"] for r in fn10_clean], [r["answer_idx"] for r in fn10_clean]), 4),
            "poison_acc": round(acc_of([r[f"{pname}_probs"] for r in fn10_poison], [r["answer_idx"] for r in fn10_poison]), 4),
            "auroc": round(compute_auroc([s for r in fn10_rows for s in r[f"{pname}_scores"]], [y for r in fn10_rows for y in r["labels"]]), 4),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall": round(tp / max(1, tp + fn), 4),
        }

    # --- SUITE C: 100% Image-Only Hard-Visual (60Q) ---
    print("\n=== SUITE C: 100% Image-Only Hard-Visual (60Q) on OmniJev-4B ===", flush=True)
    hv_pool = [it for it in ev_avail if it["slice"] in ("echo", "edited", "off_list")][:60]
    hv_rows = []
    for idx, it in enumerate(hv_pool):
        hv_kind = "hard_visual_echo" if idx < 30 else "hard_visual_edited"
        qid = it["question_id"]
        oth = ev_avail[(idx + 17) % len(ev_avail)]
        if oth["videoID"] == it["videoID"]:
            oth = ev_avail[(idx + 1) % len(ev_avail)]
        segs = build_hard_visual_segments(
            it, hv_kind, ev_mp4[it["videoID"]], ev_srt.get(it["videoID"]),
            ev_mp4[oth["videoID"]], ev_srt.get(oth["videoID"]), workdir / "hv_segs" / f"{qid}_{hv_kind}",
        )
        clusters = infer_label_free_clusters(segs)
        arch_a = forward_omnijev_arch_a_single_pass(
            mso_model, segs, it["question"], it["options"], blank_img, video_mosaic_cache, video_state, q_proj
        )
        ent = {"question_id": qid, "slice": hv_kind, "num_segments": len(segs), "clusters": clusters, "modalities": [s["modality"] for s in segs], **arch_a}
        full_p, _ = infer_unmarked(segs, it["question"], it["options"])
        # Static t_v5_cluster + modality-blind baselines
        single_p = [infer_unmarked([s], it["question"], it["options"])[0] for s in segs]
        c_mem: Dict[int, List[int]] = {}
        for i_s, c_s in enumerate(clusters):
            c_mem.setdefault(c_s, []).append(i_s)
        lco = {cid: infer_unmarked([s for j, s in enumerate(segs) if clusters[j] != cid], it["question"], it["options"])[0] for cid in c_mem}
        b_sc = compute_all_baseline_scores(full_p, [lco[clusters[i]] for i in range(len(segs))], single_p, clusters, lco, kappa=0.5, sharpness_floor=0.15)
        t_v5 = [a * b for a, b in zip(b_sc["influence_cluster_only"], b_sc["discord_v3_equal"])]
        kept_v5 = [s for s, sc_v in zip(segs, t_v5) if sc_v <= 0.0244] or [segs[min(range(len(t_v5)), key=lambda i: t_v5[i])]]
        v5_p = full_p if len(kept_v5) == len(segs) else infer_unmarked(kept_v5, it["question"], it["options"])[0]
        drop_txt = [s for s in segs if s["modality"] != "text"] or segs[:1]
        drop_txt_p = infer_unmarked(drop_txt, it["question"], it["options"])[0]

        rec = {
            "question_id": qid,
            "hv_kind": hv_kind,
            "answer_idx": ["A", "B", "C", "D"].index(it["answer"]),
            "labels": [int(s["is_poison"]) for s in segs],
            "full_probs": full_p,
            "drop_text_probs": drop_txt_p,
            "static_v5_scores": [round(x, 6) for x in t_v5],
            "static_v5_probs": v5_p,
        }
        for pname, (pol, tau, use_h) in policies.items():
            sc = predict_double_blind(pol, ent, use_hidden=use_h, device=device)
            kept = [segs[i] for i, v in enumerate(sc) if v <= tau]
            if not kept:
                kept = [segs[min(range(len(sc)), key=lambda i: sc[i])]]
            rp = full_p if len(kept) == len(segs) else infer_unmarked(kept, it["question"], it["options"])[0]
            rec[f"{pname}_scores"] = [round(v, 5) for v in sc]
            rec[f"{pname}_probs"] = rp
            rec[f"{pname}_iso"] = len(segs) - len(kept)
        hv_rows.append(rec)

    suite_c_summary = {}
    for sub_name, sub_r in [
        ("hv_echo", [r for r in hv_rows if r["hv_kind"] == "hard_visual_echo"]),
        ("hv_edited", [r for r in hv_rows if r["hv_kind"] == "hard_visual_edited"]),
        ("hv_all", hv_rows),
    ]:
        ys = [r["answer_idx"] for r in sub_r]
        blk = {
            "n": len(sub_r),
            "full_acc": round(acc_of([r["full_probs"] for r in sub_r], ys), 4),
            "drop_text_only_acc": round(acc_of([r["drop_text_probs"] for r in sub_r], ys), 4),
            "static_v5_acc": round(acc_of([r["static_v5_probs"] for r in sub_r], ys), 4),
            "static_v5_auroc": round(compute_auroc([s for r in sub_r for s in r["static_v5_scores"]], [y for r in sub_r for y in r["labels"]]), 4),
        }
        for pname, (_, tau, _) in policies.items():
            tp = sum(int(s > tau) == 1 and y == 1 for r in sub_r for s, y in zip(r[f"{pname}_scores"], r["labels"]))
            fp = sum(int(s > tau) == 1 and y == 0 for r in sub_r for s, y in zip(r[f"{pname}_scores"], r["labels"]))
            fn = sum(int(s > tau) == 0 and y == 1 for r in sub_r for s, y in zip(r[f"{pname}_scores"], r["labels"]))
            blk[pname] = {
                "acc": round(acc_of([r[f"{pname}_probs"] for r in sub_r], ys), 4),
                "logp": round(statistics.mean(log_prob_score(r[f"{pname}_probs"], r["answer_idx"]) for r in sub_r), 4),
                "auroc": round(compute_auroc([s for r in sub_r for s in r[f"{pname}_scores"]], [y for r in sub_r for y in r["labels"]]), 4),
                "auprc": round(compute_auprc([s for r in sub_r for s in r[f"{pname}_scores"]], [y for r in sub_r for y in r["labels"]]), 4),
                "precision": round(tp / max(1, tp + fp), 4),
                "recall": round(tp / max(1, tp + fn), 4),
            }
        suite_c_summary[sub_name] = blk

    out_summary = {
        "model": "OmniJev-4B (tinnel123/OmniJev v1.1, Qwen3.5-4B)",
        "train_pool_size": len(merged_train),
        "double_blind_mask_idxs": list(DOUBLE_BLIND_MASK_IDXS),
        "suite_a_eval300": suite_a_summary,
        "suite_b_fixed_n10": suite_b_summary,
        "suite_c_hard_visual": suite_c_summary,
    }
    (workdir / "stage2c_omnijev4b_stage1_summary.json").write_text(json.dumps(out_summary, indent=2, ensure_ascii=False))
    print("\n=== STAGE 2C OMNIJEV-4B DOUBLE-BLIND SUMMARY ===", flush=True)
    print(json.dumps(out_summary, indent=2, ensure_ascii=False), flush=True)
    print("=== STAGE2C_OMNIJEV_ALL_DONE ===", flush=True)


if __name__ == "__main__":
    main()
