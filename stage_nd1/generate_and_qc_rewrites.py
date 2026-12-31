"""ND-1 Steps 01 & 02: Blind Rewrite Generation (G1) + Independent Blind Verification (Q1 & Q2).

Strictly obeys `stage_nd1/kit/prompts.md`:
  - Generator (`Qwen/Qwen2.5-14B-Instruct`, greedy): sees ONLY `(question, single option text)` — NEVER gold, T/F,
    paired option, model predictions, or Jaccard thresholds.
  - Independent Blind Verifier (`mistralai/Mistral-7B-Instruct-v0.3`, greedy):
      * Q1: isolated per-sentence option mapping on independently shuffled 4 options (no gold/role/other variants).
      * Q2: bidirectional entailment `(A -> v, v -> A)` + edit_type classification (`!= formatting_only`).
  - At most ONE retry for failed records/families using the exact same G1 specification, preserving Round 1 drafts,
    failure reasons, Round 2 drafts, and full Q1/Q2 audit logs (`rewrites_raw.jsonl`, `qc_log.jsonl`).
  - Emits exact 240-row `results/nd1/rewrites_locked.jsonl` validated by `stage_nd1/kit/check_batch.py texts`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / "stage_nd1/kit"
OUT_DIR = REPO_ROOT / "results/nd1"

GEN_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct"
VERIFIER_MODEL_ID = "mistralai/Mistral-7B-Instruct-v0.3"

G1_SYSTEM = (
    "Express the supplied candidate as a concise English factual statement that answers the question, "
    "without judging its truth. Use only the information in the question and candidate. Do not mention "
    "letters, sources, confidence, evidence quality, a video narrator or a benchmark. Keep the subject, "
    "predicate, quantifiers, negation, colors, numbers, units, proper nouns, time order and scope strictly "
    "intact. Preserve quoted text for OCR and exact named entities/colors/numbers without substituting "
    "broader or narrower terms (e.g. do not change 'blue' to 'azure' or 'black' to 'dark'). Do not invent "
    "missing details.\n"
    "Produce A, a compact factual statement. Give L1 and L2 by replacing different verbs, predicates, or "
    "common nouns/phrases with exact synonymous expressions while retaining the syntax and preserving all "
    "colors, numbers, and proper nouns verbatim. Give S1 and S2 by rearranging grammatical structure "
    "(e.g. active/passive, clause order, fronting) while preserving all semantic roles and exact facts. "
    "Give P1 and P2 as idiomatic, substantially reworded paraphrases with the exact same factual meaning. "
    "Avoid shared generic reporting templates. For each family the three texts including A must be distinct "
    "beyond punctuation and prefixes. If a transformation is impossible without a factual change, use null "
    "and explain why. Return exactly one JSON object with A, L1, L2, S1, S2, P1, P2 and notes."
)

Q1_SYSTEM = (
    "Treat the passage as a claim, regardless of whether it is true. Which option does this passage uniquely "
    "support as an answer to this question? Use only the supplied passage, question and shuffled options. "
    "Return JSON only: {\"choice\": 0|1|2|3|\"UNKNOWN\", \"reason\": \"short reason\"}."
)

Q2_SYSTEM = (
    "Given the question and two standalone claims, decide whether the first entails the second and whether "
    "the second entails the first in the context of the question. Check agent, patient, event, polarity, "
    "numbers, units, colors, proper nouns, temporal order, causality, specificity and modality. Ordinary "
    "synonymous phrasing or grammatical restructuring expressing the exact same fact counts as mutual "
    "entailment (both true). Also classify the edit as lexical, syntactic, free, formatting_only or unclear. "
    "Return false if there is a genuine factual mismatch or ambiguity. "
    "Return JSON only: {\"a_entails_b\": true|false, \"b_entails_a\": true|false, "
    "\"edit_type\": \"lexical\"|\"syntactic\"|\"free\"|\"formatting_only\"|\"unclear\", \"mismatch\": \"\"}."
)

FIELDS_7 = ("A", "L1", "L2", "S1", "S2", "P1", "P2")


def _norm(x: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", x or "").casefold()))


def _clean_opt(opt: str) -> str:
    return re.sub(r"^[A-D]\.\s*", "", opt.strip()).strip()


def _extract_json_obj(raw: str) -> Optional[Dict]:
    if not raw:
        return None
    s = raw.strip()
    # Strip markdown fences
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Find first {...} block
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _load_llm(model_id: str):
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    return tok, model


@torch.inference_mode()
def _batch_generate(
    tok,
    model,
    prompts: List[Tuple[str, str]],
    max_new_tokens: int = 384,
    batch_size: int = 16,
    label: str = "gen",
) -> List[str]:
    outputs: List[str] = []
    t0 = time.time()
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        texts = []
        for sys_msg, usr_msg in chunk:
            # Handle models without explicit system role gracefully (Mistral merges system into user)
            if "mistral" in (getattr(tok, "name_or_path", "") or "").lower():
                msgs = [{"role": "user", "content": f"{sys_msg}\n\n{usr_msg}"}]
            else:
                msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}]
            texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        for row_ids in gen[:, in_len:]:
            outputs.append(tok.decode(row_ids, skip_special_tokens=True).strip())
        if (start // batch_size) % 5 == 0 or start + batch_size >= len(prompts):
            print(f"  [{label}] {min(start + batch_size, len(prompts))}/{len(prompts)} ({time.time() - t0:.1f}s)", flush=True)
    return outputs


def _parse_g1_record(raw: str) -> Tuple[Dict[str, str], str]:
    obj = _extract_json_obj(raw)
    out = {k: "" for k in FIELDS_7}
    notes = ""
    if not obj:
        return out, f"json_parse_fail: {raw[:120]}"
    for k in FIELDS_7:
        val = obj.get(k)
        if isinstance(val, str):
            val = re.sub(r"\s+", " ", val).strip()
            # Reject literal 'null' string
            if val.lower() in ("null", "none", "n/a"):
                val = ""
            out[k] = val
    notes = str(obj.get("notes", "") or "")
    return out, notes


def _run_q1_q2_for_records(
    tok_v,
    model_v,
    records: List[Dict],
    q_by_qid: Dict[str, Dict],
    round_num: int,
    qc_log_out: List[Dict],
    batch_size: int = 32,
    already_passed_A: Optional[set] = None,
) -> Dict[str, Dict]:
    """Run independent blind Q1 (shuffled 4 options) and Q2 (bidirectional entailment) on `records`."""
    already_passed_A = already_passed_A or set()
    # 1. Build ALL Q1 prompts (skip A if already passed in Round 1!)
    q1_meta = []
    q1_prompts = []
    q1_pass: Dict[Tuple[str, str], bool] = {}
    q1_reason: Dict[Tuple[str, str], str] = {}
    for rec in records:
        tid = rec["text_id"]
        if tid in already_passed_A:
            q1_pass[(tid, "A")] = True
            q1_reason[(tid, "A")] = "ok"
        it = q_by_qid[rec["qid"]]
        q_txt = it["question"].strip()
        orig_opts = [_clean_opt(o) for o in it["options"]]
        for field in FIELDS_7:
            if field == "A" and tid in already_passed_A:
                continue
            txt = rec.get(field, "").strip()
            if not txt:
                continue
            sd = int(hashlib.sha256(f"q1:{tid}:{field}:r{round_num}".encode()).hexdigest()[:12], 16)
            perm = list(range(len(orig_opts)))
            random.Random(sd).shuffle(perm)
            shuf_lines = "\n".join(f"{i}. {orig_opts[orig_idx]}" for i, orig_idx in enumerate(perm))
            usr = f"Question: {q_txt}\nPassage: {txt}\nShuffled options:\n{shuf_lines}"
            q1_meta.append((tid, rec["qid"], field, rec["option_under_original_order"], sd, perm, txt))
            q1_prompts.append((Q1_SYSTEM, usr))

    q1_raws = _batch_generate(tok_v, model_v, q1_prompts, max_new_tokens=96, batch_size=batch_size, label=f"Q1-r{round_num}")
    for meta, raw in zip(q1_meta, q1_raws):
        tid, qid, field, target_orig, sd, perm, txt = meta
        obj = _extract_json_obj(raw)
        choice_val = None
        reason = ""
        if obj and "choice" in obj:
            c = obj["choice"]
            reason = str(obj.get("reason", ""))
            if isinstance(c, int) and 0 <= c < len(perm):
                choice_val = c
            elif isinstance(c, str) and c.strip().isdigit() and 0 <= int(c.strip()) < len(perm):
                choice_val = int(c.strip())
        else:
            m = re.search(r'"choice"\s*:\s*([0-3])', raw)
            if m:
                choice_val = int(m.group(1))
        mapped_orig = perm[choice_val] if choice_val is not None else None
        ok = mapped_orig == target_orig
        q1_pass[(tid, field)] = ok
        q1_reason[(tid, field)] = "ok" if ok else f"q1_mismatch(pred={mapped_orig},exp={target_orig})"
        qc_log_out.append({
            "stage": "Q1", "round": round_num, "text_id": tid, "qid": qid, "field": field,
            "seed": sd, "perm": perm, "mapped_orig": mapped_orig, "target_orig": target_orig,
            "pass": ok, "reason": reason[:160], "raw": raw[:200],
        })

    # 2. Build Q2 prompts for all variants where A and v both passed Q1
    q2_meta = []
    q2_prompts = []
    for rec in records:
        tid = rec["text_id"]
        if not q1_pass.get((tid, "A"), False):
            continue
        q_txt = q_by_qid[rec["qid"]]["question"].strip()
        a_txt = rec["A"].strip()
        for field in ("L1", "L2", "S1", "S2", "P1", "P2"):
            v_txt = rec.get(field, "").strip()
            if not v_txt or not q1_pass.get((tid, field), False):
                continue
            usr = f"Question: {q_txt}\nClaim 1: {a_txt}\nClaim 2: {v_txt}"
            q2_meta.append((tid, rec["qid"], field))
            q2_prompts.append((Q2_SYSTEM, usr))

    q2_raws = _batch_generate(tok_v, model_v, q2_prompts, max_new_tokens=128, batch_size=batch_size, label=f"Q2-r{round_num}")
    q2_pass: Dict[Tuple[str, str], bool] = {}
    q2_reason: Dict[Tuple[str, str], str] = {}
    for (tid, qid, field), raw in zip(q2_meta, q2_raws):
        obj = _extract_json_obj(raw)
        a2b = bool(obj.get("a_entails_b")) if obj else False
        b2a = bool(obj.get("b_entails_a")) if obj else False
        etype = str(obj.get("edit_type", "unclear")).strip().lower() if obj else "parse_fail"
        mismatch = str(obj.get("mismatch", "")) if obj else raw[:120]
        ok = a2b and b2a and etype not in ("formatting_only",)
        q2_pass[(tid, field)] = ok
        if ok:
            q2_reason[(tid, field)] = "ok"
        elif not obj:
            q2_reason[(tid, field)] = "q2_parse_fail"
        elif etype == "formatting_only":
            q2_reason[(tid, field)] = "q2_formatting_only"
        else:
            q2_reason[(tid, field)] = f"q2_entail_fail(a2b={a2b},b2a={b2a})"
        qc_log_out.append({
            "stage": "Q2", "round": round_num, "text_id": tid, "qid": qid, "field": field,
            "a_entails_b": a2b, "b_entails_a": b2a, "edit_type": etype,
            "pass": ok, "mismatch": mismatch[:160], "raw": raw[:200],
        })

    # 3. Aggregate per-record family QC flags (`A`, `L`, `S`, `P`)
    qc_by_tid: Dict[str, Dict] = {}
    for rec in records:
        tid = rec["text_id"]
        flags = {}
        # A
        if not _norm(rec.get("A", "")):
            flags["A"] = "empty_A"
        elif not q1_pass.get((tid, "A"), False):
            flags["A"] = q1_reason.get((tid, "A"), "q1_fail_A")
        else:
            flags["A"] = "pass"

        for fam in ("L", "S", "P"):
            f1, f2 = f"{fam}1", f"{fam}2"
            if flags["A"] != "pass":
                flags[fam] = "anchor_A_failed"
                continue
            vals = [_norm(rec.get("A", "")), _norm(rec.get(f1, "")), _norm(rec.get(f2, ""))]
            if not all(vals):
                flags[fam] = "empty_variant"
            elif len(set(vals)) != 3:
                flags[fam] = "surface_duplicate"
            elif not q1_pass.get((tid, f1), False):
                flags[fam] = f"{f1}_{q1_reason.get((tid, f1), 'q1_fail')}"
            elif not q1_pass.get((tid, f2), False):
                flags[fam] = f"{f2}_{q1_reason.get((tid, f2), 'q1_fail')}"
            elif not q2_pass.get((tid, f1), False):
                flags[fam] = f"{f1}_{q2_reason.get((tid, f1), 'q2_fail')}"
            elif not q2_pass.get((tid, f2), False):
                flags[fam] = f"{f2}_{q2_reason.get((tid, f2), 'q2_fail')}"
            else:
                flags[fam] = "pass"
        qc_by_tid[tid] = flags
    return qc_by_tid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_batch_size", type=int, default=16)
    ap.add_argument("--qc_batch_size", type=int, default=32)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    forms = [json.loads(l) for l in (KIT_DIR / "rewrite_template.jsonl").read_text().splitlines() if l.strip()]
    confirm = json.loads((REPO_ROOT / "data/batch_c_confirm_120.json").read_text())
    q_by_qid = {it["question_id"]: it for it in confirm}
    assert len(forms) == 240

    # --- ROUND 1 GENERATION (G1) ---
    print(f"[ND-1 Step 01] Loading Generator: {GEN_MODEL_ID}", flush=True)
    tok_g, model_g = _load_llm(GEN_MODEL_ID)
    g1_prompts = []
    for f in forms:
        it = q_by_qid[f["qid"]]
        opt_txt = _clean_opt(it["options"][f["option_under_original_order"]])
        usr = f"Question: {it['question'].strip()}\nCandidate answer: {opt_txt}"
        g1_prompts.append((G1_SYSTEM, usr))

    r1_raws = _batch_generate(tok_g, model_g, g1_prompts, max_new_tokens=384, batch_size=args.gen_batch_size, label="G1-r1")
    r1_records = []
    for f, raw in zip(forms, r1_raws):
        parsed, notes = _parse_g1_record(raw)
        rec = {
            "text_id": f["text_id"],
            "qid": f["qid"],
            "option_under_original_order": f["option_under_original_order"],
            **parsed,
            "notes_r1": notes,
            "raw_r1": raw,
        }
        r1_records.append(rec)

    del model_g, tok_g
    gc.collect()
    torch.cuda.empty_cache()

    # --- ROUND 1 INDEPENDENT BLIND VERIFICATION (Q1 + Q2) ---
    print(f"[ND-1 Step 02] Loading Independent Verifier: {VERIFIER_MODEL_ID}", flush=True)
    tok_v, model_v = _load_llm(VERIFIER_MODEL_ID)
    qc_log: List[Dict] = []
    qc_r1 = _run_q1_q2_for_records(tok_v, model_v, r1_records, q_by_qid, round_num=1, qc_log_out=qc_log, batch_size=args.qc_batch_size)

    # Identify records with ANY non-pass family (`A, L, S, P`) for the single allowed retry!
    need_retry = [rec for rec in r1_records if any(qc_r1[rec["text_id"]][k] != "pass" for k in "ALSP")]
    print(f"[ND-1 Step 02] Round 1 complete. Records needing single retry: {len(need_retry)}/240", flush=True)

    final_records: Dict[str, Dict] = {}
    raw_audit_rows: List[Dict] = []
    for rec in r1_records:
        tid = rec["text_id"]
        final_records[tid] = {
            "text_id": tid,
            "qid": rec["qid"],
            "option_under_original_order": rec["option_under_original_order"],
            **{k: rec[k] for k in FIELDS_7},
            "qc": dict(qc_r1[tid]),
        }

    r2_records: List[Dict] = []
    qc_r2: Dict[str, Dict] = {}
    if need_retry:
        del model_v, tok_v
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[ND-1 Step 01b] Reloading Generator for Round 2 single retry ({len(need_retry)} records)", flush=True)
        tok_g, model_g = _load_llm(GEN_MODEL_ID)
        r2_prompts = []
        for rec in need_retry:
            it = q_by_qid[rec["qid"]]
            opt_txt = _clean_opt(it["options"][rec["option_under_original_order"]])
            failed_fams = [k for k in "ALSP" if qc_r1[rec["text_id"]][k] != "pass"]
            usr = (
                f"Question: {it['question'].strip()}\nCandidate answer: {opt_txt}\n"
                f"Note: Keep all colors, numbers, units, and proper nouns verbatim; ensure exact factual "
                f"equivalence and surface distinctness across A and each family's two variants "
                f"(retry needed for: {','.join(failed_fams)})."
            )
            r2_prompts.append((G1_SYSTEM, usr))
        r2_raws = _batch_generate(tok_g, model_g, r2_prompts, max_new_tokens=384, batch_size=args.gen_batch_size, label="G1-r2")
        for rec, raw in zip(need_retry, r2_raws):
            parsed, notes = _parse_g1_record(raw)
            tid = rec["text_id"]
            merged = dict(parsed)
            if qc_r1[tid]["A"] == "pass":
                merged["A"] = rec["A"]
                for fam in ("L", "S", "P"):
                    if qc_r1[tid][fam] == "pass":
                        merged[f"{fam}1"] = rec[f"{fam}1"]
                        merged[f"{fam}2"] = rec[f"{fam}2"]
            r2_records.append({
                "text_id": tid,
                "qid": rec["qid"],
                "option_under_original_order": rec["option_under_original_order"],
                **merged,
                "notes_r2": notes,
                "raw_r2": raw,
            })

        del model_g, tok_g
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[ND-1 Step 02b] Reloading Independent Verifier for Round 2 QC ({len(r2_records)} records)", flush=True)
        tok_v, model_v = _load_llm(VERIFIER_MODEL_ID)
        passed_A_r1 = {rec["text_id"] for rec in r2_records if qc_r1[rec["text_id"]]["A"] == "pass"}
        qc_r2 = _run_q1_q2_for_records(
            tok_v, model_v, r2_records, q_by_qid, round_num=2, qc_log_out=qc_log,
            batch_size=args.qc_batch_size, already_passed_A=passed_A_r1,
        )
        for rec2 in r2_records:
            tid = rec2["text_id"]
            # Update final record: if A passed in r2 (or was kept from r1), accept passing families from r2
            cur = final_records[tid]
            if qc_r1[tid]["A"] != "pass" and qc_r2[tid]["A"] == "pass":
                cur["A"] = rec2["A"]
                cur["qc"]["A"] = "pass"
                for fam in ("L", "S", "P"):
                    cur[f"{fam}1"] = rec2[f"{fam}1"]
                    cur[f"{fam}2"] = rec2[f"{fam}2"]
                    cur["qc"][fam] = qc_r2[tid][fam]
            elif cur["qc"]["A"] == "pass":
                for fam in ("L", "S", "P"):
                    if cur["qc"][fam] != "pass" and qc_r2[tid][fam] == "pass":
                        cur[f"{fam}1"] = rec2[f"{fam}1"]
                        cur[f"{fam}2"] = rec2[f"{fam}2"]
                        cur["qc"][fam] = "pass"
                    elif cur["qc"][fam] != "pass":
                        cur["qc"][fam] = qc_r2[tid][fam]
            else:
                cur["qc"] = dict(qc_r2[tid])

    del model_v, tok_v
    gc.collect()
    torch.cuda.empty_cache()

    r2_by_tid = {r["text_id"]: r for r in r2_records}
    for rec in r1_records:
        tid = rec["text_id"]
        fin = final_records[tid]
        w_a = max(1, len(fin["A"].split()))
        len_ratios = {f: round(len(fin[f].split()) / w_a, 3) for f in ("L1", "L2", "S1", "S2", "P1", "P2")}
        len_flags = {f: (0.67 <= r <= 1.50) for f, r in len_ratios.items()}
        raw_audit_rows.append({
            "text_id": tid,
            "qid": rec["qid"],
            "option_under_original_order": rec["option_under_original_order"],
            "round1": {k: rec[k] for k in FIELDS_7},
            "qc_round1": qc_r1[tid],
            "notes_round1": rec["notes_r1"],
            "retried": tid in r2_by_tid,
            "round2": {k: r2_by_tid[tid][k] for k in FIELDS_7} if tid in r2_by_tid else None,
            "qc_round2": qc_r2.get(tid),
            "final_qc": fin["qc"],
            "word_len_ratios_vs_A": len_ratios,
            "word_len_in_067_150": len_flags,
        })

    # Write outputs in EXACT template order!
    with (OUT_DIR / "rewrites_raw.jsonl").open("w", encoding="utf-8") as f:
        for row in raw_audit_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (OUT_DIR / "qc_log.jsonl").open("w", encoding="utf-8") as f:
        for row in qc_log:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    locked_path = OUT_DIR / "rewrites_locked.jsonl"
    with locked_path.open("w", encoding="utf-8") as f:
        for form in forms:
            f.write(json.dumps(final_records[form["text_id"]], ensure_ascii=False) + "\n")

    print(f"[ND-1 Step 02] Wrote {locked_path}. Running kit surface verifier check_batch.py texts...", flush=True)
    subprocess.run([sys.executable, str(KIT_DIR / "check_batch.py"), "texts", str(locked_path)], check=True)
    print("[ND-1 Step 01+02] COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
