---
tags:
  - multimodal
  - decision-model
  - jev
  - evidence-isolation
  - research
---

# Trimodal Jev Toxicity Isolation (`UUUooUUU/trimodal-jev-toxicity-isolation`)

Research artifact, code, experimental data, and results repository for **Label-Free Relational Toxicity Isolation for Trimodal Typed-Decision Models (Jev)**.

## Repository Layout

- `docs/design_trimodal_v4.md` — Latest research plan (v4), integrating dual Trimodal consumers (**UniJev-9B** + **OmniJev-4B** `omnijev.net`) and auxiliary migration consumers (**Intern-Decision-4B**, **Qwen-Audio-3.1-Jev**).
- `docs/design-trimodal-v3.md` & `docs/probe-design-reverse.md` — Previous design snapshots for provenance.
- `stage_m1/` — Stage -1 smoke-test pipeline (`toxicity.py`, `test_toxicity.py`, `run_smoke_unijev.py`, `setup_runpod.sh`).
- `data/` — Constructed probe packs and Video-MME split manifests (synced as generated).
- `results/` — Experiment metrics, smoke reports, and evaluation logs (synced as generated).
- `checkpoints/` — Trained lightweight admission/isolation policies (Stage 1 GRPO, if Stage 0 passes).

## Syncing Experiment Artifacts

```bash
python3 sync_to_hf.py --repo_id UUUooUUU/trimodal-jev-toxicity-isolation --local_dir .
```
