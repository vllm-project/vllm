# Overlay v0.32.0 — SenseNova-Loop-9B AWQ support

Two-file-class overlay on top of the **stock** `vllm/vllm-openai` release, pinned by digest
`sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34` (= `v0.32.0`,
the image production already runs on po-2025 and ai-01).

Purpose: serve `sensenova/SenseNova-Loop-9B-AWQ` (revision `9250902822d8…`) on SM 8.6 with
its packed AWQ embedding. Stock v0.32.0 has no `sensenova_loop` architecture and refuses a
pack-quantized `embed_tokens`.

## What is installed

Five new modules under `site-packages/vllm/` (no existing file is modified except three
one-line registry entries):

| File | Role |
|---|---|
| `transformers_utils/configs/sensenova_loop.py` | HF config for the looped 56-layer / 32-physical-layer layout |
| `model_executor/models/sensenova_loop.py` | model class; shares stateless weights across loop iterations, loads the AWQ packed embedding |
| `model_executor/layers/sensenova_loop_mhc.py` | multi-head-cross attention layers |
| `model_executor/layers/sensenova_awq_embedding.py` | INT4 group-128 embedding lookup (`qweight`/`qzeros`/`scales`) |
| `model_executor/kernels/mhc/sensenova_loop.py` | MHC kernels |

Registry entries (`install_overlay.py`): `_CONFIG_REGISTRY["sensenova_loop"]`,
`_CLASS_TO_MODULE["SenseNovaLoopConfig"]`, and two model names
(`Qwen3_5LoopForConditionalGeneration`, `SenseNovaLoopForConditionalGeneration`).
Install is assertion-guarded: every anchor must occur exactly once, and every installed file
is `compile()`d before the image build fails.

`preflight.py` is **not** installed in the image: it is a process-local registration used to
validate the config without touching installed files (28 physical layers, 56 execution
layers, 14 `full_attention`).

## Provenance

- Model class and kernels come from the upstream vLLM PR runtime for the SenseNova-Loop
  architecture (source tree kept in the evaluation notes), modified here for single-GPU AWQ:
  packed embedding, weight sharing across the loop, `loaded`/`missing` parameter assert.
- Evaluated on po-2025 (RTX 3080 Ti Laptop, SM 8.6) on 2026-11-30 → 2026-12-03.
- Decision to promote: `paired_compare.py` rule v2, SenseNova 85/87/85/80 vs FrogNano
  76.0 mean over 6 passes → mean gain +8.2 items, pooled sign p = 0.00064. Record:
  memory `project-frognano-replacement-bench.md`; issue jsboige/vllm#70.

## Rebuild (reproducible — this is why the overlay lives in the repo)

```powershell
docker build -t vllm-openai-v0320-sensenova:v1 `
  myia_vllm/configs/docker/overlay_v0320_sensenova
```

The base is pinned by digest, so the build is reproducible as long as the digest remains
available on Docker Hub. The layer is ~230 kB; no wheel is installed.
