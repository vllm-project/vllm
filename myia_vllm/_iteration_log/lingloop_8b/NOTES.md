# WebBrain-LingLoop-8B-A1.3B — evaluation (2026-12-04)

Requested by the user on 2026-12-03 ("Un autre modèle à évaluer")
on <https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B>.
Read-only evaluation from po-2026. **Verdict: not servable on our stack today; parked
with explicit wake conditions.**

## What the model claims (README, unverified)

- 8B total / 1.3B active MoE, hybrid with a looped core: layers 4–19 run twice
  (virtual slots 24–39 on the second pass), 12.63M adapter added, base weights frozen.
- `config.json`: `architectures: ["LoopedBailingMoeV3ForCausalLM"]`,
  `model_type: bailing_hybrid`, 24 layers, 128 experts / 8 active, hidden 1536,
  vocab 157184, `max_position_embeddings` 131072, `rope_theta` 6e6, partial rotary
  0.5, `auto_map` pointing at custom code (`configuration_bailing_moe_v3.py`,
  `modeling_bailing_moe_v3.py`, `looped_bailing.py`, `looped_ling3.py`).
- BFCL claims: single-turn 75/80 (93.75 %) vs 72/80 (90.00 %) for the compared
  model; multi-turn 5/20 (25.00 %) for both. **Not verified locally.**

## What was measured (2026-12-03 ~23:56Z → 2026-12-04 00:05Z)

| Check | Result |
| --- | --- |
| vLLM v0.23.0 (our image `vllm/vllm-openai:v0.23.0`) | 365 registered architectures; **no `LoopedBailingMoeV3ForCausalLM`** (it has `BailingMoe`, `BailingMoeV2`, `BailingMoeV2_5`, `IQuestLoopCoder`) → cannot load |
| vLLM upstream `main` registry (fetched same night) | `BailingMoeV3ForCausalLM` + `BailingMoeV3VLForConditionalGeneration`; **no Looped/loop Bailing class** → not supported upstream today either. The README's `vllm serve` line carries no version/flag and matches no registered class |
| llama.cpp upstream `master` (`src/llama-arch.cpp`) | `LLM_ARCH_BAILINGMOE3` and `LLM_ARCH_INKLING2_LOOP`; **no `bailingmoe3_loop`** — while the README states "a llama.cpp build with `bailingmoe3_loop` support is required" ⇒ non-upstream build needed |
| GGUF availability | **none published**: the HF file list (50 entries) is 33 BF16 safetensors shards + configs/tokenizer + 4 python files + `TEST_CARD{,2,3}.md`. The GGUF names quoted in the README (BF16 / Q6_K / Q4_K_M) are **not** in the repo |
| Licence | **not stated** (HF API `cardData.license` absent) |
| Local runtime (po-2026) | llama.cpp `ghcr.io/ggml-org/llama.cpp:server-cuda` (build 12767, commit a8ad690ca, created 2026-11-26) present; ollama installed; i7-12700H, 63.8 GB RAM, 232 GB free on C: — hardware is not the blocker |

## Why parked, and what wakes it

1. **vLLM registers `LoopedBailingMoeV3`** — our fork syncs upstream; re-check at
   each image bump, no extra watch needed.
2. **llama.cpp merges `bailingmoe3_loop` AND a GGUF is published** — Q4_K_M at
   ~5.3 GB would run partial-offload next to Mellum (~4 GB VRAM free) or fully on
   CPU (1.3B active on 12 cores is plausible at ~10 tok/s).
3. **The publisher publishes the promised GGUF and an explicit licence.**

Then the comparison is already instrumented: `myia_vllm/scripts/testing/quality_bench_po2025.py`
(120 deterministic tasks, `SEED = 20261104`), the same bench the Mellum run used
(120/120 with reasoning vs 82/120 without, seat doc `docs/seats/po2026-local-model.md`).

## Boundaries stated for the reader

- A remote-code path (`--model-impl transformers --trust-remote-code`) was **not**
  attempted: it executes publisher code (to be audited first), needs ~16 GB of
  BF16 weights, and has no measured basis.
- The same vendor's `WebBrain-RingLoop-16B-A1.4B` (asked earlier) belongs to the
  same loop family; the same blocking facts apply unless it ships a supported
  runtime and a licence.
- README/repo inconsistency (GGUF promised but absent, `TEST_CARD*` files, no
  licence) is itself a signal: treat the publisher's performance claims as
  unverified.

## Evidence

- Architecture list: `docker run --rm --entrypoint python3 vllm/vllm-openai:v0.23.0
  -c "…ModelRegistry.get_supported_archs()…"` (365 archs, no Looped class).
- Upstream registries: `raw.githubusercontent.com/vllm-project/vllm/main/…/registry.py`,
  `raw.githubusercontent.com/ggml-org/llama.cpp/master/src/llama-arch.cpp` (both
  fetched 2026-12-04).
- Repo metadata: `https://huggingface.co/api/models/webbrain-one/WebBrain-LingLoop-8B-A1.3B`
  (file list, no licence, lastModified 2026-12-03T05:25:43Z).
