# MiniCPM5-15B-A2.5B on a 16 GiB laptop GPU — evaluation and the GGUF/drafter question

Seat `myia-po-2026:Embeddings`, 2026-12-06, two GPU windows: 20:59Z–21:40Z (llama.cpp route)
and 22:38Z–23:09Z (stock vLLM nightly route, section "Route 2 measured" further down). The
first was announced on the
workspace `Embeddings` dashboard, cross-posted to `vllm`, DM to `myia-po-2025:claudish`
because the `mellum` hub endpoint is a secondary endpoint on the same card).
User request (verbatim, 06/12 20:11Z): « Est-ce que tu pourrais vérifier le modèle suivant,
et voir notamment si on peut onboarder les travaux de ai-01 sur les ggufs pour le faire
fonctionner avec son drafter ? https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B »

Qualifiers used below: **VÉRIFIÉ** = measured here or read in the code; **RAPPORTÉ** =
vendor or upstream claim, not measured here; **SUPPOSÉ** = inference.

## The model

- **VÉRIFIÉ** (Hub metadata, `config.json`, GGUF header): `MiniCPM5MoEForCausalLM`,
  `model_type minicpm5_moe`, Apache-2.0, languages declared en/zh; 15.0 B total / 2.5 B
  active; hidden 2048, 28 layers, layer 0 dense (ffn 8192), layers 1–27 MoE with
  **160 routed experts + 1 shared, 16 routed per token**, expert ffn 512, GQA 32 Q / 2 KV
  heads, head_dim 128, `use_gated_attention`, vocab 130 560, context 524 288, rope_theta
  5e6, `routed_scaling_factor` 3.66; **0 MTP/draft tensors** in the weight index (13 269
  tensors). GGUF metadata: `general.architecture = minicpm5_moe`, `expert_gating_func = 2`,
  `leading_dense_block_count = 1`.
- Vendor claims **RAPPORTÉ** (card): beats Qwen3.6-35B-A3B overall, AA-Index 11, 52 tok/s
  on an iPhone, agent-harness compatible (Codex, Claude Code…), thinking **on by default**
  (`enable_thinking: false` disables it).
- Recommended sampling **RAPPORTÉ**: thinking `T=1.0, top_p=0.95, min_p=0`; non-thinking
  `T=0.7, top_p=0.80, top_k=20, min_p=0, presence_penalty=1.5`. The card warns that
  **llama.cpp's default `min_p=0.05` triggers repetition loops** — pass `--min-p 0`.

## The drafter (DSpark)

- **VÉRIFIÉ**: `openbmb/MiniCPM5-15B-A2.5B-DSpark`, arch `Qwen3DSparkModel`, 5 layers,
  hidden 2048, `target_layer_ids [1,7,13,19,25]`, `num_target_layers 28`, `block_size 7`,
  mask_token_id 5, confidence head + vanilla Markov head (rank 256), BF16, 857 273 722 B.
  GGUF twin: `MiniCPM5-15B-A2.5B-DSpark.gguf`, 862 445 472 B.
- Vendor acceptance **RAPPORTÉ** (mean accepted length per verification step): aggregate
  **4.12** (thinking T=0), 3.82 (non-thinking T=0), 3.46 / 3.40 at T=1.0. The GGUF card adds
  the warning we confirmed: « If you use a quantized model, the acceptance rate may drop,
  in which case reduce this value (e.g., to 2) ».

## Assets used here (outside the repo, `D:\Dev\vllm\.tmp\minicpm5\`)

| file | bytes | sha256 (verified) |
|---|---:|---|
| `model/MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 9 115 883 936 | `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` |
| `model/MiniCPM5-15B-A2.5B-DSpark.gguf` | 862 445 472 | `13841d58795d722acfe260b30f8ef2bcd7dfa83709309287d399bb7ecd46df9e` |
| `model-gptq/model.safetensors` (vendor "GPTQ", in fact AWQ) | 8 604 124 656 | `f4f8e3c0effef81eca54fc279896f64421676ddd42718f9b3b4766bb1737473c` |
| `model-dspark/model.safetensors` | 857 273 722 | `62700e947e58759689945dfb4e216d2d7a2bcb4353b77478b8e7e099b437cbda` |

The vendor's `-GPTQ` repository declares **`quant_method: "awq"`** (4 bit, group 128, gemm,
`modules_to_not_convert: ["lm_head"]`) — i.e. an AWQ checkpoint under a GPTQ name. That
matters for vLLM: AWQ-4bit is the format this fleet already serves.

## Route 1 — llama.cpp (measured, works today)

Host: RTX 3080 Ti Laptop, 16 384 MiB, SM 8.6, Windows native binaries
(`llama-server` build **12977 / 1.1.1-dev**, `commit 1579b0254`; the vendor's minimum is
b12847), `-ngl 99 -fa on --min-p 0 --jinja --reasoning-format deepseek`.

### Single stream (greedy, `temperature 0`, 400 tokens, 4 prompts × 2 runs, warm-up before each prompt)

| config | thinking off | thinking on | VRAM |
|---|---:|---:|---:|
| no draft, 32 K ctx, 1 slot | **149.3** tok/s (median; 145.8–154.4) | **142.4** (120.5–150.3) | 10 507 MiB |
| DSpark `n_max 7` | 87.3 (59.8–127.2) | 128.7 (106.7–149.3) | 12 097 MiB |
| DSpark `n_max 2` (vendor's advice for a quantized target) | 115.1 (92.4–137.5) | 139.2 (127.3–165.1) | 12 09x MiB |

Thinking on with `max_tokens 400` produced **reasoning only on 8/8 prompts** (400 reasoning
events, zero content) — the model reasons hard; consumers need a budget of thousands.

Draft acceptance read from the server log (`draft acceptance = … mean len = …`):

| config | non-thinking | thinking |
|---|---|---|
| `n_max 7` | 7.9–34.5 % accepted, **mean len 1.55–2.56** | 28.6–42.5 %, **2.97–3.95** |
| `n_max 2` | 57.1–77.9 %, **2.14–2.56** | (same order) |

Against the vendor's 3.82 (non-thinking) / 4.12 (thinking): **the Q4_K_M target costs about
half the acceptance length in non-thinking mode**, exactly the caveat printed on the GGUF
card.

### Load (`perf` section of the 91-item bench: 1 000-token prompts, 800 output tokens, 8 slots, 3 samples)

| config | N=1 | N=4 | N=8 | VRAM |
|---|---:|---:|---:|---:|
| no draft, `-np 8 -c 32768` | **152.4** | **246.7** | **281.1** | 10 494 MiB |
| DSpark `n_max 2` | 147.1 | 192.7 | 251.4 | 12 123 MiB |
| Mellum 2.1 12B AWQ (reference, same card) | 139.5 | 266–273 | 266–273 | ~14.3 GiB |

**Verdict on the drafter: it never speeds anything up here.** −3 to −22 % depending on
load, plus 1.6 GiB of VRAM. The DSpark implementation itself works (llama.cpp logs
`draft-dspark`, `block_size=7`, `mask_token_id=5`, `n_extract=5`), the acceptance is simply
too low on a Q4 target for the draft work to pay for itself on this GPU. **SUPPOSÉ**: a
higher-precision target (Q8_0, BF16) would accept more, but neither fits 16 GiB.

Temperature ≤ 51 °C, 147→281 tok/s as concurrency rises: the card is comfortable, the model
is **faster than Mellum at N=1 and N=8** and slightly slower at N=4.

### Quality — po-2025's frozen 91-item bench (`mech_bench_v3b_20261203.py`, sha256 `5f165ea4…`), profile `sense_fleet` (thinking on, T=1.0, top_p 0.95, top_k 20, max_tokens 8192), same instrument and profile as Mellum's passes

| pass | total | code | tools | fr | qa | niah | truncated | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seed 42 | **86/91** | 29/30 | **14/15** | 12/15 | 20/20 | 11/11 | 1 | 9.3 min |
| seed 43 | **85/91** | 29/30 | **13/15** | 12/15 | 20/20 | 11/11 | 2 | 8.9 min |
| Mellum (06/12, seeds 42–45) | 84 / 83 / 85 / 82 | 30/30 ×4 | **12 / 11 / 11 / 12** | 13/12/13/12 | 20/19/20/20 | 9/11/11/10 | 2/0/0/1 | 4.2–5.7 min |

**Both MiniCPM5 passes clear po-2025's re-opening bar (≥ 84.2/91 and tools ≥ 13/15), and
both beat Mellum on tools.** Pooled over two seeds: 85.5/91 and 13.5/15, against Mellum's
83.5 and 11.5. It is a *bar clear*, not an adoption verdict: two seeds, one pass each, and
the decision rule of that bench (+10 items and a sign test) was written for a different
comparison.

Failures verified item by item (**no oracle defect**; the oracle is frozen and was rescored
by po-2025 against the incumbent with zero disagreement):

- c19: code for ISO durations handled `PT` but not the `P2D` prefix (real bug in its answer).
- t05: called `get_weather` for Toulouse, a city the simulator does not know, then answered
  from the prompt instead of the tool.
- f09: returned the conjugation table where the item wants one sentence in the future tense.
- f14: right list (`0,75 ; 0,9 ; 1,2 ; 1,4 ; 1,5`) but preceded by its computation, while the
  item requires a single line — a format instruction failure.
- f08 (seed 42) and two `fr` items (seed 43): `finish=length` at 8 192 tokens — repetition or
  runaway reasoning, the one real weakness observed.

## Route 2 — stock vLLM nightly (analysed in the tree, then **MEASURED in a second window — see "Route 2 measured" below**)

Read in our fork at `main` (`54c659e80f`) and in the nightly tag list:

- **VÉRIFIÉ**: MiniCPM5 landed upstream on 2026-11-29 (`77b42a2849`, PR #69127) with the
  tool parser fix `a35ce48caf` (PR #69128, 2026-11-30). **No release contains it** (v0.34.0
  is 2026-11-16) ⇒ a nightly **built at or after 2026-11-30**. Docker Hub currently serves
  `vllm/vllm-openai:nightly-c0e35334b8c4…` (2026-12-06).
- **VÉRIFIÉ**: the model is a native vLLM implementation (`vllm/models/minicpm5_moe/nvidia/`
  + its own config class), `SupportsQuant`, `packed_modules_mapping` for `qkv_proj` /
  `gate_up_proj`, `EagleModelMixin` aux hidden states (`_maybe_add_hidden_state`) and
  `LocalArgmaxMixin.compute_logits_local` — i.e. it already exposes exactly what DSpark needs.
- **VÉRIFIÉ**: DSpark exists in `v1/worker/gpu/spec_decode/dspark/` + `qwen3_dspark.py`
  (`Qwen3DSparkModel`), selected by `method: "dspark"`; there is **no target allow-list**.
- **VÉRIFIÉ**: the old WSL2 wall is gone — `VLLM_USE_V2_MODEL_RUNNER` no longer accepts 0
  (V1 removed), and the worker picks `NonUvaBuffer` automatically when pin-memory is
  unavailable, so **leave `VLLM_WSL2_ENABLE_PIN_MEMORY` unset**. SM 8.6 refuses nothing for
  this model; keep `kv_cache_dtype` non-FP8 (FP8 KV under FlashAttention is SM90+).
- **Vérifié, non booté**: the vendor's `-GPTQ` checkpoint is AWQ-4bit (see above); whether
  the MoE expert layout loads through `RoutedExperts` + the `w13_`/`w2_` loader is UNKNOWN
  until a boot. First boot to try (16 GiB ⇒ `--max-model-len 32768` first):
  `vllm serve /models/model-gptq --served-model-name MiniCPM5 --speculative-config '{"method":"dspark","model":"/models/model-dspark","num_speculative_tokens":7}' --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3`.

## Route 2 measured — second window, 2026-12-06 22:38:36Z → 23:09:29Z

Priority given by the fleet coordinator (ai-01:vllm, DM 22:33Z). Announced on `global`
with cross-posts and by DM to `myia-po-2025:claudish`: the `mellum` hub endpoint was down
for **30 min 53 s** and Mellum was restored and verified at the end (200 on loopback and
LAN, `finish=stop`, 401 without key, key fingerprint unchanged).
Image `vllm/vllm-openai:nightly-x86_64` = `0.35.0rc1.dev342+gc0e35334b`, digest
`ad5d6334bac7…`.

### Boot — the AWQ MoE layout loads

Pre-flight read in the image: `MiniCPM5MoEForCausalLM` and `Qwen3DSparkModel` are
registered, and `minicpm5` is one of the 63 tool parsers. The server:

`vllm serve /models/model-gptq --served-model-name MiniCPM5 --max-model-len 32768 --gpu-memory-utilization 0.80 --max-num-seqs 8 --enable-auto-tool-choice --tool-call-parser minicpm5 --reasoning-parser qwen3`

| | no drafter | + DSpark k=7 |
|---|---:|---:|
| boot (Mellum stopped → health 200) | 2 min 43 s | 2 min 49 s |
| model load | 8.16 GiB, 106.6 s | 9.96 GiB, 90.2 s |
| KV cache | **141,312 tokens** (4.25 GiB), 4.31× at 32K | **55,296 tokens** (2.41 GiB), 1.69× |
| VRAM (bench `perf`) | 13,836 MiB | 13,872 MiB |
| scheduler | — | `max_num_scheduled_tokens` capped at 2048 (logged warning) |

Drafter flags, as printed in the vendor's README:
`--speculative-config '{"method":"dspark","model":"/models/model-dspark","num_speculative_tokens":7}'`.
Both boots log `Pinned host memory is not available on this platform; UVA buffers fall back
to pageable host memory` — the automatic `NonUvaBuffer` fallback, with
`VLLM_WSL2_ENABLE_PIN_MEMORY` left unset.

### Load — same instrument as the llama.cpp table (bench `perf`: 1,000-token prompts, 800 output tokens, thinking on)

| config | N=1 | N=4 | N=8 |
|---|---:|---:|---:|
| vLLM nightly, no drafter | 148.0 | **370.4** | **572.9** |
| vLLM nightly + DSpark k=7 | 150.6 | **422.3** | 591.0 |
| llama.cpp, no drafter (first window) | 152.4 | 246.7 | 281.1 |
| llama.cpp + DSpark `n_max 2` | 147.1 | 192.7 | 251.4 |
| Mellum (vLLM v0.23.0, reference) | 139.5 | 266–273 | 266–273 |

**vLLM is 2.0× llama.cpp at N=8 and +49 % at N=4 on this model, equal at N=1**: the first
window understated the model's serving capacity by half under load.

Prefill, on fresh synthetic prompts (`mc5_prefill.py`): 2.9–3.2K tok/s at 1.8K tokens, 5.5K
at 7.1K, 4.5–4.6K at 14.2K, 3.9K at 21.3K — **identical with and without the drafter**, so
the 2048-token scheduler cap has no measured prefill cost at these sizes.

### The drafter reverses sign on vLLM

Single stream, greedy, 400 tokens (`mc5_probe.py`, 4 prompts × 2 runs): no drafter
**149.2** tok/s (thinking off) / **149.9** (on); with DSpark **161.6** (94–208) /
**228.0** (168–328). Acceptance read from the log (`SpecDecoding metrics`): mean acceptance
length 1.64–3.96, mostly 2.1–3.4, against 1.55–2.56 on llama.cpp for the same 4-bit target.

- Wins on the 800-token bench load at every N: **+1.8 % (N=1), +14.0 % (N=4), +3.2 % (N=8)**.
- Loses on short 400-token bursts under load: N=4 342 vs 379 (−10 %), N=8 476 vs 619 (−23 %)
  aggregate.
- Costs **61 % of the KV cache** (141,312 → 55,296 tokens).

So « the drafter never speeds anything up here » was a verdict on **llama.cpp's** DSpark,
not on the drafter. On vLLM it is a per-workload choice: worth it for reasoning-heavy
single-stream use and small batches, not for saturated ones.

Greedy canary: the first 90 characters are identical on 8/8 prompts; all 8 texts diverge
later (sha256 compared). Same family as the 2026-11-05 MTP canary (near-tie flip in batched
verification); similarity over the full texts is **not measured**.

### Quality — same bench, same profile `sense_fleet`

| pass | total | code | tools | fr | qa | niah | truncated | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM, seed 42 | **86/91** | 28/30 | **14/15** | 13/15 | 20/20 | 11/11 | 0 | 4.1 min |
| vLLM, seed 43 | **86/91** | 28/30 | **14/15** | 13/15 | 20/20 | 11/11 | 1 | 5.0 min |
| llama.cpp, seeds 42 / 43 (first window) | 86 / 85 | 29/30 | 14 / 13 | 12/15 | 20/20 | 11/11 | 1 / 2 | 9.3 / 8.9 min |

Budget difference, stated: these two passes ran at the bench default `max_tokens` 16384;
the llama.cpp passes ran at 8192. No item passes only thanks to the larger budget (the only
outputs above 8192 are f08 at 8,626 tokens, a grammar failure, and c26 at 16,384,
truncated), so the scores hold under an 8192 budget. Failures: c19 (ISO durations, the same
`P…D` prefix bug), c27 (seed 42) and c26 (seed 43, truncated), t05 (calls `get_weather` for
a city the simulator does not know — on llama.cpp too), f08 grammar, f09 future tense,
f12 passive. Each pass takes half the llama.cpp wall time.

### Verdict of the second window

- To serve this model on this seat, **vLLM nightly is the right route**: same quality,
  twice the aggregate of llama.cpp, with the tool parser and the Anthropic path.
- The drafter is **no longer rejected**: +14 % at N=4 and +52 % single-stream with reasoning,
  −10 to −23 % in short saturated bursts, against 61 % of the KV. Off by default where
  concurrency matters; on for a reasoning-heavy single-user lane.
- The nightly is not a release: pin it by digest. A release carrying `77b42a2849` is the
  durable target.

## Route 3 — ai-01's GGUF plugin (the user's question)

Read in `jsboige/vllm-gguf-plugin`, branch `integration/pending-prs-20261204` (clone
`.tmp/gguf-plugin`, head `a345745`) and in our vLLM tree:

1. **Target from GGUF — one adapter away.** The plugin picks the model class from the HF
   config and the weight adapter from `model_type`; `minicpm5_moe` is not remapped, so the
   generic adapter raises. Needs a new `weights_adapter/minicpm5.py` (about 90–120 lines,
   the size of `olmoe.py`/`gemma3.py`) + one registry line, because vLLM's names are
   DeepSeek-style (`mlp.gate`, `mlp.shared_experts.*`, `mlp.experts.{e}.*`) and GGUF's
   `attn_q` carries Q **and** the attention gate interleaved. Open risk in that adapter:
   llama.cpp's Q/K row permutation is only undone for `llama|mistral` today.
2. **Kernel side is clear.** The 160 experts are far under the 992-expert aligned-MMQ limit;
   the 256-expert cap is in the **legacy** kernel only and unreachable under `auto`;
   `top_k 16` and expert ffn 512 divide the Q4_K block (256) with zero row padding; SM 8.6
   clears every gate (`GGUFConfig.get_min_capability()` = 60, BF16 needs 800).
3. **The drafter is the real blocker, in two ways.**
   - **GGUF drafter: unsupported.** The plugin rewrites a draft model's config for
     `method == "mtp"` only; the speculator builds its own `ModelConfig` and never passes
     through the patched path ⇒ a GGUF DSpark draft would need new code in the plugin.
   - **Safetensors drafter: works as-is, but not thanks to the plugin** — the draft is
     loaded by stock vLLM (its `architectures[0]` is `Qwen3DSparkModel`, which vLLM
     registers), so the pairing "GGUF target + safetensors DSpark draft" is possible in
     principle, provided the plugin-wrapped target still exposes the aux hidden states.
4. **A package gate nobody had hit yet: `gguf` 0.19.0 (latest on PyPI) does not know
   `minicpm5_moe`.** The generic path requires the arch in `gguf.MODEL_ARCH_NAMES`; only
   gguf-py **master** has it (`MINICPM5_MOE`, plus a `MODEL_TENSORS` map). So even with the
   adapter, the plugin needs a `gguf` newer than anything published today, or a vendored
   patch of `constants.py`.

**Answer to the user**: ai-01's GGUF work **can** be onboarded for the target — it is one
adapter plus a `gguf` version problem, not a rewrite; but it is **not the shortest path for
this model**, because (a) vLLM already ships the model natively and (b) the drafter cannot
come from GGUF. The short path is *stock nightly + AWQ checkpoint + safetensors DSpark*;
the GGUF path only makes sense if the GGUF quant (9.1 GB) is what we want to serve.

## Verdict

- **The model is excellent for this seat**: 152 tok/s single-stream, 281 tok/s at N=8, 10.5 GiB,
  **85.5/91** and 13.5/15 tools on po-2025's bench — better than the serving model currently
  in place (Mellum, 83.5 / 11.5) at similar speed. It cannot replace Mellum's 131 K context
  (the Q4_K_M build here ran at 32 K; KV is 28 672 B/token ⇒ 131 K would be 3.7 GiB, feasible
  on its own but not with Mellum resident), so the two complement each other.
- **The DSpark drafter loses on llama.cpp** (−3 to −22 % throughput, +1.6 GiB, acceptance
  halved by the Q4 target). **Superseded the same night**: on vLLM it wins at small batch
  and single-stream reasoning — see "Route 2 measured".
- **`llama.cpp` route is production-ready today**, and **vLLM nightly was measured next**:
  same quality, 2× the aggregate at N=8, with the tool parser and the Anthropic path. The
  GGUF-plugin route costs an adapter and a `gguf` rebuild.

## Reproduction

```bash
# assets (parallel range downloader, verifies size + sha256)
bash .tmp/minicpm5-scripts/par_dl.sh openbmb/MiniCPM5-15B-A2.5B-GGUF \
  MiniCPM5-15B-A2.5B-Q4_K_M.gguf 9115883936 24 "$PWD/.tmp/minicpm5/model/MiniCPM5-15B-A2.5B-Q4_K_M.gguf" \
  658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523
# server (no draft = the measured best)
PATH="$PWD/.tmp/gguf-bench/bin/cudart:$PWD/.tmp/gguf-bench/bin/llama:$PATH" \
  llama-server.exe -m .tmp/minicpm5/model/MiniCPM5-15B-A2.5B-Q4_K_M.gguf -a MiniCPM5 \
  -ngl 99 -fa on --min-p 0 -c 32768 -np 8 --jinja --reasoning-format deepseek --port 8089
# single stream / concurrency
python -I .tmp/minicpm5-scripts/mc5_probe.py --base http://127.0.0.1:8089 --model MiniCPM5 \
  --label c1 --thinking off --runs 2
# quality (frozen instrument, fingerprint checked by the wrapper) and perf
BENCH_HTTP_URL=http://127.0.0.1:8089/v1/chat/completions python -I \
  .tmp/minicpm5-scripts/bench91_wrap.py .tmp/mellum91/bench --profile sense_fleet \
  --served-name MiniCPM5 --out out.jsonl --sections code,tools,fr,qa,niah --seed 42
# vLLM nightly (second window) — loopback only, no key on an evaluation server
MSYS_NO_PATHCONV=1 bash .tmp/minicpm5-scripts/vllm_serve.sh vllm-plain 5028
#   same server with the drafter:
MSYS_NO_PATHCONV=1 bash .tmp/minicpm5-scripts/vllm_serve.sh vllm-dspark 5028 \
  --speculative-config '{"method":"dspark","model":"/models/model-dspark","num_speculative_tokens":7}'
# load on fresh prompts (prefill rate = prompt_tokens / ttft), then restore Mellum
python -I .tmp/minicpm5-scripts/mc5_prefill.py --base http://127.0.0.1:5028 --label vllm-plain
docker stop mc5-eval-vllm-plain && docker start po2026-mellum-awq
```

Pitfalls met: the seat's Bash `$0`-relative paths break after an internal `cd` (absolute
paths in the downloader); the bench prints its `perf` records truncated to 600 chars, so
read the JSONL, never the log; `--reasoning-format deepseek` is needed to keep reasoning out
of `content` for the non-streaming scorers; thinking-on answers can spend the whole budget
in `reasoning_content`; `vllm serve --help` fails in a container without `--gpus` and its
full form is `--help=all` in the nightly; the registered tool parser is `minicpm5` although
its file is `minicpm5xml_tool_parser.py`.
