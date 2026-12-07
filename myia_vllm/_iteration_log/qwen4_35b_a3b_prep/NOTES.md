# Qwen4-35B-A3B — ground preparation (2026-12-04)

**Why this record exists.** User, 2026-12-04: « Qwen vient de sortir la première itération de
sa nouvelle génération. On aura sans doute un équivalent 27b de très grande qualité d'ici
peu, et il manque encore des qwants, mais tu peux commencer à préparer le terrain ? »
Mandate = prepare, **not** deploy. Nothing in this record changes prod.

Every number below is measured on this host or read from the checkpoint/vLLM sources named
inline; the two items that are not measured are labelled SUPPOSED.

---

## 1. What the checkpoint is (read from its `config.json`, 2026-12-04)

| Field | Value |
|---|---|
| `architectures` | `["Qwen4MoeForConditionalGeneration"]` |
| `model_type` | `qwen4_moe` |
| created / license | 2026-12-03T02:45Z / Apache-2.0 |
| layers / experts | 40 / 256 (8 routed + 1 shared active, 3B active of 57B total) |
| attention | 30 `linear_attention` (Gated DeltaNet) + 10 `full_attention` (Qwen Sparse Attention, 3:1); heads 16, kv heads 2, head_dim 256, partial rotary 0.25 |
| QSA indexer | budget 2048, compress ratio 4, 4 indexer heads, 1 kv head, head_dim 128 |
| hyper-connections | `hc_count 4`, `hc_lowrank 256` |
| N-gram / PLE | 20B params of static table, host-RAM by default: **20.5 GB FP8 / 41 GB BF16** |
| MTP | 1 layer, 2B |
| context | `max_position_embeddings` 1 048 576 |
| vocab | 248 320 |
| weights on the Hub | BF16 **113.65 GB**, FP8 **60.17 GB** (39.7 GPU + 20.5 host, per the recipe) |

Remote code: the repo ships `encoding_qwen4.py`, `processing_qwen4.py`, `qwen4_detector.py`,
`tokenization_qwen4.py` — hence `--trust-remote-code` in the recipe.

## 2. What vLLM supports (measured)

- **Latest release = v0.34.0 (2026-11-16)** — our prod base. Upstream `main` at
  `c7bd65a6f849` (2026-12-04T08:27Z).
- **`Qwen4ExpForConditionalGeneration`** (the architecture introduced by
  `Qwen/Qwen3.8-Flash-Next`) exists in main and **in our served image**: code search on
  main returns 17 hits, and `vllm-openai-v0340-fsadmit:v1` ships
  `vllm/models/qwen4_exp/` (model, qsa, qsa_indexer, ple_layer, ngram_embedding,
  host_staged_embedding, mega_moe, hyperconnection) + `qwen4_exp_qsa_warmup.py`.
- **The released checkpoint's architecture is not in v0.34.0, but it is landing**:
  GitHub code search returns **0** hits for `Qwen4Moe` / `qwen4_moe` on `main` because
  the code sits in an **open PR, not yet merged** — **#71659 "[Model] Add Qwen4 MoE"**
  (created 2026-12-03T18:41Z, 95 files +5437/−836, `mergeable_state=blocked`, **two
  APPROVED reviews on 2026-12-04 at 05:47Z and 06:21Z**). *(An earlier reading of this
  record concluded "only the image carries it"; the code search was accurate, the
  inference from it was not — an open PR is invisible to code search.)* Until it
  merges, the architecture is carried by the dedicated image the upstream recipe
  names: `vllm/vllm-openai:qwen4` (Docker Hub tag pushed 2026-12-04T02:02:47Z, index
  digest `sha256:63a160daa7b2…`, 9.70 GB amd64). ⇒ support arrives with the **first
  release after v0.34.0**: watch the release tag, not a branch. **Probed 2026-12-04
  (§7)**: that digest's registry does carry `Qwen4MoeForConditionalGeneration`, mapped
  to `Qwen4ExpForConditionalGeneration` — the mapping our v0.34.0 image lacks.
- The upstream recipe (`recipes/models/Qwen/Qwen4-35B-A3B.yaml`, PR #71737 merged
  2026-12-04T02:14Z) also names the `qwen4` tool-call and reasoning parsers, a Rust
  frontend (`VLLM_USE_RUST_FRONTEND=1`), `--kv-cache-dtype nvfp4`,
  `--attention-config.indexer_kv_dtype fp8`, and MTP k=3.
  **Our v0.34.0 image has neither the `qwen4` parsers** (only `qwen3_engine_*` and
  `qwen3_tool_parser`) **nor the architecture.**
- Two same-day upstream PRs bound the platform question:
  - **#71748 (open)**: `indexer_kv_dtype=fp8` requires **SM89+** — on SM80/SM86 the
    Triton kernels have no `fp8e4nv` lowering and the engine dies mid-load. **Our Ada
    (SM89) is at the supported edge; Ampere is not.** Found while bringing up Qwen4Exp
    on **2x RTX 3080**, i.e. same two-card shape as ours.
  - **#71768 (open)**: the recipe adds a 24 GB **SM86** non-fit note — official FP8 is
    60.2 GB (39.7 + 20.5), the recipe's own minimum is 48 GB, **"there is no
    INT4/AWQ/GPTQ vLLM checkpoint for Qwen4-35B-A3B"**, SM86 lacks the native FP8/NVFP4
    paths, and 24 GB users are pointed to GGUF runtimes.
- **GGUF is the day-0 4-bit route upstream itself points at** (same PR #71768), and it
  needs no unreleased architecture: in `vllm-project/vllm-gguf-plugin`, **PR #167
  (open, 0 comments)** adds Qwen4-35B-A3B — Q4_K_M ≈ **22 GB** language model + ≈ **10.7
  GB** PLE table, mapped to the existing `Qwen4ExpForConditionalGeneration`
  implementation; issue **#166** is the companion report. That path fits 2x4090 where
  the 25.2 GB W4A16 + 20.5 GB host table is tight. The plugin's kernels are legacy
  llama.cpp CUDA + Triton MoE, and its PRs have been stalling since November — the
  read-only comparison against llama.cpp / SGLang is recorded in
  `_iteration_log/gguf_plugin_recon/NOTES.md` (2026-12-04, PR #689): exactly one
  genuinely uncovered defect there (the missing expert-id bound, which blocks CUDA-graph
  capture), everything else already covered by open PRs.

## 3. Feasibility on this host — measured arithmetic

- Recipe `vram_minimum_gb: 48` = GPU weights x 1.2 (N-gram excluded), and its
  `supported_hardware` list contains **no consumer card** (h100/h200/b200/gb200/b300/
  gb300/rtx_pro_6000/mi350x/mi355x/m890).
- **TP=3 is impossible**: 16 attention heads / 2 kv heads do not divide by 3. TP=2 is
  the only multi-GPU shape. Usable VRAM = 2 x 24.56 GiB cards − 2 x 2.02 GiB DXG tax
  measured on this host ≈ **45 GB**.
- ⇒ **Official FP8 (39.7 GB of weights) cannot boot here**: 45 − 39.7 leaves nothing
  for activations, cudagraphs and KV. BF16 (72.7 GB) is out by 1.6x. Not a flag problem.
- 4-bit community checkpoints **do** exist and split cleanly (tree-API sums, 2026-12-04):

| Checkpoint | sha (short) | GPU-side | Host PLE | Verdict |
|---|---|---:|---:|---|
| `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` | `ee8dacf40c` | **25.24 GB** (w4a16 23 shards) | 20.48 GB (fp8) | best shape: compressed-tensors pack-quantized W4 g32 = **the same family as Swift**, Marlin on Ada |
| `Nicolassuez/Qwen4-35B-A3B-W4A16` | `bc31e34370` | 25.24 GB (experts 18.59 + bf16 6.65) | 20.48 GB | same split, less explicit naming |
| `primitive-ai/Qwen4-35B-A3B-NVFP4-PLE-NVFP4` | `a53b4d72fe` | ≈ 26.4 GB | **11.52 GB** (nvfp4) | halves the host table; NVFP4 *weights* on SM89 SUPPOSED (Marlin lists `float4_e2m1f` and only rejects capability < 7.5, unmeasured end-to-end) |
| `ldd19/…-W4A16-RTN` | — | ≈ 25 GB | **41 GB bf16** | RTN (no calibration) + 41 GB host table ⇒ impossible here |
| `Vishva007/…-GPTQ` | — | ≈ 25 GB | 41 GB bf16 | same host-RAM wall |
| `trymirai/…-S` | — | 25.12 GB total | int4 | **not servable**: `quant_method: qwen4_s`, `format: qwen4-s-trellis-v1`, absent from main and from our image; the repo ships its own `vllm/` module |

- At TP=2 a W4A16 + FP8-PLE candidate leaves ≈ **9.9 GB/GPU** for activations + KV. QSA
  KV is stored uint8 with in-kernel byte decoding (#71748) and the 30 GDN layers carry a
  fixed state, so a few hundred thousand tokens are plausible — **a boot is the only way
  to turn that into a measured number.**
- The host table is the second wall: container `mem_limit 48g` today, already fully
  spoken for by the 32 GiB KV tier + anon. Any Qwen4 eval profile therefore **drops the
  KV tier** and needs `mem_limit >= 32g`.

## 4. Host capacity (measured 2026-12-04 09:3xZ)

- host 191.8 GB RAM, 32.5 GB free physical, **commit 75 % (289 / 383 GB)** — user threshold 90 %.
- WSL guest: 125 GB total, 88 used, **swap 19 / 32 GB**, guest disk **262 GB free** (73 % used).
- GPU 2 = CoursIA, **16.9 GB in use** at measurement time ⇒ no free card for a boot test.

## 5. Verdicts

1. **Official FP8/BF16: cannot run on this host** — measured arithmetic, not a tuning gap.
2. **4-bit community + `qwen4` image: plausible, unproven.** Gates: (a) the architecture
   lives only in an unreleased image; (b) the quant comes from a community account with
   no calibration or benchmark evidence; (c) QSA / hyper-connection / PLE-without-UVA
   kernels on SM89 under WSL2 are untested here (fallbacks exist in the Qwen4Exp code,
   e.g. `nvidia/host_staged_embedding.py` stages PLE rows from host RAM when UVA is
   unavailable — our platform class).
3. **Prod cannot move to Qwen4 today**: no release carries the architecture, and the last
   nightly tested here (`3d7020db`, 04/12 00:xxZ) served degenerate logits on Swift
   (rollback verified). A Qwen4 prod would be a leapfrog onto unreleased code.
4. **The ~27B of the generation is not announced.** The model card names Qwen4-Max as the
   family flagship and lists no smaller or dense variant. Recorded as a watch item, with
   an explicit criterion — not as a plan.

## 6. What was prepared (this commit)

- **`myia_vllm/scripts/testing/capability_bench/`** — the paired capability harness
  (MMLU-Pro / IFEval / LiveCodeBench / tool calls, OpenAI + Anthropic paths) moved out of
  scratch and made durable: scratch paths replaced by `CAPABILITY_BENCH_ROOT` /
  `CAPABILITY_BENCH_DATA`, the IFEval verifier path made repo-relative, `items/tools.jsonl`
  committed, dataset items rebuilt by `build_items.py` (seed 0) with the sha256 of the
  reference set recorded in its README, `data/`, `results/` and the dataset items
  gitignored. **Verified**: from its new location it reproduces the recorded reference
  numbers exactly — Swift 83.8 / 89.5 / 31.2 / 100 % vs Inkling 76.7 / 93.5 / 31.2 /
  81.2 %, with the same McNemar p-values (0.0201 / 0.0215 / 1.0000 / 0.0312).
- **`myia_vllm/configs/docker/profiles/eval-qwen4-35b-a3b.yml`** — EVAL-ONLY profile,
  not applied, prod untouched; `docker compose … config -q` exits 0. Pinned image
  digest + candidate revision (both env-overridable); served name `qwen4-35b-a3b` with
  **no legacy alias**; **no KV tier**; port **5023 published on `127.0.0.1` only**
  (keyless eval engine must not be reachable from the LAN); own compile-cache volume;
  **no sidecar** — the window is monitored by hand, a watchdog restart would kill a
  bench pass mid-flight. **Fail-closed guard**: the entrypoint refuses to start while a
  `/dev/shm/vllm_offload_*` region exists. Under `ipc: host` the prod tier survives
  its process, and two `ipc: host` consumers sharing `/dev/shm` is how a tier gets
  corrupted — so the purge is an explicit runbook step (step 3), never inside this
  profile. Runbook, first-boot knobs (`GPU_UTIL_QWEN4`, `MAXLEN_QWEN4`,
  `KV_DTYPE_QWEN4`, `VLLM_SPEC_CONFIG_QWEN4`) and the flags still to validate are in
  the file header.
- This record.

## 7. Image probe (pinned digest, CPU-only container)

Measured 2026-12-04 09:12-09:16Z. `docker pull` of
`vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286`
(34 989 917 465 B, created 2026-12-03T12:37:11Z) — `RepoDigests` reads back the same
digest, so the local image is the pinned one. Every probe ran
`docker run --rm --network none --entrypoint /bin/bash`, **no `--gpus`**: nothing on the
host was touched.

**1. Version and layout.** `vllm.__version__` = `0.1.dev26393+gf247de72b` — a nightly
build, not a release tag. It ships a **new per-model package tree** `vllm/models/`
(`qwen3_5`, `qwen4_exp`, `glm5next`, `inkling`, `inkling2`, `kimi_k3`, `minimax_m3`,
`deepseek_v4`, …) next to the classic `model_executor/models/`, and `models/qwen4_exp/`
carries `common/`, `nvidia/`, `amd/` subpackages.

**2. Qwen4 is registered in this image** (`model_executor/models/registry.py`) — this is
the fact the whole $Q87 window depends on:

| registry key | implementation |
|---|---|
| `Qwen4ExpForCausalLM` | `vllm.models.qwen4_exp` |
| `Qwen4ExpForConditionalGeneration` | idem |
| `Qwen4MoeForConditionalGeneration` | **maps to `Qwen4ExpForConditionalGeneration`** |
| `Qwen4ExpMTP` | idem (the MTP head exists) |

Meanwhile `model_executor/models/` holds **no `qwen4*.py` file** — the early "NONE" of the
first probe was a wrong path, not an absent architecture. The GGUF adapter of plugin #167
also targets `Qwen4ExpForConditionalGeneration`, so both 4-bit routes land on the same
class.

**3. Parsers — registered under the name `qwen4`, not `qwen4_engine`.** The *files* are
`tool_parsers/qwen4_engine_tool_parser.py` and `reasoning/qwen4_engine_reasoning_parser.py`,
but the registry keys in `tool_parsers/__init__.py:219` and `reasoning/__init__.py:171`
are `"qwen4"` (classes `Qwen4EngineToolParser` / `Qwen4ParserReasoningAdapter`). The
profile's `--tool-call-parser qwen4` / `--reasoning-parser qwen4` are therefore correct —
the file name would have led a reader to the wrong value.

**4. Flag audit of the whole profile, against the image.** `vllm serve --help` **cannot
run** here: parser construction itself calls device inference and dies
`RuntimeError: Failed to infer device type` (`vllm/config/device.py:46`) in a GPU-less
container. The audit was done on the dataclasses and the `add_argument` literals instead:

- `EngineArgs` has **272 fields**; present ones the profile needs: `attention_config`,
  `language_model_only`, `enable_extensible_kv_cache`, `prefix_match_unit`,
  `prefix_caching_hash_algo`, `speculative_config`, `enable_chunked_prefill`,
  `enable_prefix_caching`, `max_num_batched_tokens`, `max_num_seqs`, `enforce_eager`,
  `gpu_memory_utilization`, `kv_cache_dtype`.
- **Correction found (`--disable-extensible-kv-cache` does not exist).** The image declares
  the positive `enable_extensible_kv_cache`, and the kwargs builder gives **every** bool
  `argparse.BooleanOptionalAction` (`engine/arg_utils.py:383-385`). The profile now passes
  `--no-enable-extensible-kv-cache` (same intent: the v0.34 extensible cache resized
  itself after warmup, so it stays off). This would have been a hard boot failure.
- Three flags have **no literal** in the source but are still valid: they are declared on
  `FrontendArgs` (`entrypoints/common/cli_args.py:300`) and generated from the dataclass —
  `enable_prompt_tokens_details`, `enable_auto_tool_choice`, `middleware` (with
  `tool_call_parser`, `reasoning_parser`, `chat_template`, `api_key`, `host`, `port`).
  Their `--enable-*` names follow from the field names.
- `--no-enable-flashinfer-autotune` is legitimate by the same BooleanOptionalAction rule
  (`--enable-flashinfer-autotune` exists at `arg_utils.py:1859`).
- `--attention-config.indexer_kv_dtype fp8` uses the dotted-override form for a
  dataclass-typed argument. The field exists; the **dotted CLI syntax is the one thing not
  provable without a device**, so it stays the first thing to read in the boot log.
  Upstream #71748 says `indexer_kv_dtype=fp8` needs SM89+ — this host is exactly SM89, the
  edge of that bound.
- `docker compose -f … config -q` → **exit 0** after the correction.

**5. What the probe does not say.** A CPU-only container proves nothing about whether the
4-bit checkpoint loads, what KV capacity results, or whether `nvfp4` is accepted on the QSA
path. Those are window facts, and the profile keeps them as first-boot knobs
(`KV_DTYPE_QWEN4`, `GPU_UTIL_QWEN4`, `MAXLEN_QWEN4`).

## 8. Gates before any window (checklist for the next session)

- [x] image pulled **by digest** and probed: architecture in its registry, `qwen4`
      parsers present, vLLM version, quant methods available for `qwen4_moe` — **done
      2026-12-04, §7** (one flag corrected: `--no-enable-extensible-kv-cache`)
- [x] candidate revision pinned (sha above) and its README read (base, calibration set,
      tool) — a community quant is not evidence by itself — **done 2026-12-06**
- [x] bench items sha256 match the reference set; venv with `openai` + `datasets`
      — **done 2026-12-06** (`.tmp/inkling_bench`, Swift reference in `results/swift`)
- [ ] capacity gate and logit-KL gate floors re-measured **on the new engine**
      (`myia_vllm/scripts/adoption/swift_capacity_gate.py`,
      `myia_vllm/scripts/testing/logit_kl_gate.py`)
- [x] window announced on `global` with start time + expected duration **before** the
      prod container is stopped (standing rule); rollback = the prod profile, untouched
      — **done 2026-12-06 23:35Z, preflight 2026-12-07 05:32Z**
- [ ] acceptance order: boots -> decodes -> tool call OK (both paths) -> read KV ->
      capability bench -> paired compare against the Swift reference — **stopped at
      "decodes" on 2026-12-07, §14** (boots and KV measured; the first real request
      kills the engine)

## 9. Watch items (criteria, no plan)

| What | How to see it | Wake-up criterion |
|---|---|---|
| A release carrying `Qwen4MoeForConditionalGeneration` | `gh api repos/vllm-project/vllm/releases?per_page=3` | a release tag > v0.34.0 (none on 2026-12-06 20:4xZ). **On main since 2026-12-04 17:23:16Z**: #71659 merged as `937ab3837e` (read 2026-12-06; this row said "open" until then). Our fork `main` predates it (it has the `Qwen4Exp*` classes only, 197 commits behind `upstream/main`), so a fork sync brings the alias; nightly images built after the merge carry it |
| A Qwen4 ~27B (or any smaller/dense Qwen4) | `curl 'https://huggingface.co/api/models?author=Qwen&search=Qwen4'` | any new Qwen4 repo under author `Qwen` |
| An NVIDIA AWQ/W4A16 with provenance (RedHatAI, cyankiwi, unsloth) | same search, filter `compressed-tensors`/`awq`/`nvfp4` | a 4-bit checkpoint whose README states the calibration and tool |
| The `qwen4` image rebuild | `curl https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4` | digest != `sha256:63a160daa7b2…` ⇒ re-probe before any use |

## 10. Re-measurement commands (cheap, no window)

```bash
# architecture support upstream
gh api -X GET search/code -f q='qwen4_moe repo:vllm-project/vllm' --jq .total_count
gh api repos/vllm-project/vllm/releases?per_page=1 --jq '.[0].tag_name'
# checkpoint inventory (sizes split GPU vs host table)
python -I D:/vllm/.tmp/qwen4_prep/scripts/hf_inventory2.py   # scratch copy; see transcript
# image tag
curl -s https://hub.docker.com/v2/repositories/vllm/vllm-openai/tags/qwen4 | \
  python -I -c "import json,sys;d=json.load(sys.stdin);print(d['digest'],d['last_updated'])"
# inside the pinned image
docker run --rm --entrypoint sh vllm/vllm-openai@sha256:63a160daa7b2… -c \
  'P=/usr/local/lib/python3.12/dist-packages/vllm; grep -o "\"Qwen4[A-Za-z0-9_]*\"" $P/model_executor/models/registry.py | sort -u; ls $P/tool_parsers | grep -i qwen; ls $P/models'
```

## 11. Tested and rejected (so nobody repeats it)

- `trymirai/Qwen4-35B-A3B-S` — custom `qwen4_s`/trellis quant method, absent from main
  and from our image; ships its own `vllm/` code. Not a vLLM checkpoint for us.
- Official FP8 on 2x4090 (TP=2) — 39.7 GB of weights against ~45 GB usable; no KV room.
- TP=3 as a way to make FP8 fit — 16 heads / 2 kv heads not divisible by 3.
- Any checkpoint keeping the PLE table in bf16 (41 GB) — host-RAM wall on this machine
  (`ldd19`, `Vishva007`, `FlagRelease`, `primitive-ai` non-PLE variants).

## 12. LoRA adapters on Qwen4 (read 2026-12-06 20:5xZ, code-level only, not run)

Fine-tunes of the generation will keep arriving; the ones published as **LoRA adapters**
can share one served base instead of each needing its own 4-bit checkpoint and window.
First concrete case: `LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA` (repo sha
`afb3ded620`, Apache-2.0, 17.7 MiB; PEFT `r=37`, `lora_alpha=37`,
`target_modules=["lm_head"]` only, plus a GGUF copy for llama.cpp `--lora`). Its author
reports fewer Hanzi / English-word slips in non-English answers (German: 1.79 → 0.64 per
1,000 words), i.e. our old French-answer language-mixing symptom (Sampling section of the
project CLAUDE.md, history file). Reported numbers, not measured here.

What the pinned image says (CPU-only container, `sha256:63a160daa7b2…`, vLLM
`0.1.dev26393+gf247de72b`):

- `Qwen4MoeForConditionalGeneration` → `vllm.models.qwen4_exp`; the NVIDIA variant's
  `Qwen4ExpForCausalLM` declares `SupportsLoRA`, and `Qwen4ExpForConditionalGeneration`
  inherits from `Qwen3_5ForConditionalGeneration` (Qwen3-VL lineage).
- `lm_head` LoRA goes through `LogitsProcessorWithLoRA`, which refuses vocabularies
  above 258,048; Qwen4's is **248,320** (`Qwen/Qwen4-35B-A3B` config) → accepted.
- The candidate checkpoint (`Tech2wild/…@ee8dacf40c`) lists `lm_head` and
  `embed_tokens` in its compressed-tensors `ignore` → `lm_head` is plain bf16, so the
  adapter applies on an unquantized layer. The same fact makes an **offline merge**
  (`W + (alpha/r)·B·A` on one tensor) a zero-runtime-cost alternative when every request
  should get it; runtime LoRA keeps it per-request (one served name per adapter).

Test item for the Q87 window, after the acceptance order of §8 passes and never before:
one extra boot with `--enable-lora --max-lora-rank 64 --lora-modules
qwen4-mlfix=<adapter peft dir>`; check that it boots, the KV figure versus the boot
without LoRA, single-stream decode both names, and a French language-leak probe
(count CJK code points and English words over N answers, both names). Not run; if the
window is short, it is the first item dropped.

## 13. Second W4A16 candidate seen (2026-12-06 20:4xZ, config read only)

`TSUKINOKAN-STUDIO/Qwen4-35B-A3B-W4A16-AutoRound-FP8PLE` @ `784582e8f6` (created
2026-12-04 20:19Z, 97 downloads): `quant_method=auto-round` 0.17.0, int4 sym, group 128,
`packing_format=auto_round:auto_gptq`, gates and hyper-connection weights kept at 16 bit.
Unlike the Tech2wild candidate it names its tool. It would go through vLLM's
auto-round/GPTQ-Marlin path rather than compressed-tensors. Not downloaded and not
probed in the pinned image. It is the fallback if Tech2wild fails gate 2 of §8.

## 14. Window 1 (2026-12-07 05:35:35Z → 06:02:48Z): boots, then dies on its first real request

Q87, user GO relayed by po-2027:roo-extensions; announced on `global` 2026-12-06
23:35Z, confirmed by the preflight at 05:32Z. Prod (Swift, GPUs 0/1) was swapped for
`eval-qwen4-35b-a3b.yml` with the Tech2wild candidate at `ee8dacf40c`; runbook in
`.tmp/qwen4-window-runbook.md`. Prod outage **27 min 03 s** (down complete 05:35:45Z,
first in-stack `OK health=200 decode=200` at 06:02:48Z), inside the 06:20Z deadline.
Restored engine: KV 793,516, `RC=0`, 3 containers, `[shm-orphan purge]` at boot.

| Gate (§8 order) | Result |
|---|---|
| boots | **yes** — container started 05:38:08Z, `/health` 200 at 05:42:06Z (3 min 58 s), on a fresh compile-cache volume |
| KV | **1,236,560 tokens** (fp8, gpu-util 0.90, MAXLEN 131,072, TP=2, `--max-num-seqs 32`), 9.43x the window; **+55.9 %** against Swift's 793,516 |
| decodes | **no** — the first `POST /v1/chat/completions` (05:43:00Z) killed both TP workers: `EngineDeadError`, HTTP 500 |
| tool call, capability bench, paired compare | not run |

Boot figures: model loading 12.05 GiB per GPU in 51.7 s; `Available KV cache memory:
7.68 GiB` per GPU; `kv cache group sizes (2112, 2112, 2112, 2112, 4, 2112)`; VRAM
23,057 / 22,174 MiB; `--attention-config.indexer_kv_dtype fp8` accepted; no
`PROD-TIER-PRESENT`.

The failure, verbatim path (both workers, `multiproc_executor.py:1226`):
`vllm/models/qwen4_exp/nvidia/model_state.py:115 prepare_inputs` →
`ngram_embedding.py:786 stage_host_rows` → `host_staged_embedding.py:88 copy_ids_to_host`
→ `:85 dst.copy_(src)` → `torch.AcceleratorError: CUDA error: an illegal memory access
was encountered`, driver message `Returning 700 (CUDA_ERROR_ILLEGAL_ADDRESS) from
cuMemcpyDtoHAsync_v2`. The message itself warns that the error may be asynchronous, so
the faulty kernel may precede the copy. The trace is not kept in the repo.

Read in the image afterwards: `host_staged_embedding.py:54-55` sets
`self._pin_memory = device.type == "cuda" and current_platform.is_pin_memory_available()`
and builds its host buffers with that flag. **Hypothesis, not measured:** the same WSL2
pinned-memory boundary as the KV offload tier (CLAUDE.md, `VLLM_WSL2_ENABLE_PIN_MEMORY`).
Not established either way: SM89 alone, WSL2 alone, or these weights.

Consequences:

- The crash sits in the **PLE host-staging code**, which the candidate of §13 shares
  (`…-FP8PLE`): it is a fallback for the weights, **supposed** not for this crash.
- The container restarted on its own policy (05:43:46Z, `RestartCount` 0 → 1). No second
  attempt: 12 minutes elapsed between two tool calls (05:44Z → 05:57Z), not attributed,
  and the hard stop was 06:08Z.
- `health=200` proves nothing here: the engine answered for about a minute and passed
  every boot check. The first **real completion** is the gate, as CLAUDE.md already
  says of image switches.
- No LoRA test (§12): it comes after the acceptance order.
- Tooling defect found on the way, fixed in this commit: `capability_bench/run_bench.py`
  resolved the IFEval checker at `ROOT.parents[2] / "qwen3_benchmark" / …`, which with
  `CAPABILITY_BENCH_ROOT=D:/vllm/.tmp/inkling_bench` is `D:\qwen3_benchmark\…` — the
  script died at import (`FileNotFoundError`). The capability-bench gate could not have
  run as the runbook wrote it. It now resolves from the script's own location.

Next cheap reads, no window: whether `VLLM_WSL2_ENABLE_PIN_MEMORY` changes the failing
path (it only toggles `pin_memory` on the host buffers — read the file first), and
whether upstream has a report of `stage_host_rows` / `cuMemcpyDtoHAsync_v2` illegal
address on `qwen4_exp`.
