# vllm-gguf-plugin vs llama.cpp / SGLang — state and contribution options (2026-12-04)

**Why this record exists.** User, 2026-12-04: « Ca vaudrait le coup pour bonne mesure de voir
l'état de https://github.com/vllm-project/vllm-gguf-plugin et comparer avec d'autres moteurs
comme ... sglang et ... llama.cpp / Si le support gguf peut être amélioré en s'inspirant de ces
2 alternatives, je serais pour faire travailler un sous-agent Opus à produire une PR (vérifier
les issues et PRs d'abord) ». The duplicate check below is the condition attached to that
mandate; it is done and recorded here **before** any PR.

Method: a read-only reconnaissance agent (source-level reads of the three codebases, REST
only, no instruction inside any body was followed), then **my own REST verification** of every
duplicate state quoted below, on 2026-12-04 ~10:0xZ. Marker **[V]** = read in source by the
recon; **[R]** = from an issue/PR body; **[C]** = checked by me over REST on the date above.

---

## 1. What the plugin is, in 2026-12

~11.8 kLOC Python + 6.1 kLOC CUDA/C++; one CUDA extension (`csrc/gguf/`), Triton per-type
kernels, a weights-adapter registry, and a `vllm.general_plugins` entry point.

Kernel coverage by quant type **[V]** (`quantization/utils.py:46-75`):

| quant | MMVQ (per-row) | MMQ (tile) | above the threshold |
|---|---|---|---|
| Q4_0/1, Q5_0/1, Q8_0, Q2_K..Q6_K (incl. Q4_K_M / Q5_K_M) | yes | yes, 4x32 tile | MMQ |
| IQ4_XS, IQ3_S, IQ2_**, IQ1_**, IQ4_NL | yes | **no** | whole weight -> fp16 -> `x@W.T` |
| Q1_0, Q2_0, MXFP4, NVFP4 | no | no | `NotImplementedError` |

The dispatch threshold is a token count, not a measured crossover (`linear.py:35-58`). The MMQ
kernel is the **2023 llama.cpp b2899** one: one 4x32 tile per type, `__dp4a`, **zero `mma.sync`
in all of `csrc/`**. So an i-quant layer re-materialises its whole weight in fp16 at every batch
above 6-16 tokens, and Q4_K_M runs a dp4a GEMM.

MoE path **[V]** (`fused_moe.py:56-110`): both tensors MMQ **and** >64 tokens -> tiles; both
MMVQ -> per-row kernel; **else** a per-token/per-expert Python loop. One i-quant tensor demotes
the whole layer (upstream #135, self-closed).

Health and pinning **[V][C]**:
- `pushed_at` 2026-11-11T13:59:26Z — **no merge since 2026-11-11**. Last 45 days: 15 PRs opened,
  3 merged, all by the member `Isotr0py` ~0.2 d after opening; median merge latency over 43
  merged PRs: **0.52 d**.
- `dependencies = ["vllm"]` — **unpinned**. On vLLM >= 0.32.0 the package **cannot be
  imported**: `weights_adapter/qwen3_5.py:14-15` imports `vllm.transformers_utils.configs.
  qwen3_5{,_moe}`, removed by vllm#60623 (**#148** open since 2026-10-21, +6/-2, 0 comments
  **[C]**). Our prod is v0.34.0 => **unusable on our stack today**.
- **CI is lint only** (`pre-commit.yml`, ubuntu, no CUDA build, no pytest, no GPU). No test runs
  on any PR — our own measured evidence is the only proof a reviewer gets.

## 2. llama.cpp — what "the same kernel, 2023" costs

**[V]** `ggml/src/ggml-cuda/mmq.cu` + `mmq.cuh` use **int8 tensor cores**
(`mma.sync.aligned.m16n8k32...s8.s8.s32`), a Turing `m8n8k16` fallback, `mmq-few.cu`,
`mmid.cu`, and **per-architecture tile tables** (`mmq-config-{ampere,blackwell,cdna,...}.cuh`).
`ggml_cuda_mmq_get_config` picks the Ampere table for any arch >= Volta => **Ada (SM 8.9) is
covered**: 383 lines of per-type, per-batch tiles (J in 8..128), 256 threads, stream-k.
`ggml_cuda_should_use_mmq` admits **Q1_0, Q2_0, every i-matrix type, MXFP4, NVFP4** — MMQ at
every batch size on Turing+.

MoE **[V]**: `ggml_cuda_mul_mat_id` chooses the kernel per node and builds the expert tile spec
**on device** (`mmid.cuh`), so routing never reaches the host; when a node takes the sync
fallback llama.cpp **disables CUDA graphs for that graph** (`ggml-cuda.cu:3112-3120`,
`[TAG_MUL_MAT_ID_CUDA_GRAPHS]`) — upstream treats MoE graph-safety as a design constraint.

Not transferable: partial offload, mmap loading, KV quantisation (vLLM has a paged KV cache and
its own loader). What ports is the kernel set and the selection policy — the shape of PR #141.

## 3. SGLang — it does have GGUF, and it has fixed what the plugin has not

**[V]** `srt/layers/quantization/gguf.py` (1046 L), `srt/model_loader/gguf_native*` and kernels
in **both** an AOT and a JIT tree. It descends from the same vLLM code — same `mmvq_safe` 8/16
and 2/6 thresholds, same "HACK: chunked prefill" comment.

What it does better, in code:
1. `moe_vec.cuh:22-31` — **the guard this plugin lacks**: `if (expert < 0) { dst[...] = 0; return; }`.
2. `gguf.py:330-340` `topk_ids.clamp_min(0)`; `:296-298` masks padding blocks; `:260-272` masks
   inactive routes; a Triton op zeroing negative-id routes and fusing the route-weight multiply.
3. TP: **#52756 merged 2026-12-03** **[C]** ("not XPU-specific; affects every device that runs
   GGUF MoE with TP > 1") — down-proj sharded on dim 0 instead of the input axis; **#55032 open
   (2026-12-03, + a CPU-only 5 s test)** **[C]** adds block-alignment errors.
4. AOT **and** JIT kernel trees: kernels rebuilt against a newer llama.cpp without a wheel.

**The llm-d page teaches nothing about GGUF [V]**: serving topology only (RadixAttention,
HiCache, PD disaggregation, dp/ep sizing), no quantization, no CUDA graphs, no TP.

## 4. Shortlist and verdicts

**S1 — bound the expert id in the per-row MoE kernel (`moe_vec.cuh`), zeros for padded rows.**
Gap **[V]**: `moe_vec.cuh:16-28` dereferences `topk_ids[blockIdx.z]` unchecked; vLLM writes
`-1` for skipped routes, so the read lands one expert-stack before the tensor; the tile path
guards (`moe.cuh:32`), the per-row path does not. Consequence: it blocks **CUDA-graph capture**
of any MoE GGUF (upstream #163, NVIDIA and AMD, vLLM 0.34.0), i.e. it forces `--enforce-eager`
— which costs 3-4x on this host (our own measurement, `CLAUDE.md`). Duplicate check **[C]**:
**#163 open since 2026-11-29, 0 comments, no fix**; #130 closed unmerged 2026-11-19 with 0
comments by its own author (a Python remap of -1 to expert 0, not a kernel bound); #133 closed
2026-09-13 as a dup of #130 by its author; #125 (grid.z ceiling) and #146 (tile-path `>` vs
`>=`) are **other** guards; #141 names "graph-compatible MoE" as a plan item but ships the
upstream-kernel bridge and is dormant since 2026-10-06. **=> genuinely uncovered.**
**Verdict: one small PR is worth it** (~15 kernel lines + one test), with SGLang's guard as the
reference and llama.cpp's `[TAG_MUL_MAT_ID_CUDA_GRAPHS]` as the precedent.

**S2 — block-aligned TP sharding for layout-less packed row-parallel weights.**
Gap **[V]**: `params.py:238-265` narrows packed bytes by `logical//tp` and validates the block
boundary only when a `GGUFLinearLayout` is registered; an odd block count splits mid-block
(garbage from layer 0 at TP>1 — #156). **#159 is an open PR for it**, and its single comment
(mercant1982, 2026-12-01T16:05Z **[C]**; no formal review exists) shows the new guard is
**unreachable** for `layout=None` because the two metadata attributes are only set with a
layout, and gives the fix + a gist of failing CPU tests. **Verdict: do not open a PR** — a
competing implementation of a live PR; the missing action is on #159 itself, and only with our
own measurement.

**S3 — replace the legacy dp4a MMQ / the i-quant cliff with tensor-core kernels.**
The big one (an independent L4 bench of the existing PR: prefill 213 -> 2 440 tok/s). **Covered
by open #141** (+7337/-324, 40 files, **0 reviews**, dormant) + issue #142; **#162** overlaps on
dense dequant. **Verdict: nothing to open.**

**S4 — per-tensor MoE dispatch.** Covered by #135 (self-closed unmerged) and superseded by
#141's C++ selector. **Verdict: no.**

**S5 — hard-coded 256-expert cap at `moe.cuh:32`.** Silent zeros for experts >= 256 on the tile
path; Qwen4 (256 experts) just fits, a 384-expert model would not. No measured victim.
**Verdict: observation only, not a PR.**

## 5. What is done with this

**Draft PR upstream: [vllm-project/vllm-gguf-plugin#168](https://github.com/vllm-project/vllm-gguf-plugin/pull/168)** (opened 2026-12-04T10:00:53Z, 1 commit `34bf8c1`, 2 files, +117/−0: 7 kernel lines in `moe_vec.cuh` + 110 lines of tests in `tests/test_kernels.py`). It contains **only** S1 — the #148 import guard was applied locally to run the tests at all on vLLM 0.34.0 and is excluded from the PR (verified: the tested tree differs from the pushed head by exactly that one file, +6/−2). Prepared by the user-requested Opus sub-agent, executed on GPU 2 only (`pci_bus=0x72`).

**Verification, done by the lane itself (producer is never its own verifier):**
- diff read line by line over REST: kernel guard matches SGLang's reference form (`expert < 0` → thread 0 writes zero, return), tests are deterministic (seeded) and internally consistent (408 op-level + 136 end-to-end = 544; the 32 cases that pass *without* the fix are exactly the 128-token tile-path cases);
- the producer's red/green logs corroborate: without the fix **512 failed / 32 passed** (deterministic non-zero skipped rows; `CUDA_ERROR_ILLEGAL_ADDRESS` in a standalone repro, eager and under CUDA-graph capture), with it **544 passed** (272 s);
- the "valid ids unchanged" claim re-proven independently: the two equivalence artifacts have **identical sha256** (`9e0346aa49c2a50c`) over 408 cases;
- the green run **re-executed by the lane in a fresh container** on the pushed-head tree: 544 passed, rc=0, 363 s, peak 0.094 GiB, `pci_bus=0x72`.

**Two honesty corrections applied by the lane.** The agent's PR body claimed the human submitter "has reviewed every changed line" — false at that moment; the body now carries a banner and a closing paragraph stating the account owner's line-by-line review is **pending** and that the PR will not be marked ready before it (edited 10:05:46Z). The commit carries `Signed-off-by: jsboige` (the plugin enforces DCO; it passed) — a certification made in the user's name, submitted to the user as closed-form question Q88 in the local registry: review and say go / close the PR / ask for changes. The repo itself has neither AGENTS.md nor CONTRIBUTING.md (404 on both), and DCO was the only check that ran.

The fork `jsboige/vllm-gguf-plugin` carries `main` + `fix/moe-vec-negative-expert-id`; evidence and worktrees stay in `D:/vllm/.tmp/gguf/` (logs `work/logs/`, runner `work/run_pytest.py`, repro `work/repro_fault.py`, equivalence `work/equiv_*.py` + JSON artifacts).

## 6. Wake-up criteria (no polling)

| What | How to see it | Then |
|---|---|---|
| #148 merges | REST `pulls/148` -> `merged` | the plugin becomes importable on 0.32+; a reviewer can run our test |
| #141 merges | REST `pulls/141` | re-measure the i-quant cliff on 2x4090 (the L4 numbers are not ours) |
| #163 gets a fix PR | timeline of #163 | drop S1, review theirs instead |
| #159 merges or is reworked | REST `pulls/159` | our TP=2 shape stops mattering, or a comment from us becomes useful |
| A nightly/release carries Qwen4 + GGUF support | `recipes.vllm.ai` / plugin #167 | the day-0 4-bit path for Qwen4 on our cards |
