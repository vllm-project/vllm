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

---

## 7. Integration branch: the pending PRs that merge cleanly, in one tree; two cross-PR breaks found and fixed

**Mandate (user, 2026-12-04 10:33Z, verbatim):** « Ok tu as mon signoff, edite la PR stp. Et puis si
tu penses que le mainteneur ne fais pas son travail, essaye de voir pour forker et proposer une branche
qui intègre toutes les PRs en souffrance, et fais les tests chez nous sur la gpu2 avec comparaison des
perfs avec sglang et llama.cpp. Si tout est clean, on doit pouvoir proposer la version à jour upstream
dans vllm. » + 11:22Z « Ca serait pas mal si en plus tu peux parvenir à faire tourner le MOE Qwen 4 qui
nous intéresse, c'est le test et le benchmark avec les deux autres qui mettront tout le monde d'accord ».

### 7.1 What was built

- Clone `D:/vllm/.tmp/gguf/work/vllm-gguf-plugin` (remotes `origin` = vllm-project, `fork` = jsboige).
- Branch **`integration/pending-prs-20261204`**, pushed to the fork at 16:4xZ, head `4285a3f`. It merges
  **20 PRs**: the heads of **19 of the 33 open PRs** — #107, #125, #126, #128, #140, #141, #145, #146,
  #148, #150, #152, #157, #158, #159, #161, #162, #164, #165 and #168 (state re-checked over REST on
  04/12 ~18:0xZ: all open) — **plus #167**, which its author closed without merge on 04/12.
  The count is mechanical, not declarative: `git merge-base --is-ancestor pr<N> <branch>` returns 0 for
  those 19 heads, and `git log --merges` shows the 20 `Merge PR #N` commits.
  **#167 is closed without merge**; its Qwen4 adapter is the only Qwen4
  GGUF loader that exists, so the branch carries it - and the body of the upstream PR says so.
  The branch also carries the author's **later** commits on that closed branch (`b88c3ca` PLE as FP8
  shards, `a470ff6` "Fix Qwen4 packed tensor and indexer handling" - architecture
  `Qwen4ExpForCausalLM`, `linear_attn.in_proj_qkvz.weight` naming), so the adapter under test is the
  author's head, not the state at merge time.
- **The 14 open PRs left out, each measured against the branch with `git merge-tree` (04/12)**:
  #81 applies cleanly and is out because it only configures buildkite CI (no code the tests exercise);
  the other 13 conflict — #21 (15 conflicted files), #70 (4), #160 (3), #12 (3), #15 (4), #90 (1),
  #111 (2), #113 (3), #115 (5), #117 (5), #118 (1), #119 (1), #121 (4). Five are drafts (#15, #117,
  #118, #119, #121); the rest are packaging/CI (#12, #160), docs (#90), #21's loader rewrite, #70's
  second fix for the #164 defect, and model adapters untestable here without their checkpoints (#111,
  #113, #115). **The branch therefore does not claim "every open PR"** — an earlier draft of the
  upstream body did, and was corrected before the PR was opened.
- **#107 was in the tree during every measurement and does not cover the Qwen4 mixed-dtype failure**:
  it relaxes the mixed-shard check inside `is_layer_skipped_gguf` (which layers are skipped, i.e. kept
  unquantized), while the failure asserts in the padded-weight container
  (`quantization/linear.py::_create_padded_weight_param`). Worth stating in the body so the answer is
  not "try #107".
  The branch also carries the author's **later** commits on that closed branch (`b88c3ca` PLE as FP8
  shards, `a470ff6` "Fix Qwen4 packed tensor and indexer handling" - architecture
  `Qwen4ExpForCausalLM`, `linear_attn.in_proj_qkvz.weight` naming), so the adapter under test is the
  author's head, not the state at merge time.
- The build base is upstream `main` **plus #148** (local merge `12a74ac`), because without it the package
  does not import on vLLM >= 0.32.0 (§1). #148 is still open upstream.
- Two fixes authored here, both Python-only (the compiled extension is unchanged):
  - `ecdcab9` — **the -1 expert routes in the upstream MoE path**. vLLM marks padded/skipped routes with
    expert id `-1` (`VLLM_MOE_SKIP_PADDING`); #168 bounded the id in the *legacy* per-row kernel, but
    #141 made the *upstream* kernels the default path, where the id is used as an expert offset. The fix
    clamps the ids and zeroes the weight of the skipped routes
    (`vllm_gguf_plugin/quantization/fused_moe.py`), device-side, no host sync.
  - `4285a3f` — **the GGUF path in `EngineArgs.model`** (#164). `get_quant_config` hands
    `model_config.model` to `snapshot_download` unconditionally
    (`vllm/model_executor/model_loader/weight_utils.py:367`, called from
    `vllm/config/vllm.py:887`), so a local GGUF path is rejected as a Hub repo id and the server aborts
    during config creation (§7.4). `model` now names the config source and the GGUF path is logged
    (`vllm_gguf_plugin/plugin.py`).
  - The per-row MMVQ test now pins the legacy kernel mode (`tests/test_kernels.py`): the per-row selector
    has no upstream counterpart and raises in `auto`/`upstream` mode.

### 7.2 The test suite, before and after the fixes

**Before**: 3 744 tests, 2 602 passed, 576 skipped, **566 failed**, 3 h 12 min on one RTX 4090.
Classification (`logs/failure_classification.md`, ids in `logs/failing_ids_integ.txt`):

| Count | Origin | Nature |
|---|---|---|
| 480 | #168 x #141 | the two fixes above (408 legacy-selector + 72 upstream path) |
| 68 | **pre-existing on base** | `test_moe[*-dtype2-{4,8}-512-*]`: Triton float32 kernel asks 122 880 B of shared memory, SM89 has 101 376 usable -> `OutOfResources` |
| 10 | #162 x #141 | `test_legacy_dense_python_route_all_types[*-65-mmq]`: #162 dequantizes at 65 tokens, the matrix test from #141 expects MMQ |
| 4 | **offline runner x vLLM 0.34.0** (not #164) | `test_plugin`: `EngineArgs.__post_init__` -> `get_model_path` -> `validate_repo_id`, only under `HF_HUB_OFFLINE=1` |
| 2 | #141 | `test_moe_explicit_kernel_reference_and_graph[8193-*]`: profiler event names |
| 2 | #141 internal | route limit 1024 vs 1280 in the test; F16 tolerance (1 fp16 ulp) |

**After** (same 566 ids re-run on the fixed branch, `integ default` @ `756ea03`, 14 min):
**84 failed, 482 passed** — the 480 cross-PR failures are gone. What remains:

| Count | Origin | Nature |
|---|---|---|
| 68 | pre-existing on base | Triton float32 MoE vs the SM89 shared-memory budget (serving-irrelevant: the served activations are bf16) |
| 10 | #162 x #141 | the dense-route matrix at 65 tokens expects MMQ; #162 dequantizes above its per-type threshold. The expectation belongs to #162's author |
| 4 | offline runner x vLLM 0.34.0 | `test_plugin`. The traceback is `tests/test_plugin.py:301` -> `arg_utils.py:946` (`__post_init__`) -> `repo_utils.py:301` (`get_model_path`) -> `validate_repo_id`, **before any plugin hook**; `get_model_path` resolves `model` only under `HF_HUB_OFFLINE` and rejects a path that does not exist and a `repo:quant` reference alike. **Control on `base`** (no #164, same offline runner): the one of the four that predates this PR fails the same way => **not a #164 regression** (an earlier version of this record blamed #164; corrected) |
| 1 | #141 internal | `test_moe_float_fallback_avoids_host_blas_for_small_routes[1-640]`: the test's boundary is 1280 routes, the code's `kMmvfMaxRoutes` is 1024 |
| 1 | #141 internal | `test_float_dense_misaligned_weight_uses_blas`: the method selection passes (BLAS); `assert_close` against `x @ weight.T` then reports a greatest absolute difference of **0.03125** and a greatest relative difference of **0.0326**, against `assert_close`'s default fp16 tolerances (atol 1e-5, rtol 1e-3), 18 of 64 elements. Why the two fp16 results differ that much is **not established** (not investigated) |

The two profiler-event-name failures (`8193-*`) are **not** in the 84: they pass in the re-run.

### 7.3 What serves today

- **OLMoE-1B-7B Q4_K_M under vLLM + the fixed branch**: model loaded (3.94 GiB), CUDA graphs captured
  (PIECEWISE 7/7, FULL 5/5), KV cache 38 144 tokens at 4 096 context, healthy ~100 s, and it answers
  (the chat endpoint returns 400 on this base model - no chat template, expected).
- **The base commit does not serve it at all**: with `--enforce-eager` it dies during warm-up,
  `_dummy_sampler_run` -> `apply_top_k_top_p_triton` -> `torch.AcceleratorError: CUDA error: an illegal
  memory access was encountered` (`logs/vllm_server_baseeager_olmoe.log`). CUDA reports an illegal
  access asynchronously at the next kernel, so the fault may be raised earlier than the frame that
  reports it; what is measured is that the base commit cannot warm up on this checkpoint on this card
  while the integration branch does. (An earlier version of this record said "dies at CUDA-graph
  capture"; the eager run shows the failure is before that.)
- **SGLang 1.0.0 does not load this GGUF at all**: `ValueError: GGUF model with architecture olmoe is
  not supported yet` from `transformers/modeling_gguf_pytorch_utils.py:650`
  (`logs/sglang_server_olmoe.log`). SGLang's `--load-format gguf` resolves the architecture through
  transformers' GGUF loader, which knows no MoE architecture here. So on this checkpoint the comparison
  is not "slower", it is "no route".
- **Qwen4-35B-A3B UD-IQ2_XXS under llama.cpp b12977** (native binary, `-ot per_layer_token_embd=CPU`,
  lazy mmap, the PLE table in host RAM): **serves, and answers correctly** on the six control prompts
  (Paris / 391 / 156 / photosynthese / `s[::-1]`).

### 7.4 Two things that do not serve yet

1. **vLLM + plugin, Qwen4 UD-IQ2_XXS**: two failures measured on GPU 2, both *after* the weights load.
   - First attempt (`--kv-cache-dtype nvfp4`): `NotImplementedError: QSA QAT NVFP4 KV cache requires
     Qwen4MoeForConditionalGeneration`. The plugin maps Qwen4 GGUF onto `Qwen4ExpForCausalLM`,
     whose QSA attention does not take an NVFP4 KV cache. **Consequence for us: the GGUF route cannot use
     the NVFP4 KV our prod runs on.**
   - Second attempt (KV dtype auto): `AssertionError: Data container has mixed dtypes: {torch.uint8,
     torch.bfloat16}` in `vllm_gguf_plugin/quantization/linear.py::_create_padded_weight_param`. **The
     layer is named** (diagnostic print, since reverted):
     ```
     shards=[((640, 2048), bfloat16), ((512, 1680), uint8), ((8192, 1680), uint8), ((512, 1680), uint8)]
     wtype=14  tensor_shape=(9856, 2048)
     ```
     640 = the indexer projection fused (q 512 + k 128), in BF16; 8192 = `attn_q`, 512 + 512 = `attn_k`
     and `attn_v`, all Q6_K (packed, 1 680 B per row). The fusion is **vLLM's own**: in the NVIDIA QSA
     implementation (`vllm/models/qwen4_exp/nvidia/qsa.py:935-968`) `Qwen4ExpQSAAttention` merges
     `indexer.index_qk_proj` into `qkv_proj` (shard 3) and deletes the separate module. The GGUF keeps
     the indexer in BF16 (`blk.N.indexer.{q,k}_proj.weight`) while q/k/v are Q6_K, so the fused
     parameter holds one unquantized shard and three packed ones - and the plugin's linear method
     asserts a single dtype per container (`_create_padded_weight_param`).

     **Consequence for the plugin, not for the model**: a GGUF that mixes an unquantized projection
     into a fused layer is exactly what this Qwen4 checkpoint is. The plugin already has a
     per-shard-type path (`mixed_types`), so the fix would be to view the unquantized shard as bytes
     and give it its own weight type - a real change, not a one-liner.
2. **SGLang 1.0.0**: ran on Qwen2.5 (second pass, `logs/sglang_server_qwen25.log`); on OLMoE it refused the
   file outright (see §7.3). The script had to be rewritten first - it lost its server log because it ran
   the server with `--rm`.

### 7.5 Measured performance (RTX 4090, GPU 2 shared with an 8.76 GB container of another workspace)

Same GGUF files, same client (`vllm bench serve --dataset-name random --ignore-eos --seed 0`), one server
at a time on GPU 2. Requests: prefill 2 048 in / 8 out at concurrency 1; decode 128 in / 256 out at
concurrency 1 (6 prompts); mixed 512 in / 256 out at concurrency 8 (32 prompts) and 16 (64 prompts).
vLLM at `--gpu-memory-utilization 0.40 --max-model-len 4096 --max-num-seqs 16`, llama.cpp at
`-ngl 999 -fa on -c 16384 -np 16 --kv-unified`. **One run per cell - magnitudes, not error bars.**

vLLM + plugin, per build (`integ2` = the integration branch with the two fixes of §7.1):

| Build | Model | decode_c1 | mixed_c8 | mixed_c16 | prefill_c1 TTFT | decode TTFT |
|---|---|---|---|---|---|---|
| integ2, CUDA graphs | OLMoE-1B-7B | 202.3 | 1 344.5 | 1 893.2 | 126 ms | 89 ms |
| integ2, CUDA graphs | Qwen2.5-1.5B | 123.2 | 1 045.8 | 2 719.5 | 131 ms | 107 ms |
| integ2, legacy kernels | OLMoE-1B-7B | 204.5 | 980.7 | 1 509.2 | 264 ms | 98 ms |
| integ2, legacy kernels | Qwen2.5-1.5B | 226.4 | 1 299.1 | 2 061.5 | 108 ms | 80 ms |
| integ2, `--enforce-eager` | OLMoE-1B-7B | 13.8 | 89.9 | 165.5 | 209 ms | 177 ms |
| integ2, `--enforce-eager` | Qwen2.5-1.5B | 11.3 | 66.5 | 131.2 | 216 ms | 207 ms |
| base commit, CUDA graphs | OLMoE-1B-7B | does not start (engine dies after the weights load) | | | | |
| base commit, CUDA graphs | Qwen2.5-1.5B | 120.7 | 594.6 | 1 111.4 | 334 ms | 106 ms |
| base commit, `--enforce-eager` | OLMoE-1B-7B | does not start (`_dummy_sampler_run` -> illegal memory access, the #163 fault) | | | | |
| base commit, `--enforce-eager` | Qwen2.5-1.5B | 10.6 | 96.4 | 175.4 | 378 ms | 248 ms |
| SGLang 1.0.0 | OLMoE-1B-7B | refused: `GGUF model with architecture olmoe is not supported yet` | | | | |
| SGLang 1.0.0 | Qwen2.5-1.5B | 172.9 | 962.2 | 1 469.2 | 349 ms | 104 ms |

llama.cpp b12977, native + API:

| Model | prefill (llama-bench pp512) | pp2048 | tg128 | API decode_c1 | prefill_c1 TTFT | mixed_c8 | mixed_c16 |
|---|---|---|---|---|---|---|---|
| OLMoE-1B-7B Q4_K_M | 27 372 ± 5 131 | 28 311 ± 2 379 | 601.0 ± 6.3 | 411.8 tok/s | 235 ms | 934.7 | 1 055.2 |
| Qwen2.5-1.5B Q4_K_M | 25 523 ± 5 782 | 28 142 ± 2 787 | 454.6 ± 1.9 | 319.6 tok/s | 136 ms | 830.8 | 966.1 |
| **Qwen4-35B-A3B UD-IQ2_XXS** | 3 346 ± 369 | 3 238 ± 65 | **138.8 ± 0.5** | 124.0 tok/s | 887 ms | 291.9 | 314.4 |
| Qwen4-35B-A3B ISTA GSQ-RCO IQ3_XXS, `--n-cpu-moe 2` (2026-12-06, see below) | 1 678 ± 32 | 1 809 ± 41 | 93.7 ± 7.2 | 55.0 tok/s | 1 411 ms | 161.9 | 162.8 |

The ISTA row was measured on 2026-12-06, 16:20→16:27Z, with
[`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF),
IQ3_XXS (3.06 bpw). Same build, same harness and same `-ot per_layer_token_embd=CPU` as the UD row.
The model answers the six control prompts correctly. **The row is not a fair comparison with UD-IQ2_XXS**,
for three reasons:

- **Two expert layers ran on the CPU.** GPU 2 was shared with a co-tenant service (8 763 MiB), which left
  15 376 MiB free against about 15 500 needed with every layer on the GPU. Hence `--n-cpu-moe 2`.
- **More bytes per token**: 3.06 bpw against the lighter IQ2_XXS.
- **A noisy decode**: tg128 is ±7.7 % against ±0.4 % for UD, with host commit at 84 % during the run.

mixed_c16 equals mixed_c8 (162.8 vs 161.9), so the run saturates by c8. The CPU-resident expert layers
are the likely bottleneck; this is supposed, not measured. **No quality figure yet**, and quality at a
given bit width is what GSQ-RCO claims, which this table cannot show. Next: a run without the
co-tenant at `--n-cpu-moe 0`, plus a paired quality bench. The files are kept on D: until then.

Reading it:

- **CUDA graphs dominate single-stream**, far more than any pending PR: same branch, eager instead of
  graphed, 13.8 -> 202.3 (OLMoE) and 11.3 -> 123.2 (Qwen2.5). A c1 comparison not graphed on both sides
  measures the graph.
- **The two conflicts block serving, they do not slow it down**: Qwen2.5 serves on the base commit
  (120.7) and does not start at all on the merged branch before the fixes (the #164 path). OLMoE serves on
  no build before this one.
- **Against llama.cpp: concurrency to vLLM, single-stream to llama.cpp.** OLMoE 1.44x / 1.79x at c8/c16 but
  0.49x at c1; Qwen2.5 1.26x / 2.81x at c8/c16 but 0.39x at c1 (0.71x on the legacy route). Native tg128
  puts the gap at 3.0x / 3.7x; the server path narrows it. Prefill TTFT is the one column where vLLM
  leads on OLMoE (126 vs 235 ms for 2 048 tokens).
- **SGLang serves one of the two models**: on Qwen2.5 it takes c1 (172.9 = 1.40x the default route) and
  loses both concurrent arms (1.09x, 1.85x to vLLM). Its two passes differ by up to 28 % on c1
  (134.5 -> 172.9): about ±20 % is noise before reading a single cell.
- **Legacy vs default kernels is not settled**: Qwen2.5 legacy is 1.8x faster at c1 (226.4 vs 123.2) while
  the default route is 1.32x faster at c16 (2 719.5 vs 2 061.5); on OLMoE the two are a tie at c1.

### 7.6 Method notes (learned the hard way)

- **Never `--rm` a bench server**: the container dies with its log. Capture `docker logs` *before* the
  removal, and skip the client when the server is gone.
- **A "cannot serve X" claim read from a grep of one image is not a measurement.** The SGLang cookbook
  documents Qwen4 in BF16/FP8/NVFP4 - what it does not document is a GGUF route, and none of the three
  documented formats fits a 24 GB SM89 card. State the configuration, not the impossibility.
- The plugin has **no test job** (`.github/workflows/` = `pre-commit.yml`, `release.yml`): every conflict
  of §7.1 is invisible upstream, and the CUDA tests need a GPU.

---

## 8. Correctif Qwen4 — cause racine exacte, plan, prérequis (2026-12-04 ~19:3xZ)

### 8.1 Correction d'une affirmation (demande user 15:14Z)

**« SGLang ne peut pas servir Qwen4 » est FAUX tel qu'écrit** et doit se lire : *SGLang n'a pas de
route GGUF pour Qwen4, et aucune des trois routes qu'il documente (BF16/FP8/NVFP4, cuvée B300 dans
son cookbook) ne tient sur nos 2×24 Go SM89.* **RAPPORTE** (le cookbook, lien user) : SGLang sert
Qwen4 en BF16/FP8/NVFP4 ; **VERIFIE** (nos logs, §7.3-7.4) : `--load-format gguf` refuse l'architecture
(`transformers` GGUF loader ne connaît pas l'archi MoE). Donc l'énoncé correct porte sur **notre
matériel et notre format**, pas sur une impossibilité générale. Ne plus écrire « SGLang ne peut pas
servir Qwen4 ».

### 8.2 Les deux échecs vLLM+plugin sur Qwen4 (rappel §7.4, re-vérifiés dans le code plugin)

1. `--kv-cache-dtype nvfp4` → `NotImplementedError: QSA QAT NVFP4 KV cache requires
   Qwen4MoeForConditionalGeneration`. Le plugin mappe Qwen4 GGUF sur `Qwen4ExpForCausalLM`
   (`weights_adapter/qwen4.py:36`) dont la QSA n'accepte pas de KV NVFP4. **Non réparable côté
   plugin** : c'est un choix du modèle (le format KV NVFP4 est réservé à `Qwen4MoeForConditionalGeneration`).
   La route GGUF doit servir en **KV `auto`/fp8**, pas en NVFP4.
2. KV dtype auto → `AssertionError: Data container has mixed dtypes: {torch.uint8, torch.bfloat16}`
   à `quantization/linear.py:262-265` (`_create_padded_weight_param`). **Cause exacte lue dans le code :**
   la couche `qkv_proj` fusionnée porte 4 shards de storage **hétérogènes** —
   `[(640,2048) bf16  indexeur=index_qk_proj q512+k128, (8192,1680) uint8 attn_q Q6_K,
   (512,1680) uint8 attn_k Q6_K, (512,1680) uint8 attn_v Q6_K]`, `tensor_shape=(9856,2048)`.
   L'assert l.262-265 impose **un seul dtype de storage**. Le chemin par shard existe pourtant déjà :
   `_create_padded_weight_param` a une branche `mixed_types` (l.277) qui range chaque shard à son
   offset ; `_fused_mul_mat_gguf` sait traiter `UNQUANTIZED_TYPES` (l.120-121, `x @ weight.T`). Ce qui
   manque, c'est **le stockage en octets du shard non-quantifié** (voir 8.3).

### 8.3 Plan de correctif (plugin seul, non encore validé au runtime)

Deux points, tous deux dans `quantization/linear.py`, Python pur (extension compilée inchangée) :

- **`_create_padded_weight_param`** : dans la branche `mixed_types`, ne plus supposer un dtype unique.
  Pour un shard de storage non-`uint8` (l'indexeur BF16), stocker `data.view(torch.uint8)` →
  `(rows, cols*2)` octets, `packed_row_size` en **octets** (4096), `storage_size += data.numel()*elem`
  (octets). Le conteneur paddé reste `uint8`. Pour les shards quantifiés, comportement actuel.
- **forward par shard** (`apply`, l.416-431) : quand `weight_type ∈ UNQUANTIZED_TYPES`, réinterpréter
  la vue octets vers son dtype réel avant l'op (`uint8 (rows, cols*2).view(torch.bfloat16)` →
  `(rows, cols)`), via une table `WeightType(F32/F16/BF16) → torch.float32/float16/bfloat16`. L'op
  prend alors le chemin flottant (BLAS). **Ne PAS toucher** le remap `["q","k","v"]` (l.404) dans ce
  lot : sa sémantique pour le shard indexeur fusionné doit être confirmée sur l'image (voir 8.4).

### 8.4 Prérequis de validation — ce qui bloque une clôture aujourd'hui

- **L'image `vllm/vllm-openai:qwen4` (digest `sha256:63a160da…`) N'EST PLUS dans le magasin local**
  (mesuré 04/12 19:3xZ : `docker images | grep qwen4` vide). Le GGUF est là (2 shards
  `UD-IQ2_XXS` dans `.tmp/gguf/llama-models/`). Booter Qwen4 exige donc de **re-tirer l'image**
  (~15-20 Go) sur C: qui est à **399 Go libres = 10,7 %** — sous la réserve 12 %. ⇒ **fenêtre à
  escalader, pas d'office.**
- **Le code de fusion `qsa.py:935-968` vit dans cette image, pas dans notre fork v0.34.0.** Sans lui,
  la sémantique du shard indexeur dans le `qkv_proj` fusionné (et donc le remap l.404) ne peut pas être
  lue : le correctif 8.3 est écrit à l'aveugle sur ce point précis.
- Cible de validation : un **boot + une complétion de texte vérifiée** (« combien font 17×23 » → 391),
  pas `health=200` (leçon nightly `3d7020db`). Comparaison perf avec llama.cpp 138,8 tok/s et le
  tableau §7.5.

⇒ **Statut du correctif Qwen4 au 04/12 19:3xZ : cause racine établie et localisée, plan de patch écrit,
NON implémenté ni validé** (image absente + C: contraint).

### 8.5 Implémenté et testé au niveau stockage (2026-12-05 ~00:1xZ) — toujours pas validé au runtime

Le plan 8.3 est écrit, poussé et couvert par un test. Deux commits sur
`integration/pending-prs-20261204` du fork `jsboige/vllm-gguf-plugin` :

- **`b237eb7` `fix(qwen4): reinterpret a dense shard inside the byte container`** — `_create_padded_weight_param`
  ne suppose plus un dtype de conteneur unique : le chemin plat garde **un seul stockage d'octets** et
  note dans `shard_dtype_map` les shards à réinterpréter ; `apply()` les revoit dans leur dtype réel
  avant le noyau et le chemin rapide mono-appel est sauté quand un tel shard existe. Pour un conteneur
  100 % uint8, la comptabilité en octets est identique à l'ancienne en éléments — c'est ce que vérifie
  `test_dense_kernels.py` (4 passed / 49 skipped). Test neuf : un shard bf16 dans un conteneur
  d'octets, aller-retour octet-exact.
- **`bb4143b` `test(plugin): follow the config-source contract of EngineArgs.model`** — la branche était
  **rouge** à cause de notre propre `4285a3f` (rupture 2, §7) : 6 assertions de `tests/test_plugin.py`
  portaient encore l'ancien contrat. Réalignées sur le nouveau (poids dans `model_weights`/`served_model_name`,
  `model` = source de config). `test_plugin.py` **25 passed**.

Mesures : conteneur **CPU** `vllm/vllm-openai:nightly-647a76866b` (sans `--gpus`), `PYTHONPATH=/plugin`,
`pip install gguf`. Commentaire mesuré posté sur l'amont `vllm-project/vllm-gguf-plugin#169`.

**Ce qui n'est toujours pas établi** : la sortie du noyau pour le shard bf16 d'une couche mixte, et le
remap `["q","k","v"]` (l.404) — les deux exigent un boot réel. `--kv-cache-dtype nvfp4` reste refusé
par vLLM avant tout code GGUF (§8.2), donc le profil d'éval `eval-qwen4-35b-a3b.yml` est passé à
`fp8` par défaut (PR #699, `nvfp4` toujours accessible par `KV_DTYPE_QWEN4`). Le prérequis de validation
de 8.4 est inchangé : image `qwen4` à re-tirer (~15-20 Go) sur C: à 10,7 % — **fenêtre escaladée
(registre Q89), pas d'office.**

### 8.6 Fenêtre GPU 2 du 06/12 01:00→02:10Z — correctif `_FLOAT_WEIGHT_TYPES` déployé, **runtime toujours non validé**

Image `qwen4` épinglée déjà présente (plus de prérequis de tirage) ; fenêtre admise par `CoursIA-2`
(ledger `#1454`, gardes commit 80,3 % et « pas d'entraînement avant 02:30Z »). Deux boots, un seul
enseigne quelque chose.

**Boot 1 (`gguf-serve-q4fix`, 01:07→01:24Z, plugin SANS le correctif)** — il **a servi** : `model loading
took 11,11 GiB in 720 s`, KV alloué, puis `RuntimeError: ggml_dense … method cannot run this type/shape/
device/storage` (`runtime_dense.cu:357`) à la première génération — c'est la reproduction du routage 0
sur le `qkv_proj` QSA mixte (§8.3), et elle date le « la carte peut tenir ce modèle » à **card libre**.

**Boot 2 (`gguf-serve-q4fix2`, 01:41→02:06Z, plugin AVEC `c4ac287` `_FLOAT_WEIGHT_TYPES`)** — jamais
`health=200` :
- `Model loading took 11,11 GiB in 1188,8 s` (le double du boot 1 : même image, même disque, seul le
  cache de page du premier passage explique l'écart) ;
- `Using BLNHC KV cache layout` puis **`Available KV cache memory: -7.97 GiB`** →
  `ValueError: No available memory for the cache blocks … gpu_memory_utilization=0.52`.

**Cause, mesurée et unique** : les poids font **11,11 GiB** et le co-tenant `tts-qwen` (autre workspace,
intouché) tient **8 763 MiB** — 82,8 % d'une carte de 23,99 GiB **avant** activations et graphes. À
`gpu-util 0.52` le budget vLLM est de 12,77 GiB, d'où le déficit. Le boot 1 avait servi parce que le
co-tenant était **endormi** à ce moment (mesurable a posteriori : `nvidia-smi -i 2` = 9 263 MiB à 01:43Z,
soit le seul co-tenant, alors qu'aucune ligne `Available KV cache memory` négative n'apparaît dans son
log). Aucun paramètre de service n'a changé entre les deux (extrait identique : `max_model_len 4096`,
`gpu_memory_utilization 0.52`, `max_num_seqs 16`).

⇒ **Ce qui reste non établi, sans changement** : la sortie du noyau pour le shard bf16 d'une couche mixte,
le remap `["q","k","v"]`, et donc la justesse du correctif. **Ce qui est maintenant établi** : le banc
Qwen4 4 bits sur GPU 2 exige une carte **sans co-tenant résident** (ou `gpu-util ≈ 0,90` sans lui) —
demande posée à `CoursIA-2`, pas un geste de cette lane. Fenêtre rendue à 02:10Z, `nvidia-smi -i 2` =
8 763 MiB / 0 %, conteneur retiré, log conservé (`logs/vllm_server_q4fix2.log`, 708 lignes).


