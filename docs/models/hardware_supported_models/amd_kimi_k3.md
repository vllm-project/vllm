# Kimi-K3.1 AMD kernel routes

Kimi-K3.1-Pro can use the optional `amd_kernels` package on MI355X (`gfx950`).
The integration targets TP8/DCP8 and DSpark speculative decoding. Routes are
enabled by default when the package is installed; unsupported calls use the
existing kernels. Without the package the existing paths remain available.

This DI port follows
[vLLM #69172](https://github.com/vllm-project/vllm/pull/69172), at
`020490af6db9132a229233d9742058a57354c980`. Its reference package is
[Inferact/amd-kernels](https://github.com/Inferact/amd-kernels) at
`b22dee33c1629ac51802f002cf5abaf1b7a9b4bf`. Install that implementation or a
compatible revision providing its shape-independent `*_common` APIs. Installing
an older package with the same name does not establish API compatibility.
The package is not added to the default Docker image by this port.

## Configuration

Disable every route with:

```bash
--kernel-config '{"amd_kernels": {"enabled": false}}'
```

Disable selected routes with:

```bash
--kernel-config '{"amd_kernels": {"disabled_routes": ["moe", "kda"]}}'
```

`VLLM_KIMI_AKR=0` also disables all routes. A comma-separated value such as
`VLLM_KIMI_AKR=attention,indexer` restricts the enabled routes; `1` or an unset
variable follows the kernel config. `indexer` requires `attention`, and
`sampling` requires `draft`. Package availability and these environment switches
are part of the compilation-cache key. Restart the worker after changing them.

| Route | Operations |
| --- | --- |
| `attention` | DSA prologue, query projection/gather, sparse MLA, LSE/V-up combine |
| `indexer` | Decode scores/top-k and prefill scores/top-k |
| `kda` | Speculative verification and chunked prefill |
| `moe` | Router, routed experts, latent all-reduce/norm/projection |
| `gemm` | Latent projection/quantization and vocabulary projection |
| `norm` | AttnRes/all-reduce/RMSNorm |
| `collectives` | Top-k gather/merge and vocabulary embedding exchange |
| `draft` | Context projection, dense MLP, attention and context KV writes |
| `sampling` | Top-p and fused Markov sampling |
| `overlap` | Shared-expert work on the auxiliary stream |

The `VLLM_KIMI_AKR_<NAME>` sub-switches can disable individual kernels with `0`.
For example, `KDA_DECODE`, `KDA_PREFILL`, `QGATHER`, `SCORE_TOPK`, `EXPERTS`,
`CTXPROJ`, and `MARKOV` control the corresponding operations above. See
`akr_switch.py`, `akr_dsa.py`, and `akr_nonlayer.py` for the full dispatch tables.
`K1` and `K2` default off and require `decode_backend=latency_specialized`.
They select the specialized c4 kernels, not speculative K1/K2 or the general
AKR integration. Ordinary high-throughput serving does not need either switch.
`FINALNORM` and `SHARDED` also default off; `SHARDED` additionally requires
`--enable-batch-sharded-sampling`. `SKINNY_GEMM` has no implementation in this
revision. KDA prefill accepts `VLLM_KIMI_AKR_KDA_PREFILL_IMPL=auto|mega|staged`;
short mixed decode/prefill steps remain on the existing path.

For released DSpark with FP8 draft KV, select
`"attention_backend": "KIMI_K3_FLYDSL_SWA_GQA"` inside `--speculative-config`.
This selects draft attention independently of K1/K2; it does not select the
main model's attention backend.

## DI compatibility

- With RecoverSSM, the `kda` route automatically selects compact verification
  and gated RMSNorm on supported spec-only batches. `VLLM_KIMI_AKR=0` or
  disabling the `kda` route selects native verification. The existing
  `KDA_DECODE` sub-switch controls the snapshot-based decode kernel.
  The compact-record entry is available in amd-kernels revision
  `e267aaac3a7417c0c57ff73c2fb2f9f265cb78c2`. Older packages, unsupported
  layouts and mixed batches use the existing verification path. Sampling
  commits accepted tokens through the existing RecoverSSM commit on both paths.
- Replicated DCP queries retain their existing projection and local-head view;
  the sharded AKR query-gather route is disabled for that layout.
- Expert-parallel MoE and AttnRes retain their existing paths; the imported
  kernels assume TP expert shards and TP-partial outputs.
- Explicit `k31_moe_front_pair` keeps precedence over the AKR MoE chain.
- Existing fused indexer preparation, bounded Q/KV RMSNorm, and prefill page-table
  bucketing remain available when an AKR call falls back.
- The DSA layers share a local-scores buffer even with AKR disabled. This is a
  separate memory change from the optional kernel routes.

Weight reload, RL weight synchronization, and sleep level 2 are not supported
with these routes enabled: several paths repack or release weights after load.
Disable the routes for those workflows. A fallback log means that operation used
the existing implementation; it is not evidence of a kernel speedup.

## Reference recipe and validation

[InferenceX #5196](https://github.com/SemiAnalysisAI/InferenceX/pull/5196) uses
the upstream branch with image `vllm/vllm-openai-rocm:kimi-k31-020490a`, digest
`sha256:f2cef9ee13f652b8281bcb0687759c6e8f5035d24ee46f2a2dffb3cf3c0b9b14`.
It disables AKR at c1/DCP1, enables K1/K2 at c4, and selects
`KIMI_K3_FLYDSL_SWA_GQA` for the released draft at c16–c48, keeping FP8 draft KV.
Its ROCr graph-memory fix and AITER FP4 page-stride patch are image dependencies,
not changes supplied by this vLLM PR.

The upstream numerical and performance reports apply to that branch and runtime.
They do not validate this DI combination. Before deployment, run the imported
kernel/route tests with the matching package, check actual route engagement and
fallbacks, then compare model accuracy and the intended workload against the
same DI build with `VLLM_KIMI_AKR=0`. Include RecoverSSM and replicated-Q cases
when those features are enabled. Multi-rank scripts under `tests/models/kimi_k3/akr`
and `tests/kimi_dsams/run_dsa_akr.py` require separate 8-GPU execution; skipped
tests without the package do not count as GPU validation.

## ROCm memory headroom

With `VLLM_ROCM_MEM_HEADROOM_GIB` enabled, automatic KV sizing limits the
process's growth budget to the smaller of the GMU quota and initial free memory
minus the requested headroom. The initial snapshot is taken after communication
and BLAS initialization; profiling measures subsequent consumption relative to
that snapshot. GMU is an upper bound, so the physical headroom constraint can
reduce the automatically selected KV capacity without an explicit KV override.

An explicit KV budget retains manual control. The final allocator cap rejects
startup if live torch allocations already exceed its allowance. Initialization
profiling skips attention, so a high-GMU recipe also needs validation of its
history-dependent attention workspaces and ragged long-context batches.

Kimi amd_kernels prefill variants are warmed before persistent KV allocation and
graph capture: their compilation inputs can exceed the serving batch size.
Runtime compilation monitoring starts after the remaining startup work.

## MegaMoE main and large-input capacity

For `--moe-backend aiter_mega_moe`, `VLLM_ROCM_K31_MEGA_MOE_MTPR`
retains the full per-rank input capacity. Set
`VLLM_ROCM_K31_MEGA_MOE_MAIN_MTPR` to a smaller power of two to size the
main-path workspace independently, while retaining the full capacity for
the large-input path. Zero keeps the existing shared capacity.

For example, TP8 with `max-num-batched-tokens=18432` requires 2304 rows per
rank: a full capacity of 4096 can be paired with a main capacity of 1024.
This requires an AITER build supporting `large_m_max_tok_per_rank` and an
eligible large-M path. Main capacity must cover graph captures and calls
below the large-input threshold. Unsupported combinations fail rather than
passing an oversized batch to the main workspace. This configuration does
not change expert placement or numerical precision; measure memory and
performance on the actual workload before adopting it.
## DSpark auxiliary projection memory

On ROCm, DSpark processes auxiliary hidden-state concatenation and projection
in chunks of at most 4096 tokens. This bounds the temporary concatenation for
long prefill batches; it does not shrink the KV pool or change projection dtype.
The existing FULL-graph prefix staging retains its fixed addresses. Other
DFlash users retain the unchunked path unless they opt into chunking.

Smaller projection GEMMs can have different rounding and launch overhead.
Validate model accuracy and prefill performance for the deployed shapes;
short decode batches remain a single projection call.
