# MiniMax M3 specialized decode

M3.1-Flash's all-sparse attention layout uses the separate `amd/mono`
whole-layer path via `--monokernel`. Both paths accept UMBP's
canonical KV blocks. Whole-layer decode needs
`--disable-hybrid-kv-cache-manager` to share attention/indexer block IDs;
the specialized path below keeps the hybrid manager enabled.

`--monokernel` on MI355X/gfx950 and on MI300X/gfx942 (see below) runs each
sparse layer (3-59) as vLLM's input norm and attention followed by one
persistent FlyDSL launch for the rest of the layer (`mono/ffn.py`): the
attention TP all-reduce and residual add, the Gemma post-attention norm, the
FP32 router and top-4, the shared and routed experts, and the MoE TP
all-reduce.

`--monokernel` uses this path when the deployment doesn't fit the whole-layer
mono decode in `../mono`, which needs MXFP8 attention projections.

Milestone one is deliberately narrow:

- TP4 on dedicated, unpartitioned GPUs (one CTA per CU: MI355X's 256 CUs,
  256 of MI300X's 304);
- plain decode of 1-16 rows, eager or replayed from a FULL CUDA graph (graph
  padding rows are inert); PIECEWISE steps, larger and mixed steps run the
  stock layers;
- BF16 expert activations against the `AITER_MXFP4_MXFP4` post-load weights
  (AITER `(16, 16)` weight shuffle, `e8m0_shuffle` scales), matching what
  native AITER computes at decode.

`runtime/` owns refusals, planning, health and shutdown; `mono/` owns the
kernel and its host launcher. Unsupported static deployments are refused with
all known reasons.

KV connectors are accepted only when they restore whole blocks produced by
the same KV cache layout (`only_restores_canonical_kv`). `UMBPStoreConnector`
supports this contract in embedded and standalone modes. Keep async loading
and the hybrid KV cache manager enabled so both the FP8 attention KV and
sparse-indexer K caches can be restored. Other connectors remain refused.

## MI300X (gfx942)

The same launch runs on four MI300X. What differs from MI355X:

- gfx942 has no FP4 conversion instruction. `mono/a16w4.py` converts through
  FNUZ FP8 bytes instead; the products are the same bf16 values for E8M0
  scale codes 1 through 247 (`test_ops.py` checks every code against the
  same reference on the architecture it runs on). Experts with a scale code
  outside that range are refused at startup.
- vLLM's gfx942 MoE kernel keeps the experts in another layout and does not
  run a fused shared expert. The launch therefore reads its own copy of each
  fused layer's experts, in the layout gfx950 serves from, made when the
  weights load (`runtime/weights.py`): 52 GiB more model memory per GPU
  (109 GiB instead of 58 GiB with `amd/MiniMax-M3-MXFP4`), taken from the KV
  cache budget (77 GiB instead of 129 GiB at the default utilization). A -0
  weight is +0 in the copy, which changes no product. The copy is made from
  the checkpoint's tensors: `reload_weights` with weights that are already
  in vLLM's kernel format (`is_checkpoint_format=False`) raises.
- Required settings, each refused with its reason otherwise:
  `VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS` unset or 0 (the separate shared
  expert), `--moe-backend aiter` (the W4A16 Triton experts), and
  `--quantization-config.linear.activation null`, which runs the shared
  expert on BF16 activations as the launch does (vLLM's default there
  emulates MXFP4 activations). `VLLM_ROCM_SHUFFLE_KV_CACHE_LAYOUT` is not
  needed. `VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD=1` is recommended: it speeds
  up the stock steps and changes no result.
- Refused: the other gfx942 GPUs (MI325X, MI308X, MI300A), a partitioned
  MI300X (fewer than 304 CUs), and speculative decoding (EAGLE3 verify steps
  are not validated on MI300X yet).
- On MI300X and on MI355X alike the flag is refused when FlyDSL's target is
  not the GPU's (an `ARCH` environment variable naming gfx942 on gfx950, or
  the reverse): the kernels choose the FP4 conversion by the target, the
  weights follow the GPU.

```bash
VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1 VLLM_USE_BREAKABLE_CUDAGRAPH=0 \
VLLM_MXFP4_EMULATION_DEQUANT_AT_LOAD=1 \
vllm serve amd/MiniMax-M3-MXFP4 --trust-remote-code --language-model-only \
  --tensor-parallel-size 4 --block-size 128 --attention-backend TRITON_ATTN \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --moe-backend aiter --quantization-config '{"linear":{"activation":null}}' \
  --monokernel
```

## Fail-stop

In-kernel waits are bounded (10 s) and a timeout, a host abort or a failed
epoch reset sets a sticky error word on every rank. The step's last launch
does not finish on any rank until every rank has published its own failure
flag (or the bound expired). After the layer loop of every forward (mono or
stock, eager or replayed from a FULL graph), before logits and sampling, a
device-side assert (`torch._assert_async`) checks that the word is clear. If
it is set, the GPU queue traps: none of the step's later work runs (sampling,
the output copy), the worker's wait for the step's output fails with
`hipErrorLaunchFailure`, the HSA runtime aborts the worker processes and the
engine stops.

Guarantee: no token is returned from a step any of whose launches failed on
any rank, nor from any later step. There is no host synchronization per step;
the check is two small kernels a forward (inside the FULL graph when one is
replayed). The cause (rank, epoch, site) stays in the device word: the worker
reports only the GPU queue exception. `test_failstop.py` checks that the
assert traps on the installed torch build.

## Toolchain

The hand-offs (`mono/sync.py`) rely on LLVM's AMDGPU memory model
(`llvm/docs/AMDGPUMemoryModel.md`: store-available / load-visible operations
and the `amdgcn-av` metadata) as implemented by the LLVM bundled with FlyDSL
0.3.4.1: upstream llvm-project
[`e2a39f504fee`](https://github.com/llvm/llvm-project/commit/e2a39f504fee836e4def9581bed817ecc327b9dc)
(FlyDSL `thirdparty/llvm-build-info.json`; the wheel reports
`24.0.0git e2a39f504fee...`). FlyDSL comes in through AITER (`v0.1.25` in
`docker/Dockerfile.rocm_base`). Like DS V4.1, startup does not check the
FlyDSL version; `test_ops.py` checks the lowering of the linked kernel for
the GPU it runs on instead (gfx950 or gfx942; the gfx942 port was validated
with FlyDSL 0.5.5, from AITER v0.1.32).
