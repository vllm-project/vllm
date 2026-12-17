# MiniCPM5-15B-A2.5B XPU monokernel

The MiniCPM5 MoE monokernel is available on supported Intel Battlemage devices
with 32 Xe cores at TP1 or TP2. Xe2-enabled `vllm-xpu-kernels` builds
include the extension by default once they contain
[vllm-xpu-kernels #717](https://github.com/vllm-project/vllm-xpu-kernels/pull/717).
Install a wheel containing that change and pass `--monokernel` to enable the
extension at runtime. A compatible wheel is required until the version pinned
by vLLM includes the extension. The vLLM pin will be bumped after that release. Set
`MINICPM5_MONO_KERNELS_ENABLED=OFF` to omit the extension when building from
source.

The BF16 standard-decode tuning targets 1–8 live requests per step, with
one query token per request. The row limit includes graph padding.

## Launch

Set `MODEL_DIR` to a local MiniCPM5 checkpoint directory. Use online per-tensor
FP8 quantization with BF16 activations and a matching KV-cache dtype.

```bash
vllm serve "$MODEL_DIR" --monokernel --tensor-parallel-size 2 \
  --dtype bfloat16 --quantization fp8_per_tensor \
  --max-num-seqs 8 --no-enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
```

Use `--tensor-parallel-size 1` for one device or `--enforce-eager` for eager
execution. Weight reload, weight transfer, and sleep mode are unsupported while
the monokernel is active.

XPU decode graphs require `CCL_SYCL_ALLREDUCE_ARC=0` (the oneCCL default).
The ARC all-reduce can reuse capture-time flags and read stale IPC payloads
during replay. See the [oneCCL ARC replay analysis](https://github.com/sgl-project/sglang/pull/49165#issuecomment-7306998400).

## DSpark decode

Set `DSPARK_DIR` to a local DSpark draft checkpoint compatible with the target
model. The K7 configuration uses BF16 and seven speculative tokens.

```bash
vllm serve "$MODEL_DIR" --monokernel --tensor-parallel-size 2 \
  --dtype bfloat16 --quantization fp8_per_tensor \
  --max-num-seqs 2 --no-enable-prefix-caching \
  --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --speculative-config '{"method":"dspark","model":"'"$DSPARK_DIR"'","num_speculative_tokens":7}'
```

Use standard DSpark by omitting `--monokernel`.

K7 target verification uses mono for one live request. Larger verify
batches use the standard path.
