# Qwen3-1.7B MonoKernel on gfx1151

Qwen3 MonoKernel fuses token embedding, 28 transformer layers, and the final
RMSNorm in one cooperative decode launch. Each layer includes QKV and output
projections, Q/K normalization and RoPE, paged KV writes, grouped-query
attention with a split-context reduction, and the gated MLP. The singleton
sampling path projects the full vocabulary and uses the regular vLLM sampler.

Use Model Runner V2 with BF16 weights and KV, 16-token pages, and tensor,
pipeline and data parallel sizes of one. The native kernel shares the selected
ROCM_RDNA_ATTN cache with stock prefill and fallback. Decode reads contiguous
value vectors across the head dimension and reduces their token partials in
shared memory. Explicit ROCM_ATTN is also
supported for its planar cache. Use `--monokernel` to enable BF16 decode.
Disable prefix caching and extensible KV cache. Async scheduling requires
single-request graph decode.

* Eager uses `--enforce-eager`.
* Decode-only graphs use `--max-num-seqs 1` and
  `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}'`.
* Combined mode uses
  `--compilation-config '{"mode":3,"cudagraph_mode":"FULL_AND_PIECEWISE","decode_cudagraph_capture_request_sizes":[1]}'`.

The specialized path owns one decode row. Prefill, mixed batches, wider decode
batches, requests with an original prompt shorter than 33 tokens, and steps
above 4,352 context tokens use stock vLLM. Combined mode can use stock
piecewise graphs for eligible fallback batches.

On the BF16 path, eligible Q/K/V, gate, up, and down weight tiles use lossless
12-bit storage. Each dot product reconstructs the original BF16 values before
FP32 accumulation. Outlier tiles and the attention output projection read
the original checkpoint weights. A supported tied vocabulary head uses the
same format for singleton samples. These packed copies reserve roughly
2.24 GiB in addition to the checkpoint, reducing the memory available to KV
under a fixed memory budget.

`--additional-config '{"qwen3_monokernel_weight_dtype":"int8"}'` explicitly
enables INT8 decoder projection packing. It adds approximately 1.315 GiB of
weight codes and scales to the original BF16 checkpoint, which can reduce KV
capacity under a fixed memory budget. Prefill and fallback use the original BF16
weights. INT8 projection quantization can change model outputs.
