# SM90 Q8KV8 sparse MLA prefill

The seven headers in `upstream/` come from the
[SGLang SM90 sparse prefill kernel](https://github.com/sgl-project/sglang/tree/e4a40a71f84c73196e9b189fbeb01d0752733b43/python/sglang/kernels/jit/csrc/sparse_mla_q8kv8_prefill_sm90).
The vLLM adaptation bounds each query’s top-k length to the width of its
index row. It also checks the CUTLASS launch status in `config.h` and
`kernel.cuh` and reports errors through PyTorch.
See [the source manifest](upstream_sources.json) for commit and file hashes
and [third-party notices](THIRD_PARTY_LICENSES) for attribution.

Importing `vllm._q8_sparse_mla` registers `_vllm_q8_sparse.prefill` using
the stable Torch API. The binding validates tensor geometry, device and
non-overlapping outputs. It launches the 576-dimensional kernel on the
current stream with one top-k length per query.

`cmake/q8_sparse_mla.cmake` builds the extension for SM90a with CUDA 12.9
or newer. It reuses the compiler flags and CUTLASS headers from
[FlashMLA](../../../../cmake/external_projects/flashmla.cmake).
Other architectures skip the extension.

The vLLM caller exchanges BF16 Q through Shard-Q before quantization, so the
kernel receives complete 64-head queries. It prepares contiguous FP8 KV with
zero sentinel rows and maps each query's sparse indices independently. This
extension serves eligible target-prefill suffixes. Decode prefixes and MTP
verification use the existing attention backend.
