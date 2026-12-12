# Octave KV on NVIDIA GPUs (CUDA_OCTAVE)

`CUDA_OCTAVE` runs the Octave KV cache formats of
[ROCm Octave](rocm_octave.md) (`octave_k3v4`, `octave_k3v3`,
`octave_k3v3_compact`) on NVIDIA GPUs. The packed slot format, rotation signs
and the PyTorch reference (`vllm/v1/attention/ops/rocm_octave.py`) are shared
with ROCm; only the kernels and the two kernel calls in the backend differ.

## Kernels and data flow

The kernels are in `csrc/attention/octave_cuda/` and build into their own
extension, `vllm._octave_C` (libtorch stable ABI), through
`cmake/octave_cuda.cmake`. CMake builds it when the target list contains one
of `8.0`, `8.6`, `8.9`, `9.0` (the tensor-core tier needs `mma.sync
m16n8k16`), without FMA contraction so the store follows the reference op by
op.

| Step | Op | File |
| --- | --- | --- |
| Cache write | `octave_cache_store`: one warp per slot, rotate + quantize + pack | `store.cu` |
| Decode / MTP verify (dense models) | `octave_decode`: split-KV on the tensor cores; up to 8 consecutive query tokens of a request share each K/V load | `decode_mma.cu` |
| Sparse attention (Qwen4Exp QSA) | `octave_decode_sparse`: maps the indexer's selected blocks and the causal tail to physical slots inside the kernel; prefill-sized launches take a tile of two query tokens over the union of their selections | `decode_mma.cu` |
| Split merge, inverse V rotation, QSA output gate | `reduce_kernel` | `decode.cu` |
| Codebooks (`__byte_perm` tables) and byte layout | — | `format.cuh`, `warp.cuh` |

The backend (`vllm/v1/attention/backends/cuda_octave_attn.py`) subclasses the
ROCm backend and reuses its metadata builder and KV spec sizing. Dense
prefill runs the decode kernel over the stored chunk (correct, not tuned);
Qwen4Exp's QSA owner (`vllm/models/qwen4_exp/nvidia/qsa.py`) uses the sparse
kernel for decode, verify and prefill.

## Architecture contract

As on ROCm there is no fallback: `CUDA_OCTAVE` is offered only for the
`octave_*` dtypes on the capabilities in
`vllm/v1/attention/ops/cuda_octave.py::SUPPORTED_CAPABILITIES` (sm_86, sm_89:
the GPUs the tests and an end-to-end run passed on), with head size 256 and 64
rotary dims. sm_80 and sm_90 are compiled but not enabled until they pass
`tests/kernels/attention/test_cuda_octave.py`.

## Results

One RTX 3090 (sm_86, 280 W limit), Qwen4-35B-A3B int4 (AutoRound),
`octave_k3v3_compact`, no speculative decoding, `--max-model-len 32768`,
`--max-num-seqs 2`; flags of the model card plus issue #71952
(`indexer_kv_dtype bf16`, SSM state bf16). Four server starts in the order
A B B A, A = the same kernels as an out-of-tree extension, B = this series.

| | out-of-tree (A) | this series (B) |
| --- | --- | --- |
| KV pool (tokens) | 279,361 / 278,805 | 278,250 / 278,250 |
| decode, code / prose (tok/s, single request) | 144.5 / 143.9 | 144.4 / 143.9 |
| prefill 8K / 30K (input tok/s) | 3,612 / 3,734 | 3,671 / 3,755 |
| GSM8K, first 250 questions, greedy (2 runs) | 479 / 500 | 474 / 500 |

The ops of both builds are bit-identical on the same inputs (192 cases of
store, dense decode and sparse decode, on sm_86 and sm_89). Pool and GSM8K
differences are within the run-to-run spread of one build (exact McNemar
p ≥ 0.09 for every pair of runs).

Capacity and quality per format (RTX 3090, same model, measured with the
same kernels out of tree on an earlier main, `16d57e9e`; GSM8K on 1319
questions, NLL over PG-19 books; needle-in-a-haystack retrieved 15 of 16 keys
at 429k tokens with `octave_k3v3_compact`):

| KV cache | Bytes/slot | KV pool at 135K max len | GSM8K (1319, greedy) | NLL vs bf16 at 32K (nats) |
| --- | --- | --- | --- | --- |
| fp8 | 256 | 234,095 | 94.62 | +0.00032 |
| `octave_k3v4` | 248 | 428,491 | 93.71 | +0.00162 |
| `octave_k3v3` | 216 | 464,695 | 94.01 | +0.00278 |
| `octave_k3v3_compact` | 196 | 506,217 | 94.24 | +0.00443 |

bf16 reaches 93.63–94.16 on GSM8K over three restarts.

## Reproducing

```bash
TORCH_CUDA_ARCH_LIST="8.6;8.9" pip install -e . --no-build-isolation
pytest tests/kernels/attention/test_cuda_octave.py \
    tests/kernels/attention/test_cuda_octave_qsa.py \
    tests/v1/attention/test_cuda_octave_backend.py
vllm serve <Qwen4-35B-A3B checkpoint> --kv-cache-dtype octave_k3v3_compact \
    --attention-config.indexer_kv_dtype bf16 --mamba-ssm-cache-dtype bfloat16
```
