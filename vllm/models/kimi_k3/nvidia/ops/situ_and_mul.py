# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vectorized SiTU-and-mul for the Kimi K3 shared experts.

Bitwise equal to `torch.ops._C.situ_and_mul` (csrc/activation_kernels.cu) for
every input, subnormals and NaNs included: the per-element code is that
kernel's, compiled the same way (nvcc without fast math: precise `tanhf`,
IEEE division, no flush-to-zero) and rounded with the same `c10::BFloat16`
conversion. Only the work layout differs: the CUDA op runs one block per row
with scalar 2-byte accesses (~10x off its memory floor at prefill sizes); this
kernel gives each thread 8 consecutive columns with 16-byte loads and stores.

Used only by the Kimi K3 `sm107_specialized` prefill backend
(`KimiVecSituAndMul`, which also takes prefill-sized inputs to the MUFU-light
form of ops/mxfp8_act.py); the stock `_C` op is untouched.

Built on first use per source hash (torch JIT extension, cached under
`VLLM_CACHE_ROOT/k3_situ`).
"""

import hashlib
import os
import threading

import torch
from torch import nn

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/BFloat16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

// Verbatim from csrc/activation_kernels.cu (situ_tanh / situ_activation).
__device__ __forceinline__ float situ_tanh(float x) { return tanhf(x); }

__device__ __forceinline__ float situ_activation(float g, float u, float beta,
                                                 float linear_beta,
                                                 bool clamp_up, float inv_beta,
                                                 float inv_linear_beta) {
  const float gate_out =
      (0.5f * beta) * situ_tanh(g * inv_beta) * (1.0f + situ_tanh(g * 0.5f));
  const float up_out =
      clamp_up ? linear_beta * situ_tanh(u * inv_linear_beta) : u;
  return gate_out * up_out;
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
  return (float)c10::BFloat16(b, c10::BFloat16::from_bits());
}

// 8 columns per thread: one 16-byte load of gate, one of up, one store.
__global__ void situ_and_mul_vec8_kernel(uint16_t* __restrict__ out,
                                         const uint16_t* __restrict__ input,
                                         const int64_t rows, const int d,
                                         const int64_t in_stride,
                                         const int64_t out_stride,
                                         const float beta,
                                         const float linear_beta) {
  const bool clamp_up = linear_beta > 0.0f;
  const float inv_beta = 1.0f / beta;
  const float inv_linear_beta = clamp_up ? 1.0f / linear_beta : 0.0f;
  const int vecs_per_row = d / 8;
  const int64_t total = rows * vecs_per_row;
  for (int64_t v = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; v < total;
       v += (int64_t)gridDim.x * blockDim.x) {
    const int64_t row = v / vecs_per_row;
    const int col = (int)(v - row * vecs_per_row) * 8;
    const uint16_t* gp = input + row * in_stride + col;
    const uint4 graw = __ldg(reinterpret_cast<const uint4*>(gp));
    const uint4 uraw = __ldg(reinterpret_cast<const uint4*>(gp + d));
    const uint16_t* g16 = reinterpret_cast<const uint16_t*>(&graw);
    const uint16_t* u16 = reinterpret_cast<const uint16_t*>(&uraw);
    uint4 oraw;
    uint16_t* o16 = reinterpret_cast<uint16_t*>(&oraw);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float r = situ_activation(bf16_bits_to_float(g16[i]),
                                      bf16_bits_to_float(u16[i]), beta,
                                      linear_beta, clamp_up, inv_beta,
                                      inv_linear_beta);
      o16[i] = c10::BFloat16(r).x;
    }
    *reinterpret_cast<uint4*>(out + row * out_stride + col) = oraw;
  }
}

}  // namespace

void situ_and_mul_vec8(torch::Tensor& out, const torch::Tensor& input,
                       double beta, double linear_beta) {
  TORCH_CHECK(input.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(input.dim() == 2 && out.dim() == 2 &&
              input.stride(1) == 1 && out.stride(1) == 1);
  const int64_t rows = input.size(0);
  const int d = (int)(input.size(1) / 2);
  TORCH_CHECK(d % 8 == 0 && input.stride(0) % 8 == 0 && out.stride(0) % 8 == 0);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0);
  if (rows == 0) return;
  const int threads = 256;
  const int64_t total = rows * (d / 8);
  const int64_t max_blocks = 4096;
  const int blocks =
      (int)std::min<int64_t>((total + threads - 1) / threads, max_blocks);
  situ_and_mul_vec8_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<uint16_t*>(out.data_ptr()),
      reinterpret_cast<const uint16_t*>(input.data_ptr()), rows, d,
      input.stride(0), out.stride(0), (float)beta, (float)linear_beta);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_CPP_SRC = (
    "void situ_and_mul_vec8(torch::Tensor& out, const torch::Tensor& input, "
    "double beta, double linear_beta);"
)

_lock = threading.Lock()
_mod = None


def _module():
    global _mod
    if _mod is not None:
        return _mod
    with _lock:
        if _mod is None:
            from torch.utils.cpp_extension import load_inline

            import vllm.envs as envs

            h = hashlib.sha256((_CUDA_SRC + _CPP_SRC).encode())
            h.update(f"{torch.__version__} {torch.version.cuda}".encode())
            tag = h.hexdigest()[:16]
            build = os.path.join(envs.VLLM_CACHE_ROOT, "k3_situ", tag)
            os.makedirs(build, exist_ok=True)
            # No --use_fast_math: precise tanhf, IEEE division, subnormals kept,
            # as csrc/activation_kernels.cu is built.
            _mod = load_inline(
                name=f"k3_situ_{tag}",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=["situ_and_mul_vec8"],
                extra_cuda_cflags=["-O3"],
                build_directory=build,
                verbose=False,
            )
    return _mod


def situ_and_mul(
    x: torch.Tensor, beta: float, linear_beta: float | None
) -> torch.Tensor:
    """`x`: [..., 2 * d] BF16 (last dim contiguous) -> [..., d]."""
    d = x.shape[-1] // 2
    x2 = x.reshape(-1, x.shape[-1])
    out = torch.empty(x.shape[:-1] + (d,), dtype=x.dtype, device=x.device)
    if x2.shape[0] == 0:
        return out
    _module().situ_and_mul_vec8(
        out.view(-1, d),
        x2,
        float(beta),
        -1.0 if linear_beta is None else float(linear_beta),
    )
    return out


def warmup() -> None:
    """Build / load the extension before serving (first use compiles it)."""
    _module()


class KimiVecSituAndMul(nn.Module):
    """`SituAndMul` with the large inputs on the vectorized kernel above
    (bitwise equal to the CUDA op for every input), for every SiTU MLP of a
    deployment that selects the `sm107_specialized` prefill backend.

    For small inputs (up to 2048 rows of the TP8 shared expert's 768 columns,
    the CUDA-graph range) the CUDA op's one-block-per-row layout keeps more
    threads busy and wins (128-token steps: +7 us per call with the vectorized
    kernel), so they run the stock `SituAndMul` module itself, through its own
    dispatch; larger ones (hybrid-SP steps' ~2k rows x 6144 columns of the
    replicated shared expert: 34.3 -> 24.7 us) take the vectorized kernel.
    Where the custom op dispatches to `forward_native` instead, the large
    inputs keep the CUDA op's bits (the same FP32 math, one BF16 rounding).

    Prefill chunks (from `_FAST_MIN_ROWS` rows; the dense layer is 16K x 33792
    at F16K) use the routed experts' MUFU-light SiTU form
    (`mxfp8_act.situ_and_mul_fast_bf16`), as the shared experts' MXFP8 SiTU does
    at prefill (`mxfp8_act.SITU_FAST_MIN_ROWS`): the precise-tanhf kernel is
    FMA-issue bound at ~5x its HBM floor there, and the fast form stays within
    one BF16 ulp of it (not bitwise)."""

    _VEC_MIN_OUT_ELEMS = 2048 * 768 + 1
    _FAST_MIN_ROWS = 4096

    def __init__(self, beta: float, linear_beta: float | None):
        super().__init__()
        from vllm.model_executor.layers.activation import SituAndMul
        from vllm.models.kimi_k3.nvidia.ops import mxfp8_act

        self.beta = float(beta)
        self.linear_beta = None if linear_beta is None else float(linear_beta)
        self.small = SituAndMul(beta=self.beta, linear_beta=self.linear_beta)
        # Build / load the JIT extensions at model init, not mid-step.
        warmup()
        mxfp8_act.warmup()

    @staticmethod
    def covers(x: torch.Tensor) -> bool:
        """Shape policy and capability of the vectorized kernel."""
        if x.numel() // 2 < KimiVecSituAndMul._VEC_MIN_OUT_ELEMS:
            return False
        d = x.shape[-1] // 2
        x2 = x.reshape(-1, x.shape[-1])
        return (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x2.stride(1) == 1
            and d % 8 == 0
            and x2.stride(0) % 8 == 0
            and x2.data_ptr() % 16 == 0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.covers(x):
            return self.small(x)
        if x.numel() // x.shape[-1] >= self._FAST_MIN_ROWS:
            from vllm.models.kimi_k3.nvidia.ops import mxfp8_act

            if mxfp8_act.situ_fast_bf16_supported(x.shape[-1] // 2):
                return mxfp8_act.situ_and_mul_fast_bf16(x, self.beta, self.linear_beta)
        return situ_and_mul(x, self.beta, self.linear_beta)
