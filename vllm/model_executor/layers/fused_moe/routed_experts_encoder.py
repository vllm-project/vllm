# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Encode one MoE layer's top-k expert ids into Elias-Fano routed-experts rows.

See `vllm.distributed.aux_output_connector.routed_experts_codec` for the
format. The capture hook runs this once per MoE layer inside the forward, so
CUDA graphs record it and replay it without a launch. A thread encodes one
row: it sorts the row's ids in registers and writes the row's bytes. The kernel
is compiled with NVRTC once per worker, so it needs no build step.
"""

from __future__ import annotations

import ctypes

import torch

from vllm.distributed.aux_output_connector.routed_experts_codec import EliasFanoFormat

_KERNEL_SOURCE = r"""
typedef unsigned long long u64;

template <typename T, bool VEC>
__device__ __forceinline__ void encode_row(
    const T* __restrict__ ids, long long ids_stride_row, long long ids_stride_k,
    unsigned char* __restrict__ out, long long out_stride_row, int num_rows) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= num_rows) return;
  const T* p = ids + (long long)row * ids_stride_row;
  int v[TOPK];
  if (VEC) {
    // Contiguous int32 ids in 8-byte aligned rows.
    const int2* p2 = reinterpret_cast<const int2*>(p);
#pragma unroll
    for (int i = 0; i < TOPK / 2; ++i) {
      int2 t = __ldg(p2 + i);
      v[2 * i] = t.x;
      v[2 * i + 1] = t.y;
    }
    if (TOPK % 2) v[TOPK - 1] = (int)__ldg(p + TOPK - 1);
  } else {
#pragma unroll
    for (int i = 0; i < TOPK; ++i) v[i] = (int)p[i * ids_stride_k];
  }
  bool valid = true;
#pragma unroll
  for (int i = 0; i < TOPK; ++i) valid &= (v[i] >= 0) & (v[i] < NUM_EXPERTS);
#pragma unroll
  for (int i = 1; i < TOPK; ++i) {
#pragma unroll
    for (int j = i; j > 0; --j) {
      int a = v[j - 1], b = v[j];
      v[j - 1] = min(a, b);
      v[j] = max(a, b);
    }
  }
  // A row is NW little-endian 64-bit words; indices are compile-time after
  // unrolling, so the words stay in registers.
  constexpr int NW = (ROW_BYTES + 7) / 8;
  u64 w[NW];
#pragma unroll
  for (int k = 0; k < NW; ++k) w[k] = 0;
  if (valid) {
#pragma unroll
    for (int i = 0; i < TOPK; ++i) {
      int bit = (v[i] >> LOW_BITS) + i;
#if LOW_BITS > 0
      int start = HIGH_BITS + i * LOW_BITS;
      int r = start & 63;
      u64 low = (u64)(v[i] & ((1 << LOW_BITS) - 1));
      u64 carry = r + LOW_BITS > 64 ? low >> (64 - r) : 0ull;
#endif
#pragma unroll
      for (int k = 0; k < NW; ++k) {
        if ((bit >> 6) == k) w[k] |= 1ull << (bit & 63);
#if LOW_BITS > 0
        if ((start >> 6) == k) w[k] |= low << r;
        if ((start >> 6) + 1 == k) w[k] |= carry;
#endif
      }
    }
  }
  unsigned char* o = out + (long long)row * out_stride_row;
#if ROW_BYTES % 2 == 0
  unsigned short* o2 = reinterpret_cast<unsigned short*>(o);
#pragma unroll
  for (int j = 0; j < ROW_BYTES / 2; ++j)
    o2[j] = (unsigned short)((w[j / 4] >> (16 * (j % 4))) & 0xFFFF);
#else
#pragma unroll
  for (int j = 0; j < ROW_BYTES; ++j)
    o[j] = (unsigned char)((w[j / 8] >> (8 * (j % 8))) & 0xFF);
#endif
}

#define DEFINE_KERNEL(NAME, T, VEC)                                              \
  extern "C" __global__ void NAME(                                             \
      const T* ids, long long ids_stride_row, long long ids_stride_k,          \
      unsigned char* out, long long out_stride_row, int num_rows) {            \
    encode_row<T, VEC>(ids, ids_stride_row, ids_stride_k, out, out_stride_row, \
                       num_rows);                                              \
  }

DEFINE_KERNEL(encode_rows_i16, short, false)
DEFINE_KERNEL(encode_rows_i32, int, false)
DEFINE_KERNEL(encode_rows_i32_vec, int, true)
DEFINE_KERNEL(encode_rows_i64, long long, false)
"""

_KERNEL_NAMES = {
    (torch.int16, False): "encode_rows_i16",
    (torch.int32, False): "encode_rows_i32",
    (torch.int32, True): "encode_rows_i32_vec",
    (torch.int64, False): "encode_rows_i64",
}
_ARG_TYPES = (
    ctypes.c_void_p,
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.c_void_p,
    ctypes.c_longlong,
    ctypes.c_int,
)
# Small blocks spread a decode step's few rows over more SMs.
_BLOCK_ROWS = 32


def _checked(result):
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"Routed-experts encoder: CUDA call failed with {status}.")
    return values[0] if len(values) == 1 else values


class RoutedExpertsRowEncoder:
    """Writes Elias-Fano rows of one format, for every supported id dtype."""

    def __init__(self, fmt: EliasFanoFormat, device: torch.device) -> None:
        self.format = fmt
        self._functions: dict[tuple[torch.dtype, bool], object] = {}
        self._compile(device)

    def _compile(self, device: torch.device) -> None:
        from cuda.bindings import driver, nvrtc

        self._driver = driver
        fmt = self.format
        major, minor = torch.cuda.get_device_capability(device)
        defines = {
            "NUM_EXPERTS": fmt.num_experts,
            "TOPK": fmt.topk,
            "LOW_BITS": fmt.low_bits,
            "HIGH_BITS": fmt.high_bits,
            "ROW_BYTES": fmt.row_bytes,
        }
        options = [f"--gpu-architecture=sm_{major}{minor}".encode()] + [
            f"-D{name}={value}".encode() for name, value in defines.items()
        ]
        program = _checked(
            nvrtc.nvrtcCreateProgram(
                _KERNEL_SOURCE.encode(), b"routed_experts_encoder.cu", 0, [], []
            )
        )
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if int(status) != 0:
            log = b" " * _checked(nvrtc.nvrtcGetProgramLogSize(program))
            nvrtc.nvrtcGetProgramLog(program, log)
            raise RuntimeError(
                "Routed-experts encoder failed to compile: "
                + log.decode(errors="replace").strip("\x00 ")
            )
        cubin = b" " * _checked(nvrtc.nvrtcGetCUBINSize(program))
        _checked(nvrtc.nvrtcGetCUBIN(program, cubin))
        nvrtc.nvrtcDestroyProgram(program)
        # Load into the device's primary context, which PyTorch made current.
        torch.empty(0, device=device)
        self._module = _checked(driver.cuModuleLoadData(cubin))
        for key, name in _KERNEL_NAMES.items():
            self._functions[key] = _checked(
                driver.cuModuleGetFunction(self._module, name.encode())
            )

    def __call__(self, ids: torch.Tensor, out: torch.Tensor) -> None:
        """Write the rows of `ids` (`[rows, topk]` integers) into `out`, a
        `uint8 [rows, >= row_bytes]` view with a contiguous last dimension,
        2-byte aligned rows when `row_bytes` is even; bytes past
        `row_bytes` are left as they are."""
        fmt = self.format
        num_rows = ids.shape[0]
        assert ids.dim() == 2 and ids.shape[1] == fmt.topk, ids.shape
        assert out.dtype == torch.uint8 and out.dim() == 2 and out.stride(1) == 1
        assert out.shape[0] == num_rows and out.shape[1] >= fmt.row_bytes
        if num_rows == 0:
            return
        if fmt.row_bytes % 2 == 0:
            assert out.data_ptr() % 2 == 0 and out.stride(0) % 2 == 0
        vectorized = (
            ids.dtype == torch.int32
            and ids.stride(1) == 1
            and ids.stride(0) % 2 == 0
            and ids.data_ptr() % 8 == 0
        )
        function = self._functions[(ids.dtype, vectorized)]
        stream = torch.cuda.current_stream(ids.device).cuda_stream
        args = (
            (
                ids.data_ptr(),
                ids.stride(0),
                ids.stride(1),
                out.data_ptr(),
                out.stride(0),
                num_rows,
            ),
            _ARG_TYPES,
        )
        _checked(
            self._driver.cuLaunchKernel(
                function,
                (num_rows + _BLOCK_ROWS - 1) // _BLOCK_ROWS,
                1,
                1,
                _BLOCK_ROWS,
                1,
                1,
                0,
                stream,
                args,
                0,
            )
        )
