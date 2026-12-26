# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fuse the shared expert's BF16 SiTU and FlashInfer MXFP8 activation packing."""

import ctypes
from functools import cache
from pathlib import Path

import torch

from ..common import cuda_lib


@cache
def prepare():
    """Called during model preparation, before any graph capture."""
    lib = cuda_lib.load(Path(__file__).with_suffix(".cu"), flags=("-O3", "-std=c++17"))
    if lib is None:
        return None

    from vllm.model_executor.kernels.linear.mxfp8.flashinfer import kMxfp8Dynamic
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation

    launch = lib.k31_shared_quant
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
    launch.restype = ctypes.c_int

    def quantize(x):
        rows = x.shape[0]
        if (
            x.dtype != torch.bfloat16
            or x.shape != (rows, 1536)
            or not x.is_contiguous()
            or not x.is_cuda
            or not 8 <= rows <= 128
            or rows % 8
        ):
            return None
        q = torch.empty((rows, 768), device=x.device, dtype=torch.float8_e4m3fn)
        scales = torch.empty(128 * 24, device=x.device, dtype=torch.uint8)
        status = launch(
            x.data_ptr(),
            q.data_ptr(),
            scales.data_ptr(),
            rows,
            torch.cuda.current_stream(x.device).cuda_stream,
        )
        if status:
            raise RuntimeError(f"Kimi shared expert quantization failed ({status})")
        return QuantizedActivation(
            data=q,
            scale=scales,
            orig_dtype=x.dtype,
            orig_shape=torch.Size((rows, 768)),
            quant_key=kMxfp8Dynamic,
        )

    return quantize
