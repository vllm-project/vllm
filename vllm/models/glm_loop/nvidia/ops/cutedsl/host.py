# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy of Kimi K3's
`vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/host.py`.

Host-side helpers for the prepared CuTe providers."""

import ctypes

import cuda.bindings.driver as cuda
import torch

from vllm.models.common.ops.moe_tail_fusion.primitives import to_cute as to_cute


def stream(device):
    return cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)


def tensor_maps(specs, device):
    """TMA descriptors (128 B each) in one device tensor.
    Each spec: (pointer, dtype, dims, strides, box, swizzle, l2 promotion).

    The bytes are uploaded with a copy on the current stream: the new tensor may
    reuse a block freed by a kernel still pending on that stream (e.g. a warmup
    launch's output), which a copy outside the stream would race with."""
    encoded = bytearray()
    with torch.accelerator.device_index(torch.device(device).index):
        for pointer, dtype, dims, strides, box, swizzle, l2 in specs:
            u64 = ([cuda.cuuint64_t(v) for v in values] for values in (dims, strides))
            u32 = ([cuda.cuuint32_t(v) for v in box], [cuda.cuuint32_t(1)] * len(dims))
            interleave = cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE
            fill = cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
            status, tensor_map = cuda.cuTensorMapEncodeTiled(
                dtype, len(dims), pointer, *u64, *u32, interleave, swizzle, l2, fill
            )
            if status != cuda.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuTensorMapEncodeTiled failed: {status}")
            encoded += (ctypes.c_ubyte * 128).from_address(tensor_map.getPtr())
    return torch.frombuffer(encoded, dtype=torch.uint8).to(device)


def _checked(result, operation="CUDA driver call"):
    """The values of a cuda-python driver result, raising on a failed status."""
    status, *values = result
    if status != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{operation} failed: {status}")
    return tuple(values)


class PreparedLaunchAttributes:
    def __init__(self, compiled, executor):
        self.compiled, self.executor = compiled, executor

    def __call__(self, *args, **kwargs):
        return self.compiled(*args, **kwargs)


def resolve_kernel(compiled, device):
    executor = compiled.to(device)
    library = compiled.library
    (count,) = _checked(cuda.cuLibraryGetKernelCount(library))
    if count != 1:  # every prepared module compiles one kernel
        raise RuntimeError(
            f"expected one kernel in the compiled library, found {count}"
        )
    (kernels,) = _checked(cuda.cuLibraryEnumerateKernels(count, library))
    (function,) = _checked(cuda.cuKernelGetFunction(kernels[0]))
    return executor, function


def prepare_shared_carveout(compiled, device_index: int, value: int):
    """Restore `value` (CuTe's launcher drops preferred_smem_carveout) as a driver
    function attribute; call once before capture."""
    executor, function = resolve_kernel(compiled, device_index)
    attribute = cuda.CUfunction_attribute
    attribute = attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
    _checked(cuda.cuFuncSetAttribute(function, attribute, value))
    return PreparedLaunchAttributes(compiled, executor)
