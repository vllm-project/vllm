# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional replicated BF16 projection for an eight-node Qwen4Exp verify tree."""

import ctypes
from pathlib import Path

import torch

from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.tree import verify_tree


def pack_weights(weight: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    # [out_tile, row_half, group, k_tile, k_half, lane_in_group, pair]
    rows, cols = weight.shape
    layout = weight.reshape(rows // 16, 2, 8, cols // 16, 2, 4, 2).permute(
        0, 3, 2, 5, 4, 1, 6
    )
    return layout.contiguous() if out is None else out.copy_(layout)


def eligible_batch(tree, metadata) -> bool:
    return bool(
        tree is not None
        and getattr(tree, "is_dynamic", False)
        and tree.num_nodes == 8
        and tree.max_depth == 7
        and tree.width == 2
        and metadata is not None
        and metadata.num_spec_decodes == 1
        and metadata.num_spec_decode_tokens == metadata.num_actual_tokens == 8
        and metadata.num_decodes == metadata.num_prefills == 0
    )


def checked(result):
    from cuda.bindings import driver

    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"PLE V8 CUDA driver returned {status}")
    return values[0] if values else None


class Projection:
    def __init__(self, device: torch.device, image: Path):
        from cuda.bindings import driver

        self.device = device
        with torch.accelerator.device_index(device.index):
            # A fresh worker can select the default CUDA device before it has
            # created a primary driver context. Materialize it before module load.
            torch.empty(1, device=device)
            self.module = checked(driver.cuModuleLoad(str(image).encode()))
            self.function = checked(
                driver.cuModuleGetFunction(self.module, b"q38_ple_kv_v8")
            )
            attrs = driver.CUfunction_attribute
            checked(
                driver.cuFuncSetAttribute(
                    self.function,
                    attrs.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    53248,
                )
            )
            checked(
                driver.cuFuncSetAttribute(
                    self.function,
                    attrs.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                    100,
                )
            )

    def __call__(self, x: torch.Tensor, packed: torch.Tensor) -> torch.Tensor:
        from cuda.bindings import driver

        output = x.new_empty((8, 12800))
        # Arguments and stream are local to each call. The GPU graph records
        # its own pointer values; concurrent streams never share a mutable ABI.
        pointers = [ctypes.c_void_p(t.data_ptr()) for t in (x, packed, output)]
        params = (ctypes.c_void_p * 3)(*(ctypes.addressof(p) for p in pointers))
        with torch.accelerator.device_index(self.device.index):
            config = driver.CUlaunchConfig()
            config.gridDimX, config.gridDimY, config.gridDimZ = 188, 1, 1
            config.blockDimX, config.blockDimY, config.blockDimZ = 256, 1, 1
            config.sharedMemBytes = 53248
            config.hStream = driver.CUstream(
                torch.cuda.current_stream(self.device).cuda_stream
            )
            pdl = driver.CUlaunchAttribute()
            ids = driver.CUlaunchAttributeID
            pdl.id = ids.CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
            pdl.value.programmaticStreamSerializationAllowed = 1
            config.attrs, config.numAttrs = [pdl], 1
            checked(
                driver.cuLaunchKernelEx(
                    config, self.function, ctypes.addressof(params), 0
                )
            )
        return output


def project(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor, prefix: str
) -> torch.Tensor:
    context = get_forward_context()
    layer = context.no_compile_layers[prefix]
    md = (
        context.attn_metadata.get(prefix)
        if isinstance(context.attn_metadata, dict)
        else None
    )
    if (
        x.shape == (8, 2560)
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == packed.device == weight.device == layer._ple_v8.device
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and eligible_batch(verify_tree(), md)
    ):
        return layer._ple_v8(x, packed)
    return layer.kv_proj(x)[0]


def fake_project(
    x: torch.Tensor, weight: torch.Tensor, packed: torch.Tensor, prefix: str
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    "qwen4exp_ple_kv_v8", project, fake_impl=fake_project, dispatch_key="CUDA"
)
