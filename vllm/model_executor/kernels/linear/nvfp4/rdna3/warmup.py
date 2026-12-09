# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

from .config import NvFp4GemmConfig, select_config


@dataclass(frozen=True)
class _Projection:
    """A representative layer for this projection and activation dtype."""

    device: torch.device
    dtype: torch.dtype
    n: int
    k: int
    num_cu: int
    max_rows: int
    layer: torch.nn.Module = field(compare=False, repr=False)


class _CompileKey(NamedTuple):
    projection: _Projection
    schedule: NvFp4GemmConfig | None


class _NvFp4Warmup(VllmJitKernel[_CompileKey]):
    def get_warmup_keys(self, projection: _Projection) -> list[_CompileKey]:
        schedules = dict.fromkeys(
            select_config(m, projection.n, projection.k, projection.num_cu)
            for m in range(1, projection.max_rows + 1)
        )
        return [_CompileKey(projection, schedule) for schedule in schedules]

    def compile(self, compile_key: _CompileKey) -> None:
        projection, schedule = compile_key
        layer = projection.layer
        weight, scales, tables = (
            layer.weight,
            layer.weight_scale,
            layer.nvfp4_decode_tables,
        )
        if any(
            tensor.device != projection.device for tensor in (weight, scales, tables)
        ):
            return

        with torch.accelerator.device_index(projection.device.index):
            # The launcher accepts a dynamic row count. A single row warms
            # the schedule without running a full prefill at startup.
            x = weight.new_zeros((1, projection.k), dtype=projection.dtype)
            table = tables[0 if x.dtype == torch.bfloat16 else 1]
            if schedule is None:
                from .dequant import matmul_decoded

                matmul_decoded(x, weight, scales, table, projection.n)
            else:
                from .kernel import gemm

                gemm(x, weight, scales, table, projection.n, schedule)


_warmup = _NvFp4Warmup()


def register_warmup(layer: torch.nn.Module, k: int, dtype: torch.dtype | None) -> None:
    config = get_current_vllm_config_or_none()
    if config is None or not config.kernel_config.enable_jit_warmup:
        return
    if dtype is None and config.model_config is not None:
        dtype = config.model_config.dtype
    device = layer.weight.device
    if device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return

    _warmup.register_warmup(
        _Projection(
            device=device,
            dtype=dtype,
            n=layer.nvfp4_out_features,
            k=k,
            num_cu=layer.nvfp4_num_cu,
            max_rows=config.scheduler_config.max_num_batched_tokens,
            layer=layer,
        )
    )
