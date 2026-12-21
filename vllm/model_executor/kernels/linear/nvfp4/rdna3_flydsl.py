# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig
from .rdna3.config import (
    NVFP4_GROUP_SIZE,
    NvFp4DotConfig,
    NvFp4GemmConfig,
    NvFp4RowSplitConfig,
    select_schedule,
)

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16)


@cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


def prepare_nvfp4_weights(weight, scales, multiplier):
    """Repack K16 scale groups and derive both half-precision decode tables."""

    def tile(rows, width):
        n, columns = rows.shape
        if n % 64 or columns % width:
            rows = torch.nn.functional.pad(rows, (0, (-columns) % width, 0, (-n) % 64))
        return (
            rows.reshape(-1, 64, (columns + width - 1) // width, width)
            .transpose(1, 2)
            .contiguous()
        )

    words = weight.reshape(*weight.shape[:-1], -1, 4)
    b0, b1, b2, b3 = words.unbind(-1)
    split_nibbles = torch.stack(
        (
            (b0 & 15) | (b2 << 4),
            (b0 >> 4) | (b2 & 240),
            (b1 & 15) | (b3 << 4),
            (b1 >> 4) | (b3 & 240),
        ),
        dim=-1,
    ).reshape_as(weight)

    block_scales = torch.arange(256, device=weight.device, dtype=torch.int32)
    block_scales = block_scales.to(torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=weight.device, dtype=torch.float32
    )
    values = (block_scales * multiplier).reshape(256, 1) * levels
    tables = (
        torch.stack(
            (
                values.to(torch.bfloat16).view(torch.uint8),
                values.to(torch.float16).view(torch.uint8),
            )
        )
        .view(2, 256, 8, 2)
        .transpose(2, 3)
        .contiguous()
    )
    return (
        tile(split_nibbles, 32),
        tile(scales.view(torch.uint8), 4),
        tables.view(torch.int32).view(2, 256, 4),
    )


def _run_fused_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
) -> None:
    if isinstance(config, NvFp4DotConfig):
        from .rdna3.dot import packed_bf16_dot

        packed_bf16_dot(x, weight, scales, table, out, config)
    else:
        from .rdna3.wmma import packed_wmma

        packed_wmma(x, weight, scales, table, out, config)


@cache
def _is_rdna35(device: torch.device) -> bool:
    arch = torch.cuda.get_device_properties(device).gcnArchName
    return arch.startswith("gfx115")


def _rdna3_nvfp4_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    out_features: int,
    num_cu: int,
) -> torch.Tensor:
    m, k = x.shape
    if m == 0:
        return x.new_empty((m, out_features))
    aligned = x.storage_offset() % 8 == 0
    config, chunk_rows, batched = select_schedule(
        m,
        out_features,
        k,
        num_cu,
        is_rdna35=_is_rdna35(x.device),
        aligned=aligned,
        bf16=x.dtype == torch.bfloat16,
    )
    table = tables[0 if x.dtype == torch.bfloat16 else 1]
    with torch.accelerator.device_index(x.device.index):
        if config is None:
            from .rdna3.dequant import matmul_decoded

            return matmul_decoded(
                x,
                weight,
                scales,
                table,
                out_features,
                chunk_rows=chunk_rows,
                batched=batched,
            )

        out = x.new_empty((m, out_features))
        if isinstance(config, NvFp4RowSplitConfig):
            row = config.split_row
            _run_fused_gemm(x[:row], weight, scales, table, out[:row], config.bulk)
            _run_fused_gemm(x[row:], weight, scales, table, out[row:], config.tail)
        else:
            _run_fused_gemm(x, weight, scales, table, out, config)
        return out


def _rdna3_nvfp4_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    out_features: int,
    num_cu: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], out_features))


direct_register_custom_op(
    "rdna3_nvfp4_gemm",
    _rdna3_nvfp4_gemm,
    fake_impl=_rdna3_nvfp4_gemm_fake,
)


class Rdna3FlydslNvFp4LinearKernel(NvFp4LinearKernel):
    """Dense software NVFP4 with fused half-precision matmul."""

    supports_pre_processed_weights = True

    def __init__(self, config: NvFp4LinearLayerConfig) -> None:
        super().__init__(config)
        requested = None if config.use_a16 else kNvfp4Dynamic
        self.quantize_input = self.executed_activation_key(requested) is not None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return activation_quant_key if envs.VLLM_STRICT_QUANT_SCHEME else None

    @staticmethod
    def is_supported_device() -> bool:
        if not current_platform.is_rocm():
            return False
        from vllm.platforms.rocm import on_rdna3

        return on_rdna3()

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not cls.is_supported_device():
            return False, "FlyDSL NVFP4 requires ROCm on RDNA 3 or 3.5"
        if not _has_flydsl():
            return False, "FlyDSL NVFP4 requires flydsl >= 0.4.1"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        model_config = None if vllm_config is None else vllm_config.model_config
        dtype = config.act_dtype
        if dtype is None and model_config is not None:
            dtype = model_config.dtype
        if dtype is not None and dtype not in _SUPPORTED_ACTIVATION_DTYPES:
            return False, "FlyDSL NVFP4 requires BF16 or FP16 activations"
        return True, None

    @staticmethod
    def init_runtime_metadata(layer: torch.nn.Module, out_features: int) -> None:
        layer.nvfp4_out_features = out_features
        layer.nvfp4_num_cu = current_platform.num_compute_units(
            layer.weight.device.index
        )

    def restore_runtime_metadata(self, layer: torch.nn.Module) -> None:
        # The cached weight is tiled and padded, so use the logical width.
        self.init_runtime_metadata(layer, layer.output_size_per_partition)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.init_runtime_metadata(layer, layer.weight.shape[0])
        weight, scales, table = prepare_nvfp4_weights(
            layer.weight, layer.weight_scale, layer.weight_global_scale
        )
        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", scales)
        replace_parameter(layer, "nvfp4_decode_tables", table)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
            raise ValueError("FlyDSL NVFP4 requires BF16 or FP16 activations")
        x_2d = x.reshape(-1, x.size(-1)).contiguous()
        if self.quantize_input:
            x_2d = ref_nvfp4_quant_dequant(
                x_2d, layer.input_global_scale_inv, NVFP4_GROUP_SIZE
            )
        out = torch.ops.vllm.rdna3_nvfp4_gemm(
            x_2d,
            layer.weight,
            layer.weight_scale,
            layer.nvfp4_decode_tables,
            layer.nvfp4_out_features,
            layer.nvfp4_num_cu,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], layer.nvfp4_out_features)
