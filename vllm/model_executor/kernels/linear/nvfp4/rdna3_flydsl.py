# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig
from .rdna3.config import NVFP4_GROUP_SIZE, select_config, select_decoded_matmul_config

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16)


@cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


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
    bf16_aligned = x.dtype == torch.bfloat16 and x.storage_offset() % 8 == 0
    config = select_config(
        m,
        out_features,
        k,
        num_cu,
        bf16_aligned=bf16_aligned,
    )
    table = tables[0 if x.dtype == torch.bfloat16 else 1]
    with torch.accelerator.device_index(x.device.index):
        if config is None:
            from .rdna3.dequant import matmul_decoded

            chunk_rows, batched = (
                select_decoded_matmul_config(m, out_features, k, num_cu)
                if bf16_aligned
                else (0, False)
            )
            return matmul_decoded(
                x,
                weight,
                scales,
                table,
                out_features,
                chunk_rows=chunk_rows,
                batched=batched,
            )
        from .rdna3.kernel import gemm

        return gemm(x, weight, scales, table, out_features, config)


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

    @staticmethod
    def is_gfx1151_device() -> bool:
        from vllm.platforms.rocm import on_gfx1151

        # Keep early capability probes free of HIP context initialization.
        if torch.cuda.is_initialized():
            arch = torch.cuda.get_device_properties("cuda").gcnArchName
            return arch.partition(":")[0] == "gfx1151"
        return on_gfx1151()

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "FlyDSL NVFP4 requires ROCm"
        if not cls.is_gfx1151_device():
            return False, "FlyDSL NVFP4 requires gfx1151"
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

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from .rdna3.kernel import prepare_nvfp4_weights

        layer.nvfp4_out_features = layer.weight.shape[0]
        layer.nvfp4_num_cu = current_platform.num_compute_units(
            layer.weight.device.index
        )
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
        if not self.config.use_a16:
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
