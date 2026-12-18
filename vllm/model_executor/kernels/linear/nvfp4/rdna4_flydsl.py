# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    ref_nvfp4_quant_dequant,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8DynamicTokenSym,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig
from .rdna4.config_selector import activation_counter_count, select_schedule
from .rdna4.types import (
    NVFP4_GROUP_SIZE,
    NvFp4DotConfig,
    NvFp4RowSplitConfig,
    NvFp4ShortWmmaConfig,
)


@cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


def _rdna4_nvfp4_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    out_features: int,
) -> torch.Tensor:
    from .rdna4.wmma import packed_wmma

    m, k = x.shape
    out = x.new_empty((m, out_features))
    if m == 0:
        return out
    with torch.accelerator.device_index(x.device.index):
        if input_scale is not None:
            x = ref_nvfp4_quant_dequant(x, input_scale, NVFP4_GROUP_SIZE)
        schedule = select_schedule(
            m,
            out_features,
            k,
            bf16_conversion=x.dtype == torch.bfloat16 and x.storage_offset() % 8 == 0,
        )
        if isinstance(schedule, NvFp4DotConfig):
            from .rdna4.fused_dot import fused_dot

            fused_dot(x, weight, scales, weight_scale, out, schedule)
            return out
        if isinstance(schedule, NvFp4ShortWmmaConfig):
            from .rdna4.short_wmma import short_wmma

            short_wmma(x, weight, scales, weight_scale, out, schedule)
            return out

        config, width, rows = schedule
        if rows:
            from .rdna4.overlap_prefill import overlap_prefill

            assert not isinstance(config, NvFp4RowSplitConfig)
            overlap_prefill(x, weight, scales, weight_scale, out, config, rows)
            return out

        counters = None
        if width:
            from .rdna4.activation_quant import quantize_activation

            count = activation_counter_count(config, m, out_features, k, width)
            if count:
                counters = x.new_empty(count, dtype=torch.int32)
            a, token_scales = quantize_activation(x, out_features, width, counters)
        else:
            a, token_scales = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            token_scales = token_scales.flatten()
        if isinstance(config, NvFp4RowSplitConfig):
            row = config.split_row
            packed_wmma(
                a[:row],
                weight,
                scales,
                weight_scale,
                token_scales[:row],
                out[:row],
                config.bulk,
            )
            packed_wmma(
                a[row:],
                weight,
                scales,
                weight_scale,
                token_scales[row:],
                out[row:],
                config.tail,
            )
        else:
            packed_wmma(
                a, weight, scales, weight_scale, token_scales, out, config, counters
            )
    return out


def _rdna4_nvfp4_gemm_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None,
    out_features: int,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], out_features))


direct_register_custom_op(
    "rdna4_nvfp4_gemm",
    _rdna4_nvfp4_gemm,
    fake_impl=_rdna4_nvfp4_gemm_fake,
)


class Rdna4FlydslNvFp4LinearKernel(NvFp4LinearKernel):
    """Dense NVFP4 with dynamic per-token FP8 activations on RDNA 4."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA 4 NVFP4 requires ROCm"
        from vllm.platforms.rocm import on_rdna4

        if torch.cuda.is_initialized():
            arch = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            ).gcnArchName
            supported = arch.split(":")[0] in ("gfx1200", "gfx1201")
        else:
            supported = on_rdna4()
        if not supported:
            return False, "RDNA 4 NVFP4 requires gfx1200 or gfx1201"
        if not _has_flydsl():
            return False, "RDNA 4 NVFP4 requires flydsl >= 0.4.1"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        from vllm.config import get_current_vllm_config_or_none

        dtype = config.act_dtype
        cfg = get_current_vllm_config_or_none()
        if dtype is None and cfg is not None and cfg.model_config is not None:
            dtype = cfg.model_config.dtype
        if dtype not in (None, torch.bfloat16, torch.float16):
            return False, "RDNA 4 NVFP4 requires BF16 or FP16 inputs"
        return True, None

    @classmethod
    def executed_activation_key(cls, activation_quant_key: QuantKey | None) -> QuantKey:
        return kFp8DynamicTokenSym

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from .rdna4.repack import prepare_nvfp4_weights

        if (
            layer.weight_global_scale.numel() != 1
            or layer.weight_global_scale.dtype != torch.float32
        ):
            raise ValueError("Expected a scalar FP32 weight scale")
        layer.nvfp4_out_features = layer.weight.shape[0]
        layer.nvfp4_in_features = layer.weight.shape[1] * 2
        weight, scales = prepare_nvfp4_weights(layer.weight, layer.weight_scale)
        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", scales)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("RDNA 4 NVFP4 requires BF16 or FP16 inputs")
        if x.shape[-1] != layer.nvfp4_in_features:
            raise ValueError("Activation width does not match the NVFP4 checkpoint")
        out = torch.ops.vllm.rdna4_nvfp4_gemm(
            x.reshape(-1, x.size(-1)).contiguous(),
            layer.weight,
            layer.weight_scale,
            layer.weight_global_scale.reshape(1),
            None if self.config.use_a16 else layer.input_global_scale_inv,
            layer.nvfp4_out_features,
        )
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], layer.nvfp4_out_features)
