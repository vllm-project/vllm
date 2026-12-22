# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    get_fp8_min_max,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kMxfp4Dynamic,
    kMxfp4Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel, WarmupChoices
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig
from .emulation import EmulationMxfp4LinearKernel
from .rdna4.config_selector import choose_config

logger = init_logger(__name__)


class _FlydslMxfp4Gemm(VllmJitKernel["_FlydslMxfp4Gemm.CompileKey"]):
    @dataclass(frozen=True)
    class CompileKey:
        signature: tuple

    def dispatch(self, signature: tuple) -> CompileKey:  # type: ignore[override]
        return self.CompileKey(signature=signature)

    def get_warmup_keys(
        self,
        *,
        n: int,
        k: int,
        mode: str,
        normal_only: bool,
        out_dtype: torch.dtype,
        device_id: int,
        max_m: int,
        num_processors: int,
        cache_size_bytes: int,
        lds_size_bytes: int,
    ) -> list[CompileKey]:
        from .rdna4.runtime import get_warmup_keys

        signatures = get_warmup_keys(
            n,
            k,
            max_m,
            mode=mode,
            normal_only=normal_only,
            dtype=out_dtype,
            device_id=device_id,
            num_processors=num_processors,
            cache_size_bytes=cache_size_bytes,
            lds_size_bytes=lds_size_bytes,
        )
        return self._trace_dispatch(self.dispatch)(signature=WarmupChoices(*signatures))

    def compile(self, compile_key: CompileKey) -> None:
        from .rdna4.runtime import compile_gemm

        compile_gemm(compile_key.signature)

    def __call__(
        self,
        x: torch.Tensor,
        packed: torch.Tensor,
        scales: torch.Tensor,
        x_scale: torch.Tensor,
        base_exponents: torch.Tensor | None,
        table: torch.Tensor | None,
        n: int,
        k: int,
        mode: str,
        normal_only: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        from .rdna4.runtime import PreparedMXFP4, gemm, get_device_capabilities

        if x.shape[0] == 0:
            return torch.empty((0, n), device=x.device, dtype=out_dtype)
        prepared = PreparedMXFP4(
            packed,
            scales,
            n,
            k,
            mode,
            base_exponents,
            table,
            normal_only=normal_only,
            nibble_layout="split",
        )
        config = choose_config(
            x.shape[0], n, k, mode, **get_device_capabilities(x.device.index)
        )
        return gemm(x, prepared, x_scale, dtype=out_dtype, config=config)


_FLYDSL_MXFP4_GEMM = _FlydslMxfp4Gemm()


def _flydsl_mxfp4_gemm(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    x_scale: torch.Tensor,
    base_exponents: torch.Tensor | None,
    table: torch.Tensor | None,
    n: int,
    k: int,
    mode: str,
    normal_only: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return _FLYDSL_MXFP4_GEMM(
        x,
        packed,
        scales,
        x_scale,
        base_exponents,
        table,
        n,
        k,
        mode,
        normal_only,
        out_dtype,
    )


def _flydsl_mxfp4_gemm_fake(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
    x_scale: torch.Tensor,
    base_exponents: torch.Tensor | None,
    table: torch.Tensor | None,
    n: int,
    k: int,
    mode: str,
    normal_only: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    return torch.empty((x.shape[0], n), device=x.device, dtype=out_dtype)


direct_register_custom_op(
    op_name="flydsl_mxfp4_gemm",
    op_func=_flydsl_mxfp4_gemm,
    mutates_args=[],
    fake_impl=_flydsl_mxfp4_gemm_fake,
)


class Rdna4Mxfp4LinearKernel(MxFp4LinearKernel):
    """Lossless MXFP4 weights and FP8 activations on ROCm RDNA4."""

    backend = "flydsl"

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        super().__init__(config)
        activation_key = self.executed_activation_key(config.activation_quant_key)
        if activation_key != config.activation_quant_key:
            self.config = replace(config, activation_quant_key=activation_key)
            logger.info_once("Using per-token FP8 activations for RDNA4 MXFP4")

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "FlyDSL MXFP4 requires ROCm RDNA4"
        from vllm.platforms.rocm import on_rdna4

        if not on_rdna4():
            return False, "FlyDSL MXFP4 requires gfx1200/gfx1201"
        try:
            runtime_version = Version(version("flydsl"))
        except PackageNotFoundError:
            return False, "FlyDSL is not installed"
        if runtime_version < Version("0.4.0"):
            return False, "FlyDSL MXFP4 requires the FlyDSL 0.4.0 or newer runtime"
        return True, None

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        activation_key = cls.executed_activation_key(activation_key)
        return weight_key == kMxfp4Static and activation_key in (
            kFp8StaticTensorSym,
            kFp8DynamicTokenSym,
        )

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        if activation_quant_key == kMxfp4Dynamic:
            return kFp8DynamicTokenSym
        return activation_quant_key

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        activation_key = config.activation_quant_key
        if not config.activation_override_is_set:
            activation_key = cls.executed_activation_key(activation_key)
        if activation_key not in (
            kFp8StaticTensorSym,
            kFp8DynamicTokenSym,
        ):
            return (
                False,
                "FlyDSL MXFP4 requires static tensor or dynamic token FP8 activations",
            )
        if activation_key == kFp8StaticTensorSym and not config.has_static_input_scale:
            return False, "Static FP8 requires a checkpoint input_scale"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from .rdna4.runtime import (
            get_device_capabilities,
            prepare_weights,
        )

        prepared = prepare_weights(layer.weight, layer.weight_scale)
        replace_parameter(layer, "weight", prepared.packed)
        replace_parameter(layer, "weight_scale", prepared.scales)
        layer.register_buffer(
            "_flydsl_mxfp4_refs", prepared.base_exponents, persistent=False
        )
        layer.register_buffer("_flydsl_mxfp4_table", prepared.table, persistent=False)
        layer._flydsl_mxfp4_n = prepared.n
        layer._flydsl_mxfp4_k = prepared.k
        layer._flydsl_mxfp4_mode = prepared.mode
        layer._flydsl_mxfp4_normal_only = prepared.normal_only

        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is not None:
            params_dtype = getattr(layer, "params_dtype", None)
            output_dtypes = (
                (params_dtype,)
                if params_dtype is not None
                else (torch.bfloat16, torch.float16)
            )
            for out_dtype in output_dtypes:
                _FLYDSL_MXFP4_GEMM.register_warmup(
                    n=prepared.n,
                    k=prepared.k,
                    mode=prepared.mode,
                    normal_only=prepared.normal_only,
                    out_dtype=out_dtype,
                    device_id=layer.weight.device.index,
                    max_m=vllm_config.scheduler_config.max_num_batched_tokens,
                    **get_device_capabilities(layer.weight.device.index),
                )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shape = x.shape
        x_2d = x.reshape(-1, shape[-1])
        if x_2d.shape[0] == 0:
            return torch.empty(
                (*shape[:-1], layer._flydsl_mxfp4_n), device=x.device, dtype=x.dtype
            )
        if self.config.activation_quant_key == kFp8DynamicTokenSym:
            from vllm import _custom_ops as ops

            x_fp8, x_scale = ops.scaled_fp8_quant(
                x_2d.contiguous(), use_per_token_if_dynamic=True
            )
            x_scale = x_scale.view(-1)
        else:
            fp8_min, fp8_max = get_fp8_min_max()
            x_fp8 = (
                (x_2d / layer.input_scale)
                .clamp(fp8_min, fp8_max)
                .to(torch.float8_e4m3fn)
                .contiguous()
            )
            x_scale = (
                layer.input_scale.reshape(())
                .expand(x_2d.shape[0])
                .to(device=x.device, dtype=torch.float32)
                .contiguous()
            )
        y = torch.ops.vllm.flydsl_mxfp4_gemm(
            x_fp8,
            layer.weight,
            layer.weight_scale,
            x_scale,
            layer._flydsl_mxfp4_refs,
            layer._flydsl_mxfp4_table,
            layer._flydsl_mxfp4_n,
            layer._flydsl_mxfp4_k,
            layer._flydsl_mxfp4_mode,
            layer._flydsl_mxfp4_normal_only,
            x.dtype,
        )
        if bias is not None:
            y = y + bias
        return y.reshape(*shape[:-1], layer._flydsl_mxfp4_n)


def _quant_dequant_fp8_per_token(x: torch.Tensor) -> torch.Tensor:
    from vllm import _custom_ops as ops

    quantized, scale = ops.scaled_fp8_quant(
        x.reshape(-1, x.shape[-1]).contiguous(), use_per_token_if_dynamic=True
    )
    return (quantized.to(x.dtype) * scale).to(x.dtype).reshape(x.shape)


class Rdna4Mxfp4EmulationLinearKernel(EmulationMxfp4LinearKernel):
    """Emulate per-token FP8 activations with MXFP4 weights on RDNA4."""

    backend = "emulation"

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        MxFp4LinearKernel.__init__(self, config)
        self.quant_dequant_func = _quant_dequant_fp8_per_token

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_rdna4

            if on_rdna4():
                return True, None
        return False, "per-token FP8 emulation with MXFP4 weights requires ROCm RDNA4"

    @classmethod
    def _supports_quant_scheme(
        cls,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key == kMxfp4Static and activation_key == kFp8DynamicTokenSym

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key != kFp8DynamicTokenSym:
            return False, "only supports per-token FP8 activations"
        if not has_quark():
            return False, "amd-quark package not available"
        return True, None
