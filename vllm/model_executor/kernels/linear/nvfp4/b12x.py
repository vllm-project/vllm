# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm._custom_ops import scaled_fp4_quant
from vllm.config import get_current_vllm_config
from vllm.forward_context import is_prefill_only
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12xWarmupUnit,
    plan_b12x_blockscaled,
    reuse_packed_weight_storage,
)
from vllm.utils.b12x import (
    get_b12x_blockscaled as _import_b12x_blockscaled,
)
from vllm.utils.b12x import get_b12x_intrinsics as _import_b12x_intrinsics

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig


@torch.library.custom_op("vllm::b12x_disagg_mm", mutates_args=())
def _b12x_disagg_mm(
    x: torch.Tensor,
    values: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    input_scale: torch.Tensor,
    scale_kind: str,
    handle: int,
    prefill_a4: bool,
) -> torch.Tensor:
    # Keep the precision decision inside the op across torch.compile traces.
    from b12x.gemm.blockscaled._ops import _functional

    return _functional(
        x,
        values,
        scales,
        global_scale,
        input_scale,
        scale_kind,
        None,
        handle,
        "quantized" if is_prefill_only() == prefill_a4 else "a16",
    )


@_b12x_disagg_mm.register_fake
def _b12x_disagg_mm_fake(x, values, *args):
    return x.new_empty((x.shape[0], values.shape[0]))


def b12x_disagg_mm(x, packed, plan, input_scale, prefill: QuantKey | None, bias=None):
    from b12x.gemm.blockscaled._a16 import _weight_parts

    values, scales, global_scale, _ = _weight_parts(packed)
    out = _b12x_disagg_mm(
        x,
        values,
        scales,
        global_scale,
        input_scale,
        packed.global_scale_kind,
        plan.handle,
        prefill is not None,
    )
    return out if bias is None else out + bias


def b12x_linear_warmup(packed, plan, input_scale, token_counts, output_dtype):
    def compile() -> None:
        api = _import_b12x_blockscaled()
        assert api is not None
        for tokens in sorted(set(token_counts) | set(plan.token_counts)):
            x = torch.zeros(
                (tokens, packed.in_features),
                dtype=output_dtype,
                device=packed.values.device,
            )
            if input_scale is None:
                api.mm(x, packed, plan=plan)
            else:
                for mode in ("a16", "quantized"):
                    api.mm(
                        x,
                        packed,
                        plan=plan,
                        activation_global_scale=input_scale,
                        required_mode=mode,
                    )

    return B12xWarmupUnit(
        name="B12X linear",
        key=(type(packed), plan.handle, output_dtype),
        compile=compile,
    )


def _apply_b12x_nvfp4_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_storage: torch.Tensor,
    input_global_scale_inv: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    blockscaled = _import_b12x_blockscaled()
    assert blockscaled is not None

    output_size = int(weight.shape[0])
    output_shape = [*x.shape[:-1], output_size]
    x_2d = x.reshape(-1, x.shape[-1])
    x_packed, x_scale_swizzled = scaled_fp4_quant(
        x_2d,
        input_global_scale_inv,
        is_sf_swizzled_layout=True,
    )
    output = blockscaled.mm_nvfp4(
        x_packed,
        x_scale_swizzled,
        weight,
        weight_scale_storage,
        alpha,
        out_dtype=x.dtype,
    )
    if bias is not None:
        output = output + bias
    return output.view(*output_shape)


class B12xNvFp4LinearKernel(NvFp4LinearKernel):
    """ModelOpt NVFP4 linear through the native B12X SM120 dense GEMM."""

    def _dual_mode_kernel(self):
        return B12xNvFp4W4A16LinearKernel

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        del compute_capability
        if not current_platform.is_cuda():
            return False, "B12X NVFP4 kernels are only available on CUDA"
        if not current_platform.is_device_capability_family(120):
            return False, "B12X NVFP4 kernels require a Blackwell 12x device"
        blockscaled = _import_b12x_blockscaled()
        if blockscaled is None or _import_b12x_intrinsics() is None:
            return False, "The b12x backend requires flashinfer-python>=0.7.2"
        if not blockscaled.is_supported():
            return False, "b12x native NVFP4 GEMM is not supported"
        return True, None

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        del config
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        intrinsics = _import_b12x_intrinsics()
        assert intrinsics is not None
        replace_parameter(
            layer,
            "weight_scale",
            intrinsics.swizzle_block_scale(layer.weight_scale.data),
        )
        layer.b12x_warmup_provider = self

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        weight = layer.weight
        weight_scale = layer.weight_scale
        n, packed_k = map(int, weight.shape)
        k = packed_k * 2

        def compile() -> None:
            for tokens in token_counts:
                source = torch.zeros(
                    (tokens, k), dtype=output_dtype, device=weight.device
                )
                _apply_b12x_nvfp4_linear(
                    source,
                    weight,
                    weight_scale,
                    layer.input_global_scale_inv,
                    layer.alpha,
                    None,
                )

        return B12xWarmupUnit(
            name="NVFP4",
            key=(
                type(self),
                weight.device,
                n,
                k,
                weight.dtype,
                weight_scale.dtype,
                output_dtype,
            ),
            compile=compile,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _apply_b12x_nvfp4_linear(
            x,
            layer.weight,
            layer.weight_scale,
            layer.input_global_scale_inv,
            layer.alpha,
            bias,
        )


class B12xNvFp4W4A16LinearKernel(B12xNvFp4LinearKernel):
    """BF16 x NVFP4 GEMM without activation quantization."""

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        act_dtype = config.act_dtype if config is not None else None
        if act_dtype not in (None, torch.bfloat16):
            return False, f"requires BF16 activations, got {act_dtype}"
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None
        packed = blockscaled.pack_weight(
            layer.weight,
            layer.weight_scale,
            recipe="nvfp4",
            global_scale=layer.weight_global_scale,
        )
        layer.b12x_nvfp4_packed_weight = reuse_packed_weight_storage(
            getattr(layer, "b12x_nvfp4_packed_weight", None), packed
        )
        switch = self.activation_keys is not None
        query_fields = dict(
            recipe="nvfp4",
            in_features=packed.in_features,
            padded_in_features=packed.padded_in_features,
            out_features=packed.out_features,
            activation_mode="quantized" if switch else "a16",
            activation_scale_available=switch,
            global_scale_kind=packed.global_scale_kind,
        )
        # A weight reload keeps the prepared plan when the shapes are unchanged.
        planned = getattr(layer, "b12x_nvfp4_plan_query", None)
        if planned is None or any(
            getattr(planned, name) != value for name, value in query_fields.items()
        ):
            query, plan = plan_b12x_blockscaled(
                blockscaled,
                get_current_vllm_config(),
                query_fields,
                **({"prepare_both_modes": True} if switch else {}),
            )
            layer.b12x_nvfp4_plan = plan
            layer.b12x_nvfp4_plan_query = query

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        return b12x_linear_warmup(
            layer.b12x_nvfp4_packed_weight,
            layer.b12x_nvfp4_plan,
            layer.input_global_scale_inv if self.activation_keys else None,
            token_counts,
            output_dtype,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.dtype != torch.bfloat16:
            raise ValueError(f"b12x NVFP4 W4A16 requires BF16 input, got {x.dtype}")
        blockscaled = _import_b12x_blockscaled()
        assert blockscaled is not None
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        # The plan covers every row count the scheduler can send, and b12x
        # rejects a larger call instead of preparing a new plan. Explain it in
        # eager mode only: branching on the token count fails to compile with
        # unbacked dynamic shapes.
        capacity = layer.b12x_nvfp4_plan_query.num_tokens
        if not torch.compiler.is_compiling() and x_2d.shape[0] > capacity:
            raise ValueError(
                f"b12x NVFP4 W4A16 got {x_2d.shape[0]} rows, above the planned "
                f"capacity of {capacity} (the scheduler's token budget). Inputs "
                "outside the language model, such as vision-encoder linears, are "
                "not supported on this backend: keep them unquantized or use "
                "another --linear-backend."
            )
        packed = layer.b12x_nvfp4_packed_weight
        plan = layer.b12x_nvfp4_plan
        if self.activation_keys is not None:
            output = b12x_disagg_mm(
                x_2d,
                packed,
                plan,
                layer.input_global_scale_inv,
                self.activation_keys[0],
                bias,
            )
        else:
            output = blockscaled.mm(
                x_2d, packed, plan=plan, required_mode="a16", bias=bias
            )
        return output.view(*x.shape[:-1], layer.weight.shape[0])


__all__ = ["B12xNvFp4LinearKernel", "B12xNvFp4W4A16LinearKernel"]
