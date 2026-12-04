# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm._custom_ops import scaled_fp4_quant
from vllm.config import get_current_vllm_config
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    FLOAT4_E2M1_MAX,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    check_activation_quant_fallback,
    kNvfp4DynamicTensor,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.b12x import (
    B12xWarmupUnit,
    b12x_plan_capacity,
    plan_b12x_blockscaled,
    reuse_packed_weight_storage,
)
from vllm.utils.b12x import (
    get_b12x_blockscaled as _import_b12x_blockscaled,
)
from vllm.utils.b12x import get_b12x_intrinsics as _import_b12x_intrinsics
from vllm.utils.torch_utils import direct_register_custom_op, eager_bypass_custom_op

from .base import NvFp4LinearKernel, NvFp4LinearLayerConfig

# Maps a per-call amax to the largest FP8 E4M3 block scale.
_NVFP4_SCALE_RANGE = FLOAT4_E2M1_MAX * torch.finfo(torch.float8_e4m3fn).max


def _activation_global_scale(x: torch.Tensor, a16_max_tokens: int) -> torch.Tensor:
    """NVFP4 activation multiplier of a call, from its absolute maximum.

    b12x runs calls with at most `a16_max_tokens` rows in A16 and only checks
    that a scale is passed, so those skip the reduction. Traced code calls it
    through a custom op: vLLM compiles with dynamic shapes, so a Python branch
    on the row count in traced code would be fixed for every size."""
    if x.shape[0] <= a16_max_tokens:
        return torch.empty((), dtype=torch.float32, device=x.device)
    amax = torch.linalg.vector_norm(x, float("inf")).float()
    return _NVFP4_SCALE_RANGE / amax.clamp_min(1e-12)


def _activation_global_scale_fake(x: torch.Tensor, a16_max_tokens: int) -> torch.Tensor:
    return torch.empty((), dtype=torch.float32, device=x.device)


direct_register_custom_op(
    op_name="b12x_nvfp4_activation_global_scale",
    op_func=_activation_global_scale,
    fake_impl=_activation_global_scale_fake,
)
_activation_global_scale_op = eager_bypass_custom_op(
    "b12x_nvfp4_activation_global_scale", _activation_global_scale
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
    """BF16 x NVFP4 GEMM. With `quantization_config.linear.phase`, b12x
    quantizes the activations of calls above the cutoff to NVFP4 with one
    global scale per call."""

    @classmethod
    def phase_activation_keys(cls) -> frozenset[QuantKey]:
        return frozenset((kNvfp4DynamicTensor,))

    @classmethod
    def can_implement(cls, config: NvFp4LinearLayerConfig) -> tuple[bool, str | None]:
        act_dtype = config.act_dtype if config is not None else None
        if act_dtype not in (None, torch.bfloat16):
            return False, f"requires BF16 activations, got {act_dtype}"
        phase = config.phase if config is not None else None
        if phase is None:
            return True, None
        # Calls above the cutoff share one activation scale, so neither padding
        # rows nor client-supplied embeddings may reach them.
        vllm_config = get_current_vllm_config()
        compilation = vllm_config.compilation_config
        max_capture_size = max(
            [
                *(compilation.cudagraph_capture_sizes or []),
                *compilation.decoder_replay_cudagraph_capture_sizes,
            ],
            default=0,
        )
        if phase.max_decode_tokens < max_capture_size:
            return False, (
                f"linear.phase.max_decode_tokens={phase.max_decode_tokens} is below "
                f"the largest CUDA graph capture size {max_capture_size}; raise "
                f"max_decode_tokens to at least {max_capture_size}, or lower the "
                "capture sizes (e.g. with --max-num-seqs)"
            )
        capacity, _ = b12x_plan_capacity(vllm_config)
        if phase.max_decode_tokens >= capacity:
            return False, (
                f"linear.phase.max_decode_tokens={phase.max_decode_tokens} is not "
                f"below the scheduler's token budget {capacity}, so no call would "
                "be quantized; set it between the largest CUDA graph capture size "
                f"({max_capture_size}) and {capacity}"
            )
        parallel = vllm_config.parallel_config
        model_config = vllm_config.model_config
        mm_config = getattr(model_config, "multimodal_config", None)
        unsupported = {
            "data parallelism": parallel.data_parallel_size > 1,
            "elastic EP": parallel.enable_elastic_ep,
            "prefill context parallelism": parallel.prefill_context_parallel_size > 1,
            "encoder CUDA graphs": compilation.cudagraph_mm_encoder,
            "prompt embeddings": getattr(model_config, "enable_prompt_embeds", False),
            "multimodal embeddings": getattr(mm_config, "enable_mm_embeds", False),
        }
        if enabled := [name for name, on in unsupported.items() if on]:
            return False, f"linear.phase does not support {', '.join(enabled)}"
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
        phase = self.config.phase if self.config is not None else None
        # b12x picks the regime per call: A16 up to the cutoff, NVFP4 above.
        cutoff = None
        if phase is not None and packed.padded_in_features % 128:
            if reason := check_activation_quant_fallback(
                f"b12x NVFP4 W4A16 with input size {packed.padded_in_features} "
                "(not a multiple of 128)",
                phase.prefill,
                None,
            ):
                raise ValueError(reason)
        elif phase is not None:
            cutoff = phase.max_decode_tokens
        query_fields = dict(
            recipe="nvfp4",
            in_features=packed.in_features,
            padded_in_features=packed.padded_in_features,
            out_features=packed.out_features,
            activation_mode="a16" if cutoff is None else "quantized",
            activation_scale_available=cutoff is not None,
            global_scale_kind=packed.global_scale_kind,
        )
        # A weight reload keeps the prepared plan when the shapes are unchanged.
        planned = getattr(layer, "b12x_nvfp4_plan_query", None)
        if (
            planned is None
            or getattr(layer, "b12x_nvfp4_a16_max_tokens", None) != cutoff
            or any(
                getattr(planned, name) != value for name, value in query_fields.items()
            )
        ):
            query, plan = plan_b12x_blockscaled(
                blockscaled,
                get_current_vllm_config(),
                query_fields,
                **({} if cutoff is None else {"a16_max_tokens": cutoff}),
            )
            layer.b12x_nvfp4_plan = plan
            layer.b12x_nvfp4_plan_query = query
            layer.b12x_nvfp4_a16_max_tokens = cutoff

    def get_b12x_warmup_unit(
        self,
        layer: torch.nn.Module,
        token_counts: tuple[int, ...],
        output_dtype: torch.dtype,
    ) -> B12xWarmupUnit:
        plan = layer.b12x_nvfp4_plan

        def compile() -> None:
            for tokens in sorted(set(token_counts) | set(plan.token_counts)):
                source = torch.zeros(
                    (tokens, layer.weight.shape[1] * 2),
                    dtype=output_dtype,
                    device=layer.weight.device,
                )
                self.apply_weights(layer, source)

        return B12xWarmupUnit(
            name="NVFP4 W4A16",
            # Every layer owns a plan that must be prepared before capture.
            key=(type(self), plan.handle, output_dtype),
            compile=compile,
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
            # No other backend serves quantization_config.linear.phase.
            phase = self.config.phase if self.config is not None else None
            raise ValueError(
                f"b12x NVFP4 W4A16 got {x_2d.shape[0]} rows, above the planned "
                f"capacity of {capacity} (the scheduler's token budget). Inputs "
                "outside the language model, such as vision-encoder linears, are "
                "not supported on this backend: keep them unquantized"
                + ("." if phase else " or use another --linear-backend.")
            )
        cutoff = layer.b12x_nvfp4_a16_max_tokens
        if cutoff is None:
            output = blockscaled.mm(
                x_2d,
                layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan,
                required_mode="a16",
            )
        else:
            output = blockscaled.mm(
                x_2d,
                layer.b12x_nvfp4_packed_weight,
                plan=layer.b12x_nvfp4_plan,
                activation_global_scale=_activation_global_scale_op(x_2d, cutoff),
                required_mode="any",
            )
        if bias is not None:
            output = output + bias
        return output.view(*x.shape[:-1], layer.weight.shape[0])


__all__ = ["B12xNvFp4LinearKernel", "B12xNvFp4W4A16LinearKernel"]
