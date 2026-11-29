# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm.config import get_current_vllm_config
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_gemm import (
    shape_dynamic_skinny_fp8_ue8m0_gemm,
    shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_fp8_ue8m0_plans import (
    get_deepgemm_skinny_fp8_plan,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
    per_token_group_quant_fp8,
    per_token_group_quant_fp8_packed_for_deepgemm,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    DeepGemmQuantScaleFMT,
    fp8_gemm_nt,
    is_deep_gemm_e8m0_used,
    is_deep_gemm_fp8_linear_requested,
    is_deep_gemm_supported,
    should_auto_disable_deep_gemm,
    should_use_deepgemm_for_fp8_linear,
)
from vllm.utils.torch_utils import direct_register_custom_op

from .BlockScaledMMLinearKernel import (
    Fp8BlockScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)


class DeepGemmFp8BlockScaledMMKernel(Fp8BlockScaledMMLinearKernel):
    def __init__(self, config: FP8ScaledMMLinearLayerConfig):
        super().__init__(config)
        self.use_deep_gemm_e8m0 = is_deep_gemm_e8m0_used()
        act_scale_descriptor = config.activation_quant_key.scale
        self.is_deep_gemm_supported = is_deep_gemm_supported()
        self.quant_fp8 = QuantFP8(
            static=False,
            group_shape=act_scale_descriptor.group_shape,
            use_ue8m0=self.use_deep_gemm_e8m0,
            tma_aligned_scales=envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES,
            column_major_scales=True,
        )
        self._use_skinny_fp8 = (
            envs.VLLM_DEEPGEMM_SKINNY_FP8
            and self.use_deep_gemm_e8m0
            and config.out_dtype == torch.bfloat16
        )
        self._has_skinny_plan = False
        if self._use_skinny_fp8:
            self._maybe_register_skinny_warmup(*config.weight_shape)

    def _maybe_register_skinny_warmup(self, n: int, k: int) -> None:
        plan = get_deepgemm_skinny_fp8_plan(n, k)
        if plan:
            self._has_skinny_plan = True
            configs = list(plan.values())
            shape_dynamic_skinny_fp8_ue8m0_gemm.request_warmup_configs(
                torch.bfloat16, configs
            )
            shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm.request_warmup_configs(
                torch.bfloat16, configs
            )

    @classmethod
    def is_supported(cls, compute_capability=None):
        if not current_platform.is_cuda():
            return False, "DeepGEMM is only supported on cuda platform"
        if not is_deep_gemm_supported():
            return False, "Currently, only Hopper and Blackwell GPUs are supported."
        return True, None

    @classmethod
    def can_implement(cls, config):
        can_implement_base, reason = super().can_implement(config)
        if not can_implement_base:
            return can_implement_base, reason
        if config.out_dtype != torch.bfloat16:
            return (False, "Supports only output dtype of bfloat16")

        act_quant_desc = config.activation_quant_key.scale
        if act_quant_desc.group_shape != GroupShape(1, 128):
            return (
                False,
                (
                    "Supports only dynamic per token group activation "
                    "quantization with group_shape=(1,128)."
                ),
            )
        vllm_config = get_current_vllm_config()
        model_config = vllm_config.model_config

        if model_config is None:
            return False, "Model configuration is required."

        model_type = getattr(model_config.hf_text_config, "model_type", None)
        if should_auto_disable_deep_gemm(
            model_type
        ) and not is_deep_gemm_fp8_linear_requested(vllm_config.kernel_config):
            return False, f"Should not use deepgemm for model {model_type}"

        if not should_use_deepgemm_for_fp8_linear(
            config.out_dtype, config.weight_shape
        ):
            return False, "The provided metadata is not supported."
        return True, None

    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        params = self._get_layer_params(layer)
        assert layer.weight_block_size is not None

        is_bmm = getattr(layer, "is_bmm", False)

        if self.is_deep_gemm_supported:
            dg_weight, dg_weight_scale = deepgemm_post_process_fp8_weight_block(
                wq=params.weight,
                ws=params.block_scale,
                quant_block_shape=tuple(layer.weight_block_size),
                use_e8m0=self.use_deep_gemm_e8m0,
                is_bmm=is_bmm,
                bmm_batch_size=getattr(layer, "bmm_batch_size", 0),
            )
            replace_parameter(layer, params.WEIGHT, dg_weight)
            replace_parameter(layer, params.block_scale_attr, dg_weight_scale)
            if not is_bmm and self._use_skinny_fp8 and dg_weight.ndim == 2:
                self._maybe_register_skinny_warmup(
                    dg_weight.shape[0], dg_weight.shape[1]
                )
        # bmm layers bypass this kernel and run through fp8_einsum.
        if not is_bmm:
            layer.deep_gemm_warmup_provider = self

    def get_deep_gemm_warmup_weights(
        self, layer: torch.nn.Module
    ) -> tuple[torch.Tensor, torch.Tensor]:
        params = self._get_layer_params(layer)
        return params.weight, params.block_scale

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        if (
            self._has_skinny_plan
            and envs.VLLM_DEEPGEMM_SKINNY_FP8
            and self.apply_input_quant
            and isinstance(x, torch.Tensor)
            and x.dtype == torch.bfloat16
            and as_quantized_activation(x, self.input_quant_key()) is None
        ):
            params = self._get_layer_params(layer)
            if params.input_scale is None and params.input_scale_ub is None:
                weight = params.weight
                weight_scale = params.block_scale
                input_2d = x.view(-1, x.shape[-1])
                output_shape = [*x.shape[:-1], weight.shape[0]]
                output = torch.ops.vllm.deepgemm_bf16_fp8_block_mm_op(
                    input_2d, weight, weight_scale
                )
                if bias is not None:
                    output = output + bias
                return output.view(*output_shape)
        return super().apply_weights(layer, x, bias=bias, **kwargs)

    def apply_block_scaled_mm(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        As: torch.Tensor,
        Bs: torch.Tensor,
    ) -> torch.Tensor:
        out_dtype = self.config.out_dtype
        output = torch.empty(
            (A.shape[0], B.shape[0]),
            dtype=out_dtype,
            device=A.device,
        )
        torch.ops.vllm.fp8_gemm_nt_op(A, As, B, Bs, output, self.use_deep_gemm_e8m0)
        return output


def _fp8_gemm_nt_op(
    q_input: torch.Tensor,
    input_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    output: torch.Tensor,
    use_deep_gemm_e8m0: bool,
) -> None:
    if envs.VLLM_DEEPGEMM_SKINNY_FP8 and use_deep_gemm_e8m0:
        m, k = q_input.shape
        n = weight.shape[0]
        plan = get_deepgemm_skinny_fp8_plan(n, k)
        skinny_config = None if plan is None else plan.get(m)
        if (
            skinny_config is not None
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and q_input.is_contiguous()
            and weight.is_contiguous()
            and input_scale.dtype == torch.int32
            and weight_scale.dtype == torch.int32
            and input_scale.ndim == 2
            and weight_scale.ndim == 2
            and input_scale.stride(0) == 1
            and weight_scale.stride(0) == 1
        ):
            k_packs = (k // 128 + 3) // 4
            if input_scale.shape == (m, k_packs) and weight_scale.shape == (n, k_packs):
                shape_dynamic_skinny_fp8_ue8m0_gemm.run_into(
                    q_input, input_scale, weight, weight_scale, output, skinny_config
                )
                return
    fp8_gemm_nt(
        (q_input, input_scale),
        (weight, weight_scale),
        output,
        is_deep_gemm_e8m0_used=use_deep_gemm_e8m0,
    )


direct_register_custom_op(
    "fp8_gemm_nt_op",
    _fp8_gemm_nt_op,
    mutates_args=["output"],
)


def _deepgemm_bf16_fp8_block_mm_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    n = weight.shape[0]
    if m == 0:
        return x.new_empty((0, n), dtype=torch.bfloat16)
    if envs.VLLM_DEEPGEMM_SKINNY_FP8:
        plan = get_deepgemm_skinny_fp8_plan(n, k)
        skinny_config = None if plan is None else plan.get(m)
        if (
            skinny_config is not None
            and x.is_contiguous()
            and weight.is_contiguous()
            and weight_scale.dtype == torch.int32
            and weight_scale.ndim == 2
            and weight_scale.stride(0) == 1
            and weight_scale.shape == (n, (k // 128 + 3) // 4)
        ):
            return shape_dynamic_skinny_fp8_w8a16_ue8m0_gemm(
                x, weight, weight_scale, skinny_config, torch.bfloat16
            )
    if DeepGemmQuantScaleFMT.from_oracle() == DeepGemmQuantScaleFMT.UE8M0:
        q_input, input_scale = per_token_group_quant_fp8_packed_for_deepgemm(
            x, group_size=128, use_ue8m0=True
        )
    else:
        q_input, input_scale = per_token_group_quant_fp8(
            x,
            group_size=128,
            column_major_scales=True,
            tma_aligned_scales=envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES,
            use_ue8m0=True,
        )
    output = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    fp8_gemm_nt(
        (q_input, input_scale),
        (weight, weight_scale),
        output,
        is_deep_gemm_e8m0_used=True,
    )
    return output


def _deepgemm_bf16_fp8_block_mm_op_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


direct_register_custom_op(
    "deepgemm_bf16_fp8_block_mm_op",
    _deepgemm_bf16_fp8_block_mm_op,
    fake_impl=_deepgemm_bf16_fp8_block_mm_op_fake,
)
