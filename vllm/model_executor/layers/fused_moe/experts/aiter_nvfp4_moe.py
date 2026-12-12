# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 MoE weights with bf16/fp16 activations on AITER `moe_nvfp4` (gfx950)."""

from functools import cache
from typing import TYPE_CHECKING

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kNvfp4Static,
)

if TYPE_CHECKING:
    from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

# SwiGLU-OAI constants and the top-k limit the kernels support.
_SWIGLU_ALPHA = 1.702
_SWIGLU_BETA = 1.0
_SWIGLU_LIMIT = 7.0
_MAX_TOPK = 127


@cache
def _has_moe_nvfp4() -> bool:
    try:
        import aiter.ops.moe_nvfp4  # noqa: F401
    except ImportError:
        return False
    return True


def aiter_nvfp4_convert(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_scale_2: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_scale_2: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    """Convert one layer of checkpoint NVFP4 MoE tensors to the kernel layout.

    Args:
        w13: Packed fp4 [E, 2I, H/2] (gate rows, then up rows).
        w13_scale: E4M3 block scales [E, 2I, H/16].
        w13_scale_2: Per-expert dequant multipliers [E], shared by gate and up.
        w2: Packed fp4 [E, H, I/2].
        w2_scale: E4M3 block scales [E, H, I/16].
        w2_scale_2: Per-expert dequant multipliers [E].

    Returns:
        (w13, w13_scale, g13, w2, w2_scale, g2): weights and scales shuffled, g13
        [E, 2] and g2 [E] fp32 multipliers. The kernels read these tensors as is.

    """
    from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

    g13 = w13_scale_2.float().view(-1, 1).expand(-1, 2).contiguous()
    g2 = w2_scale_2.float().contiguous()
    w = NvFp4MoeWeights(w13, w13_scale, w2, w2_scale, g13, g2)
    return w.w13, w.s13, g13, w.w2, w.s2, g2


class AiterNvFp4Experts(mk.FusedMoEExpertsModular):
    """NVFP4 weights, unquantized activations (W4A16), SwiGLU-OAI; the kernels
    sort, apply the top-k weights and reduce. AITER rejects batches past its 32-bit
    offsets at run time (about 87k fp16 / 174k bf16 tokens at hidden 6144)."""

    def __init__(
        self, moe_config: FusedMoEConfig, quant_config: FusedMoEQuantConfig, **kwargs
    ) -> None:
        super().__init__(moe_config, quant_config, **kwargs)
        self._weights: NvFp4MoeWeights | None = None

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        ok, reason = mk.FusedMoEExpertsModular.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not ok:
            return ok, reason
        if (
            moe_config.swiglu_alpha != _SWIGLU_ALPHA
            or moe_config.swiglu_limit != _SWIGLU_LIMIT
            or moe_config.swiglu_beta != _SWIGLU_BETA
        ):
            return False, (
                f"kernel supports only SwiGLU-OAI alpha {_SWIGLU_ALPHA}, beta "
                f"{_SWIGLU_BETA}, limit {_SWIGLU_LIMIT}"
            )
        if moe_config.has_bias:
            return False, "kernel does not support MoE bias"
        if moe_config.experts_per_token > _MAX_TOPK:
            return False, f"kernel supports top-k up to {_MAX_TOPK}"
        if moe_config.hidden_dim != moe_config.hidden_dim_unpadded or (
            moe_config.intermediate_size_per_partition
            != moe_config.intermediate_size_per_partition_unpadded
        ):
            return False, "kernel does not support padded MoE sizes"
        h, i = moe_config.hidden_dim, moe_config.intermediate_size_per_partition
        if h % 256 or i % 128 or (i // 128 % 2 and i // 128 != 3):
            return False, f"kernel does not support hidden {h}, intermediate {i}"
        if moe_config.in_dtype not in (torch.bfloat16, torch.float16):
            return False, f"kernel does not support {moe_config.in_dtype} inputs"
        return True, None

    @staticmethod
    def _supports_current_device() -> bool:
        if not rocm_aiter_ops.is_fused_moe_enabled():
            return False
        from vllm.platforms.rocm import on_gfx950

        return on_gfx950() and _has_moe_nvfp4()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kNvfp4Static and activation_key is None

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not moe_parallel_config.use_ep

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        return (0,), (0,), (M, K)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Load AITER's module outside graph capture; the kernel view is built on use.
        from aiter.ops.moe_nvfp4 import prepare

        prepare(layer.w13_weight.device)

    def kernel_weights(self, w1: torch.Tensor, w2: torch.Tensor) -> "NvFp4MoeWeights":
        """The kernel view of the layer: `w1` / `w2` and the quant config's scales
        and multipliers, no copies. Rebuilt when other weight tensors are passed
        (a layerwise reload installs the refilled originals)."""
        from aiter.ops.moe_nvfp4 import NvFp4MoeWeights

        w = self._weights
        if w is None or w.w13 is not w1 or w.w2 is not w2:
            q = self.quant_config
            assert q.g1_alphas is not None and q.g2_alphas is not None
            w = NvFp4MoeWeights(
                w1, q.w1_scale, w2, q.w2_scale, q.g1_alphas, q.g2_alphas, shuffled=True
            )
            self._weights = w
        return w

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        from aiter.ops.moe_nvfp4 import moe_nvfp4

        if apply_router_weight_on_input:
            raise NotImplementedError("router weights on the input are unsupported")
        weights = self.kernel_weights(w1, w2)
        moe_nvfp4(weights, hidden_states, topk_ids, topk_weights, out=output)
