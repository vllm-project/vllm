# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer MoE-EP megakernels as a modular-kernel experts implementation.

The megakernel routes on vLLM's top-k output and then dispatches, computes and
combines in one launch, so it is paired with a pass-through prepare/finalize.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, cast

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
    FlashInferMoeEp,
    FlashInferMoeEpEpilogue,
    FlashInferMoeEpWeightFormat,
    FlashInferMoeEpWeights,
    apply_topk_in_fc1,
    flashinfer_moe_ep_unsupported_reasons,
    is_sm107_device,
    sm90_weight_format,
    supports_current_device,
    validate_flashinfer_moe_ep_layer,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Static128BlockSym,
    kMxfp4Static,
    kNvfp4Static,
    require_finite_positive_scales,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    pass


_supported_weight_quant_schemes: frozenset[QuantKey] = frozenset(
    (kNvfp4Static, kMxfp4Static, kFp8Static128BlockSym)
)

# Non-gated ReLU^2 runs on Hopper MXFP4 only
# (`flashinfer_moe_ep_unsupported_reasons`).
_supported_activations: frozenset[MoEActivation] = frozenset(
    (MoEActivation.SILU, MoEActivation.RELU2_NO_MUL)
)


class FlashInferMoeEpExperts(mk.FusedMoEExpertsModular):
    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
            mxfp4_moe_ep_weights,
        )

        # DeepGEMM and the Hopper/SM107 CuTeDSL kernels consume MXFP4 as
        # stored; CuTeDSL on SM100/SM103 gets bf16 and requantizes.
        weights = mxfp4_moe_ep_weights(
            layer.moe_config.moe_backend,
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
        )
        return (
            weights.w13,
            weights.w2,
            weights.w13_scale,
            weights.w2_scale,
            w13_bias,
            w2_bias,
        )

    @staticmethod
    def prepare_fp8_weights(
        layer: RoutedExperts,
        w13: torch.Tensor,
        w2: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_scale: torch.Tensor,
        w13_input_scale: torch.Tensor | None,
        w2_input_scale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.fused_moe.flashinfer_moe_ep import (
            sm90_fp8_block_moe_ep_weights,
        )

        assert hasattr(layer, "weight_block_size")
        w13, w13_scale = sm90_fp8_block_moe_ep_weights(w13, w13_scale)
        return w13, w2, w13_scale, w2_scale

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config, quant_config)
        self._adapter: FlashInferMoeEp | None = None

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )
        if not supported:
            return False, reason
        reasons = flashinfer_moe_ep_unsupported_reasons(
            moe_config, weight_key, activation_key
        )
        if reasons:
            return False, f"kernel does not support {', '.join(reasons)}"
        return True, None

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        return supports_current_device()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return weight_key in _supported_weight_quant_schemes

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in _supported_activations

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return moe_parallel_config.use_ep

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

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
        """Build the megakernel from the layer's canonical weights.

        The oracle supplies the weights in the backend's input format.
        Per-expert global scales arrive through the quant config and become
        epilogue alphas. On SM107 the checkpoint's activation input scales also
        set the activation and FC1-output quantization of NVFP4 experts
        (`sm107_nvfp4_epilogue`); MXFP4 experts have no such scales.
        """
        validate_flashinfer_moe_ep_layer(layer)  # type: ignore[arg-type]
        sm90_format = sm90_weight_format(self.quant_config)
        if sm90_format is not None and layer.apply_router_weight_on_input:
            # The SM90 kernels weight the activation before fc2, which is not
            # equivalent to weighting the expert input.
            raise ValueError(
                f"{self.moe_config.moe_backend} with {sm90_format} weights on "
                "Hopper does not support apply_router_weight_on_input"
            )
        weight_format: FlashInferMoeEpWeightFormat = (
            "fp8_block"
            if self.quant_config.use_fp8_w8a8 and self.quant_config.is_block_quantized
            else cast(FlashInferMoeEpWeightFormat, self.quant_config.weight_quant_dtype)
        )
        epilogue = epilogue_from_quant_config(self.quant_config)
        # Models that use ReLU^2 experts here (Ergo) normalize every route
        # before the top-k sum, so the kernel hands back unreduced rows.
        unfinalized = self.moe_config.activation == MoEActivation.RELU2_NO_MUL
        if is_sm107_device():
            # Every rank refuses a reload here, before any collective.
            if getattr(layer, "_experts_sm107_loaded", False):
                raise NotImplementedError(
                    "reloading weights is not supported with "
                    f"{self.moe_config.moe_backend} on SM107"
                )
            if weight_format == "nvfp4":
                epilogue = sm107_nvfp4_epilogue(
                    epilogue,
                    getattr(layer, "w13_input_scale", None),
                    getattr(layer, "w2_input_scale", None),
                )
            layer._experts_sm107_loaded = True
        # Alias kernel buffers so supported EPLB paths permute the live weights.
        # Block-FP8 layers may name their scales weight_scale_inv.
        scale = (
            "weight_scale_inv"
            if hasattr(layer, "w13_weight_scale_inv")
            else "weight_scale"
        )
        names = ("w13_weight", f"w13_{scale}", "w2_weight", f"w2_{scale}")
        adapter = FlashInferMoeEp(
            self.moe_config,
            FlashInferMoeEpWeights(
                w13=layer.w13_weight,
                w2=layer.w2_weight,
                w13_scale=getattr(layer, names[1], None),
                w2_scale=getattr(layer, names[3], None),
            ),
            epilogue,
            apply_topk_in_fc1=apply_topk_in_fc1(
                self.moe_config,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
            ),
            weight_format=weight_format,
            unfinalized=unfinalized,
        )
        adapter.warmup()
        for name, tensor in zip(names, adapter.kernel_weights()):
            getattr(layer, name).data = tensor
        self._adapter = adapter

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
        if self._adapter is None:
            raise RuntimeError("FlashInfer MoE-EP weights have not been processed")
        if not self._adapter.unfinalized:
            output.copy_(self._adapter(hidden_states, topk_ids, topk_weights))
            return
        rows, route_map = self._adapter.forward_unfinalized(
            hidden_states, topk_ids, topk_weights
        )
        num_tokens, top_k = topk_ids.shape
        if self._uses_post_gemm2_hook(num_tokens):
            # Every route is back on its token's rank: the map has no -1.
            self._run_post_gemm2_hook(
                UnfinalizedMoEOutput(
                    gemm2_permuted=rows,
                    expert_weights=topk_weights,
                    expanded_idx_to_permuted_idx=route_map,
                    route_major=True,
                    topk_ids=topk_ids,
                ),
                output,
            )
            return
        routes = rows.view(num_tokens, top_k, rows.shape[-1]).float()
        output.copy_((routes * topk_weights.float().unsqueeze(-1)).sum(dim=1))


def epilogue_from_quant_config(
    quant_config: FusedMoEQuantConfig,
) -> FlashInferMoeEpEpilogue:
    """Per-expert epilogue constants from the canonical quant config.

    The weight global scales (`g1_alphas`/`g2_alphas`) become the fc1/fc2
    alphas. Activations are quantized dynamically inside the megakernel, so on
    SM100/SM103 the checkpoint's input scales drop out; SM107 uses them
    (`sm107_nvfp4_epilogue`). MXFP4 checkpoints carry no global scales
    and keep the default epilogue. The alphas alias the layer's parameters, so
    EPLB permutations reach the kernel.
    """
    fc1_alpha, fc2_alpha = quant_config.g1_alphas, quant_config.g2_alphas
    if fc1_alpha is None and fc2_alpha is None:
        return FlashInferMoeEpEpilogue()
    assert fc1_alpha is not None and fc2_alpha is not None
    require_finite_positive_scales("g1_alphas", fc1_alpha)
    require_finite_positive_scales("g2_alphas", fc2_alpha)
    if fc1_alpha.dim() != 1 or fc2_alpha.dim() != 1:
        raise ValueError("the megakernel needs one weight global scale per expert")
    return FlashInferMoeEpEpilogue(
        fc1_alpha=fc1_alpha.float().contiguous(),
        fc2_alpha=fc2_alpha.float().contiguous(),
    )


def sm107_nvfp4_epilogue(
    epilogue: FlashInferMoeEpEpilogue,
    w13_input_scale: torch.Tensor | None,
    w2_input_scale: torch.Tensor | None,
) -> FlashInferMoeEpEpilogue:
    """NVFP4 epilogue of the SM107 megakernel from the checkpoint's activation
    scales.

    With unit norm constants small activations can underflow the E4M3 block scales.
    Tokens are quantized on their source rank, so the activation grid is the
    layer maximum over every EP rank. The alphas are scaled in place and keep
    aliasing the layer's weight global scales. Collective over the EP group:
    every EP rank must call it for the same MoE layers in the same order.
    """
    if w13_input_scale is None or w2_input_scale is None:
        raise ValueError(
            "the SM107 megakernel needs the checkpoint's NVFP4 activation input scales"
        )
    assert epilogue.fc1_alpha is not None and epilogue.fc2_alpha is not None
    amax = torch.stack((w13_input_scale.amax(), w2_input_scale.amax())).float()
    finite = torch.stack(
        (torch.isfinite(w13_input_scale).all(), torch.isfinite(w2_input_scale).all())
    )
    amax = torch.where(finite, amax, torch.full_like(amax, math.inf))
    ep_group = get_ep_group()
    if ep_group.world_size > 1:
        torch.distributed.all_reduce(
            amax, op=torch.distributed.ReduceOp.MAX, group=ep_group.device_group
        )
    w13_amax, w2_amax = amax.tolist()
    if not (0.0 < w13_amax < math.inf and 0.0 < w2_amax < math.inf):
        raise ValueError(
            "the SM107 megakernel needs finite NVFP4 activation input scales with "
            f"a positive maximum per MoE layer over the EP group; got {w13_amax} "
            f"(w13) and {w2_amax} (w2); inf means a non-finite entry on some rank"
        )
    epilogue.fc1_alpha.mul_(w13_amax)
    epilogue.fc2_alpha.mul_(w2_amax)
    return FlashInferMoeEpEpilogue(
        input_norm_const=1.0 / w13_amax,
        fc1_alpha=epilogue.fc1_alpha,
        fc2_alpha=epilogue.fc2_alpha,
        fc1_norm_const=torch.full_like(epilogue.fc2_alpha, 1.0 / w2_amax),
    )
