# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
    biased_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_output import UnfinalizedMoEOutput
from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
    UnquantizedMoeBackend,
    convert_to_unquantized_kernel_format,
    make_unquantized_moe_kernel,
    select_unquantized_moe_backend,
    unquantized_round_up_hidden_size_and_intermediate_size,
)
from vllm.model_executor.layers.fused_moe.runner.shared_experts import (
    SharedExperts,
)
from vllm.model_executor.utils import (
    is_weights_pre_processed,
    replace_parameter,
    set_weight_attrs,
    storage_view,
)
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts


def _repad_in_own_storage(weight: torch.Tensor, num_pad: int) -> torch.Tensor:
    """`weight` padded by `num_pad` elements per row in the storage cold-start
    padding allocated for it, keeping `data_ptr`; `weight` itself if its
    storage is not exactly that allocation."""
    padded_numel = math.prod(weight.shape[:-1]) * (weight.shape[-1] + num_pad)
    storage = weight.untyped_storage()
    if (
        not weight.is_contiguous()
        or weight.storage_offset() != 0
        or storage.nbytes() != padded_numel * weight.element_size()
    ):
        return weight
    padded = F.pad(weight, (0, num_pad), "constant", 0)[..., :-num_pad]
    view = storage_view(storage, 0, tuple(padded.shape), padded.stride(), weight.dtype)
    view.copy_(padded)
    # No `empty_cache()`: the next layer reuses the temporary, and memory freed
    # to the driver here delays the KV cache's wake-up after the reload.
    return view


# --8<-- [start:unquantized_fused_moe]
@CustomOp.register("unquantized_fused_moe")
class UnquantizedFusedMoEMethod(FusedMoEMethodBase, CustomOp):
    """MoE method without quantization."""

    # --8<-- [end:unquantized_fused_moe]

    def __init__(self, moe: FusedMoEConfig):
        super().__init__(moe)
        self.unquantized_backend, self.experts_cls = select_unquantized_moe_backend(
            moe_config=self.moe,
        )
        # MoonEP replaces the named parameters with its [E+B] gate/down
        # split and keeps the up projection outside the parameter registry,
        # so a pre-processed (e.g. ipc_cache) load cannot reconstruct it.
        self.supports_pre_processed_weights = (
            self.unquantized_backend != UnquantizedMoeBackend.MOONEP
        )

    @property
    def supports_eplb(self) -> bool:
        return True

    @property
    def supports_expert_substitution(self) -> bool:
        return True

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        unpadded_intermediate = self.moe.intermediate_size_per_partition_unpadded
        assert unpadded_intermediate is not None
        if self.moe.is_act_and_mul:
            w13_up_dim = 2 * intermediate_size_per_partition
        else:
            w13_up_dim = intermediate_size_per_partition
        unpadded_hidden = self.moe.hidden_dim_unpadded
        assert unpadded_hidden is not None
        unpadded_up = unpadded_intermediate * (2 if self.moe.is_act_and_mul else 1)
        # Fused gate_up_proj (column parallel)
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                w13_up_dim,
                hidden_size,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        w13_weight.weight_loader_numel = num_experts * unpadded_up * unpadded_hidden
        if self.moe.has_bias:
            w13_bias = torch.nn.Parameter(
                torch.zeros(num_experts, w13_up_dim, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w13_bias", w13_bias)
            set_weight_attrs(w13_bias, extra_weight_attrs)
            w13_bias.weight_loader_numel = num_experts * unpadded_up
        # down_proj (row parallel)
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)
        w2_weight.weight_loader_numel = (
            num_experts * unpadded_hidden * unpadded_intermediate
        )
        if self.moe.has_bias:
            w2_bias = torch.nn.Parameter(
                torch.zeros(num_experts, hidden_size, dtype=params_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w2_bias", w2_bias)
            set_weight_attrs(w2_bias, extra_weight_attrs)
            w2_bias.weight_loader_numel = num_experts * unpadded_hidden

    def maybe_roundup_sizes(
        self,
        hidden_size: int,
        intermediate_size_per_partition: int,
        act_dtype: torch.dtype,
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> tuple[int, int]:
        hidden_size, intermediate_size_per_partition = super().maybe_roundup_sizes(
            hidden_size,
            intermediate_size_per_partition,
            act_dtype,
            moe_parallel_config,
        )
        return unquantized_round_up_hidden_size_and_intermediate_size(
            self.unquantized_backend, hidden_size, intermediate_size_per_partition
        )

    def _maybe_pad_weight(self, weight: torch.Tensor) -> torch.Tensor:
        # Pad the weight tensor. This is an optimization on ROCm platform, which
        # can benefit from tensors located far enough from one another in memory.
        # Skip padding when EPLB is enabled because EPLB requires contiguous
        # weights for the view/rearrangement operations.
        # On weight updates (e.g. RL weight sync) CUDA graphs may have captured
        # the parameter addresses and strides, so a padded weight must keep
        # both. A layerwise reload writes into the padded layout in place,
        # which fails the row-stride check below (a padded row is never
        # 512-byte aligned). A direct reload views the parameter back to its
        # dense checkpoint layout on the padded storage: re-pad it there.
        is_weight_update = self.moe_kernel is not None  # type: ignore[has-type]
        if (
            envs.VLLM_ROCM_MOE_PADDING
            and current_platform.is_rocm()
            and not self.moe.moe_parallel_config.enable_eplb
            and weight.stride(-1) == 1
            and (weight.stride(-2) * weight.element_size()) % 512 == 0
        ):
            num_pad = 256 // weight.element_size()
            if is_weight_update:
                weight = _repad_in_own_storage(weight, num_pad)
            else:
                weight = F.pad(weight, (0, num_pad), "constant", 0)[..., :-num_pad]
                torch.accelerator.empty_cache()

        return weight

    def _setup_kernel(
        self,
        layer: "RoutedExperts",
        w13: torch.Tensor,
        w2: torch.Tensor,
    ) -> None:
        # Shuffle weights to runtime format.
        w13_new, w2_new = convert_to_unquantized_kernel_format(
            self.unquantized_backend,
            moe_config=layer.moe_config,
            w13_weight=w13,
            w2_weight=w2,
            layer=layer,
        )
        is_weight_update = self.moe_kernel is not None  # type: ignore[has-type]
        replace_parameter(layer, "w13_weight", w13_new)
        replace_parameter(layer, "w2_weight", w2_new)

        if not is_weight_update:
            # Setup moe kernel only on the first call. For the unquantized
            # method, moe_quant_config carries no quantized scales -- only
            # optional w{13,2}_bias references and SwiGLU gate params. Since
            # weight updates mutate those bias tensors in place, the kernel
            # does not need to be re-built.
            self._init_moe_kernel(layer)

            # No-op by default. Experts that need the layer itself for setup
            # convert_to_unquantized_kernel_format cannot express override
            # it: CPU prepacks into its grouped-gemm layout and captures the
            # router config; MoonEP picks up the [E+B] weight layout for
            # prefetch and the up projection.
            assert self.moe_kernel is not None
            self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def _init_moe_kernel(self, layer: "RoutedExperts") -> None:
        """Build the MoE kernel from the layer's current (shuffled) weights."""
        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.moe_quant_config is not None
        assert self.experts_cls is not None
        self.moe_kernel = make_unquantized_moe_kernel(
            quant_config=self.moe_quant_config,
            moe_config=self.moe,
            backend=self.unquantized_backend,
            experts_cls=self.experts_cls,
            routing_tables=layer._expert_routing_tables(),
        )

    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        super().process_weights_after_loading(layer)

        if is_weights_pre_processed():
            # Weights are already in runtime format; rebuild the kernel only.
            self._init_moe_kernel(layer)
            return

        # ROCm MoE padding changes the storage layout (same shape, larger
        # row stride), so it can only take effect by rebinding `.data` to the
        # padded storage; copying it back into the original storage would
        # silently drop it. `_maybe_pad_weight` returns its input whenever it
        # does not pad (other platforms, layerwise weight updates), so the
        # rebind is a no-op there; on a direct reload it re-pads in the
        # parameter's own storage, which keeps `data_ptr`.
        layer.w13_weight.data = self._maybe_pad_weight(layer.w13_weight.data)
        layer.w2_weight.data = self._maybe_pad_weight(layer.w2_weight.data)

        if self.unquantized_backend in [
            UnquantizedMoeBackend.TPU,
            UnquantizedMoeBackend.OOT,
        ]:
            # OOT handles internally.
            return

        else:
            self._setup_kernel(
                layer=layer,
                w13=layer.w13_weight,
                w2=layer.w2_weight,
            )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig:
        # SwiGLU/swigluoai gate params live on the layer; plumb them into the
        # quant config so the fused activation (e.g. swigluoai_uninterleave on
        # MiniMax-M3) receives gemm1_clamp_limit/alpha/beta.
        gemm1_alpha = getattr(layer, "swiglu_alpha", None)
        gemm1_beta = getattr(layer, "swiglu_beta", None)
        gemm1_clamp_limit = getattr(layer, "swiglu_limit", None)

        if self.moe.has_bias:
            return biased_moe_quant_config(
                layer.w13_bias,
                layer.w2_bias,
                gemm1_alpha=gemm1_alpha,
                gemm1_beta=gemm1_beta,
                gemm1_clamp_limit=gemm1_clamp_limit,
            )

        return FusedMoEQuantConfig.make(
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.forward(
            layer=layer,
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def forward_native(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        assert self.moe_kernel is not None
        return self.moe_kernel.apply(
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=layer.activation,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    def forward_cuda(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return self.forward_native(
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts,
            shared_experts_input,
        )

    def apply_monolithic(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor | UnfinalizedMoEOutput:
        assert self.is_monolithic
        assert self.moe_kernel is not None
        return self.moe_kernel.apply_monolithic(
            x,
            layer.w13_weight,
            layer.w2_weight,
            router_logits,
            activation=layer.activation,
            global_num_experts=layer.global_num_experts,
            expert_map=layer.expert_map,
            apply_router_weight_on_input=layer.apply_router_weight_on_input,
            num_expert_group=layer.num_expert_group,
            topk_group=layer.topk_group,
            e_score_correction_bias=layer.e_score_correction_bias,
            routed_scaling_factor=layer.routed_scaling_factor,
            routing_sink=layer.routing_sink,
        )
