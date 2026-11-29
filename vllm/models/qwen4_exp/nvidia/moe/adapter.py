# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM glue for the Qwen4 MoE megakernel (`--moe-backend qwen4_mega_moe`).

The megakernel takes vLLM's top-k routing, dispatches the bf16 tokens to the
expert ranks, runs the local NVFP4 experts and combines the weighted outputs,
so it is paired with a pass-through prepare/finalize. All MoE layers of an EP
group share one workspace; each layer only brings its weights.
"""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING

import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

from .deployment import SUPPORTED_CAPABILITIES
from .layout import EP_SIZES, HIDDEN, INTER, NUM_EXPERTS, TOPK

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    from .runtime import Qwen4MegaMoEWeights, Qwen4MegaMoEWorkspace

# Layer parameter behind each per-expert tensor the megakernel reads.
_KERNEL_PARAMS = (
    ("w13", "w13_weight"),
    ("w13_sf", "w13_weight_scale"),
    ("w2", "w2_weight"),
    ("w2_sf", "w2_weight_scale"),
    ("fc1_alpha", "w13_weight_scale_2"),
    ("fc2_alpha", "w2_weight_scale_2"),
)

_warmed_up: weakref.WeakSet[Qwen4MegaMoEWorkspace] = weakref.WeakSet()


def supports_current_device() -> bool:
    capability = current_platform.get_device_capability()
    return capability is not None and (
        (capability.major, capability.minor) in SUPPORTED_CAPABILITIES
    )


def qwen4_mega_moe_unsupported_reasons(moe: FusedMoEConfig) -> tuple[str, ...]:
    """Deployment constraints of the megakernel beyond the framework's checks.

    The kernel is specialized for the routed experts of Qwen3.8-Flash-Next
    NVFP4 on 2, 4 or 8 expert-parallel ranks.
    """
    parallel = moe.moe_parallel_config
    unsupported: list[str] = []
    if moe.hidden_dim != HIDDEN:
        unsupported.append(f"hidden size {moe.hidden_dim} (needs {HIDDEN})")
    if moe.intermediate_size_per_partition != INTER:
        unsupported.append(
            f"intermediate size {moe.intermediate_size_per_partition} (needs {INTER})"
        )
    if moe.num_experts != NUM_EXPERTS:
        unsupported.append(f"{moe.num_experts} experts (needs {NUM_EXPERTS})")
    if moe.experts_per_token != TOPK:
        unsupported.append(f"top-{moe.experts_per_token} routing (needs top-{TOPK})")
    if parallel.ep_size not in EP_SIZES:
        unsupported.append(f"expert parallel size {parallel.ep_size} (needs 2, 4 or 8)")
    if not parallel.use_passthrough_all2all:
        unsupported.append(f"all2all backend {parallel.all2all_backend}")
    if moe.in_dtype != torch.bfloat16:
        unsupported.append(f"activation dtype {moe.in_dtype}")
    if moe.has_bias:
        unsupported.append("expert bias")
    if moe.swiglu_limit is not None:
        unsupported.append("SwiGLU clamp")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        unsupported.append("custom SwiGLU alpha or beta")
    if moe.skip_final_all_reduce:
        unsupported.append("skip_final_all_reduce")

    vllm_config = get_current_vllm_config()
    if vllm_config.weight_transfer_config is not None:
        unsupported.append("runtime weight transfer")
    if vllm_config.parallel_config.enable_dbo:
        unsupported.append("dual batch overlap")
    return tuple(unsupported)


def validate_qwen4_mega_moe_layer(layer: RoutedExperts) -> None:
    """The kernel routes global expert `e` to EP rank `e // local experts`."""
    if layer.expert_map_manager.placement_strategy != "linear":
        raise ValueError(
            f"{layer.moe_config.moe_backend} requires contiguous linear "
            "expert placement"
        )
    if layer.apply_router_weight_on_input:
        raise ValueError(
            f"{layer.moe_config.moe_backend} applies the router weights in the "
            "combine and does not support apply_router_weight_on_input"
        )


def qwen4_mega_moe_weights(
    layer: torch.nn.Module, quant_config: FusedMoEQuantConfig
) -> Qwen4MegaMoEWeights:
    """The layer's local experts as the megakernel reads them.

    The oracle prepared them like `FLASHINFER_CUTEDSL`: w13 reordered to
    [up; gate] and interleaved in groups of 64 rows, block scales swizzled with
    MMA-layout views in the quant config, and the input scales reduced to one
    value shared by all experts, so every EP rank quantizes its tokens with the
    global scale the expert ranks dequantize with. The alphas already include
    the input scales. Every per-expert tensor aliases its layer parameter, so
    EPLB permutations reach the kernel.
    """
    from .runtime import Qwen4MegaMoEWeights

    a1_gscale, a2_gscale = quant_config.a1_gscale, quant_config.a2_gscale
    assert a1_gscale is not None and a2_gscale is not None
    weights = Qwen4MegaMoEWeights(
        w13=layer.w13_weight.data,
        w13_sf=quant_config.w1_scale,
        w2=layer.w2_weight.data,
        w2_sf=quant_config.w2_scale,
        fc1_alpha=quant_config.g1_alphas,
        fc2_alpha=quant_config.g2_alphas,
        a1_gscale=a1_gscale.reshape(-1)[:1],
        a2_gscale=a2_gscale.reshape(-1)[:1],
    )
    for name, param_name in _KERNEL_PARAMS:
        tensor = getattr(weights, name)
        if tensor is None or tensor.data_ptr() != getattr(layer, param_name).data_ptr():
            raise ValueError(
                f"the megakernel's {name} must alias layer.{param_name} (EPLB)"
            )
    for name in ("fc1_alpha", "fc2_alpha", "a1_gscale", "a2_gscale"):
        tensor = getattr(weights, name)
        if tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError(f"the megakernel needs a contiguous fp32 {name}")
    return weights


_last_dp_max: tuple[weakref.ref[torch.Tensor], int] | None = None


def _max_dp_tokens(num_tokens_across_dp: torch.Tensor) -> int:
    """`int(num_tokens_across_dp.max())`, once for all the layers of a
    forward: the tensor is built per forward."""
    global _last_dp_max
    if _last_dp_max is None or _last_dp_max[0]() is not num_tokens_across_dp:
        _last_dp_max = (
            weakref.ref(num_tokens_across_dp),
            int(num_tokens_across_dp.max()),
        )
    return _last_dp_max[1]


class Qwen4MegaMoELayer:
    """One MoE layer on the EP group's shared megakernel workspace."""

    def __init__(self, moe: FusedMoEConfig, weights: Qwen4MegaMoEWeights) -> None:
        from .runtime import get_workspace

        self._workspace = get_workspace(
            get_ep_group().device_group, moe.max_num_tokens, weights.w13.device
        )
        self._workspace.bind(weights)
        self._weights = weights
        self._sp_size = moe.moe_parallel_config.sp_size

    @property
    def workspace(self) -> Qwen4MegaMoEWorkspace:
        return self._workspace

    def num_tokens_hint(self, num_tokens: int) -> int:
        """Token count that selects the kernel variants.

        Dispatch and combine are collective, so every EP rank must pick the
        same variants: take the largest step over the DP ranks.
        """
        if is_forward_context_available():
            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                max_dp_tokens = _max_dp_tokens(dp_metadata.num_tokens_across_dp_cpu)
                return cdiv(max_dp_tokens, self._sp_size)
        return num_tokens

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        if num_tokens_hint is None:
            num_tokens_hint = self.num_tokens_hint(hidden_states.shape[0])
        return self._workspace.run(
            self._weights,
            hidden_states,
            topk_ids.to(torch.int32).contiguous(),
            topk_weights,
            output,
            num_tokens_hint=num_tokens_hint,
        )

    @torch.inference_mode()
    def warmup(self) -> None:
        """Compile every kernel variant before graph capture.

        A collective call, made once per workspace: the kernels compile on
        first use per variant, independently of the layer weights.
        """
        workspace = self._workspace
        if workspace in _warmed_up:
            return
        device = self._weights.w13.device
        hidden_states = torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device=device)
        topk_ids = (
            torch.arange(TOPK, dtype=torch.int32, device=device)
            .mul_(NUM_EXPERTS // TOPK)
            .view(1, TOPK)
        )
        topk_weights = torch.full(
            (1, TOPK), 1.0 / TOPK, dtype=torch.float32, device=device
        )
        output = torch.empty_like(hidden_states)
        for hint in workspace.warmup_hints():
            self(hidden_states, topk_ids, topk_weights, output, num_tokens_hint=hint)
        torch.accelerator.synchronize()
        _warmed_up.add(workspace)
