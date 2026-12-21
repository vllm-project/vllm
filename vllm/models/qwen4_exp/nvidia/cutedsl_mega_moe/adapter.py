# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM glue for the Qwen4 MoE megakernel (`--moe-backend qwen4_mega_moe`).

The megakernel routes the tokens from the router logits (or takes vLLM's top-k
routing), dispatches the bf16 tokens to the expert ranks, runs the local NVFP4
experts and combines the weighted outputs, so it is paired with a pass-through
prepare/finalize. All MoE layers of an EP group share one workspace; each
layer only brings its weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_ep_group
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.self_dispatching import (
    max_num_tokens_across_dp,
    warmup_inputs,
)
from vllm.platforms import current_platform

from .deployment import SUPPORTED_CAPABILITIES
from .layout import HIDDEN, NUM_EXPERTS, TOPK

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    from .runtime import Qwen4MegaMoEWeights

# Layer parameter behind each per-expert tensor the megakernel reads.
_KERNEL_PARAMS = (
    ("w13", "w13_weight"),
    ("w13_sf", "w13_weight_scale"),
    ("w2", "w2_weight"),
    ("w2_sf", "w2_weight_scale"),
    ("fc1_alpha", "w13_weight_scale_2"),
    ("fc2_alpha", "w2_weight_scale_2"),
)


def supports_current_device() -> bool:
    capability = current_platform.get_device_capability()
    return capability is not None and (
        (capability.major, capability.minor) in SUPPORTED_CAPABILITIES
    )


def qwen4_mega_moe_unsupported_reasons(moe: FusedMoEConfig) -> tuple[str, ...]:
    """Layer features the megakernel lacks, and the pass-through all2all it
    needs.

    The deployment itself (geometry, quantization, parallelism, device) is
    checked once, while the config is resolved
    (`qwen4_mega_moe_deployment_unsupported_reasons`).
    """
    parallel = moe.moe_parallel_config
    unsupported: list[str] = []
    if not parallel.use_passthrough_all2all:
        unsupported.append(f"all2all backend {parallel.all2all_backend}")
    if moe.has_bias:
        unsupported.append("expert bias")
    if moe.swiglu_limit is not None:
        unsupported.append("SwiGLU clamp")
    if moe.swiglu_alpha is not None or moe.swiglu_beta is not None:
        unsupported.append("custom SwiGLU alpha or beta")
    if moe.skip_final_all_reduce:
        unsupported.append("skip_final_all_reduce")
    return tuple(unsupported)


def validate_qwen4_mega_moe_layer(layer: RoutedExperts) -> None:
    if layer.apply_router_weight_on_input:
        raise ValueError(
            f"{layer.moe_config.moe_backend} applies the router weights to the "
            "expert outputs and does not support apply_router_weight_on_input"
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
    if not weights.a1_gscale.item() > 0:
        raise ValueError("the megakernel needs a positive a1_gscale")
    return weights


class Qwen4MegaMoELayer:
    """One MoE layer on the EP group's shared megakernel workspace; `routes`:
    it runs on router logits (`route`) rather than top-k ids and weights."""

    def __init__(
        self, moe: FusedMoEConfig, weights: Qwen4MegaMoEWeights, routes: bool
    ) -> None:
        from .runtime import get_workspace

        self._workspace = get_workspace(
            get_ep_group().device_group, moe.max_num_tokens, weights.w13.device
        )
        self._weights = weights
        self._routes = routes

    def num_tokens_hint(self) -> int:
        """Token count that selects the kernel variants: the largest step over
        the DP ranks, which every EP rank agrees on."""
        max_dp_tokens = max_num_tokens_across_dp()
        if max_dp_tokens is None:
            raise RuntimeError(
                "qwen4_mega_moe needs the DP ranks' token counts from the forward "
                "context, or an explicit num_tokens_hint"
            )
        return max(max_dp_tokens, 1)  # the warmup starts at hint 1

    def __call__(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        if num_tokens_hint is None:
            num_tokens_hint = self.num_tokens_hint()
        return self._workspace.run(
            self._weights,
            hidden_states,
            topk_ids.to(torch.int32).contiguous(),
            topk_weights,
            output,
            num_tokens_hint=num_tokens_hint,
        )

    def route(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        output: torch.Tensor,
        num_tokens_hint: int | None = None,
    ) -> torch.Tensor:
        """Like `__call__`, but the kernels route each token from its bf16
        `router_logits` (softmax top-k, renormalized), and the DP padding rows
        get no experts. Returns the int32 top-k ids, valid until the next
        call."""
        m = hidden_states.shape[0]
        if num_tokens_hint is None:
            num_tokens_hint = self.num_tokens_hint()
        self._workspace.run(
            self._weights,
            hidden_states,
            None,
            None,
            output,
            num_tokens_hint=num_tokens_hint,
            router_logits=router_logits,
            padding=get_moe_padding_mask(m),
        )
        return self._workspace.topk_ids[:m]

    @torch.inference_mode()
    def warmup(self) -> None:
        """Compile every kernel variant of the layer's routing mode before
        graph capture.

        A collective call, made once per workspace and mode: the kernels
        compile on first use per variant, independently of the layer weights.
        """
        workspace = self._workspace
        if self._routes in workspace.warmed_up:
            return
        hidden_states, topk_ids, topk_weights = warmup_inputs(
            HIDDEN, NUM_EXPERTS, TOPK, self._weights.w13.device
        )
        # routed like `topk_ids`
        router_logits = torch.zeros(
            1, NUM_EXPERTS, dtype=torch.bfloat16, device=hidden_states.device
        ).index_fill_(1, topk_ids[0].long(), 1.0)
        output = torch.empty_like(hidden_states)
        for hint in workspace.warmup_hints():
            if self._routes:
                self.route(hidden_states, router_logits, output, hint)
            else:
                self(hidden_states, topk_ids, topk_weights, output, hint)
        torch.accelerator.synchronize()
        workspace.warmed_up.add(self._routes)
