# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE layers of the Nemotron-H draft pass with shared routing.

With `"moe_routing": "shared"` in the adapter's settings, all rows of a draft
block use one set of experts, which the draft pass selects from the layer's
router logits (`routing.py` in the SoloSpec method folder). The draft model
runs such a layer with a mixer of its own (`_MoEDraftMixer` in
`solospec_draft.py`): the layer's gate, then `SharedRoutingMoE`, which
selects the set and runs the layer's routed experts on it
(`RoutedExperts.forward_modular`) and the layer's shared expert, or both in
the fused kernels of `nvidia/solospec_fused_moe.py`. The target's layers are
unchanged.

`forward_modular` needs an expert kernel that takes the selected experts, so
with shared routing Nemotron-H builds its MoE layers with
`SoloSpecGroupedTopKRouter`, which asks the layer for such a kernel. The
target's own passes, verification included, then use that kernel too. A layer
that would otherwise get a kernel that selects the experts itself
(Nemotron-3.5-Super on SM100) thus verifies with another expert kernel than
without shared routing, also when its draft pass falls back to per-token
routing (`shared_routing_moe`).
"""

from typing import TYPE_CHECKING

import torch

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
    GroupedTopKRouter,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.gpu.spec_decode.solospec.routing import (
    SharedRouting,
    check_score_bias,
)

if TYPE_CHECKING:
    from ..nvidia.solospec_fused_moe import FusedMoEDraft, FusedMoEKernels
    from .model import NemotronHMoE

logger = init_logger(__name__)


class SoloSpecGroupedTopKRouter(GroupedTopKRouter):
    """The router of a Nemotron-H MoE layer whose draft pass uses shared
    routing. It routes as `GroupedTopKRouter` and asks the layer for an expert
    kernel that takes the selected experts, which the draft pass needs."""

    @property
    def supports_monolithic_kernels(self) -> bool:
        """False: a monolithic kernel selects the experts itself."""
        return False


def _num_slots(mixer: "NemotronHMoE", top_k: int) -> int | str:
    """The expert slots of each row that the layer's expert kernel takes
    when the draft pass gives each row `top_k` experts, or why the draft pass
    cannot run the layer with shared routing."""
    runner = mixer.experts
    router = runner.router
    quant_method = runner.routed_experts.quant_method
    if quant_method.is_monolithic:
        return "the expert kernel selects the experts itself"
    if not (
        isinstance(router, GroupedTopKRouter)
        and router.scoring_func == "sigmoid"
        and router.renormalize
        and router.e_score_correction_bias is not None
        and router.topk_group == router.num_expert_group
        and router.num_fused_shared_experts == 0
    ):
        return "the router is not top-k routing of sigmoid scores with a bias"
    if top_k > runner.moe_config.experts_per_token:
        return "a block has more experts than a token"
    if runner.moe_config.hidden_dim != mixer.moe_hidden_size:
        return "the expert kernel pads the hidden size"
    if quant_method.moe_kernel is None:
        return top_k
    experts = quant_method.moe_kernel.fused_experts
    fixed = getattr(experts, "topk", top_k)
    if fixed == top_k or (fixed > top_k and experts.skips_invalid_expert_ids()):
        return fixed
    return f"the {type(experts).__name__} kernel takes {fixed} experts for a token"


class SharedRoutingMoE:
    """The experts of a MoE layer in the draft pass: selects each draft
    block's set of experts from the router logits and runs the layer's routed
    experts on it, then the layer's shared expert, or both in `fused` kernels
    while their scratch holds the blocks. The custom op
    `solospec_nemotron_h_draft_moe` finds this object by `name` in the
    forward context."""

    def __init__(
        self,
        mixer: "NemotronHMoE",
        routing: SharedRouting,
        top_k: int,
        slots: int,
        vllm_config: VllmConfig,
        fused: "FusedMoEKernels | None" = None,
    ) -> None:
        runner = mixer.experts
        self.routed_experts = runner.routed_experts
        self.shared_experts = mixer.shared_experts
        self.routing = routing
        self.top_k = top_k
        self.num_slots = slots
        self.fused = fused
        self.bias = mixer.gate.e_score_correction_bias.data
        if routing.max_count > 0:
            check_score_bias(self.bias, runner.layer_name)
        quant_method = self.routed_experts.quant_method
        self.indices_dtype = quant_method.topk_indices_dtype or torch.int32
        self.name = f"{runner.layer_name}.solospec_draft_moe"
        vllm_config.compilation_config.static_forward_context[self.name] = self

    def __call__(
        self,
        hidden_states: torch.Tensor,
        routed_input: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The shared expert's output and the routed experts' output before
        the routed scale, as `MoERunner._forward_impl` gives them."""
        num_rows = router_logits.shape[0]
        fused = self.fused is not None and self.fused.fits(num_rows)
        topk_weights, topk_ids = self.routing.select(
            router_logits,
            self.bias,
            self.top_k,
            self.num_slots,
            torch.int32 if fused else self.indices_dtype,
            # The fused kernels read the experts of padding blocks too.
            None if fused else get_moe_padding_mask(num_rows),
        )
        if fused:
            assert self.fused is not None
            return self.fused(hidden_states, topk_weights, topk_ids)
        routed = self.routed_experts.forward_modular(
            routed_input, topk_weights, topk_ids
        )
        assert isinstance(routed, torch.Tensor)
        if self.shared_experts is None:
            return torch.zeros_like(hidden_states), routed
        return self.shared_experts(hidden_states), routed

    def refresh(self) -> None:
        """Re-derives the fused kernels' copies of the layer's weights after
        the target's weights are replaced, and checks the new score bias."""
        if self.routing.max_count > 0:
            check_score_bias(self.bias, self.name)
        if self.fused is not None:
            self.fused.refresh()


def refresh_draft_moe(vllm_config: VllmConfig) -> None:
    """Re-derives the copies of target weights of every MoE layer's draft
    experts (`SharedRoutingMoE.refresh`)."""
    for layer in vllm_config.compilation_config.static_forward_context.values():
        if isinstance(layer, SharedRoutingMoE):
            layer.refresh()


def _draft_moe(
    hidden_states: torch.Tensor,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    moe = get_forward_context().no_compile_layers[layer_name]
    return moe(hidden_states, routed_input, router_logits)


def _draft_moe_fake(
    hidden_states: torch.Tensor,
    routed_input: torch.Tensor,
    router_logits: torch.Tensor,
    layer_name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(hidden_states), torch.empty_like(routed_input)


direct_register_custom_op(
    op_name="solospec_nemotron_h_draft_moe",
    op_func=_draft_moe,
    fake_impl=_draft_moe_fake,
)


def shared_routing_moe(
    mixer: "NemotronHMoE",
    routing: SharedRouting,
    vllm_config: VllmConfig,
    fused: "FusedMoEDraft | None" = None,
) -> SharedRoutingMoE | None:
    """The draft pass's experts of this MoE layer with shared routing, or
    None (with a warning) if the layer cannot run them; the draft pass then
    routes the layer as the target does. With `fused`, the layer runs the
    fused kernels where they hold it."""
    # The layer makes its kernel's quantization settings before its first
    # pass, which may come after the first draft pass.
    mixer.experts.routed_experts._ensure_moe_quant_config_init()
    top_k = routing.top_k or mixer.experts.moe_config.experts_per_token
    slots = _num_slots(mixer, top_k)
    if isinstance(slots, str):
        logger.warning_once(
            "SoloSpec routes MoE layers in the draft pass as the target does, "
            "not with the adapter's shared routing: %s.",
            slots,
        )
        return None
    if routing.max_count > top_k:
        raise ValueError(
            f"SoloSpec moe_shared_reserved reserves {routing.max_count} places "
            f"of a set of {top_k} experts."
        )
    kernels = None
    if fused is not None and slots == top_k:
        kernels = fused.kernels(mixer, top_k)
    return SharedRoutingMoE(mixer, routing, top_k, slots, vllm_config, kernels)
