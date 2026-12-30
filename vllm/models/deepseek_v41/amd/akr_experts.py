# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `fused_ep8`: DeepSeek-V4.1-Flash's routed experts under EP8 as one
persistent amd_kernels launch per rank (MXFP8 quant, dispatch, GEMM1 with
clamped SwiGLU, GEMM2, combine), behind `DeepseekV4AiterMegaMoEExperts`
(`moe.prepare_expert_parallel`).

The kernel reads the tensors MegaMoE already holds (no copy, so EPLB's in-place
weight migration covers it too), and MegaMoE stays the fallback of every call.
Dispatch and combine are collective: the branch is decided on the DP-group
maximum row count of the step, so all EP ranks take the same one; above
`MAX_ROWS` rows per rank MegaMoE runs. The kernel runs MXFP8 activations, so it
takes layers whose MegaMoE runs MXFP4 ones only with
`kernel_config.amd_kernels.fused_ep8_under_mxfp4`: the row count then also picks
the activation format, alike on every rank. Building the expert-parallel context and
its warm-up are collectives too; both run at load on every rank in the same
order, before graph capture.
"""

from typing import Any

import torch

from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import dp_max_tokens
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.utils import refill_derived
from vllm.models.deepseek_v41.amd.akr_routes import (
    MAX_ROWS,
    ROUTES,
    decode_rows,
)

logger = init_logger(__name__)


class FusedEp8:
    """`DeepseekV4AiterMegaMoEExperts.akr` of one layer."""

    def __init__(self, ep, weights) -> None:
        self.ep = ep
        self.weights = weights


def serves(experts, m: int) -> bool:
    return (
        getattr(experts, "akr", None) is not None
        and decode_rows(m)
        and dp_max_tokens(m) <= MAX_ROWS
    )


def forward(
    experts,
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    x_quant: QuantizedActivation | None,
) -> torch.Tensor | None:
    m = hidden_states.shape[0]
    if not serves(experts, m):
        return None
    st = experts.akr
    x, x_scale = (
        (hidden_states, None) if x_quant is None else (x_quant.data, x_quant.scale)
    )
    return st.ep(
        x, x_scale, st.weights, topk_weights, topk_ids, rows_hint=dp_max_tokens(m)
    )


def _under_mxfp4() -> bool:
    """`kernel_config.amd_kernels.fused_ep8_under_mxfp4` of the current config."""
    from vllm.config import get_current_vllm_config_or_none

    cfg = get_current_vllm_config_or_none()
    return cfg is not None and cfg.kernel_config.amd_kernels.fused_ep8_under_mxfp4


# expert-parallel contexts of this process, by layer geometry
_contexts: dict[tuple[int, ...], Any] = {}


def post_load(model, draft: bool) -> None:
    """Attach the kernel to every eligible layer and build the expert-parallel
    context (collectives: same order on every rank, before graph capture)."""
    from vllm.distributed import get_ep_group
    from vllm.models.deepseek_v4.amd.mega_moe import DeepseekV4AiterMegaMoEExperts

    under_mxfp4 = _under_mxfp4()
    layers = []
    for experts in model.modules():
        if not isinstance(experts, DeepseekV4AiterMegaMoEExperts):
            continue
        if not experts._capacities:
            why = "not finalized"
        elif experts.fuse_shared_expert:
            why = "the shared expert is fused into the routed experts"
        elif experts.swiglu_limit not in (0.0, 10.0):
            why = f"SwiGLU limit {experts.swiglu_limit}"
        elif experts.quant != "a8w4" and not under_mxfp4:
            why = (
                f"{experts.quant} activations (fused_ep8 runs a8w4; "
                "amd_kernels.fused_ep8_under_mxfp4 allows it)"
            )
        else:
            why = None
            layers.append(experts)
        if why is not None:
            logger.info_once(
                "amd_kernels fused_ep8 off for %s: %s", experts.prefix, why
            )
    if not layers:
        if not draft:
            ROUTES.fail("fused_ep8", "no eligible MegaMoE layer")
        return
    from amd_kernels.moe import fused_ep_expert_weights, prepare_expert_parallel

    first = layers[0]
    key = (
        first.hidden_size,
        first.intermediate_size,
        first.top_k,
        first.num_local_experts,
    )
    if key not in _contexts:
        ep = get_ep_group()
        # every rank gets the same answer from the same (static) arguments
        _contexts[key] = prepare_expert_parallel(
            ep.rank_in_group,
            ep.world_size,
            ep.cpu_group,
            torch.device("cuda", torch.accelerator.current_device_index()),
            hidden=first.hidden_size,
            inter=first.intermediate_size,
            top_k=first.top_k,
            experts_per_rank=first.num_local_experts,
            max_tokens=MAX_ROWS,
        )
    ctx = _contexts[key]
    if isinstance(ctx, str):
        logger.info("amd_kernels fused_ep8: stock path (%s)", ctx)
        if not draft:
            ROUTES.fail("fused_ep8", ctx)
        return
    u8 = torch.uint8
    for experts in layers:
        # views of the MegaMoE tensors AITER already shuffled (no copy)
        weights = fused_ep_expert_weights(
            experts.w13_weight.data.view(u8),
            experts.w13_weight_scale.data.view(u8),
            experts.w2_weight.data.view(u8),
            experts.w2_weight_scale.data.view(u8),
            world=experts.ep_size,
            top_k=experts.top_k,
            hidden=experts.hidden_size,
            inter=experts.intermediate_size,
            shuffled=True,
        )
        refill_derived(experts, "akr", FusedEp8(ctx, weights))
    ctx.warm_up(first.akr.weights)
    logger.info(
        "amd_kernels fused_ep8 on %d layers%s",
        len(layers),
        f" (a8w4 up to {MAX_ROWS} rows per rank, a4w4 above)"
        if any(e.quant != "a8w4" for e in layers)
        else "",
    )
