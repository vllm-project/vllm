# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP8 x EP8 MXFP8 MoE on ROCm (hidden 6144, intermediate 2048, 32 experts per
rank, top-8, e.g. GLM-5.x): dispatch, experts and combine of a MoE call in one
amd_kernels launch per rank.

The launch reads the AITER MXFP8 experts' preshuffled weights and scales as
they are: AITER's gate/up-interleaved layout is the launch's layout, so it
holds no copy of the weights. Calls it does not take run the AITER experts.

The launch spans all 8 ranks: if one rank skips it, the others wait forever.
So the ranks agree at load whether to use it, and each call decides from the DP
sizes, which every rank knows.
"""

from functools import cache
from typing import Any

import torch
import torch.distributed as dist

from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import AmdKernelsRoutes
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.fused_moe.self_dispatching import (
    max_num_tokens_across_dp,
)
from vllm.v1.worker.ubatching import dbo_enabled

logger = init_logger(__name__)

ROUTE = "fused_ep_mxfp8"
ROUTES = AmdKernelsRoutes("mxfp8_moe", (ROUTE,))

# Whether all ranks can run the launch. None: not asked yet.
_agreed: bool | None = None

# The launch, shared by all layers. The first MoE call creates it.
_launch: Any = None


def _launch_args() -> tuple[tuple, dict[str, int]]:
    group = get_ep_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    return (group.rank_in_group, 8, group.cpu_group, device), dict(
        hidden=6144, inter=2048, top_k=8
    )


def _agree() -> bool:
    """Collective over the EP group: whether all ranks can run the launch."""
    args, kwargs = _launch_args()
    rank, _, cpu_group, _ = args
    same_node = all(in_the_same_node_as(cpu_group))
    try:
        # The route's platform and package checks are per process: they vote.
        if not ROUTES.on(ROUTE):
            reason = "amd_kernels is not available"
        else:
            from amd_kernels.moe import mxfp8_expert_parallel_blocker

            # Any row count: each call asks for its own (`_takes`).
            reason = mxfp8_expert_parallel_blocker(*args, **kwargs, max_tokens=1)
    except Exception as e:  # the other ranks wait in the all_reduce
        reason = repr(e)
    if not same_node:
        reason = "the ranks are on several nodes"
    ok = torch.tensor(reason is None, dtype=torch.int32)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=cpu_group)
    if not ok:
        logger.warning(
            "EP rank %d: fused EP MoE not used: %s.", rank, reason or "peer rank"
        )
    return bool(ok)


@cache
def _takes(rows: int) -> bool:
    """Whether a call runs fused whose largest DP rank has `rows` rows. The
    same on every rank: amd_kernels decides it from the shapes."""
    from amd_kernels.moe import mxfp8_expert_parallel_blocker

    args, kwargs = _launch_args()
    return mxfp8_expert_parallel_blocker(*args, **kwargs, max_tokens=rows) is None


def make_fused_ep(moe, layer, experts) -> "FusedEpMxfp8Moe | None":
    """The fused path of `layer`, whose AITER MXFP8 `experts` hold its
    preshuffled weights, or None if the deployment cannot use it."""
    global _agreed
    # The user's switches are the same on every rank, so they skip the vote.
    cfg = get_current_vllm_config_or_none()
    akr = None if cfg is None else cfg.kernel_config.amd_kernels
    if akr is not None and ROUTE not in ROUTES.resolve(
        akr.enabled, akr.disabled_routes, available=True
    ):
        return None
    pc = moe.moe_parallel_config
    if (
        pc.dp_size != 8
        or pc.ep_size != 8
        or pc.all2all_backend != "allgather_reducescatter"
        or pc.enable_eplb
        or layer.expert_placement_strategy != "linear"
        or (moe.hidden_dim, moe.intermediate_size_per_partition) != (6144, 2048)
        or moe.num_local_experts != 32
        or moe.experts_per_token != 8
        or moe.activation != MoEActivation.SILU
        # The launch returns bf16, the staged path the model dtype.
        or moe.in_dtype != torch.bfloat16
        # The launch has no SwiGLU clamp.
        or experts.quant_config.gemm1_clamp_limit is not None
        or layer.apply_router_weight_on_input
    ):
        logger.info_once(
            "Fused EP MoE not used: it needs a bf16 model on DP8 x EP8, "
            "allgather_reducescatter, linear expert placement without EPLB, and "
            "32 top-8 SiLU experts without a SwiGLU clamp per rank of hidden size "
            "6144 and intermediate size 2048."
        )
        return None
    if _agreed is None:
        _agreed = _agree()
    return FusedEpMxfp8Moe(layer, experts) if _agreed else None


class FusedEpMxfp8Moe:
    """One layer's experts for the launch."""

    def __init__(self, layer, experts):
        self.layer = layer
        self.experts = experts

    def _weights(self):
        from amd_kernels.moe import mxfp8_fused_ep_expert_weights

        return mxfp8_fused_ep_expert_weights(
            self.layer.w13_weight.data,
            self.experts.w1_scale_val,
            self.layer.w2_weight.data,
            self.experts.w2_scale_val,
            world=8,
            top_k=8,
            shuffled=True,
        )

    def _create_launch(self) -> Any:
        """Collective over the EP group."""
        from amd_kernels.moe import mxfp8_expert_parallel

        args, kwargs = _launch_args()
        launch = mxfp8_expert_parallel(*args, **kwargs)
        launch.warm_up(self._weights())
        logger.info("EP rank %d: fused EP MoE active.", args[0])
        return launch

    def maybe_apply(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """The combined output of the routed experts, or None (on every rank)
        for the staged path."""
        global _launch
        if _launch is None:  # the profile run, before any graph capture
            _launch = self._create_launch()
        # A forward has no DP sizes on any rank, or has them on all.
        rows = max_num_tokens_across_dp()
        if rows is None or dbo_enabled() or not _takes(rows):
            return None
        # vLLM's routers leave CUDA graph and DP padding rows to the kernels on
        # this path; the launch skips rows without an expert.
        is_padding = get_moe_padding_mask(hidden_states.shape[0])
        if is_padding is not None:
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        return _launch(
            hidden_states.bfloat16().contiguous(),
            None,
            self._weights(),
            topk_weights,
            topk_ids,
            rows_hint=rows,
        )
