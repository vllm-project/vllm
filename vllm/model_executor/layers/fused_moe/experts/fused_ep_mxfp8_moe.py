# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4 DP8 x EP8 on ROCm: dispatch, MXFP8 experts and combine of a MoE call
in one amd_kernels launch per rank.

The launch spans all 8 ranks: if one rank skips it, the others wait forever.
So the ranks agree at load whether to use it, and each call decides from the DP
sizes, which every rank knows.
"""

from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.aiter import row_major_weight
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.v1.worker.ubatching import dbo_enabled

logger = init_logger(__name__)

# Largest DP rank's rows up to which a call runs fused.
_MAX_ROWS = 256
# The same for the shared expert: with more rows it costs about 34 us in the
# launch instead of 6 us.
_SHARED_MAX_ROWS = 48

# Whether all ranks can run the launch. None: not asked yet.
_agreed: bool | None = None

# The launch, shared by all layers. The first MoE call creates it.
_launch: Any = None


def _launch_args() -> tuple[tuple, dict[str, int]]:
    group = get_ep_group()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    return (group.rank_in_group, 8, group.cpu_group, device), dict(
        hidden=6144, inter=2048, top_k=8, max_tokens=_MAX_ROWS
    )


def _agree() -> bool:
    """Collective over the EP group: whether all ranks can run the launch."""
    args, kwargs = _launch_args()
    rank, _, cpu_group, _ = args
    same_node = all(in_the_same_node_as(cpu_group))
    try:
        from amd_kernels.moe import mxfp8_expert_parallel_blocker

        reason = mxfp8_expert_parallel_blocker(*args, **kwargs)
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


def make_fused_ep(moe, layer) -> "FusedEpMxfp8Moe | None":
    """The fused path of `layer` (32 local experts, still in the checkpoint
    layout), or None if the deployment cannot use it."""
    global _agreed
    pc = moe.moe_parallel_config
    if (
        pc.dp_size != 8
        or pc.ep_size != 8
        or pc.all2all_backend != "allgather_reducescatter"
        or pc.enable_eplb
        or layer.expert_placement_strategy != "linear"
        or moe.experts_per_token != 8
        or moe.activation != MoEActivation.SILU
        or layer.apply_router_weight_on_input
    ):
        logger.info_once(
            "Fused EP MoE not used: it needs DP8 x EP8, allgather_reducescatter, "
            "linear expert placement without EPLB, and top-8 SiLU experts."
        )
        return None
    if _agreed is None:
        _agreed = _agree()
    return FusedEpMxfp8Moe(layer) if _agreed else None


def _fused_rows() -> int | None:
    """The largest DP rank's rows if this call runs fused, else None. The same on
    every rank."""
    dp_metadata = get_forward_context().dp_metadata
    # A forward has no DP sizes on any rank, or has them on all.
    if _launch is None or dp_metadata is None or dbo_enabled():
        return None
    rows = int(dp_metadata.num_tokens_across_dp_cpu.max())
    return rows if rows <= _MAX_ROWS else None


class FusedEpMxfp8Moe:
    """One layer's experts for the launch."""

    def __init__(self, layer):
        self.layer = layer
        self.weights: Any = None  # the experts and the shared expert
        self._with_shared = False
        self.router: Any = None
        self._routing: Any = None  # the launch that replaces the gate and router
        self._rows: tuple[torch.Tensor, torch.Tensor] | None = None
        from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import (
            reference,
        )

        # The staged path stores the other weights in this kernel's layout.
        self.w13_scale = reference.w13_scale_layout(
            layer.w13_weight_scale.data.view(torch.uint8).contiguous()
        )

    def bind_runner(self, runner) -> None:
        """Take over the routing and the shared expert of `runner`, after all
        weights are processed."""
        self._bind_routing(runner.gate, runner.router)
        self._bind_shared_expert(runner)

    def _bind_routing(self, gate, router) -> None:
        reason = "it needs a bf16 gate and sigmoid routing with bias over one group"
        if (
            gate.weight.dtype == torch.bfloat16
            and router.routing_method_type == RoutingMethodType.DeepSeekV3
            and router.num_expert_group == 1
        ):
            try:
                from amd_kernels.moe import prepare_expert_routing

                self._routing = prepare_expert_routing(
                    gate.weight.data,
                    router.e_score_correction_bias.data,
                    router.top_k,
                    router.routed_scaling_factor,
                    sort=False,
                )
            except (ImportError, TypeError) as e:  # no such entry, or no `sort`
                reason = str(e)
            else:
                if not isinstance(self._routing, str):
                    self.router = router
                    logger.info_once("One launch routes the fused EP MoE calls.")
                    return
                reason = self._routing
        logger.info_once("vLLM routes the fused EP MoE calls: %s.", reason)

    def _bind_shared_expert(self, runner) -> None:
        if self.weights is not None:
            return
        mlp = getattr(runner.shared_experts, "_layer", None)
        linears: list[Any] = [
            getattr(mlp, name, None) for name in ("gate_up_proj", "down_proj")
        ]
        if runner.routed_scaling_factor != 1.0 or any(
            getattr(linear, "weight_scale", None) is None
            or linear.weight_scale.shape != (n, k // 32)
            for linear, n, k in zip(linears, (4096, 6144), (6144, 2048))
        ):
            logger.info_once(
                "The shared expert stays out of the fused EP MoE: it is not row-major "
                "1x32 MXFP8, or the routed output is scaled."
            )
            return
        self.weights = self._weights().with_shared_expert(
            *(
                t
                for linear in linears
                for t in (row_major_weight(linear), linear.weight_scale.data)
            )
        )
        # A copy of the experts: point the staged path to it and free the old one.
        for param, new in (
            (self.layer.w13_weight, self.weights.w13),
            (self.layer.w2_weight, self.weights.w2),
            (self.layer.w2_weight_scale, self.weights.w2_scale),
        ):
            param.data = new[: param.numel()].view(param.dtype).view(param.shape)
        self.w13_scale = self.weights.w13_scale

    def _weights(self):
        if self.weights is not None:
            return self.weights
        from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import (
            ExpertWeights,
        )

        return ExpertWeights(
            self.layer.w13_weight.data,
            self.w13_scale,
            self.layer.w2_weight.data,
            self.layer.w2_weight_scale.data,
        )

    def _create_launch(self) -> Any:
        """Collective over the EP group."""
        from amd_kernels.moe import mxfp8_expert_parallel

        args, kwargs = _launch_args()
        shared = torch.tensor(self.weights is not None, dtype=torch.int32)
        dist.all_reduce(shared, op=dist.ReduceOp.MIN, group=get_ep_group().cpu_group)
        launch = mxfp8_expert_parallel(*args, **kwargs, shared_expert=bool(shared))
        weights = self._weights()
        launch.warm_up(weights if shared else weights.routed())
        logger.info(
            "EP rank %d: fused EP MoE active, %s the shared expert.",
            args[0],
            "with" if shared else "without",
        )
        return launch

    def takes_shared_expert(self) -> bool:
        """Whether the launch of this call also runs the shared expert."""
        rows = _fused_rows()
        self._with_shared = (
            rows is not None
            and rows <= _SHARED_MAX_ROWS
            and _launch.shared_expert
            and self.weights is not None
        )
        return self._with_shared

    def route(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The top-k weights and ids of a fused call, or None for the runner's
        gate and router. Keeps the MXFP8 rows for `maybe_apply`."""
        self._rows = None
        if (
            self.router is None
            or self.router.capture_fn is not None
            or self.router._routing_replay_out is not None
            or _fused_rows() is None
            or self._routing.blocker(hidden_states) is not None
        ):
            return None
        out = self._routing(hidden_states.contiguous())
        self._rows = out.codes, out.scales
        return out.topk_weights, out.topk_ids

    def maybe_apply(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        """The combined output of the routed experts (plus the shared expert if
        `takes_shared_expert`), or None (on every rank) for the staged path."""
        global _launch
        if _launch is None:  # the profile run, before any graph capture
            _launch = self._create_launch()
        rows = _fused_rows()
        if rows is None:
            return None
        # vLLM's routers leave CUDA graph and DP padding rows to the kernels on
        # this path; the launch skips rows without an expert.
        is_padding = get_moe_padding_mask(hidden_states.shape[0])
        if is_padding is not None:
            topk_ids = topk_ids.masked_fill(is_padding.unsqueeze(1), -1)
        x, x_scale = hidden_states.bfloat16().contiguous(), None
        if self._rows is not None:
            x, x_scale = self._rows
        elif _launch.shared_expert:  # then it takes MXFP8 rows only
            x, x_scale = mxfp8_e4m3_quantize(x)
        weights = self._weights()
        return _launch(
            x,
            x_scale,
            weights if self._with_shared else weights.routed(),
            topk_weights,
            topk_ids,
            rows_hint=rows,
        )
