# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused expert-parallel MXFP8 MoE for GLM-5.4 DEP8 (ROCm, opt-in).

`VLLM_ROCM_FUSED_EP_MXFP8_MOE=1` (off by default) runs the routed experts of
a DP8 x EP8 deployment as one persistent kernel launch per rank:
quantization, dispatch to the expert owners, MXFP8 GEMM1 + SwiGLU, GEMM2 x
route weight, and the combine back to each token's rank all happen in that
launch (`fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8`). Compared with the
staged `allgather_reducescatter` path (all-gather, local experts,
reduce-scatter), it removes the collectives, the sort and the padding work.

The kernel is a cross-rank launch: every rank of the EP group must make
the same number of calls, in the same order, or all 8 GPUs spin forever.
Every decision here is therefore taken from values all ranks share:

* Static (identical config on every rank): the env switch, the
  deployment shape (DP == EP == 8, TP 1, 32 local of 256 experts, linear
  placement, no EPLB/LoRA/SP/PCP, SiLU), the `allgather_reducescatter`
  prepare/finalize (kept for the fallback).
* Once, at the first MoE call (the eager profile run, which every rank
  runs in lockstep): the expert map and the package import are checked
  locally, the results are AND-ed over the EP CPU group, and only then is
  the collective `ExpertParallel` created and warmed (every tier compiled,
  before any CUDA graph capture).
* Per call: `max(dp_metadata sizes) <= VLLM_ROCM_FUSED_EP_MXFP8_MOE_MAX_ROWS`
  (default 256). The DP sizes are the same host list on every rank (the
  staged AgRs path keys its collectives on it). Prefill and mixed steps
  above the bound take the staged path on every rank. Every rank sizes
  its tiles for at least the same max (`rows_hint`).

Idle ranks run DP dummy forwards with the same sizes, so they make the
same calls (their rows are padding, routed to -1 when
VLLM_MOE_SKIP_PADDING is on). MTP draft layers share the one
`ExpertParallel`. Captured graphs record the decision taken at capture
time with the capture's (equal) DP sizes, and DP ranks replay the same
graph each step. DBO steps take the staged path.
"""

from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)

# GLM-5.4 routed-expert shape the kernel is built for.
_H, _I, _EPR, _TOPK, _WORLD = 6144, 2048, 32, 8, 8


def fused_ep_requested() -> bool:
    return envs.VLLM_ROCM_FUSED_EP_MXFP8_MOE


def fused_w13_scale(w13_scale_row_major: torch.Tensor) -> torch.Tensor:
    """The kernel's w13 scale layout, from the checkpoint (row-major) e8m0
    scales `[32, 4096, 192]`. w13, w2 and w2 scales use the same bytes as the
    amd_kernels MXFP8 bridge, only the w13 scales need their own copy (so the
    weights are wrapped in place instead of `mxfp8_fused_ep_expert_weights`,
    which would copy all four)."""
    from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8.reference import (  # noqa: E501
        w13_scale_layout,
    )

    return w13_scale_layout(w13_scale_row_major.view(torch.uint8).contiguous())


def _static_reason(moe) -> str | None:
    """Why this deployment cannot use the fused kernel (None: it can). Pure
    config, so every rank gets the same answer."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    pc = moe.moe_parallel_config
    if not (pc.use_ep and pc.dp_size == _WORLD and pc.ep_size == _WORLD):
        return f"needs DP8 x EP8 (dp={pc.dp_size} ep={pc.ep_size} use_ep={pc.use_ep})"
    if pc.tp_size != 1 or pc.pcp_size != 1 or pc.is_sequence_parallel:
        return f"needs TP1 without SP/PCP (tp={pc.tp_size} pcp={pc.pcp_size})"
    if pc.all2all_backend != "allgather_reducescatter":
        return (
            f"needs all2all_backend=allgather_reducescatter (got {pc.all2all_backend})"
        )
    if pc.enable_eplb:
        return "EPLB is enabled"
    if moe.num_experts != _EPR * _WORLD or moe.num_local_experts != _EPR:
        got = f"{moe.num_experts}/{moe.num_local_experts}"
        return f"needs 256 experts / 32 local (got {got})"
    if moe.experts_per_token != _TOPK or moe.hidden_dim != _H:
        return "needs top-8 and hidden 6144"
    if moe.activation != MoEActivation.SILU:
        return f"needs SiLU (got {moe.activation})"
    if moe.is_lora_enabled or moe.has_bias:
        return "LoRA / bias not supported"
    return None


def attach_fused_ep(moe_kernel, moe, w13_scale_fused: torch.Tensor) -> None:
    """Attach the fused path to an amd_kernels MXFP8 modular kernel (called
    from weight post-processing, one layer at a time)."""
    reason = _static_reason(moe)
    if reason is not None:
        logger.warning_once(
            "VLLM_ROCM_FUSED_EP_MXFP8_MOE=1 ignored: %s; the staged MoE path stays.",
            reason,
        )
        return
    moe_kernel.fused_experts.fused_ep = FusedEpMxfp8Layer(w13_scale_fused)


class _Shared:
    """Process-wide state: the one `ExpertParallel` (all layers, MTP
    included) and the counters."""

    state = "new"  # new -> active | off
    ep: Any = None
    rank = -1
    max_rows = 0
    n_fused_eager = 0
    n_fused_captured = 0
    staged: dict[str, int] = {}


def _count_staged(reason: str, max_m: int) -> None:
    n = _Shared.staged.get(reason, 0) + 1
    _Shared.staged[reason] = n
    if n & (n - 1) == 0:  # 1, 2, 4, ...: a bounded log
        logger.info(
            "[fused_ep] EP rank %d: staged MoE fallback #%d (%s, max rows %d); "
            "fused calls so far: %d eager, %d captured.",
            _Shared.rank,
            n,
            reason,
            max_m,
            _Shared.n_fused_eager,
            _Shared.n_fused_captured,
        )


def _agree(ok: bool, group) -> bool:
    """AND over the EP CPU group (gloo)."""
    import torch.distributed as dist

    t = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item())


def _placement_reason(expert_map: torch.Tensor | None, rank: int) -> str | None:
    if expert_map is None:
        return "no expert map"
    want = torch.full((_EPR * _WORLD,), -1, dtype=torch.int64)
    want[rank * _EPR : (rank + 1) * _EPR] = torch.arange(_EPR)
    if torch.equal(expert_map.to("cpu", torch.int64), want):
        return None
    return "expert placement is not linear (rank r owns 32r..32r+31)"


def _init_shared(expert_map: torch.Tensor | None, make_weights) -> None:
    """Collective, at the first MoE call of every rank (the eager profile
    run). Local checks are agreed over the CPU group before any kernel-side
    collective starts, so a failed check switches every rank off together."""
    from vllm.distributed import get_ep_group

    g = get_ep_group()
    rank, world, cpu_group = g.rank_in_group, g.world_size, g.cpu_group
    dev = torch.device("cuda", torch.accelerator.current_device_index())
    _Shared.rank = rank
    _Shared.max_rows = envs.VLLM_ROCM_FUSED_EP_MXFP8_MOE_MAX_ROWS
    kw = dict(hidden=_H, inter=_I, top_k=_TOPK, experts_per_rank=_EPR)
    why = None
    try:
        from amd_kernels.moe import (
            mxfp8_expert_parallel,
            mxfp8_expert_parallel_blocker,
        )

        why = mxfp8_expert_parallel_blocker(
            rank, world, cpu_group, dev, **kw, max_tokens=_Shared.max_rows
        )
        if why is None and _Shared.max_rows < 1:
            why = f"VLLM_ROCM_FUSED_EP_MXFP8_MOE_MAX_ROWS={_Shared.max_rows} < 1"
        if why is None:
            why = _placement_reason(expert_map, rank)
        weights = make_weights() if why is None else None
    except Exception as e:  # noqa: BLE001 - reported, then agreed
        why = f"amd_kernels fused EP MoE unavailable: {e!r}"
    if not _agree(why is None, cpu_group):
        _Shared.state = "off"
        logger.warning(
            "[fused_ep] EP rank %d: fused EP MXFP8 MoE OFF (local reason: %s); "
            "every rank uses the staged path.",
            rank,
            why or "a peer rank failed its check",
        )
        return
    _Shared.ep = mxfp8_expert_parallel(
        rank, world, cpu_group, dev, **kw, max_tokens=_Shared.max_rows
    )
    _Shared.ep.warm_up(weights)
    _Shared.state = "active"
    logger.info(
        "[fused_ep] EP rank %d/%d: fused EP MXFP8 MoE ACTIVE (amd_kernels "
        "moe.mxfp8_expert_parallel, one launch per MoE call when max DP rows "
        "<= %d, else staged AgRs).",
        rank,
        world,
        _Shared.max_rows,
    )


def _dp_sizes() -> list[int] | None:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    dpm = get_forward_context().dp_metadata
    if dpm is None:
        return None
    if dpm.local_sizes is not None:
        return list(dpm.local_sizes)
    return [int(v) for v in dpm.num_tokens_across_dp_cpu.tolist()]


class FusedEpMxfp8Layer:
    """One MoE layer's fused-path handle (its w13 scales in kernel layout)."""

    def __init__(self, w13_scale_fused: torch.Tensor):
        self.w13_scale = w13_scale_fused

    def _weights(self, experts, w1: torch.Tensor, w2: torch.Tensor):
        from amd_kernels.moe.fused_ep_mxfp8_h6144_i2048_e32_top8_ranks8 import (
            ExpertWeights,
        )

        return ExpertWeights(w1, self.w13_scale, w2, experts.w2_scale_val)

    def maybe_apply(
        self,
        mk_impl,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor | None:
        """The routed-expert output `[m, 6144]`, reduced over the EP group, or
        None for the staged path. Every branch depends only on values all
        ranks share."""
        from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (  # noqa: E501
            MoEPrepareAndFinalizeNaiveDPEPModular,
        )
        from vllm.v1.worker.ubatching import dbo_enabled

        capturing = torch.cuda.is_current_stream_capturing()
        if _Shared.state == "new":
            if capturing:
                # Never reached (the profile run comes first); the same on
                # every rank because every rank runs the same sequence.
                _Shared.state = "off"
                logger.warning("[fused_ep] first MoE call is under capture: OFF")
            else:
                _init_shared(
                    expert_map,
                    lambda: self._weights(mk_impl.fused_experts, w1, w2),
                )
        if _Shared.state != "active":
            return None

        sizes = _dp_sizes()
        if sizes is None:
            _count_staged("no DP metadata", -1)
            return None
        max_m = max(sizes)
        if max_m > _Shared.max_rows:
            _count_staged(f"rows > {_Shared.max_rows}", max_m)
            return None
        if (
            dbo_enabled()
            or apply_router_weight_on_input
            or mk_impl.prepare_finalize.supports_async()
            or not isinstance(
                mk_impl.prepare_finalize, MoEPrepareAndFinalizeNaiveDPEPModular
            )
            or getattr(mk_impl.fused_experts, "_lora_context", None) is not None
        ):
            _count_staged("DBO / unsupported prepare", max_m)
            return None

        m = hidden_states.shape[0]
        if len(sizes) != _WORLD or sizes[_Shared.rank] != m:
            # The staged AgRs path asserts the same; a mismatch here would
            # desynchronise the ranks, so stop loudly.
            raise RuntimeError(
                f"fused EP MoE: local rows {m} != DP sizes {sizes}[{_Shared.rank}]"
            )
        x = hidden_states
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        # Every rank sizes its tiles for at least the largest DP rank's rows.
        out = _Shared.ep(
            x.contiguous(),
            None,
            self._weights(mk_impl.fused_experts, w1, w2),
            topk_weights,
            topk_ids,
            rows_hint=max_m,
        )
        if capturing:
            _Shared.n_fused_captured += 1
            if _Shared.n_fused_captured == 1:
                logger.info(
                    "[fused_ep] EP rank %d: first fused MoE call captured "
                    "(rows %d, max DP rows %d).",
                    _Shared.rank,
                    m,
                    max_m,
                )
        else:
            _Shared.n_fused_eager += 1
            n = _Shared.n_fused_eager
            if n & (n - 1) == 0:
                logger.info(
                    "[fused_ep] EP rank %d: fused MoE eager call #%d (rows %d, "
                    "max DP rows %d); staged fallbacks: %s.",
                    _Shared.rank,
                    n,
                    m,
                    max_m,
                    dict(_Shared.staged),
                )
        return out
