# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sublayer boundary: shared-expert add, post-norm, gated residual mix and
the next projection's input norm in one kernel."""

import os
from typing import Any

import torch

from vllm.distributed import get_tp_group
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.logger import init_logger
from vllm.model_executor.amd_kernels_routes import covered
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.ubatching import (
    dbo_current_ubatch_id,
    dbo_enabled,
    dbo_switch_to_comm_sync,
    dbo_yield_and_switch_from_comm_to_compute,
)

from ..akr_glue import step_rows

logger = init_logger(__name__)

_SDMA_COMMS: dict[int, Any] = {}


def init_sdma_comm(device: torch.device, hidden: int) -> None:
    """Initialize 0-CU 8-rank SDMA boundary communicator for DBO prefill."""
    if os.environ.get("VLLM_ROCM_ERGO_SDMA_PREFILL", "1") != "1":
        return
    tp = get_tp_group()
    if tp.world_size != 8 or hidden != 8192 or device.index in _SDMA_COMMS:
        return
    try:
        from ..ergo_sdma_boundary import ErgoSdmaBoundary8

        _SDMA_COMMS[device.index] = ErgoSdmaBoundary8(
            tp.rank_in_group, tp.cpu_group, device
        )
    except Exception as exc:
        logger.warning_once(
            "ErgoSdmaBoundary8 disabled (falling back to stock boundary): %s", exc
        )


def get_sdma_comm(device: torch.device) -> Any | None:
    return _SDMA_COMMS.get(device.index)


def sdma_dbo_active(tensor: torch.Tensor) -> bool:
    if not dbo_enabled("all-reduce-overlap"):
        return False
    sdma = _SDMA_COMMS.get(tensor.device.index)
    if sdma is None:
        return False
    m = tensor.shape[0]
    return (
        not torch.cuda.is_current_stream_capturing()
        and 64 <= m <= 8192
        and tensor.ndim == 2
        and tensor.shape[1] == 8192
    )


@triton.jit
def _residual_norm_kernel(
    branch_ptr,
    shared_ptr,
    shared_scale_ptr,
    post_weight_ptr,
    branch_coef_ptr,
    residual_coef_ptr,
    residual_ptr,
    next_weight_ptr,
    residual_out_ptr,
    next_input_ptr,
    hidden_size,
    eps,
    HAS_SHARED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    offs = row * hidden_size + cols
    branch = tl.load(branch_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SHARED:
        shared = tl.load(shared_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        shared_scale = tl.load(shared_scale_ptr + cols, mask=mask, other=0.0)
        rms = tl.sqrt(tl.sum(shared * shared, axis=0) / hidden_size + eps)
        shared = (shared / rms * shared_scale).to(tl.bfloat16).to(tl.float32)
        branch = (branch + shared).to(tl.bfloat16).to(tl.float32)
    post_weight = tl.load(post_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(branch * branch, axis=0) / hidden_size + eps)
    branch = branch * rstd * post_weight
    residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
    branch_coef = tl.load(branch_coef_ptr + cols, mask=mask, other=0.0)
    residual_coef = tl.load(residual_coef_ptr + cols, mask=mask, other=0.0)
    residual = branch_coef * branch + residual_coef * residual
    tl.store(residual_out_ptr + offs, residual, mask=mask)
    next_weight = tl.load(next_weight_ptr + cols, mask=mask, other=0.0)
    rstd = tl.rsqrt(tl.sum(residual * residual, axis=0) / hidden_size + eps)
    tl.store(
        next_input_ptr + offs,
        (residual * rstd * next_weight).to(next_input_ptr.dtype.element_ty),
        mask=mask,
    )


def _residual_norm_impl(
    branch: torch.Tensor,
    shared: torch.Tensor | None,
    shared_scale: torch.Tensor | None,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    residual_out: torch.Tensor,
    next_input: torch.Tensor,
) -> None:
    num_tokens, hidden_size = residual.shape
    if num_tokens == 0:
        return
    _residual_norm_kernel[(num_tokens,)](
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        residual_out,
        next_input,
        hidden_size,
        eps,
        HAS_SHARED=shared is not None,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=16,
    )


def _residual_norm_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_amd_residual_norm",
    op_func=_residual_norm_impl,
    mutates_args=["residual_out", "next_input"],
    fake_impl=_residual_norm_fake,
)


def residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    shared: torch.Tensor | None = None,
    shared_scale: torch.Tensor | None = None,
    next_input: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary, per row and in fp32:

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new fp32 residual and the next projection input in `branch`'s
        dtype (into `next_input` when given).

    """
    assert branch.is_contiguous() and residual.is_contiguous()
    assert shared is None or shared.is_contiguous()
    residual_out = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(branch)
    torch.ops.vllm.ergo_amd_residual_norm(
        branch,
        shared,
        shared_scale,
        post_weight,
        branch_coef,
        residual_coef,
        residual,
        next_weight,
        eps,
        residual_out,
        next_input,
    )
    return residual_out, next_input


class AllReduceBoundary:
    """A sublayer boundary whose branch (and shared expert output) arrive as
    TP partials: the `amd_kernels` fused all-reduce + boundary (route `route`,
    `comm.allreduce_residual_norm`) where it serves the step, else the stock
    all-reduces and `residual_norm`. One communicator per DBO micro-batch."""

    def __init__(self, route: str) -> None:
        self.route = route
        self.comms: list | None = None

    def __call__(
        self,
        branch: torch.Tensor,
        residual: torch.Tensor,
        post_weight: torch.Tensor,
        branch_coef: torch.Tensor,
        residual_coef: torch.Tensor,
        next_weight: torch.Tensor,
        eps: float,
        shared: torch.Tensor | None = None,
        shared_scale: torch.Tensor | None = None,
        next_input: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        args = (branch, residual, post_weight, branch_coef, residual_coef)
        args += (next_weight, eps, shared, shared_scale)
        if dbo_enabled("all-reduce-overlap"):
            sdma = _SDMA_COMMS.get(branch.device.index)
            if sdma is not None and sdma.can_handle(branch, residual):
                residual_out = torch.empty_like(residual)
                if next_input is None:
                    next_input = torch.empty_like(branch)
                dbo_switch_to_comm_sync("all-reduce-overlap")
                sdma.allreduce_residual_norm(
                    dbo_current_ubatch_id(),
                    branch,
                    residual,
                    post_weight,
                    branch_coef,
                    residual_coef,
                    next_weight,
                    eps,
                    shared,
                    shared_scale,
                    residual_out,
                    next_input,
                )
                dbo_yield_and_switch_from_comm_to_compute("all-reduce-overlap")
                return residual_out, next_input
            # Keep DBO comm/compute yield points symmetric if fallback runs.
            if self.comms and step_rows(branch.shape[0], shared is not None):
                from amd_kernels.norm import allreduce_residual_norm_blocker

                comm = self.comms[dbo_current_ubatch_id()]
                reason = allreduce_residual_norm_blocker(
                    comm, *args, next_input=next_input
                )
                if covered(self.route, reason):
                    dbo_switch_to_comm_sync("all-reduce-overlap")
                    out = comm.allreduce_residual_norm(*args, next_input=next_input)
                    dbo_yield_and_switch_from_comm_to_compute("all-reduce-overlap")
                    return out
            dbo_switch_to_comm_sync("all-reduce-overlap")
            branch = tensor_model_parallel_all_reduce(branch)
            if shared is not None:
                shared = tensor_model_parallel_all_reduce(shared)
            dbo_yield_and_switch_from_comm_to_compute("all-reduce-overlap")
            return residual_norm(
                branch,
                *args[1:7],
                shared=shared,
                shared_scale=shared_scale,
                next_input=next_input,
            )
        if self.comms and step_rows(branch.shape[0], shared is not None):
            from amd_kernels.norm import allreduce_residual_norm_blocker

            comm = self.comms[dbo_current_ubatch_id()]
            reason = allreduce_residual_norm_blocker(comm, *args, next_input=next_input)
            # amd_kernels route `ergo_boundary_attn` / `ergo_boundary_ffn`
            if covered(self.route, reason):
                return comm.allreduce_residual_norm(*args, next_input=next_input)
        branch = tensor_model_parallel_all_reduce(branch)
        if shared is not None:
            shared = tensor_model_parallel_all_reduce(shared)
        return residual_norm(
            branch,
            *args[1:7],
            shared=shared,
            shared_scale=shared_scale,
            next_input=next_input,
        )
