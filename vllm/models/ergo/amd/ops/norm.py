# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sublayer boundary: shared-expert add, post-norm, gated residual mix and
the next projection's input norm in one kernel."""

import torch

from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
from vllm.model_executor.amd_kernels_routes import covered
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

from ..akr_glue import MAX_ROWS, step_rows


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
    residual_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary, per row and in fp32:

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new fp32 residual (into `residual_out` when given) and the next
        projection input in `branch`'s dtype (into `next_input` when given).

    """
    assert branch.is_contiguous() and residual.is_contiguous()
    assert shared is None or shared.is_contiguous()
    if residual_out is None:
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
    all-reduces and `residual_norm`. Rows are independent, so a step over
    `MAX_ROWS` rows runs in slices of at most that many, each served as above:
    the fused call adds the partials in fp32, while a stock all-reduce that
    large leaves the custom all-reduce for RCCL, which rounds every hop to the
    partials' bf16. One communicator per DBO micro-batch."""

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
        residual_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m = branch.shape[0]
        if self.comms and m > MAX_ROWS:
            if residual_out is None:
                residual_out = torch.empty_like(residual)
            if next_input is None:
                next_input = torch.empty_like(branch)
            for r in range(0, m, MAX_ROWS):
                rows = slice(r, r + MAX_ROWS)
                self(
                    branch[rows], residual[rows], post_weight, branch_coef,
                    residual_coef, next_weight, eps,
                    shared=None if shared is None else shared[rows],
                    shared_scale=shared_scale, next_input=next_input[rows],
                    residual_out=residual_out[rows],
                )  # fmt: skip
            return residual_out, next_input
        args = (branch, residual, post_weight, branch_coef, residual_coef)
        args += (next_weight, eps, shared, shared_scale)
        outs = dict(next_input=next_input, residual_out=residual_out)
        if self.comms and step_rows(m, shared is not None):
            from amd_kernels.norm import allreduce_residual_norm_blocker

            comm = self.comms[dbo_current_ubatch_id()]
            reason = allreduce_residual_norm_blocker(comm, *args, **outs)
            # amd_kernels route `ergo_boundary_attn` / `ergo_boundary_ffn`
            if covered(self.route, reason):
                return comm.allreduce_residual_norm(*args, **outs)
        branch = tensor_model_parallel_all_reduce(branch)
        if shared is not None:
            shared = tensor_model_parallel_all_reduce(shared)
        return residual_norm(
            branch, *args[1:7], shared=shared, shared_scale=shared_scale, **outs
        )
