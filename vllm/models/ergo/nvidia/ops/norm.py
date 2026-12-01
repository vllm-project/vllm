# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo sublayer boundary: shared-expert add, post-norm, gated residual mix and
the next projection's input norm in one kernel."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op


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
    HAS_BRANCH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size
    offs = row * hidden_size + cols
    if HAS_BRANCH:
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
    else:
        residual = tl.load(residual_ptr + offs, mask=mask, other=0.0)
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
        HAS_BRANCH=True,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=16,
    )


def _residual_norm_input_impl(
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    next_input: torch.Tensor,
) -> None:
    num_tokens, hidden_size = residual.shape
    if num_tokens == 0:
        return
    _residual_norm_kernel[(num_tokens,)](
        None,
        None,
        None,
        None,
        None,
        None,
        residual,
        next_weight,
        None,
        next_input,
        hidden_size,
        eps,
        HAS_SHARED=False,
        HAS_BRANCH=False,
        BLOCK=triton.next_power_of_2(hidden_size),
        num_warps=16,
    )


def _residual_norm_fake(*args, **kwargs) -> None:
    return None


direct_register_custom_op(
    op_name="ergo_residual_norm",
    op_func=_residual_norm_impl,
    mutates_args=["residual_out", "next_input"],
    fake_impl=_residual_norm_fake,
)
direct_register_custom_op(
    op_name="ergo_residual_norm_input",
    op_func=_residual_norm_input_impl,
    mutates_args=["next_input"],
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Ergo sublayer boundary, per row and in fp32:

    `branch = rms_norm(bf16(branch + bf16(shared / rms(shared) * shared_scale)))`
    (the shared term only when given), `residual = branch_coef * branch *
    post_weight + residual_coef * residual`, and the next projection input
    `bf16(rms_norm(residual) * next_weight)`.

    Returns:
        The new fp32 residual and the next projection input in `branch`'s
        dtype.

    """
    assert branch.is_contiguous() and residual.is_contiguous()
    assert shared is None or shared.is_contiguous()
    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(branch)
    torch.ops.vllm.ergo_residual_norm(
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


def residual_norm_input(
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    assert residual.is_contiguous()
    next_input = torch.empty(residual.shape, dtype=dtype, device=residual.device)
    torch.ops.vllm.ergo_residual_norm_input(residual, next_weight, eps, next_input)
    return next_input
