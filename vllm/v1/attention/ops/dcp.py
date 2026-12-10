# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA DCP collective selection and direct symmetric-memory implementations."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import (
    WarmupIntRange,
    kernel_launcher,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.attention.backend import max_decode_query_len
from vllm.v1.attention.ops.cp_common import (
    DirectCPWorkspace,
    direct_cp_enabled,
    direct_cp_multicast_enabled,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.parallel_state import GroupCoordinator


# LSE/output combine


def _validate_dcp_empty_shard_args(
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> bool:
    """Validate the empty-shard mask inputs.

    Returns True when masking is requested, False when it is disabled. Raises on
    an inconsistent pair. Performs no device work so it is safe to call from a
    CUDA-graph-captured region.
    """
    if seq_lens is None and query_start_loc is None:
        return False
    if seq_lens is None or query_start_loc is None:
        raise ValueError("seq_lens and query_start_loc must be provided together")
    if (
        seq_lens.ndim != 1
        or query_start_loc.ndim != 1
        or query_start_loc.shape[0] != seq_lens.shape[0] + 1
    ):
        raise ValueError("query_start_loc must contain one boundary per sequence")
    return True


def mask_dcp_empty_shards_(
    lse: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> None:
    if not _validate_dcp_empty_shard_args(seq_lens, query_start_loc):
        return
    assert seq_lens is not None and query_start_loc is not None

    # A DCP rank can receive no local sequences during CUDA graph warmup even
    # though the padded LSE buffer still has rows. In that case every row is an
    # empty shard; avoid indexing the empty seq_lens tensor below.
    if seq_lens.shape[0] == 0:
        lse.fill_(float("-inf"))
        return

    row_indices = torch.arange(
        lse.shape[0], device=lse.device, dtype=query_start_loc.dtype
    )
    sequence_indices = torch.searchsorted(
        query_start_loc[1:], row_indices, right=True
    ).clamp_max(seq_lens.shape[0] - 1)
    empty_rows = (row_indices >= query_start_loc[-1]) | (
        seq_lens[sequence_indices] == 0
    )
    lse.masked_fill_(empty_rows[:, None], float("-inf"))


# AG + RS/AR implementation


class CorrectAttnCPOutKernel(VllmTritonJitKernel["CorrectAttnCPOutKernel.CompileKey"]):
    @dataclass(frozen=True)
    class CompileKey:
        output_dtype: torch.dtype
        lse_dtype: torch.dtype
        outputs_stride_b: int
        outputs_stride_h: int
        outputs_stride_d: int
        lses_stride_n: int
        lses_stride_b: int
        lses_stride_h: int
        lse_idx: int
        head_dim: int
        n_rounded: int
        is_base_e: bool

    @staticmethod
    @triton.jit
    def kernel(
        outputs_ptr,
        new_output_ptr,
        lses_ptr,
        vlse_ptr,
        outputs_stride_B,
        outputs_stride_H,
        outputs_stride_D,
        lses_stride_N,
        lses_stride_B,
        lses_stride_H,
        lse_idx,
        HEAD_DIM: tl.constexpr,
        N_ROUNDED: tl.constexpr,
        IS_BASE_E: tl.constexpr,
    ):
        """Apply the all-gathered lses to correct each local rank's attention
        output. we still need perform a cross-rank reduction to obtain the
        final attention output.

        Args:
            outputs_ptr (triton.PointerType):
                Pointer to input tensor of shape [ B, H, D ]
            lses_ptr (triton.PointerType):
                Pointer to input tensor of shape [ N, B, H ]
            new_output_ptr (triton.PointerType):
                Pointer to output tensor of shape [ B, H, D ]
            vlse_ptr (triton.PointerType):
                Pointer to output tensor of shape [ B, H ]
            outputs_stride_B (int): Batch stride of ``outputs_ptr``
            outputs_stride_H (int): Head stride of ``outputs_ptr``
            outputs_stride_D (int): Head-dim stride of ``outputs_ptr``
            lses_stride_N (int): Rank stride of ``lses_ptr``
            lses_stride_B (int): Batch stride of ``lses_ptr``
            lses_stride_H (int): Head stride of ``lses_ptr``
            lse_idx (int): Index of this rank's lse within the all-gathered tensor
            HEAD_DIM: Head dimension, as a constexpr
            N_ROUNDED: Rank count rounded to a power of two, as a constexpr
            IS_BASE_E: Whether the lses are natural-log based, as a constexpr

        """
        batch_idx = tl.program_id(axis=0).to(tl.int64)
        head_idx = tl.program_id(axis=1).to(tl.int64)
        d_offsets = tl.arange(0, HEAD_DIM)
        num_n_offsets = tl.arange(0, N_ROUNDED)

        # shape = [N]
        lse_offsets = (
            num_n_offsets * lses_stride_N
            + batch_idx * lses_stride_B
            + head_idx * lses_stride_H
        )

        # calc final lse
        lse = tl.load(lses_ptr + lse_offsets).to(tl.float32)
        lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
        lse_max = tl.max(lse, axis=0)
        lse_max = tl.where(lse_max == -float("inf"), 0, lse_max)
        lse -= lse_max
        if IS_BASE_E:
            lse_exp = tl.exp(lse)
            lse_acc = tl.sum(lse_exp, axis=0)
            lse = tl.log(lse_acc)
        else:
            lse_exp = tl.exp2(lse)
            lse_acc = tl.sum(lse_exp, axis=0)
            lse = tl.log2(lse_acc)
        lse += lse_max

        lse_offsets = batch_idx * lses_stride_B + head_idx * lses_stride_H
        tl.store(vlse_ptr + lse_offsets, lse)

        # shape = [D]
        output_offsets = (
            batch_idx * outputs_stride_B
            + head_idx * outputs_stride_H
            + d_offsets * outputs_stride_D
        )

        # correct output
        lse_offset = (
            lse_idx * lses_stride_N
            + batch_idx * lses_stride_B
            + head_idx * lses_stride_H
        )
        lse_tmp = tl.load(lses_ptr + lse_offset).to(tl.float32)
        lse_finally = lse_tmp - lse
        lse_finally = tl.where(
            (lse_finally != lse_finally) | (lse_finally == float("inf")),
            -float("inf"),
            lse_finally,
        )
        factor = tl.exp(lse_finally) if IS_BASE_E else tl.exp2(lse_finally)
        output = tl.load(outputs_ptr + output_offsets)
        output = output * factor
        output = tl.where(factor == 0.0, 0.0, output)

        tl.store(new_output_ptr + output_offsets, output)

    def dispatch(  # type: ignore[override]
        self,
        *,
        output_dtype: torch.dtype,
        lse_dtype: torch.dtype,
        num_tokens: int,
        num_heads: int,
        head_dim: int,
        n_rounded: int,
        lse_idx: int,
        is_base_e: bool,
    ) -> CompileKey:
        # Warm the contiguous [B, H, D] output and [N, B, H] LSE layouts used
        # by the production collective path. Runtime still forwards real
        # strides so unsupported layouts remain correct, but may compile on
        # first use under the JIT monitor.
        outputs_stride_d = 1
        outputs_stride_h = head_dim
        outputs_stride_b = num_heads * head_dim
        lses_stride_h = 1
        lses_stride_b = num_heads
        lses_stride_n = num_tokens * num_heads
        return self.CompileKey(
            output_dtype=output_dtype,
            lse_dtype=lse_dtype,
            outputs_stride_b=triton_scalar_specialization_rep(outputs_stride_b),
            outputs_stride_h=triton_scalar_specialization_rep(outputs_stride_h),
            outputs_stride_d=triton_scalar_specialization_rep(outputs_stride_d),
            lses_stride_n=triton_scalar_specialization_rep(lses_stride_n),
            lses_stride_b=triton_scalar_specialization_rep(lses_stride_b),
            lses_stride_h=triton_scalar_specialization_rep(lses_stride_h),
            lse_idx=triton_scalar_specialization_rep(lse_idx),
            head_dim=head_dim,
            n_rounded=n_rounded,
            is_base_e=is_base_e,
        )

    def get_warmup_keys(
        self,
        vllm_config: Any,
        *,
        output_dtype: torch.dtype | None = None,
        num_heads: int | None = None,
        head_dim: int | None = None,
        is_base_e: bool | tuple[bool, ...] = (False, True),
    ) -> list[CompileKey]:
        from vllm.model_executor.layers.attention.mla_attention import (
            get_mla_dims,
        )

        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        max_tokens = min(
            16,
            vllm_config.scheduler_config.max_num_batched_tokens,
        )
        hf_config = vllm_config.model_config.hf_config
        if num_heads is None:
            num_heads = (
                hf_config.num_attention_heads
                // vllm_config.parallel_config.tensor_parallel_size
            )
        if head_dim is None:
            head_dim = get_mla_dims(vllm_config.model_config).v_head_dim
        if output_dtype is None:
            output_dtype = vllm_config.model_config.dtype
        if dcp_world_size <= 1 or max_tokens <= 0 or num_heads <= 0:
            return []
        return self._trace_dispatch(self.dispatch)(
            output_dtype=output_dtype,
            lse_dtype=torch.float32,
            num_tokens=WarmupIntRange(1, max_tokens + 1),
            num_heads=num_heads,
            head_dim=head_dim,
            n_rounded=dcp_world_size,
            lse_idx=WarmupIntRange(0, dcp_world_size),
            is_base_e=is_base_e,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        output_ptr = TritonWarmupTensor(
            compile_key.output_dtype,
            shape=(1, 1, compile_key.head_dim),
            strides=(
                compile_key.outputs_stride_b,
                compile_key.outputs_stride_h,
                compile_key.outputs_stride_d,
            ),
        )
        lse_ptr = TritonWarmupTensor(
            compile_key.lse_dtype,
            shape=(compile_key.n_rounded, 1, 1),
            strides=(
                compile_key.lses_stride_n,
                compile_key.lses_stride_b,
                compile_key.lses_stride_h,
            ),
        )
        return dict(
            outputs=output_ptr,
            new_output=output_ptr,
            lses=lse_ptr,
            vlse=lse_ptr,
            lse_idx=compile_key.lse_idx,
            ctx=None,
            is_base_e=compile_key.is_base_e,
        )

    @kernel_launcher
    def __call__(
        self,
        outputs: torch.Tensor,
        new_output: torch.Tensor,
        lses: torch.Tensor,
        vlse: torch.Tensor,
        lse_idx: int,
        ctx: Any,
        *,
        is_base_e: bool,
    ) -> LaunchSpec:
        num_tokens, num_heads, head_dim = outputs.shape
        n_rounded = lses.shape[0]
        outputs_stride_b, outputs_stride_h, outputs_stride_d = outputs.stride()
        lses_stride_n, lses_stride_b, lses_stride_h = lses.stride()
        grid = (num_tokens, num_heads, 1)
        return grid, dict(
            outputs_stride_B=outputs_stride_b,
            outputs_stride_H=outputs_stride_h,
            outputs_stride_D=outputs_stride_d,
            lses_stride_N=lses_stride_n,
            lses_stride_B=lses_stride_b,
            lses_stride_H=lses_stride_h,
            HEAD_DIM=head_dim,
            N_ROUNDED=n_rounded,
            IS_BASE_E=is_base_e,
            _runtime_launcher=None if self._warming else ctx.call_kernel,
            # CPTritonContext caches the non-constexpr positional prefix; derive
            # its length so adding/reordering a kernel arg cannot silently
            # misalign the cached replay path.
            _runtime_launcher_arg_count=len(self.kernel.arg_names)
            - len(self.kernel.constexprs),
        )


class CPTritonContext:
    """The CPTritonContext is used to avoid recompilation of the Triton JIT."""

    def __init__(self):
        self.inner_kernel = None

    def call_kernel(self, kernel, grid, *regular_args, **const_args):
        if self.inner_kernel is None:
            self.inner_kernel = kernel[grid](*regular_args, **const_args)
        else:
            self.inner_kernel[grid](*regular_args)


def correct_attn_out(
    out: torch.Tensor,
    lses: torch.Tensor,
    cp_rank: int,
    ctx: CPTritonContext,
    is_lse_base_on_e: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Correct the attention output using the all-gathered lses.

    Args:
        out: Tensor of shape [ B, H, D ]
        lses: Tensor of shape [ N, B, H ]
        cp_rank: Current rank in the context-parallel group
        ctx: Triton context to avoid recompilation
        is_lse_base_on_e: Whether the lses use base e rather than base 2

    Returns:
        Tuple of (out, lse) with corrected attention and final log-sum-exp.

    """
    if ctx is None:
        ctx = CPTritonContext()

    # --- Normalize to 3D views ---
    if out.ndim == 4 and out.shape[1] == 1:
        out = out.squeeze(1)
    assert out.ndim == 3, f"expected out [B,H,D] or [B,1,H,D], got {tuple(out.shape)}"

    if lses.ndim == 4 and lses.shape[-1] == 1:
        lses = lses.squeeze(-1)
    if lses.ndim == 4 and lses.shape[1] == 1:
        lses = lses.squeeze(1)
    assert lses.ndim == 3, (
        f"expected lses [N,B,H] (optionally with a 1-sized extra dim), "
        f"got {tuple(lses.shape)}"
    )

    B, H, _ = out.shape

    # Strides after we normalized shapes to 3-D views.  The kernel computes
    # offsets for `vlse_ptr` using lses_stride_B/H, so the output buffer must
    # have the same B/H stride layout as a slice of `lses`.
    _, l_sB, l_sH = lses.stride()

    # Allocate LSE with the same B/H strides as `lses` so writes land correctly
    # even when `lses` is a non-contiguous view (e.g., 4-D to 3-D squeeze).
    lse = torch.empty_strided(
        (B, H), (l_sB, l_sH), device=lses.device, dtype=lses.dtype
    )

    _CORRECT_ATTN_CP_OUT_KERNEL(
        out,
        out,
        lses,
        lse,
        cp_rank,
        ctx,
        is_base_e=is_lse_base_on_e,
    )
    return out, lse


def _cp_lse_common(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    if cp_group.world_size == 1:
        return cp_attn_out

    if ctx is None:
        ctx = CPTritonContext()

    cp_attn_lse = cp_attn_lse.contiguous()
    mask_dcp_empty_shards_(cp_attn_lse, seq_lens, query_start_loc)
    lses = cp_group.all_gather(cp_attn_lse, dim=0).reshape(
        (cp_group.world_size,) + cp_attn_lse.shape
    )
    out, lse = correct_attn_out(
        cp_attn_out,
        lses,
        cp_group.rank_in_group,
        ctx,
        is_lse_base_on_e=is_lse_base_on_e,
    )
    return out, lse


def cp_lse_ag_out_rs(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    out, lse = _cp_lse_common(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        ctx=ctx,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    out = cp_group.reduce_scatter(out, dim=1)

    if return_lse:
        cp_num_heads = lse.shape[1] // cp_group.world_size
        cp_rank = cp_group.rank_in_group
        lse = lse[:, cp_num_heads * cp_rank : cp_num_heads * (cp_rank + 1)]
        return out, lse
    return out


def cp_lse_ag_out_ar(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e=True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
):
    """cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]
    """
    out, lse = _cp_lse_common(
        cp_attn_out,
        cp_attn_lse,
        cp_group,
        ctx=ctx,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    out = cp_group.all_reduce(out)

    if return_lse:
        return out, lse
    return out


# Standard A2A implementation


def _lse_weighted_combine(
    outputs: torch.Tensor,
    lses: torch.Tensor,
    return_lse: bool = False,
    is_lse_base_on_e: bool = True,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """CPU reference implementation for LSE-weighted combination.

    This is a pure PyTorch implementation used for testing and validation.

    Args:
        outputs: Partial attention outputs [N, B, H, D]
                 N = number of KV shards (ranks)
                 B = batch size (num_tokens)
                 H = number of heads per rank
                 D = head dimension
        lses: Log-sum-exp values [N, B, H]
        return_lse: If True, also return the global LSE
        is_lse_base_on_e: If True, LSE is base e; if False, base 2

    Returns:
        Combined output [B, H, D], and optionally global LSE [B, H]

    """
    N, B, H, D = outputs.shape

    # Handle NaN and inf in LSEs
    lses = torch.where(
        torch.isnan(lses) | torch.isinf(lses),
        torch.tensor(float("-inf"), device=lses.device, dtype=lses.dtype),
        lses,
    )

    # Compute max LSE for numerical stability
    lse_max, _ = lses.max(dim=0)  # [B, H]
    lse_max = torch.where(
        lse_max == float("-inf"),
        torch.zeros_like(lse_max),
        lse_max,
    )

    # Compute weights: softmax over the N dimension
    if is_lse_base_on_e:
        weights = torch.exp(lses - lse_max.unsqueeze(0))  # [N, B, H]
    else:
        weights = torch.pow(2.0, lses - lse_max.unsqueeze(0))  # [N, B, H]

    # Handle NaN weights
    weights = torch.where(torch.isnan(weights), torch.zeros_like(weights), weights)

    # Normalize weights
    weight_sum = weights.sum(dim=0, keepdim=True)  # [1, B, H]
    weights = weights / weight_sum.clamp(min=1e-10)  # [N, B, H]

    # Weighted combination: sum over N dimension
    weights = weights.unsqueeze(-1)
    outputs = torch.where(weights == 0, torch.zeros_like(outputs), outputs)
    result = (outputs * weights).sum(dim=0)  # [B, H, D]

    if return_lse:
        if is_lse_base_on_e:
            global_lse = torch.log(weight_sum.squeeze(0)) + lse_max  # [B, H]
        else:
            global_lse = torch.log2(weight_sum.squeeze(0)) + lse_max  # [B, H]
        return result, global_lse

    return result


def _dcp_a2a_lse_pack_dim(output_dtype: torch.dtype) -> int:
    bits = torch.finfo(output_dtype).bits
    if bits == 16:
        return 2
    if bits == 32:
        return 1
    raise ValueError(f"Cannot pack fp32 LSE into output dtype {output_dtype}.")


def _dcp_a2a_send_recv_buffers(
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Don't use the shared WorkspaceManager here. A FULL cudagraph bakes in the
    # buffer address at capture, but the workspace is growable and sized only to
    # the largest *captured* batch (the cudagraph capture cap). Any eager a2a
    # with a bigger batch regrows it, freeing that address and poisoning every
    # captured graph -> illegal memory access on replay. This bites the very
    # first request: the post-capture warmup runs an eager decode at
    # max_num_seqs (> the cap), so the graphs are already dangling before the
    # server is ready. torch.empty buffers instead live in the graph's private
    # pool and stay valid for its lifetime (as _dcp_a2a_unpack_combine and the
    # AG+RS combine path already rely on).
    return (
        torch.empty(shape, device=device, dtype=dtype),
        torch.empty(shape, device=device, dtype=dtype),
    )


# The batch size and the LSE layout (the attention backend's, e.g. a
# transposed [H, B] buffer) change from step to step; only scalar loads use
# them, so the kernel compiles once per NUM_SEQS_POW2 bucket instead of once
# per their alignments (see dcp_shardq.context.warm_up_dcp_fallback).
@triton.jit(
    do_not_specialize=["num_seqs", "row_offset", "lse_stride_B", "lse_stride_H"]
)
def _dcp_a2a_pack_send_kernel(
    out_ptr,
    lse_ptr,
    send_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_seqs,
    row_offset,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    lse_stride_B,
    lse_stride_H,
    send_stride_N,
    send_stride_B,
    send_stride_H,
    send_stride_D,
    N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    H_PER_RANK: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NUM_SEQS_POW2: tl.constexpr,
):
    # send_idx: row in this chunk's send buffer; batch_idx: row in the batch.
    send_idx = tl.program_id(0).to(tl.int64)
    batch_idx = send_idx + row_offset
    local_head_idx = tl.program_id(1).to(tl.int64)
    d_offsets = tl.arange(0, HEAD_DIM)

    # Empty-shard masking, fused in to avoid a separate per-layer pass over the
    # LSE. Rows that belong to a request with no local KV shard, and rows past
    # the end of the batch (CUDA-graph padding), must not contribute to the
    # combine, which the reduction achieves by giving them an LSE of -inf.
    row_is_empty = False
    if HAS_MASK:
        # searchsorted(query_start_loc[1:], batch_idx, right=True), i.e. the
        # number of request boundaries at or below this row.
        seq_offsets = tl.arange(0, NUM_SEQS_POW2)
        boundaries = tl.load(
            query_start_loc_ptr + 1 + seq_offsets,
            mask=seq_offsets < num_seqs,
            other=2**31 - 1,
        )
        seq_idx = tl.sum((boundaries <= batch_idx).to(tl.int32), axis=0)
        seq_idx = tl.minimum(seq_idx, num_seqs - 1)
        num_rows = tl.load(query_start_loc_ptr + num_seqs)
        seq_len = tl.load(seq_lens_ptr + seq_idx)
        row_is_empty = (batch_idx >= num_rows) | (seq_len == 0)

    for rank_idx in tl.static_range(N):
        src_head_idx = rank_idx * H_PER_RANK + local_head_idx
        send_base = (
            rank_idx * send_stride_N
            + send_idx * send_stride_B
            + local_head_idx * send_stride_H
        )

        out_offsets = (
            batch_idx * out_stride_B
            + src_head_idx * out_stride_H
            + d_offsets * out_stride_D
        )
        tl.store(
            send_ptr + send_base + d_offsets * send_stride_D,
            tl.load(out_ptr + out_offsets),
        )

        lse_val = tl.load(
            lse_ptr + batch_idx * lse_stride_B + src_head_idx * lse_stride_H
        ).to(tl.float32)
        if HAS_MASK:
            lse_val = tl.where(row_is_empty, -float("inf"), lse_val)
        if LSE_PACK_DIM == 1:
            tl.store(
                send_ptr + send_base + HEAD_DIM * send_stride_D,
                lse_val.to(send_ptr.dtype.element_ty),
            )
        else:
            lse_bits = lse_val.to(tl.uint32, bitcast=True)
            lo = (lse_bits & 0xFFFF).to(tl.uint16)
            hi = ((lse_bits >> 16) & 0xFFFF).to(tl.uint16)
            tl.store(
                send_ptr + send_base + HEAD_DIM * send_stride_D,
                lo.to(send_ptr.dtype.element_ty, bitcast=True),
            )
            tl.store(
                send_ptr + send_base + (HEAD_DIM + 1) * send_stride_D,
                hi.to(send_ptr.dtype.element_ty, bitcast=True),
            )


@triton.jit
def _dcp_a2a_unpack_combine_kernel(
    recv_ptr,
    out_ptr,
    out_lse_ptr,
    recv_stride_N,
    recv_stride_B,
    recv_stride_H,
    recv_stride_D,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    out_lse_stride_B,
    out_lse_stride_H,
    N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_BASE_E: tl.constexpr,
    RETURN_LSE: tl.constexpr,
    LSE_PACK_DIM: tl.constexpr,
):
    batch_idx = tl.program_id(0).to(tl.int64)
    head_idx = tl.program_id(1).to(tl.int64)
    d_offsets = tl.arange(0, HEAD_DIM)

    lse_max = -float("inf")
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        lse_max = tl.maximum(lse_max, lse_val)

    lse_max = tl.where(lse_max == -float("inf"), 0.0, lse_max)

    lse_sum = 0.0
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        if IS_BASE_E:
            lse_sum += tl.exp(lse_val - lse_max)
        else:
            lse_sum += tl.exp2(lse_val - lse_max)

    if IS_BASE_E:  # noqa: SIM108
        global_lse = tl.log(lse_sum) + lse_max
    else:
        global_lse = tl.log2(lse_sum) + lse_max

    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    for rank_idx in tl.static_range(N):
        recv_base = (
            rank_idx * recv_stride_N
            + batch_idx * recv_stride_B
            + head_idx * recv_stride_H
        )
        if LSE_PACK_DIM == 1:
            lse_val = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D).to(
                tl.float32
            )
        else:
            lo_raw = tl.load(recv_ptr + recv_base + HEAD_DIM * recv_stride_D)
            hi_raw = tl.load(recv_ptr + recv_base + (HEAD_DIM + 1) * recv_stride_D)
            lo = lo_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            hi = hi_raw.to(tl.uint16, bitcast=True).to(tl.uint32)
            lse_val = (lo | (hi << 16)).to(tl.float32, bitcast=True)
        lse_val = tl.where(
            (lse_val != lse_val) | (lse_val == float("inf")),
            -float("inf"),
            lse_val,
        )
        if IS_BASE_E:
            weight = tl.exp(lse_val - global_lse)
        else:
            weight = tl.exp2(lse_val - global_lse)
        weight = tl.where(weight != weight, 0.0, weight)
        partial = tl.load(recv_ptr + recv_base + d_offsets * recv_stride_D).to(
            tl.float32
        )
        partial = tl.where(weight == 0.0, 0.0, partial)
        acc += partial * weight

    final_offsets = (
        batch_idx * out_stride_B + head_idx * out_stride_H + d_offsets * out_stride_D
    )
    tl.store(out_ptr + final_offsets, acc)

    if RETURN_LSE:
        out_lse_offset = batch_idx * out_lse_stride_B + head_idx * out_lse_stride_H
        tl.store(out_lse_ptr + out_lse_offset, global_lse)


def _dcp_a2a_pack_send(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    send_buffer: torch.Tensor,
    world_size: int,
    h_per_rank: int,
    head_dim: int,
    lse_pack_dim: int,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    row_offset: int = 0,
) -> None:
    # Packs batch rows [row_offset, row_offset + send_buffer.shape[1]).
    # The empty-shard mask is fused into the pack kernel below rather than
    # applied as a separate pass: the mask is a pure function of seq_lens and
    # query_start_loc, which are identical for every MLA layer in a step, while
    # the eager form costs eight launch-bound kernels per layer.
    has_mask = _validate_dcp_empty_shard_args(seq_lens, query_start_loc)
    num_seqs = seq_lens.shape[0] if has_mask and seq_lens is not None else 0

    grid = (send_buffer.shape[1], h_per_rank, 1)
    _dcp_a2a_pack_send_kernel[grid](
        cp_attn_out,
        cp_attn_lse,
        send_buffer,
        seq_lens,
        query_start_loc,
        num_seqs,
        row_offset,
        cp_attn_out.stride(0),
        cp_attn_out.stride(1),
        cp_attn_out.stride(2),
        cp_attn_lse.stride(0),
        cp_attn_lse.stride(1),
        send_buffer.stride(0),
        send_buffer.stride(1),
        send_buffer.stride(2),
        send_buffer.stride(3),
        N=world_size,
        HEAD_DIM=head_dim,
        H_PER_RANK=h_per_rank,
        LSE_PACK_DIM=lse_pack_dim,
        HAS_MASK=has_mask,
        # Only the arange bound is a constexpr: num_seqs itself is a runtime
        # argument so the kernel specializes on at most log2(max_num_seqs)
        # variants instead of one per distinct batch size.
        NUM_SEQS_POW2=triton.next_power_of_2(max(num_seqs, 1)),
    )


def _dcp_a2a_unpack_combine(
    recv_buffer: torch.Tensor,
    head_dim: int,
    lse_pack_dim: int,
    return_lse: bool,
    is_lse_base_on_e: bool,
    out: torch.Tensor | None = None,
    out_lse: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # out / out_lse, when given, are views to write into (one chunk of rows).
    world_size, num_tokens, h_per_rank, _ = recv_buffer.shape
    if out is None:
        out = torch.empty(
            (num_tokens, h_per_rank, head_dim),
            device=recv_buffer.device,
            dtype=recv_buffer.dtype,
        )
    if out_lse is None:
        out_lse = torch.empty(
            (num_tokens, h_per_rank) if return_lse else (1, 1),
            device=recv_buffer.device,
            dtype=torch.float32 if return_lse else recv_buffer.dtype,
        )
    grid = (num_tokens, h_per_rank, 1)
    _dcp_a2a_unpack_combine_kernel[grid](
        recv_buffer,
        out,
        out_lse,
        recv_buffer.stride(0),
        recv_buffer.stride(1),
        recv_buffer.stride(2),
        recv_buffer.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out_lse.stride(0),
        out_lse.stride(1),
        N=world_size,
        HEAD_DIM=head_dim,
        IS_BASE_E=is_lse_base_on_e,
        RETURN_LSE=return_lse,
        LSE_PACK_DIM=lse_pack_dim,
    )
    if return_lse:
        return out, out_lse
    return out


def _dcp_a2a_pynccl_comm(cp_group: GroupCoordinator) -> PyNcclCommunicator | None:
    pynccl_comm = getattr(
        getattr(cp_group, "device_communicator", None), "pynccl_comm", None
    )
    if (
        envs.VLLM_DCP_A2A_USE_PYNCCL
        and pynccl_comm is not None
        and not pynccl_comm.disabled
    ):
        return pynccl_comm
    return None


def _dcp_a2a_exchange(
    send_buffer: torch.Tensor,
    recv_buffer: torch.Tensor,
    cp_group: GroupCoordinator,
) -> None:
    """All-to-all of packed [N, rows, H/N, D+pack] buffers over the DCP group."""
    world_size = cp_group.world_size
    pynccl_comm = _dcp_a2a_pynccl_comm(cp_group)
    if pynccl_comm is not None:
        sends = send_buffer.view(world_size, -1)
        recvs = recv_buffer.view(world_size, -1)
        pynccl_comm.group_start()
        for peer in range(world_size):
            pynccl_comm.send(sends[peer], peer)
            pynccl_comm.recv(recvs[peer], peer)
        pynccl_comm.group_end()
    else:
        work = dist.all_to_all_single(
            recv_buffer.view(-1),
            send_buffer.view(-1),
            group=cp_group.device_group,
            async_op=True,
        )
        work.wait()


def _dcp_a2a_lse_reduce_chunked(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    chunk: int,
    h_per_rank: int,
    lse_pack_dim: int,
    return_lse: bool,
    is_lse_base_on_e: bool,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    # Same result as the one-shot path: every row is combined on its own, so
    # splitting the rows changes nothing but the buffer size.
    world_size = cp_group.world_size
    B, _, D = cp_attn_out.shape
    out = torch.empty(
        (B, h_per_rank, D), device=cp_attn_out.device, dtype=cp_attn_out.dtype
    )
    out_lse = (
        torch.empty((B, h_per_rank), device=cp_attn_out.device, dtype=torch.float32)
        if return_lse
        else None
    )
    send_buffer, recv_buffer = _dcp_a2a_send_recv_buffers(
        (world_size, chunk, h_per_rank, D + lse_pack_dim),
        device=cp_attn_out.device,
        dtype=cp_attn_out.dtype,
    )
    needs_contiguous_tail = _dcp_a2a_pynccl_comm(cp_group) is None
    for r0 in range(0, B, chunk):
        rows = min(chunk, B - r0)
        send = send_buffer[:, :rows]
        recv = recv_buffer[:, :rows]
        if rows < chunk and needs_contiguous_tail:
            # The flat collective needs a contiguous buffer. PyNccl exchanges
            # contiguous per-peer views and can retain the larger leading stride.
            send = send.contiguous()
            recv = torch.empty_like(send)
        _dcp_a2a_pack_send(
            cp_attn_out,
            cp_attn_lse,
            send,
            world_size,
            h_per_rank,
            D,
            lse_pack_dim,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            row_offset=r0,
        )
        _dcp_a2a_exchange(send, recv, cp_group)
        _dcp_a2a_unpack_combine(
            recv,
            D,
            lse_pack_dim,
            return_lse,
            is_lse_base_on_e,
            out=out[r0 : r0 + rows],
            out_lse=out_lse[r0 : r0 + rows] if out_lse is not None else None,
        )
    if return_lse:
        return out, out_lse
    return out


def dcp_a2a_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: CPTritonContext | None = None,
    return_lse: bool = False,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Combine partial attention outputs across DCP ranks using All-to-All.

    The output and LSE are packed into a single output-dtype buffer, sent
    with one All-to-All, then unpacked and combined with exact LSE weighting.

    Args:
        cp_attn_out: [B, H, D] where B=num_tokens, H=total_heads, D=head_dim
        cp_attn_lse: [B, H] floating-point log-sum-exp values
        cp_group: GroupCoordinator for DCP communication
        ctx: CPTritonContext (unused, for signature compatibility)
        return_lse: If True, also return the combined global LSE
        is_lse_base_on_e: If True, LSE is base e; if False, base 2
        seq_lens: Local KV lengths. Empty shards contribute zero weight.
        query_start_loc: Cumulative query-token offsets for each request.

    Returns:
        Combined output [B, H/N, D] (head-scattered)
        If return_lse=True, also returns global_lse [B, H/N]

    """
    world_size = cp_group.world_size

    if world_size == 1:
        if return_lse:
            return cp_attn_out, cp_attn_lse
        return cp_attn_out

    B, H, D = cp_attn_out.shape
    if H % world_size != 0:
        raise ValueError(f"H={H} must be divisible by DCP world size {world_size}.")
    H_per_rank = H // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(cp_attn_out.dtype)

    # VLLM_ROCM_DCP_A2A_CHUNK_ROWS=C (eager only): combine C rows at a time, so
    # the two a2a buffers are [N, C, H/N, D+2] instead of [N, B, ...]. On a large
    # prefill they are ~1 GiB each and change size every step, which fragments
    # the caching allocator. A captured graph keeps the one-shot path.
    chunk = envs.VLLM_ROCM_DCP_A2A_CHUNK_ROWS
    if 0 < chunk < B and not torch.cuda.is_current_stream_capturing():
        return _dcp_a2a_lse_reduce_chunked(
            cp_attn_out,
            cp_attn_lse,
            cp_group,
            chunk,
            H_per_rank,
            lse_pack_dim,
            return_lse,
            is_lse_base_on_e,
            seq_lens,
            query_start_loc,
        )

    # An explicit row budget takes precedence over the streamed byte budget.
    if chunk <= 0:
        chunk_rows = _dcp_a2a_chunk_rows(
            world_size, H_per_rank, D + lse_pack_dim, cp_attn_out.element_size()
        )
        if 0 < 2 * chunk_rows < B and not torch.cuda.is_current_stream_capturing():
            # The streamed pipeline uses Torch distributed Work handles.
            # Keep explicit PyNccl selection on the bounded exchange path so
            # it does not initialize a second NCCL/RCCL communicator.
            reduce_chunked = (
                _dcp_a2a_lse_reduce_chunked
                if _dcp_a2a_pynccl_comm(cp_group) is not None
                else _dcp_a2a_lse_reduce_streamed
            )
            return reduce_chunked(
                cp_attn_out,
                cp_attn_lse,
                cp_group,
                chunk_rows,
                H_per_rank,
                lse_pack_dim,
                return_lse,
                is_lse_base_on_e,
                seq_lens,
                query_start_loc,
            )

    send_buffer, recv_buffer = _dcp_a2a_send_recv_buffers(
        (world_size, B, H_per_rank, D + lse_pack_dim),
        device=cp_attn_out.device,
        dtype=cp_attn_out.dtype,
    )

    _dcp_a2a_pack_send(
        cp_attn_out,
        cp_attn_lse,
        send_buffer,
        world_size,
        H_per_rank,
        D,
        lse_pack_dim,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )

    _dcp_a2a_exchange(send_buffer, recv_buffer, cp_group)

    return _dcp_a2a_unpack_combine(
        recv_buffer, D, lse_pack_dim, return_lse, is_lse_base_on_e
    )


@functools.cache
def _dcp_a2a_chunk_rows(
    world_size: int, h_per_rank: int, packed_dim: int, element_size: int
) -> int:
    """Rows per chunk of VLLM_DCP_A2A_CHUNK_MB of send buffer, or 0 if chunking
    is disabled.

    Batches larger than two chunks are combined through two fixed-size buffer
    pairs, so the transient no longer grows with the batch; smaller ones need
    no more memory unchunked. Chunks are a multiple of 16 rows so every chunk's
    slices keep the pointer alignment of the kernels warm_up_dcp_fallback
    compiles. CUDA graph capture always takes the unchunked path.
    """
    chunk_bytes = envs.VLLM_DCP_A2A_CHUNK_MB << 20
    if chunk_bytes <= 0:
        return 0
    row_bytes = world_size * h_per_rank * packed_dim * element_size
    return max(16, chunk_bytes // row_bytes // 16 * 16)


def _dcp_a2a_lse_reduce_streamed(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    chunk_rows: int,
    H_per_rank: int,
    lse_pack_dim: int,
    return_lse: bool,
    is_lse_base_on_e: bool,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """dcp_a2a_lse_reduce over chunks of `chunk_rows` tokens.

    Two send/recv pairs alternate so packing and unpacking overlap the
    neighbouring chunk's a2a. Reusing a pair for chunk i+2 is safe because its
    pack is enqueued after chunk i's wait, and its a2a after chunk i's unpack.
    """
    world_size = cp_group.world_size
    B, _, D = cp_attn_out.shape
    packed_dim = D + lse_pack_dim
    device, dtype = cp_attn_out.device, cp_attn_out.dtype
    out = torch.empty((B, H_per_rank, D), device=device, dtype=dtype)
    out_lse = torch.empty(
        (B, H_per_rank) if return_lse else (1, 1),
        device=device,
        dtype=torch.float32 if return_lse else dtype,
    )
    chunk_numel = world_size * chunk_rows * H_per_rank * packed_dim
    pairs = [
        _dcp_a2a_send_recv_buffers((chunk_numel,), device=device, dtype=dtype)
        for _ in range(2)
    ]
    starts = list(range(0, B, chunk_rows))

    def views(i: int) -> tuple[int, int, torch.Tensor, torch.Tensor]:
        start = starts[i]
        rows = min(chunk_rows, B - start)
        shape = (world_size, rows, H_per_rank, packed_dim)
        numel = world_size * rows * H_per_rank * packed_dim
        send, recv = pairs[i % 2]
        return start, rows, send[:numel].view(shape), recv[:numel].view(shape)

    def pack(i: int) -> None:
        start, rows, send, _ = views(i)
        _dcp_a2a_pack_send(
            cp_attn_out,
            cp_attn_lse,
            send,
            world_size,
            H_per_rank,
            D,
            lse_pack_dim,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
            row_offset=start,
        )

    def send(i: int):
        _, _, send_buf, recv_buf = views(i)
        return dist.all_to_all_single(
            recv_buf.view(-1),
            send_buf.view(-1),
            group=cp_group.device_group,
            async_op=True,
        )

    def unpack(i: int) -> None:
        start, rows, _, recv = views(i)
        _dcp_a2a_unpack_combine(
            recv,
            D,
            lse_pack_dim,
            return_lse,
            is_lse_base_on_e,
            out=out[start : start + rows],
            out_lse=out_lse[start : start + rows] if return_lse else out_lse,
        )

    pack(0)
    in_flight = send(0)
    for i in range(1, len(starts)):
        pack(i)
        in_flight.wait()
        nxt = send(i)
        unpack(i - 1)
        in_flight = nxt
    in_flight.wait()
    unpack(len(starts) - 1)
    if return_lse:
        return out, out_lse
    return out


# v_up-first DCP combine (ROCm, VLLM_ROCM_DCP_VUP_RS): every rank projects its
# partial latent output of all H heads with the full W_UV, so the cross-rank
# reduction runs on [T, H, V] (V=128) instead of the latent (L=512). Each rank
# scales its partial by its softmax weight over ranks, exp(lse_r - lse_global),
# and one IPC reduce-scatter along the head dim sums them and leaves this rank
# its own H/N heads, already v-projected.


@triton.jit(do_not_specialize=["num_rows", "num_seqs", "lse_stride_B", "lse_stride_H"])
def _dcp_vup_rs_mask_lse_kernel(
    lse_ptr,
    out_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_rows,
    num_seqs,
    lse_stride_B,
    lse_stride_H,
    H: tl.constexpr,
    H_POW2: tl.constexpr,
    HAS_MASK: tl.constexpr,
    NUM_SEQS_POW2: tl.constexpr,
):
    # out[t, h] = lse[t, h] as fp32, or -inf for rows of a request without a
    # local KV shard and for rows past the end of the batch (graph padding).
    # Same mask as _dcp_a2a_pack_send_kernel.
    t = tl.program_id(0).to(tl.int64)
    hs = tl.arange(0, H_POW2)
    hm = hs < H
    lse = tl.load(
        lse_ptr + t * lse_stride_B + hs * lse_stride_H, mask=hm, other=0.0
    ).to(tl.float32)
    if HAS_MASK:
        so = tl.arange(0, NUM_SEQS_POW2)
        bounds = tl.load(
            query_start_loc_ptr + 1 + so, mask=so < num_seqs, other=2**31 - 1
        )
        seq_idx = tl.sum((bounds <= t).to(tl.int32), axis=0)
        seq_idx = tl.maximum(tl.minimum(seq_idx, num_seqs - 1), 0)
        end_row = tl.load(query_start_loc_ptr + num_seqs)
        seq_len = tl.load(seq_lens_ptr + seq_idx, mask=num_seqs > 0, other=0)
        empty = (num_seqs == 0) | (t >= end_row) | (seq_len == 0)
        lse = tl.where(empty, -float("inf"), lse)
    lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
    tl.store(out_ptr + t * H + hs, lse, mask=hm)


@triton.jit
def _dcp_vup_rs_scale_kernel(
    v_ptr,
    lse_all_ptr,
    y_ptr,
    T,
    rank,
    N: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
    V: tl.constexpr,
    IS_BASE_E: tl.constexpr,
):
    # y[t, h, :] = v[t, h, :] * exp(lse_rank - logsumexp_r lse_r) over the
    # gathered, already masked lse_all [N, T, H]. Empty shards (-inf) weigh 0,
    # a row empty on every rank gives 0, NaN partials of empty shards are
    # dropped.
    t = tl.program_id(0).to(tl.int64)
    hs = tl.program_id(1) * HB + tl.arange(0, HB)
    hm = hs < H
    d = tl.arange(0, V)
    m = tl.full([HB], -float("inf"), tl.float32)
    for r in tl.static_range(N):
        ls = tl.load(lse_all_ptr + (r * T + t) * H + hs, mask=hm, other=-float("inf"))
        m = tl.maximum(m, ls)
    m = tl.where(m == -float("inf"), 0.0, m)
    den = tl.zeros([HB], dtype=tl.float32)
    for r in tl.static_range(N):
        ls = tl.load(lse_all_ptr + (r * T + t) * H + hs, mask=hm, other=-float("inf"))
        if IS_BASE_E:
            den += tl.exp(ls - m)
        else:
            den += tl.exp2(ls - m)
    lo = tl.load(lse_all_ptr + (rank * T + t) * H + hs, mask=hm, other=-float("inf"))
    if IS_BASE_E:  # noqa: SIM108
        w = tl.exp(lo - m) / den
    else:
        w = tl.exp2(lo - m) / den
    w = tl.where(w != w, 0.0, w)
    off = t * H * V + hs[:, None] * V + d[None, :]
    x = tl.load(v_ptr + off, mask=hm[:, None], other=0.0).to(tl.float32)
    x = tl.where(w[:, None] == 0.0, 0.0, x)
    tl.store(y_ptr + off, (x * w[:, None]).to(y_ptr.dtype.element_ty), mask=hm[:, None])


# aiter batched_gemm_bf16 tile for the [H, T, L] x [H, L, V] v_up. Its default
# config is slower than torch.bmm here; bm64/bn64/bk128 was measured fastest
# for T = 75..125 rows on MI355X (96 heads, L=512, V=128).
_DCP_VUP_BGEMM_CONFIG = dict(
    BLOCK_SIZE_M=64,
    BLOCK_SIZE_N=64,
    BLOCK_SIZE_K=128,
    GROUP_SIZE_M=1,
    num_warps=4,
    num_stages=2,
    waves_per_eu=2,
    matrix_instr_nonkdim=16,
    NUM_KSPLIT=1,
    SPLITK_BLOCK_SIZE=512,
    cache_modifier=None,
)


_VUP_RS_LOGGED = False


@functools.cache
def _aiter_batched_gemm_bf16() -> Callable[..., Any] | None:
    try:
        from aiter.ops.triton.gemm.batched.batched_gemm_bf16 import (
            batched_gemm_bf16,
        )
    except Exception:  # noqa: BLE001
        return None
    return batched_gemm_bf16


def dcp_vup_bmm(x: torch.Tensor, w_uv: torch.Tensor, out: torch.Tensor) -> None:
    """out[t, h, :] = x[t, h, :] @ w_uv[h]; x [T, H, L], w_uv [H, L, V],
    out [T, H, V] (any strides the GEMM takes)."""
    bgemm = _aiter_batched_gemm_bf16()
    if (
        bgemm is not None
        and x.dtype == torch.bfloat16
        and w_uv.dtype == torch.bfloat16
        and w_uv.shape[1] % _DCP_VUP_BGEMM_CONFIG["BLOCK_SIZE_K"] == 0
    ):
        cfg = dict(_DCP_VUP_BGEMM_CONFIG)
        cfg["SPLITK_BLOCK_SIZE"] = w_uv.shape[1]
        bgemm(
            x.transpose(0, 1),
            w_uv.transpose(1, 2),
            YQ=out.transpose(0, 1),
            config=cfg,
        )
    else:
        torch.bmm(x.transpose(0, 1), w_uv, out=out.transpose(0, 1))


def dcp_vup_rs_combine(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv_all: torch.Tensor,
    out: torch.Tensor,
    comm: Any,
    rank: int,
    world_size: int,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> bool:
    """v_up-first DCP combine over the AITER IPC comm.

    Args:
        cp_attn_out: [B, >=H, L] partial latent output of all H = N * H/N heads
            (extra padded heads are ignored).
        cp_attn_lse: [B, >=H] partial LSE (any strides).
        w_uv_all: [H, L, V] W_UV of all heads, in DCP-rank-major head order.
        out: [B, H/N, V] output of this rank's heads (written in place).
        comm: AITER CustomAllreduce (custom_all_gather / custom_reduce_scatter).
        rank: this rank's index in the DCP group.
        world_size: DCP world size N.
        is_lse_base_on_e: whether the LSEs are natural-log based (else base 2).
        seq_lens: optional [num_seqs] local seq lens; requests with 0 are empty
            shards whose LSE is masked to -inf.
        query_start_loc: optional [num_seqs + 1] query offsets; rows past
            query_start_loc[num_seqs] are graph padding and masked to -inf.

    Returns False, having done no device work, when the comm cannot take the
    shapes; the decision depends only on shapes, so every rank takes the same
    path.

    """
    B = cp_attn_out.shape[0]
    H, L, V = w_uv_all.shape
    N = world_size
    if B == 0 or H % N != 0 or out.shape != (B, H // N, V):
        return False
    y = torch.empty((B, H, V), device=cp_attn_out.device, dtype=out.dtype)
    lse = torch.empty((B, H), device=cp_attn_out.device, dtype=torch.float32)
    if not (comm.should_custom_rs(y, 1) and comm.should_custom_ag(lse)):
        return False

    has_mask = _validate_dcp_empty_shard_args(seq_lens, query_start_loc)
    num_seqs = seq_lens.shape[0] if has_mask and seq_lens is not None else 0
    lse_in = cp_attn_lse[:, :H]
    _dcp_vup_rs_mask_lse_kernel[(B,)](
        lse_in,
        lse,
        seq_lens if has_mask else lse,
        query_start_loc if has_mask else lse,
        B,
        num_seqs,
        lse_in.stride(0),
        lse_in.stride(1),
        H=H,
        H_POW2=triton.next_power_of_2(H),
        HAS_MASK=has_mask,
        NUM_SEQS_POW2=triton.next_power_of_2(max(num_seqs, 1)),
    )
    lse_all = comm.custom_all_gather(lse, dim=0)  # [N * B, H]
    v = torch.empty_like(y)
    dcp_vup_bmm(cp_attn_out[:, :H], w_uv_all, v)
    HB = 16
    _dcp_vup_rs_scale_kernel[(B, triton.cdiv(H, HB))](
        v,
        lse_all,
        y,
        B,
        rank,
        N=N,
        H=H,
        HB=HB,
        V=V,
        IS_BASE_E=is_lse_base_on_e,
    )
    if out.is_contiguous():
        comm.custom_reduce_scatter(y, out, dim=1)
    else:
        tmp = torch.empty(out.shape, device=out.device, dtype=out.dtype)
        comm.custom_reduce_scatter(y, tmp, dim=1)
        out.copy_(tmp)
    return True


def get_dcp_workspace_max_num_tokens(vllm_config: VllmConfig) -> int:
    scheduler_config = vllm_config.scheduler_config
    # num_speculative_tokens also counts a diffusion canvas.
    tokens_per_seq = max(
        1 + vllm_config.num_speculative_tokens, max_decode_query_len(vllm_config)
    )
    return min(
        scheduler_config.max_num_batched_tokens,
        max(
            scheduler_config.max_num_seqs * tokens_per_seq,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        ),
    )


def reserve_query_head_storage(
    query: torch.Tensor, padded_num_heads: int
) -> torch.Tensor:
    """Reserve backing storage for fixed-head decode kernels."""
    assert query.ndim == 3
    assert query.shape[1] <= padded_num_heads
    padded = query.new_empty((query.shape[0], padded_num_heads, query.shape[2]))
    padded.resize_(query.shape)
    padded.copy_(query)
    return padded


# Symmetric-memory A2A implementation


_A2A_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)


def _use_cutedsl_direct_a2a(
    world_size: int, heads_per_rank: int, head_dim: int, dtype: torch.dtype
) -> bool:
    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_cutedsl()
    ):
        return False
    from vllm.v1.attention.ops.dcp_direct_a2a_cutedsl import (
        direct_dcp_a2a_cutedsl_supported,
    )

    return direct_dcp_a2a_cutedsl_supported(world_size, heads_per_rank, head_dim, dtype)


class DirectDCPA2AWorkspace(DirectCPWorkspace):
    """Persistent symmetric buffers for direct DCP output exchange."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
    ) -> None:
        if dtype not in _A2A_SUPPORTED_DTYPES:
            raise ValueError(f"Direct DCP A2A does not support {dtype}")
        if num_ubatches < 1:
            raise ValueError(
                f"Direct DCP A2A requires at least one ubatch slot, got {num_ubatches}"
            )
        super().__init__(group, device, num_ubatches)
        self.max_num_tokens = max_num_tokens
        self.heads_per_rank = heads_per_rank
        self.head_dim = head_dim
        self.dtype = dtype

        output_shape = (
            num_ubatches,
            2,
            self.world_size,
            max_num_tokens,
            heads_per_rank,
            head_dim,
        )
        lse_shape = (
            num_ubatches,
            2,
            self.world_size,
            max_num_tokens,
            heads_per_rank,
        )
        signal_shape = (num_ubatches, 2, self.world_size)
        self.received_output, self.peer_output_ptrs = self._allocate(
            output_shape, dtype
        )
        self.received_lse, self.peer_lse_ptrs = self._allocate(lse_shape, torch.float32)
        self.received_signal, self.peer_signal_ptrs = self._allocate(
            signal_shape, torch.int32
        )
        # On SM100, the per-ubatch CuTe DSL implementation: same buffers and
        # signal protocol in two launches instead of four, plus [W + 1] int32
        # counters per ubatch. None selects the CUDA op.
        self.cutedsl_lse_reduce: list[Callable[..., None]] | None = None
        if _use_cutedsl_direct_a2a(self.world_size, heads_per_rank, head_dim, dtype):
            from vllm.v1.attention.ops import dcp_direct_a2a_cutedsl

            counters = torch.zeros(
                (num_ubatches, self.world_size + 1),
                dtype=torch.int32,
                device=self.device,
            )
            self.cutedsl_lse_reduce = [
                functools.partial(
                    dcp_direct_a2a_cutedsl.direct_dcp_a2a_lse_reduce_cutedsl,
                    counters=ubatch_counters,
                )
                for ubatch_counters in counters
            ]

    def register_warmup(self) -> None:
        """Compile the CuTe DSL kernels, if selected, during JIT warmup."""
        if self.cutedsl_lse_reduce is not None:
            from vllm.v1.attention.ops import dcp_direct_a2a_cutedsl

            dcp_direct_a2a_cutedsl.register_warmup(
                self.world_size, self.heads_per_rank, self.head_dim, self.dtype
            )

    def lse_reduce(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ubatch = dbo_current_ubatch_id()
        num_tokens = partial_output.shape[0]
        output = partial_output.new_empty(
            (num_tokens, self.heads_per_rank, self.head_dim)
        )
        args = (
            partial_output,
            partial_lse,
            seq_lens,
            query_start_loc,
            self.peer_output_ptrs[ubatch],
            self.peer_lse_ptrs[ubatch],
            self.peer_signal_ptrs[ubatch],
            self.received_output[ubatch],
            self.received_lse[ubatch],
            self.received_signal[ubatch],
            self.epoch[ubatch : ubatch + 1],
            output,
            self.world_size,
            self.rank,
            self.max_num_tokens,
            is_lse_base_on_e,
        )
        if self.cutedsl_lse_reduce is None:
            torch.ops._C.direct_dcp_a2a_lse_reduce(*args)
        else:
            self.cutedsl_lse_reduce[ubatch](*args)
        return output


@functools.cache
def get_direct_dcp_a2a_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
) -> DirectDCPA2AWorkspace | None:
    if not direct_cp_enabled(
        group, dtype, envs.VLLM_USE_DIRECT_DCP_A2A, _A2A_SUPPORTED_DTYPES
    ):
        return None
    return DirectDCPA2AWorkspace(
        group.device_group,
        device,
        max_num_tokens,
        heads_per_rank,
        head_dim,
        dtype,
        num_ubatches,
    )


# Q gather

# Symmetric-memory implementation


def _q_gather_layout_supported(
    world_size: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    padded_num_heads: int | None,
) -> bool:
    element_size = torch.empty((), dtype=dtype).element_size()
    gathered_num_heads = world_size * heads_per_rank
    storage_num_heads = (
        gathered_num_heads if padded_num_heads is None else padded_num_heads
    )
    return (
        heads_per_rank * head_dim * element_size % 16 == 0
        and storage_num_heads * head_dim * element_size % 16 == 0
    )


class DirectDCPQGatherWorkspace(DirectCPWorkspace):
    """Publish query shards directly into the consumer-final symmetric buffer.

    The final buffer is reusable after the downstream DCP output combine. That
    combine orders all ranks after attention has consumed the gathered query.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_tokens: int,
        heads_per_rank: int,
        head_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
        padded_num_heads: int | None = None,
    ) -> None:
        if num_ubatches < 1:
            raise ValueError(
                "Direct DCP q-gather requires at least one ubatch slot, "
                f"got {num_ubatches}"
            )
        if max_num_tokens < 1 or heads_per_rank < 1 or head_dim < 1:
            raise ValueError(
                "Direct DCP q-gather dimensions must be positive, got "
                f"T={max_num_tokens}, H={heads_per_rank}, D={head_dim}"
            )
        gathered_num_heads = group.size() * heads_per_rank
        if not _q_gather_layout_supported(
            group.size(), heads_per_rank, head_dim, dtype, padded_num_heads
        ):
            raise ValueError("Direct DCP q-gather requires 16-byte-aligned query rows.")
        super().__init__(group, device, num_ubatches)
        if self.world_size <= 1:
            raise ValueError("Direct DCP q-gather requires at least two ranks")
        self.max_num_tokens = max_num_tokens
        self.heads_per_rank = heads_per_rank
        self.gathered_num_heads = gathered_num_heads
        self.padded_num_heads = (
            self.gathered_num_heads if padded_num_heads is None else padded_num_heads
        )
        if self.padded_num_heads < self.gathered_num_heads:
            raise ValueError(
                "Direct DCP q-gather padded heads must cover gathered heads: "
                f"{self.padded_num_heads} < {self.gathered_num_heads}"
            )
        self.head_dim = head_dim

        query_shape = (
            num_ubatches,
            max_num_tokens,
            self.padded_num_heads,
            head_dim,
        )
        signal_shape = (num_ubatches, 2, self.world_size)
        self.final_query, _ = self._allocate(query_shape, dtype)
        self.received_signal, _ = self._allocate(signal_shape, torch.int32)
        query_multicast_ptrs = self._multicast_ptrs(self.final_query)
        signal_multicast_ptrs = self._multicast_ptrs(self.received_signal)
        self.multicast_ptrs = list(
            zip(query_multicast_ptrs, signal_multicast_ptrs, strict=True)
        )
        if not all(
            query_ptr and signal_ptr for query_ptr, signal_ptr in self.multicast_ptrs
        ):
            raise RuntimeError(
                "Direct DCP q-gather requires NVLS symmetric-memory multicast."
            )
        self.completion = self.received_signal.new_zeros((num_ubatches, 1))
        torch.accelerator.synchronize()

    def gather(self, local_query: torch.Tensor) -> torch.Tensor:
        ubatch = dbo_current_ubatch_id()
        if not 0 <= ubatch < self.num_ubatches:
            raise ValueError(
                f"DCP q-gather ubatch {ubatch} exceeds {self.num_ubatches} slots"
            )
        if local_query.ndim == 3 and local_query.shape[1] != self.heads_per_rank:
            raise ValueError(
                f"DCP q-gather expected {self.heads_per_rank} local query heads, "
                f"got {local_query.shape[1]}"
            )

        num_tokens = local_query.shape[0]
        output = torch.as_strided(
            self.final_query[ubatch],
            size=(num_tokens, self.gathered_num_heads, self.head_dim),
            stride=(
                self.gathered_num_heads * self.head_dim,
                self.head_dim,
                1,
            ),
        )
        query_multicast_ptr, signal_multicast_ptr = self.multicast_ptrs[ubatch]
        torch.ops._C.direct_dcp_q_gather(
            local_query,
            output,
            self.received_signal[ubatch],
            self.completion[ubatch],
            self.epoch[ubatch : ubatch + 1],
            self.world_size,
            self.rank,
            self.max_num_tokens,
            self.padded_num_heads,
            query_multicast_ptr,
            signal_multicast_ptr,
        )
        return output


@functools.cache
def get_direct_dcp_q_gather_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_num_tokens: int,
    heads_per_rank: int,
    head_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
    padded_num_heads: int | None = None,
) -> DirectDCPQGatherWorkspace | None:
    if not direct_cp_multicast_enabled(group, dtype, envs.VLLM_USE_DIRECT_DCP_Q_GATHER):
        return None
    if not _q_gather_layout_supported(
        group.world_size, heads_per_rank, head_dim, dtype, padded_num_heads
    ):
        return None
    return DirectDCPQGatherWorkspace(
        group.device_group,
        device,
        max_num_tokens,
        heads_per_rank,
        head_dim,
        dtype,
        num_ubatches,
        padded_num_heads,
    )


# KV gather

# Symmetric-memory implementation


_KV_GATHER_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float8_e4m3fn,
)


def _kv_gather_layout_supported(token_dim: int, dtype: torch.dtype) -> bool:
    return token_dim * torch.empty((), dtype=dtype).element_size() % 16 == 0


class DirectDCPKVGatherWorkspace(DirectCPWorkspace):
    """Persistent symmetric buffers for direct DCP KV gather."""

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_gathered_tokens: int,
        token_dim: int,
        dtype: torch.dtype = torch.bfloat16,
        num_ubatches: int = 1,
    ) -> None:
        if dtype not in _KV_GATHER_SUPPORTED_DTYPES:
            raise ValueError(f"Direct DCP kv-gather does not support {dtype}")
        if num_ubatches < 1:
            raise ValueError(
                "Direct DCP kv-gather requires at least one ubatch slot, "
                f"got {num_ubatches}"
            )
        if max_gathered_tokens < 1 or token_dim < 1:
            raise ValueError(
                "Direct DCP kv-gather dimensions must be positive, got "
                f"T={max_gathered_tokens}, D={token_dim}"
            )
        if not _kv_gather_layout_supported(token_dim, dtype):
            raise ValueError("Direct DCP kv-gather requires 16-byte-aligned KV rows.")
        super().__init__(group, device, num_ubatches)
        if self.world_size <= 1:
            raise ValueError("Direct DCP kv-gather requires at least two ranks")
        if max_gathered_tokens % self.world_size != 0:
            raise ValueError(
                "Direct DCP kv-gather capacity must divide evenly across "
                f"ranks: {max_gathered_tokens} % {self.world_size} != 0"
            )
        self.max_gathered_tokens = max_gathered_tokens

        kv_shape = (num_ubatches, 2, max_gathered_tokens, token_dim)
        signal_shape = (num_ubatches, 2, self.world_size)
        self.received_kv, _ = self._allocate(kv_shape, dtype)
        self.received_signal, _ = self._allocate(signal_shape, torch.int32)
        kv_multicast_ptrs = self._multicast_ptrs(self.received_kv)
        signal_multicast_ptrs = self._multicast_ptrs(self.received_signal)
        self.multicast_ptrs = list(
            zip(kv_multicast_ptrs, signal_multicast_ptrs, strict=True)
        )
        if not all(kv_ptr and signal_ptr for kv_ptr, signal_ptr in self.multicast_ptrs):
            raise RuntimeError(
                "Direct DCP kv-gather requires NVLS symmetric-memory multicast."
            )
        self.completion = self.received_signal.new_zeros((num_ubatches, 2))
        torch.accelerator.synchronize()

    def gather(self, gathered_kv: torch.Tensor, local_kv: torch.Tensor) -> None:
        ubatch = dbo_current_ubatch_id()
        if not 0 <= ubatch < self.num_ubatches:
            raise ValueError(
                f"DCP kv-gather ubatch {ubatch} exceeds {self.num_ubatches} slots"
            )
        kv_multicast_ptr, signal_multicast_ptr = self.multicast_ptrs[ubatch]
        torch.ops._C.direct_dcp_kv_gather(
            local_kv,
            self.received_kv[ubatch],
            self.received_signal[ubatch],
            self.completion[ubatch],
            self.epoch[ubatch : ubatch + 1],
            gathered_kv,
            self.world_size,
            self.rank,
            self.max_gathered_tokens,
            kv_multicast_ptr,
            signal_multicast_ptr,
        )


@functools.cache
def get_direct_dcp_kv_gather_workspace(
    group: GroupCoordinator,
    device: torch.device,
    max_gathered_tokens: int,
    token_dim: int,
    dtype: torch.dtype,
    num_ubatches: int,
) -> DirectDCPKVGatherWorkspace | None:
    if not direct_cp_multicast_enabled(
        group,
        dtype,
        envs.VLLM_USE_DIRECT_DCP_KV_GATHER,
        _KV_GATHER_SUPPORTED_DTYPES,
    ):
        return None
    if not _kv_gather_layout_supported(token_dim, dtype):
        return None
    return DirectDCPKVGatherWorkspace(
        group.device_group,
        device,
        max_gathered_tokens,
        token_dim,
        dtype,
        num_ubatches,
    )


# MLA DCP backend selection


class DCPCombine(Protocol):
    def __call__(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        *,
        seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor: ...


class MLADCPManager:
    """Select and own layer-level collective implementations for MLA DCP."""

    _kv_gather: Callable[[torch.Tensor, torch.Tensor], object]

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        num_heads: int,
        query_head_dim: int,
        output_head_dim: int,
        query_dtype: torch.dtype,
        output_dtype: torch.dtype,
        padded_num_heads: int | None,
        is_lse_base_on_e: bool,
        use_pcp: bool,
    ) -> None:
        parallel_config = vllm_config.parallel_config
        self.group = get_dcp_group()
        self.device = torch.device(device)
        self.num_ubatches = max(parallel_config.num_ubatches, 1)
        self.max_num_tokens = get_dcp_workspace_max_num_tokens(vllm_config)
        self.use_a2a = parallel_config.dcp_comm_backend == "a2a"
        self.padded_num_heads = padded_num_heads
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.output_head_dim = output_head_dim
        self.query_dtype = query_dtype
        self.output_dtype = output_dtype
        self.is_lse_base_on_e = is_lse_base_on_e
        self.direct_a2a: DirectDCPA2AWorkspace | None = None

        self.combine = self._init_combine(
            num_heads,
            output_head_dim,
            output_dtype,
            is_lse_base_on_e,
            use_pcp,
            vllm_config.kernel_config.enable_jit_warmup,
        )
        # v_up-first reduce-scatter combine (see dcp_vup_rs_combine); the
        # layer opts in per call through vup_rs_combine().
        self.use_vup_rs = (
            envs.VLLM_ROCM_DCP_VUP_RS
            and current_platform.is_rocm()
            and self.use_a2a
            and self.direct_a2a is None
            and not use_pcp
            and self.group.world_size > 1
        )
        self._vup_rs_comm: Any = None
        self._vup_rs_resolved = False
        if vllm_config.kernel_config.enable_jit_warmup and not self.use_a2a:
            _CORRECT_ATTN_CP_OUT_KERNEL.register_warmup(
                vllm_config,
                output_dtype=output_dtype,
                num_heads=num_heads,
                head_dim=output_head_dim,
                is_base_e=is_lse_base_on_e,
            )
        self.query_gather = (
            None
            if use_pcp
            else self._init_query_gather(
                num_heads,
                query_head_dim,
                query_dtype,
            )
        )

    def _init_combine(
        self,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        is_lse_base_on_e: bool,
        use_pcp: bool,
        enable_jit_warmup: bool,
    ) -> DCPCombine:
        direct_workspace = None
        if self.use_a2a:
            direct_workspace = get_direct_dcp_a2a_workspace(
                self.group,
                self.device,
                self.max_num_tokens,
                num_heads,
                head_dim,
                dtype,
                self.num_ubatches,
            )
        if direct_workspace is not None:
            self.direct_a2a = direct_workspace
            logger.info_once("Using direct symmetric-memory DCP A2A for MLA.")
            if enable_jit_warmup:
                direct_workspace.register_warmup()
            return functools.partial(
                self._direct_workspace_combine,
                direct_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )

        combine_fn = (
            dcp_a2a_lse_reduce
            if self.use_a2a
            else cp_lse_ag_out_ar
            if use_pcp
            else cp_lse_ag_out_rs
        )
        return functools.partial(
            combine_fn,
            cp_group=self.group,
            is_lse_base_on_e=is_lse_base_on_e,
        )

    def _resolve_vup_rs_comm(self) -> Any:
        if not self._vup_rs_resolved:
            self._vup_rs_resolved = True
            communicator = self.group.device_communicator
            get_comm = getattr(communicator, "dcp_aiter_comm", None)
            self._vup_rs_comm = get_comm() if get_comm is not None else None
            if self._vup_rs_comm is None:
                logger.warning_once(
                    "VLLM_ROCM_DCP_VUP_RS is set but the DCP group has no AITER "
                    "comm (needs VLLM_ROCM_DCP_AITER_ALLGATHER=1 and DCP ranks "
                    "== TP ranks); keeping the a2a combine."
                )
        return self._vup_rs_comm

    def vup_rs_combine(
        self,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        w_uv_all: torch.Tensor,
        out: torch.Tensor,
        *,
        seq_lens: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
    ) -> bool:
        """Combine + v_up in one: writes this rank's [B, H/N, V] heads into
        ``out``. Returns False (no device work done) if the caller must run
        ``combine`` + its own v_up instead."""
        if not self.use_vup_rs:
            return False
        comm = self._resolve_vup_rs_comm()
        if comm is None:
            return False
        done = dcp_vup_rs_combine(
            partial_output,
            partial_lse,
            w_uv_all,
            out,
            comm,
            self.group.rank_in_group,
            self.group.world_size,
            is_lse_base_on_e=self.is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
        global _VUP_RS_LOGGED
        if done and not _VUP_RS_LOGGED:
            _VUP_RS_LOGGED = True
            logger.info_once(
                "DCP combine: v_up-first + AITER LSE all-gather + AITER "
                "reduce-scatter (VLLM_ROCM_DCP_VUP_RS=1).",
                scope="local",
            )
        return done

    def _direct_workspace_combine(
        self,
        direct_workspace: DirectDCPA2AWorkspace,
        partial_output: torch.Tensor,
        partial_lse: torch.Tensor,
        is_lse_base_on_e: bool,
        seq_lens: torch.Tensor | None = None,
        query_start_loc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Forced MQA path pass all batch tokens (including prefill) into combine,
        # which may exceed the direct symmetric-memory workspace. Fall back to
        # the nccl a2a combine for those cases.
        if partial_output.shape[0] <= direct_workspace.max_num_tokens:
            return direct_workspace.lse_reduce(
                partial_output,
                partial_lse,
                is_lse_base_on_e,
                seq_lens,
                query_start_loc,
            )
        return dcp_a2a_lse_reduce(
            partial_output,
            partial_lse,
            cp_group=self.group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )

    def _init_query_gather(
        self,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        direct_workspace = get_direct_dcp_q_gather_workspace(
            self.group,
            self.device,
            self.max_num_tokens,
            num_heads,
            head_dim,
            dtype,
            self.num_ubatches,
            self.padded_num_heads,
        )
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP query gather for MLA.")
            return functools.partial(
                self._direct_workspace_query_gather,
                direct_workspace,
            )
        return self._gather_query

    def _gather_query(self, query: torch.Tensor) -> torch.Tensor:
        query = self.group.all_gather(query, dim=1)
        if self.padded_num_heads is not None:
            query = reserve_query_head_storage(query, self.padded_num_heads)
        return query

    def _direct_workspace_query_gather(
        self,
        direct_workspace: DirectDCPQGatherWorkspace,
        query: torch.Tensor,
    ) -> torch.Tensor:
        # Forced MQA path can be taken for long sparse MLA prefills, whose batch size
        # may exceed the direct symmetric-memory workspace. Fall back to allgather
        # for those cases.
        if query.shape[0] <= direct_workspace.max_num_tokens:
            return direct_workspace.gather(query)
        return self._gather_query(query)

    def init_kv_gather(
        self,
        workspace: torch.Tensor,
        max_gathered_tokens: int,
    ) -> None:
        world_size = self.group.world_size
        assert max_gathered_tokens > 0
        assert max_gathered_tokens % world_size == 0
        assert workspace.ndim == 2
        assert workspace.is_contiguous()
        assert workspace.shape[0] == (
            max_gathered_tokens + max_gathered_tokens // world_size
        )
        assert workspace.shape[1] > 0

        direct_workspace = get_direct_dcp_kv_gather_workspace(
            self.group,
            workspace.device,
            max_gathered_tokens,
            workspace.shape[1],
            workspace.dtype,
            self.num_ubatches,
        )
        if direct_workspace is not None:
            logger.info_once(
                "Using direct symmetric-memory DCP chunked-context KV gather for MLA."
            )
            self._kv_gather = direct_workspace.gather
        else:
            self._kv_gather = functools.partial(
                torch.distributed.all_gather_into_tensor,
                group=self.group.device_group,
            )

    def kv_gather(
        self,
        gathered_kv: torch.Tensor,
        local_kv: torch.Tensor,
    ) -> object:
        return self._kv_gather(gathered_kv, local_kv)


_CORRECT_ATTN_CP_OUT_KERNEL = CorrectAttnCPOutKernel()
