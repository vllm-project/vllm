# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA DCP collective selection and direct symmetric-memory implementations."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
import torch.distributed as dist

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_dcp_group, get_pcp_group, get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import (
    WarmupChoices,
    WarmupIntRange,
    kernel_launcher,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_kernel_dispatcher_with_warmup,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.import_utils import has_cutedsl
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.utils import split_decodes_prefills_and_extends
from vllm.v1.attention.ops.cp_common import (
    DirectCPWorkspace,
    direct_cp_enabled,
    direct_cp_multicast_enabled,
)
from vllm.v1.attention.ops.flashinfer_dcp import (
    FlashInferDCPWorkspace,
    get_flashinfer_dcp_workspace,
)
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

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
    @dataclass(frozen=True, slots=True)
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
            outputs_stride_B (int): Batch stride of `outputs_ptr`
            outputs_stride_H (int): Head stride of `outputs_ptr`
            outputs_stride_D (int): Head-dim stride of `outputs_ptr`
            lses_stride_N (int): Rank stride of `lses_ptr`
            lses_stride_B (int): Batch stride of `lses_ptr`
            lses_stride_H (int): Head stride of `lses_ptr`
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

    def dispatch(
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
    # pool and stay valid for its lifetime (as the unpack output and the
    # AG+RS combine path already rely on).
    return (
        torch.empty(shape, device=device, dtype=dtype),
        torch.empty(shape, device=device, dtype=dtype),
    )


# The batch size and the LSE layout (the attention backend's, e.g. a
# transposed [H, B] buffer) change from step to step; only scalar loads use
# them, so the kernel compiles once per NUM_SEQS_POW2 bucket instead of once
# per their alignments.
@triton.jit(do_not_specialize=["num_seqs", "lse_stride_B", "lse_stride_H"])
def _dcp_a2a_pack_send_kernel(
    out_ptr,
    lse_ptr,
    send_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_seqs,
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
    batch_idx = tl.program_id(0).to(tl.int64)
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
            + batch_idx * send_stride_B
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


def _next_num_seqs_specialization(num_seqs: int) -> int:
    """Advance to the next `num_seqs` with a new pack-kernel specialization.

    The pack kernel specializes on `num_seqs` (Triton's `== 1` and
    multiple-of-16 integer classes) and on `NUM_SEQS_POW2`. Every value up to
    16 is visited; above that, each power-of-two bucket `(p / 2, p]` holds only
    a generic value (first: `p / 2 + 1`) and multiples of 16 (first:
    `p / 2 + 16`), so any `max_num_seqs` cap keeps every reachable class.
    """
    if num_seqs < 16:
        return num_seqs + 1
    bucket = triton.next_power_of_2(num_seqs)
    if num_seqs == bucket // 2 + 1:
        return bucket // 2 + 16
    return bucket + 1


def _dcp_a2a_pack_send_warmup_inputs(
    *,
    output_dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    world_size: int,
    max_num_seqs: int,
) -> dict[str, Any]:
    # The send-buffer strides scale with the token count; 16 consecutive
    # counts cover every residue modulo 16. LSEs arrive in fp32, or in the
    # query dtype from Triton MLA decode.
    num_tokens: Any = WarmupIntRange(1, 17)
    num_seqs: Any = WarmupIntRange(
        0, max_num_seqs + 1, advance=_next_num_seqs_specialization
    )
    lse_dtype = WarmupChoices(torch.float32, output_dtype)
    heads_per_rank = num_heads // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(output_dtype)
    return dict(
        cp_attn_out=TritonWarmupTensor(
            output_dtype, shape=(num_tokens, num_heads, head_dim)
        ),
        cp_attn_lse=TritonWarmupTensor(lse_dtype, shape=(num_tokens, num_heads)),
        send_buffer=TritonWarmupTensor(
            output_dtype,
            shape=(world_size, num_tokens, heads_per_rank, head_dim + lse_pack_dim),
        ),
        seq_lens=TritonWarmupTensor(torch.int32, shape=(num_seqs,)),
        query_start_loc=TritonWarmupTensor(torch.int32, shape=(num_seqs + 1,)),
        has_mask=True,
        world_size=world_size,
        h_per_rank=heads_per_rank,
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_dcp_a2a_pack_send_kernel,
    warmup_inputs=_dcp_a2a_pack_send_warmup_inputs,
)
def _dcp_a2a_pack_send(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    send_buffer: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    *,
    has_mask: bool,
    world_size: int,
    h_per_rank: int,
    head_dim: int,
    lse_pack_dim: int,
) -> DispatchSpec:
    num_seqs = seq_lens.shape[0] if has_mask and seq_lens is not None else 0
    grid = (cp_attn_out.shape[0], h_per_rank, 1)
    return grid, dict(
        out_ptr=cp_attn_out,
        lse_ptr=cp_attn_lse,
        send_ptr=send_buffer,
        seq_lens_ptr=seq_lens,
        query_start_loc_ptr=query_start_loc,
        num_seqs=num_seqs,
        out_stride_B=cp_attn_out.stride(0),
        out_stride_H=cp_attn_out.stride(1),
        out_stride_D=cp_attn_out.stride(2),
        lse_stride_B=cp_attn_lse.stride(0),
        lse_stride_H=cp_attn_lse.stride(1),
        send_stride_N=send_buffer.stride(0),
        send_stride_B=send_buffer.stride(1),
        send_stride_H=send_buffer.stride(2),
        send_stride_D=send_buffer.stride(3),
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


def _dcp_a2a_unpack_combine_warmup_inputs(
    *,
    dtype: torch.dtype,
    num_heads: int,
    head_dim: int,
    world_size: int,
    is_base_e: bool,
    return_lse: bool,
) -> dict[str, Any]:
    # Buffers as dcp_a2a_lse_reduce allocates them; the receive-buffer strides
    # scale with the token count.
    num_tokens: Any = WarmupIntRange(1, 17)
    heads_per_rank = num_heads // world_size
    lse_pack_dim = _dcp_a2a_lse_pack_dim(dtype)
    return dict(
        recv_buffer=TritonWarmupTensor(
            dtype,
            shape=(world_size, num_tokens, heads_per_rank, head_dim + lse_pack_dim),
        ),
        out=TritonWarmupTensor(dtype, shape=(num_tokens, heads_per_rank, head_dim)),
        out_lse=TritonWarmupTensor(
            torch.float32 if return_lse else dtype,
            shape=(num_tokens, heads_per_rank) if return_lse else (1, 1),
        ),
        head_dim=head_dim,
        lse_pack_dim=lse_pack_dim,
        return_lse=return_lse,
        is_lse_base_on_e=is_base_e,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_dcp_a2a_unpack_combine_kernel,
    warmup_inputs=_dcp_a2a_unpack_combine_warmup_inputs,
)
def _dcp_a2a_unpack_combine(
    recv_buffer: torch.Tensor,
    out: torch.Tensor,
    out_lse: torch.Tensor,
    *,
    head_dim: int,
    lse_pack_dim: int,
    return_lse: bool,
    is_lse_base_on_e: bool,
) -> DispatchSpec:
    world_size, num_tokens, h_per_rank, _ = recv_buffer.shape
    grid = (num_tokens, h_per_rank, 1)
    return grid, dict(
        recv_ptr=recv_buffer,
        out_ptr=out,
        out_lse_ptr=out_lse,
        recv_stride_N=recv_buffer.stride(0),
        recv_stride_B=recv_buffer.stride(1),
        recv_stride_H=recv_buffer.stride(2),
        recv_stride_D=recv_buffer.stride(3),
        out_stride_B=out.stride(0),
        out_stride_H=out.stride(1),
        out_stride_D=out.stride(2),
        out_lse_stride_B=out_lse.stride(0),
        out_lse_stride_H=out_lse.stride(1),
        N=world_size,
        HEAD_DIM=head_dim,
        IS_BASE_E=is_lse_base_on_e,
        RETURN_LSE=return_lse,
        LSE_PACK_DIM=lse_pack_dim,
    )


def _packed_a2a_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    scatter_group: GroupCoordinator | None,
    reduce_group: GroupCoordinator | None,
    return_lse: bool = False,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Pack, scatter heads, gather KV contributions, and combine their LSEs.

    The output and LSE are packed into one output-dtype buffer. `scatter_group`
    distributes head shards with All-to-All; `reduce_group` gathers the packed
    KV contributions before exact LSE-weighted combining. If the scatter
    collective already spans every contribution, pass no reduce group. A
    missing scatter group keeps all local heads and skips All-to-All.

    Args:
        cp_attn_out: [B, H, D] where B=num_tokens, H is the gathered head count
            when scattering, and D=head_dim
        cp_attn_lse: [B, H] floating-point log-sum-exp values
        scatter_group: GroupCoordinator that scatters heads, or None
        reduce_group: GroupCoordinator whose ranks contribute KV shards, or
            None when the scatter collective already spans them
        return_lse: If True, also return the combined global LSE
        is_lse_base_on_e: If True, LSE is base e; if False, base 2
        seq_lens: Local KV lengths. Empty shards contribute zero weight.
        query_start_loc: Cumulative query-token offsets for each request.
        out: Optional [B, H/scatter_size, D] output buffer.

    Returns:
        Combined output [B, H/scatter_size, D]
        If return_lse=True, also returns global_lse [B, H/scatter_size]

    """
    scatter_size = scatter_group.world_size if scatter_group is not None else 1
    B, H, D = cp_attn_out.shape
    if H % scatter_size != 0:
        raise ValueError(f"H={H} must be divisible by scatter size {scatter_size}.")
    H_per_rank = H // scatter_size
    reduce_size = reduce_group.world_size if reduce_group is not None else 1
    if scatter_size * reduce_size <= 1 and out is None:
        if return_lse:
            return cp_attn_out, cp_attn_lse
        return cp_attn_out

    lse_pack_dim = _dcp_a2a_lse_pack_dim(cp_attn_out.dtype)

    buffer_shape = (scatter_size, B, H_per_rank, D + lse_pack_dim)
    if scatter_group is not None and scatter_size > 1:
        send_buffer, recv_buffer = _dcp_a2a_send_recv_buffers(
            buffer_shape,
            device=cp_attn_out.device,
            dtype=cp_attn_out.dtype,
        )
    else:
        send_buffer = torch.empty(
            buffer_shape, device=cp_attn_out.device, dtype=cp_attn_out.dtype
        )
        recv_buffer = send_buffer

    # The empty-shard mask is fused into the pack kernel below rather than
    # applied as a separate pass: the mask is a pure function of seq_lens and
    # query_start_loc, which are identical for every MLA layer in a step, while
    # the eager form costs eight launch-bound kernels per layer.
    has_mask = _validate_dcp_empty_shard_args(seq_lens, query_start_loc)
    _dcp_a2a_pack_send(
        cp_attn_out,
        cp_attn_lse,
        send_buffer,
        seq_lens,
        query_start_loc,
        has_mask=has_mask,
        world_size=scatter_size,
        h_per_rank=H_per_rank,
        head_dim=D,
        lse_pack_dim=lse_pack_dim,
    )

    if scatter_group is not None and scatter_size > 1:
        work = dist.all_to_all_single(
            recv_buffer.view(-1),
            send_buffer.view(-1),
            group=scatter_group.device_group,
            async_op=True,
        )
        work.wait()

    if reduce_group is not None and reduce_size > 1:
        recv_buffer = reduce_group.all_gather(recv_buffer, dim=0)

    if out is None:
        out = torch.empty(
            (B, H_per_rank, D),
            device=recv_buffer.device,
            dtype=recv_buffer.dtype,
        )
    out_lse = torch.empty(
        (B, H_per_rank) if return_lse else (1, 1),
        device=recv_buffer.device,
        dtype=torch.float32 if return_lse else recv_buffer.dtype,
    )
    _dcp_a2a_unpack_combine(
        recv_buffer,
        out,
        out_lse,
        head_dim=D,
        lse_pack_dim=lse_pack_dim,
        return_lse=return_lse,
        is_lse_base_on_e=is_lse_base_on_e,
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
    out: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Combine partial attention outputs across DCP ranks using All-to-All."""
    if cp_group.world_size == 1 and out is None:
        if return_lse:
            return cp_attn_out, cp_attn_lse
        return cp_attn_out
    return _packed_a2a_lse_reduce(
        cp_attn_out,
        cp_attn_lse,
        scatter_group=cp_group,
        reduce_group=None,
        return_lse=return_lse,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        out=out,
    )


def dcp_pcp_a2a_lse_reduce(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    scatter_group: GroupCoordinator | None,
    reduce_group: GroupCoordinator,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine PCP+DCP MLA outputs with TP head scatter and PCP gather.

    Full TP×PCP DCP gathers Q over TP, scatters packed head shards over TP,
    then gathers the still-partial KV contributions over PCP. For DCP=PCP,
    heads are already TP-local and only the PCP gather is needed.
    """
    result = _packed_a2a_lse_reduce(
        partial_output,
        partial_lse,
        scatter_group=scatter_group,
        reduce_group=reduce_group,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
    )
    assert isinstance(result, torch.Tensor)
    return result


# Below this many tokens, reading every head's W_UV costs more than the smaller
# All-to-All saves (measured on MI355X, DCP8).
_V_UP_PROJ_FIRST_MIN_TOKENS = 8


def dcp_a2a_v_up_proj_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
    cp_group: GroupCoordinator,
    is_lse_base_on_e: bool = True,
    seq_lens: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
) -> None:
    """Combine partial MLA outputs with All-to-All and up-project them by W_UV.

    The LSE merge is a per-head weighted sum and W_UV is linear per head, so
    up-projecting first matches `dcp_a2a_lse_reduce` followed by the
    up-projection up to rounding, while the All-to-All carries V instead of L
    values per head. Below `_V_UP_PROJ_FIRST_MIN_TOKENS` tokens it merges
    first and projects only this rank's heads instead.

    Args:
        cp_attn_out: [B, H, L] partial latent outputs, H = total heads
        cp_attn_lse: [B, H] floating-point log-sum-exp values
        w_uv: [H, L, V] up-projection of all H heads, in DCP rank order
        out: [B, H/N * V] combined output of this rank's heads
        cp_group: GroupCoordinator for DCP communication
        is_lse_base_on_e: If True, LSE is base e; if False, base 2
        seq_lens: Local KV lengths. Empty shards contribute zero weight.
        query_start_loc: Cumulative query-token offsets for each request.

    """
    B, H, _ = cp_attn_out.shape
    V = w_uv.shape[-1]
    if B < _V_UP_PROJ_FIRST_MIN_TOKENS:
        H_per_rank = H // cp_group.world_size
        rank = cp_group.rank_in_group
        latent = dcp_a2a_lse_reduce(
            cp_attn_out,
            cp_attn_lse,
            cp_group,
            is_lse_base_on_e=is_lse_base_on_e,
            seq_lens=seq_lens,
            query_start_loc=query_start_loc,
        )
        assert isinstance(latent, torch.Tensor)
        torch.bmm(
            latent.transpose(0, 1),
            w_uv[rank * H_per_rank : (rank + 1) * H_per_rank],
            out=out.view(B, H_per_rank, V).transpose(0, 1),
        )
        return
    v = cp_attn_out.new_empty((B, H, V))
    # (H, B, L) x (H, L, V) -> (H, B, V) written transposed into (B, H, V)
    torch.bmm(cp_attn_out.transpose(0, 1), w_uv, out=v.transpose(0, 1))
    dcp_a2a_lse_reduce(
        v,
        cp_attn_lse,
        cp_group,
        is_lse_base_on_e=is_lse_base_on_e,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        out=out.view(B, -1, V),
    )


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
    # The CuTe DSL kernels hold every source in registers (W <= 8), push one
    # LSE per thread (H / W <= 64) and cover MLA's 512-dim BF16 latent.
    return (
        dtype == torch.bfloat16
        and 1 < world_size <= 8
        and 0 < heads_per_rank <= 64
        and head_dim == 512
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and has_cutedsl()
    )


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
        # Set on SM100 to select the CuTe DSL kernels (same buffers and
        # protocol, two launches instead of four): [W + 1] int32 per ubatch.
        self.cutedsl_counters: torch.Tensor | None = None
        if _use_cutedsl_direct_a2a(self.world_size, heads_per_rank, head_dim, dtype):
            self.cutedsl_counters = torch.zeros(
                (num_ubatches, self.world_size + 1),
                dtype=torch.int32,
                device=self.device,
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
        if self.cutedsl_counters is None:
            torch.ops._C.direct_dcp_a2a_lse_reduce(*args)
        else:
            from vllm.v1.attention.ops.dcp_direct_a2a_cutedsl import (
                direct_dcp_a2a_lse_reduce_cutedsl,
            )

            direct_dcp_a2a_lse_reduce_cutedsl(
                *args, counters=self.cutedsl_counters[ubatch]
            )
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
        seq_lens: torch.Tensor | None,
        query_start_loc: torch.Tensor | None,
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
        comm_backend = parallel_config.dcp_comm_backend
        self.use_flashinfer = comm_backend == "flashinfer_a2a_fused"
        # FlashInfer falls back to the NCCL A2A combine for oversized batches.
        self.use_a2a = comm_backend in ("a2a", "flashinfer_a2a_fused")
        self.a2a_scatter_size = self.group.world_size
        self.padded_num_heads = padded_num_heads
        self.max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        self.num_heads = num_heads
        self.query_head_dim = query_head_dim
        self.output_head_dim = output_head_dim
        self.query_dtype = query_dtype
        self.output_dtype = output_dtype
        self.direct_a2a: DirectDCPA2AWorkspace | None = None
        # Set when the combine can merge W_UV-projected outputs instead.
        self.v_up_proj_combine: Callable[..., None] | None = None

        self.combine = self._init_combine(
            num_heads,
            output_head_dim,
            output_dtype,
            is_lse_base_on_e,
            use_pcp,
        )
        if vllm_config.kernel_config.enable_jit_warmup and not self.use_a2a:
            _CORRECT_ATTN_CP_OUT_KERNEL.register_warmup(
                vllm_config,
                output_dtype=output_dtype,
                num_heads=num_heads,
                head_dim=output_head_dim,
                is_base_e=is_lse_base_on_e,
            )
        if (
            vllm_config.kernel_config.enable_jit_warmup
            and self.use_a2a
            and (
                (self.direct_a2a is None and not self.use_flashinfer)
                or self.max_num_tokens
                < vllm_config.scheduler_config.max_num_batched_tokens
            )
        ):
            # Warm the packed combine used here or as the large-batch fallback.
            _dcp_a2a_pack_send.register_warmup(
                output_dtype=output_dtype,
                num_heads=num_heads * self.a2a_scatter_size,
                head_dim=output_head_dim,
                world_size=self.a2a_scatter_size,
                max_num_seqs=vllm_config.scheduler_config.max_num_seqs,
            )
            _dcp_a2a_unpack_combine.register_warmup(
                dtype=output_dtype,
                num_heads=num_heads * self.group.world_size,
                head_dim=output_head_dim,
                world_size=self.group.world_size,
                is_base_e=is_lse_base_on_e,
                return_lse=False,
            )
        if (
            vllm_config.kernel_config.enable_jit_warmup
            and self.direct_a2a is not None
            and self.direct_a2a.cutedsl_counters is not None
        ):
            from vllm.v1.attention.ops import dcp_direct_a2a_cutedsl

            dcp_direct_a2a_cutedsl.register_warmup(self.group.world_size, num_heads)
        # Largest batch the query gather serves without NCCL; 0 if never.
        self.direct_query_gather_max_tokens = 0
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
    ) -> DCPCombine:
        if self.use_flashinfer:
            flashinfer_workspace = get_flashinfer_dcp_workspace(
                self.group,
                self.device,
                self.max_num_tokens,
                num_heads,
                head_dim,
                dtype,
            )
            logger.info_once("Using FlashInfer fused DCP A2A + LSE reduce for MLA.")
            return functools.partial(
                self._direct_workspace_combine,
                flashinfer_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )
        if self.use_a2a and use_pcp:
            pcp_group = get_pcp_group()
            scatter_group = (
                get_tp_group() if self.group.world_size > pcp_group.world_size else None
            )
            self.a2a_scatter_size = scatter_group.world_size if scatter_group else 1
            return functools.partial(
                dcp_pcp_a2a_lse_reduce,
                scatter_group=scatter_group,
                reduce_group=pcp_group,
                is_lse_base_on_e=is_lse_base_on_e,
            )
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
        self.direct_a2a = direct_workspace
        if direct_workspace is not None:
            logger.info_once("Using direct symmetric-memory DCP A2A for MLA.")
            return functools.partial(
                self._direct_workspace_combine,
                direct_workspace,
                is_lse_base_on_e=is_lse_base_on_e,
            )

        if self.use_a2a:
            self.v_up_proj_combine = functools.partial(
                dcp_a2a_v_up_proj_lse_reduce,
                cp_group=self.group,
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

    def _direct_workspace_combine(
        self,
        direct_workspace: DirectDCPA2AWorkspace | FlashInferDCPWorkspace,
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
            self.direct_query_gather_max_tokens = direct_workspace.max_num_tokens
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


# FA2 DCP context attention


def should_skip_dcp_context_attention(context_kv_lens_cpu: torch.Tensor) -> bool:
    """Whether DCP context attention can be skipped for this batch.

    Must be computed from rank-invariant inputs only (the global context
    lengths, NOT this rank's local share from get_dcp_local_seq_lens): the
    non-skip path in _forward_with_dcp issues DCP collectives (query
    all-gather + LSE combine), so every DCP rank must take the same branch.
    A rank can hold zero local context tokens while other ranks still hold
    context for the same batch.
    """
    return int(context_kv_lens_cpu.max().item()) == 0


def split_dcp_context_queries(
    query_start_loc: torch.Tensor,
    seq_lens_cpu_upper_bound: torch.Tensor | None,
    max_query_len: int,
    num_actual_tokens: int,
) -> tuple[int, int, int, int]:
    """Split reordered DCP context queries into decode and extend regions."""
    num_reqs = query_start_loc.shape[0] - 1
    if max_query_len <= 1:
        return num_reqs, 0, num_actual_tokens, 0
    if seq_lens_cpu_upper_bound is None:
        return 0, num_reqs, 0, num_actual_tokens

    common_attn_metadata = cast(
        CommonAttentionMetadata,
        SimpleNamespace(
            max_query_len=max_query_len,
            num_reqs=num_reqs,
            num_actual_tokens=num_actual_tokens,
            query_start_loc_cpu=query_start_loc,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            is_prefilling=None,
        ),
    )
    (
        num_decodes,
        num_extends,
        _num_prefills,
        num_decode_tokens,
        num_extend_tokens,
        _num_prefill_tokens,
    ) = split_decodes_prefills_and_extends(common_attn_metadata)
    return num_decodes, num_extends, num_decode_tokens, num_extend_tokens


def should_split_fa2_dcp_context_attention(
    fa_version: int | None,
    max_query_len: int,
    num_reqs: int,
    num_decode_reqs: int,
    num_context_prefill_reqs: int,
) -> bool:
    num_prefills = num_reqs - num_decode_reqs
    # TODO: Remove this FA2-only DCP compatibility path once FA4 supports
    # the Qwen3.5 head_size=256 shape on Blackwell and can be used here.
    # FA2 paged-varlen context attention can fail for DCP mixed batches when
    # decode rows, context-bearing extend rows, and zero-context pure prefill
    # rows are submitted together.
    return (
        fa_version == 2
        and max_query_len > 1
        and num_prefills > 0
        and (num_decode_reqs > 0 or num_context_prefill_reqs < num_prefills)
    )


def run_split_fa2_dcp_context_attention(
    flash_attn_varlen_func: Any,
    query_across_dcp: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    dcp_context_out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    dcp_context_kv_lens: torch.Tensor,
    max_dcp_context_kv_len: int,
    softmax_scale: float,
    alibi_slopes: torch.Tensor | None,
    sliding_window_size: list[int] | None,
    block_table: torch.Tensor,
    softcap: float,
    fa_version: int,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    max_num_splits: int,
    num_heads: int,
    dcp_world_size: int,
    num_decode_reqs: int,
    num_context_prefill_reqs: int,
    num_decode_tokens: int,
    num_context_prefill_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    dcp_context_out.zero_()
    context_lse = torch.full(
        (num_heads * dcp_world_size, query_across_dcp.shape[0]),
        -torch.inf,
        dtype=torch.float32,
        device=query_across_dcp.device,
    )

    if num_decode_tokens > 0:
        _, decode_context_lse = flash_attn_varlen_func(
            q=query_across_dcp[:num_decode_tokens],
            k=key_cache,
            v=value_cache,
            out=dcp_context_out[:num_decode_tokens],
            cu_seqlens_q=cu_seqlens_q[: num_decode_reqs + 1],
            max_seqlen_q=1,
            seqused_k=dcp_context_kv_lens[:num_decode_reqs],
            max_seqlen_k=max_dcp_context_kv_len,
            softmax_scale=softmax_scale,
            causal=False,
            alibi_slopes=alibi_slopes,
            window_size=sliding_window_size,
            block_table=block_table[:num_decode_reqs],
            softcap=softcap,
            return_softmax_lse=True,
            scheduler_metadata=None,
            fa_version=fa_version,
            q_descale=q_descale[:num_decode_reqs] if q_descale is not None else None,
            k_descale=k_descale[:num_decode_reqs] if k_descale is not None else None,
            v_descale=v_descale[:num_decode_reqs] if v_descale is not None else None,
            num_splits=max_num_splits,
        )
        context_lse[:, :num_decode_tokens] = decode_context_lse

    if num_context_prefill_tokens > 0:
        prefill_start = num_decode_tokens
        prefill_end = prefill_start + num_context_prefill_tokens
        prefill_query_start_loc = (
            cu_seqlens_q[
                num_decode_reqs : num_decode_reqs + num_context_prefill_reqs + 1
            ]
            - num_decode_tokens
        )
        prefill_req_slice = slice(
            num_decode_reqs, num_decode_reqs + num_context_prefill_reqs
        )
        _, prefill_context_lse = flash_attn_varlen_func(
            q=query_across_dcp[prefill_start:prefill_end],
            k=key_cache,
            v=value_cache,
            out=dcp_context_out[prefill_start:prefill_end],
            cu_seqlens_q=prefill_query_start_loc,
            max_seqlen_q=max_seqlen_q,
            seqused_k=dcp_context_kv_lens[prefill_req_slice],
            max_seqlen_k=max_dcp_context_kv_len,
            softmax_scale=softmax_scale,
            causal=False,
            alibi_slopes=alibi_slopes,
            window_size=sliding_window_size,
            block_table=block_table[prefill_req_slice],
            softcap=softcap,
            return_softmax_lse=True,
            scheduler_metadata=None,
            fa_version=fa_version,
            q_descale=q_descale[prefill_req_slice] if q_descale is not None else None,
            k_descale=k_descale[prefill_req_slice] if k_descale is not None else None,
            v_descale=v_descale[prefill_req_slice] if v_descale is not None else None,
            num_splits=max_num_splits,
        )
        context_lse[:, prefill_start:prefill_end] = prefill_context_lse

    return dcp_context_out, context_lse
