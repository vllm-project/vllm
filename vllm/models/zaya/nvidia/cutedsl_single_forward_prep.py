# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL PDL kernels for speculator input staging, SF/TF draft prep,
TF verify prep, and SF prefetched-logits gather.

Replaces the per-step PyTorch staging copies/gathers and the in-graph SF/TF
verify/draft-prep micro-ops with TVM-FFI-compiled single-launch PDL kernels on
SM100+ GPUs.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

_STAGE_THREADS = 128
_SF_PREP_THREADS = 256
_TF_PREP_THREADS = 128
_TF_VERIFY_THREADS = 256
_SF_PREFETCH_GATHER_THREADS = 256
# 2048 Int64s = 16 KiB = 8192 BF16 elems per CTA -> 32-33 CTAs/row for V=262272.
_SF_PREFETCH_CHUNK_I64 = 2048


class StageProposeInputsKernel:
    """Fuse the 6 eager pre-graph copies/gathers in
    `SingleForwardSpeculator.propose`."""

    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        in_temp: cute.Tensor,
        in_seeds: cute.Tensor,
        in_idx: cute.Tensor,
        in_num_sampled: cute.Tensor,
        last_sampled: cute.Tensor,
        out_temp: cute.Tensor,
        out_seeds: cute.Tensor,
        out_idx: cute.Tensor,
        out_num_sampled: cute.Tensor,
        out_prev: cute.Tensor,
        num_reqs: Int32,
        max_num_reqs: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (max_num_reqs + Int32(_STAGE_THREADS - 1)) // Int32(_STAGE_THREADS)
        self.kernel(
            in_temp,
            in_seeds,
            in_idx,
            in_num_sampled,
            last_sampled,
            out_temp,
            out_seeds,
            out_idx,
            out_num_sampled,
            out_prev,
            num_reqs,
            max_num_reqs,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_STAGE_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        in_temp: cute.Tensor,
        in_seeds: cute.Tensor,
        in_idx: cute.Tensor,
        in_num_sampled: cute.Tensor,
        last_sampled: cute.Tensor,
        out_temp: cute.Tensor,
        out_seeds: cute.Tensor,
        out_idx: cute.Tensor,
        out_num_sampled: cute.Tensor,
        out_prev: cute.Tensor,
        num_reqs: Int32,
        max_num_reqs: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        offs = bidx * Int32(_STAGE_THREADS) + tidx

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if offs < max_num_reqs:
            out_temp[offs] = in_temp[offs]
            out_seeds[offs] = in_seeds[offs]
            if offs < num_reqs:
                slot = in_idx[offs]
                out_idx[offs] = slot
                out_num_sampled[offs] = in_num_sampled[offs]
                prev = Int64(0)
                if slot >= Int64(0):
                    prev = last_sampled[Int32(slot)]
                out_prev[offs] = prev
            else:
                out_idx[offs] = Int64(-1)


class SfPrepDraftKernel:
    """In-graph SF draft prep: bonus_pos + inv_scale + vectorized hidden gather."""

    def __init__(
        self,
        has_inv_scale: bool,
        use_pdl: bool = True,
    ):
        self.has_inv_scale = has_inv_scale
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        canvas_hidden_i64: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        hidden_out_i64: cute.Tensor,
        inv_scale_out: cute.Tensor,
        num_reqs: Int32,
        steps: Int32,
        stride_ch_b_i64: Int32,
        stride_ch_r_i64: Int32,
        row_i64: Int32,
        stride_scale_r: Int32,
        max_row: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            num_sampled,
            anchor_pos,
            canvas_hidden_i64,
            inv_scale_table,
            bonus_pos_out,
            hidden_out_i64,
            inv_scale_out,
            steps,
            stride_ch_b_i64,
            stride_ch_r_i64,
            row_i64,
            stride_scale_r,
            max_row,
        ).launch(
            grid=(num_reqs, steps, 1),
            block=(_SF_PREP_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        canvas_hidden_i64: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        hidden_out_i64: cute.Tensor,
        inv_scale_out: cute.Tensor,
        steps: Int32,
        stride_ch_b_i64: Int32,
        stride_ch_r_i64: Int32,
        row_i64: Int32,
        stride_scale_r: Int32,
        max_row: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        b, k, _ = cute.arch.block_idx()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        ns = num_sampled[b]
        acc = cutlass.max(ns - Int32(1), Int32(0))
        if tidx == Int32(0):
            if k == Int32(0):
                bonus_pos_out[b] = anchor_pos[b] + Int64(acc + Int32(1))
            if cutlass.const_expr(self.has_inv_scale):
                acc_c = cutlass.min(acc, steps)
                val = inv_scale_table[acc_c * stride_scale_r + k]
                inv_scale_out[b * steps + k] = val

        row = cutlass.min(acc + k + Int32(1), max_row)
        src_base = b * stride_ch_b_i64 + row * stride_ch_r_i64
        dst_base = (b * steps + k) * row_i64
        idx = tidx
        while idx < row_i64:
            hidden_out_i64[dst_base + idx] = canvas_hidden_i64[src_base + idx]
            idx = idx + Int32(_SF_PREP_THREADS)


class TfPrepKernel:
    """In-graph TF draft prep: bonus_pos (+ shifted), num_accepted, inv_scale,
    and optionally staged double_forward_draft input_ids / positions / context_lens."""

    def __init__(
        self,
        has_inv_scale: bool,
        out_steps: int,
        stage_draft: bool = True,
        use_pdl: bool = True,
    ):
        self.has_inv_scale = has_inv_scale
        self.out_steps = out_steps
        self.stage_draft = stage_draft
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        prev_tokens: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        bonus_pos_shifted_out: cute.Tensor,
        num_accepted_out: cute.Tensor,
        inv_scale_out: cute.Tensor,
        draft_ids_out: cute.Tensor,
        draft_pos_out: cute.Tensor,
        draft_context_lens_out: cute.Tensor,
        stride_scale_r: Int32,
        num_reqs: Int32,
        steps: Int32,
        first: Int32,
        draft_rows: Int32,
        mask_token_id: Int32,
        stream: cuda.CUstream,
    ):
        total = (
            num_reqs * draft_rows if cutlass.const_expr(self.stage_draft) else num_reqs
        )
        grid_x = (total + Int32(_TF_PREP_THREADS - 1)) // Int32(_TF_PREP_THREADS)
        self.kernel(
            num_sampled,
            anchor_pos,
            prev_tokens,
            inv_scale_table,
            bonus_pos_out,
            bonus_pos_shifted_out,
            num_accepted_out,
            inv_scale_out,
            draft_ids_out,
            draft_pos_out,
            draft_context_lens_out,
            stride_scale_r,
            num_reqs,
            steps,
            first,
            draft_rows,
            mask_token_id,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(_TF_PREP_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        prev_tokens: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        bonus_pos_shifted_out: cute.Tensor,
        num_accepted_out: cute.Tensor,
        inv_scale_out: cute.Tensor,
        draft_ids_out: cute.Tensor,
        draft_pos_out: cute.Tensor,
        draft_context_lens_out: cute.Tensor,
        stride_scale_r: Int32,
        num_reqs: Int32,
        steps: Int32,
        first: Int32,
        draft_rows: Int32,
        mask_token_id: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        offs = bidx * Int32(_TF_PREP_THREADS) + tidx

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.stage_draft):
            total = num_reqs * draft_rows
            if offs < total:
                b = offs // draft_rows
                r = offs - b * draft_rows
                ns = num_sampled[b]
                acc = cutlass.max(ns - Int32(1), Int32(0))
                bp = anchor_pos[b] + Int64(acc + Int32(1))
                draft_pos_out[offs] = bp + Int64(r)
                if r == Int32(0):
                    draft_ids_out[offs] = Int32(prev_tokens[b])
                    num_accepted_out[b] = acc + Int32(1)
                    bonus_pos_out[b] = bp
                    if first > Int32(0):
                        bonus_pos_shifted_out[b] = bp + Int64(first)
                    draft_context_lens_out[b] = Int32(bp)
                else:
                    draft_ids_out[offs] = mask_token_id
                if cutlass.const_expr(self.has_inv_scale):  # noqa: SIM102
                    if r < Int32(self.out_steps):
                        acc_c = cutlass.min(acc, steps)
                        val = inv_scale_table[acc_c * stride_scale_r + (r + first)]
                        inv_scale_out[b * Int32(self.out_steps) + r] = val
        else:
            if offs < num_reqs:
                ns = num_sampled[offs]
                acc = cutlass.max(ns - Int32(1), Int32(0))
                num_accepted_out[offs] = acc + Int32(1)
                bp = anchor_pos[offs] + Int64(acc + Int32(1))
                bonus_pos_out[offs] = bp
                if first > Int32(0):
                    bonus_pos_shifted_out[offs] = bp + Int64(first)
                if cutlass.const_expr(self.has_inv_scale):
                    acc_c = cutlass.min(acc, steps)
                    for k in cutlass.range_constexpr(self.out_steps):
                        val = inv_scale_table[
                            acc_c * stride_scale_r + (Int32(k) + first)
                        ]
                        inv_scale_out[offs * Int32(self.out_steps) + Int32(k)] = val


class TfVerifyPrepKernel:
    """In-graph TF verify prologue: anchors + draft_state_indices + block_table."""

    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        starts: cute.Tensor,
        positions: cute.Tensor,
        state_d: cute.Tensor,
        state_p: cute.Tensor,
        bt: cute.Tensor,
        anchors_out: cute.Tensor,
        draft_state_out: cute.Tensor,
        draft_bt_out: cute.Tensor,
        num_decodes: Int32,
        num_reqs: Int32,
        num_tokens: Int32,
        bt_cols: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            starts,
            positions,
            state_d,
            state_p,
            bt,
            anchors_out,
            draft_state_out,
            draft_bt_out,
            num_decodes,
            num_tokens,
            bt_cols,
        ).launch(
            grid=(num_reqs, 1, 1),
            block=(_TF_VERIFY_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        starts: cute.Tensor,
        positions: cute.Tensor,
        state_d: cute.Tensor,
        state_p: cute.Tensor,
        bt: cute.Tensor,
        anchors_out: cute.Tensor,
        draft_state_out: cute.Tensor,
        draft_bt_out: cute.Tensor,
        num_decodes: Int32,
        num_tokens: Int32,
        bt_cols: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        q, _, _ = cute.arch.block_idx()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        if tidx == Int32(0):
            row = Int32(0)
            slot = Int32(0)
            if q < num_decodes:
                row = starts[q]
                slot = state_d[q]
            else:
                row = starts[q + Int32(1)] - Int32(1)
                slot = state_p[q - num_decodes]
            row = cutlass.min(cutlass.max(row, Int32(0)), num_tokens - Int32(1))
            anchors_out[q] = positions[row]
            draft_state_out[q] = slot

        c = tidx
        while c < bt_cols:
            draft_bt_out[q, c] = bt[q, c]
            c = c + Int32(_TF_VERIFY_THREADS)


class SfPrepPrefetchedLogitsKernel:
    """In-graph SF draft prep with prefetched 2*steps logits:
    bonus_pos + inv_scale + high-BW coalesced gather from prefetched_logits."""

    def __init__(
        self,
        has_inv_scale: bool,
        use_pdl: bool = True,
    ):
        self.has_inv_scale = has_inv_scale
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        prefetched_i64: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        out_i64: cute.Tensor,
        inv_scale_out: cute.Tensor,
        num_reqs: Int32,
        steps: Int32,
        prefetch_rows: Int32,
        stride_pf_b_i64: Int64,
        stride_pf_r_i64: Int64,
        row_i64: Int64,
        stride_scale_r: Int32,
        stream: cuda.CUstream,
    ):
        num_v_tiles = (Int32(row_i64) + Int32(_SF_PREFETCH_CHUNK_I64 - 1)) // Int32(
            _SF_PREFETCH_CHUNK_I64
        )
        self.kernel(
            num_sampled,
            anchor_pos,
            prefetched_i64,
            inv_scale_table,
            bonus_pos_out,
            out_i64,
            inv_scale_out,
            steps,
            prefetch_rows,
            stride_pf_b_i64,
            stride_pf_r_i64,
            row_i64,
            stride_scale_r,
        ).launch(
            grid=(num_v_tiles, steps, num_reqs),
            block=(_SF_PREFETCH_GATHER_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        num_sampled: cute.Tensor,
        anchor_pos: cute.Tensor,
        prefetched_i64: cute.Tensor,
        inv_scale_table: cute.Tensor,
        bonus_pos_out: cute.Tensor,
        out_i64: cute.Tensor,
        inv_scale_out: cute.Tensor,
        steps: Int32,
        prefetch_rows: Int32,
        stride_pf_b_i64: Int64,
        stride_pf_r_i64: Int64,
        row_i64: Int64,
        stride_scale_r: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        v_tile, k, b = cute.arch.block_idx()

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        ns = num_sampled[b]
        acc = cutlass.max(ns - Int32(1), Int32(0))
        if v_tile == Int32(0) and tidx == Int32(0):
            if k == Int32(0):
                bonus_pos_out[b] = anchor_pos[b] + Int64(acc + Int32(1))
            if cutlass.const_expr(self.has_inv_scale):
                acc_c = cutlass.min(acc, steps)
                val = inv_scale_table[acc_c * stride_scale_r + k]
                inv_scale_out[b * steps + k] = val

        pf_row = cutlass.min(acc + k, prefetch_rows - Int32(1))
        src_base = Int64(b) * stride_pf_b_i64 + Int64(pf_row) * stride_pf_r_i64
        dst_base = Int64(b * steps + k) * row_i64
        col_start = Int64(v_tile) * Int64(_SF_PREFETCH_CHUNK_I64)
        col_end = cutlass.min(col_start + Int64(_SF_PREFETCH_CHUNK_I64), row_i64)
        idx = col_start + Int64(tidx) * Int64(2)
        while idx + Int64(1) < col_end:
            v0 = prefetched_i64[src_base + idx]
            v1 = prefetched_i64[src_base + idx + Int64(1)]
            out_i64[dst_base + idx] = v0
            out_i64[dst_base + idx + Int64(1)] = v1
            idx = idx + Int64(_SF_PREFETCH_GATHER_THREADS * 2)
        if idx < col_end:
            out_i64[dst_base + idx] = prefetched_i64[src_base + idx]


@functools.cache
def _compile_stage_propose_inputs(use_pdl: bool = True):
    return cute.compile(
        StageProposeInputsKernel(use_pdl=use_pdl),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        Int32(1),
        Int32(128),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_sf_prep_draft(
    has_inv_scale: bool,
    use_pdl: bool = True,
):
    return cute.compile(
        SfPrepDraftKernel(
            has_inv_scale=has_inv_scale,
            use_pdl=use_pdl,
        ),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        Int32(1),
        Int32(7),
        Int32(8192),
        Int32(512),
        Int32(512),
        Int32(7),
        Int32(15),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_tf_prep(
    has_inv_scale: bool,
    out_steps: int,
    stage_draft: bool = True,
    use_pdl: bool = True,
):
    return cute.compile(
        TfPrepKernel(
            has_inv_scale=has_inv_scale,
            out_steps=out_steps,
            stage_draft=stage_draft,
            use_pdl=use_pdl,
        ),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        Int32(16),
        Int32(1),
        Int32(16),
        Int32(1),
        Int32(17),
        Int32(0),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_tf_verify_prep(use_pdl: bool = True):
    return cute.compile(
        TfVerifyPrepKernel(use_pdl=use_pdl),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(
            Int32, (cute.sym_int32(),), (cute.sym_int32(),), assumed_align=4
        ),
        make_fake_tensor(
            Int32, (cute.sym_int32(),), (cute.sym_int32(),), assumed_align=4
        ),
        make_fake_tensor(
            Int32,
            (cute.sym_int32(), cute.sym_int32()),
            (cute.sym_int32(), 1),
            assumed_align=4,
        ),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(
            Int32,
            (cute.sym_int32(), cute.sym_int32()),
            (cute.sym_int32(), 1),
            assumed_align=4,
        ),
        Int32(1),
        Int32(1),
        Int32(16),
        Int32(1024),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def _compile_sf_prep_prefetched_logits(
    has_inv_scale: bool,
    use_pdl: bool = True,
):
    return cute.compile(
        SfPrepPrefetchedLogitsKernel(
            has_inv_scale=has_inv_scale,
            use_pdl=use_pdl,
        ),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=8),
        make_fake_tensor(Float32, (cute.sym_int32(),), (1,), assumed_align=4),
        Int32(1),
        Int32(7),
        Int32(14),
        Int64(14 * 65568),
        Int64(65568),
        Int64(65568),
        Int32(7),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def cutedsl_stage_propose_inputs(
    in_temp: torch.Tensor,
    in_seeds: torch.Tensor,
    in_idx: torch.Tensor,
    in_num_sampled: torch.Tensor,
    last_sampled: torch.Tensor,
    out_temp: torch.Tensor,
    out_seeds: torch.Tensor,
    out_idx: torch.Tensor,
    out_num_sampled: torch.Tensor,
    out_prev: torch.Tensor,
    num_reqs: int,
    max_num_reqs: int,
    *,
    use_pdl: bool = True,
) -> None:
    fn = _compile_stage_propose_inputs(use_pdl=use_pdl)
    fn(
        in_temp,
        in_seeds,
        in_idx,
        in_num_sampled,
        last_sampled,
        out_temp,
        out_seeds,
        out_idx,
        out_num_sampled,
        out_prev,
        num_reqs,
        max_num_reqs,
    )


def cutedsl_sf_prep_draft(
    num_sampled: torch.Tensor,
    anchor_pos: torch.Tensor,
    canvas_hidden: torch.Tensor,
    inv_scale_table: torch.Tensor | None,
    bonus_pos_out: torch.Tensor,
    hidden_out: torch.Tensor,
    inv_scale_out: torch.Tensor | None,
    dummy_f32: torch.Tensor,
    num_reqs: int,
    steps: int,
    max_row: int,
    *,
    use_pdl: bool = True,
) -> None:
    has_inv_scale = inv_scale_table is not None and inv_scale_out is not None
    ch_i64 = canvas_hidden.view(torch.int64)
    out_i64 = hidden_out.view(torch.int64).reshape(-1)
    fn = _compile_sf_prep_draft(
        has_inv_scale=has_inv_scale,
        use_pdl=use_pdl,
    )
    fn(
        num_sampled,
        anchor_pos,
        ch_i64.reshape(-1),
        dummy_f32 if inv_scale_table is None else inv_scale_table.reshape(-1),
        bonus_pos_out,
        out_i64,
        dummy_f32 if inv_scale_out is None else inv_scale_out.reshape(-1),
        num_reqs,
        steps,
        ch_i64.stride(0),
        ch_i64.stride(1),
        hidden_out.shape[-1] // 4,
        1 if inv_scale_table is None else inv_scale_table.stride(0),
        max_row,
    )


def cutedsl_tf_prep(
    num_sampled: torch.Tensor,
    anchor_pos: torch.Tensor,
    inv_scale_table: torch.Tensor | None,
    bonus_pos_out: torch.Tensor,
    bonus_pos_shifted_out: torch.Tensor,
    num_accepted_out: torch.Tensor,
    inv_scale_out: torch.Tensor | None,
    dummy_f32: torch.Tensor,
    num_reqs: int,
    steps: int,
    first: int,
    *,
    prev_tokens: torch.Tensor | None = None,
    draft_ids_out: torch.Tensor | None = None,
    draft_pos_out: torch.Tensor | None = None,
    draft_context_lens_out: torch.Tensor | None = None,
    draft_rows: int = 0,
    mask_token_id: int = 0,
    use_pdl: bool = True,
) -> None:
    has_inv_scale = inv_scale_table is not None and inv_scale_out is not None
    out_steps = steps - first
    stage_draft = (
        prev_tokens is not None
        and draft_ids_out is not None
        and draft_pos_out is not None
        and draft_context_lens_out is not None
        and draft_rows > 0
        and draft_rows >= out_steps
    )
    fn = _compile_tf_prep(
        has_inv_scale=has_inv_scale,
        out_steps=out_steps,
        stage_draft=stage_draft,
        use_pdl=use_pdl,
    )
    fn(
        num_sampled,
        anchor_pos,
        prev_tokens if stage_draft else anchor_pos,
        dummy_f32 if inv_scale_table is None else inv_scale_table.reshape(-1),
        bonus_pos_out,
        bonus_pos_shifted_out,
        num_accepted_out,
        dummy_f32 if inv_scale_out is None else inv_scale_out.reshape(-1),
        draft_ids_out if stage_draft else num_accepted_out,
        draft_pos_out if stage_draft else bonus_pos_out,
        draft_context_lens_out if stage_draft else num_accepted_out,
        1 if inv_scale_table is None else inv_scale_table.stride(0),
        num_reqs,
        steps,
        first,
        draft_rows if stage_draft else 1,
        mask_token_id,
    )


def cutedsl_tf_verify_prep(
    starts: torch.Tensor,
    positions: torch.Tensor,
    state_d: torch.Tensor | None,
    state_p: torch.Tensor | None,
    block_table: torch.Tensor,
    anchors_out: torch.Tensor,
    draft_state_out: torch.Tensor,
    draft_bt_out: torch.Tensor,
    num_decodes: int,
    num_reqs: int,
    num_tokens: int,
    *,
    use_pdl: bool = True,
) -> None:
    if num_reqs <= 0:
        return
    bt_cols = block_table.shape[1]
    fn = _compile_tf_verify_prep(use_pdl=use_pdl)
    fn(
        starts,
        positions,
        state_d if (num_decodes > 0 and state_d is not None) else starts,
        state_p if (num_reqs > num_decodes and state_p is not None) else starts,
        block_table,
        anchors_out,
        draft_state_out,
        draft_bt_out,
        num_decodes,
        num_reqs,
        num_tokens,
        bt_cols,
    )


def cutedsl_sf_prep_prefetched_logits(
    num_sampled: torch.Tensor,
    anchor_pos: torch.Tensor,
    prefetched_logits: torch.Tensor,
    inv_scale_table: torch.Tensor | None,
    bonus_pos_out: torch.Tensor,
    logits_out: torch.Tensor,
    inv_scale_out: torch.Tensor | None,
    dummy_f32: torch.Tensor,
    num_reqs: int,
    steps: int,
    prefetch_rows: int,
    *,
    use_pdl: bool = True,
) -> None:
    has_inv_scale = inv_scale_table is not None and inv_scale_out is not None
    pf_i64 = prefetched_logits.view(torch.int64)
    out_i64 = logits_out.view(torch.int64).reshape(-1)
    fn = _compile_sf_prep_prefetched_logits(
        has_inv_scale=has_inv_scale,
        use_pdl=use_pdl,
    )
    fn(
        num_sampled,
        anchor_pos,
        pf_i64.reshape(-1),
        dummy_f32 if inv_scale_table is None else inv_scale_table.reshape(-1),
        bonus_pos_out,
        out_i64,
        dummy_f32 if inv_scale_out is None else inv_scale_out.reshape(-1),
        num_reqs,
        steps,
        prefetch_rows,
        pf_i64.stride(0),
        pf_i64.stride(1),
        logits_out.shape[-1] // 4,
        1 if inv_scale_table is None else inv_scale_table.stride(0),
    )
