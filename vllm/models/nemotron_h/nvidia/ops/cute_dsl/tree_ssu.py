# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba2 selective state update over the nodes of a draft tree (CuTe DSL).

The decode step of a Mamba2 layer advances the state `h` of a request by one
row, per head and per row of the head:

    dt = softplus(dt + dt_bias)
    h  = exp(A * dt) * h + B * (dt * x)
    y  = sum(h * C) + D * x

On a LiteTree verify step the rows are the nodes of a draft tree in node
order, and a node continues the state of its parent. Which state a node
continues and where its own state goes arrive as three int32 index tables of
the step.

With FlashInfer ReplaySSM a request keeps one state slot: a checkpoint, plus a
ring of the x, B and dt rows committed since. The update then first replays
those rows on the checkpoint, as the stock kernels do, stores no node state,
and appends the rows of every node to the ring, where `checkpointing_ssu`
appends the rows of a chain. On a step that the ring trackers checkpoint it
also leaves the committed state in the slot, as the stock kernel does.
"""

import math
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_tensor

from vllm.cute_utils import cvt
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# A block of 128 threads owns 16 state rows of one head, 8 lanes (threads) of
# a warp share a row, and a thread keeps its eighth of the row in fp32
# registers from the first node to the last. The layout does not depend on the
# number of nodes.
_ROWS_PER_BLOCK = 16
_LANES_PER_ROW = 8
_THREADS = _ROWS_PER_BLOCK * _LANES_PER_ROW
# Declared to the launch as the blocks that must fit one SM, which bounds the
# registers and the shared memory the compiler may give a block. A speed hint.
_MIN_BLOCKS_PER_SM = 4


class TreeSelectiveStateUpdateKernel(
    VllmCuTeDSLJitKernel["TreeSelectiveStateUpdateKernel.CompileKey"]
):
    """Selective state update of the tree nodes of each request.

    The nodes are visited in node order with the running state in fp32
    registers. A state reaches a child in fp32 and is rounded to bf16, to
    nearest even, only where it is stored. Compute capability 10.x.
    """

    @dataclass(frozen=True)
    class CompileKey:
        num_heads: int
        head_dim: int
        state_size: int
        num_groups: int
        # The rows of a request on a tree step, and the carry slots: the fp32
        # states that can be saved at one time for a later child.
        num_nodes: int
        num_carry_slots: int
        # FlashInfer ReplaySSM caches (see the module docstring).
        replay: bool = False

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        num_heads = compile_key.num_heads
        head_dim = compile_key.head_dim
        state_size = compile_key.state_size
        num_nodes = compile_key.num_nodes
        num_carry_slots = compile_key.num_carry_slots
        replay = compile_key.replay
        if (
            head_dim % _ROWS_PER_BLOCK
            or state_size % (8 * _LANES_PER_ROW)
            or num_heads % compile_key.num_groups
        ):
            raise ValueError(
                f"TreeSelectiveStateUpdateKernel requires head_dim % {_ROWS_PER_BLOCK} "
                f"== 0, state_size % {8 * _LANES_PER_ROW} == 0 and num_heads % "
                f"num_groups == 0, got {compile_key}"
            )
        if not 1 <= num_nodes <= _THREADS:
            raise ValueError(
                f"TreeSelectiveStateUpdateKernel requires 1 to {_THREADS} nodes: "
                "thread i of a block stages dt, the decay and the index-table "
                f"entries of node i, got {compile_key}"
            )
        if num_carry_slots < 1:
            raise ValueError(
                "TreeSelectiveStateUpdateKernel requires at least one carry slot: "
                "the shared array of the saved states cannot be empty, got "
                f"{compile_key}"
            )
        heads_per_group = num_heads // compile_key.num_groups
        blocks_per_head = head_dim // _ROWS_PER_BLOCK
        # What a thread holds of its state row: fp32 values, and the same as
        # 16-byte chunks of 8 bf16 values.
        values = state_size // _LANES_PER_ROW
        chunks = values // 8
        # 16-byte chunks of a row of B or C, and of the output rows of a block.
        row_chunks = state_size // 8
        out_chunks = _ROWS_PER_BLOCK // 8
        # What a block stages and stores, one item per thread and pass.
        x_values = num_nodes * _ROWS_PER_BLOCK
        out_stores = num_nodes * out_chunks

        def aligned(width: int, *shape: int) -> int:
            return -(-width * math.prod(shape) // 16) * 16

        # Shared memory of a block: every array starts on a 16-byte boundary.
        smem_bytes = (
            aligned(4, _THREADS, values, num_carry_slots)
            + 2 * aligned(2, state_size, num_nodes)
            + 2 * aligned(4, _ROWS_PER_BLOCK, num_nodes)
            + 5 * aligned(4, num_nodes)
        )
        capacity = cutlass.memory.get_smem_capacity_in_bytes()
        if smem_bytes > capacity:
            raise ValueError(
                f"TreeSelectiveStateUpdateKernel requires {smem_bytes} bytes of shared "
                f"memory per block for {compile_key}, this GPU has {capacity}"
            )

        # What the kernel computes: the recurrence of the module docstring
        # for every node of a tree step, each node from the state of its
        # parent: the output row `y` of every node, and its state, stored in
        # the state slot that `state_col` names.
        # Grid `(num_reqs, num_heads, head_dim / _ROWS_PER_BLOCK)`, `_THREADS`
        # threads per block. A block takes `_ROWS_PER_BLOCK` rows of the
        # state of one head of one request through all nodes, in node order.
        # `_LANES_PER_ROW` threads share a state row, so a warp holds four
        # rows. A thread keeps its part of the row, `state_size /
        # _LANES_PER_ROW` values, in fp32 registers from the first node to the
        # last. For every node it loads the saved state of the node's parent
        # if `carry_load` names a carry slot (the parent is not the row
        # before), applies the recurrence, adds its part of `y` (summed over
        # the threads of the row), saves the state if `carry_save` names a
        # carry slot (a later child needs it) and stores it, rounded to bf16,
        # in the node's state slot.
        # Shared memory of a block: the carry slots, i.e. the saved fp32
        # states; `B` and `C` of the request's rows; `x` and `y` of the
        # block's rows for every node; and per node `dt`, the decay
        # `exp(A * dt)`, its two carry slots and its state slot.
        # Arguments: as `__call__` documents them.
        @cute.kernel
        def device_kernel(
            state: cute.Tensor,
            x: cute.Tensor,
            dt: cute.Tensor,
            a: cute.Tensor,
            b: cute.Tensor,
            c: cute.Tensor,
            d: cute.Tensor,
            dt_bias: cute.Tensor,
            state_indices: cute.Tensor,
            num_accepted_tokens: cute.Tensor,
            cu_seqlens: cute.Tensor,
            out: cute.Tensor,
            carry_load: cute.Tensor,
            carry_save: cute.Tensor,
            state_col: cute.Tensor,
            # ReplaySSM only; other tensors stand in for them otherwise.
            x_ring: cute.Tensor,
            b_ring: cute.Tensor,
            dt_ring: cute.Tensor,
            trackers: cute.Tensor,
        ):
            thread, _, _ = cute.arch.thread_idx()
            request, head, block = cute.arch.block_idx()
            lane = thread % _LANES_PER_ROW
            block_row = thread // _LANES_PER_ROW
            row = block * _ROWS_PER_BLOCK + block_row
            group = head // heads_per_group

            smem = cutlass.memory.SmemAllocator()
            # The thread is the first (fastest) mode: the lanes of a warp then
            # touch consecutive words, and saving a state costs no bank
            # conflict.
            s_carry = smem.allocate_tensor(
                Float32,
                cute.make_layout((_THREADS, values, num_carry_slots)),
                byte_alignment=16,
            )
            s_b = smem.allocate_tensor(
                BFloat16, cute.make_layout((state_size, num_nodes)), byte_alignment=16
            )
            s_c = smem.allocate_tensor(
                BFloat16, cute.make_layout((state_size, num_nodes)), byte_alignment=16
            )
            s_x = smem.allocate_tensor(
                Float32,
                cute.make_layout((_ROWS_PER_BLOCK, num_nodes)),
                byte_alignment=16,
            )
            s_y = smem.allocate_tensor(
                Float32,
                cute.make_layout((_ROWS_PER_BLOCK, num_nodes)),
                byte_alignment=16,
            )
            s_dt = smem.allocate_tensor(Float32, cute.make_layout((num_nodes,)), 16)
            s_decay = smem.allocate_tensor(Float32, cute.make_layout((num_nodes,)), 16)
            s_load = smem.allocate_tensor(Int32, cute.make_layout((num_nodes,)), 16)
            s_save = smem.allocate_tensor(Int32, cute.make_layout((num_nodes,)), 16)
            s_slot = smem.allocate_tensor(Int32, cute.make_layout((num_nodes,)), 16)

            # bf16 moves in 16-byte chunks, as four words of two values each.
            copy_chunk = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Uint32, num_bits_per_copy=128
            )
            state_chunks = cute.logical_divide(state, (None, None, None, 8))
            b_chunks = cute.logical_divide(b, (None, None, 8))
            c_chunks = cute.logical_divide(c, (None, None, 8))
            out_row_chunks = cute.logical_divide(out, (None, None, 8))
            s_b_chunks = cute.logical_divide(s_b, (8, None))
            s_c_chunks = cute.logical_divide(s_c, (8, None))
            words = cute.make_rmem_tensor((4,), Uint32)
            b_words = cute.make_rmem_tensor((4,), Uint32)
            c_words = cute.make_rmem_tensor((4,), Uint32)
            h = cute.make_rmem_tensor((values,), Float32)

            first_row = cu_seqlens[request]
            if cutlass.const_expr(replay):
                # The request's one slot, the live slot.
                start_slot = state_indices[request, 0]
            else:
                # As the stock kernel: the state of the last row the request
                # accepted in the step before.
                start_slot = state_indices[
                    request, cutlass.max(num_accepted_tokens[request] - 1, 0)
                ]
            a_head = a[head]
            d_head = d[head].to(Float32)

            # Stage what the threads of the block share. B and C of the
            # request's rows: one 16-byte chunk per thread and pass.
            for staged in cutlass.range_constexpr(0, num_nodes * row_chunks, _THREADS):
                if staged + thread < num_nodes * row_chunks:
                    bc_node = (staged + thread) // row_chunks
                    bc_chunk = (staged + thread) % row_chunks
                    b_chunk = b_chunks[first_row + bc_node, group, (None, bc_chunk)]
                    s_b_chunk = s_b_chunks[(None, bc_chunk), bc_node]
                    cute.copy(copy_chunk, cute.recast_tensor(b_chunk, Uint32), words)
                    cute.copy(copy_chunk, words, cute.recast_tensor(s_b_chunk, Uint32))
                    c_chunk = c_chunks[first_row + bc_node, group, (None, bc_chunk)]
                    s_c_chunk = s_c_chunks[(None, bc_chunk), bc_node]
                    cute.copy(copy_chunk, cute.recast_tensor(c_chunk, Uint32), words)
                    cute.copy(copy_chunk, words, cute.recast_tensor(s_c_chunk, Uint32))
            # x of the block's rows for every node, one value per thread and
            # pass: value v is row v % 16 of node v // 16.
            for staged in cutlass.range_constexpr(0, x_values, _THREADS):
                x_index = thread if cutlass.const_expr(staged == 0) else staged + thread
                if cutlass.const_expr(staged + _THREADS <= x_values):
                    # A full pass: every thread has a value.
                    x_node = x_index // _ROWS_PER_BLOCK
                    x_row = x_index % _ROWS_PER_BLOCK
                    s_x[x_row, x_node] = x[
                        first_row + x_node, head, block * _ROWS_PER_BLOCK + x_row
                    ].to(Float32)
                else:
                    # The last pass: the values end before the threads do.
                    if x_index < x_values:
                        x_node = x_index // _ROWS_PER_BLOCK
                        x_row = x_index % _ROWS_PER_BLOCK
                        s_x[x_row, x_node] = x[
                            first_row + x_node, head, block * _ROWS_PER_BLOCK + x_row
                        ].to(Float32)
            # Per node: dt, the decay exp(A * dt) and the node's entries of the
            # index tables, with the pool slot already resolved. Thread i
            # serves node i.
            if thread < num_nodes:
                dt_row = dt[first_row + thread, head].to(Float32)
                dt_raw = dt_row + dt_bias[head].to(Float32)
                # softplus as the stock kernels spell it, so that dt is the
                # dt of a chain step up to the last bit of `exp` and `log`.
                dt_soft = cute.math.log(1.0 + cute.math.exp(dt_raw))
                dt_node = dt_raw if dt_raw > 20.0 else dt_soft
                s_dt[thread] = dt_node
                s_decay[thread] = cute.math.exp(a_head * dt_node)
                s_load[thread] = carry_load[request, thread]
                s_save[thread] = carry_save[request, thread]
                if cutlass.const_expr(replay):
                    # No node state is stored.
                    s_slot[thread] = Int32(NULL_BLOCK_ID)
                else:
                    node_slot = state_indices[request, state_col[request, thread]]
                    # A request that starts on the null block stores no state.
                    s_slot[thread] = (
                        Int32(NULL_BLOCK_ID)
                        if start_slot == NULL_BLOCK_ID
                        else node_slot
                    )

            # The start state of this thread's columns; zeros on the null block.
            h.fill(0.0)
            if start_slot != NULL_BLOCK_ID:
                for chunk in cutlass.range_constexpr(chunks):
                    start_chunk = state_chunks[
                        Int64(start_slot),
                        head,
                        row,
                        (None, chunk * _LANES_PER_ROW + lane),
                    ]
                    cute.copy(
                        copy_chunk, cute.recast_tensor(start_chunk, Uint32), words
                    )
                    for pair in cutlass.range_constexpr(4):
                        start_even, start_odd = cvt.bf16x2_to_fp32x2(words[pair])
                        h[chunk * 8 + 2 * pair] = start_even
                        h[chunk * 8 + 2 * pair + 1] = start_odd
            if cutlass.const_expr(replay):
                # The ring rows that the trackers of the live slot hold, from
                # `ring_start` on (mod the ring length), and where the rows of
                # the nodes go: behind them. The trackers checkpoint a step
                # whose rows overflow the replay window of ring_len - N rows.
                ring_len = x_ring.shape[2]
                ring_start = trackers[Int64(start_slot), 0]
                committed = trackers[Int64(start_slot), 1]
                ring_base = ring_start + committed
                b_ring_chunks = cute.logical_divide(b_ring, (None, None, None, 8))
                if start_slot != NULL_BLOCK_ID:
                    # The committed state: the recurrence over the ring rows,
                    # whose dt is already the softplus.
                    for replayed in cutlass.range(committed, unroll=1):
                        ring_row = (ring_start + replayed) % ring_len
                        ring_dt = dt_ring[Int64(start_slot), head, ring_row]
                        ring_decay = cute.math.exp(a_head * ring_dt)
                        ring_dt_x = ring_dt * x_ring[
                            Int64(start_slot), head, ring_row, row
                        ].to(Float32)
                        # Names used nowhere else: they live in a device loop.
                        for ring_chunk in cutlass.range_constexpr(chunks):
                            ring_b = b_ring_chunks[
                                Int64(start_slot),
                                group,
                                ring_row,
                                (None, ring_chunk * _LANES_PER_ROW + lane),
                            ]
                            cute.copy(
                                copy_chunk, cute.recast_tensor(ring_b, Uint32), b_words
                            )
                            for ring_pair in cutlass.range_constexpr(4):
                                ring_col = ring_chunk * 8 + 2 * ring_pair
                                ring_b_even, ring_b_odd = cvt.bf16x2_to_fp32x2(
                                    b_words[ring_pair]
                                )
                                ring_bx_even, ring_bx_odd = cute.arch.mul_packed_f32x2(
                                    (ring_b_even, ring_b_odd), (ring_dt_x, ring_dt_x)
                                )
                                ring_h_even, ring_h_odd = cute.arch.fma_packed_f32x2(
                                    (ring_decay, ring_decay),
                                    (h[ring_col], h[ring_col + 1]),
                                    (ring_bx_even, ring_bx_odd),
                                )
                                h[ring_col] = ring_h_even
                                h[ring_col + 1] = ring_h_odd
                    # A checkpoint step leaves the committed state in the live
                    # slot, where the stock kernel leaves the state it replayed.
                    if committed + num_nodes > ring_len - num_nodes:
                        for chunk in cutlass.range_constexpr(chunks):
                            for pair in cutlass.range_constexpr(4):
                                words[pair] = cvt.fp32x2_to_bf16x2(
                                    h[chunk * 8 + 2 * pair], h[chunk * 8 + 2 * pair + 1]
                                )
                            live_chunk = state_chunks[
                                Int64(start_slot),
                                head,
                                row,
                                (None, chunk * _LANES_PER_ROW + lane),
                            ]
                            cute.copy(
                                copy_chunk,
                                words,
                                cute.recast_tensor(live_chunk, Uint32),
                            )
                    # The rows of the nodes into the ring: x of the block's
                    # rows, one value per thread and pass; dt of the head, by
                    # the first block; B of the group, by the first block of
                    # its first head, one 16-byte chunk per thread and pass.
                    for staged in cutlass.range_constexpr(0, x_values, _THREADS):
                        if staged + thread < x_values:
                            x_ring_node = (staged + thread) // _ROWS_PER_BLOCK
                            x_ring_col = (
                                block * _ROWS_PER_BLOCK
                                + (staged + thread) % _ROWS_PER_BLOCK
                            )
                            x_ring[
                                Int64(start_slot),
                                head,
                                (ring_base + x_ring_node) % ring_len,
                                x_ring_col,
                            ] = x[first_row + x_ring_node, head, x_ring_col]
                    if block == 0 and thread < num_nodes:
                        dt_ring[
                            Int64(start_slot), head, (ring_base + thread) % ring_len
                        ] = s_dt[thread]
                    if block == 0 and head % heads_per_group == 0:
                        for staged in cutlass.range_constexpr(
                            0, num_nodes * row_chunks, _THREADS
                        ):
                            if staged + thread < num_nodes * row_chunks:
                                b_ring_node = (staged + thread) // row_chunks
                                b_ring_chunk = (staged + thread) % row_chunks
                                node_b = b_chunks[
                                    first_row + b_ring_node, group, (None, b_ring_chunk)
                                ]
                                cute.copy(
                                    copy_chunk,
                                    cute.recast_tensor(node_b, Uint32),
                                    words,
                                )
                                ring_b_row = b_ring_chunks[
                                    Int64(start_slot),
                                    group,
                                    (ring_base + b_ring_node) % ring_len,
                                    (None, b_ring_chunk),
                                ]
                                cute.copy(
                                    copy_chunk,
                                    words,
                                    cute.recast_tensor(ring_b_row, Uint32),
                                )
            cute.arch.sync_threads()

            for node in cutlass.range_constexpr(num_nodes):
                # A thread only loads carry values it saved itself, so the
                # node loop needs no barrier.
                load_slot = s_load[node]
                if load_slot >= 0:
                    for value in cutlass.range_constexpr(values):
                        h[value] = s_carry[thread, value, load_slot]

                decay = s_decay[node]
                x_value = s_x[block_row, node]
                dt_x = s_dt[node] * x_value
                # The recurrence and the sum over the state columns, two
                # columns per instruction, in the order of the stock kernel.
                y_even = Float32(0.0)
                y_odd = Float32(0.0)
                for chunk in cutlass.range_constexpr(chunks):
                    b_node = s_b_chunks[(None, chunk * _LANES_PER_ROW + lane), node]
                    c_node = s_c_chunks[(None, chunk * _LANES_PER_ROW + lane), node]
                    cute.copy(copy_chunk, cute.recast_tensor(b_node, Uint32), b_words)
                    cute.copy(copy_chunk, cute.recast_tensor(c_node, Uint32), c_words)
                    for pair in cutlass.range_constexpr(4):
                        column = chunk * 8 + 2 * pair
                        b_even, b_odd = cvt.bf16x2_to_fp32x2(b_words[pair])
                        c_even, c_odd = cvt.bf16x2_to_fp32x2(c_words[pair])
                        bx_even, bx_odd = cute.arch.mul_packed_f32x2(
                            (b_even, b_odd), (dt_x, dt_x)
                        )
                        h_even, h_odd = cute.arch.fma_packed_f32x2(
                            (decay, decay),
                            (h[column], h[column + 1]),
                            (bx_even, bx_odd),
                        )
                        y_even, y_odd = cute.arch.fma_packed_f32x2(
                            (h_even, h_odd), (c_even, c_odd), (y_even, y_odd)
                        )
                        h[column] = h_even
                        h[column + 1] = h_odd
                y = cute.arch.warp_reduction_sum(
                    y_even + y_odd, threads_in_group=_LANES_PER_ROW
                )
                if lane == 0:
                    s_y[block_row, node] = y + d_head * x_value

                save_slot = s_save[node]
                if save_slot >= 0:
                    for value in cutlass.range_constexpr(values):
                        s_carry[thread, value, save_slot] = h[value]

                # The state of the node, rounded to nearest even, into its
                # pool slot. A slot on the null block is skipped, as in the
                # stock kernel.
                slot = s_slot[node]
                if slot != NULL_BLOCK_ID:
                    for chunk in cutlass.range_constexpr(chunks):
                        for pair in cutlass.range_constexpr(4):
                            words[pair] = cvt.fp32x2_to_bf16x2(
                                h[chunk * 8 + 2 * pair], h[chunk * 8 + 2 * pair + 1]
                            )
                        node_chunk = state_chunks[
                            Int64(slot),
                            head,
                            row,
                            (None, chunk * _LANES_PER_ROW + lane),
                        ]
                        cute.copy(
                            copy_chunk, words, cute.recast_tensor(node_chunk, Uint32)
                        )

            # The output rows of the block, rounded to nearest even: one
            # 16-byte chunk per thread and pass.
            cute.arch.sync_threads()
            for stored in cutlass.range_constexpr(0, out_stores, _THREADS):
                out_index = (
                    thread if cutlass.const_expr(stored == 0) else stored + thread
                )
                if out_index < out_stores:
                    out_node = out_index // out_chunks
                    out_chunk = out_index % out_chunks
                    for pair in cutlass.range_constexpr(4):
                        words[pair] = cvt.fp32x2_to_bf16x2(
                            s_y[out_chunk * 8 + 2 * pair, out_node],
                            s_y[out_chunk * 8 + 2 * pair + 1, out_node],
                        )
                    out_rows = out_row_chunks[
                        first_row + out_node,
                        head,
                        (None, block * out_chunks + out_chunk),
                    ]
                    cute.copy(copy_chunk, words, cute.recast_tensor(out_rows, Uint32))

        @cute.jit
        def host_entrypoint(
            state: cute.Tensor,
            x: cute.Tensor,
            dt: cute.Tensor,
            a: cute.Tensor,
            b: cute.Tensor,
            c: cute.Tensor,
            d: cute.Tensor,
            dt_bias: cute.Tensor,
            state_indices: cute.Tensor,
            num_accepted_tokens: cute.Tensor,
            cu_seqlens: cute.Tensor,
            out: cute.Tensor,
            carry_load: cute.Tensor,
            carry_save: cute.Tensor,
            state_col: cute.Tensor,
            x_ring: cute.Tensor,
            b_ring: cute.Tensor,
            dt_ring: cute.Tensor,
            trackers: cute.Tensor,
            stream: CUstream,
        ):
            """Launch `device_kernel` on `stream`: grid (requests, heads, blocks
            of `_ROWS_PER_BLOCK` state rows)."""
            device_kernel(
                state,
                x,
                dt,
                a,
                b,
                c,
                d,
                dt_bias,
                state_indices,
                num_accepted_tokens,
                cu_seqlens,
                out,
                carry_load,
                carry_save,
                state_col,
                x_ring,
                b_ring,
                dt_ring,
                trackers,
            ).launch(
                grid=(cu_seqlens.shape[0] - 1, num_heads, blocks_per_head),
                block=(_THREADS, 1, 1),
                stream=stream,
                min_blocks_per_mp=_MIN_BLOCKS_PER_SM,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self,
        *,
        num_heads: int,
        head_dim: int,
        state_size: int,
        num_groups: int,
        num_nodes: int,
        num_carry_slots: int,
        replay: bool = False,
    ) -> CompileKey:
        return self.CompileKey(
            num_heads=num_heads,
            head_dim=head_dim,
            state_size=state_size,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_carry_slots=num_carry_slots,
            replay=replay,
        )

    def get_warmup_keys(
        self,
        *,
        num_heads: int,
        head_dim: int,
        state_size: int,
        num_groups: int,
        num_nodes: int,
        num_carry_slots: int,
        replay: bool = False,
    ) -> list[CompileKey]:
        """The key of one Mamba2 layer, from the shape it has on this rank, on
        steps of `num_nodes` rows that save up to `num_carry_slots` states,
        with ReplaySSM caches if `replay`."""
        return self._trace_dispatch(self.dispatch)(
            num_heads=num_heads,
            head_dim=head_dim,
            state_size=state_size,
            num_groups=num_groups,
            num_nodes=num_nodes,
            num_carry_slots=num_carry_slots,
            replay=replay,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_heads = compile_key.num_heads
        head_dim = compile_key.head_dim
        state_size = compile_key.state_size
        num_nodes = compile_key.num_nodes
        rows = cute.sym_int()

        def table() -> Any:
            # At least one row per request, in any row stride.
            return make_fake_tensor(
                Int32, (cute.sym_int(), num_nodes), (cute.sym_int(), 1)
            )

        def groups() -> Any:
            # B or C: a slice of the rows the convolution wrote, read in
            # 16-byte chunks.
            return make_fake_tensor(
                BFloat16,
                (rows, compile_key.num_groups, state_size),
                (cute.sym_int(divisibility=8), state_size, 1),
                assumed_align=16,
            )

        def per_head(dtype: Any) -> Any:
            return make_fake_tensor(dtype, (num_heads,), (1,))

        def pool() -> Any:
            # The pool of states, one block per slot, in the block stride of
            # the cache.
            return make_fake_tensor(
                BFloat16,
                (cute.sym_int(), num_heads, head_dim, state_size),
                (
                    cute.sym_int64(divisibility=8),
                    head_dim * state_size,
                    state_size,
                    1,
                ),
                assumed_align=16,
            )

        if compile_key.replay:
            # state_indices: the live slot in column 0. The rings and the
            # trackers in the block stride of the cache, rows of B in 16-byte
            # chunks.
            state_indices = make_fake_tensor(
                Int32, (cute.sym_int(), cute.sym_int()), (cute.sym_int(), 1)
            )
            ring = (
                make_fake_tensor(
                    BFloat16,
                    (cute.sym_int(), num_heads, cute.sym_int(), head_dim),
                    (cute.sym_int64(), cute.sym_int(), head_dim, 1),
                ),
                make_fake_tensor(
                    BFloat16,
                    (
                        cute.sym_int(),
                        compile_key.num_groups,
                        cute.sym_int(),
                        state_size,
                    ),
                    (
                        cute.sym_int64(divisibility=8),
                        cute.sym_int(divisibility=8),
                        state_size,
                        1,
                    ),
                    assumed_align=16,
                ),
                make_fake_tensor(
                    Float32,
                    (cute.sym_int(), num_heads, cute.sym_int()),
                    (cute.sym_int64(), cute.sym_int(), 1),
                ),
                make_fake_tensor(Int32, (cute.sym_int(), 2), (cute.sym_int64(), 1)),
            )
        else:
            # Stand-ins for the rings and the trackers, as `__call__` passes
            # them.
            state_indices = table()
            ring = (pool(), pool(), pool(), table())

        return (
            pool(),
            # x
            make_fake_tensor(
                BFloat16, (rows, num_heads, head_dim), (cute.sym_int(), head_dim, 1)
            ),
            # dt
            make_fake_tensor(BFloat16, (rows, num_heads), (cute.sym_int(), 1)),
            # A, B, C, D, dt_bias
            per_head(Float32),
            groups(),
            groups(),
            per_head(BFloat16),
            per_head(BFloat16),
            # state_indices, num_accepted_tokens, cu_seqlens
            state_indices,
            make_fake_tensor(Int32, (cute.sym_int(),), (1,)),
            make_fake_tensor(Int32, (cute.sym_int(),), (1,)),
            # out, written in 16-byte chunks
            make_fake_tensor(
                BFloat16,
                (rows, num_heads, head_dim),
                (cute.sym_int(divisibility=8), head_dim, 1),
                assumed_align=16,
            ),
            # carry_load, carry_save, state_col
            table(),
            table(),
            table(),
            # x_ring, b_ring, dt_ring, trackers
            *ring,
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        state: torch.Tensor,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor,
        state_indices: torch.Tensor,
        num_accepted_tokens: torch.Tensor,
        cu_seqlens: torch.Tensor,
        out: torch.Tensor,
        carry_load: torch.Tensor,
        carry_save: torch.Tensor,
        state_col: torch.Tensor,
        num_carry_slots: int,
        ring: tuple[torch.Tensor, ...] | None = None,
    ) -> CuTeDSLLaunchSpec["TreeSelectiveStateUpdateKernel.CompileKey"]:
        """Run the state update of a tree step: `N` rows per request, row
        `cu_seqlens[r] + i` being node `i` of request `r`.

        The operands are those of the decode branch of `MambaMixer2`, not
        expanded, then the three index tables of the step, which are trusted:
        a carry slot outside `[0, num_carry_slots)` or a column outside
        `[0, N)` is not caught. A carry slot is a place in the kernel's shared
        memory that keeps the fp32 state of a node until a later child that is
        not the next row loads it.

        Args:
            state: bf16 `[blocks, num_heads, head_dim, state_size]`, 16-byte
                aligned: the pool of SSM states.
            x: bf16 `[rows, num_heads, head_dim]`.
            dt: bf16 `[rows, num_heads]`.
            A: float32 `[num_heads]`.
            B: bf16 `[rows, num_groups, state_size]`, 16-byte aligned rows.
            C: as `B`.
            D: bf16 `[num_heads]`.
            dt_bias: bf16 `[num_heads]`.
            state_indices: int32 `[num_reqs, N]`. A request starts from the
                slot in column `max(num_accepted_tokens - 1, 0)`; on the null
                block it starts from zeros and stores no state.
            num_accepted_tokens: int32 `[num_reqs]`.
            cu_seqlens: int32 `[num_reqs + 1]`.
            out: bf16 `[rows, num_heads, head_dim]`, 16-byte aligned rows.
            carry_load: int32 `[num_reqs, N]`; per node -1 to continue the
                running state, or the carry slot that holds the parent's state.
            carry_save: int32 `[num_reqs, N]`; per node -1, or the carry slot
                to save the node's state in.
            state_col: int32 `[num_reqs, N]`; per node the column of
                `state_indices` whose pool slot takes the node's state.
            num_carry_slots: the carry slots that the tables use, i.e. the
                fp32 states saved at one time at most.
            ring: with FlashInfer ReplaySSM, the rings and the ring trackers
                of the cache: `x_cache` bf16 `[blocks, num_heads, L,
                head_dim]`, `B_cache` bf16 `[blocks, num_groups, L,
                state_size]` with 16-byte aligned rows, `dt_cache` fp32
                `[blocks, num_heads, L]` and int32 `[blocks, 2]` (ring start,
                committed rows), for rings of `L > N` rows. Then a request
                starts from the checkpoint in the slot in column 0 of
                `state_indices`, advanced by the committed rows of its ring,
                `num_accepted_tokens` and `state_col` are not read, and no node
                state is stored.

        """
        # The compiled entry cannot see that the rows are N per request and
        # that every table has a row for every request.
        num_reqs = cu_seqlens.shape[0] - 1
        num_nodes = carry_load.shape[1]
        if x.shape[0] != num_reqs * num_nodes:
            raise ValueError(
                f"TreeSelectiveStateUpdateKernel requires {num_nodes} rows per "
                f"request, got {x.shape[0]} rows for {num_reqs} requests"
            )
        tables = (state_indices, num_accepted_tokens, carry_load, carry_save, state_col)
        if any(table.shape[0] < num_reqs for table in tables):
            raise ValueError(
                "TreeSelectiveStateUpdateKernel requires a row of state_indices, "
                "num_accepted_tokens, carry_load, carry_save and state_col for "
                f"each of the {num_reqs} requests"
            )
        if ring is not None and (
            len({ring[0].shape[2], ring[1].shape[2], ring[2].shape[2]}) != 1
            or ring[0].shape[2] <= num_nodes
        ):
            raise ValueError(
                "TreeSelectiveStateUpdateKernel requires with ReplaySSM rings of "
                f"one length above {num_nodes} rows"
            )
        compile_key = self.dispatch(
            num_heads=x.shape[1],
            head_dim=x.shape[2],
            state_size=state.shape[3],
            num_groups=B.shape[1],
            num_nodes=num_nodes,
            num_carry_slots=num_carry_slots,
            replay=ring is not None,
        )
        if ring is None:
            # Stand-ins, never read.
            ring = (state, state, state, carry_load)
        launch_args = (
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            state_indices,
            num_accepted_tokens,
            cu_seqlens,
            out,
            carry_load,
            carry_save,
            state_col,
            *ring,
        )
        return compile_key, launch_args


_TREE_SSU_KERNEL = TreeSelectiveStateUpdateKernel()
