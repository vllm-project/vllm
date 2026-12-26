# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
"""KdaSplitOwned: KdaSplitB's deferred RecoverSSM verify (eight-CTA clusters over a head's
128 state rows, eight lanes per row, two CTAs per SM, the lean prologue) with each token's
work owned by one CTA of the cluster; the same values, records and outputs bit for bit.

- q / k by token: CTA p convolves, applies SiLU, records and normalizes token p's q and k
  for the head's 128 channels (KdaSplitB's windows, FMA chains and norm trees) and pushes
  the normalized values to every CTA of the cluster, instead of every CTA computing every
  token. CTAs past the request's q tokens push nothing. The q / k land on two barriers
  (the first half of the tokens, then the second); the recurrence waits on the second only
  before the second half's first token.
- Owner-side query reduction: each recurrence lane pushes its query-dot lane partial to
  token t's owner (CTA t), whose output warp sums the partials in KdaSplitB's butterfly
  order and writes the token's gated RMSNorm output while the other warps run later tokens.
- Recurrence: two state rows per lane over all four key chunks of its key group, the two
  rows' decay, dots and update in paired FP32x2 operations (independent per-element mul.rn
  / fma.rn in the same order). Each row dot keeps its chunk tree in the lane; only the
  key-group butterfly crosses lanes. Lanes that read the same q / k / decay operand are
  consecutive.
- Gate warp: F_B from a packed copy (`fb_owned_fragments`), loaded before the grid
  dependency wait; the decays are transposed through shared memory and pushed as one
  16-byte store per CTA of the cluster.

q = 6 or 8 tokens per request (an even count: each q / k barrier holds half). Used only
where KdaSplitB (with its lean prologue) would run with that geometry; equality and timing
are checked against KdaSplitB with the KDA layer microbenchmark."""

import os
from functools import partial

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.arch import store_async_dsmem

from ..common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    dot,
    float_bits,
    fma,
    fma2,
    launch,
    load_f32x4,
    load_words,
    mma_into,
    mul2,
    push_float,
    smem_words,
    store_f32x4,
    unpack_bf16,
    wait,
    warp_sum,
    zeros,
)
from .kernel import (
    advance,
    div_full,
    mul_rn,
    reciprocal,
    record_row,
    sqrt_approx,
    store_evict_f32x4,
    triton_exp,
    triton_sigmoid,
)
from .outquant import emit_mx

load_bf16x4 = partial(load_words, count=2, cache_policy="nc", word_type="u32")
load_weight_bf16x8 = partial(load_words, count=4, cache_policy="nc", word_type="u32")
load_activation_bf16x4 = partial(load_words, count=2, word_type="u32", mutable=True)
load_activation_bf16x8 = partial(load_words, count=4, word_type="u32", mutable=True)
load_staged = partial(
    load_words, count=4, shared=True, mutable=True, result_type=Float32, word_type="f32"
)


@asm()
def sync_warp():
    return "bar.warp.sync 0xffffffff;", "~{memory}", ()


class _KdaSplitTokens:
    """128 main threads and C value partitions. Conv state [slot, 3 * heads * 128, 3]
    (BF16 or FP32) and recurrent state [slot, head, value, key] keep their strides;
    slots <= 0 are padding (never written) and active rows own distinct slots. Weights
    must be ready at launch; each run waits for prior cache restoration and slot
    publication.

    `schedule` = (early, lanes per state row, minimum CTAs per SM, CTAs per head,
    evict, lean); zeros keep the batch defaults. Lean (q > 1) computes each token's
    inverse q and k norms on one lane and broadcasts them, and the output gate's
    sigmoid only for the tokens the CTA normalizes (the same instructions per value,
    so the same bits). Two CTAs per head give each CTA 64 state rows and
    each gate lane two decays. Early issues every load the predecessor does not
    produce (slot, state and conv rows, conv / F_B / norm weights) before the PDL
    wait, converts operands at first use, and syncs the cluster only before each
    role's first DSMEM send. Safe because those loads read only weights and data a
    graph or non-PDL boundary orders before this launch (states and conv rows of this
    layer's previous call or a fresh prompt's non-PDL fill, the host's slot table),
    never same-step producer output, which is read after the wait; PDL-chained calls
    without such a boundary must not share state slots. Early 2 also bulk-copies
    the CTA's (contiguous) state rows to shared memory and updates four passes at a
    time, which frees the registers that held them across the input phase; early 3
    (two CTAs per head) also stages the gate warp's F_B rows.

    `tokens` q > 1 (speculative verify; `batch` counts requests, rows b * q + t)
    runs each request's q tokens in order with vLLM's spec cache semantics: slots
    [B, >= q] and accepted [B] (an extra last tensor, read early like the slots); the
    state comes from slot[b, accepted - 1] and token t's state goes to slot[b, t] if
    > 0; conv slot[b, 0] holds [dim, q + 2] with taps at accepted - 1 ..., rewritten to
    [c_accepted, c_accepted + 1, x_0, ..., x_q-1]. Token t's F_B row is MMA column t;
    CTA t % C normalizes token t.

    `record` (verify only, RecoverSSM): the state slot is a checkpoint the verify
    leaves unchanged, and two more last tensors take the records the commit after
    sampling folds the accepted tokens in with: the correction [R, H, q, V] (FP32)
    and the key and raw gate [R, H, q, 2K] (BF16), row R = request.

    Every step has the precision of the composed decode production runs (next to its
    speculative config, at q = 1 too), Triton `causal_conv1d_update` ->
    `fused_recurrent_kda` -> `rms_norm_gated`: the convolution's Q/K/V and the
    recurrence's output round to BF16, and every step uses the Triton formula
    (x / (1 + exp(-x)), q / sqrt(|q|^2 + eps) * scale, 1 / sqrt(var + eps)) and
    instructions."""

    PACK_SMALL = False
    tap_window = False
    value_warp = False

    def __init__(
        self,
        heads,
        batch,
        gate_mode,
        has_bias,
        schedule=(0, 0, 0),
        tokens=1,
        record=False,
        chunked=False,
        tuned=False,
    ):
        # The gate stage sends decays for tokens 2 * quarter + column (at most 8), while
        # the decay barrier expects 512 bytes per token: more tokens would never arrive.
        if not 1 <= tokens <= 8:
            raise ValueError(f"KdaSplit supports 1-8 tokens per request; got {tokens}")
        self.heads, self.gate_mode, self.has_bias = heads, gate_mode, has_bias
        # Measurement arm (default 0 = served): K31_KDA_ABL=1 drops the recurrence (state update, key and
        # query dots, correction records); the operands, barriers and the q-partial pushes stay.
        self.abl = int(os.environ.get("K31_KDA_ABL", "0"))
        # ROLE-KDA-2 D1 (served default since 12-12 is 2 = D1e; 0 = two-warp): K31_KDA_REC4=1 runs the recurrence on all four main warps (one per
        # SMSP), one state row per lane, instead of two warps with two rows per lane. Per element the same
        # mul.rn / fma.rn in the same order (chunk pairs (0, 1), (2, 3) in FP32x2 instead of row pairs), the same
        # chunk trees and butterfly: bitwise.
        self.rec4 = int(os.environ.get("K31_KDA_REC4", "2"))  # default 2 = D1e (LANDER-12 12-12); 0 = two-warp recurrence
        assert tokens > 1 or not record
        self.record = record
        early, lanes, self.occupancy, cluster, evict, lean = (*schedule, 0, 0, 0)[:6]
        self.lean = bool(lean) and tokens > 1
        assert not self.lean or 2 * tokens <= 32  # one lane per token's q and k norm
        self.early, self.staged = bool(early), early >= 2
        # KDA-SOL-9 FLUSHWAIT (DETDIV-1 12-12): a core launched right after the deferred RecoverSSM flush
        # (KdaFlushF32 writes this step's state/conv) must not read state or conv before its grid
        # dependency wait (a PDL trigger orders launch, not memory). Compile-time, set by PreparedKda.run
        # for flush keys only; scheduling only, bitwise.
        self.entry_wait = os.environ.get("K31_KDA_ENTRY_WAIT", "0") == "1"
        self.fast_scale = heads == 12 and tokens == 8 and batch in (1, 2)
        self.gate_staged, self.tokens = early == 3, tokens
        assert gate_mode != 2 or not (early or cluster)
        assert tokens == 1 or not (self.staged or gate_mode == 2 or cluster == 16)
        # B1 releases dependents at entry.
        self.trigger_at_entry = batch == 1
        self.cluster = cluster or (8 if batch == 1 else 4)
        self.lanes_per_row = lanes or (8 if batch <= (4 if heads == 6 else 2) else 16)
        self.rows, self.groups = 128 // self.cluster, 128 // self.lanes_per_row
        # Eight groups of sixteen output values, padded to twenty floats per group
        # (bank-conflict-free 16-byte gathers). Padding changes addresses, never the tree.
        self.output_stride = 160
        # One owned token per CTA (q partials, q / k), the two q / k barriers half each.
        assert tokens in (6, 8), tokens
        assert self.cluster == 8 and self.lanes_per_row == 8, (cluster, lanes)
        self.passes = (self.rows + self.groups - 1) // self.groups
        self.wave = min(4, self.passes) if self.staged else self.passes
        self.chunks = 32 // self.lanes_per_row
        assert not self.gate_staged or self.rows >= 64
        self.evict = bool(evict)  # staged state traffic marked L2 evict-first
        assert self.staged or not self.evict
        # Chunked (record verify only): the q tokens' delta rule in its chunkwise form
        # (see `KdaSplitChunk`); one pass of state rows per CTA thread group.
        self.chunked = bool(chunked)
        # Tuned (record verify): the record slot read once per launch, and the
        # query/key convolution windows written by every output owner (a slice each)
        # instead of token 0's owner alone; the same values and addresses.
        self.tuned = bool(tuned)
        assert not self.tuned or (record and tokens > 1)
        assert not self.chunked or (record and tokens > 1 and not self.staged)
        assert not self.chunked or (self.passes == 1 and gate_mode != 2)

    @cute.jit
    def __call__(self, *args):
        grid = (self.cluster, self.heads, args[0].shape[0] // self.tokens)
        bound = dict(min_blocks_per_mp=self.occupancy) if self.occupancy else {}
        launch(self.kernel, args, grid, 192, self.cluster, **bound)

    @cute.kernel
    def kernel(self, args):
        x, weights, bias, conv_state, raw_gate, beta, a_log, dt_bias, slots = args[:9]
        state, output, gate, norm_weight, lower_bound, scale, eps, f_b_weight = args[
            9:17
        ]
        T: cutlass.Constexpr = self.tokens
        if cutlass.const_expr((not self.early) or self.entry_wait):
            cute.arch.griddepcontrol_wait()
        physical, _, _ = cute.arch.thread_idx()
        # the gate warp (logical 128..159) is physical warp 0
        thread = (physical + 128) % 160
        # warp-uniform role test
        gate_role = cute.arch.make_warp_uniform(physical // 32) == 0
        # owned-token RMSNorm/output
        output_role = cute.arch.make_warp_uniform(physical // 32) == 5
        partition, head, token = cute.arch.block_idx()
        if cutlass.const_expr(T == 1):
            slot = slots[token]
            conv_slot, offset = slot, 0
        else:
            request, token = token, token * T
            if cutlass.const_expr(self.tap_window):
                offset = args[17][request]
                slot, conv_slot = slots[request, 0], slots[request, 0]
            else:
                offset = args[17][request] - 1
                slot, conv_slot = slots[request, offset], slots[request, 0]
        if slot <= 0:
            cute.arch.griddepcontrol_wait()
            if (partition == 0) & (thread < 128):
                for t in cutlass.range_constexpr(T):
                    if cutlass.const_expr(self.PACK_SMALL):
                        emit_mx(
                            args,
                            advance(token, t),
                            head * 128 + thread,
                            Float32(0),
                            self.fast_scale,
                        )
                    else:
                        output[advance(token, t), head * 128 + thread] = BFloat16(Float32(0))
            cute.arch.griddepcontrol_launch_dependents()
        else:
            lane, warp = thread % 32, thread // 32
            dim: cutlass.Constexpr = self.heads * 128
            value_base, qk_channel = partition * self.rows, head * 128 + thread
            if cutlass.const_expr(not self.value_warp):
                # v: one (value row, token) per main thread
                v_row, v_tok = thread % self.rows, thread // self.rows
                value_channel = head * 128 + value_base + v_row

            smem = cutlass.utils.SmemAllocator()
            shared_q, shared_k, shared_decay, shared_v, reductions = (
                alloc(smem, Float32, size * T) for size in (128, 128, 128, self.rows, 8)
            )
            # The owned token's padded output row, and its query partials [head row][8 lanes] (lane slots of
            # rows with bit 2 set swap halves: bank-conflict-free 16-byte gathers).
            # retain the measured shared-memory layout
            _shared_o = alloc(smem, Float32, self.output_stride)
            shared_qp = alloc(smem, Float32, 128 * self.lanes_per_row)
            gate_transpose = alloc(smem, Float32, T * self.rows)  # [token][16 features]
            barrier, gate_barrier = (smem.allocate(cutlass.Uint64, 8) for _ in range(2))
            # [first, second half]
            qk_barrier = cute.recast_ptr(smem.allocate(16, 8), dtype=cutlass.Uint64)
            qk_barrier_b = qk_barrier + 1
            owned: cutlass.Constexpr = -(-T // self.cluster)  # tokens a CTA normalizes
            if cutlass.const_expr(owned > 1):  # one output barrier per owned token
                barrier = smem.allocate(8 * owned, 8)
                barrier = cute.recast_ptr(barrier, dtype=cutlass.Uint64)
            if cutlass.const_expr(self.staged):
                staged = alloc(smem, Float32, (self.rows, 128), align=128)
                state_barrier = smem.allocate(cutlass.Uint64, 8)
            if cutlass.const_expr(self.chunked):  # [pair slot, warp] partial sums
                _pair_partials = alloc(smem, Float32, (self.pair_slots(), 4), align=16)
            gate_rows = None
            if cutlass.const_expr(self.gate_staged):  # [copy, lane] 16-byte slots
                gate_rows = alloc(smem, Uint32, (self.rows // 2, 32, 4), align=128)
            if cutlass.const_expr(self.trigger_at_entry):
                cute.arch.griddepcontrol_launch_dependents()
            if cutlass.const_expr(not self.early):
                self.setup(
                    barrier, gate_barrier, partition, thread, (qk_barrier, qk_barrier_b)
                )
                cute.arch.cluster_wait()
            if gate_role:
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_arrive_relaxed()
                coords = (head, token, value_base, lane)
                self.gate_warp(
                    args,
                    (shared_decay, gate_transpose),
                    gate_barrier,
                    coords,
                    gate_rows,
                )

            if output_role:
                cute.arch.cluster_arrive_relaxed()
                # Each half warp computes three consecutive V windows per channel.
                if cutlass.const_expr(self.value_warp):
                    vc_type: cutlass.Constexpr = conv_state.element_type
                    vc = lane & 15
                    vch = head * 128 + value_base + vc
                    vslot = 2 * dim + vch
                    vpage = conv_state[Int64(conv_slot), None, None]
                    first = (lane >> 4) * 3
                    vcoeff = [weights[2, j, vch] for j in range(4)]
                    vtaps = zeros((3,), vc_type)
                    if lane < 16:
                        for j in cutlass.range_constexpr(3):
                            vtaps[j] = vpage[vslot, offset + j]
                ow_norm = [norm_weight[lane + 32 * g] for g in range(4)]
                # Token `partition`'s output; a CTA past the request's tokens owns none (its gate
                # row is clamped to the request's last token and its output barrier never armed).
                own_tok = partition
                if cutlass.const_expr(self.cluster > T):
                    if own_tok >= Int32(T):
                        own_tok = Int32(T - 1)
                cute.arch.griddepcontrol_wait()
                if cutlass.const_expr(self.value_warp):
                    vnew = [x[token + first + j, vslot] for j in range(3)]
                    vhead = []
                    for j in cutlass.range_constexpr(3):
                        prev = cute.arch.shuffle_sync(Float32(vnew[j]), vc)
                        if lane < 16:
                            prev = Float32(vtaps[j])
                        vhead.append(prev)
                    window = vhead + [Float32(vnew[j]) for j in range(3)]
                    for t in cutlass.range_constexpr(3):
                        val = Float32(0)
                        for j in cutlass.range_constexpr(4):
                            val = fma(window[t + j], Float32(vcoeff[j]), val)
                        shared_v[vc + self.rows * (first + t)] = self.silu(val)
                    # Upper lanes may overwrite history read by lower lanes.
                    cute.arch.sync_warp()
                    for j in cutlass.range_constexpr(3):
                        vpage[vslot, 2 + first + j] = vc_type(vnew[j])
                    if lane < 16:
                        vpage[vslot, 0] = vc_type(vtaps[1])
                        vpage[vslot, 1] = vc_type(vtaps[2])
                ow_gate = [
                    gate[token + own_tok, head * 128 + lane + 32 * g] for g in range(4)
                ]
                cute.arch.cluster_wait()  # output barrier is initialized before its first acquire
                # Publish V to the four main warps after they issue their Q/K sends.
                if cutlass.const_expr(self.value_warp):
                    cute.arch.barrier(barrier_id=2, number_of_threads=160)
                if partition < Int32(T):
                    wait(barrier)
                    ow_raw, ow_sums = [], []
                    for g in cutlass.range_constexpr(4):
                        row = lane + 32 * g
                        part_row = shared_qp.iterator + row * self.lanes_per_row
                        lo = load_f32x4(part_row + (row & 4), shared=True)
                        hi = load_f32x4(part_row + ((row & 4) ^ 4), shared=True)
                        raw = ((lo[0] + hi[0]) + (lo[2] + hi[2])) + (
                            (lo[1] + hi[1]) + (lo[3] + hi[3])
                        )
                        raw = Float32(BFloat16(raw))
                        ow_raw.append(raw)
                        ow_sums.append(warp_sum(raw * raw))
                    sumsq = (ow_sums[0] + ow_sums[2]) + (ow_sums[1] + ow_sums[3])
                    # KdaSplitB's lane % 8 tree, every row
                    sumsq = cute.arch.shuffle_sync(sumsq, lane & 7)
                    variance = sumsq * (1.0 / 128) + eps
                    rstd = reciprocal(sqrt_approx(variance))
                    for g in cutlass.range_constexpr(4):
                        result = (
                            ow_raw[g]
                            * rstd
                            * ow_norm[g]
                            * self.sigmoid(Float32(ow_gate[g]))
                        )
                        if cutlass.const_expr(self.PACK_SMALL):
                            emit_mx(
                                args,
                                token + partition,
                                head * 128 + lane + 32 * g,
                                result,
                                self.fast_scale,
                            )
                        else:
                            output[token + partition, head * 128 + lane + 32 * g] = BFloat16(result)

            if (not gate_role) and (not output_role):
                if cutlass.const_expr(self.early):  # thread 0 arms; barrier 1 orders it
                    self.setup(
                        barrier,
                        gate_barrier,
                        partition,
                        thread,
                        (qk_barrier, qk_barrier_b),
                    )
                # 64-bit page bases (slot x page stride passes Int32), 32-bit offsets.
                page = lambda s: state[Int64(s), None, None, None]
                state_page = page(slot)
                conv_page = conv_state[Int64(conv_slot), None, None]
                state_row = lambda r, c, s=state_page: at(s, head, value_base + r, c)
                if cutlass.const_expr(self.staged):  # noqa: SIM102
                    if thread == 0:
                        cute.arch.mbarrier_init(state_barrier, 1)
                        cute.arch.mbarrier_init_fence()
                        size = self.rows * 512
                        cute.arch.mbarrier_arrive_and_expect_tx(state_barrier, size)
                        src, policy = state_row(0, 0), dict(evict_first=self.evict)
                        copy_g2s(staged.iterator, src, size, state_barrier, **policy)
                # Recurrence lane roles: the recurrence runs on logical main warps 0, 1 (physical 1, 2). Lane l
                # of recurrence warp w holds rows 8 w + rp and 8 w + 4 + rp (rp = l & 3) over all four key
                # chunks of key group gl = l >> 2 (columns 4 (gl + 8 c) + e; consecutive lanes read the same
                # operand): KdaSplitB's per-lane state of both rows, so each row dot's chunk tree
                # (c0 + c2) + (c1 + c3) stays in the lane and only the butterfly over gl (lane xor 16 / 8 / 4)
                # crosses lanes. Main warps 2, 3 skip the loop.
                c4_gl = (thread % 32) >> 2
                if cutlass.const_expr(self.rec4):
                    # D1: all four main warps; lane l of main warp w holds row 4 w + (l & 3), key group l >> 2.
                    rec_role = True
                    c4_row0 = 4 * (thread // 32) + (thread & 3)
                    hist4 = cute.make_rmem_tensor((1, 4, 4), Float32)
                    for c in cutlass.range_constexpr(4):
                        row4 = load_f32x4(state_row(c4_row0, 4 * (c4_gl + 8 * c)))
                        for e in cutlass.range_constexpr(4):
                            hist4[0, c, e] = row4[e]
                else:
                    rec_role = cute.arch.make_warp_uniform(physical // 32) <= 2
                    c4_row0 = 8 * ((thread // 32) & 1) + (thread & 3)
                    hist4 = cute.make_rmem_tensor((2, 4, 4), Float32)
                if cutlass.const_expr(not self.rec4):
                    if rec_role:
                        for r in cutlass.range_constexpr(2):
                            for c in cutlass.range_constexpr(4):
                                pair4 = load_f32x4(
                                    state_row(c4_row0 + 4 * r, 4 * (c4_gl + 8 * c))
                                )
                                for e in cutlass.range_constexpr(4):
                                    hist4[r, c, e] = pair4[e]
                # BF16 or FP32 conv state (every tap a BF16 input, exact in both).
                conv_type: cutlass.Constexpr = conv_state.element_type
                taps = zeros((3, 3), conv_type)
                coeff = zeros((3, 4), weights.element_type if self.early else Float32)
                if cutlass.const_expr(self.value_warp):
                    for s in cutlass.range_constexpr(2):
                        channel = qk_channel
                        if partition < 3:
                            for t in cutlass.range_constexpr(3):
                                taps[s, t] = conv_page[s * dim + channel, offset + t]
                        for t in cutlass.range_constexpr(4):
                            coeff[s, t] = weights[s, t, channel]
                else:
                    for s in cutlass.range_constexpr(3):
                        channel = value_channel if s == 2 else qk_channel
                        if cutlass.const_expr(s == 2):
                            for t in cutlass.range_constexpr(3):
                                taps[s, t] = conv_page[s * dim + channel, offset + t]
                        else:  # q / k taps: only tokens 0..2's windows read them
                            if partition < 3:
                                for t in cutlass.range_constexpr(3):
                                    taps[s, t] = conv_page[
                                        s * dim + channel, offset + t
                                    ]
                        for t in cutlass.range_constexpr(4):
                            coeff[s, t] = weights[s, t, channel]

                cute.arch.griddepcontrol_wait()
                # tuned: the record slot, read once
                hoisted_row = record_row(args, request)
                # This CTA's token (partition): q / k window inputs x[partition - 3 + i] (clamped rows unused).
                # Past the request's q tokens (q < 8) the CTA reads its last token's rows and sends nothing;
                # likewise a main thread's v token past q.
                if cutlass.const_expr(self.value_warp):
                    qk_tok = partition
                    if cutlass.const_expr(self.cluster > T):
                        if qk_tok >= Int32(T):
                            qk_tok = Int32(T - 1)
                else:
                    qk_tok, v_src = partition, v_tok
                    if cutlass.const_expr(self.cluster > T):
                        if qk_tok >= Int32(T):
                            qk_tok = Int32(T - 1)
                        if v_src >= Int32(T):
                            v_src = Int32(T - 1)
                qk_inputs = cute.make_rmem_tensor((2, 4), BFloat16)
                for i in cutlass.range_constexpr(4):
                    qk_at = qk_tok - 3 + i
                    if cutlass.const_expr(i < 3):
                        if qk_at < 0:
                            qk_at = Int32(0)
                    qk_inputs[0, i] = x[token + qk_at, qk_channel]
                    qk_inputs[1, i] = x[token + qk_at, dim + qk_channel]
                if cutlass.const_expr(not self.value_warp):
                    # Clamped V rows are never used.
                    v_inputs = cute.make_rmem_tensor(4, BFloat16)
                    for i in cutlass.range_constexpr(4):
                        v_at = v_src - 3 + i
                        if cutlass.const_expr(i < 3):
                            if v_at < 0:
                                v_at = Int32(0)
                        v_inputs[i] = x[token + v_at, 2 * dim + value_channel]
                beta_tok = lane & 7
                if cutlass.const_expr(T < 8):
                    if beta_tok >= Int32(T):
                        beta_tok = Int32(T - 1)
                lane_beta = beta[token + beta_tok, head]
                cute.arch.griddepcontrol_launch_dependents()

                # q, k of (channel thread, token partition): KdaSplitB's window and fma chain from +0
                qk_values = []
                for s in cutlass.range_constexpr(2):
                    qk_acc = Float32(0)
                    for i in cutlass.range_constexpr(4):
                        qk_term = Float32(qk_inputs[s, i])
                        if cutlass.const_expr(i < 3):
                            for w in cutlass.range_constexpr(i, 3):
                                if qk_tok + i == w:
                                    qk_term = Float32(taps[s, w])
                        qk_acc = fma(qk_term, Float32(coeff[s, i]), qk_acc)
                    qk_values.append(self.silu(qk_acc))
                q, k = qk_values
                if partition < Int32(T):
                    args[19][hoisted_row, head, partition, thread] = BFloat16(k)
                q_sq = warp_sum(q * q)
                k_sq = warp_sum(k * k)
                if lane == 0:
                    reductions[warp] = q_sq
                    reductions[warp + 4] = k_sq
                if cutlass.const_expr(not self.value_warp):
                    # Match KdaSplitB's FMA order from +0.
                    v_acc = Float32(0)
                    for i in cutlass.range_constexpr(4):
                        v_term = Float32(v_inputs[i])
                        if cutlass.const_expr(i < 3):
                            for w in cutlass.range_constexpr(i, 3):
                                if v_src + i == w:
                                    v_term = Float32(taps[2, w])
                        v_acc = fma(v_term, Float32(coeff[2, i]), v_acc)
                    if v_tok < Int32(T):
                        shared_v[v_row + self.rows * v_tok] = self.silu(v_acc)
                lane_beta = self.sigmoid(Float32(lane_beta))
                betas = []
                for t in cutlass.range_constexpr(T):
                    betas.append(cute.arch.shuffle_sync(lane_beta, t))
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                q_norm = (reductions[0] + reductions[2]) + (
                    reductions[1] + reductions[3]
                )
                k_norm = (reductions[4] + reductions[6]) + (
                    reductions[5] + reductions[7]
                )
                q_n = mul_rn(mul_rn(q, reciprocal(sqrt_approx(q_norm + 1.0e-6))), scale)
                k_n = mul_rn(k, reciprocal(sqrt_approx(k_norm + 1.0e-6)))
                if cutlass.const_expr(self.early):
                    cute.arch.cluster_wait()  # peers armed before the first send
                qk_at = 128 * partition + thread
                qk_own = qk_barrier + partition // (T // 2)
                if partition < Int32(T):
                    for rank in cutlass.range_constexpr(self.cluster):
                        push_float(shared_q.iterator + qk_at, q_n, qk_own, rank)
                        push_float(shared_k.iterator + qk_at, k_n, qk_own, rank)
                # tokens 0 .. q / 2 - 1; the rest before token q / 2's operands
                if cutlass.const_expr(self.value_warp):
                    cute.arch.barrier(barrier_id=2, number_of_threads=160)
                wait(qk_barrier)

                if rec_role:

                    def operands(t):
                        if cutlass.const_expr(t == T // 2):
                            wait(qk_barrier_b)
                        kr = cute.make_rmem_tensor((4, 4), Float32)
                        for c in cutlass.range_constexpr(4):
                            column = 4 * (c4_gl + 8 * c)
                            k4 = load_f32x4(
                                advance(shared_k.iterator, 128 * t) + column,
                                shared=True,
                            )
                            for e in cutlass.range_constexpr(4):
                                kr[c, e] = k4[e]
                        if cutlass.const_expr(t == 0):
                            wait(gate_barrier)
                        decays = []
                        for c in cutlass.range_constexpr(4):
                            column = 4 * (c4_gl + 8 * c)
                            decays.append(
                                load_f32x4(
                                    advance(shared_decay.iterator, 128 * t) + column,
                                    shared=True,
                                )
                            )
                        v_at = shared_v.iterator + self.rows * t + c4_row0
                        one = partial(
                            load_words,
                            count=1,
                            shared=True,
                            mutable=True,
                            result_type=Float32,
                            word_type="f32",
                        )
                        if cutlass.const_expr(self.rec4):
                            values = (one(v_at)[0],)
                        else:
                            values = (one(v_at)[0], one(v_at + 4)[0])
                        # Query chunks are loaded inside update_pair, after the state update.
                        return kr, shared_q.iterator + 128 * t, decays, values, betas[t]

                    ready = operands(0)
                    for t in cutlass.range_constexpr(T):
                        current, ready = ready, operands(t + 1) if t + 1 < T else None
                        owner, bar = (
                            t % self.cluster,
                            advance(barrier, t // self.cluster),
                        )
                        corrections = args[18][hoisted_row, head, t, None]
                        if cutlass.const_expr(self.abl == 1):
                            q_partials = list(current[3])
                        elif cutlass.const_expr(self.rec4 == 2):
                            q_partials = self.update_single_e(
                                hist4,
                                current,
                                (c4_gl, c4_row0),
                                (corrections, value_base),
                            )
                        elif cutlass.const_expr(self.rec4):
                            q_partials = self.update_single(
                                hist4,
                                current,
                                (c4_gl, c4_row0),
                                (corrections, value_base),
                            )
                        else:
                            q_partials = self.update_pair(
                                hist4,
                                current,
                                (c4_gl, c4_row0),
                                (corrections, value_base),
                            )
                        for r in cutlass.range_constexpr(1 if self.rec4 else 2):
                            # rows 4 r + (0..3) of the warp: each push one contiguous 128-byte span
                            head_row = value_base + c4_row0 + 4 * r
                            lane_slot = c4_gl ^ (head_row & 4)
                            push_float(
                                shared_qp.iterator
                                + (head_row * self.lanes_per_row + lane_slot),
                                q_partials[r],
                                bar,
                                owner,
                            )
                else:  # conv-window writes below follow every CTA's tap reads (both q / k barriers)
                    wait(qk_barrier_b)
                if cutlass.const_expr(not self.value_warp):
                    v_window = 2 * dim + value_channel
                    if v_tok < Int32(T):
                        conv_page[v_window, 2 + v_tok] = conv_type(v_inputs[3])
                    if v_tok == 0:
                        conv_page[v_window, 0] = conv_type(taps[2, 1])
                        conv_page[v_window, 1] = conv_type(taps[2, 2])

                # q / k conv windows: slot 2 + p from CTA p < q, the carried taps from CTA 0 (the CTAs that
                # read taps own tokens 0..2: their q / k arrived before this CTA's q / k barriers completed)
                for s in cutlass.range_constexpr(2):
                    qk_window = s * dim + qk_channel
                    if partition < Int32(T):
                        conv_page[qk_window, 2 + partition] = conv_type(qk_inputs[s, 3])
                    if partition == 0:
                        conv_page[qk_window, 0] = conv_type(taps[s, 1])
                        conv_page[qk_window, 1] = conv_type(taps[s, 2])

    @cute.jit
    def store_rows(self, history, state_row, span, lanes, when=None):
        """Store the passes in `span` of the CTA's state rows (`when`: predicated
        on it, without branches)."""
        (start, stop), (group, group_lane) = span, lanes
        for p in cutlass.range_constexpr(start, stop):
            row = p * self.groups + group
            if cutlass.const_expr(when is not None):
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    values = [history[p, j, e] for e in range(4)]
                    pointer = state_row(row % self.rows, column)
                    store_f32x4(pointer, values, when=when & (row < self.rows))
            elif row < self.rows:
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (group_lane + self.lanes_per_row * j)
                    pointer = state_row(row, column)
                    row_values = [history[p, j, e] for e in range(4)]
                    if cutlass.const_expr(self.evict):
                        store_evict_f32x4(pointer, row_values)
                    else:
                        store_f32x4(pointer, row_values)

    @cute.jit
    def update(self, history, dots, operands, lanes, span, staged, record=(None, 0)):
        """Decay, delta-rule update and query dot of the passes in `span`, whose rows
        `staged` (if given) first supplies from shared memory. `record`: the
        token's corrections [V] (if given) and the CTA's first value row."""
        kr, qr, decays, shared_v, beta = operands
        (group, lane), (start, stop) = lanes, span
        corrections, value_base = record
        if cutlass.const_expr(staged is not None):
            for p in cutlass.range_constexpr(start, stop):
                row = (p * self.groups + group) % self.rows
                for j in cutlass.range_constexpr(self.chunks):
                    column = 4 * (lane + self.lanes_per_row * j)
                    values = load_staged(staged.iterator + (row * 128 + column))
                    for e in cutlass.range_constexpr(4):
                        history[p, j, e] = values[e]
        for p in cutlass.range_constexpr(start, stop):
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(0, 4, 2):
                    lo, hi = mul2(
                        (history[p, j, e], history[p, j, e + 1]),
                        (decays[j][e], decays[j][e + 1]),
                    )
                    history[p, j, e], history[p, j, e + 1] = lo, hi
            dots[p] = self.row_dot(history, kr, p)
        for shift in reversed(range(self.lanes_per_row.bit_length() - 1)):
            for p in cutlass.range_constexpr(start, stop):
                dots[p] += cute.arch.shuffle_sync_bfly(dots[p], 1 << shift)
        for p in cutlass.range_constexpr(start, stop):
            safe_row = (p * self.groups + group) % self.rows
            v_new = (shared_v[safe_row] - dots[p]) * beta
            if cutlass.const_expr(corrections is not None):  # noqa: SIM102
                if (lane == 0) & (p * self.groups + group < self.rows):
                    corrections[value_base + safe_row] = v_new
            for j in cutlass.range_constexpr(self.chunks):
                for e in cutlass.range_constexpr(0, 4, 2):
                    lo, hi = fma2(
                        (kr[j, e], kr[j, e + 1]),
                        (v_new, v_new),
                        (history[p, j, e], history[p, j, e + 1]),
                    )
                    history[p, j, e], history[p, j, e + 1] = lo, hi
            # lane partial: the owner finishes the tree
            dots[p] = self.row_dot(history, qr, p)

    @cute.jit
    def update_pair(self, hist, operands, lanes, record):
        """One token of the paired-row recurrence: rows row0 and row0 + 4, all four key chunks of key group
        gl. Per row: decay (mul), the key dot's four chunk chains (mul, then three fma), the chunk tree
        (c0 + c2) + (c1 + c3), the butterfly over gl (lane xor 16 / 8 / 4, first two levels gathered),
        u = (v - dot) * beta, the update fma(k, u, S) and the query dot's lane partial (c0 + c2) + (c1 + c3):
        KdaSplitB's per-row instruction sequence, two rows paired in FP32x2 operations (independent per-element
        mul.rn / fma.rn). Returns the two query lane partials."""
        kr, qr, decays, v_pair, beta = operands
        gl, row0 = lanes
        corrections, value_base = record
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                lo, hi = mul2(
                    (hist[0, c, e], hist[1, c, e]), (decays[c][e], decays[c][e])
                )
                hist[0, c, e], hist[1, c, e] = lo, hi
        key_parts = []
        for c in cutlass.range_constexpr(4):
            acc = mul2((hist[0, c, 0], hist[1, c, 0]), (kr[c, 0], kr[c, 0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2((hist[0, c, e], hist[1, c, e]), (kr[c, e], kr[c, e]), acc)
            key_parts.append(acc)
        dots = [
            (key_parts[0][r] + key_parts[2][r]) + (key_parts[1][r] + key_parts[3][r])
            for r in range(2)
        ]
        # Butterfly levels gl ^ 4 and gl ^ 2 from one gather round: (x_g + x_g^4) + (x_g^2 + x_g^6), exactly the
        # butterfly's second level; then gl ^ 1. Key group bit k is lane bit k + 2.
        g4 = [cute.arch.shuffle_sync_bfly(dots[r], 16) for r in range(2)]
        g2 = [cute.arch.shuffle_sync_bfly(dots[r], 8) for r in range(2)]
        g6 = [cute.arch.shuffle_sync_bfly(dots[r], 24) for r in range(2)]
        dots = [(dots[r] + g4[r]) + (g2[r] + g6[r]) for r in range(2)]
        dots = [dots[r] + cute.arch.shuffle_sync_bfly(dots[r], 4) for r in range(2)]
        u_rows = tuple((v_pair[r] - dots[r]) * beta for r in range(2))
        if gl == 0:
            corrections[value_base + row0] = u_rows[0]
            corrections[value_base + row0 + 4] = u_rows[1]
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(4):
                lo, hi = fma2(
                    (kr[c, e], kr[c, e]), u_rows, (hist[0, c, e], hist[1, c, e])
                )
                hist[0, c, e], hist[1, c, e] = lo, hi
        query_parts = []
        for c in cutlass.range_constexpr(4):
            q4 = load_f32x4(qr + 4 * (gl + 8 * c), shared=True)
            acc = mul2((hist[0, c, 0], hist[1, c, 0]), (q4[0], q4[0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2((hist[0, c, e], hist[1, c, e]), (q4[e], q4[e]), acc)
            query_parts.append(acc)
        return [
            (query_parts[0][r] + query_parts[2][r])
            + (query_parts[1][r] + query_parts[3][r])
            for r in range(2)
        ]

    @cute.jit
    def update_single(self, hist, operands, lanes, record):
        """D1: one token of the recurrence for ONE state row (row0) over all four key chunks of key group gl,
        on four warps. update_pair's per-row instruction sequence with chunks (0, 1) and (2, 3) paired in FP32x2
        instead of rows: decay mul.rn per element; each chunk's key chain mul then three fma in element order;
        tree (c0 + c2) + (c1 + c3); butterfly xor 16 / 8 / 24 gathered, then xor 4; u = (v - dot) * beta;
        update fma(k, u, S) per element; query chains as the key chains. Bitwise to update_pair's row r.
        Returns [query lane partial]."""
        kr, qr, decays, v_one, beta = operands
        gl, row0 = lanes
        corrections, value_base = record
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(0, 4, 2):
                lo, hi = mul2(
                    (hist[0, c, e], hist[0, c, e + 1]),
                    (decays[c][e], decays[c][e + 1]),
                )
                hist[0, c, e], hist[0, c, e + 1] = lo, hi
        key_parts = [None, None, None, None]
        for c in cutlass.range_constexpr(0, 4, 2):
            acc = mul2((hist[0, c, 0], hist[0, c + 1, 0]), (kr[c, 0], kr[c + 1, 0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2(
                    (hist[0, c, e], hist[0, c + 1, e]), (kr[c, e], kr[c + 1, e]), acc
                )
            key_parts[c], key_parts[c + 1] = acc[0], acc[1]
        dot = (key_parts[0] + key_parts[2]) + (key_parts[1] + key_parts[3])
        g4 = cute.arch.shuffle_sync_bfly(dot, 16)
        g2 = cute.arch.shuffle_sync_bfly(dot, 8)
        g6 = cute.arch.shuffle_sync_bfly(dot, 24)
        dot = (dot + g4) + (g2 + g6)
        dot = dot + cute.arch.shuffle_sync_bfly(dot, 4)
        u = (v_one[0] - dot) * beta
        if gl == 0:
            corrections[value_base + row0] = u
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(0, 4, 2):
                lo, hi = fma2(
                    (kr[c, e], kr[c, e + 1]), (u, u), (hist[0, c, e], hist[0, c, e + 1])
                )
                hist[0, c, e], hist[0, c, e + 1] = lo, hi
        q4 = [load_f32x4(qr + 4 * (gl + 8 * c), shared=True) for c in range(4)]
        query_parts = [None, None, None, None]
        for c in cutlass.range_constexpr(0, 4, 2):
            acc = mul2((hist[0, c, 0], hist[0, c + 1, 0]), (q4[c][0], q4[c + 1][0]))
            for e in cutlass.range_constexpr(1, 4):
                acc = fma2(
                    (hist[0, c, e], hist[0, c + 1, e]), (q4[c][e], q4[c + 1][e]), acc
                )
            query_parts[c], query_parts[c + 1] = acc[0], acc[1]
        return [(query_parts[0] + query_parts[2]) + (query_parts[1] + query_parts[3])]

    @cute.jit
    def update_single_e(self, hist, operands, lanes, record):
        """KDA-SOL-2 D1e (K31_KDA_REC4=2): D1's four-warp, one-row-per-lane recurrence with FP32x2 pairs taken
        along the element axis (e, e + 1), which are adjacent registers of every LDS.128 operand and of the
        state: no pair-packing MOVs (D1's chunk pairs cost ~380 MOV + 86 IMAD in the token loop). Each chunk's
        key and query dot becomes two interleaved chains (e 0, 2 and e 1, 3) summed once: a same-dtype FP32
        reorder of D1's sequential chain (Q2), not bitwise. Decay, butterfly, u and the update are per element
        as before. Returns [query lane partial]."""
        kr, qr, decays, v_one, beta = operands
        gl, row0 = lanes
        corrections, value_base = record
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(0, 4, 2):
                lo, hi = mul2(
                    (hist[0, c, e], hist[0, c, e + 1]),
                    (decays[c][e], decays[c][e + 1]),
                )
                hist[0, c, e], hist[0, c, e + 1] = lo, hi
        key_parts = []
        for c in cutlass.range_constexpr(4):
            acc = mul2((hist[0, c, 0], hist[0, c, 1]), (kr[c, 0], kr[c, 1]))
            acc = fma2((hist[0, c, 2], hist[0, c, 3]), (kr[c, 2], kr[c, 3]), acc)
            key_parts.append(acc[0] + acc[1])
        dot = (key_parts[0] + key_parts[2]) + (key_parts[1] + key_parts[3])
        g4 = cute.arch.shuffle_sync_bfly(dot, 16)
        g2 = cute.arch.shuffle_sync_bfly(dot, 8)
        g6 = cute.arch.shuffle_sync_bfly(dot, 24)
        dot = (dot + g4) + (g2 + g6)
        dot = dot + cute.arch.shuffle_sync_bfly(dot, 4)
        u = (v_one[0] - dot) * beta
        if gl == 0:
            corrections[value_base + row0] = u
        for c in cutlass.range_constexpr(4):
            for e in cutlass.range_constexpr(0, 4, 2):
                lo, hi = fma2(
                    (kr[c, e], kr[c, e + 1]), (u, u), (hist[0, c, e], hist[0, c, e + 1])
                )
                hist[0, c, e], hist[0, c, e + 1] = lo, hi
        query_parts = []
        for c in cutlass.range_constexpr(4):
            q4 = load_f32x4(qr + 4 * (gl + 8 * c), shared=True)
            acc = mul2((hist[0, c, 0], hist[0, c, 1]), (q4[0], q4[1]))
            acc = fma2((hist[0, c, 2], hist[0, c, 3]), (q4[2], q4[3]), acc)
            query_parts.append(acc[0] + acc[1])
        return [(query_parts[0] + query_parts[2]) + (query_parts[1] + query_parts[3])]

    @cute.jit
    def gate_warp(self, args, shared_decay, barrier, coords, staged_rows):
        """Project one value partition and multicast its decays to every CTA. Modes fix
        the F_B reduction order: 0 = one chain of eight MMAs, 1 = four chains of two,
        2 = sixteen 8-FMA partials summed in a butterfly. Projection math stays IEEE.
        `staged_rows`: shared [copy, lane, 4] words; each lane cp.asyncs its own
        16-byte F_B operands there before the PDL wait and reads them back after it."""
        f_a, a_log, dt_bias, lower_bound, weight = (args[i] for i in (4, 6, 7, 13, 16))
        shared_decay, gate_transpose = shared_decay
        head, token, value_base, lane = coords
        rows, mode = self.rows, self.gate_mode
        request = token // self.tokens
        per: cutlass.Constexpr = max(1, rows // 32)  # decays per lane
        a = triton_exp(a_log[head])  # exp(A_log), a weight: before the wait
        if cutlass.const_expr(mode == 2):
            feature = lane % rows
            row = head * 128 + value_base + feature
            # uint4 weights before the wait, two uint2 activation loads per 8-FMA
            # partial after it; keep that granularity and the low-then-high FMA order.
            wr = [load_weight_bf16x8(at(weight, row, 8 * i)) for i in range(16)]
            dt = dt_bias[row]
            cute.arch.griddepcontrol_wait()
            partial = cute.make_rmem_tensor(16, Float32)
            for i in cutlass.range_constexpr(16):
                a0 = load_activation_bf16x4(at(f_a, token, 8 * i))
                a1 = load_activation_bf16x4(at(f_a, token, 8 * i + 4))
                av = (*a0, *a1)
                acc = Float32(0)
                for e in cutlass.range_constexpr(4):
                    x0, x1 = unpack_bf16(av[e])
                    w0, w1 = unpack_bf16(wr[i][e])
                    acc = fma(x0, w0, acc)
                    acc = fma(x1, w1, acc)
                partial[i] = acc
            for shift in cutlass.range_constexpr(3, -1, -1):
                for i in cutlass.range_constexpr(1 << shift):
                    partial[i] += partial[i | (1 << shift)]
            raw_g = [Float32(BFloat16(partial[0]))]
            dt = [dt]
        else:
            tiles: cutlass.Constexpr = rows // 16
            chains: cutlass.Constexpr = 4 if mode == 1 else 1
            group, quarter = lane >> 2, lane & 3
            feature = 16 * (quarter >> 1) + group + 8 * (quarter & 1)
            dt = [Float32(0) for _ in range(per)]
            if cutlass.const_expr(self.tokens > 1):  # token column, its features
                token += group % self.tokens
                features = [
                    16 * (i // 2) + group + 8 * (i % 2) for i in range(rows // 8)
                ]
                dt = [dt_bias[head * 128 + value_base + f] for f in features]
            for r in cutlass.range_constexpr(per if self.tokens == 1 else 0):
                if feature + 32 * r < rows:
                    dt[r] = dt_bias[head * 128 + value_base + 32 * r + feature]
            # Two decays per lane load 16 bytes per row: chunk c then covers columns
            # 32 (c // 2) + 8 quarter + 4 (c % 2) + [0, 4) instead of 16 c + 4 quarter.
            wide: cutlass.Constexpr = per >= 2
            wr = cute.make_rmem_tensor((tiles, 8, 4), Uint32)
            if cutlass.const_expr(staged_rows is not None):
                for tile in cutlass.range_constexpr(tiles):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4):
                        col = 32 * chunk + 8 * quarter
                        for half in cutlass.range_constexpr(2):
                            slot = staged_rows[
                                (tile * 4 + chunk) * 2 + half, lane, None
                            ]
                            source = at(weight, row + 8 * half, col)
                            copy_g2s(slot.iterator, source)
                cute.arch.cp_async_commit_group()
            else:
                assert tiles == 1 and not wide
                # packed: [head, part, chunk, lane, 4 words]
                for chunk in cutlass.range_constexpr(8):
                    packed_at = (
                        ((head * 8 + value_base // 16) * 8 + chunk) * 32 + lane
                    ) * 8
                    words = load_words(
                        weight.iterator + packed_at,
                        count=4,
                        cache_policy="",
                        word_type="u32",
                        mutable=True,
                    )
                    for e in cutlass.range_constexpr(4):
                        wr[0, chunk, e] = words[e]
                for tile in cutlass.range_constexpr(0):
                    row = head * 128 + value_base + 16 * tile + group
                    for chunk in cutlass.range_constexpr(4 if wide else 8):
                        if cutlass.const_expr(wide):
                            col = 32 * chunk + 8 * quarter
                            low = load_weight_bf16x8(at(weight, row, col))
                            high = load_weight_bf16x8(at(weight, row + 8, col))
                            self.split_pairs(wr, tile, chunk, low, high)
                        else:
                            col = 16 * chunk + 4 * quarter
                            low = load_bf16x4(at(weight, row, col))
                            high = load_bf16x4(at(weight, row + 8, col))
                            wr[tile, chunk, 0], wr[tile, chunk, 2] = low
                            wr[tile, chunk, 1], wr[tile, chunk, 3] = high
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(wide):
                pairs = [
                    load_activation_bf16x8(at(f_a, token, 32 * c + 8 * quarter))
                    for c in range(4)
                ]
                ar = [pairs[c // 2][2 * (c % 2) : 2 * (c % 2) + 2] for c in range(8)]
            else:
                ar = [
                    load_activation_bf16x4(at(f_a, token, 16 * c + 4 * quarter))
                    for c in range(8)
                ]
            if cutlass.const_expr(staged_rows is not None):
                cute.arch.cp_async_wait_group(0)
                for tile in cutlass.range_constexpr(tiles):
                    for chunk in cutlass.range_constexpr(4):
                        copy = (tile * 4 + chunk) * 2
                        low = smem_words(staged_rows[copy, lane, None].iterator)
                        high = smem_words(staged_rows[copy + 1, lane, None].iterator)
                        self.split_pairs(wr, tile, chunk, low, high)
            acc = zeros((chains, tiles, 4), Float32)
            for chunk in cutlass.range_constexpr(8):
                chain: cutlass.Constexpr = chunk // 2 if mode == 1 else 0
                for tile in cutlass.range_constexpr(tiles):
                    wa = tuple(wr[tile, chunk, e] for e in range(4))
                    mma_into(acc[chain, tile, None], wa, ar[chunk], bf16=True)
            if cutlass.const_expr(self.tokens > 1):
                gates = (a, lower_bound, dt, features)
                targets = (shared_decay, barrier, value_base, gate_transpose)
                key_gate = None
                if cutlass.const_expr(self.record):  # this request's raw gates
                    key_gate = args[19][record_row(args, request), head, None, None]
                return self.multicast(acc, gates, targets, lane, key_gate)
            raw_g = []
            for r in cutlass.range_constexpr(per):
                partial = cute.make_rmem_tensor(chains, Float32)
                for chain in cutlass.range_constexpr(chains):
                    selected = acc[chain, 2 * r, 0]
                    if quarter & 1:
                        selected = acc[chain, 2 * r, 2]
                    if cutlass.const_expr(tiles > 2 * r + 1):  # noqa: SIM102
                        if quarter >> 1:
                            selected = acc[chain, 2 * r + 1, 0]
                            if quarter & 1:
                                selected = acc[chain, 2 * r + 1, 2]
                    partial[chain] = selected
                value = partial[0]
                if cutlass.const_expr(mode == 1):
                    value = Float32(0) + (
                        ((value + partial[1]) + partial[2]) + partial[3]
                    )
                raw_g.append(Float32(BFloat16(value)))

        decay = [self.decay(a, raw_g[r], dt[r], lower_bound) for r in range(per)]
        packets: cutlass.Constexpr = rows // 4
        packet, destination = lane % packets, lane // packets
        values = cute.make_rmem_tensor(4, Float32)
        for e in cutlass.range_constexpr(4):
            source = 4 * packet + e
            if cutlass.const_expr(per == 2):
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                low = cute.arch.shuffle_sync(decay[0], source)
                high = cute.arch.shuffle_sync(decay[1], source)
                values[e] = low
                if packet >= 8:
                    values[e] = high
            elif cutlass.const_expr(per > 2):  # one CTA per head: 128 features
                feature = source & 31
                source = (feature & 7) << 2 | (feature >> 4) << 1 | feature >> 3 & 1
                shuffled = [cute.arch.shuffle_sync(d, source) for d in decay]
                values[e] = shuffled[0]
                for r in cutlass.range_constexpr(1, per):
                    if packet >> 3 == r:
                        values[e] = shuffled[r]
            else:
                if cutlass.const_expr(mode != 2):
                    source = (source & 7) << 2 | (source >> 4) << 1 | source >> 3 & 1
                values[e] = cute.arch.shuffle_sync(decay[0], source)
        offset = shared_decay.iterator + value_base + 4 * packet
        pointer = cute.make_ptr(
            Float32, offset.llvm_ptr, cute.AddressSpace.smem, assumed_align=16
        )
        words = tuple(float_bits(values[e]) for e in range(4))
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        store_async_dsmem(pointer, words, barrier, destination)

    @cute.jit
    def multicast(self, acc, gates, targets, lane, key_gate=None):
        """Decays (q > 1) of the lane's D fragments (feature rows, token columns 2 quarter + {0, 1}),
        transposed through shared memory (`[token][16 features]`), then lane l pushes token l >> 2's features
        4 (l & 3) .. + 3 to every CTA's shared [token, 128] decays as one 16-byte store per rank; with
        `key_gate` [q, 2K] (RecoverSSM), also the raw gates. `gates[0]` is exp(A_log)."""
        (
            (a_exp, lower_bound, dt, features),
            (shared_decay, barrier, value_base, transpose),
        ) = (
            gates,
            targets,
        )
        quarter = lane & 3
        raws = []
        for i in cutlass.range_constexpr(len(features)):
            tile, e = i // 2, (i % 2) * 2
            for column in cutlass.range_constexpr(2):
                value = acc[0, tile, e + column]
                if cutlass.const_expr(self.gate_mode == 1):
                    parts = [acc[c, tile, e + column] for c in range(4)]
                    value = Float32(0) + (((value + parts[1]) + parts[2]) + parts[3])
                raw_g = Float32(BFloat16(value))
                raws.append(raw_g)
                gate = lower_bound * triton_sigmoid(a_exp * (raw_g + dt[i]))
                token = 2 * quarter + column
                # (q < 8: columns past q repeat earlier tokens)
                if token < Int32(self.tokens):
                    transpose[token * self.rows + features[i]] = triton_exp(gate)
        sync_warp()
        sends = (lane >> 2) < Int32(self.tokens)
        packet = load_f32x4(
            transpose.iterator + 4 * (lane % (4 * self.tokens)), shared=True
        )
        pointer = shared_decay.iterator + (
            (lane >> 2) * 128 + value_base + 4 * (lane & 3)
        )
        if cutlass.const_expr(self.early):
            cute.arch.cluster_wait()
        if sends:
            for rank in cutlass.range_constexpr(self.cluster):
                push_float(pointer, tuple(packet[e] for e in range(4)), barrier, rank)
        if cutlass.const_expr(key_gate is not None):
            for i in cutlass.range_constexpr(len(features)):
                for column in cutlass.range_constexpr(2):
                    token = 2 * quarter + column
                    if token < Int32(self.tokens):
                        key_gate[token, 128 + value_base + features[i]] = BFloat16(
                            raws[2 * i + column]
                        )

    @cute.jit
    def silu(self, value):
        """The convolution's SiLU: x / (1 + exp(-x)), stored BF16."""
        silu = div_full(value, Float32(1) + triton_exp(-value))
        return Float32(BFloat16(silu))

    @cute.jit
    def sigmoid(self, value):
        return triton_sigmoid(value)

    @cute.jit
    def decay(self, a_log, raw_g, dt, lower_bound):
        """exp(lower_bound * sigmoid(exp(A_log) * (raw_g + dt_bias)))."""
        gate = lower_bound * triton_sigmoid(triton_exp(a_log) * (raw_g + dt))
        return triton_exp(gate)

    @staticmethod
    def split_pairs(wr, tile, chunk, low, high):
        """16 bytes of rows r and r + 8 hold the A fragments of chunks 2c and 2c + 1."""
        for h in range(2):
            c = 2 * chunk + h
            wr[tile, c, 0], wr[tile, c, 2] = low[2 * h : 2 * h + 2]
            wr[tile, c, 1], wr[tile, c, 3] = high[2 * h : 2 * h + 2]

    @cute.jit
    def setup(self, barrier, gate_barrier, partition, thread, qk_barrier=None):
        """Thread 0 arms the output (leader) and decay barriers; the CTA arrives on the
        cluster barrier peers wait on before their sends."""
        tokens, cluster = self.tokens, self.cluster
        owned = [(barrier, partition == 0, 512)]  # token t's outputs: CTA t % cluster
        if cutlass.const_expr(tokens > 1):
            owned = [
                (
                    barrier + k,
                    partition + k * cluster < tokens,
                    512 * self.lanes_per_row,
                )
                for k in range(-(-tokens // cluster))
            ]
        qk_a, qk_b = qk_barrier  # tokens 0 .. q / 2 - 1, then q / 2 .. q - 1
        owned.append((qk_a, True, 2 * 512 * (tokens // 2)))
        owned.append((qk_b, True, 2 * 512 * (tokens // 2)))
        for bar, cta, size in (*owned, (gate_barrier, True, 512 * tokens)):
            if cta & (thread == 0):
                cute.arch.mbarrier_init(bar, 1)
                cute.arch.mbarrier_arrive_and_expect_tx(bar, size)
                cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

    def pair_slots(self):
        """Slots of the chunk's A and B key products (q^2), in blocks of 32."""
        return -(-(self.tokens**2) // 32) * 32

    def pair(self, t, i, query):
        """Slot of A[t, i] (i < t) or, with `query`, B[t, i] (i <= t)."""
        if query:
            return self.tokens * (self.tokens - 1) // 2 + t * (t + 1) // 2 + i
        return t * (t - 1) // 2 + i

    @cute.jit
    def row_dot(self, history, vector, p):
        partial = cute.make_rmem_tensor(self.chunks, Float32)
        for j in cutlass.range_constexpr(self.chunks):
            row = (history[p, j, e] for e in range(4))
            partial[j] = dot(row, (vector[j, e] for e in range(4)))
        for shift in cutlass.range_constexpr(self.chunks.bit_length() - 2, -1, -1):
            for j in cutlass.range_constexpr(1 << shift):
                partial[j] += partial[j + (1 << shift)]
        return partial[0]

    @cute.jit
    def output_position(self, row: Int32):
        return (row & 7) * 20 + ((row >> 5) << 2) + ((row & 31) >> 3)


def fb_owned_fragments(fb):
    """F_B [H * 128, 128] (BF16) in KdaSplitOwned's gate-warp order, as the same shape:
    [head, value partition (8 x 16 rows), k-chunk (8), lane (group 8 x quarter 4), 4 words]
    with each thread's four words F_B[r, c:c + 2], F_B[r + 8, c:c + 2], F_B[r, c + 2:c + 4],
    F_B[r + 8, c + 2:c + 4], r = 16 partition + group, c = 16 chunk + 4 quarter."""
    heads = fb.shape[0] // 128
    assert fb.shape == (heads * 128, 128) and fb.dtype == torch.bfloat16, (
        fb.shape,
        fb.dtype,
    )
    # rows (h, part, hi, g) x columns (chunk, quarter, word, e)
    parts = fb.detach().contiguous().view(heads, 8, 2, 8, 8, 4, 2, 2)
    return parts.permute(0, 1, 4, 3, 5, 6, 2, 7).contiguous().view(heads * 128, 128)


class KdaSplitOwned(_KdaSplitTokens):
    """KdaSplitB (the record slot read once, the convolution windows written by every
    output owner) in the token-owned form above; operand F_B is `fb_owned_fragments`."""

    FB_OWNED = True

    def __init__(self, heads, batch, gate_mode, has_bias, schedule=(0, 0, 0), tokens=1):
        super().__init__(
            heads, batch, gate_mode, has_bias, schedule, tokens, True, tuned=True
        )
        # KTL (k31-gb300 KDA-SOL-6): no PDL release at entry. The main warps' release after
        # the grid dependency wait (before the q/k convolution) still launches FastFused32,
        # which then no longer shares the SMs with the in-proj tail (-0.023 ms/step at d74,
        # TP32 B1, D1e core). Scheduling only: bitwise. K31_KDA_TRIG_ENTRY=1 restores it.
        if os.environ.get("K31_KDA_TRIG_ENTRY", "0") != "1":
            self.trigger_at_entry = False
