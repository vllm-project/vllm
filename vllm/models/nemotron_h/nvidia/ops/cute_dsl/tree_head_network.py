# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL kernel of the LiteTree tree head network.

One launch scores every candidate of every draft row under every parent slot
(`TreeHeadNetwork.forward` in `nvidia/tree_head.py`). The number of draft
rows d, the candidates per row K, the entries per token of the Markov tables
and the sampled-token weight are those of the head's `TreeHeadConfig` and
part of the compile key. With R the projection rank, and for draft row j,
parent slot s and candidate c (`ids` / `lp`: the candidate tokens of the row
and their log-probabilities; tau: the token of the parent slot, a candidate of
row j - 1 or the root):

    hp   = LayerNorm(hidden[j])
    U    = LayerNorm(cand_u[tau])
    F[c] = Markov feature of (tau, ids[c])      see `_markov_feature`
    x    = [lp | lp of row j - 1 | none0 | one-hot j | one-hot s |
            lp of the parent | one-hot rank of tau in row j | wm hp]
    act  = SiLU(w1 x + b1 + mk_in F)
    o    = w2 act + b2
    Q    = U g[j] + U (m hp) + gh[j] hp
    z[c] = exp(log_a[j] + o[K + 1]) lp[c] + o[c] + alpha[j] F[c] + t[j, s, c]
           + cand_w[ids[c]] + q[rank of ids[c] in row j + 1]
           + q[K + 1 + rank of ids[c] in row j - 1] + eq[j] [tau == ids[c]]
           + Q . cand_v[ids[c]] / sqrt(R)
    zn   = none0 + bn[j] + o[K]                 "none of the candidates"
    S    = z - logsumexp(z, zn)

where none0 = log(max(1 - sum(exp(lp)), 1e-6)) and a rank is K when the token
is absent. The candidates inside the top-p nucleus of their row (`in_nucleus`)
are then mixed with the token that the target's sampler picks among them, in
double precision. With p = exp(S), mass = sum of p and
share = softmax(S + noise) over those candidates (`noise` is the noise that
the sampler adds at each candidate, so the largest share goes to the
candidate it would pick among them under the scores S),

    out[j, s, c] = log((1 - weight) p + weight mass share)

for a candidate inside the nucleus and S otherwise, `weight` being the
sampled-token weight. Zero noise leaves S unchanged up to rounding.

Launch geometry: grid (d rows, the K + 1 parent slots of a row in equal blocks
of at most `max_slots_per_block`), 1024 threads. In the per-slot phases warp q
of a block owns the block's slot q and lane c of the warp (its thread c) owns
candidate c (lane K the "none" entry).
"""

import math
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import (
    BFloat16,
    Boolean,
    Float16,
    Float32,
    Float64,
    Int32,
    Int64,
    Uint8,
)

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.models.nemotron_h.nvidia.tree_head import (
    TokenTables,
    TreeHeadConfig,
    TreeHeadWeights,
)

_WARP = 32


@cute.jit
def _warp_dot(a: cute.Tensor, b: cute.Tensor, size: int) -> Float32:
    """Dot product of two fp32 vectors by one warp: a lane adds every 32nd term."""
    lane = cute.arch.lane_idx()
    acc = Float32(0.0)
    for i in range(lane, size, _WARP):
        acc = acc + a[i] * b[i]
    return cute.arch.warp_reduction_sum(acc)


@cute.jit
def _warp_layer_norm(source: cute.Tensor, target: cute.Tensor, size: int) -> None:
    """LayerNorm of an fp32 vector, no affine parameters, eps 1e-5, by one warp.

    `target` may be `source`.
    """
    lane = cute.arch.lane_idx()
    total = Float32(0.0)
    for i in range(lane, size, _WARP):
        total = total + source[i]
    mean = cute.arch.warp_reduction_sum(total) / Float32(size)
    squares = Float32(0.0)
    for i in range(lane, size, _WARP):
        centered = source[i] - mean
        squares = squares + centered * centered
    variance = cute.arch.warp_reduction_sum(squares) / Float32(size)
    scale = cute.math.rsqrt(variance + 1e-5)
    for i in range(lane, size, _WARP):
        target[i] = (source[i] - mean) * scale


@cute.jit
def _none_log_prob(log_prob: Float32, is_candidate: Boolean) -> Float32:
    """Log of the probability mass outside the candidates of a draft row
    (none0), by one warp.

    Computed as log(max(-expm1(min(logsumexp(lp), 0)), 1e-6)): this order keeps
    the digits when the candidates hold nearly all of the mass.
    """
    top = cute.arch.warp_reduction_max(log_prob)
    term = Float32(0.0)
    if is_candidate:
        term = cute.math.exp(log_prob - top)
    total = cute.arch.warp_reduction_sum(term)
    mass = top
    if top > -Float32.inf:
        mass = top + cute.math.log(total)
    rest = -cute.math.expm1(cutlass.min(mass, Float32(0.0)))
    return cute.math.log(cutlass.max(rest, Float32(1e-6)))


@cute.jit
def _first_index(
    tokens: cute.Tensor, token: Int64, num_candidates: cutlass.Constexpr[int]
) -> Int32:
    """Rank of `token` in a row of `num_candidates` candidates: its first
    index, `num_candidates` if absent."""
    index = Int32(num_candidates)
    for i in cutlass.range_constexpr(num_candidates):
        if tokens[num_candidates - 1 - i] == token:
            index = Int32(num_candidates - 1 - i)
    return index


@cute.jit
def _markov_feature(
    bigram_ids: cute.Tensor,
    bigram_counts: cute.Tensor,
    transition_ids: cute.Tensor,
    transition_probs: cute.Tensor,
    token: Int64,
    is_candidate: Boolean,
    num_entries: cutlass.Constexpr[int],
) -> Float32:
    """Markov feature of the lane's candidate `token` after one parent token.

    The four tensors are the parent token's rows of the Markov tables, of
    `num_entries` entries each. With m the mean of the candidate's share of
    the parent's bigram counts and of its share of the parent's transition
    probabilities among the row's candidates (the share that exists if only
    one does, 0 if none), the feature is log1p(m / 1e-3), rounded to fp16 and
    then to bf16 as in the head's training. One warp; lanes that hold no
    candidate contribute nothing.
    """
    count = Float64(0.0)
    prob = Float64(0.0)
    if is_candidate:
        for i in cutlass.range_constexpr(num_entries):
            if bigram_ids[i] == token:
                count = count + bigram_counts[i].to(Float64)
            if transition_ids[i] == token:
                prob = prob + transition_probs[i].to(Float64)
    counts = cute.arch.warp_reduction_sum(count)
    probs = cute.arch.warp_reduction_sum(prob)
    count_share = Float64(0.0)
    if counts > Float64(0.0):
        count_share = count / counts
    prob_share = Float64(0.0)
    if probs > Float64(0.0):
        prob_share = prob / probs
    mean = count_share + prob_share
    if counts > Float64(0.0) and probs > Float64(0.0):
        mean = Float64(0.5) * mean
    feature = cute.math.log1p(mean / Float64(1e-3))
    return feature.to(Float32).to(Float16).to(Float32).to(BFloat16).to(Float32)


class TreeHeadNetworkKernel(VllmCuTeDSLJitKernel["TreeHeadNetworkKernel.CompileKey"]):
    """The tree head's scores for one draft step of one request."""

    # Launch tuning, not sizes of the head. A block has the most threads a
    # CUDA block can have, 32 warps: the rows, hidden units and outputs of a
    # phase are dealt out over its threads or warps, so fewer threads mean
    # longer loops.
    threads = 1024
    # The most parent slots per block, each on a warp of its own in the per-slot
    # phases. More slots per block mean fewer blocks per draft row, each of
    # which repeats the work the slots of a row share, but more shared memory
    # per block and fewer warps left for the products with the drafter row.
    max_slots_per_block = 7

    @dataclass(frozen=True)
    class CompileKey:
        # The head's config: draft rows, candidates per row, entries per token
        # of the Markov tables, and the weight of the target sampler's token
        # in the score of a candidate inside the nucleus of its row.
        num_drafts: int
        num_candidates: int
        bigram_entries_per_token: int
        sampled_token_weight: float
        # Sizes of the head's checkpoint: projection rank, width of the MLP's
        # hidden layer, and number of MLP inputs that come from the drafter row.
        rank: int
        hidden_width: int
        feature_width: int

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        num_rows = compile_key.num_drafts
        num_cands = compile_key.num_candidates
        markov_entries = compile_key.bigram_entries_per_token
        sampled_token_weight = compile_key.sampled_token_weight
        rank = compile_key.rank
        hidden_width = compile_key.hidden_width
        feature_width = compile_key.feature_width
        # A row's parent is one of the previous row's candidates or the root.
        parent_slots = num_cands + 1
        threads = TreeHeadNetworkKernel.threads
        warps = threads // _WARP
        max_slots = TreeHeadNetworkKernel.max_slots_per_block
        # A warp per slot of a block, and warps left for the products with hp.
        assert max_slots < warps
        if not 1 <= num_cands < _WARP:
            raise ValueError(
                f"TreeHeadNetworkKernel requires 1 to {_WARP - 1} candidates per "
                "draft row: a warp scores a parent slot with a lane per candidate "
                f'and one for "none of them", got {compile_key}'
            )
        # The blocks of a row share its parent slots evenly.
        slots = max(s for s in range(1, max_slots + 1) if parent_slots % s == 0)
        blocks_per_row = parent_slots // slots
        sqrt_rank = math.sqrt(rank)
        # Columns of the MLP input x (module docstring). The entries common to
        # the slots of a block are staged as [lp | lp of row j - 1 | none0 |
        # wm hp]; its first three parts sit at their own input columns.
        none_col = 2 * num_cands
        row_col = none_col + 1
        slot_col = row_col + num_rows
        parent_lp_col = slot_col + parent_slots
        parent_rank_col = parent_lp_col + 1
        feature_col = parent_rank_col + num_cands + 1
        common_width = none_col + 1 + feature_width
        # Shared memory of a block: fp32 arrays, and the int32 `parent_rank`.
        # A layout's first mode is the contiguous one: the index that differs
        # between the threads of a warp comes first.
        shapes = {
            "hp": (rank,),
            "mhp": (rank,),
            "common": (common_width,),
            "parent_lp": (slots,),
            "parent_rank": (slots,),
            "feature": (num_cands, slots),
            "act": (hidden_width, slots),
            "o": (num_cands + 2, slots),
            "q": (rank, slots),
            "v": (num_cands, rank),
        }
        smem_bytes = 4 * sum(math.prod(shape) for shape in shapes.values())
        capacity = cutlass.memory.get_smem_capacity_in_bytes()
        if smem_bytes > capacity:
            raise ValueError(
                f"TreeHeadNetworkKernel requires {smem_bytes} bytes of shared "
                f"memory per block for {compile_key}, this GPU has {capacity}"
            )

        # What the kernel computes: `out[row, slot, c]`, the score of
        # candidate `c` of a draft row under a parent slot (the formulas of
        # the module docstring).
        # Grid `(num_rows, blocks_per_row)`, the draft rows and the blocks of a
        # row, 1024 threads per block. A thread block scores the candidates
        # of one draft row under `slots` of the row's parent slots.
        # It works in five phases with a barrier between them: the inputs,
        # the per-slot features, MLP layer 1, MLP layer 2 with Q, and the
        # scores.
        # What a warp and a thread compute depends on the phase:
        # * warp `w < slots` owns parent slot `w` of the block. In
        #   the per-slot phase and in the last phase its lane `c` (the thread
        #   with index `c` in the warp) holds candidate `c`, and lane K the
        #   "none" entry: the lane computes the Markov feature of its
        #   candidate after the slot's parent token and later its score `z`;
        #   the warp reduces over its lanes for the log-softmax and for the
        #   mix with the token that the target's sampler picks;
        # * the other warps compute the products with `hp`, the normalised
        #   drafter row (`m hp` and `wm hp`), a warp per output, each lane
        #   adding every 32nd term;
        # * in MLP layer 1 a thread computes hidden units for all slots of the
        #   block, and in MLP layer 2 a warp computes one output of one slot.
        # Shared memory of a block (`shapes`, fp32 but for the int32 ranks):
        # `hp` and `m hp`; the MLP inputs common to the block's slots; per
        # slot the parent's log-probability and rank, the Markov features,
        # the hidden layer `act`, the MLP outputs `o`, and `U`, later `Q`;
        # and the `cand_v` rows of the row's candidates.
        # Arguments: the tensors of `__call__`, the weights and the token
        # tables one by one, in the order of `warmup_inputs`, which gives the
        # dtype and the shape of each.
        @cute.kernel
        def device_kernel(
            ids: cute.Tensor,
            lp: cute.Tensor,
            root: cute.Tensor,
            hidden: cute.Tensor,
            in_nucleus: cute.Tensor,
            noise: cute.Tensor,
            bigram_ids: cute.Tensor,
            bigram_counts: cute.Tensor,
            transition_ids: cute.Tensor,
            transition_probs: cute.Tensor,
            log_a: cute.Tensor,
            bn: cute.Tensor,
            t: cute.Tensor,
            q: cute.Tensor,
            w1_t: cute.Tensor,
            b1: cute.Tensor,
            w2: cute.Tensor,
            b2: cute.Tensor,
            g: cute.Tensor,
            eq: cute.Tensor,
            gh: cute.Tensor,
            wm: cute.Tensor,
            m: cute.Tensor,
            mk_in_t: cute.Tensor,
            alpha: cute.Tensor,
            cand_v: cute.Tensor,
            cand_u: cute.Tensor,
            cand_w: cute.Tensor,
            out: cute.Tensor,
        ):
            tid, _, _ = cute.arch.thread_idx()
            row, block, _ = cute.arch.block_idx()
            lane = cute.arch.lane_idx()
            warp = cute.arch.warp_idx()

            smem = cutlass.memory.SmemAllocator()
            s_hp = smem.allocate_tensor(Float32, cute.make_layout(shapes["hp"]))
            s_mhp = smem.allocate_tensor(Float32, cute.make_layout(shapes["mhp"]))
            s_common = smem.allocate_tensor(Float32, cute.make_layout(shapes["common"]))
            s_parent_lp = smem.allocate_tensor(
                Float32, cute.make_layout(shapes["parent_lp"])
            )
            s_parent_rank = smem.allocate_tensor(
                Int32, cute.make_layout(shapes["parent_rank"])
            )
            s_feature = smem.allocate_tensor(
                Float32, cute.make_layout(shapes["feature"])
            )
            s_act = smem.allocate_tensor(Float32, cute.make_layout(shapes["act"]))
            s_o = smem.allocate_tensor(Float32, cute.make_layout(shapes["o"]))
            s_q = smem.allocate_tensor(Float32, cute.make_layout(shapes["q"]))
            s_v = smem.allocate_tensor(Float32, cute.make_layout(shapes["v"]))

            # The lane's candidate, and the warp's parent slot with its token.
            is_candidate = lane < num_cands
            token = Int64(0)
            if is_candidate:
                token = ids[row, lane]
            slot = block * slots + warp
            is_slot = warp < slots
            parent = root[0]
            parent_lp = Float32(0.0)
            if row >= 1 and slot < num_cands:
                parent = ids[row - 1, slot]
                parent_lp = lp[row - 1, slot]

            # ---- Inputs: hp, the log-probabilities of the row's candidates
            # and of the row before with none0, and the table rows of the
            # block's tokens (cand_v of the candidates, cand_u of each slot's
            # parent). Every thread takes a share of the rows, so that their
            # loads overlap.
            if warp == 0:
                _warp_layer_norm(hidden[row, None], s_hp, rank)
            if warp == 1:
                log_prob = Float32(-Float32.inf)
                if is_candidate:
                    log_prob = lp[row, lane]
                    previous = Float32(0.0)
                    if row >= 1:
                        previous = lp[row - 1, lane]
                    s_common[lane] = log_prob
                    s_common[num_cands + lane] = previous
                none = _none_log_prob(log_prob, is_candidate)
                if lane == 0:
                    s_common[none_col] = none
            for i in range(tid, num_cands * rank, threads):
                c = i // rank
                r = i % rank
                s_v[c, r] = cand_v[ids[row, c], r].to(Float32)
            for i in range(tid, slots * rank, threads):
                p = i // rank
                r = i % rank
                if row >= 1 and block * slots + p < num_cands:
                    s_q[r, p] = cand_u[ids[row - 1, block * slots + p], r].to(Float32)
                else:
                    s_q[r, p] = cand_u[root[0], r].to(Float32)
            cute.arch.sync_threads()

            # ---- Per slot: U, the parent's lp and rank, the Markov feature.
            # Meanwhile the other warps take the products with hp, a warp per
            # output.
            if is_slot:
                _warp_layer_norm(s_q[None, warp], s_q[None, warp], rank)
                parent_rank = _first_index(ids[row, None], parent, num_cands)
                if lane == 0:
                    s_parent_lp[warp] = parent_lp
                    s_parent_rank[warp] = parent_rank
                feature = _markov_feature(
                    bigram_ids[parent, None],
                    bigram_counts[parent, None],
                    transition_ids[parent, None],
                    transition_probs[parent, None],
                    token,
                    is_candidate,
                    markov_entries,
                )
                if is_candidate:
                    s_feature[lane, warp] = feature
            else:
                for r in range(warp - slots, rank, warps - slots):
                    value = _warp_dot(m[r, None], s_hp, rank)
                    if lane == 0:
                        s_mhp[r] = value
                for f in range(warp - slots, feature_width, warps - slots):
                    value = _warp_dot(wm[f, None], s_hp, rank)
                    if lane == 0:
                        s_common[none_col + 1 + f] = value
            cute.arch.sync_threads()

            # ---- MLP layer 1 and SiLU: a thread per hidden unit, for the
            # block's slots p. A one-hot input selects one weight; the inputs
            # common to the slots are summed once.
            pre = cute.make_rmem_tensor((slots,), Float32)
            for h in range(tid, hidden_width, threads):
                common = b1[h] + w1_t[row_col + row, h]
                for i in range(none_col + 1):
                    common = common + w1_t[i, h] * s_common[i]
                for f in range(feature_width):
                    common = (
                        common + w1_t[feature_col + f, h] * s_common[none_col + 1 + f]
                    )
                for p in cutlass.range_constexpr(slots):
                    pre[p] = (
                        common
                        + w1_t[slot_col + block * slots + p, h]
                        + w1_t[parent_lp_col, h] * s_parent_lp[p]
                        + w1_t[parent_rank_col + s_parent_rank[p], h]
                    )
                for c in range(num_cands):
                    weight = mk_in_t[c, h]
                    for p in cutlass.range_constexpr(slots):
                        pre[p] = pre[p] + weight * s_feature[c, p]
                for p in cutlass.range_constexpr(slots):
                    s_act[h, p] = pre[p] / (1.0 + cute.math.exp(-pre[p]))
            cute.arch.sync_threads()

            # ---- MLP layer 2 (a warp per slot and output); Q.
            for i in range(warp, slots * (num_cands + 2), warps):
                p = i // (num_cands + 2)
                c = i % (num_cands + 2)
                value = _warp_dot(w2[c, None], s_act[None, p], hidden_width) + b2[c]
                if c < num_cands:
                    value = value + alpha[row] * s_feature[c, p]
                if lane == 0:
                    s_o[c, p] = value
            for i in range(tid, slots * rank, threads):
                p = i // rank
                r = i % rank
                u = s_q[r, p]
                s_q[r, p] = u * g[row, r] + u * s_mhp[r] + gh[row, r] * s_hp[r]
            cute.arch.sync_threads()

            # ---- Scores of the warp's slot: z, log-softmax over the
            # candidates and "none", then the mix with the sampler's own
            # token.
            if is_slot:
                z = Float32(-Float32.inf)
                if is_candidate:
                    rank_next = Int32(num_cands)
                    if row + 1 < num_rows:
                        rank_next = _first_index(ids[row + 1, None], token, num_cands)
                    rank_prev = Int32(num_cands)
                    if row >= 1:
                        rank_prev = _first_index(ids[row - 1, None], token, num_cands)
                    dot = Float32(0.0)
                    for r in range(rank):
                        dot = dot + s_q[r, warp] * s_v[lane, r]
                    scale = cute.math.exp(log_a[row] + s_o[num_cands + 1, warp])
                    z = scale * lp[row, lane] + s_o[lane, warp] + t[row, slot, lane]
                    z = z + cand_w[token].to(Float32)
                    z = z + (q[0, rank_next] + q[0, num_cands + 1 + rank_prev])
                    if parent == token:
                        z = z + eq[row]
                    z = z + dot / sqrt_rank
                if lane == num_cands:
                    z = s_common[none_col] + bn[row] + s_o[num_cands, warp]
                top = cute.arch.warp_reduction_max(z)
                term = Float32(0.0)
                if lane <= num_cands:
                    term = cute.math.exp(z - top)
                norm = top + cute.math.log(cute.arch.warp_reduction_sum(term))
                score = (z - norm).to(Float64)

                # The mix with the sampler's own token, for the candidates
                # inside the nucleus (`is_in_nucleus`). `noised_weight` is
                # the lane's exp(noised - peak) and `noised_total` the sum of
                # these over the warp, so `share` is the softmax of the noised
                # scores. Without a finite score inside the nucleus
                # `noised_total` is NaN, which the comparison below takes as a
                # share of zero.
                is_in_nucleus = Boolean(False)
                if is_candidate:
                    is_in_nucleus = in_nucleus[row, lane] != Uint8(0)
                prob = Float64(0.0)
                noised = Float64(-Float64.inf)
                if is_in_nucleus:
                    prob = cute.math.exp(score)
                    noised = score + noise[row, lane]
                peak = cute.arch.warp_reduction_max(noised)
                noised_weight = Float64(0.0)
                if is_in_nucleus:
                    noised_weight = cute.math.exp(noised - peak)
                mass = cute.arch.warp_reduction_sum(prob)
                noised_total = cute.arch.warp_reduction_sum(noised_weight)
                if is_in_nucleus:
                    share = Float64(0.0)
                    if noised_total > Float64(0.0):
                        share = noised_weight / noised_total
                    score = cute.math.log(
                        Float64(1.0 - sampled_token_weight) * prob
                        + Float64(sampled_token_weight) * mass * share
                    )
                if is_candidate:
                    out[row, slot, lane] = score

        @cute.jit
        def host_entrypoint(
            ids: cute.Tensor,
            lp: cute.Tensor,
            root: cute.Tensor,
            hidden: cute.Tensor,
            in_nucleus: cute.Tensor,
            noise: cute.Tensor,
            bigram_ids: cute.Tensor,
            bigram_counts: cute.Tensor,
            transition_ids: cute.Tensor,
            transition_probs: cute.Tensor,
            log_a: cute.Tensor,
            bn: cute.Tensor,
            t: cute.Tensor,
            q: cute.Tensor,
            w1_t: cute.Tensor,
            b1: cute.Tensor,
            w2: cute.Tensor,
            b2: cute.Tensor,
            g: cute.Tensor,
            eq: cute.Tensor,
            gh: cute.Tensor,
            wm: cute.Tensor,
            m: cute.Tensor,
            mk_in_t: cute.Tensor,
            alpha: cute.Tensor,
            cand_v: cute.Tensor,
            cand_u: cute.Tensor,
            cand_w: cute.Tensor,
            out: cute.Tensor,
            stream: CUstream,
        ):
            """Launch `device_kernel` on `stream`: grid (draft rows, blocks of
            parent slots per row)."""
            device_kernel(
                ids,
                lp,
                root,
                hidden,
                in_nucleus,
                noise,
                bigram_ids,
                bigram_counts,
                transition_ids,
                transition_probs,
                log_a,
                bn,
                t,
                q,
                w1_t,
                b1,
                w2,
                b2,
                g,
                eq,
                gh,
                wm,
                m,
                mk_in_t,
                alpha,
                cand_v,
                cand_u,
                cand_w,
                out,
            ).launch(
                grid=(num_rows, blocks_per_row, 1),
                block=(threads, 1, 1),
                stream=stream,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self,
        *,
        num_drafts: int,
        num_candidates: int,
        bigram_entries_per_token: int,
        sampled_token_weight: float,
        rank: int,
        hidden_width: int,
        feature_width: int,
    ) -> CompileKey:
        return self.CompileKey(
            num_drafts=num_drafts,
            num_candidates=num_candidates,
            bigram_entries_per_token=bigram_entries_per_token,
            sampled_token_weight=sampled_token_weight,
            rank=rank,
            hidden_width=hidden_width,
            feature_width=feature_width,
        )

    def get_warmup_keys(
        self,
        *,
        config: TreeHeadConfig,
        rank: int,
        hidden_width: int,
        feature_width: int,
    ) -> list[CompileKey]:
        """The key of one head: its config and the sizes of its checkpoint."""
        return self._trace_dispatch(self.dispatch)(
            num_drafts=config.num_drafts,
            num_candidates=config.num_candidates,
            bigram_entries_per_token=config.bigram_entries_per_token,
            sampled_token_weight=config.sampled_token_weight,
            rank=rank,
            hidden_width=hidden_width,
            feature_width=feature_width,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        d, k = compile_key.num_drafts, compile_key.num_candidates
        s = k + 1
        entries = compile_key.bigram_entries_per_token
        rank = compile_key.rank
        hidden = compile_key.hidden_width
        feat = compile_key.feature_width
        num_inputs = 3 * k + s + 3 + d + feat
        # One symbol for the rows of every per-token table: the launch checks
        # that they agree.
        vocab = cute.sym_int()

        def tensor(dtype: Any, *shape: Any) -> Any:
            # A contiguous torch tensor: the launch checks dtype, shape and
            # strides against it.
            strides = [1] * len(shape)
            for mode in range(len(shape) - 2, -1, -1):
                strides[mode] = strides[mode + 1] * shape[mode + 1]
            return cute.runtime.make_fake_tensor(dtype, shape, tuple(strides))

        return (
            tensor(Int64, d, k),  # ids
            tensor(Float32, d, k),  # lp
            tensor(Int64, 1),  # root
            tensor(Float32, d, rank),  # hidden
            tensor(Uint8, d, k),  # in_nucleus
            tensor(Float64, d, k),  # noise
            tensor(Int32, vocab, entries),  # bigram_ids
            tensor(Int32, vocab, entries),  # bigram_counts
            tensor(Int32, vocab, entries),  # transition_ids
            tensor(Float32, vocab, entries),  # transition_probs
            tensor(Float32, d),  # log_a
            tensor(Float32, d),  # bn
            tensor(Float32, d, s, k),  # t
            tensor(Float32, 1, 2 * (k + 1)),  # q
            tensor(Float32, num_inputs, hidden),  # w1_t
            tensor(Float32, hidden),  # b1
            tensor(Float32, k + 2, hidden),  # w2
            tensor(Float32, k + 2),  # b2
            tensor(Float32, d, rank),  # g
            tensor(Float32, d),  # eq
            tensor(Float32, d, rank),  # gh
            tensor(Float32, feat, rank),  # wm
            tensor(Float32, rank, rank),  # m
            tensor(Float32, k, hidden),  # mk_in_t
            tensor(Float32, d),  # alpha
            tensor(BFloat16, vocab, rank),  # cand_v
            tensor(BFloat16, vocab, rank),  # cand_u
            tensor(BFloat16, vocab),  # cand_w
            tensor(Float64, d, s, k),  # out
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        config: TreeHeadConfig,
        ids: torch.Tensor,
        lp: torch.Tensor,
        root: torch.Tensor,
        hidden: torch.Tensor,
        in_nucleus: torch.Tensor,
        noise: torch.Tensor,
        bigram_ids: torch.Tensor,
        bigram_counts: torch.Tensor,
        transition_ids: torch.Tensor,
        transition_probs: torch.Tensor,
        weights: TreeHeadWeights,
        token_tables: TokenTables,
        out: torch.Tensor,
    ) -> CuTeDSLLaunchSpec["TreeHeadNetworkKernel.CompileKey"]:
        """Score every candidate of one draft step under every parent slot.

        The head's `config`, then the arguments of `TreeHeadNetwork.forward`
        as contiguous CUDA tensors, with `hidden` the projected drafter rows
        (fp32 [d, rank]) and the Markov tables one by one: the successors of
        a token in the request's text and their counts, the target's top next
        tokens after it and their probabilities. An id of -1 marks an empty
        entry.
        """
        # The head's sizes come from its config, as at warm-up, not from the
        # tensors: one of another shape fails the launch's check instead of
        # compiling another kernel in a draft step.
        compile_key = self.dispatch(
            num_drafts=config.num_drafts,
            num_candidates=config.num_candidates,
            bigram_entries_per_token=config.bigram_entries_per_token,
            sampled_token_weight=config.sampled_token_weight,
            rank=hidden.shape[1],
            hidden_width=weights.b1.shape[0],
            feature_width=weights.wm.shape[0],
        )
        launch_args = (
            ids,
            lp,
            root,
            hidden,
            in_nucleus,
            noise,
            bigram_ids,
            bigram_counts,
            transition_ids,
            transition_probs,
            *weights,
            *token_tables,
            out,
        )
        return compile_key, launch_args


_TREE_HEAD_NETWORK_KERNEL = TreeHeadNetworkKernel()
