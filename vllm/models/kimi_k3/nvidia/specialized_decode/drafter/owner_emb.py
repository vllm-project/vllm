# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DRAFTSOL (k31-gb300): the DSpark drafter's embedding + first RMSNorm as an owner-row broadcast (K31_DRF_OWNER_EMB=1).

The vocab-parallel embedding all-reduce sums ONE owner row with zeros, so it is a broadcast. ArNorm one-shot moves
32 x [rows, 7168] (3.1 MB inbound at 7 rows; the last-arriving rank still spent 14.5 us in it, prof_b4). Here the
token's owner multicasts its row once into a Lamport row mailbox [cap, 7168] (one writer per row), every rank polls
its 16-B fragment, re-arms it, takes residual = row + 0.0 (ArNorm's sum with zeros: -0 -> +0) and runs ArNorm's RMSNorm
(8-CTA cluster per row, same code). Ids outside every shard give zeros without a poll. Bitwise equal to the served
EmbeddingGather + ArNorm (2-GPU check, tools/draftsol/h_emb.py). In-step TP32 BASE 6: -0.0155 / -0.0165 ms/step.
Lamport single slot: two uses are separated by the whole draft step's rounds (never back-to-back)."""
import os
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream

from vllm.logger import init_logger

from . import comm as C
from ..cutedsl.common.primitives import (
    add_rn, alloc, at, bf16x2, fma as fma_rn, launch, load_volatile, load_words, mul_rn, multicast_words,
    published, rms_norm_rstd, store_relaxed, store_words, unpack_bf16, warp_sum,
)

logger = init_logger(__name__)
clean, store_peer_float = C.clean, C.store_peer_float
AR_CTAS, AR_FRAGS, PAIR_SENT, HIDDEN, ROWS_CAP = C.AR_CTAS, C.AR_FRAGS, C.PAIR_SENT, C.HIDDEN, C.ROWS_CAP
_state = {}


class OwnerEmbNorm:
    @cute.jit
    def __call__(self, *args):
        rows = args[0].shape[0]
        launch(self.kernel, args, (AR_CTAS, rows, 1), 128, cluster=(AR_CTAS, 1, 1))

    @cute.kernel
    def kernel(self, args):
        ids, weight, gamma, out, res_out, box, mc, start, vocab, total, eps = args
        tid, _, _ = cute.arch.thread_idx()
        cta, row, _ = cute.arch.block_idx()
        warp, lane = tid // 32, tid % 32
        active = tid < AR_FRAGS
        col = (cta * AR_FRAGS + tid) * 8
        smem = cutlass.utils.SmemAllocator()
        sums = alloc(smem, Float32, 4)
        parts = alloc(smem, Float32, AR_CTAS)
        square = Float32(0)
        weight_g = (Uint32(0),) * 4
        if active:
            weight_g = load_words(at(gamma, col), count=4)
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        token = Int64(ids[row])
        local = token - start
        valid = (token >= 0) & (token < vocab) & (token < total)
        mine = (token >= 0) & (token < vocab) & (local >= 0) & (local < weight.shape[0])
        values = cute.make_rmem_tensor(8, Float32)
        if active:
            if mine:
                words = load_words(weight.iterator + local * HIDDEN + col, count=4)
                offset = cute.crd2idx((row, col), box.layout)
                multicast_words(mc + Int64(offset) * 2, tuple(clean(w) for w in words))
            got = (Uint32(0),) * 4
            if valid:
                source = at(box, row, col)
                got = load_volatile(source, count=4)
                while not published(got):
                    got = load_volatile(source, count=4)
                store_relaxed(source, (Uint32(PAIR_SENT),) * 4)
            new = []
            for j in cutlass.range_constexpr(4):
                lo, hi = unpack_bf16(got[j])
                word = bf16x2(add_rn(lo, Float32(0)), add_rn(hi, Float32(0)))
                new.append(word)
                values[2 * j], values[2 * j + 1] = unpack_bf16(word)
            store_words(at(res_out, row, col), tuple(new))
            for i in cutlass.range_constexpr(8):
                square = fma_rn(values[i], values[i], square)
        # Every lane reconverges before the shuffle tree (a lone late lane spinning in front of a warp
        # collective costs ~+25 us; ROUNDS-3, facts sec 51). Bitwise no-op.
        cute.arch.sync_warp()
        square = warp_sum(square)
        if lane == 0:
            sums[warp] = square
        cute.arch.sync_threads()
        if tid == 0:
            block = add_rn(add_rn(sums[0], sums[1]), add_rn(sums[2], sums[3]))
            for peer in cutlass.range_constexpr(AR_CTAS):
                store_peer_float(parts.iterator + cta, block, peer)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        total_sq = Float32(0)
        for c2 in cutlass.range_constexpr(AR_CTAS):
            total_sq = add_rn(total_sq, parts[c2])
        rstd = rms_norm_rstd(total_sq, eps)
        if active:
            normed = []
            for j in cutlass.range_constexpr(4):
                g0, g1 = unpack_bf16(weight_g[j])
                normed.append(bf16x2(mul_rn(mul_rn(values[2 * j], rstd), g0), mul_rn(mul_rn(values[2 * j + 1], rstd), g1)))
            store_words(at(out, row, col), tuple(normed))


@cache
def compile_owner_emb(id_dtype, shard_rows, cap, device):
    rows = cute.sym_int32()
    fake = C.fake
    args = (fake((rows,), None, id_dtype, id_dtype.itemsize), fake((shard_rows, HIDDEN)), fake((HIDDEN,)),
            fake((rows, HIDDEN)), fake((rows, HIDDEN)), fake((cap, HIDDEN)))
    args += (Int64(0), Int64(0), Int64(0), Int64(0), Float32(1e-5))
    stream = make_fake_stream(use_tvm_ffi_env_stream=True)
    with torch.accelerator.device_index(device.index):
        return cute.compile(OwnerEmbNorm(), *args, stream, options=C._compile_options(device))


def _box(comm, device):
    box = getattr(comm, "owner_emb_box", None)
    if box is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("K31_DRF_OWNER_EMB: row mailbox first needed inside a capture (set the knob at load)")
        box = comm.owner_emb_box = C.LamportRows(comm.group, device, (ROWS_CAP, HIDDEN // 2), PAIR_SENT)
    return box


def owner_embed(comm, embed, input_ids, first_norm):
    """(hidden, residual) of the draft embedding + first RMSNorm on the owner-row broadcast, or None when
    K31_DRF_OWNER_EMB is off (read per forward, i.e. per capture) or the shape is not served."""
    if os.environ.get("K31_DRF_OWNER_EMB", "0") != "1" or comm is None:
        return None
    ids = input_ids.reshape(-1)
    shard = embed.weight
    rows = ids.shape[0]
    if (ids.dtype not in (torch.int32, torch.int64) or not 1 <= rows <= ROWS_CAP
            or embed.start != comm.rank * shard.shape[0] or first_norm.weight.dtype != torch.bfloat16):
        return None
    lam = _box(comm, shard.device)
    box, mc = lam.view()
    kern = compile_owner_emb(ids.dtype, shard.shape[0], ROWS_CAP, shard.device)
    out = torch.empty((rows, HIDDEN), dtype=torch.bfloat16, device=shard.device)
    res_out = torch.empty_like(out)
    kern(ids.contiguous(), shard, first_norm.weight, out, res_out, box.view(torch.bfloat16), mc,
         int(embed.start), int(embed.vocab), int(shard.shape[0] * comm.tp), float(first_norm.variance_epsilon))
    if not _state.get("logged"):
        _state["logged"] = True
        logger.info("DRAFTSOL K31_DRF_OWNER_EMB engaged: owner-row embedding, rows %d, shard %d, tp %d",
                    rows, shard.shape[0], comm.tp)
    return out, res_out
