# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_MARKOV_PIPE``: the TP8 Markov table chain with a shorter critical path
between two global votes.

Same programs, inbox layout, tags, stores, scores and outputs as
``markov_table._k31_markov_cache_read_table512``. Every token,
probability-cache row and exchanged word is identical; only the moment an
independent operand is produced changes.

``K31_MARKOV_PIPE=1`` keeps the original protocol word for word:

* producers and copy readers load the peer table once, not once per step.
  The per-step load also waited for every store still in flight;
* the next step's base logits are loaded at the start of a step (clamped to
  the last step, so the load is unconditional and only its own use waits);
* the next step's Gumbel noise is computed after the key push, while the
  other ranks' keys are in flight, instead of after the next row load.

Every score uses the original expressions: the first BF16 rounding of base
plus bias, division by the temperature, the same Gumbel noise, the masked
argmax with the lowest index on ties in the original layout, and the same
packed key."""

import os

from vllm.models.kimi_k3.amd.ops.markov_sample import _pack_key
from vllm.models.kimi_k3.amd.specialized_decode.draft.cache_read import (
    _consume,
    _step_inputs,
)
from vllm.models.kimi_k3.amd.specialized_decode.draft.markov import _rank_keys
from vllm.models.kimi_k3.amd.specialized_decode.draft.markov_table import (
    _publish,
    _vote,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import (
    _DRAFT_NOISE_SALT,
    _log1p_neg_stable,
    murmur3_uniform32,
    spec_step_seed,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row


def mode() -> int:
    """0: the original kernel, 1: the pipelined chain."""
    return 1 if os.getenv("K31_MARKOV_PIPE", "0") == "1" else 0


@triton.jit
def _trap():
    tl.inline_asm_elementwise(
        "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _noise(seed, pos, keys):
    # gumbel_noised_argmax's FP32 noise with IS_DRAFTING=True.
    u = murmur3_uniform32(seed, pos + _DRAFT_NOISE_SALT, keys)
    return -tl.log(-_log1p_neg_stable(u))


@triton.jit
def _score(raw, bias, mask, noise, temp, off_first):
    # markov_table's scoring with gumbel_noised_argmax(APPLY_TEMPERATURE=True,
    # USE_FP64=False), the noise passed in.
    logits = (raw.to(tl.float32) + bias).to(tl.bfloat16)
    lf = tl.where(mask, logits.to(tl.float32), float("-inf"))
    if temp != 0.0:
        lf = lf / temp
        lf = tl.where(mask, lf + noise, float("-inf"))
    value, idx = tl.max(lf, axis=0, return_indices=True)
    return _pack_key(value.to(tl.float32), off_first + idx), logits


@triton.jit
def _step_scalars(simple, t0, s0, p0, idx_map, pos_ptr, temp_ptr, seeds_ptr, step):
    if simple:
        temp = t0
        seed = spec_step_seed(s0, step)
        pos = p0 + step - 1
    else:
        temp, seed, pos = _step_inputs(idx_map, pos_ptr, temp_ptr, seeds_ptr, step)
    return temp, seed, pos


@triton.jit
def _bias(table, prev, vl, mask):
    # The last row starts beyond 2^32 bytes. Use int64 offsets.
    valid = (prev >= 0) & (prev < 163840)
    safe = tl.where(valid, prev, 0).to(tl.int64)
    bias = tl.load(table + safe * 20480 + vl, mask=mask, other=0.0).to(tl.float32)
    if valid == 0:
        _trap()
    return bias


@triton.jit
def _copy_pipe(
    local, peers, k, me, tag, idx_map, cache, stride0, stride1, mapping, B: tl.constexpr
):
    # markov_table._copy with the peer table loaded first.
    P: tl.constexpr = 20480 // B
    C: tl.constexpr = 2048 // B
    rank = k // 10
    dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
    data = tl.load(peers + rank).to(tl.pointer_type(tl.uint64)) + 2048 + (k % 10) * 1024
    for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
        if step < 6:
            _rank_keys(local + 73728 + step * (8 * P) + k * C, tag, C)
        else:
            _rank_keys(local + rank * (P + 80) + (k % 10) * C, tag, C)
        req = tl.load(idx_map + step).to(tl.int64)
        row = draft_logits_row(req, mapping)
        _consume(data + step * 10240, cache, row, step, k, tag, stride0, stride1)
    tl.debug_barrier()
    tl.store(dest + me * (P + 80) + P + k, tag << 50, cache_modifier=".wt")


@triton.jit
def _chain(
    local,
    peers,
    ep,
    ids,
    anchor,
    tokens,
    table,
    base,
    stride,
    idx_map,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    me,
    cache,
    stride0,
    stride1,
    mapping,
    B: tl.constexpr,
):
    tl.static_assert(B == 512)
    P: tl.constexpr = 20480 // B
    pid = tl.program_id(0)
    tag = tl.load(ep).to(tl.uint64)
    if pid >= P:
        _copy_pipe(
            local, peers, pid - P, me, tag, idx_map, cache, stride0, stride1, mapping, B
        )
    else:
        off = me * 20480
        prev = tl.load(ids + tl.load(anchor)).to(tl.int64)
        first = pid * B
        vl = first + tl.arange(0, B)
        v = vl + off
        mask = vl < 20480
        r0 = tl.load(idx_map).to(tl.int64)
        p0 = tl.load(pos_ptr)
        simple = r0 >= 0
        for i in tl.static_range(1, 7):
            simple = simple & (tl.load(idx_map + i).to(tl.int64) == r0)
            simple = simple & (tl.load(pos_ptr + i) == p0 + i)
        t0 = tl.load(temp_ptr + r0, mask=r0 >= 0, other=0.0).to(tl.float32)
        s0 = tl.load(seeds_ptr + r0, mask=r0 >= 0, other=0)
        dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
        bias = _bias(table, prev, vl, mask)
        temp, seed, pos = _step_scalars(
            simple, t0, s0, p0, idx_map, pos_ptr, temp_ptr, seeds_ptr, 0
        )
        raw = tl.load(base + vl, mask=mask, other=0.0)
        noise = _noise(seed, pos, v)
        for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
            more = step < 6
            ahead = tl.load(
                base + tl.minimum(step + 1, 6) * stride + vl, mask=mask, other=0.0
            )
            best, logits = _score(raw, bias, mask, noise, temp, off + first)
            payload = (tag << 50) | ((best >> 32) << 18) | (best & 0x3FFFF)
            offset = tl.where(more, 73728 + step * (8 * P) + P * me, (P + 80) * me)
            tl.store(dest + offset + pid, payload, cache_modifier=".wt")
            _publish(local, logits, step, first, tag, B)
            if more:
                temp, seed, pos = _step_scalars(
                    simple, t0, s0, p0, idx_map, pos_ptr, temp_ptr, seeds_ptr, step + 1
                )
                noise = _noise(seed, pos, v)
                win = _vote(local + 73728 + step * (8 * P), tag, 8 * P, 512)
                prev = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                if pid == 0:
                    tl.store(tokens + step, prev)
                bias = _bias(table, prev, vl, mask)
                raw = ahead
            else:
                if pid == 0:
                    win = _vote(local, tag, 8 * (P + 80), 1024)
                    token = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                    tl.store(tokens + step, token)
                    tl.store(ep, tl.where(tag >= 16382, 0, tag + 1).to(tl.int32))


@triton.jit
def _k31_markov_cache_read_table512_pipe(
    local,
    peers,
    ep,
    ids,
    anchor,
    tokens,
    table,
    base,
    stride,
    idx_map,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    me,
    cache,
    stride0,
    stride1,
    mapping,
    B: tl.constexpr,
):
    _chain(
        local, peers, ep, ids, anchor, tokens, table, base, stride, idx_map,
        pos_ptr, temp_ptr, seeds_ptr, me, cache, stride0, stride1, mapping, B,
    )  # fmt: skip


def kernel():
    """The selected table kernel, or None for the original."""
    return _k31_markov_cache_read_table512_pipe if mode() == 1 else None
