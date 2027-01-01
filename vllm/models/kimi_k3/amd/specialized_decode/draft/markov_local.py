# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_DIST_VERIFY``: the TP8 Markov table chain without the draft-logits
all-gather.

``markov_pipe._chain`` runs 40 producers (512 local vocabulary columns each) and
80 readers that pull every rank's BF16 logits words over the links to populate
the full ``[1, 7, 163840]`` draft logits cache for the verification kernel. The
distributed verification (``levers/dist_verify``) reads only the rank's own
shard, so here a producer stores its 512 BF16 logits of every step straight into
the local columns ``rank * 20480 ..`` of the cache (plain stores, visible to the
next launch) and there are no readers and no tagged logits words.

Same producers, noise, scores, packed keys, votes and tokens as the pipelined
chain (the key words keep the layout; the final step's words are 8 x 40, without
the readers' acknowledgements: nobody reads this rank's data after its final
vote). The epoch advances after the final vote.
"""

from vllm.models.kimi_k3.amd.specialized_decode.draft.markov_pipe import (
    _bias,
    _noise,
    _score,
    _step_scalars,
)
from vllm.models.kimi_k3.amd.specialized_decode.draft.markov_table import _vote
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

PRODUCERS = 40


@triton.jit
def _k31_markov_local(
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
    dstat,
    B: tl.constexpr,
):
    tl.static_assert(B == 512)
    P: tl.constexpr = 20480 // B
    pid = tl.program_id(0)
    tag = tl.load(ep).to(tl.uint64)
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
        offset = tl.where(more, 73728 + step * (8 * P) + P * me, P * me)
        tl.store(dest + offset + pid, payload, cache_modifier=".wt")
        # The step's BF16 logits into the local columns of the draft cache.
        row = draft_logits_row(tl.load(idx_map + step).to(tl.int64), mapping)
        tl.store(cache + row * stride0 + step * stride1 + off + vl, logits, mask=mask)
        if dstat is not None:
            # K31_DIST_VERIFY_STATS: this tile's (max, sum exp) of logits / temperature
            lt = tl.where(mask, logits.to(tl.float32), float("-inf"))
            if temp != 0.0:
                lt = lt / temp
            mt = tl.max(lt, axis=0)
            st_ = tl.where(mt > float("-inf"), tl.sum(tl.exp(lt - mt), axis=0), 0.0)
            tl.store(dstat + (step * 40 + pid) * 2, mt)
            tl.store(dstat + (step * 40 + pid) * 2 + 1, st_)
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
                win = _vote(local, tag, 8 * P, 512)
                token = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                tl.store(tokens + step, token)
                tl.store(ep, tl.where(tag >= 16382, 0, tag + 1).to(tl.int32))
