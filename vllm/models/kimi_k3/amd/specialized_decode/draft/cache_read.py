# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 Markov chain with concurrent reads of tagged BF16 logit pairs.

For seven steps, 160 producers score 128 tokens each. The 80 other programs
read one 2048-token segment each from the eight peers and populate the local
draft cache. All 240 programs fit the 256 CUs of the draft runner.

One exchange layout and epoch are shared by all graphs on a runner. In
direct mode each rank receives all final scores and reader completions.
Otherwise each peer leader folds its local completions into its final vote.
Either way the leader waits for every reader before advancing the epoch.
No final word can be overwritten until all ranks enter the next chain.
Its producers need the first six global votes, and its readers need a
final producer key before acknowledging. The initial tag 0x3fff is invalid.
"""

import torch

from vllm.models.kimi_k3.amd.specialized_decode.draft.markov import (
    _block_key,
    _rank_keys,
    _w_chunk,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

# The 2048-word prefix holds seven 256-word control rows in leader mode.
# Direct mode reuses it for 8 x (160 scores + 80 reader ACKs) on draw seven.
FINAL_WORDS = 8 * 240
_FINAL_WORDS = tl.constexpr(FINAL_WORDS)
WORDS = 2048 + 7 * 10240
# Direct first-six votes append one tagged maximum per producer per rank.
FAN_WORDS = WORDS + 6 * 1280
# The optional precomputed bias path uses 40 producers per rank. Supply
# a distinct view of the untouched FAN inbox before any graph captures.
TABLE_WORDS = WORDS + 6 * 8 * 40
_FAN_BASE = tl.constexpr(WORDS)


def supports_weight(weight: torch.Tensor | None, device: torch.device) -> bool:
    """Both Markov matrices must be replicated with the release layout."""
    return (
        weight is not None
        and weight.device == device
        and weight.dtype == torch.bfloat16
        and weight.shape == (163840, 512)
        and weight.is_contiguous()
    )


def supports_cache(values: torch.Tensor, mapping: torch.Tensor | None) -> bool:
    """The reader stores packed pairs through aligned uint32 pointers."""
    return (
        values.dtype == torch.bfloat16
        and values.shape == (1, 7, 163840)
        and values.is_contiguous()
        and values.data_ptr() % 4 == 0
        and values.stride(0) % 2 == 0
        and (
            mapping is None
            or (
                mapping.shape == (1,)
                and mapping.dtype == torch.int32
                and mapping.device == values.device
                and mapping.is_contiguous()
            )
        )
    )


@triton.jit
def _publish_logits(local, vals, step, first, tag):
    u = vals.to(tl.uint16, bitcast=True).to(tl.uint64)
    a, b = tl.split(tl.reshape(u, [64, 2]))
    words = a | (b << 16) | (tag << 32)
    j = tl.arange(0, 64)
    start = 2048 + step * 10240 + first // 2
    tl.store(local + start + j, words, cache_modifier=".wt")


@triton.jit
def _consume(src, cache, row, step, pid, tag, stride0, stride1):
    # One lane owns one 64-bit word in each of two consecutive tiles.
    # All 512 lanes vote on both tags. Never consume an incomplete word.
    j = tl.arange(0, 512)
    lo = tl.load(src + j, cache_modifier=".cv")
    hi = tl.load(src + j + 512, cache_modifier=".cv")
    good = ((lo >> 32) == tag) & ((hi >> 32) == tag)
    ok = tl.min(good.to(tl.int32), axis=0)
    spin = 0
    while (ok == 0) & (spin < 1048576):
        zero = tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
        lo = tl.load(src + j + zero, cache_modifier=".cv")
        hi = tl.load(src + j + 512 + zero, cache_modifier=".cv")
        good = ((lo >> 32) == tag) & ((hi >> 32) == tag)
        ok = tl.min(good.to(tl.int32), axis=0)
        spin += 1
    if ok == 0:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    # BF16, contiguous last dimension and even row strides checked by caller.
    if row >= 0:
        dst = (cache + row * stride0 + step * stride1 + pid * 2048).to(
            tl.pointer_type(tl.uint32)
        )
        tl.store(dst + j, lo.to(tl.uint32))
        tl.store(dst + j + 512, hi.to(tl.uint32))


# One unsigned reduction simultaneously detects stale words and takes the
# exact maximum among valid payloads. A mismatch sets at least one bit
# above the payload of every valid key. Masked lanes contribute zero.
@triton.jit
def _fan_vote(words, tag, N: tl.constexpr):
    lane = tl.arange(0, 2048)
    expected = tag << 50
    # Keep the aligned 64-bit signaling convention even on the first
    # read. Opaque lane offsets disable merging adjacent words.
    addr = (
        words
        + lane
        + tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    )
    value = tl.load(addr, mask=lane < N, other=expected, cache_modifier=".cv")
    best = tl.max(value ^ expected, 0)
    spin = 0
    while ((best >> 50) != 0) & (spin < 1048576):
        zero = tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
        value = tl.load(
            words + lane + zero, mask=lane < N, other=expected, cache_modifier=".cv"
        )
        best = tl.max(value ^ expected, 0)
        spin += 1
    if (best >> 50) != 0:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    return best | expected


@triton.jit
def _cache_worker(
    local,
    peers,
    k,
    me,
    tag,
    idx_map,
    cache,
    stride0,
    stride1,
    mapping,
    FAN: tl.constexpr,
):
    rank = k // 10
    data = tl.load(peers + rank).to(tl.pointer_type(tl.uint64))
    data += 2048 + (k % 10) * 1024
    pitch = 10240
    for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
        # Avoid streaming retries over XGMI ahead of the producers. The
        # local rank-key vote is only a hint. Each payload is independently
        # tagged even if the producer's key arrived earlier than its data.
        if step < 6:
            if FAN:
                # Each 2048-token segment belongs to 16 consecutive producers.
                _rank_keys(local + _FAN_BASE + step * 1280 + k * 16, tag, 16)
            else:
                _rank_keys(local + step * 256 + 160, tag, 8)
        else:
            if FAN:
                # The final keys also gate ACK reuse across generations.
                _rank_keys(local + rank * 240 + (k % 10) * 16, tag, 16)
            else:
                _rank_keys(local + step * 256, tag, 160)
        req = tl.load(idx_map + step).to(tl.int64)
        row = draft_logits_row(req, mapping)
        _consume(data + step * pitch, cache, row, step, k, tag, stride0, stride1)
    # Acknowledgement covers all remote reads by all eight waves, even when
    # the local cache row is absent. A later epoch cannot recycle those
    # words until every rank's final vote includes all 80 acknowledgements.
    tl.debug_barrier()
    if FAN:
        dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
        tl.store(dest + me * 240 + 160 + k, tag << 50, cache_modifier=".wt")
    else:
        tl.store(local + 6 * 256 + 160 + k, tag << 50, cache_modifier=".wt")


@triton.jit
def _step_inputs(idx_map, pos_ptr, temp_ptr, seeds_ptr, step):
    req = tl.load(idx_map + step).to(tl.int64)
    temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
    pos = tl.load(pos_ptr + step) - 1
    return temp, seed, pos


@triton.jit
def _k31_markov_cache_read(
    local,
    peers,
    ep,
    ids,
    anchor,
    tokens,
    w1,
    w2,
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
    FAN: tl.constexpr = False,
):
    pid = tl.program_id(0)
    tag = tl.load(ep).to(tl.uint64)
    if pid >= 160:
        _cache_worker(
            local,
            peers,
            pid - 160,
            me,
            tag,
            idx_map,
            cache,
            stride0,
            stride1,
            mapping,
            FAN,
        )
    else:
        off = me * 20480
        prev = tl.load(ids + tl.load(anchor)).to(tl.int64)
        first = pid * 128
        vl = first + tl.arange(0, 128)
        v = vl + off
        mask = vl < 20480
        if FAN:
            # Check the loaded data on every replay. One active request can
            # occupy any nonnegative state slot. Fallback accepts padding and
            # arbitrary per-position state mappings, just like the baseline.
            r0 = tl.load(idx_map).to(tl.int64)
            p0 = tl.load(pos_ptr)
            simple = r0 >= 0
            for i in tl.static_range(1, 7):
                simple = simple & (tl.load(idx_map + i).to(tl.int64) == r0)
                simple = simple & (tl.load(pos_ptr + i) == p0 + i)
            t0 = tl.load(temp_ptr + r0, mask=r0 >= 0, other=0.0).to(tl.float32)
            s0 = tl.load(seeds_ptr + r0, mask=r0 >= 0, other=0)
        wa = _w_chunk(w2, v, mask, 0, 512, 128)
        wb = _w_chunk(w2, v, mask, 1, 512, 128)
        wc = _w_chunk(w2, v, mask, 2, 512, 128)
        wd = _w_chunk(w2, v, mask, 3, 512, 128)
        for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
            if FAN:
                if simple:
                    temp = t0
                    seed = spec_step_seed(s0, step)
                    pos = p0 + step - 1
                else:
                    temp, seed, pos = _step_inputs(
                        idx_map, pos_ptr, temp_ptr, seeds_ptr, step
                    )
            else:
                temp, seed, pos = _step_inputs(
                    idx_map, pos_ptr, temp_ptr, seeds_ptr, step
                )
            best, logits = _block_key(
                wa,
                wb,
                wc,
                wd,
                prev,
                w1,
                base + step * stride,
                vl,
                mask,
                v,
                off + first,
                seed,
                pos,
                temp,
                False,
                512,
                128,
                128,
            )
            payload = (tag << 50) | ((best >> 32) << 18) | (best & 0x3FFFF)
            words = local + step * 256
            if FAN:
                dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
                offset = tl.where(
                    step < 6, _FAN_BASE + step * 1280 + 160 * me, 240 * me
                )
                tl.store(dest + offset + pid, payload, cache_modifier=".wt")
            else:
                tl.store(words + pid, payload, cache_modifier=".wt")
            _publish_logits(local, logits, step, first, tag)
            if step < 6:
                if FAN:
                    win = _fan_vote(local + _FAN_BASE + step * 1280, tag, 1280)
                else:
                    if pid == 0:
                        part = _rank_keys(words, tag, 160)
                        dest = tl.load(peers + tl.arange(0, 8)).to(
                            tl.pointer_type(tl.uint64)
                        )
                        tl.store(
                            dest + step * 256 + 160 + me, part, cache_modifier=".wt"
                        )
                    win = _rank_keys(words + 160, tag, 8)
                prev = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                if pid == 0:
                    tl.store(tokens + step, prev)
            else:
                if pid == 0:
                    # Low 50 bits of an acknowledgement are zero. Even
                    # the lowest inverted valid token ID is positive.
                    if FAN:
                        win = _fan_vote(local, tag, _FINAL_WORDS)
                    else:
                        part = _rank_keys(words, tag, 240)
                        dest = tl.load(peers + tl.arange(0, 8)).to(
                            tl.pointer_type(tl.uint64)
                        )
                        tl.store(
                            dest + step * 256 + 240 + me, part, cache_modifier=".wt"
                        )
                        win = _rank_keys(words + 240, tag, 8)
                    token = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
                    tl.store(tokens + step, token)
                    tl.store(ep, tl.where(tag >= 16382, 0, tag + 1).to(tl.int32))
