# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Spark DSpark Markov rounds as one persistent, vocabulary-sharded launch.

`fused_markov` runs one launch a round over the whole 202048-token vocabulary on
every TP rank: every rank reads the replicated markov_w2 (207 MB) in each of the 7
rounds and needs the all-gathered base logits. Here TP rank r owns the vocabulary
slice [r * VS, (r + 1) * VS) (VS = vocab / TP, the lm_head shard): it reads only
its slice of markov_w2, keeps its own base-logit slice (lm_head with skip_gather),
and the ranks exchange one (max, token) atom a row, program and round. Every
program polls the TP x NBL atoms of a round in its own mailbox and takes their
first maximum, as `fused_markov`'s argmax over its block maxima. The element math
is `fused_markov`'s (the same tl.dot shape, roundings and Gumbel noise keyed by the
token id), so the draft tokens and the draft logits cache are bit-identical.

An atom is 4 dwords, each carrying the launch tag (launch counter mod 16383) + 1,
written with system-scope stores into every rank's mailbox (an IPC-shared buffer)
and polled with system-scope loads; a peer is at most one launch ahead and the
slots are per round, so no re-arm is needed. Each rank writes its slice of the
draft logits cache locally and pushes it into the peers' caches (IPC-mapped) once
every rank's round-0 atoms arrived (every peer is then inside this launch, past its
rejection sampler). Before publishing a round's atoms every wave waits for its
earlier pushes, so a rank that holds all round-6 atoms holds every peer's cache
slice. Waits are bounded (2 s, s_memrealtime); a timeout sets a sticky health word
on every rank, which `poll_health` raises.

Any step it does not cover runs `fused_markov.sample_sequential`.
"""

import ctypes

import numpy as np
import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.models.muse_spark.amd.ops import fused_markov
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

logger = init_logger(__name__)

K_CHUNK, NUM_WARPS = fused_markov.K_CHUNK, fused_markov.NUM_WARPS
MAX_ROWS = fused_markov.MAX_ROWS
# Tokens a program: 25256 / 256 -> 99 programs a rank. The MFMA K order of a token
# does not depend on the block, so every block size gives fused_markov's bits.
BLOCK = 256
MAX_TP = 8
# Block sizes whose markov_w2 tile (block x 512 bf16) stays in registers across the
# rounds (rows <= 4).
RES_BLOCKS = (128, 256)
TIMEOUT_TICKS = 200_000_000  # 2 s of s_memrealtime (100 MHz)
HEALTH_POLL_INTERVAL = 64
# Mailbox (int32 words): [0] health (sticky; 0x100 | rank + 1), [16] launch counter,
# [64 + 4 p ...] the failure record of program p, atoms from _MSG:
# [round][row][src rank * NBL + block][4].
_LC = tl.constexpr(16)
_REC = tl.constexpr(64)
_MSG = tl.constexpr(4096)
MSG_WORDS = 4096


@triton.jit
def _clock():
    return tl.inline_asm_elementwise(
        "s_memrealtime $0\n s_waitcnt lgkmcnt(0)",
        "=s",
        [],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _drain(x):
    # Every wave waits for its outstanding memory operations (the cache pushes)
    # before the barrier that precedes an atom store. x spans all threads.
    return tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)\n v_mov_b32 $0, $1",
        "=v,v",
        [x],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _tags_ok(d, tag, m3, j4):
    t = tl.where(j4 == 3, d, tl.where(j4 == 2, (d >> 18) & 0x3FFF, (d >> 16) & 0xFFFF))
    ok = ((t == tag) | ~m3).to(tl.int32)
    return tl.min(tl.min(tl.min(ok, axis=2), axis=1), axis=0)


@triton.jit
def _wait_round(
    me,
    tab,
    j,
    tag,
    failed,
    rank,
    b,
    rows,
    rmask,
    WNB,
    timeout,
    vlast,
    MROWS: tl.constexpr,
    WNB_P2: tl.constexpr,
    W: tl.constexpr,
):
    """Poll round j's atoms of every row in this rank's mailbox until all carry
    the tag (or a failure); the round's token of every row."""
    jw = tl.arange(0, WNB_P2)
    j4 = tl.arange(0, 4)
    off = ((j * MROWS + rows[:, None, None]) * WNB + jw[None, :, None]) * 4 + j4[
        None, None, :
    ]
    m3 = rmask[:, None, None] & (jw[None, :, None] < WNB) & (j4[None, None, :] < 4)
    # The loop carries scalars only. Once every atom carries the tag it cannot
    # change before this launch ends (a peer writes round j again only in the
    # next launch, after this rank's last atoms), so the load after the loop
    # reads the same atoms.
    ok = _tags_ok(
        tl.load(me + _MSG + off, mask=m3, other=0, cache_modifier=".cv"), tag, m3, j4
    )
    t0 = _clock()
    while (ok == 0) & (failed == 0):
        ok = _tags_ok(
            tl.load(me + _MSG + off, mask=m3, other=0, cache_modifier=".cv"),
            tag,
            m3,
            j4,
        )
        h = tl.load(me, cache_modifier=".cv")
        late = (_clock() - t0) > timeout
        if late & (h == 0) & (ok == 0):
            # Fail-stop: the record of this program, then the code into every
            # rank's health word (tab = every rank's mailbox, int64 [W]).
            code = 0x100 | (rank + 1)
            rec = tl.where(
                j4 == 0, code, tl.where(j4 == 1, j, tl.where(j4 == 2, b, rank))
            )
            tl.store(me + _REC + b * 4 + j4, rec, cache_modifier=".wt")
            hp = tab.to(tl.pointer_type(tl.int32))
            tl.store(hp, tl.zeros([W], tl.int32) + code, cache_modifier=".wt")
        failed = ((h != 0) | (late & (ok == 0))).to(tl.int32)
    d = tl.load(me + _MSG + off, mask=m3, other=0, cache_modifier=".cv")
    # The first maximum over the atoms in (rank, block) = vocabulary order.
    d0 = tl.sum(tl.where(j4[None, None, :] == 0, d, 0), axis=2)
    d1 = tl.sum(tl.where(j4[None, None, :] == 1, d, 0), axis=2)
    d2 = tl.sum(tl.where(j4[None, None, :] == 2, d, 0), axis=2)
    bits = ((d0 & 0xFFFF) << 16) | (d1 & 0xFFFF)
    m2 = rmask[:, None] & (jw[None, :] < WNB)
    val = tl.where(m2, bits.to(tl.float32, bitcast=True), float("-inf"))
    best = tl.argmax(val, axis=1, tie_break_left=True)
    tok = tl.sum(tl.where(jw[None, :] == best[:, None], d2 & 0x3FFFF, 0), axis=1)
    # A failed wait (garbage atoms) never indexes markov_w1 out of range.
    tok = tl.where(failed != 0, 0, tl.minimum(tok, vlast))
    return tok.to(tl.int64), failed


@triton.jit
def _push_round(
    cache_tab,
    my_cache,
    rank,
    idx_map_ptr,
    idx_stride,
    j,
    num_rows,
    v0,
    vmask,
    failed,
    cache_stride0,
    cache_stride1,
    W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Push this program's slice of round j's cached logits (every row) into the
    W - 1 peers' caches."""
    q = tl.arange(0, W)
    cb = tl.load(cache_tab + q)
    for r in range(num_rows):
        req = tl.load(idx_map_ptr + r * idx_stride + j).to(tl.int64)
        valid = req >= 0
        # 8-element aligned (the host checks the strides, VS and BLOCK): 16-B stores
        o = tl.multiple_of(req * cache_stride0 + j * cache_stride1 + v0, 8)
        o += tl.arange(0, BLOCK)
        x = tl.load(my_cache + o, mask=vmask & valid)
        pp = tl.multiple_of(cb.to(tl.pointer_type(tl.bfloat16)), 16)[:, None]
        # a failed launch never writes into a peer
        mask = (q[:, None] != rank) & vmask[None, :] & valid & (failed == 0)
        tl.store(pp + o[None, :], x[None, :], mask=mask, cache_modifier=".wt")


@triton.jit(
    do_not_specialize=[
        "rank0",
        "tokens_stride",
        "tokens_emu",
        "base_stride",
        "base_emu",
        "cache_stride0",
        "cache_stride1",
        "idx_stride",
        "pos_stride",
        "num_rows",
        "VS",
        "NBL",
        "timeout",
    ]
)
def _markov_tp_kernel(
    mbox_tab,  # int64 [W]: every rank's mailbox (int32 words)
    cache_tab,  # int64 [W]: every rank's draft logits cache values (bf16)
    rank0,  # this rank (1-GPU emulation: 0, rank = program_id(1))
    input_ids_ptr,
    anchor_idx_ptr,
    tokens_ptr,  # draft_tokens [max_num_reqs, n_spec] (+ rank * tokens_emu)
    tokens_stride,
    tokens_emu,
    w1_ptr,  # markov_w1 [vocab, RANK] bf16
    w2_ptr,  # markov_w2 [vocab, RANK] bf16, rows [rank * VS, (rank + 1) * VS) read
    base_ptr,  # this rank's base logits [rows * n_spec, VS] bf16 (+ rank * base_emu)
    base_stride,
    base_emu,
    cache_stride0,
    cache_stride1,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    num_rows,
    VS,
    NBL,
    timeout,
    out_mult,
    soft_cap,
    inv_soft_cap,
    W: tl.constexpr,
    N_SPEC: tl.constexpr,
    MROWS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    K_CHUNK: tl.constexpr,
    ROWS_P2: tl.constexpr,
    DOT_N: tl.constexpr,
    WNB_P2: tl.constexpr,
    HAS_CACHE: tl.constexpr,
    SOFT_CAP: tl.constexpr,
    RES: tl.constexpr,  # markov_w2 tile loaded once a launch, kept in registers
):
    b = tl.program_id(0)
    rank = rank0 + tl.program_id(1)
    tokens_ptr += tl.program_id(1).to(tl.int64) * tokens_emu
    base_ptr += tl.program_id(1).to(tl.int64) * base_emu
    me = tl.multiple_of(tl.load(mbox_tab + rank).to(tl.pointer_type(tl.int32)), 16)
    my_cache = tl.load(cache_tab + rank).to(tl.pointer_type(tl.bfloat16))
    my_cache = tl.multiple_of(my_cache, 16)
    q = tl.arange(0, W)
    tab = tl.load(mbox_tab + q)
    WNB = W * NBL
    lc = tl.load(me + _LC)
    tag = ((lc.to(tl.int64) & 0xFFFFFFFF) % 16383 + 1).to(tl.int32)
    # sticky: a launch before failed
    failed = (tl.load(me, cache_modifier=".cv") != 0).to(tl.int32)
    lv = b * BLOCK + tl.arange(0, BLOCK)
    # = lv < VS (VS % 8 == 0), constant over 8 tokens: 16-B vector stores
    vmask = (lv // 8) < (VS // 8)
    v0 = tl.multiple_of(rank * VS + b * BLOCK, 8)  # the host checks VS, BLOCK % 8
    v = v0 + tl.arange(0, BLOCK)  # global token ids of this block
    rows = tl.arange(0, ROWS_P2)
    rmask = rows < num_rows
    j4 = tl.arange(0, 4)
    n = tl.arange(0, DOT_N)
    anchor = tl.load(anchor_idx_ptr + rows, mask=rmask, other=0)
    prev = tl.load(input_ids_ptr + anchor, mask=rmask, other=0).to(tl.int64)
    if RES:  # the round body's 8 chunk loads, once (the tile is the same each round)
        wp = w2_ptr + v[:, None].to(tl.int64) * RANK + tl.arange(0, K_CHUNK)[None, :]
        wc0 = tl.load(wp + 0 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc1 = tl.load(wp + 1 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc2 = tl.load(wp + 2 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc3 = tl.load(wp + 3 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc4 = tl.load(wp + 4 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc5 = tl.load(wp + 5 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc6 = tl.load(wp + 6 * K_CHUNK, mask=vmask[:, None], other=0.0)
        wc7 = tl.load(wp + 7 * K_CHUNK, mask=vmask[:, None], other=0.0)
    for step in range(N_SPEC):
        if step > 0:
            prev, failed = _wait_round(
                me,
                tab,
                step - 1,
                tag,
                failed,
                rank,
                b,
                rows,
                rmask,
                WNB,
                timeout,
                W * VS - 1,
                MROWS,
                WNB_P2,
                W,
            )
            t_mask = rmask & (b == 0)
            tl.store(tokens_ptr + rows * tokens_stride + (step - 1), prev, mask=t_mask)
        # ---- fused_markov._markov_round_kernel's round body (same element math) ----
        sel = n[:, None] == rows[None, :]
        prev_n = tl.sum(tl.where(sel, prev[None, :], 0), axis=1)
        acc = tl.zeros([BLOCK, DOT_N], dtype=tl.float32)
        if RES:
            ep = w1_ptr + prev_n[None, :] * RANK + tl.arange(0, K_CHUNK)[:, None]
            acc = tl.dot(wc0, tl.load(ep + 0 * K_CHUNK), acc)
            acc = tl.dot(wc1, tl.load(ep + 1 * K_CHUNK), acc)
            acc = tl.dot(wc2, tl.load(ep + 2 * K_CHUNK), acc)
            acc = tl.dot(wc3, tl.load(ep + 3 * K_CHUNK), acc)
            acc = tl.dot(wc4, tl.load(ep + 4 * K_CHUNK), acc)
            acc = tl.dot(wc5, tl.load(ep + 5 * K_CHUNK), acc)
            acc = tl.dot(wc6, tl.load(ep + 6 * K_CHUNK), acc)
            acc = tl.dot(wc7, tl.load(ep + 7 * K_CHUNK), acc)
        else:
            for k0 in tl.static_range(0, RANK, K_CHUNK):
                k = k0 + tl.arange(0, K_CHUNK)
                w = tl.load(
                    w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
                    mask=vmask[:, None],
                    other=0.0,
                )
                e = tl.load(w1_ptr + prev_n[None, :] * RANK + k[:, None])
                acc = tl.dot(w, e, acc)
        vals = tl.full([ROWS_P2], float("-inf"), tl.float32)
        toks = tl.zeros([ROWS_P2], tl.int32)
        for r in range(num_rows):
            bias = tl.max(tl.where(n[None, :] == r, acc, float("-inf")), axis=1)
            bias = bias.to(tl.bfloat16).to(tl.float32)
            bo = tl.multiple_of((r * N_SPEC + step) * base_stride, 8)
            base = tl.load(base_ptr + bo + lv, mask=vmask, other=0.0)
            x = (base.to(tl.float32) + bias).to(tl.bfloat16).to(tl.float32)
            x = x * out_mult
            if SOFT_CAP:
                x = soft_cap * tl.extra.hip.libdevice.tanh(x * inv_soft_cap)
            if HAS_CACHE:
                req = tl.load(idx_map_ptr + r * idx_stride + step).to(tl.int64)
                valid = req >= 0
                xc = x.to(tl.bfloat16)
                o = tl.multiple_of(req * cache_stride0 + step * cache_stride1 + v0, 8)
                o += tl.arange(0, BLOCK)
                tl.store(my_cache + o, xc, mask=vmask & valid)
                if step == N_SPEC - 1:  # the last round's slice goes before its atoms
                    cb = tl.load(cache_tab + q)
                    pp = tl.multiple_of(cb.to(tl.pointer_type(tl.bfloat16)), 16)
                    mask = (q[:, None] != rank) & vmask[None, :] & valid & (failed == 0)
                    tl.store(
                        pp[:, None] + o[None, :],
                        xc[None, :],
                        mask=mask,
                        cache_modifier=".wt",
                    )
                x = xc.to(tl.float32)
                temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
                seed = tl.load(seeds_ptr + req, mask=valid, other=0)
                seed = spec_step_seed(seed, step)
            else:
                temp = 0.0
                seed = 0
            pos = tl.load(pos_ptr + r * pos_stride + step) - 1
            value, idx = gumbel_noised_argmax(
                tl.where(vmask, x, float("-inf")),
                v,
                vmask,
                seed,
                pos,
                temp,
                IS_DRAFTING=True,
                USE_FP64=False,
                APPLY_TEMPERATURE=True,
            )
            vals = tl.where(rows == r, value, vals)
            toks = tl.where(rows == r, (rank * VS + b * BLOCK + idx).to(tl.int32), toks)
        # ---- publish this program's atoms of every row to every rank ----
        lv = _drain(lv)
        tl.debug_barrier()
        bits = vals.to(tl.int32, bitcast=True)
        atom = tl.where(
            j4[None, :] == 0,
            (tag << 16) | ((bits[:, None] >> 16) & 0xFFFF),
            tl.where(
                j4[None, :] == 1,
                (tag << 16) | (bits[:, None] & 0xFFFF),
                tl.where(j4[None, :] == 2, (tag << 18) | toks[:, None], tag),
            ),
        )
        ao = ((step * MROWS + rows[:, None]) * WNB + rank * NBL + b) * 4
        ao += j4[None, :] + _MSG
        ap = tl.multiple_of(tab.to(tl.pointer_type(tl.int32)), 16)
        tl.store(
            ap[:, None, None] + ao[None, :, :],
            atom[None, :, :],
            mask=rmask[None, :, None] & (q[:, None, None] < W),
            cache_modifier=".wt",
        )
        if HAS_CACHE:
            # Every peer is inside this launch once round 0's atoms are in: push
            # rounds 0 and 1 after round 1's atoms, then round i after round i's
            # (the last round went out above).
            if step == 1:
                _push_round(
                    cache_tab,
                    my_cache,
                    rank,
                    idx_map_ptr,
                    idx_stride,
                    0,
                    num_rows,
                    v0,
                    vmask,
                    failed,
                    cache_stride0,
                    cache_stride1,
                    W,
                    BLOCK,
                )
            if (step >= 1) & (step < N_SPEC - 1):
                _push_round(
                    cache_tab,
                    my_cache,
                    rank,
                    idx_map_ptr,
                    idx_stride,
                    step,
                    num_rows,
                    v0,
                    vmask,
                    failed,
                    cache_stride0,
                    cache_stride1,
                    W,
                    BLOCK,
                )
    prev, failed = _wait_round(
        me,
        tab,
        N_SPEC - 1,
        tag,
        failed,
        rank,
        b,
        rows,
        rmask,
        WNB,
        timeout,
        W * VS - 1,
        MROWS,
        WNB_P2,
        W,
    )
    t_mask = rmask & (b == 0)
    tl.store(tokens_ptr + rows * tokens_stride + (N_SPEC - 1), prev, mask=t_mask)
    if b == 0:
        tl.store(me + _LC, lc + 1)


def _hip():
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    return CudaRTLibrary()


def _address_range(lib, ptr: int) -> tuple[int, int]:
    base, size = ctypes.c_void_p(), ctypes.c_size_t()
    f = lib.lib.hipMemGetAddressRange
    f.restype = ctypes.c_int
    f.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_void_p,
    ]
    err = f(ctypes.byref(base), ctypes.byref(size), ctypes.c_void_p(ptr))
    if err != 0 or base.value is None:
        raise RuntimeError(f"hipMemGetAddressRange failed ({err})")
    return base.value, size.value


class PeerCache:
    """Every rank's draft logits cache tensor, mapped by every rank (the IPC handle
    of the allocation that holds it + the offset): no new memory."""

    def __init__(self, t: torch.Tensor, group) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import (
            cudaIpcMemHandle_t,
        )

        self.lib = _hip()
        self.rank = dist.get_rank(group=group)
        base, size = _address_range(self.lib, t.data_ptr())
        off = t.data_ptr() - base
        assert off >= 0 and off + t.numel() * t.element_size() <= size
        handle = self.lib.cudaIpcGetMemHandle(ctypes.c_void_p(base))
        items: list = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(items, (bytes(handle), off), group=group)
        self._opened, self.pointers = [], []
        for r, (raw, o) in enumerate(items):
            if r == self.rank:
                self.pointers.append(t.data_ptr())
                continue
            p = self.lib.cudaIpcOpenMemHandle(cudaIpcMemHandle_t.from_buffer_copy(raw))
            self._opened.append(p)
            self.pointers.append(p.value + o)

    def close(self) -> None:
        while self._opened:
            self.lib.cudaIpcCloseMemHandle(self._opened.pop())


class State:
    """The mailboxes, the cache maps and the health check of one TP group."""

    def __init__(
        self,
        cache: torch.Tensor | None,
        mrows: int,
        n_spec: int,
        vocab: int,
        group,
        emulate: int = 0,
        device=None,
        block: int = BLOCK,
    ):
        from vllm.models.muse_spark.amd.mono.peer import PeerBuffer

        # tests: `emulate` ranks in one launch on one GPU, all buffers local
        self.emulate = emulate
        self.W = emulate or dist.get_world_size(group=group)
        self.rank = 0 if emulate else dist.get_rank(group=group)
        self.VS = vocab // self.W
        self.block = block
        self.res = block in RES_BLOCKS
        self.NBL = triton.cdiv(self.VS, self.block)
        self.mrows, self.n_spec = mrows, n_spec
        self.nbytes = 4 * (MSG_WORDS + n_spec * mrows * self.W * self.NBL * 4)
        dev = device or torch.device("cuda", torch.accelerator.current_device_index())
        self.peers = self.pcache = None
        if emulate:
            self.mbox_t = [
                torch.zeros(self.nbytes // 4, dtype=torch.int32, device=dev)
                for _ in range(self.W)
            ]
            ptrs = [m.data_ptr() for m in self.mbox_t]
        else:
            self.peers = PeerBuffer(self.nbytes, group)
            ptrs = self.peers.pointers
            self.pcache = PeerCache(cache, group) if cache is not None else None
        self.mbox_tab = torch.tensor(ptrs, dtype=torch.int64, device=dev)
        self.cache_tab = torch.zeros(self.W, dtype=torch.int64, device=dev)
        if self.pcache is not None:
            self.cache_tab.copy_(torch.tensor(self.pcache.pointers))
        self.health_host = torch.zeros(1, dtype=torch.int32).pin_memory()
        self._event: torch.cuda.Event | None = None
        self._steps = 0
        self.compiled: set = set()

    def peek(self, n: int, r: int | None = None) -> torch.Tensor:
        """Words [0, n) of rank r's mailbox (default this rank's), stream-ordered."""
        r = self.rank if r is None else r
        if self.emulate:
            return self.mbox_t[r][:n].clone()
        out = torch.empty(n, dtype=torch.int32, device=self.mbox_tab.device)
        grid = (triton.cdiv(n, 1024),)
        _peek_kernel[grid](self.mbox_tab, r, out, n, BLOCK=1024)
        return out

    def poll_health(self) -> None:
        """Raise if a launch failed (an asynchronous copy every
        HEALTH_POLL_INTERVAL calls, checked one interval later)."""
        if torch.cuda.is_current_stream_capturing():
            return
        self._steps += 1
        if self._event is not None and self._event.query():
            self._event = None
            if int(self.health_host[0]) != 0:
                rec = self.peek(64 + 4 * self.NBL)[64:].view(self.NBL, 4)
                raise RuntimeError(
                    f"Muse Spark DSpark Markov launch failed on rank {self.rank}: "
                    f"health {int(self.health_host[0]):#x}, "
                    f"records {rec[rec[:, 0] != 0][:8].tolist()}"
                )
        if self._event is None and self._steps % HEALTH_POLL_INTERVAL == 0:
            self.health_host.copy_(self.peek(1), non_blocking=True)
            self._event = torch.cuda.Event()
            self._event.record()


@triton.jit
def _peek_kernel(mbox_tab, r, out_ptr, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = tl.multiple_of(tl.load(mbox_tab + r).to(tl.pointer_type(tl.int32)), 16)
    x = tl.load(m + i, mask=i < n, cache_modifier=".cv")
    tl.store(out_ptr + i, x, mask=i < n)


_states: dict = {}
_logged: set = set()


def _why_not(spec, num_reqs: int, tp_size: int) -> str | None:
    why = fused_markov._why_not(spec, num_reqs)
    if why is not None:
        return why
    model = spec.model
    vocab = model.model.markov_head.markov_w2.weight.shape[0]
    if bool(spec.use_fp64_gumbel):
        return "fp64 Gumbel noise"
    if not 1 <= tp_size <= MAX_TP or vocab % tp_size:
        return f"TP {tp_size} for vocabulary {vocab}"
    if getattr(model.lm_head, "tp_size", tp_size) != tp_size:
        return "an lm_head that is not vocab-sharded over the TP group"
    cache = spec.draft_logits
    if cache is not None and num_reqs > min(MAX_ROWS, cache.values.shape[0]):
        return f"{num_reqs} requests"
    # Every program waits for every program of a round: all must be resident.
    nbl = triton.cdiv(vocab // tp_size, BLOCK)
    props = torch.cuda.get_device_properties(spec.seeds.device)
    if nbl > props.multi_processor_count:
        return f"{nbl} programs a rank (more than the CUs)"
    # 16-B aligned cache rows and blocks (the kernel's tl.multiple_of(., 8) hints)
    if (vocab // tp_size) % 8 or (cache is not None and cache.values.stride(1) % 8):
        return "a vocabulary slice or cache row not a multiple of 8 tokens"
    return None


def setup(spec, group=None, emulate: int = 0, block: int = BLOCK) -> State:
    """Mailboxes and cache maps (collective over the TP group's CPU group)."""
    cache = spec.draft_logits.values if spec.draft_logits is not None else None
    w2 = spec.model.model.markov_head.markov_w2.weight
    mrows = min(MAX_ROWS, cache.shape[0]) if cache is not None else MAX_ROWS
    st = State(
        *(cache, mrows, spec.num_speculative_steps, w2.shape[0], group),
        emulate=emulate,
        device=w2.device,
        block=block,
    )
    if not emulate:
        from vllm.models.muse_spark.amd.mono.decoder import register_health_check

        register_health_check(id(st), st.poll_health)
        st.peek(1)  # compile the health peek now, not 64 steps into serving
    return st


def launch(
    spec,
    st: State,
    num_reqs: int,
    base_local: torch.Tensor,
    timeout: int = TIMEOUT_TICKS,
    warmup: bool = False,
    tokens: torch.Tensor | None = None,
) -> None:
    """One launch. base_local: [num_reqs * n_spec, VS] (emulation: [W, ., VS]);
    tokens: the draft tokens (default spec.draft_tokens; emulation:
    [W, max_num_reqs, n_spec])."""
    model = spec.model
    n_spec = spec.num_speculative_steps
    head = model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    idx_map = spec.sample_idx_mapping[: num_reqs * n_spec].view(num_reqs, n_spec)
    sample_pos = spec.sample_pos[: num_reqs * n_spec].view(num_reqs, n_spec)
    has_cache = spec.draft_logits is not None
    cache = spec.draft_logits.values if has_cache else None
    tokens = spec.draft_tokens if tokens is None else tokens
    tokens_emu = tokens.stride(0) if tokens.dim() == 3 else 0
    base_emu = base_local.stride(0) if base_local.dim() == 3 else 0
    soft_cap = model.output_soft_cap_temp
    rows_p2 = triton.next_power_of_2(num_reqs)
    assert not st.res or w1.shape[1] == 8 * K_CHUNK, "RES unrolls 8 chunks of K_CHUNK"
    grid = (st.NBL, st.emulate or 1)
    args = (
        *(st.mbox_tab, st.cache_tab, st.rank, spec.input_buffers.input_ids),
        *(spec._anchor_idx, tokens, tokens.stride(-2), tokens_emu, w1, w2),
        *(base_local, base_local.stride(-2), base_emu),
        cache.stride(0) if cache is not None else 0,
        cache.stride(1) if cache is not None else 0,
        *(idx_map, idx_map.stride(0), sample_pos, sample_pos.stride(0)),
        *(spec.temperature, spec.seeds, num_reqs, st.VS, st.NBL, timeout),
        float(np.float32(model.output_multiplier)),
        float(soft_cap or 1.0),
        float(np.float32(1.0) / np.float32(soft_cap or 1.0)),
    )
    kw = dict(
        W=st.W,
        N_SPEC=n_spec,
        MROWS=st.mrows,
        RANK=w1.shape[1],
        BLOCK=st.block,
        K_CHUNK=K_CHUNK,
        ROWS_P2=rows_p2,
        DOT_N=max(16, rows_p2),
        WNB_P2=triton.next_power_of_2(st.W * st.NBL),
        HAS_CACHE=has_cache,
        SOFT_CAP=soft_cap is not None,
        RES=int(st.res and rows_p2 <= 4),  # more rows: register spills
        num_warps=NUM_WARPS,
    )
    if warmup:
        _markov_tp_kernel.warmup(*args, grid=grid, **kw)
        return
    _markov_tp_kernel[grid](*args, **kw)


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """DSparkSpeculator._sample_sequential as one vocabulary-sharded persistent
    launch a rank; `fused_markov.sample_sequential` for any step it does not
    cover. Returns False, having done nothing, when neither covers the step."""
    from vllm.distributed.parallel_state import get_tp_group

    tp = get_tp_group()
    why = _why_not(spec, num_reqs, tp.world_size)
    capturing = torch.cuda.is_current_stream_capturing()
    st = _states.get(id(spec))
    if why is None and st is None and capturing:
        why = "set-up during CUDA graph capture"
    if why is not None:
        if why not in _logged:
            _logged.add(why)
            logger.info("Muse Spark DSpark Markov: one launch a round (%s)", why)
        return fused_markov.sample_sequential(spec, num_reqs, head_hidden)
    if st is None:
        st = _states[id(spec)] = setup(spec, tp.cpu_group)
        logger.info(
            "Muse Spark DSpark Markov: the rounds as one launch of %d programs a "
            "rank, vocabulary slice %d, mailbox %d B",
            *(st.NBL, st.VS, st.nbytes),
        )
    model = spec.model
    sample_hidden = head_hidden[spec.sample_indices[: num_reqs * st.n_spec]]
    # compute_draft_logits, this rank's vocabulary shard, not gathered
    base_local = model.logits_processor(
        model.lm_head, sample_hidden.to(torch.bfloat16), skip_gather=True
    )
    key = (num_reqs, spec.draft_logits is not None)
    if key not in st.compiled:
        # Compile on every rank before any rank launches: a rank that compiles
        # while its peers wait would trip their bounded waits.
        launch(spec, st, num_reqs, base_local, warmup=True)
        st.compiled.add(key)
        if not capturing:
            dist.barrier(group=tp.cpu_group)
    launch(spec, st, num_reqs, base_local)
    return True
