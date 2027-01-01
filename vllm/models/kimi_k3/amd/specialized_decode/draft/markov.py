# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's sequential Markov sampling in one persistent launch (TP8,
one request), behind ``VLLM_K31_DRAFT_MONO`` with the draft monokernels.

The stock lever (``ops/markov_sample``, MARKOV + MARKOVTP) runs a launch a
draft step over this rank's vocabulary slice and all-gathers the step's packed
maxima between the launches (AITER IPC all-gather), after the lm_head's
logits all-gather. Here:

* the base logits are this rank's lm_head shard (``LogitsProcessor``'s
  ``skip_gather``): the vocabulary slice the rank samples is its shard, so the
  logits all-gather is not needed;
* one launch runs every draft step: ``G`` programs of two ``BLOCK``-token
  blocks each, their ``markov_w2`` rows held in registers for every step (the
  stock launches stream the slice's 21 MB a step), each block with the step
  kernel's arithmetic (the same blocks, K chunks, bf16 roundings,
  ``gumbel_noised_argmax`` and packed keys);
* a step's exchange has no atomics (a device-scope atomic or fence goes past
  the XCDs' L2s, and one counter serializes every program's arrival): a
  program stores its blocks' maximum key as two tagged words (``WORDS``,
  low / high 32 bits + the step's 32-bit tag: the draft runner's epoch x slots
  + the step); program 0 polls the rank's words, stores the rank's maximum to
  every rank's peer memory the same way; every program polls the TP ranks'
  words, the largest key is the token, the next step's previous token;
* not greedy, a program stores its blocks' logits to its rank's peer memory
  as it computes them (two bf16 and the tag a 64-bit word), and a small launch
  after reads every rank's words into the draft logits cache (the stock
  lever's logits all-gather after the steps; the remote traffic off the
  steps' path).

The same logits, noise draws, keys and tokens as the stock lever's launches
for the same inputs (bit-equal: every block's arithmetic is the step
kernel's, and the maximum of the keys does not depend on the order they are
taken in).

Every program must be resident (program 0 waits for every program): ``G``
(320 for a 20480-token slice) programs of ``NUM_WARPS`` warps on a 256-CU
MI355X.
"""

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.ops.ll_allreduce import _opaque0
from vllm.models.kimi_k3.amd.ops.markov_sample import (
    BLOCK,
    K_CHUNK,
    NUM_WARPS,
    _pack_key,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

logger = init_logger(__name__)

G_MAX = 512  # programs (two blocks each), every one resident
SPIN = 1 << 22  # polls before a wait gives up (a stalled peer: no hang)
TP = 8
MBOX_BYTES = 4096  # the rank maxima's words at the start of the peer region
_GAT0 = tl.constexpr(MBOX_BYTES // 8)  # the gathered logits' first word
CB = 1024  # gathered words a copy program


@triton.jit
def _words(key, tag):
    """A 64-bit key -> two words: its low / high 32 bits | the tag << 32."""
    hv = tl.arange(0, 2)
    return tl.where(hv == 0, key & 0xFFFFFFFF, key >> 32) | (tag << 32)


@triton.jit
def _wait_keys(offs, mask, tag, SPIN: tl.constexpr):
    """Poll the [n, 2] tagged words at ``offs`` until every masked one carries
    ``tag`` -> their keys [n] (0 off ``mask``)."""
    wv = tl.load(offs, mask=mask, other=0, cache_modifier=".cv")
    ok = tl.min(tl.min(tl.where(mask, (wv >> 32) == tag, True).to(tl.int32), 1), 0)
    n = 0
    while (ok == 0) & (n < SPIN):
        wv = tl.load(offs + _opaque0(), mask=mask, other=0, cache_modifier=".cv")
        ok = tl.min(tl.min(tl.where(mask, (wv >> 32) == tag, True).to(tl.int32), 1), 0)
        n += 1
    half = tl.arange(0, 2)[None, :]
    lo = tl.sum(tl.where(half == 0, wv & 0xFFFFFFFF, 0), 1)
    hi = tl.sum(tl.where(half == 1, wv & 0xFFFFFFFF, 0), 1)
    return tl.where(tl.max(mask.to(tl.int32), 1) > 0, lo | (hi << 32), 0)


@triton.jit
def _w_chunk(
    w2_ptr, v, vmask, C: tl.constexpr, RANK: tl.constexpr, K_CHUNK: tl.constexpr
):
    k = C * K_CHUNK + tl.arange(0, K_CHUNK)
    return tl.load(
        w2_ptr + v[:, None].to(tl.int64) * RANK + k[None, :],
        mask=vmask[:, None],
        other=0.0,
    )


@triton.jit
def _block_key(
    wa, wb, wc, wd, prev, w1_ptr, base_ptr, vl, vmask, v, tok0, seed, pos, temp,
    GREEDY: tl.constexpr, RANK: tl.constexpr, K_CHUNK: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    """The step kernel's arithmetic for one block (its K chunks in order, its
    bf16 roundings) -> (the packed key, the bf16 logits)."""
    k = tl.arange(0, K_CHUNK)
    e_ptr = w1_ptr + prev * RANK + k
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    acc += tl.sum(wa.to(tl.float32) * tl.load(e_ptr).to(tl.float32)[None, :], axis=1)
    acc += tl.sum(
        wb.to(tl.float32) * tl.load(e_ptr + K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    acc += tl.sum(
        wc.to(tl.float32) * tl.load(e_ptr + 2 * K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    acc += tl.sum(
        wd.to(tl.float32) * tl.load(e_ptr + 3 * K_CHUNK).to(tl.float32)[None, :], axis=1
    )
    bias = acc.to(tl.bfloat16).to(tl.float32)
    base = tl.load(base_ptr + vl, mask=vmask, other=0.0)
    logits = (base.to(tl.float32) + bias).to(tl.bfloat16)
    lf = tl.where(vmask, logits.to(tl.float32), float("-inf"))
    if GREEDY:
        value, idx = tl.max(lf, axis=0, return_indices=True)
    else:
        value, idx = gumbel_noised_argmax(
            lf,
            v,
            vmask,
            seed,
            pos,
            temp,
            IS_DRAFTING=True,
            USE_FP64=False,
            APPLY_TEMPERATURE=True,
        )
    return _pack_key(value.to(tl.float32), tok0 + idx), logits


# The 160-program TP8 chain keeps one 128-row tile per program.
# Extra waves split rows while the 128-column reductions stay within
# each wave. Every lane participates in the generation vote.
CHAIN_WARPS = 8
_CHAIN_THREADS = tl.constexpr(64 * CHAIN_WARPS)


@triton.jit
def _rank_keys(local, tag, N: tl.constexpr):
    # Keep the whole program in the poll until all live keys are current.
    tx = tl.arange(0, _CHAIN_THREADS)
    mask = tx < N
    addr = local + tx
    data = tl.load(addr, mask=mask, other=0, cache_modifier=".cv")
    ok = tl.min(tl.where(mask, (data >> 50) == tag, True).to(tl.int32), 0)
    n = 0
    while (ok == 0) & (n < 1048576):
        zero = tl.inline_asm_elementwise(
            "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
        data = tl.load(addr + zero, mask=mask, other=0, cache_modifier=".cv")
        ok = tl.min(tl.where(mask, (data >> 50) == tag, True).to(tl.int32), 0)
        n += 1
    if ok == 0:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v", [], dtype=tl.int32, is_pure=False, pack=1
        )
    win = tl.max(data, 0)
    return win


@triton.jit
def _k31_markov_chain(
    local,
    peers,
    ep,
    slots,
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
    loc,
    me,
):
    """Seven dependent steps on 160 resident programs at TP8.

    Each program keeps 128 rows of W2. The first six steps use
    disjoint slots in the runner's uncached exchange. Program zero
    reads all local keys and publishes one maximum per peer. The
    seventh step reuses the packed logits gather and its finalizer.
    """
    pid = tl.program_id(0)
    tag = tl.load(ep).to(tl.uint64)
    off = me * 20480
    prev = tl.load(ids + tl.load(anchor)).to(tl.int64)
    first = pid * 128
    vl = first + tl.arange(0, 128)
    v = vl + off
    mask = vl < 20480
    wa = _w_chunk(w2, v, mask, 0, 512, 128)
    wb = _w_chunk(w2, v, mask, 1, 512, 128)
    wc = _w_chunk(w2, v, mask, 2, 512, 128)
    wd = _w_chunk(w2, v, mask, 3, 512, 128)
    for step in tl.range(7, num_stages=1, loop_unroll_factor=1):
        req = tl.load(idx_map + step).to(tl.int64)
        temp = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
        seed = spec_step_seed(tl.load(seeds_ptr + req, mask=req >= 0, other=0), step)
        pos = tl.load(pos_ptr + step) - 1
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
        tl.store(loc + step * 20480 + vl, logits)
        if step < 6:
            # High 14 bits are the generation. The low 50 encode the full
            # score and inverted global token ID, preserving key order.
            payload = (tag << 50) | ((best >> 32) << 18) | (best & 0x3FFFF)
            words = local + step * 256
            tl.store(words + pid, payload, cache_modifier=".wt")
            if pid == 0:
                part = _rank_keys(words, tag, 160)
                dest = tl.load(peers + tl.arange(0, 8)).to(tl.pointer_type(tl.uint64))
                tl.store(dest + step * 256 + 160 + me, part, cache_modifier=".wt")
            win = _rank_keys(words + 160, tag, 8)
            prev = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
            if pid == 0:
                tl.store(tokens + step, prev)
        else:
            tl.atomic_max(slots + 6 * 64 + pid % 64, best, sem="relaxed")
            if pid == 0:
                # Each program loaded the epoch before sending its first key.
                # The initial all-ones sentinel must never be a valid epoch.
                tl.store(ep, tl.where(tag >= 16382, 0, tag + 1).to(tl.int32))


@triton.jit
def _stage_logits(mbox_ptr, logits, live, at, tag, BLOCK: tl.constexpr):
    """A block's bf16 logits -> this rank's peer region at word ``at`` (two
    bf16 and the tag a word), for the peers' cache launch to read."""
    u = logits.to(tl.uint16, bitcast=True).to(tl.uint64)
    a, b = tl.split(tl.reshape(u, [BLOCK // 2, 2]))
    words = a | (b << 16) | (tag << 32)
    j = tl.arange(0, BLOCK // 2)
    m = (j * 0 + live.to(tl.int32)) != 0
    tl.store(mbox_ptr + _GAT0 + at + j, words, mask=m, cache_modifier=".wt")


@triton.jit
def _dm_markov_kernel(
    keys_ptr,  # [NSLOT, GP, 2] uint64: the programs' tagged maxima (local)
    mbox_ptr,  # this rank's peer region: [NSLOT, TP, 2] uint64 rank maxima, then
    # the gathered logits words [k, vocab / 2] at MBOX_BYTES
    peers_ptr,  # [TP] int64: every rank's peer region
    ep_ptr,  # the draft runner's epoch (int32 [1])
    input_ids_ptr,
    anchor_idx_ptr,
    tokens_ptr,
    w1_ptr,
    w2_ptr,
    base_ptr,  # this rank's base logits [k, nv] (its lm_head shard)
    base_stride,
    idx_map_ptr,  # [k] request state index
    pos_ptr,  # [k] sampled token position
    temp_ptr,
    seeds_ptr,
    nv,
    v_off,
    vocab,
    GREEDY: tl.constexpr,
    NSTEP: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    K_CHUNK: tl.constexpr,
    NSLOT: tl.constexpr,
    TP: tl.constexpr,
    ME: tl.constexpr,
    G: tl.constexpr,
    GP: tl.constexpr,
    SPIN: tl.constexpr,
):
    tl.static_assert(RANK == 4 * K_CHUNK)
    pid = tl.program_id(0)
    nb = nv // BLOCK
    # the program's two blocks; their markov_w2 rows are read once, for every step
    b0 = pid
    b1 = pid + G
    vl0 = b0 * BLOCK + tl.arange(0, BLOCK)
    vl1 = b1 * BLOCK + tl.arange(0, BLOCK)
    m0 = vl0 < nv
    m1 = vl1 < nv
    v0 = v_off + vl0
    v1 = v_off + vl1
    w00 = _w_chunk(w2_ptr, v0, m0, 0, RANK, K_CHUNK)
    w01 = _w_chunk(w2_ptr, v0, m0, 1, RANK, K_CHUNK)
    w02 = _w_chunk(w2_ptr, v0, m0, 2, RANK, K_CHUNK)
    w03 = _w_chunk(w2_ptr, v0, m0, 3, RANK, K_CHUNK)
    w10 = _w_chunk(w2_ptr, v1, m1, 0, RANK, K_CHUNK)
    w11 = _w_chunk(w2_ptr, v1, m1, 1, RANK, K_CHUNK)
    w12 = _w_chunk(w2_ptr, v1, m1, 2, RANK, K_CHUNK)
    w13 = _w_chunk(w2_ptr, v1, m1, 3, RANK, K_CHUNK)
    ep = tl.load(ep_ptr).to(tl.uint64)
    prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr)).to(tl.int64)
    half = tl.arange(0, 2)[None, :]
    hv = tl.arange(0, 2)
    for step in tl.static_range(NSTEP):
        tag = ((ep * NSLOT + step) & 0xFFFFFFFF).to(tl.uint64)
        if GREEDY:
            seed = 0
            pos = 0
            temp = 0.0
        else:
            req = tl.load(idx_map_ptr + step).to(tl.int64)
            valid = req >= 0
            temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
            seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), step)
            pos = tl.load(pos_ptr + step) - 1
        bp = base_ptr + step * base_stride
        k0, l0 = _block_key(
            w00, w01, w02, w03, prev, w1_ptr, bp, vl0, m0, v0, v_off + b0 * BLOCK,
            seed, pos, temp, GREEDY, RANK, K_CHUNK, BLOCK,
        )  # fmt: skip
        k1, l1 = _block_key(
            w10, w11, w12, w13, prev, w1_ptr, bp, vl1, m1, v1, v_off + b1 * BLOCK,
            seed, pos, temp, GREEDY, RANK, K_CHUNK, BLOCK,
        )  # fmt: skip
        if not GREEDY:
            at = step * (vocab // 2) + v_off // 2
            _stage_logits(mbox_ptr, l0, b0 < nb, at + b0 * (BLOCK // 2), tag, BLOCK)
            _stage_logits(mbox_ptr, l1, b1 < nb, at + b1 * (BLOCK // 2), tag, BLOCK)
        key = tl.maximum(k0, tl.where(b1 < nb, k1, 0))
        tl.store(
            keys_ptr + (step * GP + pid) * 2 + hv,
            _words(key, tag),
            cache_modifier=".wt",
        )
        if pid == 0:
            # the rank's maximum -> every rank
            p = tl.arange(0, GP)[:, None]
            pk = _wait_keys(
                keys_ptr + (step * GP + p) * 2 + half, (p < G) & (half >= 0), tag, SPIN
            )
            words = _words(tl.max(pk, 0), tag)
            for q in tl.static_range(TP):
                dst = tl.load(peers_ptr + q).to(tl.pointer_type(tl.uint64))
                tl.store(dst + (step * TP + ME) * 2 + hv, words, cache_modifier=".wt")
        src = tl.arange(0, TP)[:, None]
        rk = _wait_keys(
            mbox_ptr + (step * TP + src) * 2 + half, (src >= 0) & (half >= 0), tag, SPIN
        )
        best = tl.max(rk, 0)
        prev = (0xFFFFFFFF - (best & 0xFFFFFFFF)).to(tl.int64)
        if pid == 0:
            tl.store(tokens_ptr + step, prev)


@triton.jit
def _dm_markov_cache_kernel(
    peers_ptr,  # [TP] int64: every rank's peer region (its staged words [k, vocab / 2])
    ep_ptr,
    cache_ptr,
    cache_stride0,
    cache_stride1,
    row_map_ptr,
    idx_map_ptr,
    nv,
    vocab,
    NSLOT: tl.constexpr,
    CB: tl.constexpr,
    SPIN: tl.constexpr,
):
    """The logits of step ``program_id(0)``, read from the rank that staged
    each slice (once every word carries the step's tag) -> the request's draft
    logits cache row."""
    s = tl.program_id(0)
    j = tl.program_id(1) * CB + tl.arange(0, CB)
    m = j < vocab // 2
    ep = tl.load(ep_ptr).to(tl.uint64)
    tag = ((ep * NSLOT + s) & 0xFFFFFFFF).to(tl.uint64)
    src = tl.load(peers_ptr + j // (nv // 2), mask=m, other=0)
    offs = src.to(tl.pointer_type(tl.uint64)) + _GAT0 + s * (vocab // 2) + j
    w = tl.load(offs, mask=m, other=0, cache_modifier=".cv")
    ok = tl.min(tl.where(m, (w >> 32) == tag, True).to(tl.int32), 0)
    n = 0
    while (ok == 0) & (n < SPIN):
        w = tl.load(offs + _opaque0(), mask=m, other=0, cache_modifier=".cv")
        ok = tl.min(tl.where(m, (w >> 32) == tag, True).to(tl.int32), 0)
        n += 1
    lo = (w & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    hi = ((w >> 16) & 0xFFFF).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    x = tl.reshape(tl.join(lo, hi), [2 * CB])
    v = 2 * tl.program_id(1) * CB + tl.arange(0, 2 * CB)
    row = draft_logits_row(tl.load(idx_map_ptr + s).to(tl.int64), row_map_ptr)
    tl.store(
        cache_ptr + row * cache_stride0 + s * cache_stride1 + v,
        x,
        mask=(v < vocab) & (row >= 0),
    )


class MarkovState:
    """The launch's per-rank buffers: the programs' maxima (local); ``region``
    (uint64, this rank's) / ``peers`` (every rank's address) the draft
    runner's peer memory of ``region_bytes``."""

    def __init__(self, device, n_spec: int, nv: int, region, peers) -> None:
        self.nslot = triton.next_power_of_2(n_spec + 1)
        self.vocab = nv * TP
        nb = nv // BLOCK
        self.g = -(-nb // 2)
        self.gp = triton.next_power_of_2(self.g)
        self.keys = torch.zeros(
            self.nslot, self.gp, 2, dtype=torch.uint64, device=device
        )
        self.region = region
        self.gat = region[MBOX_BYTES // 8 :]
        self.peers = peers


def region_bytes(n_spec: int, vocab: int) -> int:
    assert triton.next_power_of_2(n_spec + 1) * TP * 2 * 8 <= MBOX_BYTES
    return MBOX_BYTES + n_spec * vocab * 4


def why_not(spec, num_reqs: int, vocab: int, tp_rank: int, tp_size: int) -> str | None:
    """Why a draft step keeps the stock lever's launches (None: this launch
    takes it)."""
    from vllm.models.kimi_k3.amd.ops import markov_sample

    why = markov_sample.why_not(spec, num_reqs) or markov_sample.tp_split_why_not(
        num_reqs, vocab, tp_size
    )
    if why is not None:
        return why
    if tp_size != TP:
        return f"TP {tp_size}"
    if spec.use_confidence_head:
        return "the confidence head"
    nv = vocab // tp_size
    if nv % BLOCK or nv // BLOCK > 2 * G_MAX:
        return f"a {nv}-token slice"
    head = spec.model.model.markov_head
    if head.markov_w1.weight.shape[1] != 4 * K_CHUNK:
        return f"Markov rank {head.markov_w1.weight.shape[1]}"
    return None


def run(spec, st: MarkovState, base: torch.Tensor, epoch, tp_rank: int) -> None:
    """``markov_sample._run_tp`` for one request on the persistent launch:
    ``base`` this rank's base logits [k, nv] (its lm_head shard), ``epoch`` the
    draft runner's (bumped once a draft forward)."""
    n_spec = spec.num_speculative_steps
    nv = base.shape[-1]
    vocab = nv * TP
    head = spec.model.model.markov_head
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    greedy = spec.draft_logits is None
    idx_map = spec.sample_idx_mapping[:n_spec]
    assert base.stride(-1) == 1 and base.dtype == torch.bfloat16
    assert st.gat.numel() >= n_spec * vocab // 2
    _dm_markov_kernel[(st.g,)](
        st.keys,
        st.region,
        st.peers,
        epoch,
        spec.input_buffers.input_ids,
        spec._anchor_idx,
        spec.draft_tokens,
        w1,
        w2,
        base,
        base.stride(0),
        idx_map,
        spec.sample_pos[:n_spec],
        spec.temperature,
        spec.seeds,
        nv,
        tp_rank * nv,
        vocab,
        GREEDY=greedy,
        NSTEP=n_spec,
        RANK=w1.shape[1],
        BLOCK=BLOCK,
        K_CHUNK=K_CHUNK,
        NSLOT=st.nslot,
        TP=TP,
        ME=tp_rank,
        G=st.g,
        GP=st.gp,
        SPIN=SPIN,
        num_warps=NUM_WARPS,
    )
    if greedy:
        return
    cache = spec.draft_logits.values
    _dm_markov_cache_kernel[(n_spec, triton.cdiv(vocab // 2, CB))](
        st.peers,
        epoch,
        cache,
        cache.stride(0),
        cache.stride(1),
        spec.draft_logits.row_mapping,
        idx_map,
        nv,
        vocab,
        NSLOT=st.nslot,
        CB=CB,
        SPIN=SPIN,
        num_warps=4,
    )
