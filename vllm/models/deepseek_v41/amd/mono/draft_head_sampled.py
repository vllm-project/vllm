# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's probabilistic Markov chain, vocab-sharded across TP ranks,
in one launch (gfx950, --monokernel, TP8).

`ops/fused_markov.py` serves `draft_sample_method=probabilistic` from the
full-vocabulary base logits, so every rank first all-gathers them and then reads
the whole markov_w2 (66 MB) once a draft step. Here every rank keeps its lm_head
logit shard and its markov_w2 rows:

- Per draft step and request, a CTA computes its tile's logits exactly as
  `fused_markov._markov_step_kernel` does (same [256, 64] products and fp32
  sums, so the same bf16 bias and logits bit for bit), stores them into its own
  rank's draft logits cache and takes the tile's Gumbel-max with vLLM's
  `gumbel_noised_argmax`. The noise is keyed by (seed of the request and step,
  position, token id), never by the rank or the tile, so each token draws the
  same noise as in `fused_markov`.
- The tile's best (value, token id) is packed into one order-preserving 64-bit
  word with a 15-bit tag and stored into every rank's mailbox. Every CTA polls
  for the `TP * T` words of its step and takes the largest: the largest Gumbel
  value, the smallest token id among equal values, as fused_markov's argmax
  over its blocks. That token is the next step's previous token.
- The rejection sampler needs the full-vocabulary draft logits on every rank.
  Every CTA also stores its tile's logits, two bf16 values and a 32-bit tag a
  word, into every peer's staging area; a CTA copies its tile range of every
  peer's shard from its own staging area into the draft logits cache, one step
  behind, while it waits for the next step's words. The cache then holds what
  fused_markov stores, without any all-gather of logits.

Every wait is bounded (`MAX_POLLS`). A wait that runs out sets a sticky error
word (`state[ERR]`); later launches then do not wait at all, and the draft step
checks the word with `torch._assert_async`. A timed-out step writes token 0, so
no later kernel indexes out of range before the check fires.

Why no slot is read stale: every launch rewrites every mailbox word (all lanes,
all steps), so a word holds this launch's or the previous launch's value, and
the two tags differ by STEPS (mod 32767). A peer can overwrite staging step 0
only after it has this rank's last-step words, and this rank copies step 0
before it pushes them (STEPS >= 3); staging step s > 0 of the next launch needs
this rank's step s - 1 words of that launch. Staging rows a launch leaves
unwritten keep older tags (a 31-bit tag, equal again only after 2**31 / STEPS
launches).

All `T` CTAs must be co-resident (`T * TP <= 512`, at most 128 CTAs a rank).
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

logger = init_logger(__name__)

# The TP sizes that take the sharded head (measured at TP8; the kernel also
# runs, bit for bit, at TP2 / TP4).
TPS = (8,)
# Requests at most: the lanes of a mailbox word group.
LANES = 8
MAX_ROWS = LANES
# Draft steps: at least 3 (the staging copy lag, see above), at most 8.
MIN_STEPS, MAX_STEPS = 3, 8
# Token ids of a tile, the Markov rank's columns a product, and the warps: the
# values of fused_markov (BLOCK, K_CHUNK, NUM_WARPS), so that the bias is summed
# in the same order and is bit for bit fused_markov's.
BLOCK = 256
K_CHUNK = 64
NUM_WARPS = 4
# CTAs x ranks: the words a CTA polls for each request, at most.
_WORDS_PER_REQUEST = 512
MAX_CTAS = 128
# Polls of one wait before the launch gives up: the first SPIN_POLLS back to
# back, the others each after an `s_sleep 127` (~3.4 us at 2.4 GHz), so a wait
# gives up after about five minutes. Ranks can reach their first launches
# minutes apart (each compiles its kernels at warm-up; measured at TP8 with a
# cold Triton cache), and a timeout fails the engine.
MAX_POLLS = 1 << 26
SPIN_POLLS = 4096
# Token ids fit 17 bits of a mailbox word.
MAX_VOCAB = 1 << 17
MAX_PEERS = 8
# state[]: the launch epoch, CTAs done, the sticky error word.
EPOCH, DONE, ERR = 0, 1, 2
ERR_MAILBOX, ERR_STAGING = 1, 2
_TAG15 = 32767
_PAYLOAD = (1 << 49) - 1


@triton.jit
def _poll_pause(polls):
    """Count a poll; past SPIN_POLLS polls, sleep a while first."""
    if polls >= 4096:
        polls = tl.inline_asm_elementwise(
            "s_sleep 127\n v_mov_b32 $0, $1",
            "=v,v",
            [polls],
            dtype=tl.int32,
            is_pure=False,
            pack=1,
        )
    return polls + 1


@triton.jit
def _key32(value):
    """Order-preserving unsigned 32-bit key of an fp32 value, in an int64: a
    larger value, a larger key; -0 counted as +0, as `tl.max` compares them."""
    bits = value.to(tl.int32, bitcast=True)
    bits = tl.where(bits == -2147483648, 0, bits)
    key = tl.where(bits < 0, ~bits, bits ^ -2147483648)
    return key.to(tl.int64) & 0xFFFFFFFF


@triton.jit
def _tile_logits(
    w1_ptr, w2_ptr, base_row_ptr, prev, v, vmask, gid,
    RANK: tl.constexpr, BLOCK: tl.constexpr, K_CHUNK: tl.constexpr,
):  # fmt: skip
    """bf16(base + bf16(W2[gid] . W1[prev])) of a tile: fused_markov's code."""
    kk = tl.arange(0, K_CHUNK)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k0 in tl.static_range(0, RANK, K_CHUNK):
        k = k0 + kk
        w = tl.load(
            w2_ptr + gid[:, None].to(tl.int64) * RANK + k[None, :],
            mask=vmask[:, None],
            other=0.0,
        ).to(tl.float32)
        e = tl.load(w1_ptr + prev * RANK + k).to(tl.float32)
        acc += tl.sum(w * e[None, :], axis=1)
    bias = acc.to(tl.bfloat16).to(tl.float32)
    base = tl.load(base_row_ptr + v, mask=vmask, other=0.0)
    return (base.to(tl.float32) + bias).to(tl.bfloat16)


@triton.jit
def _peer_ptrs(peer_ptr, TP: tl.constexpr):
    """Every rank's peer buffer base, [TP] pointers (read from device memory)."""
    return tl.load(peer_ptr + tl.arange(0, TP)).to(tl.pointer_type(tl.int64))


@triton.jit
def _copy_staged(
    stage_ptr, shard_ptr, cache_ptr, cache_stride0, cache_stride1,
    idx_map_ptr, idx_stride, state_ptr, cap, tag32, rank, t, vhalf, s,
    ROWS: tl.constexpr, TP: tl.constexpr, SUB: tl.constexpr,
    BLOCK: tl.constexpr, LANES: tl.constexpr,
):  # fmt: skip
    """Copy this CTA's tile range of every peer's shard of step `s` from this
    rank's staging area into the draft logits cache, all peers at once.
    Returns the poll cap (0 once a wait ran out)."""
    HALF: tl.constexpr = BLOCK // 2
    pair = tl.arange(0, HALF)
    pv = tl.arange(0, TP)
    pstart = tl.load(shard_ptr + 2 * pv)
    pvalid = tl.load(shard_ptr + 2 * pv + 1)
    for r in range(ROWS):
        req = tl.load(idx_map_ptr + r * idx_stride + s).to(tl.int64)
        for sub in range(SUB):
            local0 = (t * SUB + sub) * BLOCK
            pm = (pv[:, None] != rank) & (2 * pair[None, :] < pvalid[:, None] - local0)
            at = (
                stage_ptr
                + (s * LANES + r) * vhalf
                + (pstart[:, None] + local0) // 2
                + pair[None, :]
            )
            got = tl.load(at, mask=pm, other=0, cache_modifier=".cv", volatile=True)
            pending = tl.sum((pm & ((got >> 32) != tag32)).to(tl.int32))
            polls = 0
            while (pending > 0) & (polls < cap):
                got = tl.load(at, mask=pm, other=0, cache_modifier=".cv", volatile=True)
                pending = tl.sum((pm & ((got >> 32) != tag32)).to(tl.int32))
                polls = _poll_pause(polls)
            if pending > 0:
                tl.atomic_or(state_ptr + 2, 2)
                cap = cap * 0
            lo = (got & 0xFFFF).to(tl.int32).to(tl.int16)
            hi = ((got >> 16) & 0xFFFF).to(tl.int32).to(tl.int16)
            vals = tl.reshape(tl.join(lo, hi), [TP, BLOCK]).to(
                tl.bfloat16, bitcast=True
            )
            pmi = pm.to(tl.int32)
            vm = tl.reshape(tl.join(pmi, pmi), [TP, BLOCK]) != 0
            col = pstart[:, None] + local0 + tl.arange(0, BLOCK)[None, :]
            tl.store(
                cache_ptr + req * cache_stride0 + s * cache_stride1 + col,
                vals,
                mask=vm & (req >= 0),
            )
    return cap


@triton.jit
def _sampled_head_kernel(
    base_ptr,  # local logits [ROWS * STEPS, >= nvalid] bf16, row r * STEPS + j
    base_stride,
    w1_ptr,  # markov_w1 [vocab, RANK] bf16
    w2_ptr,  # markov_w2 [vocab, RANK] bf16
    input_ids_ptr,
    anchor_ptr,  # [ROWS] step 0's previous token: input_ids[anchor[r]]
    tokens_ptr,  # draft_tokens [max_num_reqs, >= STEPS] int64
    tokens_stride,
    cache_ptr,  # draft_logits [max_num_reqs, n_spec, >= vocab] bf16
    cache_stride0,
    cache_stride1,
    idx_map_ptr,  # [ROWS, STEPS] request state index
    idx_stride,
    pos_ptr,  # [ROWS, STEPS] the sampled token's position
    pos_stride,
    temp_ptr,
    seeds_ptr,
    peer_ptr,  # [TP] int64: every rank's peer buffer (mailbox, then staging)
    shard_ptr,  # [TP, 2] int64: every rank's (first token id, token ids)
    state_ptr,  # [3] int64: epoch, CTAs done, sticky error word
    rank,
    vstart,
    nvalid,
    vocab,
    vhalf,  # staging words of one (step, lane) row
    stage_off,  # staging's offset in the peer buffer, int64 words
    max_polls,
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
    RANK: tl.constexpr,
    TP: tl.constexpr,
    T: tl.constexpr,
    SUB: tl.constexpr,
    RS: tl.constexpr,
    BLOCK: tl.constexpr,
    K_CHUNK: tl.constexpr,
    LANES: tl.constexpr,
):
    t = tl.program_id(0)
    HALF: tl.constexpr = BLOCK // 2
    epoch = tl.load(state_ptr)
    err0 = tl.load(state_ptr + 2, volatile=True)
    cap = tl.where(err0 != 0, 0, max_polls)
    lane = tl.arange(0, LANES)
    offs = tl.arange(0, BLOCK)
    pair = tl.arange(0, HALF)
    pv = tl.arange(0, TP)
    word = tl.arange(0, TP * T)
    lane_p = tl.arange(0, RS)
    peers = _peer_ptrs(peer_ptr, TP)
    mail = tl.load(peer_ptr + rank).to(tl.pointer_type(tl.int64))
    stage = mail + stage_off
    anchor = tl.load(anchor_ptr + lane, mask=lane < ROWS, other=0)
    prevs = tl.load(input_ids_ptr + anchor, mask=lane < ROWS, other=0).to(tl.int64)
    for j in range(STEPS):
        tag15 = ((epoch % 32767) * STEPS + j) % 32767 + 1
        tag32 = ((epoch * STEPS + j) & 0x7FFFFFFF) + 1
        words = tl.zeros([LANES], dtype=tl.int64)
        for r in range(ROWS):
            prev = tl.sum(tl.where(lane == r, prevs, 0))
            req = tl.load(idx_map_ptr + r * idx_stride + j).to(tl.int64)
            valid = req >= 0
            temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
            seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), j)
            pos = tl.load(pos_ptr + r * pos_stride + j) - 1
            best = epoch * 0
            for sub in range(SUB):
                local0 = (t * SUB + sub) * BLOCK
                v = local0 + offs
                vmask = v < nvalid
                gid = vstart + v
                logits = _tile_logits(
                    w1_ptr, w2_ptr, base_ptr + (r * STEPS + j) * base_stride,
                    prev, v, vmask, gid, RANK, BLOCK, K_CHUNK,
                )  # fmt: skip
                # this rank's shard of the cache, before temperature
                tl.store(
                    cache_ptr + req * cache_stride0 + j * cache_stride1 + gid,
                    logits,
                    mask=vmask & valid,
                )
                # every peer's staging copy: two bf16 a word, tagged
                bits = logits.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
                lo, hi = tl.split(tl.reshape(bits, [HALF, 2]))
                staged = (tag32 << 32) | ((hi.to(tl.int64) << 16) | lo.to(tl.int64))
                soff = stage_off + (j * LANES + r) * vhalf + (vstart + local0) // 2
                pm = (pv[:, None] != rank) & (2 * pair[None, :] < nvalid - local0)
                tl.store(
                    peers[:, None] + soff + pair[None, :],
                    tl.broadcast_to(staged[None, :], [TP, HALF]),
                    mask=pm,
                    cache_modifier=".wt",
                )
                # the tile's Gumbel-max, as fused_markov takes its block's
                lf = tl.where(vmask, logits.to(tl.float32), float("-inf"))
                value, idx = gumbel_noised_argmax(
                    lf,
                    gid,
                    vmask,
                    seed,
                    pos,
                    temp,
                    IS_DRAFTING=True,
                    USE_FP64=False,
                    APPLY_TEMPERATURE=True,
                )
                cand = (_key32(value) << 17) | (0x1FFFF - (vstart + local0 + idx))
                cand = tl.where(local0 < nvalid, cand, 0)
                best = tl.maximum(best, cand)
            words = tl.where(lane == r, best, words)
        # every lane of every rank's mailbox, so no word stays stale
        packed = (tag15.to(tl.int64) << 49) | words
        slot = ((j * TP + rank) * T + t) * LANES + lane
        tl.store(
            peers[:, None] + slot[None, :],
            tl.broadcast_to(packed[None, :], [TP, LANES]),
            cache_modifier=".wt",
        )
        # the previous step's peer logits, while the words travel
        if j > 0:
            cap = _copy_staged(
                stage, shard_ptr, cache_ptr, cache_stride0, cache_stride1,
                idx_map_ptr, idx_stride, state_ptr, cap,
                ((epoch * STEPS + j - 1) & 0x7FFFFFFF) + 1, rank, t, vhalf, j - 1,
                ROWS, TP, SUB, BLOCK, LANES,
            )  # fmt: skip
        box = mail + (j * TP * T + word[:, None]) * LANES + lane_p[None, :]
        got = tl.load(box, cache_modifier=".cv", volatile=True)
        pending = tl.sum((((got >> 49) & 0x7FFF) != tag15).to(tl.int32))
        polls = 0
        while (pending > 0) & (polls < cap):
            got = tl.load(box, cache_modifier=".cv", volatile=True)
            pending = tl.sum((((got >> 49) & 0x7FFF) != tag15).to(tl.int32))
            polls = _poll_pause(polls)
        failed = pending > 0
        if failed:
            tl.atomic_or(state_ptr + 2, 1)
            cap = cap * 0
        win = tl.max(got & 0x1FFFFFFFFFFFF, axis=0)
        ids = 0x1FFFF - (win & 0x1FFFF)
        ids = tl.where(failed | (ids >= vocab), 0, ids)
        # the polled lanes are at most LANES: spread them
        ids = tl.sum(
            tl.where(lane_p[:, None] == lane[None, :], ids[:, None], 0), axis=0
        )
        prevs = tl.where(lane < ROWS, ids, 0)
        if t == 0:
            tl.store(tokens_ptr + lane * tokens_stride + j, prevs, mask=lane < ROWS)
    cap = _copy_staged(
        stage, shard_ptr, cache_ptr, cache_stride0, cache_stride1,
        idx_map_ptr, idx_stride, state_ptr, cap,
        ((epoch * STEPS + STEPS - 1) & 0x7FFFFFFF) + 1, rank, t, vhalf, STEPS - 1,
        ROWS, TP, SUB, BLOCK, LANES,
    )  # fmt: skip
    old = tl.atomic_add(state_ptr + 1, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        tl.store(state_ptr + 1, 0)
        tl.store(state_ptr, epoch + 1)


def geometry(tp: int, cols: int) -> tuple[int, int]:
    """(CTAs a rank, tiles a CTA) for shards of `cols` token ids; `T` is a
    power of two and `tp * T <= 512`."""
    assert 2 <= tp <= MAX_PEERS and _WORDS_PER_REQUEST % tp == 0, tp
    tiles = triton.cdiv(cols, BLOCK)
    ctas = min(MAX_CTAS, _WORDS_PER_REQUEST // tp, triton.next_power_of_2(tiles))
    return ctas, triton.cdiv(tiles, ctas)


class ShardedSampledMarkovHead:
    """This rank's peer buffer (mailbox, then staging), every rank's shard and
    the epoch / done / error words. Built at the same point on every TP rank
    (the handshake is collective)."""

    def __init__(
        self,
        group,
        rank: int,
        tp: int,
        device: torch.device,
        shards: list[tuple[int, int]],  # every rank's (first token id, token ids)
        vocab: int,
        steps: int,
        max_polls: int = MAX_POLLS,
    ):
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        assert len(shards) == tp and MIN_STEPS <= steps <= MAX_STEPS
        assert all(s % 2 == 0 and n % 2 == 0 for s, n in shards), shards
        assert vocab <= MAX_VOCAB
        self.tp, self.rank, self.steps, self.vocab = tp, rank, steps, vocab
        self.vstart, self.nvalid = shards[rank]
        cols = max(n for _, n in shards)
        self.ctas, self.sub = geometry(tp, cols)
        self.max_polls = max_polls
        # the staging row of a (step, lane): the whole vocabulary, 2 ids a word
        self.vhalf = triton.cdiv(max(s + n for s, n in shards), 2)
        mail_words = steps * tp * self.ctas * LANES
        self.stage_off = mail_words
        words = mail_words + steps * LANES * self.vhalf
        self.peer = PeerBuffer(words * 8, group, rank, tp, device)
        assert self.peer.bytes is not None
        self.peer.bytes.zero_()
        self.addresses = self.peer.addresses  # device int64 [tp]
        self.shards = torch.tensor(shards, dtype=torch.int64, device=device)
        self.state = torch.zeros(3, dtype=torch.int64, device=device)
        # nobody may launch before every rank zeroed its buffer
        torch.accelerator.synchronize()
        tp_agree(True, group)

    def launch(
        self,
        local_logits: torch.Tensor,  # [rows * steps, >= nvalid] bf16
        markov_w1: torch.Tensor,
        markov_w2: torch.Tensor,
        input_ids: torch.Tensor,
        anchor_idx: torch.Tensor,
        draft_tokens: torch.Tensor,
        cache: torch.Tensor,  # [max_num_reqs, n_spec, >= vocab] bf16
        idx_map: torch.Tensor,  # [rows, steps]
        sample_pos: torch.Tensor,  # [rows, steps]
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        rows: int,
        check: bool = True,
    ) -> None:
        assert 1 <= rows <= MAX_ROWS and local_logits.shape[0] == rows * self.steps
        assert local_logits.dtype == torch.bfloat16 and local_logits.stride(1) == 1
        assert cache.dtype == torch.bfloat16 and cache.stride(2) == 1
        assert idx_map.stride(1) == 1 and sample_pos.stride(1) == 1
        _sampled_head_kernel[(self.ctas,)](
            local_logits,
            local_logits.stride(0),
            markov_w1,
            markov_w2,
            input_ids,
            anchor_idx,
            draft_tokens,
            draft_tokens.stride(0),
            cache,
            cache.stride(0),
            cache.stride(1),
            idx_map,
            idx_map.stride(0),
            sample_pos,
            sample_pos.stride(0),
            temperature,
            seeds,
            self.addresses,
            self.shards,
            self.state,
            self.rank,
            self.vstart,
            self.nvalid,
            self.vocab,
            self.vhalf,
            self.stage_off,
            self.max_polls,
            ROWS=rows,
            STEPS=self.steps,
            RANK=markov_w1.shape[1],
            TP=self.tp,
            T=self.ctas,
            SUB=self.sub,
            RS=triton.next_power_of_2(rows),
            BLOCK=BLOCK,
            K_CHUNK=K_CHUNK,
            LANES=LANES,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
        if check:
            self.check()

    def check(self) -> None:
        """Fail the step (asynchronously) once any wait of this rank ran out."""
        torch._assert_async(
            self.state[ERR] == 0,
            "DSpark sharded probabilistic Markov head: a cross-rank wait timed "
            "out (state[ERR] != 0)",
        )

    def close(self) -> None:
        self.peer.close()


# ---------------------------------------------------------------- the hook
def _why_not(spec, num_reqs: int) -> str | None:
    """Why this step takes the other paths, or None. Must agree on every TP
    rank, since the launches wait for each other."""
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
    from vllm.platforms.rocm import get_cdna_version

    if not monokernel_cdna3_or_4() or get_cdna_version() != 4:
        return "not --monokernel on gfx950"
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return "no Markov head"
    cache = spec.draft_logits
    if cache is None:
        return "greedy drafts"
    if getattr(cache, "row_mapping", None) is not None:
        return "a batch-sharded draft logits cache"
    if cache.values.dtype != torch.bfloat16:
        return f"a {cache.values.dtype} draft logits cache"
    if spec.use_fp64_gumbel:
        return "fp64 Gumbel noise"
    tp = get_tensor_model_parallel_world_size()
    if tp not in TPS:
        return f"TP {tp}"
    if spec.draft_watermarker is not None:
        return "a draft watermarker"
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head:
        return "the confidence head"
    if spec.acceptance_estimator is not None:
        return "the acceptance estimator"
    if not 1 <= num_reqs <= MAX_ROWS:
        return f"{num_reqs} requests"
    if not MIN_STEPS <= spec.num_speculative_steps <= MAX_STEPS:
        return f"{spec.num_speculative_steps} draft steps"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    if w1.shape[1] != w2.shape[1] or w1.shape[1] % K_CHUNK:
        return "Markov rank"
    if not (w1.is_contiguous() and w2.is_contiguous()):
        return "Markov weight layout"
    if head.markov_w2.quant_method.__class__.__name__ != "UnquantizedEmbeddingMethod":
        return "a quantized Markov head"
    lm_head, lp = model.lm_head, model.logits_processor
    if not isinstance(lm_head.quant_method, UnquantizedEmbeddingMethod):
        return "a quantized lm_head"
    if lm_head.tp_size != tp or lm_head.weight.dtype != torch.bfloat16:
        return "lm_head layout"
    if lp.soft_cap is not None or lp.scale != 1.0 or lp.logits_as_input:
        return "logits soft cap or scale"
    if lp.head_dtype not in (None, torch.bfloat16):
        return "a head_dtype"
    vocab = lp.org_vocab_size
    if vocab > MAX_VOCAB or cache.values.shape[-1] < vocab:
        return f"vocabulary {vocab}"
    return None


def _shards(model, tp: int, group) -> list[tuple[int, int]]:
    """Every rank's (first token id, token ids in the vocabulary)."""
    import torch.distributed as dist

    idx = model.lm_head.shard_indices
    start = idx.org_vocab_start_index
    end = min(idx.org_vocab_end_index, model.logits_processor.org_vocab_size)
    mine = (int(start), int(max(0, end - start)))
    out: list = [None] * tp
    dist.all_gather_object(out, mine, group=group)
    return [tuple(s) for s in out]


def _build(spec) -> ShardedSampledMarkovHead | None:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )
    from vllm.models.deepseek_v41.amd.mono.common.peer_memory import tp_agree

    model = spec.model
    group = get_tp_group().cpu_group
    tp = get_tensor_model_parallel_world_size()
    shards = _shards(model, tp, group)
    ok = all(s % 2 == 0 and n % 2 == 0 for s, n in shards)
    if not tp_agree(ok, group):
        logger.warning("DSpark sharded probabilistic Markov head off: odd shards")
        return None
    head = ShardedSampledMarkovHead(
        group,
        get_tensor_model_parallel_rank(),
        tp,
        spec.device,
        shards,
        model.logits_processor.org_vocab_size,
        spec.num_speculative_steps,
    )
    logger.info(
        "DSpark sharded probabilistic Markov head: %d ranks x %d CTAs x %d "
        "tiles, %d token ids a rank (from %d), %d steps",
        head.tp, head.ctas, head.sub, head.nvalid, head.vstart, head.steps,
    )  # fmt: skip
    return head


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` for probabilistic drafts with the
    sharded chain. Returns False, having done nothing, when another path must
    run."""
    why = _why_not(spec, num_reqs)
    if why is not None:
        logger.debug_once("DSpark sharded probabilistic Markov head off: %s", why)
        return False
    head = getattr(spec, "_sharded_sampled_markov", None)
    if head is None:
        if getattr(spec, "_sharded_sampled_markov_failed", False):
            return False
        if torch.cuda.is_current_stream_capturing():
            # the collective peer handshake cannot run inside graph capture
            logger.warning_once(
                "DSpark sharded probabilistic Markov head first reached inside "
                "a CUDA graph capture: this step keeps fused_markov"
            )
            return False
        head = _build(spec)
        if head is None:
            spec._sharded_sampled_markov_failed = True
            return False
        spec._sharded_sampled_markov = head
    from vllm.models.deepseek_v41.amd.mono.draft_head import sampled_rows

    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    sample_hidden = sampled_rows(spec, num_reqs, head_hidden)
    local = spec.model.compute_draft_logits_shard(sample_hidden)
    markov = spec.model.model.markov_head
    head.launch(
        local,
        markov.markov_w1.weight,
        markov.markov_w2.weight,
        spec.input_buffers.input_ids,
        spec._anchor_idx,
        spec.draft_tokens,
        spec.draft_logits.values,
        spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
        spec.sample_pos[:num_sample].view(num_reqs, n_spec),
        spec.temperature,
        spec.seeds,
        num_reqs,
    )
    return True
