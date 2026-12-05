# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's greedy Markov chain, vocab-sharded across the TP ranks, in
one launch.

vLLM's greedy draft all-gathers the draft head's base logits of the block's
positions over the whole vocabulary and then, position by position, adds the
Markov bias of the previous token and takes the argmax: about 9 kernels a
position, each over the whole 129280-token vocabulary on every rank (`markov_w2`
alone is 66 MB). Here every rank keeps its own vocab shard of the lm_head
logits (no all-gather) and one persistent launch of `T` CTAs a rank runs the
chain, each CTA owning a tile of the shard's ids::

    x_j = argmax_v ( bf16( base_j[v] + bf16( W1[x_{j-1}] . W2[v] ) ) )

(`x_{-1}`: the request's anchor token; the lowest id among equal maxima, NaN
counted as -inf, as `greedy_argmax`). A position is one round: a CTA computes
the bias of its tile for every request (one bf16 MFMA GEMM, fp32 accumulation,
rounded to bf16 as vLLM's bias GEMV output) and its best (value, id); it pushes
the best to every rank's mailbox as one tagged 8-byte word (the launch's epoch
and the position as the tag, the bf16 value as an order-preserving 16-bit key,
the id as 17 bits: the larger word is the better candidate, ties to the lower
id); every CTA of every rank polls the `tp * T` words of each request in its own
mailbox and reduces them to the same id, the next position's previous token. A
word of an earlier launch never carries the current tag, so nothing is cleared.
The epoch (a device word) moves on in the last CTA to finish, so a CUDA graph
replays it unchanged, and every rank, running the same launches, agrees on the
tags. A rank cannot write the next launch's words before its peers read this
launch's: every position needs a word from every rank.

All `T` CTAs must be resident at once (they wait for each other): `T <= the
CUs`, one CTA a CU is enough. The poll is bounded: a launch that never gets its
words (a rank that did not launch) sets `ShardedMarkovHead.error` and returns
garbage ids, so the GPU cannot hang forever.

Numerics: the base logits are the lm_head shard's GEMM output, the same bits as
the slice of vLLM's all-gathered logits. The bias is a sum of 256 exact bf16
products in fp32 rounded to bf16, as vLLM's bias GEMV, in another summation
order, so a bias can differ in its last bf16 bit and two candidates within that
rounding can be ordered differently (as in `ops/fused_markov.py`). The draft
only proposes: the target verifies every token.

The design follows ATOM's DSpark draft head (ROCm/ATOM
`atom/models/deepseek_v41/mono/kernels/draft_head.py`, MIT); this is an
independent Triton implementation, and no ATOM code is used.
"""

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

try:
    from triton.language.extra.hip import memrealtime
except ImportError:  # no HIP Triton: the stamps are a debugging aid only
    memrealtime = None

logger = init_logger(__name__)

# Requests at most (the lanes of a mailbox word group).
MAX_ROWS = 8
# CTAs x ranks: the words a CTA polls for each request, at most.
_WORDS_PER_REQUEST = 512
# CTAs a rank at most: the tile of a CTA is its shard / CTAs ids.
MAX_CTAS = 128
# Token ids of a tile of a CTA (a CTA runs `sub` of them in turn).
TILE = 256
# Polls of a position before the launch gives up (about a second).
_MAX_POLLS = 1 << 22
NUM_WARPS = 8


MAX_PEERS = 8


@triton.jit
def push_to_peers(p0, p1, p2, p3, p4, p5, p6, p7, TP: tl.constexpr, at, value, mask):
    """Store the 1-D `value` at word offsets `at` (where `mask`) of each of the
    TP ranks' mailboxes (base addresses p0 .. p7, kernel arguments: a loaded
    address is a dependent memory load) with one store instruction: a
    write-through store to another GPU is waited for before the next
    instruction, so a store a peer in turn costs TP acknowledgements."""
    peer = tl.arange(0, TP)
    base = tl.zeros([TP], dtype=tl.int64) + p0
    if TP > 1:
        base = tl.where(peer == 1, p1, base)
    if TP > 2:
        base = tl.where(peer == 2, p2, base)
    if TP > 3:
        base = tl.where(peer == 3, p3, base)
    if TP > 4:
        base = tl.where(peer == 4, p4, base)
    if TP > 5:
        base = tl.where(peer == 5, p5, base)
    if TP > 6:
        base = tl.where(peer == 6, p6, base)
    if TP > 7:
        base = tl.where(peer == 7, p7, base)
    ptrs = base.to(tl.pointer_type(tl.int64))[:, None] + at[None, :]
    tl.store(
        ptrs,
        tl.broadcast_to(value[None, :], ptrs.shape),
        mask=tl.broadcast_to(mask[None, :], ptrs.shape),
        cache_modifier=".wt",
    )


@triton.jit
def _order_key(value):
    """The 16-bit order key of a bf16 value held in fp32: larger value, larger
    key; -0 counted as +0; NaN as -inf."""
    value = tl.where(value != value, float("-inf"), value)
    bits = value.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    bits = tl.where(bits == 0x8000, 0, bits)
    return tl.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)


@triton.jit
def _tile_best(acc, base, gid, vmask):
    """The best (key, inverted id) word of each request lane over a tile:
    `acc` the fp32 bias sums [TILE, 16], `base` the bf16 base logits."""
    bias = acc.to(tl.bfloat16).to(tl.float32)
    # vLLM adds the two bf16 tensors: fp32 sum, one rounding to bf16
    logits = (base.to(tl.float32) + bias).to(tl.bfloat16).to(tl.float32)
    cand = (_order_key(logits).to(tl.int64) << 17) | (0x1FFFF - gid[:, None])
    return tl.max(tl.where(vmask[:, None], cand, 0), axis=0)


@triton.jit
def _markov_head_kernel(
    base_ptr,  # local logits [ROWS * STEPS, >= nvalid] bf16, row r * STEPS + j
    base_stride,
    w1_ptr,  # markov_w1 [vocab, RANK] bf16
    w2_ptr,  # markov_w2 [vocab, RANK] bf16
    input_ids_ptr,
    anchor_ptr,  # [ROWS] step 0's previous token: input_ids[anchor[r]]
    tokens_ptr,  # draft_tokens [max_num_reqs, STEPS] (int64)
    tokens_stride,
    mail_ptr,  # this rank's mailbox: [STEPS, TP, T, RS] int64
    p0,  # every rank's mailbox address (p0 .. p7: the first TP)
    p1,
    p2,
    p3,
    p4,
    p5,
    p6,
    p7,
    epoch_ptr,  # [1] int32, moved on by the last CTA
    done_ptr,  # [1] int32, CTAs finished
    err_ptr,  # [1] int32, set by a CTA whose poll timed out
    stamp_ptr,  # [CTAS, STEPS, 4] int64 clock stamps (STAMPS only)
    rank,
    vstart,  # the shard's first token id
    nvalid,  # the shard's token ids that are in the vocabulary
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
    RANK: tl.constexpr,
    TP: tl.constexpr,
    T: tl.constexpr,
    TILE: tl.constexpr,
    SUB: tl.constexpr,
    RS: tl.constexpr,
    KC: tl.constexpr,
    MAX_POLLS: tl.constexpr,
    STAMPS: tl.constexpr,
):
    t = tl.program_id(0)
    epoch = tl.load(epoch_ptr)
    lane = tl.arange(0, 16)  # a request a column of the bias MFMA
    live = lane < ROWS
    lanes_v = tl.arange(0, TILE)
    kc = tl.arange(0, KC)
    # the words of one position: (src rank, CTA) rows x the request lanes
    word = tl.arange(0, TP * T)
    lane_p = tl.arange(0, RS)  # the polled request lanes
    mail = mail_ptr.to(tl.pointer_type(tl.int64))
    anchor = tl.load(anchor_ptr + lane, mask=live, other=0)
    prev = tl.load(input_ids_ptr + anchor, mask=live, other=0).to(tl.int64)
    # One tile a CTA (SUB == 1, rank 256): its W2 rows are loaded once, and
    # the next position's base logits while this position waits for its peers.
    RESIDENT: tl.constexpr = SUB == 1 and RANK == 4 * KC
    if RESIDENT:
        v = t * TILE + lanes_v
        vmask = v < nvalid
        gid = (vstart + v).to(tl.int64)
        wrow = w2_ptr + gid[:, None] * RANK + kc[None, :]
        w_0 = tl.load(wrow, mask=vmask[:, None], other=0.0)
        w_1 = tl.load(wrow + KC, mask=vmask[:, None], other=0.0)
        w_2 = tl.load(wrow + 2 * KC, mask=vmask[:, None], other=0.0)
        w_3 = tl.load(wrow + 3 * KC, mask=vmask[:, None], other=0.0)
        bmask = vmask[:, None] & live[None, :]
        base = tl.load(
            base_ptr + lane[None, :] * STEPS * base_stride + v[:, None],
            mask=bmask,
            other=0.0,
        )
    for j in tl.static_range(STEPS):
        tag = ((epoch * STEPS + j) & 0x1FFFFFFF) + 1
        if STAMPS:
            tl.store(stamp_ptr + (t * STEPS + j) * 4, memrealtime())
        if RESIDENT:
            # the tile's bias of every request: W2 rows . W1[prev] rows
            e_row = w1_ptr + prev[None, :] * RANK + kc[:, None]
            acc = tl.zeros([TILE, 16], dtype=tl.float32)
            acc = tl.dot(w_0, tl.load(e_row), acc)
            acc = tl.dot(w_1, tl.load(e_row + KC), acc)
            acc = tl.dot(w_2, tl.load(e_row + 2 * KC), acc)
            acc = tl.dot(w_3, tl.load(e_row + 3 * KC), acc)
            best = _tile_best(acc, base, gid, vmask)
        else:
            best = tl.zeros([16], dtype=tl.int64)
            for sub in range(SUB):
                v = (t * SUB + sub) * TILE + lanes_v
                vmask = v < nvalid
                gid = (vstart + v).to(tl.int64)
                acc = tl.zeros([TILE, 16], dtype=tl.float32)
                for k0 in tl.static_range(0, RANK, KC):
                    k = k0 + kc
                    w = tl.load(
                        w2_ptr + gid[:, None] * RANK + k[None, :],
                        mask=vmask[:, None],
                        other=0.0,
                    )
                    e = tl.load(w1_ptr + prev[None, :] * RANK + k[:, None])
                    acc = tl.dot(w, e, acc)
                base_j = tl.load(
                    base_ptr + (lane[None, :] * STEPS + j) * base_stride + v[:, None],
                    mask=vmask[:, None] & live[None, :],
                    other=0.0,
                )
                best = tl.maximum(best, _tile_best(acc, base_j, gid, vmask))
        if STAMPS:
            tl.store(
                stamp_ptr + (t * STEPS + j) * 4 + 1,
                memrealtime() + tl.sum(best & 0),
            )
        packed = (tag.to(tl.int64) << 33) | best
        # push it to every rank, one tagged word a request
        slot = ((j * TP + rank) * T + t) * RS + lane
        push_to_peers(
            p0, p1, p2, p3, p4, p5, p6, p7, TP, slot, packed, lane < RS
        )  # fmt: skip
        at = mail + (j * TP * T + word[:, None]) * RS + lane_p[None, :]
        if STAMPS:
            tl.store(stamp_ptr + (t * STEPS + j) * 4 + 2, memrealtime())
        if RESIDENT and j + 1 < STEPS:
            base = tl.load(
                base_ptr + (lane[None, :] * STEPS + j + 1) * base_stride + v[:, None],
                mask=bmask,
                other=0.0,
            )
        # poll this rank's mailbox for every rank's (and CTA's) word
        got = tl.load(at, cache_modifier=".cv", volatile=True)
        pending = tl.sum(((got >> 33) != tag).to(tl.int32))
        polls = 0
        while (pending > 0) & (polls < MAX_POLLS):
            got = tl.load(at, cache_modifier=".cv", volatile=True)
            pending = tl.sum(((got >> 33) != tag).to(tl.int32))
            polls += 1
        if STAMPS:
            tl.store(stamp_ptr + (t * STEPS + j) * 4 + 3, memrealtime() + polls * 0)
        if pending > 0:
            tl.store(err_ptr, 1)
        payload = got & ((1 << 33) - 1)
        win = tl.max(payload, axis=0)
        # the polled lanes are fewer than the MFMA's columns: spread them
        win = tl.sum(
            tl.where(lane_p[:, None] == lane[None, :], win[:, None], 0), axis=0
        )
        prev = tl.where(live, 0x1FFFF - (win & 0x1FFFF), 0)
        if t == 0:
            tl.store(tokens_ptr + lane * tokens_stride + j, prev, mask=live)
    old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        tl.store(done_ptr, 0)
        tl.store(epoch_ptr, epoch + 1)


def geometry(tp: int, nvalid: int) -> tuple[int, int]:
    """(CTAs a rank, tiles a CTA) for a shard of `nvalid` token ids: every CTA
    of every rank is polled by every CTA, so `tp * CTAs` words a request is a
    power of two (a Triton arange) and CTAs stay one a CU."""
    assert tp >= 2 and _WORDS_PER_REQUEST % tp == 0, tp
    ctas = min(MAX_CTAS, _WORDS_PER_REQUEST // tp)
    return ctas, triton.cdiv(nvalid, ctas * TILE)


class ShardedMarkovHead:
    """The launch's state: this rank's mailbox and the peers' addresses, the
    epoch and done words. One per draft model and process; built at the same
    point on every TP rank (the peer-memory handshake is collective)."""

    def __init__(
        self,
        group,
        rank: int,
        tp: int,
        device: torch.device,
        vocab_start: int,
        nvalid: int,
        steps: int,
    ):
        from vllm.models.deepseek_v41.amd.mono.common.peer_memory import (
            PeerBuffer,
            tp_agree,
        )

        self.tp, self.rank, self.steps = tp, rank, steps
        self.vocab_start, self.nvalid = vocab_start, nvalid
        self.ctas, self.sub = geometry(tp, nvalid)
        self.tile = TILE
        self.lanes = MAX_ROWS  # request lanes of a mailbox word group
        words = steps * tp * self.ctas * self.lanes
        self.peer = PeerBuffer(words * 8, group, rank, tp, device)
        self.mail = self.peer.bytes.view(torch.int64)
        # the kernel's p0 .. p7
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        self.mail.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.done = torch.zeros(1, dtype=torch.int32, device=device)
        self.error = torch.zeros(1, dtype=torch.int32, device=device)
        # VLLM_DSV41_MONO_HEAD_STAMPS=1: the clock at the phases of every CTA's
        # positions (100 MHz s_memrealtime; a rank's own clock), for tuning
        self.stamps_on = os.environ.get("VLLM_DSV41_MONO_HEAD_STAMPS", "0") == "1"
        self.stamps = torch.zeros(
            self.ctas * steps * 4 if self.stamps_on else 1,
            dtype=torch.int64,
            device=device,
        )
        # nobody may launch before every rank zeroed its mailbox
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
        rows: int,
    ) -> None:
        assert 1 <= rows <= MAX_ROWS and local_logits.shape[0] == rows * self.steps
        assert local_logits.dtype == torch.bfloat16 and local_logits.stride(1) == 1
        rank_r = markov_w1.shape[1]
        _markov_head_kernel[(self.ctas,)](
            local_logits,
            local_logits.stride(0),
            markov_w1,
            markov_w2,
            input_ids,
            anchor_idx,
            draft_tokens,
            draft_tokens.stride(0),
            self.mail,
            *self.addresses,
            self.epoch,
            self.done,
            self.error,
            self.stamps,
            self.rank,
            self.vocab_start,
            self.nvalid,
            ROWS=rows,
            STEPS=self.steps,
            RANK=rank_r,
            TP=self.tp,
            T=self.ctas,
            TILE=self.tile,
            SUB=self.sub,
            RS=triton.next_power_of_2(rows),
            KC=64,
            MAX_POLLS=_MAX_POLLS,
            STAMPS=self.stamps_on,
            num_warps=NUM_WARPS,
            num_stages=1,
        )

    def close(self) -> None:
        self.peer.close()


# ---------------------------------------------------------------- the hook
# Off with VLLM_DSV41_MONO_SHARDED_MARKOV=0 (an A/B switch, not a tuning knob).
_ENV_SWITCH = "VLLM_DSV41_MONO_SHARDED_MARKOV"


def _why_not(spec, num_reqs: int) -> str | None:
    """Why this speculator's step takes vLLM's own sampling, or None when the
    sharded chain computes the same. Reads only what every TP rank holds alike
    (the launches wait for each other's words)."""
    import os

    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )
    from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
    from vllm.platforms.rocm import get_cdna_version

    if os.environ.get(_ENV_SWITCH, "1") == "0":
        return f"{_ENV_SWITCH}=0"
    if not monokernel_cdna3_or_4() or get_cdna_version() != 4:
        return "not --monokernel on gfx950"
    model = spec.model
    head = getattr(getattr(model, "model", None), "markov_head", None)
    if head is None:
        return "no Markov head"
    if spec.draft_logits is not None:
        # The rejection sampler reads the draft's full-vocabulary logits: the
        # probabilistic path keeps ops/fused_markov.py (module docstring).
        return "probabilistic drafts"
    tp = get_tensor_model_parallel_world_size()
    if tp not in (2, 4, 8):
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
    if spec.num_speculative_steps > 8:
        return f"{spec.num_speculative_steps} draft steps"
    w1, w2 = head.markov_w1.weight, head.markov_w2.weight
    if w1.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return "Markov weights not bf16"
    if w1.shape[1] != w2.shape[1] or w1.shape[1] % 64:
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
    return None


def _build(spec) -> ShardedMarkovHead:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        get_tp_group,
    )

    model = spec.model
    idx = model.lm_head.shard_indices
    start = idx.org_vocab_start_index
    end = min(idx.org_vocab_end_index, model.logits_processor.org_vocab_size)
    head = ShardedMarkovHead(
        get_tp_group().cpu_group,
        get_tensor_model_parallel_rank(),
        get_tensor_model_parallel_world_size(),
        spec.device,
        start,
        end - start,
        spec.num_speculative_steps,
    )
    logger.info(
        "DSpark sharded Markov head: %d ranks x %d CTAs, %d token ids a rank "
        "(from %d), %d steps",
        head.tp, head.ctas, head.nvalid, start, head.steps,
    )  # fmt: skip
    return head


def sampled_rows(spec, num_reqs: int, head_hidden: torch.Tensor) -> torch.Tensor:
    """`head_hidden[spec.sample_indices[:rows]]` without the gather where the
    sampled rows are consecutive (`_prepare_dflash_inputs_kernel`): in the
    anchor-first layout every query row of a request is sampled, so they are the
    first `rows`; in the fill-in layout one request's are the block's last
    n_spec."""
    n_spec = spec.num_speculative_steps
    anchor = getattr(spec, "sample_from_anchor", None)
    if anchor and spec.num_query_per_req == n_spec:
        return head_hidden[: num_reqs * n_spec]
    if anchor is not None and not anchor and num_reqs == 1:
        return head_hidden[1 : 1 + n_spec]
    return head_hidden[spec.sample_indices[: num_reqs * n_spec]]


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` for greedy drafts with the
    sharded chain. Returns False, having done nothing, when this step takes
    vLLM's own sampling."""
    why = _why_not(spec, num_reqs)
    if why is not None:
        logger.debug_once("DSpark sharded Markov head off for a step: %s", why)
        return False
    head = getattr(spec, "_sharded_markov", None)
    if head is None:
        if torch.cuda.is_current_stream_capturing():
            # the peer handshake is collective and eager: vLLM's warm-up
            # before the capture builds it
            logger.warning_once(
                "DSpark sharded Markov head first reached inside a CUDA graph "
                "capture: this step keeps vLLM's sampling"
            )
            return False
        head = spec._sharded_markov = _build(spec)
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
        num_reqs,
    )
    if _CHECK and not torch.cuda.is_current_stream_capturing():
        _check(spec, num_reqs, head_hidden, sample_hidden)
    return True


# Eager debugging: VLLM_DSV41_MONO_SHARDED_MARKOV_CHECK=1 compares every step with
# vLLM's greedy chain on the all-gathered logits (a collective: every rank runs it).
_CHECK = os.environ.get("VLLM_DSV41_MONO_SHARDED_MARKOV_CHECK", "0") == "1"
_checked = [0, 0, 0]  # steps, positions, positions that differ


def _check(
    spec, num_reqs: int, head_hidden: torch.Tensor, sample_hidden: torch.Tensor
) -> None:
    from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax

    n_spec = spec.num_speculative_steps
    gathered = head_hidden[spec.sample_indices[: num_reqs * n_spec]]
    assert torch.equal(gathered, sample_hidden), "the sampled rows are not consecutive"
    base = spec.model.compute_draft_logits(sample_hidden).view(num_reqs, n_spec, -1)
    got = spec.draft_tokens[:num_reqs].clone()
    prev = spec.input_buffers.input_ids[spec._anchor_idx[:num_reqs]].long()
    for j in range(n_spec):
        bias = spec.model.markov_bias(spec.model.markov_embed(prev))
        want = greedy_argmax(base[:, j] + bias)
        _checked[1] += num_reqs
        _checked[2] += int((want != got[:, j]).sum())
        prev = got[:, j]  # teacher forcing: one flipped near-tie stays one
    _checked[0] += 1
    if _checked[0] % 50 == 1:
        logger.info(
            "DSpark sharded Markov head check: %d of %d positions differ (%d steps)",
            _checked[2], _checked[1], _checked[0],
        )  # fmt: skip
