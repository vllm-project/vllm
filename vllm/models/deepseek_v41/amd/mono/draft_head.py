# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's greedy Markov chain, vocab-sharded across TP ranks, in one
launch.

Each rank keeps its lm_head logit shard; per position every CTA computes
`argmax(bf16(base[v] + bf16(W1[prev] . W2[v])))` over its tile and pushes a
tagged (epoch, position) best word to every rank's peer mailbox, then polls for
all `tp * T` words. With `FOLD` (peers across PCIe) the CTAs first fold their
words into the rank's best (an atomic max in L2), the last one pushes it, and
all poll for `tp` words. All `T` CTAs must be co-resident; the poll is bounded so
the GPU cannot hang. The bias may differ from vLLM's GEMV in a last bf16 bit.

The design follows ATOM's DSpark draft head (ROCm/ATOM, MIT); this is an
independent Triton implementation and no ATOM code is used.
"""

import torch

from vllm.logger import init_logger
from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS
from vllm.models.deepseek_v41.amd.mono.common.waits import (
    WAIT_ERR_DRAFT_HEAD_POLL,
    wait_error_name,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Requests at most (the lanes of a mailbox word group).
MAX_ROWS = 32 if BLOCKS < 256 else 8
# One word a rank, not one a CTA, to the peers.
FOLD = BLOCKS < 256
# CTAs x ranks: the words a CTA polls for each request, at most (not `FOLD`).
_WORDS_PER_REQUEST = 512
# CTAs a rank at most: the tile of a CTA is its shard / CTAs ids.
MAX_CTAS = 128
# Token ids of a tile of a CTA (a CTA runs `sub` of them in turn).
TILE = 256
# Polls of a position before the launch gives up.
_MAX_POLLS = 1 << 22
NUM_WARPS = 8


MAX_PEERS = 8


@triton.jit
def push_to_peers(p0, p1, p2, p3, p4, p5, p6, p7, TP: tl.constexpr, at, value, mask):
    """Store `value` at word offsets `at` (where `mask`) of every TP rank's
    mailbox (base addresses p0 .. p7) with one write-through store."""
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
    """The best (key, inverted id) word of each request lane over a tile."""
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
    mail_ptr,  # this rank's mailbox: [STEPS, TP, T (not FOLD), RS] int64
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
    err_ptr,  # [1] int32, sticky wait timeout
    rank,
    vstart,  # the shard's first token id
    nvalid,  # the shard's token ids that are in the vocabulary
    # FOLD, a bank for even and one for odd epochs; a launch clears the other:
    best_ptr,  # [2, STEPS, LANES] int64, the rank's best words
    count_ptr,  # [2, STEPS] int32, CTAs that added theirs
    ROWS: tl.constexpr,
    STEPS: tl.constexpr,
    RANK: tl.constexpr,
    TP: tl.constexpr,
    T: tl.constexpr,
    TILE: tl.constexpr,
    SUB: tl.constexpr,
    RS: tl.constexpr,
    L: tl.constexpr,
    KC: tl.constexpr,
    MAX_POLLS: tl.constexpr,
    FOLD: tl.constexpr,
    LANES: tl.constexpr,
    ERR_CODE: tl.constexpr,
):
    t = tl.program_id(0)
    epoch = tl.load(epoch_ptr)
    lane = tl.arange(0, L)  # a request a column of the bias MFMA
    live = lane < ROWS
    lanes_v = tl.arange(0, TILE)
    kc = tl.arange(0, KC)
    # the words of one position: (src rank, CTA unless FOLD) rows x requests
    WORDS: tl.constexpr = TP if FOLD else TP * T
    word = tl.arange(0, WORDS)
    lane_p = tl.arange(0, RS)
    mail = mail_ptr.to(tl.pointer_type(tl.int64))
    anchor = tl.load(anchor_ptr + lane, mask=live, other=0)
    prev = tl.load(input_ids_ptr + anchor, mask=live, other=0).to(tl.int64)
    # One tile per CTA: W2 rows stay resident; next base logits prefetched.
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
        if RESIDENT:
            # the tile's bias of every request: W2 rows . W1[prev] rows
            e_row = w1_ptr + prev[None, :] * RANK + kc[:, None]
            acc = tl.zeros([TILE, L], dtype=tl.float32)
            acc = tl.dot(w_0, tl.load(e_row), acc)
            acc = tl.dot(w_1, tl.load(e_row + KC), acc)
            acc = tl.dot(w_2, tl.load(e_row + 2 * KC), acc)
            acc = tl.dot(w_3, tl.load(e_row + 3 * KC), acc)
            best = _tile_best(acc, base, gid, vmask)
        else:
            best = tl.zeros([L], dtype=tl.int64)
            for sub in range(SUB):
                v = (t * SUB + sub) * TILE + lanes_v
                vmask = v < nvalid
                gid = (vstart + v).to(tl.int64)
                acc = tl.zeros([TILE, L], dtype=tl.float32)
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
        if FOLD:
            # the best of the rank's CTAs; the last one pushes it to every rank
            bank = (epoch & 1) * STEPS + j
            mine = best_ptr + bank * LANES + lane
            tl.atomic_max(mine, best, mask=lane < ROWS, sem="relaxed", scope="gpu")
            before = tl.atomic_add(count_ptr + bank, 1, sem="acq_rel", scope="gpu")
            if before == T - 1:
                top = tl.load(
                    mine, mask=lane < ROWS, other=0, cache_modifier=".cv", volatile=True
                )
                # clear the other bank's words, not these: the CTA's warps each
                # load `top`, and a store of one may pass another's load
                other = (1 - (epoch & 1)) * STEPS + j
                every = tl.arange(0, LANES)
                tl.store(
                    best_ptr + other * LANES + every, tl.zeros([LANES], dtype=tl.int64)
                )
                tl.store(count_ptr + other, 0)
                packed = (tag.to(tl.int64) << 33) | tl.where(live, top, 0)
                slot = (j * TP + rank) * RS + lane
                push_to_peers(
                    p0, p1, p2, p3, p4, p5, p6, p7, TP, slot, packed, lane < RS
                )  # fmt: skip
        else:
            packed = (tag.to(tl.int64) << 33) | best
            # push it to every rank, one tagged word a request
            slot = ((j * TP + rank) * T + t) * RS + lane
            push_to_peers(
                p0, p1, p2, p3, p4, p5, p6, p7, TP, slot, packed, lane < RS
            )  # fmt: skip
        at = mail + (j * WORDS + word[:, None]) * RS + lane_p[None, :]
        if FOLD:
            # From an integer address: Triton makes a load at small offsets of an
            # argument a buffer load, which drops `volatile`, and LLVM then
            # removes the poll below.
            at = (
                mail_ptr.to(tl.int64)
                + ((j * WORDS + word[:, None]) * RS + lane_p[None, :]).to(tl.int64) * 8
            ).to(tl.pointer_type(tl.int64))
        if RESIDENT and j + 1 < STEPS:
            base = tl.load(
                base_ptr + (lane[None, :] * STEPS + j + 1) * base_stride + v[:, None],
                mask=bmask,
                other=0.0,
            )
        # poll this rank's mailbox for every word
        got = tl.load(at, cache_modifier=".cv", volatile=True)
        pending = tl.sum(((got >> 33) != tag).to(tl.int32))
        polls = 0
        while (pending > 0) & (polls < MAX_POLLS):
            got = tl.load(at, cache_modifier=".cv", volatile=True)
            pending = tl.sum(((got >> 33) != tag).to(tl.int32))
            polls += 1
        if FOLD:
            # fewer words than threads: every warp polls a copy of them, and
            # `pending` counts one, so the others' may be older
            got = tl.load(at, cache_modifier=".cv", volatile=True)
        missing = tl.sum(((got >> 33) != tag).to(tl.int32), axis=0)
        pending = tl.sum(missing)
        if pending > 0:
            tl.store(err_ptr, ERR_CODE)
        payload = got & ((1 << 33) - 1)
        win = tl.max(payload, axis=0)
        # the polled lanes are fewer than the MFMA's columns: spread them
        win = tl.sum(
            tl.where(lane_p[:, None] == lane[None, :], win[:, None], 0), axis=0
        )
        bad = (
            tl.sum(
                tl.where(lane_p[:, None] == lane[None, :], missing[:, None], 0), axis=0
            )
            > 0
        )
        # token 0 is a real token: the caller's assert on the error word fails
        # the step before a timed-out draft is used
        prev = tl.where(live & ~bad, 0x1FFFF - (win & 0x1FFFF), 0)
        if t == 0:
            tl.store(tokens_ptr + lane * tokens_stride + j, prev, mask=live)
    old = tl.atomic_add(done_ptr, 1, sem="acq_rel", scope="gpu")
    if old == T - 1:
        tl.store(done_ptr, 0)
        tl.store(epoch_ptr, epoch + 1)


def geometry(tp: int, nvalid: int) -> tuple[int, int]:
    """(CTAs per rank, tiles per CTA) for a shard of `nvalid` token ids;
    `tp * CTAs` is a power of two unless `FOLD`."""
    assert tp >= 2 and _WORDS_PER_REQUEST % tp == 0, tp
    if FOLD:
        ctas = min(MAX_CTAS, triton.cdiv(nvalid, TILE))
    else:
        ctas = min(MAX_CTAS, _WORDS_PER_REQUEST // tp)
    return ctas, triton.cdiv(nvalid, ctas * TILE)


class ShardedMarkovHead:
    """This rank's mailbox, the peers' addresses and the epoch/done words. Built
    at the same point on every TP rank (the handshake is collective)."""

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
        words = steps * tp * self.lanes * (1 if FOLD else self.ctas)
        self.peer = PeerBuffer(words * 8, group, rank, tp, device)
        assert self.peer.bytes is not None
        self.mail = self.peer.bytes.view(torch.int64)
        # the kernel's p0 .. p7
        self.addresses = (self.peer.addresses.tolist() + [0] * MAX_PEERS)[:MAX_PEERS]
        self.mail.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int32, device=device)
        self.done = torch.zeros(1, dtype=torch.int32, device=device)
        self.best = torch.zeros(2, steps, self.lanes, dtype=torch.int64, device=device)
        self.count = torch.zeros(2, steps, dtype=torch.int32, device=device)
        self.error = torch.zeros(1, dtype=torch.int32, device=device)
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
            self.rank,
            self.vocab_start,
            self.nvalid,
            self.best,
            self.count,
            ROWS=rows,
            STEPS=self.steps,
            RANK=rank_r,
            TP=self.tp,
            T=self.ctas,
            TILE=self.tile,
            SUB=self.sub,
            RS=triton.next_power_of_2(rows),
            L=max(16, triton.next_power_of_2(rows)),
            KC=64,
            MAX_POLLS=_MAX_POLLS,
            FOLD=FOLD,
            LANES=self.lanes,
            ERR_CODE=WAIT_ERR_DRAFT_HEAD_POLL,
            num_warps=NUM_WARPS,
            num_stages=1,
        )
        torch._assert_async(
            self.error[0] == 0,
            "DSpark sharded Markov head: "
            f"{wait_error_name(WAIT_ERR_DRAFT_HEAD_POLL)} timed out "
            f"(error code {WAIT_ERR_DRAFT_HEAD_POLL})",
        )

    def close(self) -> None:
        self.peer.close()


# ------------------------------------------------------------ the confidences
@triton.jit
def _confidence_kernel(
    hidden_ptr,  # [rows * steps, H] bf16, before the head's norm
    hidden_stride,
    w1_ptr,  # [V, RANK] bf16, the Markov embedding
    weight_ptr,  # [H + RANK] fp32
    input_ids_ptr,
    anchor_ptr,
    tokens_ptr,  # the drafts `_markov_head_kernel` wrote
    tokens_stride,
    out_ptr,  # [rows, steps] fp32
    out_stride,
    STEPS: tl.constexpr,
    H: tl.constexpr,
    RANK: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    req, step = row // STEPS, row % STEPS
    if step == 0:
        prev = tl.load(input_ids_ptr + tl.load(anchor_ptr + req)).to(tl.int64)
    else:
        prev = tl.load(tokens_ptr + req * tokens_stride + step - 1).to(tl.int64)
    acc = tl.zeros([B], tl.float32)
    cols = tl.arange(0, B)
    for k in tl.static_range(0, H, B):
        x = tl.load(hidden_ptr + row * hidden_stride + k + cols).to(tl.float32)
        acc += x * tl.load(weight_ptr + k + cols)
    for k in tl.static_range(0, RANK, B):
        x = tl.load(w1_ptr + prev * RANK + k + cols).to(tl.float32)
        acc += x * tl.load(weight_ptr + H + k + cols)
    logit = tl.sum(acc, axis=0)
    tl.store(out_ptr + req * out_stride + step, 1.0 / (1.0 + tl.math.exp(-logit)))


CONF_BLOCK = 256


def _confidence_ok(model) -> bool:
    """Whether `confidences` computes this draft's confidence head."""
    head = model.confidence_head
    w = head.proj.weight
    rank = model.markov_head.markov_w1.weight.shape[1]
    return (
        head.with_markov
        and head.proj.bias is None
        and w.dtype == torch.float32
        and w.is_contiguous()
        and w.shape[0] == 1
        and w.shape[1] % CONF_BLOCK == 0
        and rank % CONF_BLOCK == 0
    )


def confidences(
    model,
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    anchor_idx: torch.Tensor,
    draft_tokens: torch.Tensor,
    out: torch.Tensor,
    rows: int,
) -> None:
    """`sigmoid(confidence_head(hidden, W1[previous token]))` of every draft of
    `rows` requests, into `out[:rows]`."""
    w1, weight = model.markov_head.markov_w1.weight, model.confidence_head.proj.weight
    steps, rank = draft_tokens.shape[1], w1.shape[1]
    assert hidden.shape == (rows * steps, weight.shape[1] - rank)
    _confidence_kernel[(rows * steps,)](
        hidden,
        hidden.stride(0),
        w1,
        weight,
        input_ids,
        anchor_idx,
        draft_tokens,
        draft_tokens.stride(0),
        out,
        out.stride(0),
        STEPS=steps,
        H=hidden.shape[1],
        RANK=rank,
        B=CONF_BLOCK,
        num_warps=4,
    )


# ---------------------------------------------------------------- the hook
def _why_not(spec, num_reqs: int) -> str | None:
    """Why this step takes vLLM's own sampling, or None. Must agree on every TP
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
    if spec.draft_logits is not None:
        # The rejection sampler needs full-vocabulary draft logits.
        return "probabilistic drafts"
    tp = get_tensor_model_parallel_world_size()
    if tp not in (2, 4, 8):
        return f"TP {tp}"
    if spec.draft_watermarker is not None:
        return "a draft watermarker"
    if spec._d2t_scatter_index is not None:
        return "a reduced draft vocabulary"
    if spec.use_confidence_head and (BLOCKS >= 256 or not _confidence_ok(model.model)):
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
    """`head_hidden[spec.sample_indices[:rows]]`, as a slice where the sampled
    rows are consecutive."""
    n_spec = spec.num_speculative_steps
    anchor = getattr(spec, "sample_from_anchor", None)
    if anchor and spec.num_query_per_req == n_spec:
        return head_hidden[: num_reqs * n_spec]
    if anchor is not None and not anchor and num_reqs == 1:
        return head_hidden[1 : 1 + n_spec]
    return head_hidden[spec.sample_indices[: num_reqs * n_spec]]


def sample_sequential(spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
    """`DSparkSpeculator._sample_sequential` for greedy drafts with the sharded
    chain. Returns False, having done nothing, when vLLM's sampling must run."""
    why = _why_not(spec, num_reqs)
    if why is not None:
        logger.debug_once("DSpark sharded Markov head off for a step: %s", why)
        return False
    head = getattr(spec, "_sharded_markov", None)
    if head is None:
        if torch.cuda.is_current_stream_capturing():
            # the collective peer handshake cannot run inside graph capture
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
    if spec.use_confidence_head:
        confidences(
            spec.model.model,
            sample_hidden,
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            spec.draft_tokens,
            spec.draft_token_confidence_probs,
            num_reqs,
        )
    return True
