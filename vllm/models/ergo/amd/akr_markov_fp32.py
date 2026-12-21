# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route `ergo_draft_markov_sharded` for an FP32 draft head: the DSpark Markov
steps on this rank's vocabulary shard, in Triton.

Each rank keeps its shard of the base draft logits (no gather) and of
`markov_w2` (a row view of the replicated weight), adds the bias, stores the
biased logits into a local cache shard and takes the Gumbel-max of each block,
with the noise keyed by the global token id as the stock loop does. A combine
kernel reduces the rank's blocks to one 64-bit word (order-preserving score |
tag | complement of the token id), puts it into every rank's mailbox (an
amd-kernels `Rank8Comm` block, mapped on every peer) and polls its own mailbox
for the other ranks' words; the maximum word is the step's token on every rank.
After the last step the shards are all-gathered once into the replicated
draft-logits cache, so every verify sampler reads it unchanged. Under
batch-sharded sampling the shards live in another Rank8Comm block, and each
rank instead loads every rank's columns of the requests it verifies into its
rows of the batch-sharded cache (`_pull_kernel`). With the replicated cache, up
to CHAIN_ROWS requests take all the steps in one launch (`_chain_kernel`), in
place of a round and a combine kernel per step.

A combine that waits too long for a peer rank sets a health word in host memory;
the model state checks it every step and raises (fail-stop).
"""

import math
import os
from types import SimpleNamespace

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.distributed.parallel_state import get_tp_group
from vllm.models.ergo.amd.akr_spec import (
    markov_static_reason,
    serves_speculator,
    sharded_reason,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

BLOCK = 1024
# A mailbox word holds the token id in 18 bits: vocabularies up to 2**18.
# Mailbox polls before a combine gives up on a peer rank and sets the health word.
POLL_LIMIT = tl.constexpr(1 << 26)
TAG_MOD = tl.constexpr((1 << 14) - 1)
CHAIN_BV = 128  # vocabulary columns of a chain program
CHAIN_ROWS = tl.constexpr(4)  # most rows (requests) a chain launch takes
MIN_DOT = tl.constexpr(16)
PULL_PROGRAMS = 16  # programs of a pull per source rank
PULL_BLOCK = 4096
# a peer maps a shard block in 2 MiB granules, so the block is a whole number of them
SHARD_GRANULE = 2 << 20


@triton.jit
def _round_kernel(
    base_ptr,
    base_stride,
    bias_ptr,
    bias_stride,
    cache_ptr,
    cache_stride,
    pv_ptr,
    pi_ptr,
    p_stride,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    epoch_ptr,
    step,
    vocab_start,
    vocab_local,
    BLOCK_SIZE: tl.constexpr,
    USE_FP64: tl.constexpr,
    BUMP_EPOCH: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1)
    blk = b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = blk < vocab_local
    logits = tl.load(base_ptr + r * base_stride + blk, mask=mask, other=float("-inf"))
    bias = tl.load(bias_ptr + r * bias_stride + blk, mask=mask, other=0.0)
    logits = logits + bias
    tl.store(cache_ptr + r * cache_stride + blk, logits, mask=mask)
    logits = logits.to(tl.float32)

    req = tl.load(idx_map_ptr + r * idx_stride + step).to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = tl.load(seeds_ptr + req, mask=valid, other=0)
    seed = spec_step_seed(seed, step)
    # sample_pos is the predicted token's position P; a draw is keyed by P - 1.
    pos = tl.load(pos_ptr + r * pos_stride + step) - 1
    value, idx = gumbel_noised_argmax(
        logits,
        vocab_start + blk,
        mask,
        seed,
        pos,
        temp,
        IS_DRAFTING=True,
        USE_FP64=USE_FP64,
        APPLY_TEMPERATURE=True,
    )
    tl.store(pv_ptr + r * p_stride + b, value)
    tl.store(pi_ptr + r * p_stride + b, vocab_start + b * BLOCK_SIZE + idx)
    if BUMP_EPOCH:
        # One epoch per row: a row's mailbox slots are written once per epoch of
        # that row, so a slot never holds a word of the current tag from an
        # earlier use of the row, however long the row was idle.
        tl.atomic_add(epoch_ptr + r, 1, sem="relaxed", mask=b == 0)


@triton.jit
def _combine_kernel(
    pv_ptr,
    pi_ptr,
    p_stride,
    num_blocks,
    epoch_ptr,
    peers_ptr,
    health_ptr,
    rank,
    max_rows,
    out_ptr,
    out_stride,
    w1_ptr,
    w1_stride,
    emb_ptr,
    emb_stride,
    step,
    NSPEC: tl.constexpr,
    WORLD: tl.constexpr,
    NB_P2: tl.constexpr,
    RANK_DIM: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    nb = tl.arange(0, NB_P2)
    m = nb < num_blocks
    v = tl.load(pv_ptr + r * p_stride + nb, mask=m, other=float("-inf"))
    ids = tl.load(pi_ptr + r * p_stride + nb, mask=m, other=0)
    epoch = tl.load(epoch_ptr + r)
    tag = (1 + (epoch * NSPEC + step) % TAG_MOD).to(tl.int64)
    best = tl.max(tl.where(m, _word(v, ids, tag), -(1 << 63)), axis=0)

    jj = tl.arange(0, WORLD)
    slot = (step * max_rows + r) * WORLD
    peer = tl.load(peers_ptr + jj).to(tl.pointer_type(tl.int64))
    tl.atomic_xchg(
        peer + slot + rank,
        best + tl.zeros([WORLD], dtype=tl.int64),
        sem="relaxed",
        scope="sys",
    )
    mb = tl.load(peers_ptr + rank).to(tl.pointer_type(tl.int64)) + slot + jj
    got, _ = _wait_tags(mb, tag, jj >= 0, health_ptr, step, tl.program_id(0) * 0)
    win = tl.max(got, axis=0)
    tok = (0x3FFFF - (win & 0x3FFFF)).to(tl.int64)
    tl.store(out_ptr + r * out_stride + step, tok)
    kk = tl.arange(0, RANK_DIM)
    e = tl.load(w1_ptr + tok * w1_stride + kk)
    tl.store(emb_ptr + r * emb_stride + kk, e)


@triton.jit
def _word(value, ids, tag):
    """The mailbox word of a score: in the fold and the exchange, as in the stock
    combine, a NaN score wins (canonical +NaN orders above every value) and -0.0
    ties with 0.0."""
    value = tl.where(value != value, float("nan"), value + 0.0)
    bits = value.to(tl.int32, bitcast=True)
    order = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF).to(tl.int64)
    return (order << 32) | (tag << 18) | (0x3FFFF - ids.to(tl.int64))


@triton.jit
def _wait_tags(ptr, tag, mask, health_ptr, step, polls):
    """Polls the tagged words under mask until all carry their tag (relaxed
    system-scope reads stay in the loop). `polls` counts the polls of the launch:
    the wait that takes it to POLL_LIMIT sets the health word, and later waits
    return at once. Returns (words, polls). The exit depends only on the polled
    words (an atomic's result is the same in every wave) and the poll count, so
    the waves of a program leave together; a per-wave input (a clock) would let
    them meet different barriers."""
    zero = mask.to(tl.int64) * 0
    got = tl.atomic_add(ptr, zero, mask=mask, sem="relaxed", scope="sys")
    start = polls
    while (tl.min(((((got >> 18) & 0x3FFF) == tag) | ~mask).to(tl.int32)) == 0) & (
        polls < POLL_LIMIT
    ):
        got = tl.atomic_add(ptr, zero, mask=mask, sem="relaxed", scope="sys")
        polls += 1
    # Keep the first step that timed out. The word is in host memory, so read it
    # only then.
    if (polls >= POLL_LIMIT) & (start < POLL_LIMIT):  # noqa: SIM102
        if tl.load(health_ptr) == 0:
            tl.store(health_ptr, step + 1)
    return tl.where(mask, got, -(1 << 63)), polls


@triton.jit
def _chain_kernel(
    base_ptr,
    base_stride_r,
    base_stride_s,
    cache_ptr,
    cache_stride_r,
    cache_stride_s,
    w2_ptr,
    w2_stride,
    w1_ptr,
    w1_stride,
    prev_ptr,
    prev_stride,
    idx_map_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    temp_ptr,
    seeds_ptr,
    epoch_ptr,
    peers_ptr,
    part_offset,
    health_ptr,
    out_ptr,
    out_stride,
    rank,
    max_rows,
    vocab_start,
    NROWS: tl.constexpr,
    NSPEC: tl.constexpr,
    WORLD: tl.constexpr,
    NPROG: tl.constexpr,
    BV: tl.constexpr,
    RANK_DIM: tl.constexpr,
):
    """All the Markov steps of the rows in one launch of NPROG resident programs.

    Program p owns columns [p BV, (p + 1) BV) of the shard and keeps their
    `markov_w2` rows across the steps. A step takes all rows together: the bias
    from the previous tokens' `markov_w1` rows, the biased logits into the cache
    shard, and per row the Gumbel-max of the columns as a tagged word in the
    program's slot. Program r < NROWS folds the NPROG slots of row r into the
    rank's word and puts it into every rank's mailbox (as `_combine_kernel`);
    every program waits for the WORLD words of every row, whose maximum is the
    row's token."""
    p = tl.program_id(0)
    v = p * BV + tl.arange(0, BV)
    kk = tl.arange(0, RANK_DIM)
    w2 = tl.load(w2_ptr + v[:, None] * w2_stride + kk[None, :])
    # MIN_DOT rows: the smallest tile of the matrix instructions
    rr = tl.arange(0, MIN_DOT)
    rm = rr < NROWS
    epoch = tl.load(epoch_ptr + rr, mask=rm, other=0) + 1
    prev = tl.load(prev_ptr + rr * prev_stride, mask=rm, other=0).to(tl.int64)
    req = tl.load(idx_map_ptr + rr * idx_stride, mask=rm, other=-1).to(tl.int64)
    temps = tl.load(temp_ptr + req, mask=req >= 0, other=0.0).to(tl.float32)
    seeds = tl.load(seeds_ptr + req, mask=req >= 0, other=0)
    jj = tl.arange(0, WORLD)
    pp = tl.arange(0, NPROG)
    own = tl.load(peers_ptr + rank).to(tl.pointer_type(tl.int64))
    peer = tl.load(peers_ptr + jj).to(tl.pointer_type(tl.int64))
    polls = p * 0
    for i in range(NSPEC):
        tags = (1 + (epoch * NSPEC + i) % TAG_MOD).to(tl.int64)
        poss = tl.load(pos_ptr + rr * pos_stride + i, mask=rm, other=0) - 1
        base = tl.load(
            base_ptr + (rr * base_stride_r)[:, None] + i * base_stride_s + v[None, :],
            mask=rm[:, None],
            other=0.0,
        )
        e = tl.load(
            w1_ptr + (prev * w1_stride)[:, None] + kk[None, :],
            mask=rm[:, None],
            other=0.0,
        )
        logits = base + tl.dot(e, tl.trans(w2), out_dtype=tl.float32)
        tl.store(
            cache_ptr
            + (rr * cache_stride_r)[:, None]
            + i * cache_stride_s
            + v[None, :],
            logits,
            mask=rm[:, None],
        )
        words = tl.zeros([MIN_DOT], tl.int64)
        for r in tl.static_range(NROWS):
            here = rr == r
            value, idx = gumbel_noised_argmax(
                tl.sum(tl.where(here[:, None], logits, 0.0), axis=0),
                vocab_start + v,
                v >= 0,
                spec_step_seed(tl.sum(tl.where(here, seeds, 0)), i),
                tl.sum(tl.where(here, poss, 0)),
                tl.sum(tl.where(here, temps, 0.0)),
                IS_DRAFTING=True,
                USE_FP64=False,
                APPLY_TEMPERATURE=True,
            )
            word = _word(
                value, vocab_start + p * BV + idx, tl.sum(tl.where(here, tags, 0))
            )
            words = tl.where(here, word, words)
        tl.atomic_xchg(
            own + part_offset + (i * CHAIN_ROWS + rr) * NPROG + p,
            words,
            mask=rm,
            sem="relaxed",
            scope="sys",
        )
        if p < NROWS:
            slots = own + part_offset + (i * CHAIN_ROWS + p) * NPROG + pp
            tag = tl.sum(tl.where(rr == p, tags, 0))
            parts, polls = _wait_tags(slots, tag, pp >= 0, health_ptr, i, polls)
            # consumed: a later epoch of the row can carry the same tag
            tl.atomic_xchg(slots, parts * 0, sem="relaxed", scope="sys")
            tl.atomic_xchg(
                peer + (i * max_rows + p) * WORLD + rank,
                tl.max(parts, axis=0) + tl.zeros([WORLD], tl.int64),
                sem="relaxed",
                scope="sys",
            )
        got, polls = _wait_tags(
            own + (i * max_rows + rr[:, None]) * WORLD + jj[None, :],
            tags[:, None],
            rm[:, None] & (jj >= 0)[None, :],
            health_ptr,
            i,
            polls,
        )
        win = tl.max(got, axis=1)
        prev = tl.where(rm, (0x3FFFF - (win & 0x3FFFF)).to(tl.int64), prev)
        if p == 0:
            tl.store(out_ptr + rr * out_stride + i, prev, mask=rm)
    if p == 0:
        tl.store(epoch_ptr + rr, epoch, mask=rm)


@triton.jit
def _cache_copy_kernel(
    src_ptr,
    src_stride,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    row_mapping_ptr,
    idx_map_ptr,
    idx_stride,
    vocab,
    NSPEC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    rs = tl.program_id(0).to(tl.int64)
    r = rs // NSPEC
    s = rs % NSPEC
    req = tl.load(idx_map_ptr + r * idx_stride + s).to(tl.int64)
    row = draft_logits_row(req, row_mapping_ptr)
    if row < 0:
        return
    blk = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = blk < vocab
    x = tl.load(src_ptr + rs * src_stride + blk, mask=mask)
    tl.store(cache_ptr + row * cache_stride_0 + s * cache_stride_1 + blk, x, mask=mask)


@triton.jit(do_not_specialize=["num_reqs"])
def _pull_kernel(
    shards_ptr,
    cache_ptr,
    cache_stride_0,
    cache_stride_1,
    row_mapping_ptr,
    idx_map_ptr,
    idx_stride,
    num_reqs,
    rank,
    NSPEC: tl.constexpr,
    WORLD: tl.constexpr,
    SHARD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Rank s's columns of the batch positions this rank verifies (rank,
    rank + WORLD, ...: `shard_owner`), from s's shard [rows, NSPEC, SHARD]
    into this rank's cache rows."""
    s = (rank + tl.program_id(1)) % WORLD
    src = tl.load(shards_ptr + s).to(tl.pointer_type(tl.float32))
    blk = tl.arange(0, BLOCK_SIZE)
    for t in range(
        tl.program_id(0), tl.cdiv(num_reqs, WORLD) * NSPEC, tl.num_programs(0)
    ):
        i = t % NSPEC
        p = t // NSPEC * WORLD + rank
        if p < num_reqs:
            req = tl.load(idx_map_ptr + p * idx_stride + i).to(tl.int64)
            row = draft_logits_row(req, row_mapping_ptr)
            if row >= 0:
                x = src + (p.to(tl.int64) * NSPEC + i) * SHARD
                y = cache_ptr + row * cache_stride_0 + i * cache_stride_1 + s * SHARD
                for b in tl.static_range(0, SHARD, BLOCK_SIZE):
                    # 16-byte loads: a shard's base is aligned
                    tl.store(y + b + blk, tl.load(tl.multiple_of(x + b + blk, 16)))


class Fp32ShardedMarkov:
    """The Markov steps of a DSpark speculator with an FP32 draft-logits cache,
    on this rank's vocabulary shard (TP8)."""

    # It writes a batch-sharded cache through its row_mapping (a flag that
    # DSparkSpeculator reads, unlike the speculator method of the same name).
    supports_batch_sharded_draft_logits = True

    def __init__(
        self,
        model,
        num_steps: int,
        max_rows: int,
        vocab_shard: int,
        eplb: bool = False,
        batch_sharded: bool = False,
    ) -> None:
        from amd_kernels.common.rank8_comm import Rank8Comm

        tp = get_tp_group()
        self.model = model
        self.serves: bool | None = None
        self.world = tp.world_size
        self.rank = tp.rank_in_group
        head = model.model.markov_head
        self.w1 = head.markov_w1.weight.data
        device = self.w1.device
        self.vocab = model.logits_processor.org_vocab_size
        self.vocab_local = vocab_shard
        self.vocab_start = self.rank * vocab_shard
        self.nspec = num_steps
        self.max_rows = max_rows
        w2 = head.markov_w2.weight.data
        # this rank's rows of the replicated markov_w2 (a view: no copy)
        self.w2_shard = w2[self.vocab_start : self.vocab_start + vocab_shard]
        self.rank_dim = self.w1.shape[1]
        shape = (max_rows, num_steps, vocab_shard)
        self.shards = None
        if batch_sharded:
            assert vocab_shard % PULL_BLOCK == 0  # the pull copies whole blocks
            # The verifiers load a batch-sharded cache's rows from the shards
            # (`_pull_kernel`). In uncached memory, a kernel's stores have
            # reached memory when it ends.
            nbytes = -(-4 * math.prod(shape) // SHARD_GRANULE) * SHARD_GRANULE
            shard = Rank8Comm(self.rank, tp.cpu_group, device, nbytes, 1)
            self.shards = torch.tensor(shard.bases, dtype=torch.int64, device=device)
            cai = dict(shape=shape, typestr="<f4", data=(shard.block, False), version=3)
            self.cache_local = torch.as_tensor(
                SimpleNamespace(__cuda_array_interface__=cai), device=device
            )
        else:
            self.cache_local = torch.empty(shape, dtype=torch.float32, device=device)
        self.num_blocks = triton.cdiv(vocab_shard, BLOCK)
        self.pv = torch.empty(
            self.max_rows, self.num_blocks, dtype=torch.float32, device=device
        )
        self.pi = torch.empty(
            self.max_rows, self.num_blocks, dtype=torch.int64, device=device
        )
        self.embed = torch.empty(
            self.max_rows, self.rank_dim, dtype=self.w1.dtype, device=device
        )
        self.epoch = torch.zeros(self.max_rows, dtype=torch.int64, device=device)
        # One launch for all steps (_chain_kernel) of up to CHAIN_ROWS rows. Its
        # programs wait on each other, so all of them must be resident at once,
        # each on a CU of its own. A kernel of another stream that ends by itself
        # only delays that. One that waits on a peer rank, as EPLB's transfers
        # do, can keep it from ever happening: with EPLB, a CU mask or too few
        # CUs the per-step kernels serve. A launch that stalls all the same runs
        # out of polls, and the health word stops the server. Its slots follow
        # the mailboxes in the uncached Rank8Comm block: the polls cross the
        # XCDs' L2 caches.
        programs = vocab_shard // CHAIN_BV
        cus = torch.cuda.get_device_properties(device).multi_processor_count
        masked = any(os.environ.get(k) for k in ("HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"))
        fits = vocab_shard % CHAIN_BV == 0 and programs & (programs - 1) == 0
        resident = fits and programs <= cus and not masked and not eplb
        self.chain_programs = programs if resident else 0
        self.part_offset = self.nspec * self.max_rows * self.world
        parts = self.nspec * CHAIN_ROWS.value * self.chain_programs
        self.comm = Rank8Comm(
            self.rank, tp.cpu_group, device, (self.part_offset + parts) * 8, 1
        )
        self.peers = torch.tensor(self.comm.bases, dtype=torch.int64, device=device)
        # In host memory: a launch writes it only when a wait times out.
        self.health = torch.zeros(1, dtype=torch.int32).pin_memory()

    def warm_up(self) -> None:
        """Compile every kernel variant on every rank, then wait for all ranks,
        so that no combine waits on a peer's compilation (a collective). The
        stand-ins have the dtypes and strides of the speculator's buffers."""
        n = self.nspec
        dev = self.epoch.device
        i64, f32 = torch.int64, torch.float32
        row_mappings: list[torch.Tensor | None] = [None]
        if self.shards is not None:  # a batch-sharded cache
            row_mappings.append(torch.full((1,), -1, dtype=torch.int32, device=dev))
        # the chain at every row count it takes, then the per-step kernels
        for rows in range(1, min(CHAIN_ROWS.value + 1, self.max_rows) + 1):
            bias = torch.empty(rows, self.vocab_local, dtype=f32, device=dev)
            for row_mapping in row_mappings:
                self._steps(
                    rows,
                    torch.empty(rows, n, self.vocab_local, dtype=f32, device=dev),
                    lambda i, bias=bias: bias,
                    torch.zeros(rows, n, dtype=torch.int32, device=dev)[:, 0],
                    torch.full((rows, n), -1, dtype=i64, device=dev),
                    torch.zeros(rows, n, dtype=i64, device=dev),
                    torch.ones(rows, dtype=f32, device=dev),
                    torch.zeros(rows, dtype=i64, device=dev),
                    torch.zeros(rows, n, dtype=i64, device=dev),
                    torch.empty(rows, n, self.vocab, dtype=f32, device=dev),
                    row_mapping,
                    warm=True,
                )
        torch.distributed.barrier(group=get_tp_group().cpu_group)

    def poll_health(self) -> None:
        """Raise if a wait of the Markov steps has timed out (a host read)."""
        step = int(self.health[0])
        if step:
            raise RuntimeError(
                "amd_kernels ergo_draft_markov_sharded: rank "
                f"{self.rank} timed out at draft step {step - 1} (a peer rank, "
                "or a one-launch chain without every program resident)"
            )

    def __call__(self, spec, num_reqs: int, head_hidden: torch.Tensor) -> bool:
        """The draft model's `sample_sequential`: False, having done nothing,
        for a speculator the chain cannot serve."""
        model = self.model
        if not serves_speculator(
            self,
            "ergo_draft_markov_sharded",
            lambda: (
                markov_static_reason(spec, model, torch.float32, sharded_cache=True)
                or sharded_reason(spec, model)
            ),
        ):
            return False
        n_spec = self.nspec
        num_sample = num_reqs * n_spec
        # Sampled from the anchor: every query position is a step, in order.
        base = model.compute_draft_logits_local(head_hidden[:num_sample])
        base = base.view(num_reqs, n_spec, -1)
        idx_map = spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
        sample_pos = spec.sample_pos[:num_sample].view(num_reqs, n_spec)
        prev = spec.input_buffers.input_ids[:num_sample:n_spec]
        embed = self.embed[:num_reqs]

        def bias(i: int) -> torch.Tensor:
            if i == 0:
                torch.index_select(self.w1, 0, prev, out=embed)
            # as the stock loop's bias (`LogitsProcessor`, FP32 head)
            return torch.mm(embed, self.w2_shard.t(), out_dtype=torch.float32)

        self._steps(
            num_reqs,
            base,
            bias,
            prev,
            idx_map,
            sample_pos,
            spec.temperature,
            spec.seeds,
            spec.draft_tokens,
            spec.draft_logits.values,
            spec.draft_logits.row_mapping,
            warm=False,
        )
        return True

    def _steps(
        self,
        num_reqs,
        base,
        bias_fn,
        prev,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        out,
        cache_values,
        row_mapping,
        warm,
    ) -> None:
        """Launch (or with `warm`, only compile) the chain's kernels."""

        def launch(kernel, grid, *args, **kwargs):
            if warm:
                kernel.warmup(*args, grid=grid, **kwargs)
            else:
                kernel[grid](*args, **kwargs)

        n_spec = self.nspec
        num_sample = num_reqs * n_spec
        cache = self.cache_local
        chain = (
            self.chain_programs and num_reqs <= CHAIN_ROWS.value and row_mapping is None
        )
        if chain:
            launch(
                _chain_kernel,
                (self.chain_programs,),
                base,
                base.stride(0),
                base.stride(1),
                cache,
                cache.stride(0),
                cache.stride(1),
                self.w2_shard,
                self.w2_shard.stride(0),
                self.w1,
                self.w1.stride(0),
                prev,
                prev.stride(0),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                temperature,
                seeds,
                self.epoch,
                self.peers,
                self.part_offset,
                self.health,
                out,
                out.stride(0),
                self.rank,
                self.max_rows,
                self.vocab_start,
                NROWS=num_reqs,
                NSPEC=n_spec,
                WORLD=self.world,
                NPROG=self.chain_programs,
                BV=CHAIN_BV,
                RANK_DIM=self.rank_dim,
                num_warps=8,
            )
        for i in range(0 if chain else n_spec):
            bias = bias_fn(i)
            base_i = base[:, i]
            launch(
                _round_kernel,
                (num_reqs, self.num_blocks),
                base_i,
                base_i.stride(0),
                bias,
                bias.stride(0),
                cache[:, i],
                cache.stride(0),
                self.pv,
                self.pi,
                self.pv.stride(0),
                idx_map,
                idx_map.stride(0),
                sample_pos,
                sample_pos.stride(0),
                temperature,
                seeds,
                self.epoch,
                i,
                self.vocab_start,
                self.vocab_local,
                BLOCK_SIZE=BLOCK,
                USE_FP64=False,
                BUMP_EPOCH=i == 0,
            )
            launch(
                _combine_kernel,
                (num_reqs,),
                self.pv,
                self.pi,
                self.pv.stride(0),
                self.num_blocks,
                self.epoch,
                self.peers,
                self.health,
                self.rank,
                self.max_rows,
                out,
                out.stride(0),
                self.w1,
                self.w1.stride(0),
                self.embed,
                self.embed.stride(0),
                i,
                NSPEC=n_spec,
                WORLD=self.world,
                NB_P2=triton.next_power_of_2(self.num_blocks),
                RANK_DIM=self.rank_dim,
            )
        # The draft distribution the verify sampler reads: every rank's biased
        # logits, in the replicated cache, or of the requests this rank verifies
        # in the batch-sharded one.
        if row_mapping is not None:
            # Every rank's last round kernel ended before its last combine put
            # the words this one waited for, so the shards are complete. The next
            # call's rounds must follow a collective, which orders them after
            # every rank's pull.
            launch(
                _pull_kernel,
                (PULL_PROGRAMS, self.world),
                self.shards,
                cache_values,
                cache_values.stride(0),
                cache_values.stride(1),
                row_mapping,
                idx_map,
                idx_map.stride(0),
                num_reqs,
                self.rank,
                NSPEC=n_spec,
                WORLD=self.world,
                SHARD=self.vocab_local,
                BLOCK_SIZE=PULL_BLOCK,
            )
            return
        local = cache[:num_reqs].view(num_sample, self.vocab_local)
        if warm:
            full = local.new_empty(num_sample, self.vocab)
        else:
            full = tensor_model_parallel_all_gather(local, dim=-1)
        launch(
            _cache_copy_kernel,
            (num_sample, triton.cdiv(self.vocab, 8192)),
            full,
            full.stride(0),
            cache_values,
            cache_values.stride(0),
            cache_values.stride(1),
            row_mapping,
            idx_map,
            idx_map.stride(0),
            self.vocab,
            NSPEC=n_spec,
            BLOCK_SIZE=8192,
        )
