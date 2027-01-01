# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_REJOIN_POLL=1``: the C1 prep rejoin without a stream wait on main.

Before each FULL C1 target replay, main waited for the prep stream (an event
recorded on the prep stream, then a barrier packet on main). The prep is
finished ~25 us before main gets there, yet the satisfied wait still costs
main ~1.2 us (~3.5 us traced) between the drafter graph and the verify-ID
combine. Here the prep stream ends with a one-wave publish of a generation
(eight uncached copies) and the combine + embedding launch
(``_combine_verify_ids_embed_poll``) carries the join:

* program 0 polls the generation with device-scope acquire, then runs the
  stock combine (which reads the prepared ``seq_lens``);
* the table-commit programs poll before reading the staged block table;
* the embedding programs never read prep outputs: their ``seq_lens`` is
  ``num_computed_tokens + 8``, the exact value ``prepare_pos_seq_lens`` stored
  for this C1 step (query_start_loc is [0, 8] and the slot is 0 on this path);
  program 0 counts any disagreement in ``errors`` (expected 0).

The launch completes only after program 0 saw the generation, so the target
replay that follows on main starts after the whole prep. Default off."""

import os

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.specialized_decode.levers.verify_ids import (
    _combine_verify_ids,
)
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

COPIES = 8
PITCH = 16  # int32 words between copies (64 B)
_LIMIT = 1 << 20
_EVERY = 16384


def _due(n: int) -> bool:
    """Sample at 1024, 2048, 4096, 8192, then every _EVERY: short runs log too."""
    return n % _EVERY == 0 or (n >= 1024 and n & (n - 1) == 0)


def enabled() -> bool:
    return os.getenv("K31_REJOIN_POLL", "0") == "1"


@triton.jit
def _at(base, offset):
    """An explicit int32 address: flat global atomics (the AMD backend has no
    buffer atomic exchange for vector addptr), as query_handoff._words."""
    address = base.to(tl.int64) + 4 * offset
    return address.to(tl.pointer_type(tl.int32))


@triton.jit(do_not_specialize=["generation"])
def _publish(flag, generation, COPIES: tl.constexpr, PITCH: tl.constexpr):
    lane = tl.arange(0, COPIES)
    tl.atomic_xchg(
        _at(flag, lane * PITCH), generation + lane * 0, sem="release", scope="gpu"
    )


@triton.jit
def _sleep():
    tl.inline_asm_elementwise(
        "s_sleep 1", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _wait(flag, copy, generation, errors, LIMIT: tl.constexpr):
    """Device-scope acquire of this program's copy of the generation."""
    word = _at(flag, copy)
    seen = tl.atomic_add(word, 0, sem="acquire", scope="gpu")
    spins = 0
    while (seen != generation) & (spins < LIMIT):
        _sleep()
        seen = tl.atomic_add(word, 0, sem="acquire", scope="gpu")
        spins += 1
    if seen != generation:
        # The publish is queued before this launch on a stream that never
        # waits for main here: only a broken invariant ends up here.
        tl.atomic_add(_at(errors, 1), 1, sem="relaxed")


@triton.jit(debug=True, do_not_specialize=["generation"])
def _combine_verify_ids_embed_poll(
    ids,
    last,
    drafts,
    lens,
    prefill,
    indices,
    samples,
    src,
    dst,
    size,
    ncommit,
    table,
    hidden,
    epoch,
    projection,
    panel,
    receipts,
    flag,
    generation,
    computed,
    errors,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    COMMIT: tl.constexpr,
    NWORDS: tl.constexpr,
    COPIES: tl.constexpr,
    PITCH: tl.constexpr,
    LIMIT: tl.constexpr,
):
    """verify_ids._combine_verify_ids_embed with the prep join inside."""
    pid = tl.program_id(0)
    if pid == 0:
        _wait(flag, 0, generation, errors, LIMIT)
        _combine_verify_ids(ids, last, drafts, lens, prefill, indices, samples)
        if tl.load(lens) != tl.load(computed) + 8:
            tl.atomic_add(_at(errors, 0), 1, sem="relaxed")
    elif pid <= ncommit:
        if COMMIT:
            _wait(flag, (pid % COPIES) * PITCH, generation, errors, LIMIT)
            off = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
            inside = off < size
            words = tl.load(src + off, mask=inside, other=0)
            tl.store(dst + off, words, mask=inside)
    else:
        e = pid - 1 - ncommit
        if e == 0:
            tl.store(epoch, (tl.load(epoch).to(tl.int64) + 1).to(tl.int32))
        row = e // (7168 // BLOCK)
        # _combine_verify_ids for this row only; seq_lens == computed + 8.
        seq_len = tl.load(computed) + 8
        prefix = tl.load(prefill)
        if row == 0:
            update = seq_len - 8 >= prefix
            proposed = tl.load(last).to(tl.int32)
        else:
            update = seq_len > prefix
            proposed = tl.load(drafts + row - 1).to(tl.int32)
        token = tl.where(update, proposed, tl.load(ids + row))
        # embedding._embed_begin's body as program e.
        valid = (token >= 0) & (token < N)
        tl.device_assert(valid, "Kimi C1 embedding index outside vocabulary")
        token = tl.where(valid, token, 0)
        lane = tl.arange(0, BLOCK)
        if receipts is not None:
            tl.static_assert(NWORDS % BLOCK == 0 and NWORDS <= 8 * 7168)
            if e < NWORDS // BLOCK:
                tl.store(receipts + e * BLOCK + lane, 0)
        col = e % (7168 // BLOCK) * BLOCK + lane
        vector = tl.load(table + token * 7168 + col)
        tl.store(hidden + e * BLOCK + lane, vector)
        if projection is not None:
            projected = tl.load(
                projection + token * 6288 + col, mask=col < 6288, other=0
            )
            tl.store(panel + row * 6288 + col, projected, mask=col < 6288)


class Flag:
    """The prep stream's published generation (uncached), with an error
    counter: [0] the seq_lens identity, [1] a poll that gave up."""

    def __init__(self, device: torch.device):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime import ucmem

        raw = ucmem.zeros(4096, device)
        self.flag = raw[: COPIES * PITCH * 4].view(torch.int32)
        self.errors = raw[2048:2056].view(torch.int32)
        self.generation = 0
        # Diagnostics: a non-blocking copy every _EVERY publishes, read at the next.
        self.host = torch.zeros(2, dtype=torch.int32, pin_memory=True)
        self.published = 0
        _publish.warmup(self.flag, 17, COPIES=COPIES, PITCH=PITCH, grid=(1,))

    def next(self) -> int:
        self.generation = self.generation % 0x7FFFFFF0 + 1
        return self.generation

    def publish(self, generation: int) -> None:
        _publish[(1,)](self.flag, generation, COPIES=COPIES, PITCH=PITCH, num_warps=1)
        self.published += 1
        if _due(self.published):
            # The previous sample completed long ago (same stream order).
            logger.info(
                "K31_REJOIN_POLL: %d joins, seq_lens mismatches %d, poll give-ups %d"
                " (previous sample)",
                self.published, int(self.host[0]), int(self.host[1]),
            )  # fmt: skip
            self.host.copy_(self.errors[:2], non_blocking=True)


_flags: dict = {}


def flag_for(device: torch.device) -> Flag | None:
    if not enabled():
        return None
    f = _flags.get(device)
    if f is None:
        f = _flags[device] = Flag(device)
        logger.info("K31_REJOIN_POLL: C1 prep rejoin polled in the combine launch")
    return f


def launch(poll, ids, last, drafts, lens, prefix, indices, samples, src, dst,
           size, ncommit, eager, computed, block, commit) -> None:  # fmt: skip
    f, generation = poll
    _combine_verify_ids_embed_poll[(1 + ncommit + eager.grid,)](
        ids, last, drafts, lens, prefix, indices, samples, src, dst, size, ncommit,
        eager.table, eager.dst, eager.epoch, eager.projection, eager.out,
        eager.receipts, f.flag, generation, computed, f.errors,
        N=eager.table.shape[0], BLOCK=block, COMMIT=commit,
        NWORDS=eager.nwords, COPIES=COPIES, PITCH=PITCH, LIMIT=_LIMIT, num_warps=1,
    )  # fmt: skip
