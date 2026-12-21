# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba "align" prefill chunk splitting (`_mamba_block_aligned_split`).

Invariant: slot `p` holds the state after exactly `(p + 1) * block_size` tokens.
State is written at chunk ends, so a chunk ending mid-block leaves its slot at
the wrong offset, and a later chunk crossing that boundary publishes it anyway.
Requests resuming from it then restore a truncated state (#43559).
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
    get_mamba_extra_tail_checkpoint_position,
    get_mamba_prefill_snapshot_col,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.request import Request

from .utils import create_requests

pytestmark = pytest.mark.cpu_test

# Mirrors the deployment where the poisoning was observed (Qwen3.6-27B): mamba
# block 1600, MTP with 3 draft tokens, prompts shorter than 2 mamba blocks.
ATTN_BLOCK_SIZE = 16
MAMBA_BLOCK_SIZE = 1600
NUM_SPEC = 3
PROMPT_LEN = 2002
MAMBA_GROUP_ID = 1


@pytest.mark.parametrize(
    (
        "query_start",
        "query_end",
        "checkpoint_position",
        "hash_size",
        "block_size",
        "alignment",
        "expected",
    ),
    [
        (0, 100, 88, 8, 64, 16, False),
        (0, 100, 96, 8, 64, 16, True),
        (0, 100, 96, 8, 64, None, False),
        (8, 100, 96, 8, 64, 16, False),
        (15360, 16896, 16768, 128, 1536, 16, False),
        (15360, 16960, 16896, 128, 1536, 16, True),
        (15360, 16960, 16768, 128, 1536, 16, True),
        (16064, 18433, 18432, 128, 1536, 16, False),
    ],
)
def test_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_size: int,
    block_size: int,
    alignment: int | None,
    expected: bool,
) -> None:
    assert (
        is_mamba_prefill_checkpoint_valid(
            query_start=query_start,
            query_end=query_end,
            checkpoint_position=checkpoint_position,
            hash_block_size=hash_size,
            mamba_block_size=block_size,
            checkpoint_alignment=alignment,
        )
        is expected
    )


def _make_hybrid_kv_cache_manager(
    num_prefill_checkpoint_blocks: int = 0,
    num_hash_lookahead_tokens: int = 0,
    retention_interval: int | None = None,
) -> KVCacheManager:
    config = KVCacheConfig(
        prefix_cache_retention_interval=retention_interval,
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["full_layer"],
                FullAttentionSpec(
                    block_size=ATTN_BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            KVCacheGroupSpec(
                ["mamba_layer"],
                MambaSpec(
                    block_size=MAMBA_BLOCK_SIZE,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode="align",
                    num_speculative_blocks=NUM_SPEC,
                    num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
                    prefill_checkpoint_alignment=(
                        16 if num_prefill_checkpoint_blocks > 0 else None
                    ),
                ),
            ),
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=262144,
        scheduler_block_size=MAMBA_BLOCK_SIZE,
        hash_block_size=ATTN_BLOCK_SIZE,
        enable_caching=True,
        use_eagle=not num_hash_lookahead_tokens,
        num_prefill_lookahead=num_hash_lookahead_tokens,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def _split(
    request: Request,
    num_new_tokens: int,
    use_eagle: bool = True,
    use_eagle_block_drop: bool | None = None,
    partial_hit: bool = False,
    num_prefill_checkpoint_blocks: int = 0,
    max_num_scheduled_tokens: int = 16384,
    num_hash_lookahead_tokens: int = 0,
    extra_tail_tokens: int = 0,
    extra_tail_min_span: int = 0,
    snapshot: bool = False,
    cache_block_size: int | None = None,
) -> int:
    """Call the real `Scheduler._mamba_block_aligned_split` on a stub self."""
    if use_eagle_block_drop is None:
        use_eagle_block_drop = use_eagle
    extra = (
        {"mamba_extra_tail_checkpoint_tokens": extra_tail_tokens}
        if extra_tail_tokens
        else {}
    )
    stub = SimpleNamespace(
        **extra,
        block_size=MAMBA_BLOCK_SIZE,
        mamba_block_size=MAMBA_BLOCK_SIZE,
        # EngineCore sets cache_config.block_size to the smallest group block,
        # which a smaller (e.g. slot-packed draft) group drags below the Mamba
        # block; the split must not read it.
        cache_config=SimpleNamespace(
            block_size=cache_block_size or MAMBA_BLOCK_SIZE,
            mamba_extra_tail_checkpoint_min_span=extra_tail_min_span,
        ),
        use_eagle_block_drop=use_eagle_block_drop,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        max_num_scheduled_tokens=max_num_scheduled_tokens,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        # `prefix_match_unit` finer than the block size (#46384).
        mamba_partial_cache_hit=partial_hit,
        mamba_shared_prefix_checkpoint=False,
        hash_block_size=ATTN_BLOCK_SIZE,
        mamba_has_prefill_checkpoint_blocks=(num_prefill_checkpoint_blocks > 0),
        mamba_prefill_checkpoint_alignment=(
            16 if num_prefill_checkpoint_blocks > 0 else None
        ),
        mamba_internal_snapshot=snapshot,
    )
    return Scheduler._mamba_block_aligned_split(stub, request, num_new_tokens)


@pytest.mark.parametrize(
    ("prompt_len", "num_new_tokens", "use_eagle", "expected"),
    [
        (2002, 2002, False, 2002),
        (3602, 2000, False, MAMBA_BLOCK_SIZE),
        (3602, 3602, True, 3602),
        (2002, 2002, True, 2002),
        (3602, 512, True, 0),
        (3602, 1700, True, MAMBA_BLOCK_SIZE),
    ],
)
def test_internal_checkpoint_split(
    prompt_len: int, num_new_tokens: int, use_eagle: bool, expected: int
) -> None:
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    assert (
        _split(
            request,
            num_new_tokens,
            use_eagle=use_eagle,
            num_prefill_checkpoint_blocks=1,
        )
        == expected
    )


def test_partial_checkpoint_resume_stops_at_mamba_block_boundary() -> None:
    prompt_len = 3602
    resume_at = 1984
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = resume_at

    # Without an internal checkpoint export, the forward must stop at the
    # physical Mamba boundary so it does not publish a stale running state.
    assert (
        _split(
            request,
            prompt_len - resume_at,
            use_eagle=False,
            partial_hit=True,
        )
        == MAMBA_BLOCK_SIZE - resume_at % MAMBA_BLOCK_SIZE
    )

    # A hash-aligned resume inside a physical Mamba block exports the prompt
    # checkpoint into the column it resumes from, so the final chunk runs in
    # one step.
    assert (
        _split(
            request,
            prompt_len - resume_at,
            use_eagle=False,
            partial_hit=True,
            num_prefill_checkpoint_blocks=1,
        )
        == prompt_len - resume_at
    )


def test_disabling_eagle_block_drop_keeps_the_trailing_cache_boundary() -> None:
    (request,) = create_requests(1, num_tokens=3602, block_size=ATTN_BLOCK_SIZE)

    with_drop = _split(request, request.num_tokens, use_eagle_block_drop=True)
    without_drop = _split(request, request.num_tokens, use_eagle_block_drop=False)

    assert with_drop == MAMBA_BLOCK_SIZE
    assert without_drop == 2 * MAMBA_BLOCK_SIZE


def _run_chunked_prefill(
    manager: KVCacheManager,
    request: Request,
    budgets: list[int],
    **split_kwargs,
) -> dict[int, int]:
    """Prefill `request`, one step per entry in `budgets`.

    A zero-token split means the budget cannot fund an aligned chunk; the
    scheduler defers the request to a later step, so this does too.

    Returns physical mamba block id -> the token offset of the state it holds,
    mirroring the GDN kernel: the running slot ends up at the chunk end.
    """
    mamba_manager = manager.coordinator.single_type_managers[MAMBA_GROUP_ID]
    state_at: dict[int, int] = {}
    # `budgets` fragments the first steps; afterwards the request is alone and
    # gets as much as it can use, so the prefill always finishes.
    for step in range(len(budgets) + 64):
        computed = request.num_computed_tokens
        if computed >= request.num_tokens:
            break
        budget = budgets[step] if step < len(budgets) else request.num_tokens
        num_new = _split(
            request, min(request.num_tokens - computed, budget), **split_kwargs
        )
        if num_new == 0:
            continue
        assert (
            manager.allocate_slots(request, num_new, num_lookahead_tokens=NUM_SPEC)
            is not None
        )
        request.num_computed_tokens = computed + num_new
        blocks = mamba_manager.req_to_blocks[request.request_id]
        running = cdiv(request.num_computed_tokens, MAMBA_BLOCK_SIZE) - 1
        state_at[blocks[running].block_id] = request.num_computed_tokens
    return state_at


def _count_cached_boundary_states(
    manager: KVCacheManager, request: Request, state_at: dict[int, int]
) -> int:
    """Assert every hash-cached mamba slot holds the state its hash claims.

    Covers both full-block snapshots (`(p + 1) * block_size`) and the
    partial-tail entries align mode registers at an exact token count.

    Returns the number of cached slots checked.
    """
    mamba_manager = manager.coordinator.single_type_managers[MAMBA_GROUP_ID]
    checked = 0
    for pos, block in enumerate(mamba_manager.req_to_blocks[request.request_id]):
        if block.is_null or block.block_hash is None:
            continue
        claimed = block.block_hash_num_tokens
        assert state_at.get(block.block_id) == claimed, (
            f"mamba slot {pos} is hashed as state@{claimed} but holds "
            f"state@{state_at.get(block.block_id)}"
        )
        checked += 1
    return checked


def _prefill(prompt_len: int, budgets: list[int]) -> int:
    manager = _make_hybrid_kv_cache_manager()
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    state_at = _run_chunked_prefill(manager, request, budgets)
    assert request.num_computed_tokens == prompt_len, "prefill did not complete"
    return _count_cached_boundary_states(manager, request, state_at)


def test_fragmented_first_chunk_does_not_poison_mamba_prefix_cache() -> None:
    """EAGLE zeroes `last_cache_position` for prompts under two blocks.

    Past that point any chunk end used to be accepted, so a short first chunk
    (concurrent prefills sharing the budget) left slot 0 at state@364 while the
    next chunk crossed 1600 and published slot 0 as state@1600.
    """
    _prefill(PROMPT_LEN, budgets=[364, PROMPT_LEN])


def test_fragmented_tail_chunk_does_not_poison_mamba_prefix_cache() -> None:
    """Same poisoning one block in, where a hit is still cacheable.

    `last_cache_position` is 1600, so the chunk ending there is cached. The next
    chunk used to be free to stop mid-block (slot 1 at state@2600) and the one
    after it crossed 3200, publishing slot 1 as state@3200.
    """
    assert _prefill(3602, budgets=[1600, 1000, 3602]) > 0


@pytest.mark.parametrize("lookahead", [1, 2])
def test_lookahead_split_caches_partial_tail_boundary(lookahead: int) -> None:
    """Chunks stop where lookahead hashes put the prompt's partial tail, so the
    manager caches that boundary and a resend hits it."""
    init_none_hash(sha256)
    prompt_len = 3601
    boundary = (prompt_len - lookahead) // ATTN_BLOCK_SIZE * ATTN_BLOCK_SIZE
    manager = _make_hybrid_kv_cache_manager(num_hash_lookahead_tokens=lookahead)

    def make(request_id: str) -> Request:
        return make_request(
            request_id,
            list(range(prompt_len)),
            ATTN_BLOCK_SIZE,
            sha256,
            num_hash_lookahead_tokens=lookahead,
        )

    producer = make("producer")
    state_at = _run_chunked_prefill(
        manager,
        producer,
        budgets=[],
        use_eagle_block_drop=False,
        partial_hit=True,
        num_hash_lookahead_tokens=lookahead,
    )
    assert producer.num_computed_tokens == prompt_len
    _count_cached_boundary_states(manager, producer, state_at)
    manager.free(producer)
    manager.new_step_starts()

    _, num_computed, _ = manager.get_computed_blocks(make("resend"))
    assert num_computed == boundary


@pytest.mark.parametrize("first_chunk", [800, 900, 1599, 1601, 2000])
def test_intermediate_chunk_ends_stay_block_aligned(first_chunk: int) -> None:
    """Every non-final prefill chunk must end on a mamba block boundary."""
    _prefill(PROMPT_LEN, budgets=[first_chunk, PROMPT_LEN, PROMPT_LEN])


@pytest.mark.parametrize(
    ("block_size", "prompt_len", "budgets"),
    [
        # Kimi-K3-scale mamba blocks: TP8 shards the recurrent state 8 ways
        # (~1.5k block), DEP16 keeps it whole (~12k block). The first budget
        # walks the request up to `last_cache_position`; the second is the
        # sub-block fragment that lands in the unguarded tail region.
        (1536, 30000, [27648, 1024, 30000]),
        (12288, 30000, [12288, 4000, 30000]),
        (12288, 41000, [24576, 8000, 41000]),
    ],
)
def test_poisoning_is_block_size_independent(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    prompt_len: int,
    budgets: list[int],
) -> None:
    """The invariant is per-block, so large mamba blocks are not safer."""
    monkeypatch.setattr(sys.modules[__name__], "MAMBA_BLOCK_SIZE", block_size)
    assert _prefill(prompt_len, budgets=budgets) > 0


@pytest.mark.parametrize("partial_hit", [False, True])
@pytest.mark.parametrize("resume_at", [331, 1599, 1601, 2531, 3011])
@pytest.mark.parametrize(
    ("num_prefill_checkpoint_blocks", "use_eagle"),
    [(0, True), (1, False)],
)
def test_unaligned_resume_never_runs_past_its_block(
    partial_hit: bool,
    resume_at: int,
    num_prefill_checkpoint_blocks: int,
    use_eagle: bool,
) -> None:
    """A prefill resuming mid-block must re-align before crossing a boundary.

    Reachable with a finer `prefix_match_unit` (its partial-tail stop ends a
    chunk off-grid by design) and with unaligned external tokens from a KV
    connector.
    """
    prompt_len = 3602
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    # Under eagle the partial-tail stop sits one hash unit below the prompt's
    # last hash boundary: eagle matches a unit past its candidate and drops it,
    # so nothing proves that last boundary.
    tail_stop = prompt_len // ATTN_BLOCK_SIZE * ATTN_BLOCK_SIZE
    if use_eagle:
        tail_stop -= ATTN_BLOCK_SIZE

    pos, ends = resume_at, []
    while pos < prompt_len:
        request.num_computed_tokens = pos
        num_new = _split(
            request,
            prompt_len - pos,
            use_eagle=use_eagle,
            partial_hit=partial_hit,
            num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
        )
        assert num_new > 0, f"no progress at {pos}"
        if pos % MAMBA_BLOCK_SIZE != 0:
            block_end = (pos // MAMBA_BLOCK_SIZE + 1) * MAMBA_BLOCK_SIZE
            assert pos + num_new <= block_end, (
                f"chunk [{pos}, {pos + num_new}) starts mid-block and runs past "
                f"{block_end}; the slot holding state@{pos} gets hashed as "
                f"state@{block_end}"
            )
        pos += num_new
        ends.append(pos)

    for end in ends[:-1]:
        aligned = end % MAMBA_BLOCK_SIZE == 0
        assert aligned or (partial_hit and end == tail_stop), (
            f"intermediate chunk end {end} is neither block-aligned nor the "
            f"partial-tail stop ({tail_stop})"
        )


@pytest.mark.parametrize(
    ("prompt_len", "resume", "offset", "min_span", "eagle", "expected"),
    [
        (9000, 0, 0, 0, True, 0),
        (9000, 0, 1024, 0, True, 6400),
        (9000, 0, 1024, 0, False, 6400),
        (9000, 0, 1024, 9000, True, 0),
        (9000, 6400, 1024, 0, True, 0),
        (9000, 4800, 1024, 0, True, 6400),
        (3602, 0, 1024, 0, True, 1600),
    ],
)
def test_extra_tail_checkpoint_position(
    prompt_len: int, resume: int, offset: int, min_span: int, eagle: bool, expected
) -> None:
    """Block-floored `offset` before the prompt-tail checkpoint, past the resume
    point, only for prefills computing at least `min_span` tokens."""
    assert (
        get_mamba_extra_tail_checkpoint_position(
            prompt_len,
            resume,
            ATTN_BLOCK_SIZE,
            MAMBA_BLOCK_SIZE,
            eagle,
            offset,
            min_span,
        )
        == expected
    )


@pytest.mark.parametrize("partial_hit", [False, True])
@pytest.mark.parametrize("num_prefill_checkpoint_blocks", [0, 1])
@pytest.mark.parametrize("use_eagle", [False, True])
@pytest.mark.parametrize("resume_at", [0, 331, 1600, 2531, 4800])
@pytest.mark.parametrize("budget", [512, 1700, 4000, 9000])
def test_extra_tail_checkpoint_off_leaves_split_unchanged(
    partial_hit: bool,
    num_prefill_checkpoint_blocks: int,
    use_eagle: bool,
    resume_at: int,
    budget: int,
) -> None:
    """With the offset at 0 the split and the request are what they were."""
    kwargs = dict(
        use_eagle=use_eagle,
        partial_hit=partial_hit,
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
    )
    (request,) = create_requests(1, num_tokens=9000, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = resume_at
    num_new = min(budget, 9000 - resume_at)
    base = _split(request, num_new, **kwargs)
    assert _split(request, num_new, extra_tail_min_span=1, **kwargs) == base
    assert request.mamba_extra_checkpoint is None


@pytest.mark.parametrize("num_prefill_checkpoint_blocks", [0, 1])
def test_extra_tail_checkpoint_ends_a_chunk(num_prefill_checkpoint_blocks: int) -> None:
    """A full-prompt chunk stops at the extra checkpoint; the rest finishes in
    one more chunk (still eligible for the internal tail checkpoint)."""
    kwargs = dict(
        num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
        extra_tail_tokens=1024,
    )
    (request,) = create_requests(1, num_tokens=9000, block_size=ATTN_BLOCK_SIZE)
    assert _split(request, 9000, **kwargs) == 6400
    assert request.mamba_extra_checkpoint == 6400
    request.num_computed_tokens = 6400
    assert _split(request, 2600, **kwargs) == 2600


def test_extra_tail_checkpoint_respects_min_span() -> None:
    (request,) = create_requests(1, num_tokens=9000, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = 4800
    kwargs = dict(
        num_prefill_checkpoint_blocks=1,
        extra_tail_tokens=1024,
        extra_tail_min_span=8192,
    )
    assert _split(request, 4200, **kwargs) == 4200
    assert request.mamba_extra_checkpoint == 0


@pytest.mark.parametrize("extra_tail_tokens", [0, 3200])
def test_extra_tail_checkpoint_state_is_retained_and_exact(
    extra_tail_tokens: int,
) -> None:
    """Under semantic-only retention the extra checkpoint (4800, below the
    replay boundary at 6400) stays cached after its slot is retired, and every
    cached state is the one its hash claims."""
    manager = _make_hybrid_kv_cache_manager(retention_interval=0)
    (request,) = create_requests(1, num_tokens=9000, block_size=ATTN_BLOCK_SIZE)
    state_at = _run_chunked_prefill(
        manager, request, [9000], extra_tail_tokens=extra_tail_tokens
    )
    assert request.num_computed_tokens == 9000
    pool = manager.coordinator.single_type_managers[MAMBA_GROUP_ID].block_pool
    cached = {
        block.block_id: block.block_hash_num_tokens
        for block in pool.blocks
        if block.block_hash is not None and block.block_id in state_at
    }
    assert all(state_at[block_id] == pos for block_id, pos in cached.items())
    assert (4800 in cached.values()) is bool(extra_tail_tokens)


@pytest.mark.parametrize(
    ("query_start", "query_end", "checkpoint_position", "expected"),
    [
        # Inside one block (the initial state's): the snapshot sits one below.
        (1984, 2600, 2560, 0),
        (3584, 4400, 4352, 1),
        # A mid-block start crossing one boundary: the regular column (the
        # resumed block's) applies instead.
        (1984, 3602, 3584, -1),
        # Block-aligned start, crossing one boundary.
        (3200, 4700, 4672, 0),
        # Crossing two boundaries: the regular internal checkpoint applies.
        (1984, 5000, 4976, -1),
        # No column below the initial state.
        (0, 1500, 1488, -1),
        (1584, 2000, 1984, -1),
        # Hash-misaligned start, checkpoint at or before the start, misalignment.
        (1990, 2600, 2560, -1),
        (1984, 2000, 1984, -1),
        (1984, 2600, 2568, -1),
    ],
)
def test_mamba_prefill_snapshot_col(
    query_start: int, query_end: int, checkpoint_position: int, expected: int
) -> None:
    assert (
        get_mamba_prefill_snapshot_col(
            query_start=query_start,
            query_end=query_end,
            checkpoint_position=checkpoint_position,
            hash_block_size=ATTN_BLOCK_SIZE,
            mamba_block_size=MAMBA_BLOCK_SIZE,
            checkpoint_alignment=16,
        )
        == expected
    )
    assert (
        get_mamba_prefill_snapshot_col(
            query_start,
            query_end,
            checkpoint_position,
            ATTN_BLOCK_SIZE,
            MAMBA_BLOCK_SIZE,
            None,
        )
        == -1
    )


@pytest.mark.parametrize("resume_at", [1984, 2400, 3200, 4000])
@pytest.mark.parametrize("new_tokens", [300, 900, 1500])
@pytest.mark.parametrize("use_eagle", [False, True])
def test_snapshot_runs_a_small_turn_in_one_step(
    resume_at: int, new_tokens: int, use_eagle: bool
) -> None:
    """With the snapshot, a chunk reaching the prompt end covers the whole
    remainder (a first chunk, or a running request's last chunk: the manager
    rewrites its worker column); the flag off keeps today's split."""
    prompt_len = resume_at + new_tokens
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = resume_at
    kwargs = dict(
        use_eagle=use_eagle, partial_hit=True, num_prefill_checkpoint_blocks=1
    )
    base = _split(request, new_tokens, **kwargs)
    snap = _split(request, new_tokens, snapshot=True, **kwargs)
    checkpoint = (prompt_len if use_eagle else prompt_len - 1) // 16 * 16 - (
        16 if use_eagle else 0
    )
    end = resume_at + new_tokens
    regular = is_mamba_prefill_checkpoint_valid(
        resume_at, end, checkpoint, ATTN_BLOCK_SIZE, MAMBA_BLOCK_SIZE, 16
    )
    col = get_mamba_prefill_snapshot_col(
        resume_at, end, checkpoint, ATTN_BLOCK_SIZE, MAMBA_BLOCK_SIZE, 16
    )
    assert snap == (new_tokens if regular or col >= 0 else base)
    if col >= 0:
        assert base < new_tokens



@pytest.mark.parametrize("computed", [0, 900, 1600, 2000])
@pytest.mark.parametrize("num_new", [700, 1700, 2000, 4000])
@pytest.mark.parametrize("ckpt_blocks", [0, 1])
def test_split_ignores_a_smaller_engine_block_size(
    computed: int, num_new: int, ckpt_blocks: int
) -> None:
    """A group with blocks smaller than the Mamba block (the release DSpark
    draft's 128-token slots) makes EngineCore's cache_config.block_size smaller
    than the Mamba block. Chunk splits, including resumes mid-block, must still
    follow the Mamba block: the same split as with the Mamba-sized setting."""
    splits = []
    for cache_block_size in (None, 128):
        (request,) = create_requests(
            1, num_tokens=8 * MAMBA_BLOCK_SIZE + 3, block_size=ATTN_BLOCK_SIZE
        )
        request.num_computed_tokens = computed
        splits.append(
            _split(
                request,
                num_new,
                use_eagle=False,
                num_prefill_checkpoint_blocks=ckpt_blocks,
                cache_block_size=cache_block_size,
            )
        )
    assert splits[1] == splits[0]


# --- time-capped first chunk vs the Mamba alignment (DEP12 stall) ---
def _cost_stub(c0: int, mamba: bool) -> SimpleNamespace:
    return SimpleNamespace(
        ctx_cost_c0=c0,
        need_mamba_block_aligned_split=mamba,
        mamba_block_size=MAMBA_BLOCK_SIZE,
    )


@pytest.mark.parametrize("ctx", [0, 1, 800, 1599, 1600, 1601, 640_000, 999_999])
@pytest.mark.parametrize("cost_left", [0.0, 1.0, 500.0, 2053.0, 1e9])
def test_time_cap_first_chunk_reaches_next_mamba_block_end(ctx, cost_left):
    """The first request's capped chunk always reaches the next Mamba block end
    (or more), so the alignment can never round it to 0 tokens; later requests
    keep the plain cost bound."""
    stub = _cost_stub(400_000, True)
    first = Scheduler._ctx_cost_tokens(stub, cost_left, ctx, True)
    plain = Scheduler._ctx_cost_tokens(_cost_stub(400_000, False), cost_left, ctx, True)
    assert first >= MAMBA_BLOCK_SIZE - ctx % MAMBA_BLOCK_SIZE
    assert first >= plain >= 1
    assert (ctx + first) // MAMBA_BLOCK_SIZE * MAMBA_BLOCK_SIZE > ctx
    # non-first chunks are unchanged (may be 0: the step's budget is spent)
    assert Scheduler._ctx_cost_tokens(stub, cost_left, ctx, False) == (
        Scheduler._ctx_cost_tokens(_cost_stub(400_000, False), cost_left, ctx, False)
    )


def test_time_capped_long_context_chunk_survives_alignment():
    """End to end on the real split: a long-context prompt whose step budget
    buys fewer tokens than the way to the next block end. The old 'at least one
    token' chunk aligns to 0 (the stall); the fixed first chunk does not."""
    prompt_len = 12 * MAMBA_BLOCK_SIZE + 7
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = 5 * MAMBA_BLOCK_SIZE + 300
    ctx = request.num_computed_tokens
    c0 = 1000  # small c0: one block of this context costs far more than the budget
    budget = 2048 * (1.0 + 0.5 * 2048 / c0)  # T* floor at zero context
    old = Scheduler._ctx_cost_tokens(_cost_stub(c0, False), budget, ctx, True)
    assert old < MAMBA_BLOCK_SIZE - ctx % MAMBA_BLOCK_SIZE
    assert _split(request, old, use_eagle=False) == 0
    new = Scheduler._ctx_cost_tokens(_cost_stub(c0, True), budget, ctx, True)
    assert _split(request, new, use_eagle=False) > 0


def _pool_rank_stub(c0: int) -> SimpleNamespace:
    """A DP rank whose only runnable work is one pooled prompt (no section offer),
    with the real chunk clamps (_dp_pull_chunk -> Mamba split) and a KV manager
    that always has room."""
    stub = SimpleNamespace(
        block_size=MAMBA_BLOCK_SIZE,
        mamba_block_size=MAMBA_BLOCK_SIZE,
        cache_config=SimpleNamespace(
            block_size=MAMBA_BLOCK_SIZE, mamba_extra_tail_checkpoint_min_span=0
        ),
        use_eagle_block_drop=False,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=16384,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        hash_block_size=ATTN_BLOCK_SIZE,
        mamba_has_prefill_checkpoint_blocks=False,
        mamba_prefill_checkpoint_alignment=None,
        mamba_internal_snapshot=False,
        need_mamba_block_aligned_split=True,
        ctx_cost_c0=c0,
        max_model_len=1 << 22,
        num_sampled_tokens_per_step=1,
        num_prefill_lookahead=0,
        num_lookahead_tokens=0,
        kv_cache_manager=SimpleNamespace(allocate_slots=lambda *a, **k: object()),
    )
    for name in ("_mamba_block_aligned_split", "_reserve_prefill_lookahead",
                 "_dp_pull_chunk", "_ctx_cost_tokens"):
        setattr(stub, name, getattr(Scheduler, name).__get__(stub))
    return stub


@pytest.mark.parametrize("fixed", [False, True])
def test_unoffered_pooled_prompt_makes_progress_under_time_cap(fixed):
    """Pool + time cap: a rank whose running prompts are all pooled gets its chunk
    only from _pfcp_unoffered, sized by the rank's free step cost. At long context
    that cost buys less than the way to the next Mamba block end; before the fix
    the chunk aligned to 0 and the rank scheduled nothing (DEP12 stall)."""
    c0 = 1000
    prompt_len = 12 * MAMBA_BLOCK_SIZE + 7
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = 5 * MAMBA_BLOCK_SIZE + 300
    stub = _pool_rank_stub(c0)
    stub.pfcp = SimpleNamespace(rank=0, _offers=[0], pool=[request], stats={})
    if not fixed:  # the pre-fix guarantee: at least one token
        stub._ctx_cost_tokens = lambda cost, ctx, first: 1
    budget = 2048 * (1.0 + 0.5 * 2048 / c0)
    cp_tokens, nst = [0], {}
    out = Scheduler._pfcp_unoffered(
        stub, cp_tokens, [], nst, {}, 16384, 16384, 0.0, [budget], c0
    )
    if fixed:
        assert nst.get(request.request_id, 0) > 0 and out[0][0] > 0
    else:
        assert nst.get(request.request_id, 0) == 0  # the stall, reproduced
