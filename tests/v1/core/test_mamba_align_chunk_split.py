# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba "align" prefill chunk splitting (`_mamba_block_aligned_split`).

Invariant: slot `p` holds the state after exactly `(p + 1) * block_size` tokens.
State is written at chunk ends, so a chunk ending mid-block leaves its slot at
the wrong offset, and a later chunk crossing that boundary publishes it anyway.
Requests resuming from it then restore a truncated state (#43559).
"""

import sys
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_request
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import (
    chunked_local_layer,
    create_requests,
    create_scheduler,
    mamba_layer,
    new_kv_cache_group,
    sliding_window_layer,
)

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
        "alignment",
        "expected",
    ),
    [
        (0, 100, 88, 8, 16, False),
        (0, 100, 96, 8, 16, True),
        (0, 100, 96, 8, None, False),
        (8, 100, 96, 8, 16, False),
        # First-block and same-block checkpoints are valid with detached blocks.
        (0, 50, 48, 16, 16, True),
        (15360, 16896, 16768, 128, 16, True),
        (15360, 16960, 16896, 128, 16, True),
        (15360, 16960, 16768, 128, 16, True),
        (16064, 18433, 18432, 128, 16, False),
    ],
)
def test_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_size: int,
    alignment: int | None,
    expected: bool,
) -> None:
    assert (
        is_mamba_prefill_checkpoint_valid(
            query_start=query_start,
            query_end=query_end,
            checkpoint_position=checkpoint_position,
            hash_block_size=hash_size,
            checkpoint_alignment=alignment,
        )
        is expected
    )


def _make_hybrid_kv_cache_manager(
    num_prefill_checkpoint_blocks: int = 0,
    num_hash_lookahead_tokens: int = 0,
) -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full_layer"],
                AttentionSpec(
                    block_size=ATTN_BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba_layer"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=MAMBA_BLOCK_SIZE,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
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
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def _split(
    request: Request,
    num_new_tokens: int,
    partial_hit: bool = False,
    num_prefill_checkpoint_blocks: int = 0,
    max_num_scheduled_tokens: int = 16384,
    num_hash_lookahead_tokens: int = 0,
) -> int:
    """Call the real `Scheduler._mamba_block_aligned_split` on a stub self."""
    stub = SimpleNamespace(
        block_size=MAMBA_BLOCK_SIZE,
        cache_config=SimpleNamespace(block_size=MAMBA_BLOCK_SIZE),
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
    )
    return Scheduler._mamba_block_aligned_split(stub, request, num_new_tokens)


@pytest.mark.parametrize(
    ("prompt_len", "num_new_tokens", "lookahead", "expected"),
    [
        (2002, 2002, 0, 2002),
        (3602, 2000, 0, MAMBA_BLOCK_SIZE),
        (3602, 3602, 1, 3602),
        (3602, 512, 1, 0),
        (3602, 1700, 1, MAMBA_BLOCK_SIZE),
    ],
)
def test_internal_checkpoint_split(
    prompt_len: int, num_new_tokens: int, lookahead: int, expected: int
) -> None:
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    assert (
        _split(
            request,
            num_new_tokens,
            num_hash_lookahead_tokens=lookahead,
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
            partial_hit=True,
        )
        == MAMBA_BLOCK_SIZE - resume_at % MAMBA_BLOCK_SIZE
    )

    # With checkpoint export, the checkpoint goes into a detached block, so the
    # rest of the prompt runs at once without aliasing the resumed column.
    assert (
        _split(
            request,
            prompt_len - resume_at,
            partial_hit=True,
            num_prefill_checkpoint_blocks=1,
        )
        == prompt_len - resume_at
    )


def test_lookahead_keeps_the_trailing_cache_boundary() -> None:
    (request,) = create_requests(1, num_tokens=3602, block_size=ATTN_BLOCK_SIZE)
    assert (
        _split(request, request.num_tokens, num_hash_lookahead_tokens=1)
        == 2 * MAMBA_BLOCK_SIZE
    )


def _run_chunked_prefill(
    manager: KVCacheManager, request: Request, budgets: list[int], **split_kwargs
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


def test_fragmented_tail_chunk_does_not_poison_mamba_prefix_cache() -> None:
    """A sub-block fragment after a cached block boundary must not leave a
    mid-block state (slot 1 at state@2600) that a later chunk publishes as
    state@3200."""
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
    ("num_prefill_checkpoint_blocks", "lookahead"),
    [(0, 1), (1, 0)],
)
def test_unaligned_resume_never_runs_past_its_block(
    partial_hit: bool,
    resume_at: int,
    num_prefill_checkpoint_blocks: int,
    lookahead: int,
) -> None:
    """A prefill resuming mid-block must re-align before crossing a boundary.

    Reachable with a finer `prefix_match_unit` (its partial-tail stop ends a
    chunk off-grid by design) and with unaligned external tokens from a KV
    connector.
    """
    prompt_len = 3602
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    # The trailing hash boundary has finalized lookahead in this prompt.
    tail_stop = prompt_len // ATTN_BLOCK_SIZE * ATTN_BLOCK_SIZE

    pos, ends = resume_at, []
    while pos < prompt_len:
        request.num_computed_tokens = pos
        num_new = _split(
            request,
            prompt_len - pos,
            num_hash_lookahead_tokens=lookahead,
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


@pytest.mark.parametrize("resume_at", [400, 1200, 1216])
def test_junction_stop_is_floored_to_the_block_grid(resume_at: int) -> None:
    """A mid-block resume whose chunk an internal checkpoint lets cross the
    boundary must still stop at the block holding the junction's state."""
    prompt_len = 3602
    junction = MAMBA_BLOCK_SIZE + 1200
    (request,) = create_requests(1, num_tokens=prompt_len, block_size=ATTN_BLOCK_SIZE)
    request.num_computed_tokens = resume_at
    request.shared_prefix_boundary = junction
    num_new = _split(
        request,
        prompt_len - resume_at,
        num_hash_lookahead_tokens=1,
        num_prefill_checkpoint_blocks=1,
    )
    assert resume_at + num_new == junction // MAMBA_BLOCK_SIZE * MAMBA_BLOCK_SIZE


@dataclass(frozen=True)
class PrefillSplitSpec:
    """Declarative spec of real-Scheduler Mamba prefill splitting & caching.

    - `expected_steps`: sequence of `(start, end, ckpt_pos)` for each scheduled
      prefill chunk, where `ckpt_pos` is the detached checkpoint token position
      exported in that step (`None` if no checkpoint is exported).
    - `expected_mamba_cached`: sorted token positions cached in the Mamba group
      along the target request's prefix once prefill finishes.
    """

    id: str
    block_size: int = 64
    hash_block_size: int = 16
    checkpoint_blocks: int = 1
    checkpoint_alignment: int | None = 16
    num_spec_blocks: int = 0
    retention_interval: int | None = None
    max_batched_tokens: int = 1024
    long_prefill_threshold: int = 0
    lookahead: int = 0
    shared_prefix_checkpoint: bool = False
    prompt_len: int = 100
    resumed_output_len: int = 0
    # Synchronous external KV hit (may be non-hash-aligned, e.g. 33 / 331).
    external_computed_tokens: int = 0
    # Prior requests warmed & freed before the target request:
    # `(shared_prefix_len, total_len)` shares tokens `[:shared_prefix_len]`
    # with the target request and uses a distinct suffix afterwards.
    seed_prompts: tuple[tuple[int, int], ...] = ()
    # Optional unrelated `(prompt_len, max_tokens)` request queued ahead of
    # target to consume step budget or activate `long_prefill_token_threshold`.
    blocker: tuple[int, int] | None = None
    expected_steps: tuple[tuple[int, int, int | None], ...] = ()
    expected_deferred_steps: int = 0
    expected_mamba_cached: tuple[int, ...] = ()


PREFILL_SPLIT_SPECS: tuple[PrefillSplitSpec, ...] = (
    # --- 1. Unconstrained budget: single-pass with checkpoint vs tail split ---
    PrefillSplitSpec(
        id="prompt_equals_hash",
        prompt_len=16,
        expected_steps=((0, 16, None),),
        expected_mamba_cached=(),
    ),
    PrefillSplitSpec(
        id="first_block_with_ckpt",
        prompt_len=50,
        expected_steps=((0, 50, 48),),
        expected_mamba_cached=(48,),
    ),
    PrefillSplitSpec(
        id="first_block_no_ckpt",
        checkpoint_blocks=0,
        checkpoint_alignment=None,
        prompt_len=50,
        expected_steps=((0, 48, None), (48, 50, None)),
        expected_mamba_cached=(48,),
    ),
    PrefillSplitSpec(
        id="multi_block_with_ckpt",
        prompt_len=210,
        expected_steps=((0, 210, 208),),
        expected_mamba_cached=(208,),
    ),
    PrefillSplitSpec(
        id="multi_block_no_ckpt",
        checkpoint_blocks=0,
        checkpoint_alignment=None,
        prompt_len=210,
        expected_steps=((0, 192, None), (192, 208, None), (208, 210, None)),
        expected_mamba_cached=(192, 208),
    ),
    PrefillSplitSpec(
        id="exact_block_boundary_with_ckpt",
        prompt_len=192,
        expected_steps=((0, 192, 176),),
        expected_mamba_cached=(176, 192),
    ),
    PrefillSplitSpec(
        id="coarse_hash_with_ckpt",
        hash_block_size=64,
        prompt_len=210,
        expected_steps=((0, 210, 192),),
        expected_mamba_cached=(192,),
    ),
    PrefillSplitSpec(
        id="coarse_hash_no_ckpt",
        hash_block_size=64,
        checkpoint_blocks=0,
        checkpoint_alignment=None,
        prompt_len=210,
        expected_steps=((0, 192, None), (192, 210, None)),
        expected_mamba_cached=(192,),
    ),
    # --- 2. Chunked prefill, budget deferral & retention policy ---
    PrefillSplitSpec(
        id="chunked_dense_retention",
        prompt_len=250,
        max_batched_tokens=150,
        retention_interval=None,
        expected_steps=((0, 128, 64), (128, 250, 240)),
        expected_mamba_cached=(64, 128, 240),
    ),
    PrefillSplitSpec(
        id="chunked_sparse_retention",
        prompt_len=250,
        max_batched_tokens=150,
        retention_interval=0,
        expected_steps=((0, 128, None), (128, 250, 240)),
        expected_mamba_cached=(240,),
    ),
    PrefillSplitSpec(
        id="chunk_smaller_than_block_sparse",
        block_size=128,
        prompt_len=200,
        max_batched_tokens=80,
        retention_interval=0,
        expected_steps=((0, 80, None), (80, 128, None), (128, 200, 192)),
        expected_mamba_cached=(128, 192),
    ),
    PrefillSplitSpec(
        id="long_prefill_threshold_smaller_than_block",
        block_size=128,
        prompt_len=200,
        max_batched_tokens=160,
        long_prefill_threshold=80,
        blocker=(16, 10),
        retention_interval=0,
        expected_steps=((0, 80, None), (80, 128, None), (128, 200, 192)),
        expected_mamba_cached=(128, 192),
    ),
    PrefillSplitSpec(
        id="remaining_budget_below_block_defers",
        prompt_len=200,
        max_batched_tokens=160,
        blocker=(128, 1),
        retention_interval=0,
        expected_deferred_steps=1,
        expected_steps=((0, 128, None), (128, 200, 192)),
        expected_mamba_cached=(192,),
    ),
    PrefillSplitSpec(
        id="one_token_tail_budget_forced",
        prompt_len=129,
        max_batched_tokens=128,
        retention_interval=0,
        expected_steps=((0, 128, None), (128, 129, None)),
        expected_mamba_cached=(128,),
    ),
    PrefillSplitSpec(
        id="kimi_k3_large_block_12288_with_spec_3",
        block_size=12288,
        hash_block_size=128,
        num_spec_blocks=3,
        prompt_len=30000,
        max_batched_tokens=16384,
        retention_interval=0,
        expected_steps=(
            (0, 12288, None),
            (12288, 24576, None),
            (24576, 30000, 29952),
        ),
        expected_mamba_cached=(24576, 29952),
    ),
    # --- 3. Prefix cache hits (block-aligned vs mid-block partial) ---
    PrefillSplitSpec(
        id="aligned_hit_single_pass",
        seed_prompts=((128, 128),),
        prompt_len=200,
        retention_interval=0,
        expected_steps=((128, 200, 192),),
        expected_mamba_cached=(112, 128, 192),
    ),
    PrefillSplitSpec(
        id="same_block_hit_short_extension",
        seed_prompts=((40, 40),),
        prompt_len=45,
        retention_interval=0,
        expected_steps=((32, 45, None),),
        expected_mamba_cached=(32,),
    ),
    PrefillSplitSpec(
        id="same_block_hit_exports_later_ckpt",
        seed_prompts=((40, 40),),
        prompt_len=50,
        retention_interval=0,
        expected_steps=((32, 50, 48),),
        expected_mamba_cached=(32, 48),
    ),
    PrefillSplitSpec(
        id="mid_block_hit_with_ckpt",
        seed_prompts=((100, 100),),
        prompt_len=230,
        retention_interval=None,
        expected_steps=((96, 230, 224),),
        expected_mamba_cached=(96, 224),
    ),
    PrefillSplitSpec(
        id="mid_block_hit_chunked_with_ckpt",
        seed_prompts=((100, 100),),
        prompt_len=300,
        max_batched_tokens=128,
        retention_interval=0,
        expected_steps=((96, 128, None), (128, 256, None), (256, 300, 288)),
        expected_mamba_cached=(96, 256, 288),
    ),
    PrefillSplitSpec(
        id="mid_block_hit_no_ckpt",
        checkpoint_blocks=0,
        checkpoint_alignment=None,
        seed_prompts=((100, 100),),
        prompt_len=230,
        retention_interval=None,
        expected_steps=(
            (96, 128, None),
            (128, 192, None),
            (192, 224, None),
            (224, 230, None),
        ),
        expected_mamba_cached=(64, 96, 128, 192, 224),
    ),
    PrefillSplitSpec(
        id="external_unaligned_resume_realigns_first",
        external_computed_tokens=33,
        prompt_len=200,
        retention_interval=None,
        expected_steps=((33, 64, None), (64, 200, 192)),
        expected_mamba_cached=(64, 192),
    ),
    PrefillSplitSpec(
        id="external_unaligned_resume_331_with_spec_3",
        block_size=1600,
        hash_block_size=16,
        num_spec_blocks=3,
        external_computed_tokens=331,
        prompt_len=3602,
        max_batched_tokens=4096,
        retention_interval=0,
        expected_steps=((331, 1600, None), (1600, 3602, 3600)),
        expected_mamba_cached=(3600,),
    ),
    # --- 4. Backend checkpoint_alignment stricter than hash_block_size ---
    PrefillSplitSpec(
        id="alignment_64_forces_tail_split",
        checkpoint_alignment=64,
        prompt_len=100,
        expected_steps=((0, 64, None), (64, 96, None), (96, 100, None)),
        expected_mamba_cached=(64, 96),
    ),
    PrefillSplitSpec(
        id="alignment_64_mid_block_hit_aligned_offset",
        checkpoint_alignment=64,
        seed_prompts=((40, 40),),
        prompt_len=100,
        expected_steps=((32, 100, 96),),
        expected_mamba_cached=(32, 96),
    ),
    # --- 5. Preemption-resumed prefill (prompt + output replay) ---
    PrefillSplitSpec(
        id="resumed_preemption_sparse_70066",
        prompt_len=50,
        resumed_output_len=45,
        retention_interval=0,
        expected_steps=((0, 95, 48),),
        expected_mamba_cached=(48,),
    ),
    PrefillSplitSpec(
        id="resumed_preemption_dense",
        prompt_len=50,
        resumed_output_len=45,
        retention_interval=None,
        expected_steps=((0, 95, 64),),
        expected_mamba_cached=(64,),
    ),
    PrefillSplitSpec(
        id="resumed_preemption_hit_prompt_ckpt_sparse",
        seed_prompts=((50, 50),),
        prompt_len=50,
        resumed_output_len=45,
        retention_interval=0,
        expected_steps=((48, 95, None),),
        expected_mamba_cached=(48,),
    ),
    PrefillSplitSpec(
        id="resumed_preemption_hit_prompt_ckpt_dense",
        seed_prompts=((50, 50),),
        prompt_len=50,
        resumed_output_len=45,
        retention_interval=None,
        expected_steps=((48, 95, 64),),
        expected_mamba_cached=(48, 64),
    ),
    PrefillSplitSpec(
        id="resumed_preemption_550_to_600_sparse",
        hash_block_size=64,
        prompt_len=550,
        resumed_output_len=50,
        retention_interval=0,
        expected_steps=((0, 600, 512),),
        expected_mamba_cached=(512,),
    ),
    # --- 6. Spec-decode hash lookahead ---
    PrefillSplitSpec(
        id="lookahead_4_keeps_96",
        prompt_len=100,
        lookahead=4,
        expected_steps=((0, 100, 96),),
        expected_mamba_cached=(96,),
    ),
    PrefillSplitSpec(
        id="lookahead_5_backs_off_to_80",
        prompt_len=100,
        lookahead=5,
        expected_steps=((0, 100, 80),),
        expected_mamba_cached=(80,),
    ),
    # --- 7. Shared-prefix junction (Marconi sibling divergence) ---
    PrefillSplitSpec(
        id="junction_block_floored",
        seed_prompts=((160, 200),),
        prompt_len=220,
        retention_interval=0,
        shared_prefix_checkpoint=False,
        expected_steps=((0, 128, None), (128, 220, 208)),
        expected_mamba_cached=(128, 208),
    ),
    PrefillSplitSpec(
        id="junction_exact_sub_block",
        seed_prompts=((160, 200),),
        prompt_len=220,
        retention_interval=0,
        shared_prefix_checkpoint=True,
        expected_steps=((0, 160, None), (160, 220, 208)),
        expected_mamba_cached=(160, 208),
    ),
    PrefillSplitSpec(
        id="junction_past_prompt_falls_back_to_block_floor",
        seed_prompts=((160, 200),),
        prompt_len=100,
        resumed_output_len=100,
        retention_interval=0,
        shared_prefix_checkpoint=True,
        expected_steps=((0, 128, 96), (128, 200, None)),
        expected_mamba_cached=(96, 128),
    ),
)


@pytest.fixture(scope="module")
def _opt_model_config() -> ModelConfig:
    return ModelConfig(
        model="facebook/opt-350m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=65536,
        hf_overrides={"max_position_embeddings": 65536},
    )


def _mock_runner_output(
    out: SchedulerOutput, requests: dict[str, Request]
) -> ModelRunnerOutput:
    req_ids = list(out.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[
            [42]
            if requests[rid].num_computed_tokens == requests[rid].num_tokens
            else []
            for rid in req_ids
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None for _ in req_ids],
    )


@pytest.mark.parametrize("spec", PREFILL_SPLIT_SPECS, ids=lambda s: s.id)
def test_mamba_prefill_split_declarative_matrix(
    spec: PrefillSplitSpec,
    _opt_model_config: ModelConfig,
) -> None:
    """Declarative end-to-end matrix of real Scheduler prefill chunking,
    detached checkpoint export, and resulting Mamba prefix-cache positions."""
    max_model_len = max(2048, spec.prompt_len + spec.resumed_output_len + 64)
    num_blocks = max(256, cdiv(max_model_len, spec.hash_block_size) + 64)
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=spec.max_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=spec.long_prefill_threshold,
        enable_chunked_prefill=True,
        is_encoder_decoder=_opt_model_config.is_encoder_decoder,
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=spec.block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=spec.hash_block_size,
        enable_mamba_shared_prefix_checkpoint=spec.shared_prefix_checkpoint,
    )
    cache_config.num_gpu_blocks = num_blocks
    kv_transfer_config = (
        KVTransferConfig(
            kv_connector="MockKVConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "matched_tokens": spec.external_computed_tokens,
                "is_async": False,
            },
        )
        if spec.external_computed_tokens > 0
        else None
    )
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=_opt_model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
        kv_transfer_config=kv_transfer_config,
    )
    vllm_config.num_hash_lookahead_tokens = spec.lookahead
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["attn"],
                AttentionSpec(
                    block_size=spec.hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=spec.block_size,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=spec.num_spec_blocks,
                    num_prefill_checkpoint_blocks=spec.checkpoint_blocks,
                    prefill_checkpoint_alignment=spec.checkpoint_alignment,
                ),
            ),
        ],
        prefix_cache_retention_interval=spec.retention_interval,
    )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=spec.block_size,
        hash_block_size=spec.hash_block_size,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )

    init_none_hash(sha256)
    hasher = get_request_block_hasher(spec.hash_block_size, sha256, spec.lookahead)
    base_tokens = [100 + i for i in range(spec.prompt_len + spec.resumed_output_len)]

    def _new_req(req_id: str, prompt_tokens: list[int], max_tokens: int = 1) -> Request:
        sp = SamplingParams(ignore_eos=True, max_tokens=max_tokens)
        return Request(
            request_id=req_id,
            prompt_token_ids=prompt_tokens,
            sampling_params=sp,
            pooling_params=None,
            block_hasher=hasher,
        )

    # Warm prefix cache / shared-prefix tree through the real scheduler.
    for idx, (shared_len, total_len) in enumerate(spec.seed_prompts):
        seed_tokens = base_tokens[:shared_len] + [
            100000 * (idx + 1) + j for j in range(total_len - shared_len)
        ]
        seed_req = _new_req(f"seed_{idx}", seed_tokens, max_tokens=1)
        scheduler.add_request(seed_req)
        for _ in range(64):
            out = scheduler.schedule()
            if not out.num_scheduled_tokens:
                break
            scheduler.update_from_output(
                out, _mock_runner_output(out, scheduler.requests)
            )
            if seed_req.is_finished():
                break
        assert seed_req.is_finished()

    if spec.blocker is not None:
        blocker_len, blocker_max_tokens = spec.blocker
        blocker = _new_req(
            "blocker",
            [900000 + j for j in range(blocker_len)],
            max_tokens=blocker_max_tokens,
        )
        scheduler.add_request(blocker)

    target = _new_req("target", base_tokens[: spec.prompt_len], max_tokens=2)
    if spec.resumed_output_len > 0:
        target.append_output_token_ids(
            base_tokens[spec.prompt_len : spec.prompt_len + spec.resumed_output_len]
        )
        # Keep request alive past prefill so we can inspect live req_to_blocks.
        target.max_tokens = spec.resumed_output_len + 2
    scheduler.add_request(target)

    prefill_end = max(target.num_prompt_tokens, target.num_tokens - 1)
    actual_steps: list[tuple[int, int, int | None]] = []
    deferred_steps = 0
    for _ in range(64):
        out = scheduler.schedule()
        num_new = out.num_scheduled_tokens.get(target.request_id, 0)
        if num_new == 0:
            assert out.num_scheduled_tokens, f"{spec.id}: scheduler made no progress"
            deferred_steps += 1
            scheduler.update_from_output(
                out, _mock_runner_output(out, scheduler.requests)
            )
            continue
        end = target.num_computed_tokens
        start = end - num_new
        ckpt = (
            (out.mamba_prefill_checkpoints or {})
            .get(MAMBA_GROUP_ID, {})
            .get(target.request_id)
        )
        ckpt_pos = start + ckpt[0] if ckpt is not None else None
        actual_steps.append((start, end, ckpt_pos))
        scheduler.update_from_output(out, _mock_runner_output(out, scheduler.requests))
        if end >= prefill_end:
            break

    assert deferred_steps == spec.expected_deferred_steps
    assert actual_steps == list(spec.expected_steps)

    # Verify the exact Mamba prefix-cache positions available along target.
    pool = scheduler.kv_cache_manager.block_pool
    mamba_cached = [
        (idx + 1) * spec.hash_block_size
        for idx, block_hash in enumerate(target.block_hashes)
        if pool.get_cached_block(block_hash, [MAMBA_GROUP_ID]) is not None
    ]
    assert mamba_cached == list(spec.expected_mamba_cached)

    # Verify the core req_to_blocks[i] positional invariant on the live table.
    mamba_blocks = scheduler.kv_cache_manager.get_blocks(target.request_id).blocks[
        MAMBA_GROUP_ID
    ]
    for slot, blk in enumerate(mamba_blocks):
        if not blk.is_null and blk.block_hash_num_tokens is not None:
            assert (
                slot * spec.block_size
                < blk.block_hash_num_tokens
                <= (slot + 1) * spec.block_size
            )


def _aligned_scheduler(block_size=64, prefix_caching=False, **kwargs):
    spec = MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,))
    return create_scheduler(
        **{"max_num_batched_tokens": 200, "max_model_len": 2048, **kwargs},
        block_size=block_size,
        enable_prefix_caching=prefix_caching,
        mamba_layer_config=mamba_layer(
            spec,
            enable_prefix_caching=prefix_caching,
            num_prefill_checkpoint_blocks=int(prefix_caching),
            prefill_checkpoint_alignment=64 if prefix_caching else None,
            prefill_chunk_alignment=64,
        ),
    )


def _prefill_chunks(scheduler, *requests) -> list[list[tuple[int, int]]]:
    """Run to the last request's first token; each request's prefill chunks."""
    for request in requests:
        scheduler.add_request(request)
    chunks: dict[str, list[tuple[int, int]]] = {r.request_id: [] for r in requests}
    for _ in range(50):
        if all(r.num_output_tokens for r in requests):
            return list(chunks.values())
        out = scheduler.schedule()
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for req_id, num_tokens in out.num_scheduled_tokens.items():
            request = scheduler.requests[req_id]
            end = request.num_computed_tokens
            if request.num_output_tokens == 0:
                chunks[req_id].append((end - num_tokens, end))
            sampled.append([0] if end >= request.num_tokens else [])
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
    raise AssertionError(f"a prefill never finished: {chunks}")


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("num_tokens", [64, 65, 129, 500])
@pytest.mark.parametrize("num_left", [1, 50, 64, 100, 128])
def test_prefill_chunks_end_on_the_alignment(num_tokens, num_left, prefix_caching):
    """Whatever budget another prompt leaves, and then beside its decode."""
    scheduler = _aligned_scheduler(prefix_caching=prefix_caching)
    (a,) = create_requests(num_requests=1, num_tokens=200 - num_left, req_ids=["a"])
    (b,) = create_requests(num_requests=1, num_tokens=num_tokens, req_ids=["b"])
    _, chunks = _prefill_chunks(scheduler, a, b)
    assert all(end % 64 == 0 for _, end in chunks[:-1]), chunks
    start, end = chunks[-1]
    assert end == num_tokens and end - start > 1, chunks


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [(129, [(0, 64), (64, 129)]), (130, [(128, 130)]), (200, [(128, 200)])],
)
def test_cache_hit_leaves_more_than_one_token(num_tokens, expected):
    scheduler = _aligned_scheduler(prefix_caching=True)
    cold, warm = (
        create_requests(1, num_tokens=n, req_ids=[str(n)], block_size=64)[0]
        for n in (150, num_tokens)
    )
    assert _prefill_chunks(scheduler, cold) == [[(0, 150)]]
    assert _prefill_chunks(scheduler, warm) == [expected]


@pytest.mark.parametrize(
    ("salt", "length", "split", "hit"),
    [(None, 512, 320, 320), ("other", 512, 384, 0), (None, 321, 256, 256)],
)
def test_waiting_sibling_reuses_cold_mamba_prefix(salt, length, split, hit):
    """The first prefill must save the shared state before it passes the fork."""
    scheduler = _aligned_scheduler(
        prefix_caching=True,
        prefix_cache_retention_interval=0,
        max_num_batched_tokens=192,
    )
    init_none_hash(sha256)
    shared = list(range(337))  # Five full 64-token pages and a partial page.
    first = make_request("first", shared + [1] * 175, 64, sha256)
    tokens = (shared + [2] * 175)[:length]
    sibling = make_request("sibling", tokens, 64, sha256, cache_salt=salt)

    first_chunks, sibling_chunks = _prefill_chunks(scheduler, first, sibling)
    assert first_chunks[1] == (192, split)
    assert sibling_chunks[0][0] == hit


def test_last_page_fork_is_skipped_when_internal_checkpoint_serves_sibling():
    """Do not add a last-page stop when the internal checkpoint already serves."""
    scheduler = _fine_grained_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(337)) + [9000 + j for j in range(13)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    producer_chunks, sibling_chunks = _prefill_chunks(scheduler, producer, sibling)
    assert producer_chunks == [(0, 192), (192, 350)]
    assert sibling_chunks[0][0] == 336


@pytest.mark.parametrize(
    ("alignment", "expected_boundary"),
    [(16, 0), (32, 320), (64, 320)],
)
def test_last_page_fork_checks_checkpoint_alignment(alignment, expected_boundary):
    """An internal checkpoint off the alignment grid cannot skip the page stop."""
    scheduler = _fine_grained_fork_scheduler(prefill_checkpoint_alignment=alignment)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(337)) + [9000 + j for j in range(13)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    producer_chunks, sibling_chunks = _prefill_chunks(scheduler, producer, sibling)
    assert producer.shared_prefix_boundary == expected_boundary
    assert sibling_chunks[0][0] == 336


def test_shared_prefix_boundary_capability_bits():
    """Only dense-capable managers may receive a shared-prefix junction."""
    assert FullAttentionManager.supports_shared_prefix_boundary
    assert MambaManager.supports_shared_prefix_boundary
    assert not SlidingWindowManager.supports_shared_prefix_boundary
    assert not ChunkedLocalAttentionManager.supports_shared_prefix_boundary


@pytest.mark.parametrize(
    ("length", "expected_reuse", "expected_producer_chunks"),
    [(322, 320, 3), (335, 320, 3), (336, 320, 3), (337, 336, 2)],
)
def test_last_page_fork_respects_peer_prompt_length(
    length, expected_reuse, expected_producer_chunks
):
    """A peer too short for the internal checkpoint still reuses the page."""
    scheduler = _fine_grained_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(length)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    producer_chunks, sibling_chunks = _prefill_chunks(scheduler, producer, sibling)
    assert len(producer_chunks) == expected_producer_chunks
    assert sibling_chunks[0][0] == expected_reuse


def test_late_sibling_at_last_page_boundary_is_still_detected():
    """When first == last, a late sibling can still publish the page state."""
    scheduler = _fine_grained_fork_scheduler(max_num_batched_tokens=128)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(325)) + [9000 + j for j in range(25)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    scheduler.add_request(producer)
    chunks = {"producer": [], "sibling": []}
    for _ in range(8):
        if producer.num_computed_tokens >= 256:
            break
        out = scheduler.schedule()
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid, num_tokens in out.num_scheduled_tokens.items():
            req = scheduler.requests[rid]
            end = req.num_computed_tokens
            if req.num_output_tokens == 0:
                chunks[rid].append((end - num_tokens, end))
            sampled.append([42] if end >= req.num_tokens else [])
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
    assert producer.num_computed_tokens == 256
    scheduler.add_request(sibling)
    for _ in range(20):
        if sibling.num_output_tokens:
            break
        out = scheduler.schedule()
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid, num_tokens in out.num_scheduled_tokens.items():
            req = scheduler.requests[rid]
            end = req.num_computed_tokens
            if req.num_output_tokens == 0:
                chunks[rid].append((end - num_tokens, end))
            sampled.append([42] if end >= req.num_tokens else [])
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )
    assert chunks["producer"] == [(0, 128), (128, 256), (256, 320), (320, 350)]
    assert chunks["sibling"][0][0] == 320


def test_waiting_prefix_keeps_non_last_page_boundary_with_multiple_peers():
    """A last-page candidate must not override another peer's page boundary."""
    scheduler = _fine_grained_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    peer_last = Request(
        "peer_last",
        list(range(325)) + [9000 + j for j in range(25)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    peer_short = Request(
        "peer_short",
        list(range(256)) + [8000 + j for j in range(350 - 256)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    producer_chunks, last_chunks, short_chunks = _prefill_chunks(
        scheduler, producer, peer_last, peer_short
    )
    assert producer_chunks == [(0, 192), (192, 256), (256, 350)]
    assert last_chunks[0][0] == 256
    assert short_chunks[0][0] == 256


def test_aborted_waiting_sibling_does_not_stall_producer():
    """Cancelling the waiting sibling leaves the producer progressing."""
    scheduler = _fine_grained_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(325)) + [9000 + j for j in range(25)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    chunks = []

    def step() -> None:
        out = scheduler.schedule()
        ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid, num_tokens in out.num_scheduled_tokens.items():
            req = scheduler.requests[rid]
            end = req.num_computed_tokens
            if rid == "producer" and req.num_output_tokens == 0:
                chunks.append((end - num_tokens, end))
            sampled.append([42] if end >= req.num_tokens else [])
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=ids, sampled_token_ids=sampled)
        )

    scheduler.add_request(producer)
    step()
    scheduler.add_request(sibling)
    step()
    assert "sibling" not in scheduler.running
    scheduler.finish_requests(sibling.request_id, RequestStatus.FINISHED_ABORTED)
    for _ in range(10):
        if producer.num_output_tokens:
            break
        step()
    assert producer.num_output_tokens == 1
    assert chunks == [(0, 192), (192, 320), (320, 350)]


def _sliding_window_fork_scheduler() -> Scheduler:
    """A Mamba hybrid with a 256-token sliding-window group."""
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=192,
        max_model_len=2048,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=64,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=64,
    )
    num_blocks = 512
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    vllm_config.num_hash_lookahead_tokens = 0
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["swa"],
                sliding_window_layer(
                    AttentionSpec(
                        block_size=64,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                    sliding_window=256,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=64,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=0,
                ),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    kv_cache_config.cache_hit_alignment_tokens = 64
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=64,
        hash_block_size=64,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def test_waiting_prefix_scan_skips_sliding_window_hybrids():
    """Sparse SWA tails cannot be republished after the boundary is found."""
    scheduler = _sliding_window_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(64, sha256)
    producer = Request(
        "producer",
        list(range(576)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(337)) + [9000 + j for j in range(576 - 337)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    scheduler.add_request(producer)
    out = scheduler.schedule()
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[producer.request_id],
            sampled_token_ids=[[]],
        ),
    )
    scheduler.add_request(sibling)
    out = scheduler.schedule()
    assert "producer" in out.num_scheduled_tokens
    assert producer.shared_prefix_boundary == 0


def _chunked_local_fork_scheduler(max_num_batched_tokens: int = 192) -> Scheduler:
    """A Mamba hybrid with a 256-token chunked-local attention group."""
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=64,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=64,
    )
    num_blocks = 512
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    vllm_config.num_hash_lookahead_tokens = 0
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["local"],
                chunked_local_layer(
                    AttentionSpec(
                        block_size=64,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                    attention_chunk_size=256,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=64,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=0,
                ),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    kv_cache_config.cache_hit_alignment_tokens = 64
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=64,
        hash_block_size=64,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def test_waiting_prefix_scan_skips_chunked_local_hybrids():
    """Chunked local attention nulls window-external blocks like SWA."""
    scheduler = _chunked_local_fork_scheduler(max_num_batched_tokens=64)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(64, sha256)
    producer = Request(
        "producer",
        list(range(224)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(128)) + [9000 + j for j in range(96)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    scheduler.add_request(producer)
    out = scheduler.schedule()
    scheduler.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[producer.request_id],
            sampled_token_ids=[[]],
        ),
    )
    scheduler.add_request(sibling)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"producer": 64}
    assert producer.shared_prefix_boundary == 0


def _fine_grained_fork_scheduler(
    max_num_batched_tokens: int = 192, prefill_checkpoint_alignment: int = 16
) -> Scheduler:
    """64-token pages, 16-token hashes and internal checkpoints."""
    model_config = ModelConfig(
        model="facebook/opt-125m",
        dtype="float16",
        seed=42,
        skip_tokenizer_init=True,
        max_model_len=2048,
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=4,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=2048,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
        scheduler_reserve_full_isl=False,
    )
    cache_config = CacheConfig(
        block_size=64,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=16,
        enable_mamba_shared_prefix_checkpoint=True,
    )
    num_blocks = 512
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    vllm_config.num_hash_lookahead_tokens = 0
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["attn"],
                AttentionSpec(
                    block_size=16,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=64,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=0,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=prefill_checkpoint_alignment,
                ),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=64,
        hash_block_size=16,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )


def test_last_page_fork_survives_fine_grained_internal_checkpoint():
    """A fork on the prompt's last full page must still publish its state."""
    scheduler = _fine_grained_fork_scheduler()
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    producer = Request(
        "producer",
        list(range(350)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    sibling = Request(
        "sibling",
        list(range(325)) + [9000 + j for j in range(25)],
        SamplingParams(max_tokens=1),
        None,
        block_hasher=hasher,
    )
    producer_chunks, sibling_chunks = _prefill_chunks(scheduler, producer, sibling)
    assert producer_chunks == [(0, 192), (192, 320), (320, 350)]
    assert sibling_chunks[0][0] == 320


def test_encoder_cap_keeps_the_alignment():
    """The second image waits for the encoder budget, 100 tokens into "b"."""
    scheduler = _aligned_scheduler(
        model="llava-hf/llava-1.5-7b-hf", max_num_batched_tokens=1024
    )
    scheduler.max_num_encoder_input_tokens = 100
    requests = create_requests(
        num_requests=2,
        num_tokens=400,
        mm_positions=[
            [PlaceholderRange(offset=0, length=100)],
            [PlaceholderRange(offset=100, length=100)],
        ],
    )
    _, chunks = _prefill_chunks(scheduler, *requests)
    assert chunks == [(0, 64), (64, 400)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_num_batched_tokens": 79}, "max_num_batched_tokens >= 80"),
        ({"long_prefill_token_threshold": 64}, "long_prefill_token_threshold"),
        ({"disable_chunked_mm_input": True}, "disable_chunked_mm_input"),
        ({"block_size": 48, "prefix_caching": True}, "Prefix caching every 48"),
    ],
)
def test_configs_that_would_stall_an_aligned_prefill_are_rejected(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _aligned_scheduler(**kwargs)
