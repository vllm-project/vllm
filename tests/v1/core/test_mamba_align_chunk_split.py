# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba "align" prefill chunk splitting (`_mamba_block_aligned_split`).

Invariant: slot `p` holds the state after exactly `(p + 1) * block_size` tokens.
State is written at chunk ends, so a chunk ending mid-block leaves its slot at
the wrong offset, and a later chunk crossing that boundary publishes it anyway.
Requests resuming from it then restore a truncated state (#43559).
"""

import contextlib
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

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
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import create_requests, create_scheduler, mamba_layer, new_kv_cache_group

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


def _prefill_chunks(
    scheduler, *requests, assert_progress: bool = False
) -> list[list[tuple[int, int]]]:
    """Run to the last request's first token; each request's prefill chunks."""
    for request in requests:
        scheduler.add_request(request)
    chunks: dict[str, list[tuple[int, int]]] = {r.request_id: [] for r in requests}
    for _ in range(50):
        if all(r.num_output_tokens for r in requests):
            return list(chunks.values())
        out = scheduler.schedule()
        if assert_progress:
            assert out.total_num_scheduled_tokens > 0, (
                f"scheduler made zero progress: {chunks}"
            )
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


def _make_grid_mamba_scheduler(
    model_config: ModelConfig,
    *,
    block_size: int,
    hash_block_size: int,
    prefill_checkpoint_alignment: int | None,
    prefill_chunk_alignment: int = 64,
    max_num_batched_tokens: int = 2048,
    max_num_seqs: int = 4,
    max_model_len: int = 8192,
    num_blocks: int = 128,
    long_prefill_token_threshold: int = 0,
    num_prefill_lookahead: int = 0,
    num_hash_lookahead_tokens: int = 0,
    enable_mamba_shared_prefix_checkpoint: bool = False,
    prefix_cache_retention_interval: int | None = 0,
    num_speculative_blocks: int = 0,
) -> Scheduler:
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        max_model_len=max_model_len,
        long_prefill_token_threshold=long_prefill_token_threshold,
        enable_chunked_prefill=True,
        is_encoder_decoder=model_config.is_encoder_decoder,
        watermark=0.0,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_match_unit=(hash_block_size if hash_block_size < block_size else None),
        enable_mamba_shared_prefix_checkpoint=enable_mamba_shared_prefix_checkpoint,
        prefix_cache_retention_interval=prefix_cache_retention_interval,
    )
    cache_config.num_gpu_blocks = num_blocks
    vllm_config = VllmConfig(
        scheduler_config=scheduler_config,
        model_config=model_config,
        cache_config=cache_config,
        parallel_config=ParallelConfig(),
    )
    if num_hash_lookahead_tokens:
        vllm_config.num_hash_lookahead_tokens = num_hash_lookahead_tokens
    ctx = (
        patch.object(
            VllmConfig,
            "num_prefill_lookahead_tokens",
            new_callable=PropertyMock,
            return_value=num_prefill_lookahead,
        )
        if num_prefill_lookahead
        else contextlib.nullcontext()
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["attn"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=block_size,
                        shapes=((1, 1),),
                        dtypes=(torch.float32,),
                    ),
                    enable_prefix_caching=True,
                    num_speculative_blocks=num_speculative_blocks,
                    num_prefill_checkpoint_blocks=1,
                    prefill_checkpoint_alignment=prefill_checkpoint_alignment,
                    prefill_chunk_alignment=prefill_chunk_alignment,
                ),
            ),
        ],
    )
    with ctx:
        return Scheduler(
            vllm_config=vllm_config,
            kv_cache_config=kv_cache_config,
            block_size=block_size,
            hash_block_size=hash_block_size,
            structured_output_manager=StructuredOutputManager(vllm_config),
        )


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


def test_aligned_prefill_validation_with_lookahead_and_indivisible_checkpoint(
    _opt_model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validation rejects indivisible checkpoint grids and lookahead-tight
    thresholds/budgets at Scheduler construction time."""
    # Indivisible grid: hash_block_size=64 is not divisible by checkpoint=512.
    with pytest.raises(ValueError, match="Prefix caching every 64"):
        _make_grid_mamba_scheduler(
            _opt_model_config,
            block_size=512,
            hash_block_size=64,
            prefill_checkpoint_alignment=512,
        )

    # With num_prefill_lookahead=4, long_prefill_token_threshold must be >= 67.
    with pytest.raises(ValueError, match="long_prefill_token_threshold"):
        _make_grid_mamba_scheduler(
            _opt_model_config,
            block_size=512,
            hash_block_size=512,
            prefill_checkpoint_alignment=64,
            long_prefill_token_threshold=66,
            num_prefill_lookahead=4,
        )
    _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=512,
        prefill_checkpoint_alignment=64,
        long_prefill_token_threshold=67,
        num_prefill_lookahead=4,
    )

    # With num_prefill_lookahead=4 and max_num_seqs=16, min budget is 64 + 3 + 15 = 82.
    monkeypatch.setattr(
        VllmConfig, "num_prefill_lookahead_tokens", property(lambda self: 4)
    )
    with pytest.raises(ValueError, match="max_num_batched_tokens >= 82"):
        _aligned_scheduler(max_num_batched_tokens=81, max_num_seqs=16)
    _aligned_scheduler(max_num_batched_tokens=82, max_num_seqs=16)


def test_valid_sub_block_and_fine_grained_mamba_configs_accepted(
    _opt_model_config: ModelConfig,
) -> None:
    """Valid configs with block_size > budget (sub-block stepping), default
    budget == block_size, long_prefill_token_threshold <= block_size, or
    fine-grained hash_block_size must be accepted and complete k*block_size + 1
    prompts without stalling."""
    # Sub-block stepping (e.g. block_size=576 > budget=512, max_num_seqs=2),
    # including k * block_size + 1 prompts (577, 1153).
    sub_block_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=576,
        hash_block_size=576,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        num_blocks=64,
    )
    for prompt_len in (577, 1153, 4096, 4130):
        (req,) = create_requests(
            num_requests=1,
            num_tokens=prompt_len,
            block_size=576,
            req_ids=[f"sub_{prompt_len}"],
        )
        (chunks,) = _prefill_chunks(sub_block_sched, req, assert_progress=True)
        assert all(end % 64 == 0 for _, end in chunks[:-1])
        assert chunks[-1][1] == prompt_len and chunks[-1][1] - chunks[-1][0] > 1

    # Sub-block mode with an unaligned per-step budget (e.g. max_num_batched_tokens
    # = 500 or budget=512 minus a concurrent decode) must still advance sub-block
    # on `prefill_chunk_alignment` instead of flooring to 0 on `cache_grid=576`.
    unaligned_sub_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=576,
        hash_block_size=576,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=500,
        max_num_seqs=2,
        num_blocks=64,
    )
    for prompt_len in (577, 4096):
        (unaligned_req,) = create_requests(
            num_requests=1,
            num_tokens=prompt_len,
            block_size=576,
            req_ids=[f"sub_unaligned_{prompt_len}"],
        )
        (unaligned_chunks,) = _prefill_chunks(
            unaligned_sub_sched, unaligned_req, assert_progress=True
        )
        assert all(end % 64 == 0 for _, end in unaligned_chunks[:-1])
        assert unaligned_chunks[-1][1] == prompt_len
        assert unaligned_chunks[-1][1] - unaligned_chunks[-1][0] > 1

    # Default budget == block_size with large max_num_seqs must not deadlock on
    # k * block_size + 1 prompts (2049, 4097).
    eq_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=2048,
        hash_block_size=2048,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=2048,
        max_num_seqs=256,
        num_blocks=32,
    )
    (eq_2049,) = create_requests(
        num_requests=1, num_tokens=2049, block_size=2048, req_ids=["eq_2049"]
    )
    assert _prefill_chunks(eq_sched, eq_2049, assert_progress=True) == [
        [(0, 1984), (1984, 2049)]
    ]
    (eq_4097,) = create_requests(
        num_requests=1, num_tokens=4097, block_size=2048, req_ids=["eq_4097"]
    )
    assert _prefill_chunks(eq_sched, eq_4097, assert_progress=True) == [
        [(0, 2048), (2048, 4032), (4032, 4097)]
    ]

    # long_prefill_token_threshold <= block_size (active with >= 2 requests)
    # must follow the same sub-block fallback consistently with
    # max_num_batched_tokens.
    lpt_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=512,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=2048,
        long_prefill_token_threshold=512,
        num_blocks=64,
    )
    lpt_reqs = create_requests(
        num_requests=2, num_tokens=513, block_size=512, req_ids=["lpt_a", "lpt_b"]
    )
    lpt_chunks_a, lpt_chunks_b = _prefill_chunks(
        lpt_sched, *lpt_reqs, assert_progress=True
    )
    assert lpt_chunks_a == [(0, 448), (448, 513)]
    assert lpt_chunks_b == [(0, 448), (448, 513)]

    # Fine-grained partial cache hit (hash_block_size=64 << block_size=1600)
    # with budget=512 must be accepted and complete a block_size + 1 prompt.
    fine_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=1600,
        hash_block_size=64,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        num_blocks=128,
    )
    (fine_req,) = create_requests(
        num_requests=1, num_tokens=1601, block_size=64, req_ids=["fine_1601"]
    )
    (fine_chunks,) = _prefill_chunks(fine_sched, fine_req, assert_progress=True)
    assert all(end % 64 == 0 for _, end in fine_chunks[:-1])
    assert fine_chunks[-1][1] == 1601 and fine_chunks[-1][1] - fine_chunks[-1][0] > 1


@pytest.mark.parametrize(
    ("block_size", "max_batched", "prompt_len", "expected_warm_cached"),
    [
        # budget == block_size: block 0 holds mid-block state@1984 and must NOT
        # be cached as state@2048.
        (2048, 2048, 2049, 0),
        # budget < block_size: block 0 holds state@512 (not cached), while on a
        # 2-block prompt block 0 is validly cached at 576 and block 1 is skipped.
        (576, 512, 577, 0),
        (576, 512, 1153, 576),
    ],
)
def test_tight_budget_sub_block_crossing_does_not_poison_mamba_cache(
    _opt_model_config: ModelConfig,
    block_size: int,
    max_batched: int,
    prompt_len: int,
    expected_warm_cached: int,
) -> None:
    """When a tight budget crosses the final block boundary from a mid-block
    offset, `_cache_partial_tail_block` must respect `_mid_block_states` so the
    mid-block slot is never published under the block-end hash."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=block_size,
        hash_block_size=block_size,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=max_batched,
        max_num_seqs=2,
        num_blocks=64,
    )
    mamba_mgr = next(
        m
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    )
    (cold,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        max_tokens=1,
        block_size=block_size,
        req_ids=["cold"],
        same_prompt=True,
    )
    scheduler.add_request(cold)
    state_at: dict[int, int] = {}
    for _ in range(50):
        if cold.is_finished():
            break
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens > 0
        end = cold.num_computed_tokens
        blocks = mamba_mgr.req_to_blocks["cold"]
        running_idx = cdiv(end, block_size) - 1
        if running_idx < len(blocks) and not blocks[running_idx].is_null:
            state_at[blocks[running_idx].block_id] = end
        for blk in blocks:
            if not blk.is_null and blk.block_hash is not None:
                assert state_at.get(blk.block_id) == blk.block_hash_num_tokens
        sampled = [[0] if end >= cold.num_tokens else []]
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=["cold"], sampled_token_ids=sampled)
        )
    assert cold.is_finished()

    # Follow-up request with identical prefix must only hit cleanly cached
    # boundaries, never the skipped mid-block slot.
    (warm,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        max_tokens=1,
        block_size=block_size,
        req_ids=["warm"],
        same_prompt=True,
    )
    _, num_cached, _ = scheduler.kv_cache_manager.get_computed_blocks(warm)
    assert num_cached == expected_warm_cached


@pytest.mark.parametrize(
    ("block_size", "max_batched", "prompt_len", "expected_chunks"),
    [
        # Default budget (2048) with block_size=512 > prefill_chunk_alignment=64.
        (512, 2048, 2049, [(0, 1536), (1536, 2049)]),
        # Non-power-of-two Mamba block_size=832 (13 * 64) with 2*832 + 1 prompt.
        (832, 1664, 1665, [(0, 832), (832, 1665)]),
    ],
)
def test_mamba_block_larger_than_prefill_alignment_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
    block_size: int,
    max_batched: int,
    prompt_len: int,
    expected_chunks: list[tuple[int, int]],
) -> None:
    """Backing off a `k * block_size + 1` prompt must land on a Mamba block
    boundary so the final chunk can still export an internal checkpoint."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = _aligned_scheduler(
        block_size=block_size,
        prefix_caching=True,
        max_num_batched_tokens=max_batched,
        max_model_len=4096,
        max_num_seqs=4,
        num_blocks=64,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=prompt_len, block_size=block_size, req_ids=["solo"]
    )
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert chunks == expected_chunks
    assert all(end % block_size == 0 and end % 64 == 0 for _, end in chunks[:-1])
    assert chunks[-1][1] - chunks[-1][0] > 1


def test_mamba_block_larger_than_alignment_concurrent_budget_defers_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A concurrent request leaving exactly one Mamba block of budget for a
    `block_size + 1` prompt defers it instead of advancing mid-block."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = _aligned_scheduler(
        block_size=512,
        prefix_caching=True,
        max_num_batched_tokens=8192,
        max_model_len=8192,
        max_num_seqs=4,
        num_blocks=64,
    )
    (blocker,) = create_requests(
        num_requests=1, num_tokens=7680, block_size=512, req_ids=["blocker"]
    )
    (victim,) = create_requests(
        num_requests=1, num_tokens=513, block_size=512, req_ids=["victim"]
    )
    _, victim_chunks = _prefill_chunks(scheduler, blocker, victim, assert_progress=True)
    assert victim_chunks == [(0, 513)]


@pytest.mark.parametrize("prompt_len", [65, 129, 513, 577, 2049])
def test_mamba_divisible_grid_checkpoint_all_prompt_lengths(
    _opt_model_config: ModelConfig,
    prompt_len: int,
) -> None:
    """Divisible fine-grained grid (hash_block_size=128, checkpoint=128,
    block_size=512, alignment=64) completes across all tail remainders."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=2048,
        num_blocks=128,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        block_size=128,
        req_ids=[f"grid_{prompt_len}"],
    )
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert all(end % 128 == 0 for _, end in chunks[:-1])
    assert chunks[-1][1] == prompt_len and chunks[-1][1] - chunks[-1][0] > 1


def test_mamba_divisible_grid_partial_prefix_hit_no_deadlock(
    _opt_model_config: ModelConfig,
) -> None:
    """Resuming from a mid-block partial prefix hit (start=128) on a 513-token
    prompt under budget contention completes without stalling."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=1024,
        num_blocks=128,
    )
    (seed,) = create_requests(
        num_requests=1,
        num_tokens=129,
        block_size=128,
        req_ids=["seed"],
        same_prompt=True,
    )
    _prefill_chunks(scheduler, seed, assert_progress=True)
    scheduler.finish_requests(seed.request_id, RequestStatus.FINISHED_STOPPED)

    # Blocker consumes 640 tokens, leaving 384 so 128 + 384 = 512 == 513 - 1.
    (blocker,) = create_requests(
        num_requests=1, num_tokens=640, block_size=128, req_ids=["blocker"]
    )
    (victim,) = create_requests(
        num_requests=1,
        num_tokens=513,
        block_size=128,
        req_ids=["victim"],
        same_prompt=True,
    )
    _, victim_chunks = _prefill_chunks(scheduler, blocker, victim, assert_progress=True)
    assert victim_chunks[0][0] == 128
    assert (
        victim_chunks[-1][1] == 513 and victim_chunks[-1][1] - victim_chunks[-1][0] > 1
    )


def test_mamba_encoder_cap_on_alignment_boundary_off_mamba_grid_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An encoder cap landing on a prefill_chunk_alignment multiple (128) off
    the Mamba block grid (512) must snap to the Mamba grid rather than
    advancing mid-block and deadlocking on step 2."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = _aligned_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=512,
        prefix_caching=True,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        max_num_seqs=4,
        num_blocks=64,
    )
    scheduler.max_num_encoder_input_tokens = 100
    requests = create_requests(
        num_requests=2,
        num_tokens=513,
        block_size=512,
        mm_positions=[
            [PlaceholderRange(offset=0, length=100)],
            [PlaceholderRange(offset=128, length=100)],
        ],
    )
    chunks_a, chunks_b = _prefill_chunks(scheduler, *requests, assert_progress=True)
    assert chunks_a == [(0, 513)]
    assert chunks_b == [(0, 513)]


@pytest.mark.parametrize("remainder", [1, 2, 3])
def test_mamba_block_alignment_with_mtp_prefill_lookahead_no_deadlock(
    _opt_model_config: ModelConfig,
    remainder: int,
) -> None:
    """Lookahead clipping on `k * block_size + r` prompts (`r < lookahead`)
    must snap to the Mamba checkpoint grid across all remainders."""
    prompt_len = 2048 + remainder
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=512,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=2048,
        num_prefill_lookahead=4,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        block_size=512,
        req_ids=[f"mtp_{remainder}"],
    )
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert chunks == [(0, 1536), (1536, prompt_len)]

    # Fine-grained partial cache hit + MTP lookahead must also avoid landing
    # mid-block at prompt_checkpoint right before a forbidden block boundary.
    fine_sched = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=2048,
        num_prefill_lookahead=4,
    )
    (fine_req,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        block_size=128,
        req_ids=[f"mtp_fine_{remainder}"],
    )
    (fine_chunks,) = _prefill_chunks(fine_sched, fine_req, assert_progress=True)
    assert all(end % 128 == 0 for _, end in fine_chunks[:-1])
    assert fine_chunks[-1][1] == prompt_len
    assert fine_chunks[-1][1] - fine_chunks[-1][0] >= 4


@pytest.mark.parametrize(
    ("prompt_len", "output_len", "hash_block_size", "max_batched"),
    [
        (100, 1949, 64, 2048),
        (1000, 1049, 128, 1024),
    ],
)
def test_mamba_partial_cache_hit_resumed_request_no_deadlock(
    _opt_model_config: ModelConfig,
    prompt_len: int,
    output_len: int,
    hash_block_size: int,
    max_batched: int,
) -> None:
    """Preempted/resumed requests replaying output tokens past `num_prompt_tokens`
    still have `last_cache_pos` ahead of a mid-block offset and must complete
    without backing off to `prompt_ckpt - cache_grid`."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=hash_block_size,
        prefill_checkpoint_alignment=hash_block_size,
        max_num_batched_tokens=max_batched,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        max_tokens=output_len + 1,
        block_size=hash_block_size,
        req_ids=[f"resumed_{prompt_len}_{hash_block_size}"],
    )
    request.append_output_token_ids([1] * output_len)
    assert request.num_computed_tokens == 0
    total_tokens = prompt_len + output_len
    assert request.num_tokens == total_tokens

    scheduler.add_request(request)
    chunks: list[tuple[int, int]] = []
    for _ in range(50):
        if request.num_output_tokens > output_len:
            break
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens > 0, (
            f"resumed request deadlocked: {chunks}"
        )
        scheduled = out.num_scheduled_tokens[request.request_id]
        end = request.num_computed_tokens
        chunks.append((end - scheduled, end))
        sampled = [[0] if end >= request.num_tokens else []]
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=sampled),
        )
    assert request.num_output_tokens == output_len + 1
    assert all(end % hash_block_size == 0 for _, end in chunks[:-1]), chunks
    assert chunks[-1][1] == total_tokens and chunks[-1][1] - chunks[-1][0] > 1


@pytest.mark.parametrize("max_batched", [512, 256])
def test_mamba_partial_cache_hit_tail_boundary_with_hash_lookahead_no_deadlock(
    _opt_model_config: ModelConfig,
    max_batched: int,
) -> None:
    """Even when `_mamba_block_aligned_split` itself stops at `tail_boundary ==
    prompt_ckpt` (without alignment or lookahead clipping in
    `_clip_prefill_chunk_end`), a mid-block stop right before a forbidden tail
    block boundary must back off when a checkpointed final chunk fits in the
    budget (512) and otherwise cross cleanly without deadlocking (256)."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=max_batched,
        num_prefill_lookahead=4,
        num_hash_lookahead_tokens=3,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=2050,
        block_size=128,
        req_ids=[f"tail_hash_lookahead_{max_batched}"],
    )
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert all(end % 128 == 0 for _, end in chunks[:-1]), chunks
    assert chunks[-1][1] == 2050 and chunks[-1][1] - chunks[-1][0] >= 4


def test_mamba_shared_prefix_junction_in_forbidden_tail_no_deadlock(
    _opt_model_config: ModelConfig,
) -> None:
    """A shared-prefix junction inside the forbidden tail window (e.g. 2048 on
    a 2049-token prompt) must not cause `_mamba_block_aligned_split` and
    `_clip_prefill_chunk_end` to deadlock."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=512,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=2048,
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=2049, block_size=512, req_ids=["spb_2049"]
    )
    request.shared_prefix_boundary = 2048
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert chunks == [(0, 1536), (1536, 2049)]


@pytest.mark.parametrize("second_offset", [128, 100])
@pytest.mark.parametrize("prompt_len", [600, 513])
def test_solo_multimodal_two_images_in_same_mamba_block_no_deadlock(
    monkeypatch: pytest.MonkeyPatch,
    second_offset: int,
    prompt_len: int,
) -> None:
    """A solo multimodal request with two images inside the same Mamba block
    must advance sub-block when the encoder budget caps it, without deadlocking
    or poisoning Mamba prefix-cache entries."""
    monkeypatch.setenv("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "1")
    scheduler = _aligned_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        block_size=512,
        prefix_caching=True,
        max_num_batched_tokens=2048,
        max_model_len=4096,
        max_num_seqs=4,
        num_blocks=64,
    )
    scheduler.max_num_encoder_input_tokens = 100
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        max_tokens=1,
        block_size=512,
        mm_positions=[
            [
                PlaceholderRange(offset=0, length=100),
                PlaceholderRange(offset=second_offset, length=100),
            ]
        ],
        same_prompt=True,
    )
    mamba_mgr = next(
        m
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    )
    scheduler.add_request(request)
    chunks: list[tuple[int, int]] = []
    state_at: dict[int, int] = {}
    for _ in range(50):
        if request.is_finished():
            break
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens > 0, (
            f"solo multimodal deadlocked: {chunks}"
        )
        n = out.num_scheduled_tokens[request.request_id]
        end = request.num_computed_tokens
        chunks.append((end - n, end))
        blocks = mamba_mgr.req_to_blocks[request.request_id]
        running_idx = cdiv(end, 512) - 1
        if running_idx < len(blocks) and not blocks[running_idx].is_null:
            state_at[blocks[running_idx].block_id] = end
        for blk in blocks:
            if not blk.is_null and blk.block_hash is not None:
                assert state_at.get(blk.block_id) == blk.block_hash_num_tokens
        sampled = [[0] if end >= request.num_tokens else []]
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(req_ids=[request.request_id], sampled_token_ids=sampled),
        )
    assert request.is_finished()
    assert all(end % 64 == 0 for _, end in chunks[:-1]), chunks
    assert chunks[-1][1] == prompt_len and chunks[-1][1] - chunks[-1][0] > 1


@pytest.mark.parametrize(
    ("max_batched", "hash_lookahead", "prefill_lookahead", "prompt_len"),
    [
        (320, 2, 0, 513),
        (320, 2, 0, 514),
        (320, 3, 4, 513),
        (320, 3, 4, 514),
        (448, 0, 0, 513),
    ],
)
def test_mamba_partial_cache_hit_non_grid_sub_block_budgets_and_unaligned_start(
    _opt_model_config: ModelConfig,
    max_batched: int,
    hash_lookahead: int,
    prefill_lookahead: int,
    prompt_len: int,
) -> None:
    """Under `mamba_partial_cache_hit`, budgets that are multiples of
    `prefill_chunk_alignment` (64) but not `cache_grid` (128) must snap onto
    `cache_grid` when `can_checkpoint_tail` holds (preserving checkpoints, e.g.
    `budget=448`), and an unaligned mid-block start must not back up behind
    `num_computed_tokens`."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=max_batched,
        num_prefill_lookahead=prefill_lookahead,
        num_hash_lookahead_tokens=hash_lookahead,
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt_len,
        block_size=128,
        req_ids=[f"subgrid_{max_batched}_{prompt_len}"],
        same_prompt=True,
    )
    if max_batched == 448 and prompt_len == 513:
        # Verify both cache_grid-aligned stepping and internal checkpoint export.
        scheduler.add_request(request)
        chunks: list[tuple[int, int]] = []
        saw_checkpoint = False
        for _ in range(20):
            if request.num_output_tokens > 0:
                break
            out = scheduler.schedule()
            assert out.total_num_scheduled_tokens > 0
            n = out.num_scheduled_tokens[request.request_id]
            end = request.num_computed_tokens
            chunks.append((end - n, end))
            if out.mamba_prefill_checkpoints:
                saw_checkpoint = True
            sampled = [[0] if end >= request.num_tokens else []]
            scheduler.update_from_output(
                out,
                ModelRunnerOutput(
                    req_ids=[request.request_id], sampled_token_ids=sampled
                ),
            )
        assert chunks == [(0, 384), (384, 513)]
        assert saw_checkpoint
    else:
        (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
        assert all(end % 128 == 0 for _, end in chunks[:-1]), chunks
        assert chunks[-1][1] == prompt_len
        assert chunks[-1][1] - chunks[-1][0] >= max(2, prefill_lookahead)

    # Unaligned start (320 % 128 != 0) with budget=2048 must advance without
    # backing up behind `num_computed_tokens`.
    if max_batched == 320 and hash_lookahead == 2 and prompt_len == 513:
        unaligned_sched = _make_grid_mamba_scheduler(
            _opt_model_config,
            block_size=512,
            hash_block_size=128,
            prefill_checkpoint_alignment=128,
            max_num_batched_tokens=2048,
            num_hash_lookahead_tokens=2,
        )
        (unaligned_req,) = create_requests(
            num_requests=1, num_tokens=513, block_size=128, req_ids=["unaligned_320"]
        )
        unaligned_req.num_computed_tokens = 320
        (unaligned_chunks,) = _prefill_chunks(
            unaligned_sched, unaligned_req, assert_progress=True
        )
        assert unaligned_chunks[-1][1] == 513


def test_mamba_shared_prefix_checkpoint_at_prompt_ckpt_no_deadlock(
    _opt_model_config: ModelConfig,
) -> None:
    """With `enable_mamba_shared_prefix_checkpoint=True` and
    `mamba_partial_cache_hit=True`, a shared-prefix junction equal to
    `prompt_checkpoint` (384) right before a forbidden tail block boundary (512
    on a 513-token prompt with `num_hash_lookahead_tokens=2`) must not ping-pong
    between `_mamba_block_aligned_split` and `_clip_prefill_chunk_end`."""
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=512,
        hash_block_size=128,
        prefill_checkpoint_alignment=128,
        max_num_batched_tokens=2048,
        num_hash_lookahead_tokens=2,
        enable_mamba_shared_prefix_checkpoint=True,
    )
    assert scheduler.mamba_shared_prefix_checkpoint is True
    (request,) = create_requests(
        num_requests=1, num_tokens=513, block_size=128, req_ids=["marconi_384"]
    )
    request.shared_prefix_boundary = 384
    (chunks,) = _prefill_chunks(scheduler, request, assert_progress=True)
    assert all(end % 128 == 0 for _, end in chunks[:-1]), chunks
    assert chunks[-1][1] == 513 and chunks[-1][1] - chunks[-1][0] > 1


@pytest.mark.parametrize(
    ("retention_interval", "num_speculative_blocks"),
    [(0, 0), (0, 3), (None, 3)],
)
def test_tight_budget_crossing_non_poisoning_with_retention_and_spec_blocks(
    _opt_model_config: ModelConfig,
    retention_interval: int | None,
    num_speculative_blocks: int,
) -> None:
    """Tight-budget mid-block crossings with `prefix_cache_retention_interval=0`
    (`cache_blocks_on_free`) and `num_speculative_blocks=3` must neither
    deadlock nor cache mid-block states on step commit or request free."""
    block_size = 576
    scheduler = _make_grid_mamba_scheduler(
        _opt_model_config,
        block_size=block_size,
        hash_block_size=block_size,
        prefill_checkpoint_alignment=64,
        max_num_batched_tokens=512,
        max_num_seqs=2,
        num_blocks=64,
        prefix_cache_retention_interval=retention_interval,
        num_speculative_blocks=num_speculative_blocks,
    )
    mamba_mgr = next(
        m
        for m in scheduler.kv_cache_manager.coordinator.single_type_managers
        if isinstance(m, MambaManager)
    )
    (cold,) = create_requests(
        num_requests=1,
        num_tokens=577,
        max_tokens=3,
        block_size=block_size,
        req_ids=["spec_cold"],
        same_prompt=True,
    )
    scheduler.add_request(cold)
    state_at: dict[int, int] = {}
    for _ in range(20):
        if cold.is_finished():
            break
        out = scheduler.schedule()
        assert out.total_num_scheduled_tokens > 0
        end = cold.num_computed_tokens
        blocks = mamba_mgr.req_to_blocks["spec_cold"]
        running_idx = cdiv(end, block_size) - 1
        if running_idx < len(blocks) and not blocks[running_idx].is_null:
            state_at[blocks[running_idx].block_id] = end
        for blk in blocks:
            if not blk.is_null and blk.block_hash is not None:
                assert state_at.get(blk.block_id) == blk.block_hash_num_tokens
        sampled = [[0] if end >= cold.num_tokens else []]
        scheduler.update_from_output(
            out, ModelRunnerOutput(req_ids=["spec_cold"], sampled_token_ids=sampled)
        )
    assert cold.is_finished()

    # After decode and `cache_blocks_on_free`, block 0 (mid-block state@512)
    # must still not be cached as state@576.
    (warm,) = create_requests(
        num_requests=1,
        num_tokens=577,
        max_tokens=1,
        block_size=block_size,
        req_ids=["spec_warm"],
        same_prompt=True,
    )
    _, num_cached, _ = scheduler.kv_cache_manager.get_computed_blocks(warm)
    assert num_cached == 0
