# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serving-shape warmup (full-budget mixed steps, a token-count ladder;
`KernelConfig.serving_shape_warmup`)."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config.kernel import KernelConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.gpu import warmup

pytestmark = pytest.mark.cpu_test

BUDGET = 8192


def _group(block_size: int = 64, dcp_sharded: bool = False, name: str = "layer"):
    return new_kv_cache_group(
        [name],
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=1,
            dtype=torch.float16,
            dcp_sharded=dcp_sharded,
        ),
    )


def _runner(
    dp_rank=0,
    num_spec=2,
    max_num_seqs=256,
    max_model_len=131072,
    num_blocks=100000,
    kv_cache_groups=None,
    dcp_size=1,
    budget=BUDGET,
    draft_slots=0,
):
    if kv_cache_groups is None:
        kv_cache_groups = [_group()]
    return SimpleNamespace(
        is_pooling_model=False,
        is_encoder_decoder=False,
        max_num_reqs=max_num_seqs,
        max_num_tokens=budget,
        decode_query_len=num_spec + 1,
        num_speculative_steps=num_spec,
        speculative_config=(
            SimpleNamespace(max_num_new_slots_for_drafting=draft_slots)
            if num_spec
            else None
        ),
        speculator=None,
        max_model_len=max_model_len,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
        model_config=SimpleNamespace(get_vocab_size=lambda: 163840),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=kv_cache_groups, num_blocks=num_blocks
        ),
        vllm_config=SimpleNamespace(
            num_lookahead_tokens=num_spec,
            num_scheduled_spec_tokens=num_spec,
            is_mm_encoder_only=False,
            cache_config=SimpleNamespace(enable_prefix_caching=False),
            parallel_config=SimpleNamespace(
                data_parallel_rank=dp_rank, decode_context_parallel_size=dcp_size
            ),
        ),
        model_state=SimpleNamespace(max_encoder_len=0),
        kv_connector=SimpleNamespace(set_disabled=lambda disabled: None),
        kv_block_zeroer=None,
        extensible_kv_cache=None,
    )


@pytest.fixture(autouse=True)
def _no_sync(monkeypatch):
    monkeypatch.setattr(warmup.torch.accelerator, "synchronize", lambda: None)


def _run(runner, variant):
    steps: list[SchedulerOutput] = []
    assert warmup.run_serving_shape_warmup(
        runner, steps.append, lambda grammar_output: None, variant
    )
    return steps


@pytest.mark.parametrize("variant", [0, 1, 2])
def test_steps_fill_the_budget_with_mixed_rows(variant):
    runner = _runner()
    step1, step2, step3, cleanup = _run(runner, variant)
    for step in (step1, step2, step3):
        assert step.total_num_scheduled_tokens <= BUDGET
        assert step.total_num_scheduled_tokens == sum(
            step.num_scheduled_tokens.values()
        )
    num_decodes = len(step1.scheduled_new_reqs)
    assert num_decodes > 1
    # Step 2: spec-decode rows + a fresh prompt chunk longer than DSA top-k.
    (long_req,) = step2.scheduled_new_reqs
    assert long_req.num_computed_tokens == 0
    first = step2.num_scheduled_tokens[long_req.req_id]
    assert first > 2048
    assert len(step2.scheduled_spec_decode_tokens) == num_decodes
    # Step 3: the prompt continues over its first chunk, plus a cache hit.
    cached = step3.scheduled_cached_reqs
    assert long_req.req_id in cached.req_ids
    assert cached.num_computed_tokens[cached.req_ids.index(long_req.req_id)] == first
    (hit,) = step3.scheduled_new_reqs
    assert hit.num_computed_tokens > 2048
    assert cleanup.finished_req_ids == {*step3.num_scheduled_tokens}
    if variant == 0:
        # The cache hit's new token is held back for step 3.
        assert step2.total_num_scheduled_tokens == BUDGET - 1
        assert step3.total_num_scheduled_tokens == BUDGET


def test_steps_leave_room_for_draft_slots():
    """Steps the scheduler could not schedule (the drafter's extra input slot
    per request beyond the token budget) are never built."""
    slots = 1
    runner = _runner(draft_slots=slots)
    for variant in range(warmup.NUM_SERVING_WARMUP_VARIANTS + 1):
        for step in _run(runner, variant)[:3]:
            num_reqs = len(step.num_scheduled_tokens)
            assert step.total_num_scheduled_tokens + num_reqs * slots <= BUDGET


def test_ladder_steps_cover_every_token_count_octave():
    """Small serving steps (65 tokens up to the budget, single-sequence prefills
    among them) run at startup in every power-of-two octave, so kernels that
    pick a tile or a specialization by token or sequence count do not compile
    in the first small mixed serving step. Same shapes on every DP rank."""
    runner = _runner()
    ladder = warmup._serving_ladder_shapes(runner)
    assert ladder == warmup._serving_ladder_shapes(_runner(dp_rank=3))
    totals, single = [], []
    for i, shapes in enumerate(ladder):
        steps: list[SchedulerOutput] = []
        assert warmup.run_serving_shape_warmup(
            runner, steps.append, lambda grammar_output: None, 100 + i, ladder=shapes
        )
        step1, step2, step3, cleanup = steps
        assert len(step1.scheduled_new_reqs) == 1
        single.append(step1.total_num_scheduled_tokens)
        for step in (step1, step2, step3):
            assert step.total_num_scheduled_tokens <= BUDGET
            totals.append(step.total_num_scheduled_tokens)
        assert cleanup.finished_req_ids == {*step3.num_scheduled_tokens}
    for k in range(6, BUDGET.bit_length() - 1):
        assert any(2**k < t <= 2 ** (k + 1) for t in totals), k
    assert min(single) <= 128 and max(single) > BUDGET // 4


@pytest.mark.parametrize("max_num_seqs", [1, 2])
def test_no_ladder_below_three_requests_per_step(max_num_seqs):
    """Each ladder set runs a decode request, a prompt and a cache hit
    together: a server limited to fewer requests per step gets none."""
    assert warmup._serving_ladder_shapes(_runner(max_num_seqs=max_num_seqs)) == []


def test_skips_when_model_len_is_too_short():
    runner = _runner(max_model_len=4)
    assert not warmup.run_serving_shape_warmup(
        runner, lambda out: None, lambda grammar_output: None, 0
    )


def _full_blocks(runner) -> int:
    shapes = warmup._serving_step_shapes(runner, 0)
    return warmup._serving_step_blocks(runner, shapes)[0]


@pytest.mark.parametrize("dp_rank", [0, 3])
def test_small_kv_pool_shrinks_the_decode_batch_instead_of_skipping(dp_rank):
    """A decode server whose KV pool holds fewer warmup requests than
    max_num_seqs still runs every variant, with a smaller decode batch."""
    full = _full_blocks(_runner(dp_rank=dp_rank))
    runner = _runner(dp_rank=dp_rank, num_blocks=full - 50)
    full_decodes = warmup._serving_step_shapes(runner, 0)[0]
    cap = warmup._serving_decode_cap(runner)
    assert cap is not None and 1 <= cap < full_decodes
    for variant in range(warmup.NUM_SERVING_WARMUP_VARIANTS):
        steps = _run(runner, variant)
        num_decodes = len(steps[0].scheduled_new_reqs)
        assert 1 <= num_decodes <= cap
        shapes = warmup._serving_step_shapes(runner, variant, cap)
        required = warmup._serving_step_blocks(runner, shapes)[0]
        assert required < runner.kv_cache_config.num_blocks


def test_kv_pool_too_small_for_one_request_fails_startup():
    runner = _runner(num_blocks=8)
    with pytest.raises(RuntimeError, match="cannot fit one decode request"):
        warmup.run_serving_shape_warmup(
            runner, lambda out: None, lambda grammar_output: None, 0
        )


def test_block_ids_are_distinct_and_never_the_null_block():
    runner = _runner(kv_cache_groups=[_group(name="a"), _group(name="b")])
    for variant in range(warmup.NUM_SERVING_WARMUP_VARIANTS + 1):
        seen: set[int] = set()
        for step in _run(runner, variant)[:3]:
            for req in step.scheduled_new_reqs:
                for ids in req.block_ids:
                    assert 0 not in ids
                    assert not seen & set(ids)
                    seen.update(ids)


def _held_blocks_per_request(steps: list[SchedulerOutput]) -> dict[str, list[int]]:
    """Most blocks each request holds per KV group over the steps, as the
    worker's block table accumulates them."""
    held: dict[str, list[int]] = {}
    peak: dict[str, list[int]] = {}
    for step in steps:
        for new_req in step.scheduled_new_reqs:
            held[new_req.req_id] = [len(ids) for ids in new_req.block_ids]
        cached = step.scheduled_cached_reqs
        for req_id, new_block_ids in zip(cached.req_ids, cached.new_block_ids):
            if new_block_ids is not None:
                held[req_id] = [
                    n + len(ids) for n, ids in zip(held[req_id], new_block_ids)
                ]
        for req_id, counts in held.items():
            peak[req_id] = [max(a, b) for a, b in zip(peak.get(req_id, counts), counts)]
    return peak


@pytest.mark.parametrize(
    ("block_size", "max_model_len", "budget"),
    [
        # A DCP4 decode with 4096-token attention blocks and max_model_len
        # 16384 has one block per row; a 2045 + 3067-token ladder set counted
        # in unsharded blocks took two.
        (4096, 16384, 4096),
        (64, 4096, BUDGET),
    ],
)
def test_dcp_sharded_groups_fit_the_block_table_rows(
    block_size, max_model_len, budget
):
    """Every warmup step set must fit the worker's block-table rows. A
    DCP-sharded group's block holds `block_size * dcp` tokens of a request
    (the scheduler allocates so, and the rows are
    `cdiv(max_model_len, block_size * dcp)` wide)."""
    dcp = 4
    runner = _runner(
        num_spec=3,
        max_num_seqs=96,
        max_model_len=max_model_len,
        kv_cache_groups=[
            _group(block_size, dcp_sharded=True, name="sharded"),
            _group(block_size, dcp_sharded=False, name="replicated"),
        ],
        dcp_size=dcp,
        budget=budget,
    )
    row_capacity = [
        cdiv(max_model_len, block_size * dcp),
        cdiv(max_model_len, block_size),
    ]
    step_sets = [
        dict(ladder=shapes) for shapes in warmup._serving_ladder_shapes(runner)
    ] + [dict() for _ in range(warmup.NUM_SERVING_WARMUP_VARIANTS + 1)]
    assert len(step_sets) > warmup.NUM_SERVING_WARMUP_VARIANTS + 1
    longest = 0
    for i, kwargs in enumerate(step_sets):
        steps: list[SchedulerOutput] = []
        if not warmup.run_serving_shape_warmup(
            runner, steps.append, lambda grammar_output: None, 100 + i, **kwargs
        ):
            continue
        for req_id, held in _held_blocks_per_request(steps).items():
            longest = max(longest, held[1])
            for group, (n, cap) in enumerate(zip(held, row_capacity)):
                assert n <= cap, (
                    f"step set {i}: request {req_id} holds {n} blocks of group "
                    f"{group}, the block-table row holds {cap}"
                )
    # The ladder reaches prompts longer than one unsharded block.
    assert longest > 1


def test_kernel_config_defaults_are_stock():
    config = KernelConfig()
    assert config.serving_shape_warmup is False
    assert config.enable_cutedsl_linear_tactic_warmup is False


def _slot_group(slots: int, name: str = "draft"):
    group = _group(block_size=16, name=name)
    group.blocks_per_pool_block = slots
    return group


def test_slot_packed_group_is_charged_in_pool_blocks():
    """A slot-packed group's blocks cost cdiv(count, S) pool blocks, not
    count; unpacked groups are charged as before."""
    flat = _runner(kv_cache_groups=[_group(name="a"), _slot_group(1)])
    packed = _runner(kv_cache_groups=[_group(name="a"), _slot_group(4)])
    shapes = warmup._serving_step_shapes(flat, 0)
    flat_required, flat_per_decode = warmup._serving_step_blocks(flat, shapes)
    required, per_decode = warmup._serving_step_blocks(packed, shapes)
    # A decode request holds one block per group (no spec tokens: 4 tokens), so
    # packing cannot lower its charge; the prefill steps' blocks drop.
    assert required < flat_required and per_decode <= flat_per_decode
    blocks = warmup._ServingBlocks(packed)
    counts = blocks.counts(1000)
    assert blocks.num_blocks(1000) == counts[0] + cdiv(counts[1], 4)


def test_slot_packed_rows_are_distinct_and_never_the_null_block():
    slots = 4
    runner = _runner(kv_cache_groups=[_group(name="a"), _slot_group(slots)])
    for variant in range(warmup.NUM_SERVING_WARMUP_VARIANTS + 1):
        seen: set[int] = set()
        for step in _run(runner, variant)[:3]:
            for req in step.scheduled_new_reqs:
                pool_ids, slot_ids = req.block_ids
                rows = set(pool_ids) | {i // slots for i in slot_ids}
                assert 0 not in rows
                assert not seen & rows
                seen.update(rows)


def test_unpacked_warmup_block_ids_are_unchanged():
    """Without slot-packed groups, ids are handed out one per pool block in
    group order, as before."""
    runner = _runner(kv_cache_groups=[_group(name="a"), _group(name="b")])
    blocks = warmup._ServingBlocks(runner)
    blocks.counts = lambda num_tokens: [2, 3] if num_tokens else [0, 1]
    assert blocks.alloc(1) == ([1, 2], [3, 4, 5])
    assert blocks.alloc(0) == ([], [6])
    assert blocks.num_used_device_blocks() == 7
