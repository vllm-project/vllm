# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Out-of-window block frees vs in-flight GPU steps.

With async scheduling / PP, `num_computed_tokens` optimistically includes
tokens of unprocessed steps whose attention windows still read the blocks
just below the optimistic boundary (and rejected spec tokens can roll it
back), so `allocate_slots` frees on the processed-token basis:
`num_computed_tokens - num_in_flight_tokens`.
"""

from typing import cast

import pytest
import torch

from vllm.config import ModelConfig, ParallelConfig, SpeculativeConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    DFlashSlidingWindowManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

NUM_PROMPT_TOKENS = 100
BLOCK_SIZE = 16
SLIDING_WINDOW = 16
# Tokens 0..84 are outside the window of the next token to compute
# (100 - 16 + 1 = 85), i.e. 5 full blocks.
NUM_OUT_OF_WINDOW_BLOCKS = 85 // BLOCK_SIZE
# Chunked-local skips whole chunks left of the current one:
# (100 // 32) * 32 = 96 settled tokens -> 6 full blocks.
CHUNK_SIZE = 32
NUM_OUT_OF_CHUNK_BLOCKS = (NUM_PROMPT_TOKENS // CHUNK_SIZE) * CHUNK_SIZE // BLOCK_SIZE


def _make_model_runner_output(
    scheduler_output: SchedulerOutput,
    token_id: int = 0,
    *,
    sampled_token_ids: list[list[int]] | None = None,
) -> ModelRunnerOutput:
    req_ids = list(scheduler_output.num_scheduled_tokens.keys())
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=(
            [[token_id] for _ in req_ids]
            if sampled_token_ids is None
            else sampled_token_ids
        ),
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _create_swa_scheduler(async_scheduling: bool):
    return create_scheduler(
        block_size=BLOCK_SIZE,
        async_scheduling=async_scheduling,
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=SLIDING_WINDOW,
        ),
    )


def _create_chunked_scheduler(async_scheduling: bool):
    return create_scheduler(
        block_size=BLOCK_SIZE,
        async_scheduling=async_scheduling,
        kv_cache_layer_config=ChunkedLocalAttentionManager.layer_config(
            AttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            attention_chunk_size=CHUNK_SIZE,
        ),
    )


def _num_null_blocks(scheduler, request_id: str) -> int:
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    null_block = manager._null_block
    return sum(1 for b in manager.req_to_blocks[request_id] if b is null_block)


def test_num_in_flight_tokens_accounting():
    scheduler = create_scheduler(async_scheduling=True)
    request = create_requests(num_requests=1, num_tokens=NUM_PROMPT_TOKENS)[0]
    scheduler.add_request(request)

    out0 = scheduler.schedule()
    assert request.num_in_flight_tokens == NUM_PROMPT_TOKENS
    # Async: decode scheduled before the prefill output is processed.
    out1 = scheduler.schedule()
    assert request.num_in_flight_tokens == NUM_PROMPT_TOKENS + 1

    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert request.num_in_flight_tokens == 1
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    assert request.num_in_flight_tokens == 0


def test_swa_free_waits_for_in_flight_step():
    """Async: out-of-window blocks stay allocated until the step that still
    reads them has been processed."""
    scheduler = _create_swa_scheduler(async_scheduling=True)
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    req_id = request.request_id
    block_pool = scheduler.kv_cache_manager.block_pool

    out0 = scheduler.schedule()  # prefill, in flight from here on
    free_after_prefill = block_pool.get_num_free_blocks()

    # Decode scheduled while the prefill still reads the out-of-window blocks:
    # they must not be freed yet.
    out1 = scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == 0
    assert block_pool.get_num_free_blocks() == free_after_prefill

    # Prefill output processed; the next allocate frees the out-of-window
    # blocks.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_WINDOW_BLOCKS
    assert (
        block_pool.get_num_free_blocks()
        == free_after_prefill + NUM_OUT_OF_WINDOW_BLOCKS
    )
    # Not double-freed on the following steps.
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_WINDOW_BLOCKS


def test_swa_free_immediate_when_sync():
    """Sync: no in-flight step at schedule time, frees happen at the first
    decode allocation as before."""
    scheduler = _create_swa_scheduler(async_scheduling=False)
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    req_id = request.request_id

    out0 = scheduler.schedule()
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    assert request.num_in_flight_tokens == 0

    scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_WINDOW_BLOCKS


def test_swa_admission_cap_accounts_for_overlapping_batches():
    config = SlidingWindowManager.config(sliding_window=1024)
    base = SlidingWindowManager.max_admission_blocks(
        config, 16, max_in_flight_tokens=1024, max_model_len=16384
    )
    # (1024 - 1 + 1024) tokens -> 128 blocks, +1 for window misalignment.
    assert base == 129
    overlapped = SlidingWindowManager.max_admission_blocks(
        config, 16, max_in_flight_tokens=2 * 1024, max_model_len=16384
    )
    # One extra in-flight chunk is held back: (1024 - 1 + 2 * 1024) tokens.
    assert overlapped == 193


def test_chunked_local_free_waits_for_in_flight_step():
    """Chunked-local attention frees whole chunks left of the current one, and
    is exposed to the same load-WAR: with async scheduling those chunks must
    stay allocated until the in-flight step that still reads them settles."""
    scheduler = _create_chunked_scheduler(async_scheduling=True)
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    req_id = request.request_id
    block_pool = scheduler.kv_cache_manager.block_pool

    out0 = scheduler.schedule()  # prefill, in flight from here on
    free_after_prefill = block_pool.get_num_free_blocks()

    # Decode scheduled while the prefill still reads the out-of-chunk blocks.
    out1 = scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == 0
    assert block_pool.get_num_free_blocks() == free_after_prefill

    # Prefill output processed; the next allocate frees the out-of-chunk blocks.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_CHUNK_BLOCKS
    assert (
        block_pool.get_num_free_blocks() == free_after_prefill + NUM_OUT_OF_CHUNK_BLOCKS
    )
    # Not double-freed on the following steps.
    scheduler.update_from_output(out1, _make_model_runner_output(out1))
    scheduler.schedule()
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_CHUNK_BLOCKS


def test_chunked_local_admission_cap_accounts_for_overlapping_batches():
    config = ChunkedLocalAttentionManager.config(attention_chunk_size=1024)
    base = ChunkedLocalAttentionManager.max_admission_blocks(
        config, 16, max_in_flight_tokens=1024, max_model_len=16384
    )
    # (1024 + 1024) tokens -> 128 blocks.
    assert base == 128
    overlapped = ChunkedLocalAttentionManager.max_admission_blocks(
        config, 16, max_in_flight_tokens=2 * 1024, max_model_len=16384
    )
    # One extra in-flight chunk is held back: (1024 + 2 * 1024) tokens.
    assert overlapped == 192


def test_connector_finish_frees_on_settled_basis():
    """The out-of-window prune done at request finish, before the block table
    is handed to a KV connector (simple CPU offload / NIXL store), must use the
    same processed-token basis. Otherwise the connector reads/hands off a block
    the still-in-flight step is optimistically counted as done with, which is
    the load-path WAR this fix closes."""
    scheduler = create_scheduler(
        block_size=BLOCK_SIZE,
        async_scheduling=True,
        use_kv_connector=mock_kv(matched_tokens=0, is_async=False),
        kv_cache_layer_config=SlidingWindowManager.layer_config(
            AttentionSpec(
                block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
            sliding_window=SLIDING_WINDOW,
        ),
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    req_id = request.request_id

    out0 = scheduler.schedule()  # prefill, in flight from here on
    scheduler.schedule()  # decode over-scheduled: num_computed_tokens optimistic

    # Finishing now (connector store) must NOT prune out-of-window blocks the
    # in-flight prefill still reads.
    scheduler._connector_finished(request)
    assert _num_null_blocks(scheduler, req_id) == 0

    # Once the in-flight step settles, the same prune releases them.
    scheduler.update_from_output(out0, _make_model_runner_output(out0))
    scheduler._connector_finished(request)
    assert _num_null_blocks(scheduler, req_id) == NUM_OUT_OF_WINDOW_BLOCKS


def _create_local_lookahead_scheduler(
    manager_cls=SlidingWindowManager,
    *,
    lookahead=True,
    async_scheduling=False,
    budget=128,
):
    spec = None
    if lookahead:
        model = ModelConfig(
            model="facebook/opt-125m",
            dtype="float16",
            seed=42,
            max_model_len=1024,
            skip_tokenizer_init=True,
        )
        spec = SpeculativeConfig(
            method="draft_model",
            model=model.model,
            num_speculative_tokens=8,
            target_model_config=model,
            target_parallel_config=ParallelConfig(),
        )
    tensor = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    params = (
        {"attention_chunk_size": 16}
        if manager_cls is ChunkedLocalAttentionManager
        else {"sliding_window": 16}
    )
    if manager_cls is DFlashSlidingWindowManager:
        params.update(
            num_speculative_tokens=8, num_lookahead_tokens=8, max_in_flight_steps=1
        )
    return create_scheduler(
        max_model_len=1024,
        max_num_batched_tokens=budget,
        max_num_seqs=2,
        block_size=16,
        num_blocks=128,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        speculative_config=spec,
        async_scheduling=async_scheduling,
        kv_cache_layer_config=manager_cls.layer_config(tensor, **params),
    )


@pytest.mark.parametrize(
    "manager_cls,depth,lookahead",
    [
        pytest.param(SlidingWindowManager, 1, True, id="swa-sync"),
        pytest.param(SlidingWindowManager, 2, True, id="swa-two-pending"),
        pytest.param(ChunkedLocalAttentionManager, 1, True, id="chunked-local"),
        pytest.param(SlidingWindowManager, 1, False, id="swa-no-lookahead"),
        pytest.param(ChunkedLocalAttentionManager, 1, False, id="chunked-no-lookahead"),
    ],
)
def test_local_admission_cap_covers_allocated_lookahead(manager_cls, depth, lookahead):
    scheduler = _create_local_lookahead_scheduler(
        manager_cls,
        lookahead=lookahead,
        async_scheduling=depth == 2,
    )
    assert scheduler.num_lookahead_tokens == (8 if lookahead else 0)
    assert scheduler.vllm_config.max_in_flight_tokens == depth * 128
    # Standalone AR charges one drafting input slot per request in each batch.
    chunk = 127 if lookahead else 128
    warmup = 2 if manager_cls is SlidingWindowManager else 1
    request = create_requests(
        1,
        num_tokens=(warmup + depth) * chunk,
        max_tokens=4,
        block_size=16,
    )[0]
    scheduler.add_request(request)
    for _ in range(warmup):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: chunk}
        assert not output.preempted_req_ids
        assert request.is_prefill_chunk
        scheduler.update_from_output(
            output,
            _make_model_runner_output(output, sampled_token_ids=[[]]),
        )
    assert request.num_computed_tokens == warmup * chunk
    assert request.num_in_flight_tokens == 0
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    pending, held = [], []
    for _ in range(depth):
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {request.request_id: chunk}
        assert not output.preempted_req_ids
        table = manager.req_to_blocks[request.request_id]
        held.append(sum(not block.is_null for block in table))
        pending.append((output, [[]] if request.is_prefill_chunk else [[7]]))
    assert not request.is_prefill_chunk
    assert request.num_in_flight_tokens == depth * chunk
    if lookahead:
        assert not output.skip_drafts
    endpoint = len(table) * manager.block_size
    required = request.num_computed_tokens + scheduler.num_lookahead_tokens
    endpoint_backed = (
        endpoint >= required and not table[(required - 1) // manager.block_size].is_null
    )
    cap = manager.max_admission_blocks_per_request
    startup = scheduler.kv_cache_config.kv_cache_groups[
        0
    ].max_allocated_blocks_per_request(scheduler.vllm_config)
    for output, samples in pending:
        scheduler.update_from_output(
            output,
            _make_model_runner_output(output, sampled_token_ids=samples),
        )
    assert request.num_in_flight_tokens == 0
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    assert not scheduler.requests
    assert scheduler.kv_cache_manager.block_pool.get_usage() == 0
    assert request.request_id not in manager.req_to_blocks
    assert endpoint >= required and endpoint_backed
    assert startup == cap
    if not lookahead:
        assert cap == (10 if manager_cls is SlidingWindowManager else 9)
    # The original caps are one block below the actual final-prefill holdings:
    # SWA: 11/19 vs 10/18; aligned chunked-local: 10 vs 9.
    assert max(held) <= cap


def test_dflash_admission_counts_its_existing_lookahead_margin_once():
    scheduler = _create_local_lookahead_scheduler(DFlashSlidingWindowManager, budget=24)
    manager = scheduler.kv_cache_manager.coordinator.single_type_managers[0]
    assert type(manager) is DFlashSlidingWindowManager
    params = cast(DFlashSlidingWindowManager.Params, manager.manager_config.params)
    assert params.num_lookahead_tokens == 8
    assert scheduler.num_lookahead_tokens == 8
    startup = scheduler.kv_cache_config.kv_cache_groups[
        0
    ].max_allocated_blocks_per_request(scheduler.vllm_config)
    # This is the existing window-dominated bound; adding global L again gives 5.
    assert startup == manager.max_admission_blocks_per_request == 4
