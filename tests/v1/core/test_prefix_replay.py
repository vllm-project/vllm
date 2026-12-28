# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SWA bounded replay: after a prefix hit the scheduler recomputes the tail of
the hit to rebuild the non-cacheable sliding-window group, keeps the hit's
blocks, and hands the worker the replay start."""

import dataclasses

import pytest
import torch

from tests.v1.kv_connector.unit.utils import (
    MockKVConfig,
    MockKVConnector,
    create_model_runner_output,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.metadata import (
    MooncakeConnectorMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MLAAttentionSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from .utils import create_requests, create_scheduler, new_kv_cache_group

BLOCK_SIZE = 16
WINDOW = 32
NUM_PROMPT_TOKENS = 100
# 100 tokens -> 6 full blocks cached -> 96-token hit.
HIT_TOKENS = NUM_PROMPT_TOKENS // BLOCK_SIZE * BLOCK_SIZE
FULL, SWA = 0, 1


def _replay_scheduler(
    *,
    long_prefill_token_threshold: int = 0,
    use_kv_connector: MockKVConfig | str | None = None,
    rebuilt_state_window: int | None = None,
) -> Scheduler:
    """A hybrid layout: one prefix-cacheable full-attention group and one
    replayed sliding-window group, plus optionally a state group the replay
    rebuilds (as DeepSeek-V4's compressor states)."""
    base = create_scheduler(
        block_size=BLOCK_SIZE,
        enable_prefix_caching=True,
        long_prefill_token_threshold=long_prefill_token_threshold,
        use_kv_connector=use_kv_connector,
    )
    vllm_config = base.vllm_config
    kv_cache_config = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        # The float32 and bfloat16 caches make planning require zeroing.
        needs_kv_cache_zeroing=True,
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["swa"],
                SlidingWindowManager.layer_config(
                    MLAAttentionSpec(
                        block_size=BLOCK_SIZE,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                    sliding_window=WINDOW,
                    bounded_replay=True,
                ),
            ),
        ],
    )
    if rebuilt_state_window is not None:
        kv_cache_config.kv_cache_groups.append(
            new_kv_cache_group(
                ["state"],
                SlidingWindowManager.layer_config(
                    MLAAttentionSpec(
                        block_size=BLOCK_SIZE,
                        num_kv_heads=1,
                        head_size=64,
                        dtype=torch.float32,
                    ),
                    sliding_window=rebuilt_state_window,
                    rebuilt_by_replay=True,
                ),
            )
        )
    scheduler = Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        block_size=BLOCK_SIZE,
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
    )
    assert scheduler.prefix_replay_tokens == WINDOW
    return scheduler


def _prefill(scheduler: Scheduler, request) -> None:
    scheduler.add_request(request)
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[request.request_id] == request.num_prompt_tokens
    scheduler.update_from_output(out, _step_output(out, [request]))


def _step_output(out, requests) -> ModelRunnerOutput:
    """Model output for every scheduled request: a token once its prefill is
    done (non-zero, so outputs never extend the all-zero shared prompt in the
    cache), nothing while it is still prefilling. schedule() has already
    advanced num_computed_tokens past this step's chunk."""
    scheduled = [r for r in requests if r.request_id in out.num_scheduled_tokens]
    return ModelRunnerOutput(
        req_ids=[r.request_id for r in scheduled],
        sampled_token_ids=[
            [1000] if r.num_computed_tokens >= r.num_prompt_tokens else []
            for r in scheduled
        ],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=None,
    )


def _new_req_data(out, request):
    return next(r for r in out.scheduled_new_reqs if r.req_id == request.request_id)


def test_hit_replays_window_without_reallocating():
    scheduler = _replay_scheduler()
    expected_replay = WINDOW
    first, second = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    _prefill(scheduler, first)
    manager = scheduler.kv_cache_manager

    scheduler.add_request(second)
    out = scheduler.schedule()

    replay_start = HIT_TOKENS - expected_replay
    new_req = _new_req_data(out, second)
    assert new_req.num_computed_tokens == replay_start
    assert new_req.replay_start == replay_start
    assert (
        out.num_scheduled_tokens[second.request_id] == NUM_PROMPT_TOKENS - replay_start
    )

    first_blocks = manager.get_blocks(first.request_id).blocks
    second_blocks = manager.get_blocks(second.request_id).blocks
    # The full-attention hit is shared (replayed tokens included); only the
    # tail block is new.
    num_hit_blocks = HIT_TOKENS // BLOCK_SIZE
    assert second_blocks[FULL][:num_hit_blocks] == first_blocks[FULL][:num_hit_blocks]
    assert all(b.ref_cnt == 2 for b in second_blocks[FULL][:num_hit_blocks])
    assert len(second_blocks[FULL]) == num_hit_blocks + 1
    # The window group never hits: blocks below the window are null, the
    # window (replayed and new tokens) gets fresh blocks.
    num_skipped_blocks = (HIT_TOKENS - WINDOW + 1) // BLOCK_SIZE
    assert all(b.is_null for b in second_blocks[SWA][:num_skipped_blocks])
    num_window_blocks = len(second_blocks[SWA]) - num_skipped_blocks
    assert num_window_blocks == -(-NUM_PROMPT_TOKENS // BLOCK_SIZE) - num_skipped_blocks
    assert not any(b.is_null for b in second_blocks[SWA][num_skipped_blocks:])

    scheduler.update_from_output(out, _step_output(out, [first, second]))
    assert second.num_computed_tokens == NUM_PROMPT_TOKENS


@pytest.mark.parametrize("via_connector", [False, True])
def test_throttle_defers_prefix_replay(via_connector):
    """A one-token cache-hit tail still needs prefill when its window replays."""
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig() if via_connector else None
    )
    first, second = create_requests(
        num_requests=2,
        num_tokens=HIT_TOKENS + 1,
        same_prompt=not via_connector,
        block_size=BLOCK_SIZE,
    )
    _prefill(scheduler, first)
    if via_connector:
        assert isinstance(scheduler.connector, MockKVConnector)
        scheduler.connector.config = dataclasses.replace(
            scheduler.connector.config, matched_tokens=HIT_TOKENS
        )
    scheduler.add_request(second)

    for _ in range(2):
        out = scheduler.schedule(throttle_prefills=True)
        assert out.num_scheduled_tokens == {first.request_id: 1}
        assert second.num_computed_tokens == 0
        assert second.replay_start == 0
        scheduler.update_from_output(out, _step_output(out, [first]))

    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {
        first.request_id: 1,
        second.request_id: WINDOW + 1,
    }
    new_req = _new_req_data(out, second)
    assert new_req.num_computed_tokens == HIT_TOKENS - WINDOW
    assert new_req.replay_start == HIT_TOKENS - WINDOW


def test_state_rebuilt_by_replay_is_not_prefix_cached():
    """A state group rebuilt by the SWA replay neither hits nor adds a second
    replay window; the hit still replays the SWA window once."""
    state_window = 8
    scheduler = _replay_scheduler(rebuilt_state_window=state_window)
    state_group = scheduler.kv_cache_config.kv_cache_groups[2]
    assert not state_group.prefix_cacheable
    assert state_group.prefix_replay_tokens == 0
    assert scheduler.prefix_replay_tokens == WINDOW

    first, second = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    _prefill(scheduler, first)
    scheduler.add_request(second)
    out = scheduler.schedule()

    assert _new_req_data(out, second).replay_start == HIT_TOKENS - WINDOW
    first_state = scheduler.kv_cache_manager.get_blocks(first.request_id).blocks[2]
    second_state = scheduler.kv_cache_manager.get_blocks(second.request_id).blocks[2]
    live = [b for b in second_state if not b.is_null]
    assert live and not {b.block_id for b in live} & {b.block_id for b in first_state}


def test_replay_only_chunks_make_progress():
    """A chunk cap smaller than the replay window schedules replay-only
    chunks; they advance the request instead of stalling it."""
    scheduler = _replay_scheduler(long_prefill_token_threshold=BLOCK_SIZE)
    first, second = create_requests(
        num_requests=2,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    scheduler.add_request(first)
    while first.num_computed_tokens < NUM_PROMPT_TOKENS:
        out = scheduler.schedule()
        scheduler.update_from_output(out, _step_output(out, [first]))

    scheduler.add_request(second)

    def full_blocks():
        return scheduler.kv_cache_manager.get_blocks(second.request_id).blocks[FULL]

    scheduled: list[int] = []
    while second.num_computed_tokens < NUM_PROMPT_TOKENS:
        out = scheduler.schedule()
        if not scheduled:
            new_req = _new_req_data(out, second)
            assert new_req.num_computed_tokens == HIT_TOKENS - WINDOW
            assert new_req.replay_start == HIT_TOKENS - WINDOW
            # A replay-only chunk adopts the hit and allocates nothing new.
            assert len(full_blocks()) == HIT_TOKENS // BLOCK_SIZE
        scheduled.append(out.num_scheduled_tokens[second.request_id])
        scheduler.update_from_output(out, _step_output(out, [first, second]))
    # 32 replayed + 4 new tokens in 16-token chunks: two replay-only chunks.
    assert scheduled == [BLOCK_SIZE, BLOCK_SIZE, NUM_PROMPT_TOKENS - HIT_TOKENS]
    assert len(full_blocks()) == -(-NUM_PROMPT_TOKENS // BLOCK_SIZE)
    assert second.status == RequestStatus.RUNNING


def test_async_remote_kv_hit_replays_after_load():
    """A KV-connector hit loaded asynchronously carries no window state
    either; the replay is applied when the load completes."""
    matched = 64
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=True)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id not in out.num_scheduled_tokens
    scheduler.update_from_output(
        out, create_model_runner_output([], finished_recving={request.request_id})
    )

    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert new_req.num_computed_tokens == matched - WINDOW
    assert new_req.replay_start == matched - WINDOW
    assert (
        out.num_scheduled_tokens[request.request_id]
        == NUM_PROMPT_TOKENS - matched + WINDOW
    )


def test_remote_kv_hit_is_taken_in_whole_blocks():
    """A hit ending one token short of a block boundary would put the replay
    window's first token in a block the sliding-window group retires, so a
    connector hit is cut back to whole blocks."""
    matched = 4 * BLOCK_SIZE - 1
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=True)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    scheduler.update_from_output(
        out, create_model_runner_output([], finished_recving={request.request_id})
    )
    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    hit = 3 * BLOCK_SIZE
    assert new_req.replay_start == hit - WINDOW
    assert new_req.num_computed_tokens == hit - WINDOW
    swa_manager = scheduler.kv_cache_manager.coordinator.single_type_managers[SWA]
    swa_blocks = scheduler.kv_cache_manager.get_blocks(request.request_id).blocks[SWA]
    assert swa_blocks[new_req.replay_start // BLOCK_SIZE] is not swa_manager._null_block


@pytest.mark.parametrize("connector", ["NixlConnector", "MooncakeConnector"])
@pytest.mark.parametrize(
    ("num_tokens", "remote_tokens", "swa_blocks"),
    [
        (17, 16, 1),
        (33, 32, 2),
        (97, 96, 2),
        (100, 99, 3),  # Three external tokens already trigger the whole window.
        (100, 96, 2),  # The prefiller stopped earlier than expected.
    ],
)
def test_remote_prefill_loads_window_with_one_full_attention_block(
    connector: str, num_tokens: int, remote_tokens: int, swa_blocks: int
):
    scheduler = _replay_scheduler(use_kv_connector=connector)
    first, second = create_requests(
        num_requests=2,
        num_tokens=num_tokens,
        same_prompt=True,
        block_size=BLOCK_SIZE,
    )
    _prefill(scheduler, first)
    second.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": "peer",
        "remote_request_id": "prefill",
        "remote_host": "127.0.0.1",
        "remote_port": 20000,
        "remote_bootstrap_addr": "127.0.0.1:20000",
        "transfer_id": "transfer",
        "remote_block_ids": (
            list(range(1, cdiv(remote_tokens, BLOCK_SIZE) + 1)),
            list(range(10, 10 + swa_blocks)),
        ),
    }
    if remote_tokens != num_tokens - 1:
        second.kv_transfer_params["remote_num_tokens"] = remote_tokens
    scheduler.add_request(second)
    out = scheduler.schedule()
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta = out.kv_connector_metadata
    if isinstance(meta, NixlConnectorMetadata):
        blocks = meta.reqs_to_recv[second.request_id].local_block_ids
    else:
        assert isinstance(meta, MooncakeConnectorMetadata)
        blocks = meta.reqs_to_recv["peer"][second.request_id].local_block_ids
    assert len(blocks[FULL]) == 1
    assert len(blocks[SWA]) == swa_blocks

    scheduler.update_from_output(
        out,
        create_model_runner_output(
            [first], finished_recving={second.request_id}, token_id=1000
        ),
    )
    out = scheduler.schedule()
    new_req = _new_req_data(out, second)
    assert new_req.num_computed_tokens == remote_tokens
    assert new_req.replay_start == 0
    assert out.num_scheduled_tokens[second.request_id] == num_tokens - remote_tokens


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("matched", [WINDOW, 4 * BLOCK_SIZE - 1])
def test_kv_load_carrying_window_does_not_replay(is_async, matched):
    """A load of the request's own blocks (P/D) restores every transfer group,
    window included, so the hit is taken as is: no replay, no cut to whole
    blocks, and a hit no longer than the window is kept."""
    scheduler = _replay_scheduler(
        use_kv_connector=MockKVConfig(matched_tokens=matched, is_async=is_async)
    )
    request = create_requests(
        num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )[0]
    assert scheduler.connector is not None
    scheduler.connector.get_loaded_kv_cache_group_ids = (  # type: ignore[method-assign]
        lambda request: (FULL, SWA)
    )
    scheduler.add_request(request)
    out = scheduler.schedule()
    if is_async:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.update_from_output(
            out, create_model_runner_output([], finished_recving={request.request_id})
        )
        out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert new_req.num_computed_tokens == matched
    assert new_req.replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS - matched


@pytest.mark.parametrize("throttle_prefills", [False, True])
def test_decode_bench_fill_does_not_replay(throttle_prefills):
    """DecodeBenchConnector fills every group like a P/D transfer, so a filled
    request starts with a one-token decode step, not a replay."""
    scheduler = _replay_scheduler(use_kv_connector="DecodeBenchConnector")
    first, request = create_requests(
        num_requests=2, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
    )
    scheduler.add_request(first)
    out = scheduler.schedule()
    scheduler.update_from_output(out, _step_output(out, [first]))
    scheduler.add_request(request)
    out = scheduler.schedule(throttle_prefills=throttle_prefills)
    assert _new_req_data(out, request).replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == 1


@pytest.mark.parametrize("via_connector", [False, True])
def test_hit_no_longer_than_window_is_ignored(via_connector):
    """Such a hit would be recomputed in full anyway. It is not adopted (an
    async load of it is not even started), so a request has computed tokens
    iff it replays."""
    if via_connector:
        scheduler = _replay_scheduler(
            use_kv_connector=MockKVConfig(matched_tokens=WINDOW, is_async=True)
        )
        request = create_requests(
            num_requests=1, num_tokens=NUM_PROMPT_TOKENS, block_size=BLOCK_SIZE
        )[0]
    else:
        scheduler = _replay_scheduler()
        first = create_requests(
            num_requests=1, num_tokens=WINDOW, same_prompt=True, block_size=BLOCK_SIZE
        )[0]
        _prefill(scheduler, first)
        request = create_requests(
            num_requests=1,
            num_tokens=NUM_PROMPT_TOKENS,
            same_prompt=True,
            block_size=BLOCK_SIZE,
            req_ids=["long"],
        )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()
    new_req = _new_req_data(out, request)
    assert request.status == RequestStatus.RUNNING
    assert new_req.num_computed_tokens == 0
    assert new_req.replay_start == 0
    assert out.num_scheduled_tokens[request.request_id] == NUM_PROMPT_TOKENS


@pytest.mark.parametrize("num_tokens", [WINDOW + 8, NUM_PROMPT_TOKENS, HIT_TOKENS + 1])
def test_waiting_prefill_estimate_counts_replay(num_tokens: int):
    """The backlog estimate of a waiting request with a prefix hit matches what
    the scheduler then runs: a hit no longer than the window is ignored, a
    longer one replays its last window, even when only one token is uncached."""
    scheduler = _replay_scheduler()
    first, request = create_requests(
        num_requests=2, num_tokens=num_tokens, same_prompt=True, block_size=BLOCK_SIZE
    )
    _prefill(scheduler, first)
    scheduler.add_request(request)

    estimate = scheduler.prefill_estimator.num_prefill_tokens(request)
    out = scheduler.schedule()
    assert estimate == out.num_scheduled_tokens[request.request_id]
    assert estimate > num_tokens % BLOCK_SIZE


@pytest.mark.parametrize("is_async", [True, False])
@pytest.mark.parametrize("loads_window", [True, False])
def test_kv_load_zeroing_respects_loaded_groups(is_async, loads_window):
    """Only groups restored by an async load skip zeroing. P/D loads include
    the non-cacheable window; stores leave it to be initialized locally."""
    local = 5 * BLOCK_SIZE
    scheduler = _replay_scheduler(use_kv_connector=MockKVConfig())
    connector = scheduler.connector
    assert isinstance(connector, MockKVConnector)
    if loads_window:
        connector.get_loaded_kv_cache_group_ids = (  # type: ignore[method-assign]
            lambda request: (FULL, SWA)
        )
    assert scheduler.needs_kv_cache_zeroing
    first = create_requests(
        num_requests=1, num_tokens=local, same_prompt=True, block_size=BLOCK_SIZE
    )[0]
    _prefill(scheduler, first)
    connector.config = dataclasses.replace(
        connector.config,
        matched_tokens=NUM_PROMPT_TOKENS - 1 - local,
        is_async=is_async,
    )
    request = create_requests(
        num_requests=1,
        num_tokens=NUM_PROMPT_TOKENS,
        same_prompt=True,
        block_size=BLOCK_SIZE,
        req_ids=["load"],
    )[0]
    scheduler.add_request(request)
    out = scheduler.schedule()

    manager = scheduler.kv_cache_manager
    hit_ids = {
        b.block_id for g in manager.get_blocks(first.request_id).blocks for b in g
    }
    swa_blocks = manager.get_blocks(request.request_id).blocks[SWA]
    assert any(
        not b.is_null and b.block_id not in hit_ids
        for b in swa_blocks[: local // BLOCK_SIZE]
    )
    zeroed = set(out.new_block_ids_to_zero or ())
    for group_id, blocks in enumerate(manager.get_blocks(request.request_id).blocks):
        new_ids = {
            b.block_id for b in blocks if not b.is_null and b.block_id not in hit_ids
        }
        assert new_ids
        if is_async and (group_id == FULL or loads_window):
            assert not new_ids & zeroed
        else:
            assert new_ids <= zeroed
