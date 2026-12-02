# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from transformers import OPTConfig

from tests.v1.core.utils import create_scheduler
from vllm.config import KVTransferConfig, SchedulerConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import shortest_prefill_first as spf
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.shortest_prefill_first import ShortestPrefillFirstOrder
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus


class _Req:
    """Hashable stand-in for Request (queues keep requests in sets)."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


def _req(
    request_id: str,
    num_tokens: int = 1000,
    num_computed_tokens: int = 0,
    num_prompt_tokens: int | None = None,
    skip_reading_external_kv: bool = False,
) -> Any:
    return _Req(
        request_id=request_id,
        num_tokens=num_tokens,
        num_prompt_tokens=num_tokens
        if num_prompt_tokens is None
        else num_prompt_tokens,
        num_computed_tokens=num_computed_tokens,
        skip_reading_external_kv=skip_reading_external_kv,
    )


def _order(external_hits: dict[str, int | None] | None) -> ShortestPrefillFirstOrder:
    connector = None
    if external_hits is not None:
        connector = MagicMock()
        connector.get_known_num_matched_tokens.side_effect = lambda r: (
            external_hits.get(r.request_id)
        )
    return ShortestPrefillFirstOrder(connector)


def _queue(requests) -> FCFSRequestQueue:
    queue = FCFSRequestQueue()
    for r in requests:
        queue.add_request(r)
    return queue


def _ids(requests) -> list[str]:
    return [r.request_id for r in requests]


def _reorder(order, running=(), holding=(), waiting=()):
    running = list(running)
    holding_q, waiting_q, async_q = _queue(holding), _queue(waiting), _queue([])
    order.reorder(running, holding_q, (waiting_q, async_q))
    return _ids(running), _ids(holding_q), _ids(waiting_q)


def test_running_prefills_sorted_decodes_keep_positions():
    running = [
        _req("big", num_tokens=9000, num_computed_tokens=1000),  # 8000 left
        _req("decode", num_tokens=501, num_computed_tokens=500, num_prompt_tokens=400),
        _req("small", num_tokens=3000, num_computed_tokens=2500),  # 500 left
        _req("mid", num_tokens=5000, num_computed_tokens=3000),  # 2000 left
    ]
    ids, _, _ = _reorder(_order(None), running=running)
    assert ids == ["small", "decode", "mid", "big"]


def test_kv_holding_sorted_by_tokens_left_to_compute():
    holding = [
        _req("h1", num_tokens=100_000, num_computed_tokens=90_000),
        _req("h2", num_tokens=100_000, num_computed_tokens=99_000),
        _req("h3", num_tokens=50_000, num_computed_tokens=45_000),
    ]
    _, ids, _ = _reorder(_order({}), holding=holding)
    assert ids == ["h2", "h3", "h1"]


def test_waiting_known_hits_sorted_unknown_keep_positions():
    waiting = [
        _req("unknown_a", num_tokens=1000),
        _req("cold", num_tokens=1000),  # known hit 0 -> 1000 to compute
        _req("unknown_b", num_tokens=1000),
        _req("warm", num_tokens=1000),  # 100 to compute
        _req("skip", num_tokens=1000, skip_reading_external_kv=True),
        _req("mid", num_tokens=1000),  # 400 to compute
    ]
    hits = {"cold": 0, "warm": 900, "mid": 600, "skip": 999}
    _, _, ids = _reorder(_order(hits), waiting=waiting)
    assert ids == ["unknown_a", "warm", "unknown_b", "mid", "skip", "cold"]


def test_full_hit_still_computes_last_token():
    waiting = [_req("full", num_tokens=1000), _req("near", num_tokens=1000)]
    _, _, ids = _reorder(_order({"full": 1000, "near": 998}), waiting=waiting)
    assert ids == ["full", "near"]  # 1 vs 2 tokens left


def test_ties_and_already_sorted_keep_order():
    waiting = [_req("a"), _req("b"), _req("c")]
    _, _, ids = _reorder(_order({"a": 500, "b": 500, "c": 900}), waiting=waiting)
    assert ids == ["c", "a", "b"]
    _, _, ids = _reorder(_order({"a": 900, "b": 500, "c": 500}), waiting=waiting)
    assert ids == ["a", "b", "c"]


def test_no_connector_leaves_waiting_untouched():
    waiting = [_req("a"), _req("b", num_tokens=10)]
    _, _, ids = _reorder(_order(None), waiting=waiting)
    assert ids == ["a", "b"]


def test_waiting_window_bounds_reordering(monkeypatch):
    monkeypatch.setattr(spf, "WINDOW", 2)
    waiting = [_req("a"), _req("b"), _req("c")]
    _, _, ids = _reorder(_order({"a": 0, "b": 500, "c": 999}), waiting=waiting)
    assert ids == ["b", "a", "c"]


def test_queue_order_preserved_end_to_end():
    """Unsorted tail beyond the window stays behind the reordered head."""
    waiting = [_req(str(i)) for i in range(5)]
    hits = {"0": 0, "1": 100, "2": 900}
    _, _, ids = _reorder(_order(hits), waiting=waiting)
    assert ids == ["2", "1", "0", "3", "4"]


@pytest.fixture
def admission_scheduler(tmp_path):
    OPTConfig(
        hidden_size=64,
        ffn_dim=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        vocab_size=128,
        max_position_embeddings=2048,
        architectures=["OPTForCausalLM"],
    ).save_pretrained(tmp_path)
    init_none_hash(sha256)

    def create(enabled, **kwargs):
        return create_scheduler(
            model=str(tmp_path),
            max_model_len=2048,
            max_num_batched_tokens=64,
            num_blocks=256,
            enable_prefix_caching=True,
            scheduling_policy="shortest_prefill_first",
            cache_aware_prefill_admission=enabled,
            use_kv_connector=KVTransferConfig(
                kv_connector="SimpleCPUOffloadConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "num_cpu_blocks": 64,
                    "cpu_bytes_to_use_per_rank": 65536,
                },
            ),
            **kwargs,
        )

    return create


def _admission_request(name, token, length, arrival):
    return Request(
        name,
        [token] * length,
        SamplingParams(max_tokens=1),
        None,
        arrival_time=arrival,
        block_hasher=get_request_block_hasher(16, sha256),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
def test_fresh_gpu_hit_can_bypass_cold_waiter(admission_scheduler, enabled):
    scheduler = admission_scheduler(enabled)
    cache = scheduler.kv_cache_manager
    seed = _admission_request("seed", 1, 512, 0)
    assert cache.allocate_slots(seed, 480) is not None
    cache.cache_blocks(seed, 480)
    cache.free(seed)
    scheduler.add_request(_admission_request("cold", 2, 128, 1))
    scheduler.add_request(_admission_request("hot", 1, 512, 2))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == (
        {"hot": 32, "cold": 32} if enabled else {"cold": 64}
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("running_count", [1, 2])
def test_running_prefills_preserve_one_shared_admission_reserve(
    admission_scheduler,
    enabled,
    running_count,
):
    scheduler = admission_scheduler(
        enabled, long_prefill_token_threshold=64 // running_count
    )
    for i in range(running_count):
        scheduler.add_request(_admission_request(f"long{i}", i + 1, 512, i))
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {
        f"long{i}": 64 // running_count for i in range(running_count)
    }
    scheduler.scheduler_config.long_prefill_token_threshold = 0
    scheduler.add_request(_admission_request("short", 8, 16, 3))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == (
        {"long0": 48, "short": 16} if enabled else {"long0": 64}
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
def test_cpu_estimate_does_not_pin_and_admission_rechecks(admission_scheduler, enabled):
    scheduler = admission_scheduler(enabled)
    hot = _admission_request("hot", 5, 512, 2)
    manager = scheduler.connector.scheduler_manager
    pool = manager.cpu_block_pool
    blocks = pool.get_new_blocks(30)
    pool.cache_full_blocks(hot, blocks, 0, 30, 16, 0)
    pool.free_blocks(blocks)
    before_refs = [b.ref_cnt for b in pool.blocks]
    before_lru = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    assert scheduler.connector.estimate_num_new_matched_tokens(hot, 0) == 480
    assert manager.get_known_num_matched_tokens(hot) is None
    assert [b.ref_cnt for b in pool.blocks] == before_refs
    assert [
        b.block_id for b in pool.free_block_queue.get_all_free_blocks()
    ] == before_lru
    scheduler.add_request(_admission_request("cold", 6, 128, 1))
    scheduler.add_request(hot)
    scheduler.schedule()
    assert hot.status == (
        RequestStatus.WAITING_FOR_REMOTE_KVS if enabled else RequestStatus.WAITING
    )
    assert hot.num_computed_tokens == (480 if enabled else 0)


@pytest.mark.cpu_test
def test_admission_extension_requires_chunked_spf():
    with pytest.raises(ValueError, match="requires shortest_prefill_first"):
        SchedulerConfig(
            cache_aware_prefill_admission=True,
            policy="fcfs",
            max_model_len=2048,
            is_encoder_decoder=False,
        )
    with pytest.raises(ValueError, match="requires shortest_prefill_first"):
        SchedulerConfig(
            cache_aware_prefill_admission=True,
            policy="shortest_prefill_first",
            enable_chunked_prefill=False,
            max_model_len=2048,
            is_encoder_decoder=False,
        )


@pytest.mark.cpu_test
def test_full_sequence_slots_do_not_reserve_unused_tokens(admission_scheduler):
    scheduler = admission_scheduler(True, max_num_seqs=1)
    scheduler.add_request(_admission_request("long", 1, 512, 0))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
    scheduler.add_request(_admission_request("short", 2, 16, 1))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("load_finished", [False, True])
def test_completed_restore_gets_admission_budget(
    admission_scheduler, enabled, load_finished
):
    scheduler = admission_scheduler(enabled)
    hot = _admission_request("restored", 5, 512, 0)
    pool = scheduler.connector.scheduler_manager.cpu_block_pool
    blocks = pool.get_new_blocks(30)
    pool.cache_full_blocks(hot, blocks, 0, 30, 16, 0)
    pool.free_blocks(blocks)
    scheduler.add_request(hot)
    scheduler.schedule()
    assert hot.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert hot.num_computed_tokens == 480

    scheduler.add_request(_admission_request("long", 6, 512, 1))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
    if load_finished:
        scheduler._update_from_kv_xfer_finished(
            KVConnectorOutput(finished_recving={hot.request_id})
        )
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == (
        {"long": 32, "restored": 32} if enabled and load_finished else {"long": 64}
    )
    if enabled and load_finished:
        assert hot.status == RequestStatus.RUNNING
        assert hot.request_id not in scheduler.finished_recving_kv_req_ids
    else:
        assert hot.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.cpu_test
@pytest.mark.parametrize("case", ["preempted", "failed", "replay", "paused"])
def test_ready_restore_finalizes_once_before_admission(admission_scheduler, case):
    scheduler = admission_scheduler(True)
    hot = _admission_request("restored", 5, 512, 0)
    pool = scheduler.connector.scheduler_manager.cpu_block_pool
    blocks = pool.get_new_blocks(30)
    pool.cache_full_blocks(hot, blocks, 0, 30, 16, 0)
    pool.free_blocks(blocks)
    scheduler.add_request(hot)
    scheduler.schedule()
    assert hot.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.add_request(_admission_request("long", 6, 512, 1))
    assert scheduler.schedule().num_scheduled_tokens == {"long": 64}
    if case == "preempted":
        hot.num_preemptions = 1
    elif case == "failed":
        # The invalid-block handler has discarded the entire loaded prefix.
        hot.num_computed_tokens = 0
        scheduler.failed_recving_kv_req_ids.add(hot.request_id)
    elif case == "replay":
        scheduler.prefix_replay_tokens = 16
    else:
        scheduler.set_pause_state(PauseState.PAUSED_ALL)
    scheduler._update_from_kv_xfer_finished(
        KVConnectorOutput(finished_recving={hot.request_id})
    )
    with patch.object(
        scheduler,
        "_update_waiting_for_remote_kv",
        wraps=scheduler._update_waiting_for_remote_kv,
    ) as finalize:
        output = scheduler.schedule()
        finalize.assert_called_once_with(hot)
        assert hot.request_id not in scheduler.finished_recving_kv_req_ids
        assert hot.request_id not in scheduler.failed_recving_kv_req_ids
        if case == "failed":
            # A retry can load the still-present CPU entry, but may not compute
            # against the failed transfer before that retry completes.
            assert hot.request_id not in output.num_scheduled_tokens
            assert hot.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        elif case == "replay":
            assert hot.replay_start == 464
            assert output.num_scheduled_tokens == {"long": 16, "restored": 48}
        elif case == "preempted":
            assert hot.num_preemptions == 1
            assert output.num_scheduled_tokens == {"long": 32, "restored": 32}
        else:
            assert not output.num_scheduled_tokens
            scheduler.set_pause_state(PauseState.UNPAUSED)
            assert scheduler.schedule().num_scheduled_tokens == {
                "long": 32,
                "restored": 32,
            }
            finalize.assert_called_once_with(hot)
