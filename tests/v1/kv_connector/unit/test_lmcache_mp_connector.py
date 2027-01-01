# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Builtin LMCache MP ranges under lookahead block hashes."""

from types import SimpleNamespace

import pytest

pytest.importorskip("lmcache")

from vllm import SamplingParams  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_integration import (  # noqa: E402
    LMCacheMPWorkerAdapter,
)
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
    get_dcp_decorated_model_name,
)
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.request import Request  # noqa: E402

BLOCK_SIZE = 16
TOKENS_PER_CHUNK = 2 * BLOCK_SIZE
NUM_TOKENS = 4 * BLOCK_SIZE


def _tracker(lookahead: int) -> LMCacheMPRequestTracker:
    """A chunk-aligned prompt whose last block waits for a lookahead token."""
    init_none_hash(sha256)
    request = Request(
        "r",
        list(range(NUM_TOKENS)),
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, lookahead),
    )
    assert len(request.block_hashes) == 4 - lookahead
    tracker = LMCacheMPRequestTracker(request)
    tracker.append_block_ids((list(range(4)),))
    return tracker


@pytest.mark.parametrize("lookahead", [0, 1])
def test_retrieve_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.num_lmcache_hit_tokens = NUM_TOKENS
    tracker.state = LMCacheMPRequestState.WAITING_FOR_LOAD

    meta = LMCacheMPRequestMetadata.GetRetrieveMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


@pytest.mark.parametrize("lookahead", [0, 1])
def test_store_range_follows_tokens(lookahead):
    tracker = _tracker(lookahead)
    tracker.increase_num_scheduled_tokens(NUM_TOKENS)

    meta = LMCacheMPRequestMetadata.GetStoreMetadata(
        tracker, TOKENS_PER_CHUNK, [BLOCK_SIZE]
    )

    assert meta is not None
    assert (meta.op.start, meta.op.end) == (0, NUM_TOKENS)


def test_dcp_model_name_uses_the_interleave_vllm_resolves():
    """The name carries the interleave vLLM resolves; its config is restored."""
    groups = [object()]
    parallel_config = SimpleNamespace(
        decode_context_parallel_size=2, cp_kv_cache_interleave_size=1
    )

    def adjust(kv_cache_groups):
        assert kv_cache_groups is groups
        parallel_config.cp_kv_cache_interleave_size = BLOCK_SIZE

    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="m"),
        parallel_config=parallel_config,
        adjust_dcp_kv_cache_interleave_size=adjust,
    )

    name = get_dcp_decorated_model_name(
        vllm_config, SimpleNamespace(kv_cache_groups=groups)
    )

    assert name.endswith(f"d2-interleave{BLOCK_SIZE}")
    assert parallel_config.cp_kv_cache_interleave_size == 1


class _FakeFuture:
    def __init__(self, *, ready: bool = False, value: object = True) -> None:
        self.ready = ready
        self.value = value

    def query(self) -> bool:
        return self.ready

    def result(self) -> object:
        return self.value


def _make_worker_adapter() -> LMCacheMPWorkerAdapter:
    adapter = object.__new__(LMCacheMPWorkerAdapter)
    adapter.store_futures = {}
    adapter.retrieve_futures = {}
    adapter.finished_stores = set()
    adapter.previously_finished = set()
    return adapter


def test_batched_store_non_lead_held_while_in_flight_and_drained():
    """Non-lead requests in a batched store must wait for the future before release."""
    adapter = _make_worker_adapter()
    future = _FakeFuture(ready=False, value=True)
    adapter.store_futures["req_0"] = (future, ["req_1", "req_2"])

    # Engine finishes lead req_0, non-lead req_1, and an unrelated req_no_store
    # while the batched store future is still in flight.
    ret_stores, ret_retrieves = adapter.get_finished({"req_0", "req_1", "req_no_store"})
    assert ret_stores == {"req_no_store"}
    assert ret_retrieves == set()
    assert adapter.previously_finished == {"req_0", "req_1"}

    # Once the batched store completes, req_0 and req_1 are released and drained,
    # while req_2 stays in finished_stores until the engine reports it finished.
    future.ready = True
    ret_stores, _ = adapter.get_finished(set())
    assert ret_stores == {"req_0", "req_1"}
    assert adapter.store_futures == {}
    assert adapter.previously_finished == set()
    assert adapter.finished_stores == {"req_2"}

    # Engine reports req_2 finished on a later step; all state drains cleanly.
    ret_stores, _ = adapter.get_finished({"req_2"})
    assert ret_stores == {"req_2"}
    assert adapter.finished_stores == set()
    assert adapter.previously_finished == set()


def test_batched_store_completion_keeps_other_in_flight_future_for_non_lead_key():
    """Completing a batch must not pop another in-flight future keyed by a non-lead."""
    adapter = _make_worker_adapter()
    done_future = _FakeFuture(ready=True, value=True)
    pending_future = _FakeFuture(ready=False, value=True)
    adapter.store_futures["req_0"] = (done_future, ["req_1"])
    adapter.store_futures["req_1"] = (pending_future, ["req_2"])

    ret_stores, _ = adapter.get_finished({"req_0", "req_1", "req_2"})
    assert ret_stores == {"req_0"}
    assert "req_1" in adapter.store_futures
    assert adapter.previously_finished == {"req_1", "req_2"}

    pending_future.ready = True
    ret_stores, _ = adapter.get_finished(set())
    assert ret_stores == {"req_1", "req_2"}
    assert adapter.store_futures == {}
    assert adapter.finished_stores == set()
    assert adapter.previously_finished == set()


def test_batched_retrieve_completion_keeps_other_in_flight_future():
    """Completing a retrieve batch must not pop an unrelated in-flight retrieve."""
    adapter = _make_worker_adapter()
    done_future = _FakeFuture(ready=True, value=[True, True])
    pending_future = _FakeFuture(ready=False, value=[True, True])
    adapter.retrieve_futures["req_0"] = (done_future, ["req_1"])
    adapter.retrieve_futures["req_1"] = (pending_future, ["req_2"])

    _, ret_retrieves = adapter.get_finished(set())
    assert ret_retrieves == {"req_0", "req_1"}
    assert "req_1" in adapter.retrieve_futures

    pending_future.ready = True
    _, ret_retrieves = adapter.get_finished(set())
    assert ret_retrieves == {"req_1", "req_2"}
    assert adapter.retrieve_futures == {}
