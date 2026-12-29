# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reusable KV keyed by the weights it was computed from (the KV epoch)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
)
from vllm.distributed.kv_events import BlockStored
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVEpoch,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.kv_epoch import KVEpochTracker
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 4
PROMPT = list(range(3 * BLOCK_SIZE + 1))
LONG_PROMPT = list(range(8 * BLOCK_SIZE + 1))


@pytest.fixture(autouse=True)
def _init_none_hash():
    init_none_hash(sha256)


def epoch_at(version: str | None) -> KVEpoch:
    kv_epoch = KVEpoch(sha256)
    if version is not None:
        kv_epoch.commit(version)
    return kv_epoch


def make_request(
    kv_epoch: KVEpoch | None,
    request_id: str = "r",
    block_hashes: list[BlockHash] | None = None,
    prompt: list[int] = PROMPT,
) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        sampling_params=SamplingParams(max_tokens=8),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256, 0, kv_epoch),
        block_hashes=block_hashes,
    )


def test_no_epoch_keeps_existing_hashes():
    assert make_request(epoch_at(None)).block_hashes == (
        make_request(None).block_hashes
    )


def test_same_version_shares_and_other_version_misses_every_block():
    v1_a = make_request(epoch_at("v1")).block_hashes
    v1_b = make_request(epoch_at("v1")).block_hashes
    v2 = make_request(epoch_at("v2")).block_hashes

    assert len(v1_a) == 3
    assert v1_a == v1_b
    assert not set(v1_a) & set(v2)
    assert not set(v1_a) & set(make_request(None).block_hashes)


def test_rolling_update_on_a_shared_tier_misses_stale_kv():
    # A shared tier keyed by block hashes, like MooncakeStoreConnector.
    shared_tier: set[BlockHash] = set()
    replica_a, replica_b = epoch_at("v1"), epoch_at("v1")

    replica_a.invalidate()  # A starts its update.
    replica_a.commit("v2")
    shared_tier.update(make_request(replica_b).block_hashes)  # B is still on v1.
    assert not shared_tier & set(make_request(replica_a).block_hashes)

    replica_b.invalidate()
    replica_b.commit("v2")
    shared_tier.update(make_request(replica_b).block_hashes)
    assert set(make_request(replica_a).block_hashes) <= shared_tier


def test_unversioned_epochs_share_nothing():
    first, second = epoch_at(None), epoch_at(None)
    first.invalidate()
    second.invalidate()
    assert not set(make_request(first).block_hashes) & set(
        make_request(second).block_hashes
    )


def test_waiting_request_is_rehashed_under_the_new_epoch():
    kv_epoch = epoch_at("v1")
    request = make_request(kv_epoch)

    kv_epoch.commit("v2")
    request.update_block_hashes()

    assert request.kv_epoch == "v2"
    assert request.block_hashes == make_request(epoch_at("v2")).block_hashes


def test_frontend_hashes_are_replaced_once_an_epoch_is_set():
    frontend_hashes = make_request(None).block_hashes
    request = make_request(epoch_at("v1"), block_hashes=list(frontend_hashes))
    assert request.block_hashes == make_request(epoch_at("v1")).block_hashes


def test_request_holding_kv_stops_hashing_after_the_epoch_changes():
    kv_epoch = epoch_at("v1")
    request = make_request(kv_epoch)
    hashes_before = list(request.block_hashes)
    request.num_computed_tokens = request.num_tokens

    kv_epoch.commit("v2")
    request.append_output_token_ids([0] * BLOCK_SIZE)

    assert request.kv_epoch == "v1"
    assert request.block_hashes == hashes_before


def test_prefix_cache_misses_kv_cached_under_another_epoch():
    kv_epoch = epoch_at("v1")
    manager = make_kv_cache_manager(
        make_kv_cache_config(BLOCK_SIZE, 16),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        enable_kv_cache_events=True,
    )
    cached = make_request(kv_epoch, "cached")
    blocks, _, _ = manager.get_computed_blocks(cached)
    manager.allocate_slots(cached, len(PROMPT), 0, blocks)
    stored = [e for e in manager.take_events() if isinstance(e, BlockStored)]
    assert stored and all(e.kv_epoch == "v1" for e in stored)
    waiting = make_request(kv_epoch, "waiting")

    kv_epoch.commit("v2")
    waiting.update_block_hashes()  # The scheduler does this before the lookup.

    _, num_hit_tokens, _ = manager.get_computed_blocks(waiting)
    assert num_hit_tokens == 0


def test_epoch_change_mid_chunked_prefill_caches_no_later_chunk():
    kv_epoch = epoch_at("v1")
    manager = make_kv_cache_manager(
        make_kv_cache_config(BLOCK_SIZE, 32),
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=BLOCK_SIZE,
        enable_kv_cache_events=True,
    )
    request = make_request(kv_epoch, prompt=LONG_PROMPT)
    chunk = 4 * BLOCK_SIZE
    blocks, _, _ = manager.get_computed_blocks(request)
    manager.allocate_slots(request, chunk, 0, blocks)
    request.num_computed_tokens = chunk
    first_chunk_hashes = list(request.block_hashes[:4])
    manager.take_events()

    kv_epoch.commit("v2")
    Scheduler.on_kv_epoch_change(SimpleNamespace(requests={"r": request}))
    manager.allocate_slots(request, chunk)

    assert request.block_hashes == first_chunk_hashes
    assert not [e for e in manager.take_events() if isinstance(e, BlockStored)]


def test_waiting_request_is_left_for_its_prefix_lookup():
    kv_epoch = epoch_at("v1")
    request = make_request(kv_epoch)
    hashes_before = list(request.block_hashes)

    kv_epoch.commit("v2")
    Scheduler.on_kv_epoch_change(SimpleNamespace(requests={"r": request}))

    assert request.block_hashes == hashes_before


def test_kv_computed_across_an_update_stays_unhashed_when_the_version_returns():
    kv_epoch = epoch_at("v1")
    request = make_request(kv_epoch)
    request.num_computed_tokens = BLOCK_SIZE

    kv_epoch.invalidate()  # A weight update starts.
    request.update_block_hashes()
    request.num_computed_tokens = 2 * BLOCK_SIZE  # Computed on changing weights.
    kv_epoch.commit("v1")  # The update ends on the same version.
    request.update_block_hashes()

    v1_hashes = make_request(epoch_at("v1")).block_hashes
    assert request.block_hashes == v1_hashes[:1]

    request.num_computed_tokens = 0  # Preempted, so recomputed from scratch.
    request.update_block_hashes()

    assert request.block_hashes == v1_hashes


def test_connector_sees_hashes_under_the_epoch_at_add_request():
    kv_epoch = epoch_at("v1")
    request = make_request(kv_epoch)  # Hashed on the input thread.
    kv_epoch.commit("v2")
    seen: list[list[BlockHash]] = []
    connector = MagicMock()
    connector.on_new_request.side_effect = lambda r: seen.append(list(r.block_hashes))
    scheduler = SimpleNamespace(
        requests={},
        connector=connector,
        ec_connector=None,
        _enqueue_waiting_request=lambda r: None,
        spec_decode_metrics_level="none",
        collect_stats=False,
    )

    Scheduler.add_request(scheduler, request)

    assert seen == [make_request(epoch_at("v2")).block_hashes]


class FakeWorkers:
    def __init__(self):
        self.incomplete = False

    def has_incomplete_update(self) -> bool:
        return self.incomplete


def make_tracker() -> tuple[KVEpochTracker, FakeWorkers]:
    workers = FakeWorkers()
    tracker = KVEpochTracker(
        epoch_at(None), workers.has_incomplete_update, on_epoch_change=lambda: None
    )
    return tracker, workers


def epoch_of(tracker: KVEpochTracker) -> str | None:
    return tracker.kv_epoch.state.epoch


def run_update(tracker: KVEpochTracker, start: str = "start_weight_update") -> None:
    for method in (start, "update_weights", "finish_weight_update"):
        tracker.before_rpc(method)
        tracker.after_rpc(method, succeeded=True)


@pytest.mark.parametrize(
    "method", ["start_weight_update", "update_weights", "reload_weights"]
)
def test_weight_change_makes_the_epoch_unshared(method):
    tracker, _ = make_tracker()
    tracker.set_weight_version("v1")

    tracker.before_rpc(method)

    assert epoch_of(tracker).startswith("unversioned-")


def test_other_worker_calls_keep_the_epoch():
    tracker, _ = make_tracker()
    tracker.set_weight_version("v1")
    tracker.before_rpc("compute_weight_checksums")
    tracker.after_rpc("compute_weight_checksums", succeeded=True)
    assert epoch_of(tracker) == "v1"


def test_weight_version_after_a_complete_update_is_shared():
    tracker, _ = make_tracker()
    run_update(tracker)
    tracker.set_weight_version("v2")
    assert tracker.kv_epoch.state == epoch_at("v2").state


def test_version_set_during_an_incomplete_update_commits_when_it_finishes():
    tracker, workers = make_tracker()
    tracker.before_rpc("start_draft_weight_update")
    workers.incomplete = True  # The draft update failed partway.
    run_update(tracker)

    tracker.set_weight_version("v2")
    assert epoch_of(tracker).startswith("unversioned-")

    workers.incomplete = False  # A retried draft update finishes.
    run_update(tracker, start="start_draft_weight_update")
    assert epoch_of(tracker) == "v2"


def test_failed_reload_keeps_the_epoch_unshared_until_weights_are_complete():
    tracker, _ = make_tracker()
    tracker.set_weight_version("v1")
    tracker.before_rpc("reload_weights")
    tracker.after_rpc("reload_weights", succeeded=False)

    tracker.set_weight_version("v1")
    assert epoch_of(tracker).startswith("unversioned-")

    tracker.before_rpc("reload_weights")
    tracker.after_rpc("reload_weights", succeeded=True)
    tracker.set_weight_version("v1")
    assert epoch_of(tracker) == "v1"


def test_new_weight_change_drops_a_pending_version():
    tracker, workers = make_tracker()
    workers.incomplete = True
    tracker.set_weight_version("v2")
    workers.incomplete = False

    tracker.before_rpc("reload_weights")
    tracker.after_rpc("reload_weights", succeeded=True)
    run_update(tracker)

    assert epoch_of(tracker).startswith("unversioned-")


def test_draft_update_needs_a_new_version_to_share_again():
    tracker, _ = make_tracker()
    tracker.set_weight_version("v1")
    run_update(tracker, start="start_draft_weight_update")

    tracker.set_weight_version("v1")
    assert epoch_of(tracker).startswith("unversioned-")

    tracker.set_weight_version("v2")
    assert epoch_of(tracker) == "v2"


def test_target_update_to_the_same_version_shares_again():
    tracker, _ = make_tracker()
    tracker.set_weight_version("v1")
    run_update(tracker)
    tracker.set_weight_version("v1")
    assert epoch_of(tracker) == "v1"


def test_engine_core_reports_a_failed_reload_to_the_tracker():
    tracker, _ = make_tracker()
    engine = SimpleNamespace(
        kv_epoch_tracker=tracker,
        model_executor=MagicMock(),
        _weight_version="default",
    )
    engine.model_executor.collective_rpc.side_effect = RuntimeError("partial")

    with pytest.raises(RuntimeError):
        EngineCore.collective_rpc(engine, "reload_weights")
    EngineCore.set_weight_version(engine, "v1")

    assert engine._weight_version == "v1"
    assert epoch_of(tracker).startswith("unversioned-")
