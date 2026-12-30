# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import vllm.distributed.ec_transfer.ec_connector.cpu.scheduler as sched_mod
from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config.ec_events import ECEventsConfig
from vllm.config.ec_transfer import ECRole
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorRole,
    ECLookupResult,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.common import (
    ECCPUWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.connector import ECCPUConnector
from vllm.distributed.ec_transfer.ec_connector.cpu.ec_shared_region import (
    ECSharedRegion,
)
from vllm.distributed.ec_transfer.ec_connector.cpu.protocol import XferReq, XferStatus
from vllm.distributed.ec_transfer.ec_connector.cpu.scheduler import ECCPUScheduler
from vllm.distributed.ec_transfer.ec_connector.cpu.session import ProducerSession
from vllm.distributed.ec_transfer.ec_events import ECRemoved, ECStored

_N = 16
_BS = 64


class _Pos:
    def __init__(self, offset, length):
        self.offset = offset
        self.length = length

    def get_num_embeds(self):
        return self.length


class _Feature:
    def __init__(self, mm_hash, length=1, identifier=None):
        self.mm_hash = mm_hash
        self.identifier = identifier if identifier is not None else mm_hash
        self.mm_position = _Pos(0, length)
        self.modality = "image"
        self.data: dict | None = None


class _Request:
    _counter = 0

    def __init__(self, features, request_id=None):
        self.mm_features = features
        if request_id is None:
            _Request._counter += 1
            self.request_id = f"req_{_Request._counter}"
        else:
            self.request_id = request_id


class _WorkerOutput:
    """Stand-in for ECConnectorOutput carrying a completion report.

    `saves` are mm_hashes; `loads` are transfer ids. One entry per reporting
    rank, so a list holding the same id twice is two ranks reporting it.
    """

    def __init__(self, *, saves=None, loads=None):
        self.ec_connector_worker_meta = ECCPUWorkerMetadata(
            completed_saves=list(saves or []),
            completed_loads=list(loads or []),
        )


def _make_scheduler(
    monkeypatch,
    num_blocks=_N,
    *,
    ec_role: ECRole = "ec_both",
    tensor_parallel_size=1,
    executor_backend="mp",
) -> ECCPUScheduler:
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()),
        num_blocks=num_blocks,
        block_size_bytes=_BS,
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)

    vllm_config = create_ec_vllm_config(
        ec_role=ec_role,
        tensor_parallel_size=tensor_parallel_size,
    )
    if executor_backend != "mp":
        # ParallelConfig validates Ray availability; the scheduler only reads
        # the backend name when deriving the per-load report count.
        vllm_config.parallel_config = SimpleNamespace(
            tensor_parallel_size=tensor_parallel_size,
            prefill_context_parallel_size=1,
            distributed_executor_backend=executor_backend,
            use_ray=executor_backend == "ray",
            data_parallel_index=0,
        )
    return ECCPUScheduler(vllm_config)


def _load_ids(meta) -> list[int]:
    """Transfer ids the scheduler dispatched in this step's metadata."""
    return [transfer_id for transfer_id, _, _ in meta.loads.values()]


def _load_blocks(meta, mm_hash: str) -> list[int]:
    """Block ids the scheduler dispatched for one load."""
    return meta.loads[mm_hash][1]


def _seed_cached(s: ECCPUScheduler, mm_hash: str, n_blocks: int):
    """Pre-populate a ready cache entry backed by real blocks."""
    s._cache.alloc(mm_hash, n_blocks, (n_blocks, _BS // s._dtype.itemsize))
    s._cache.mark_ready(mm_hash)


def test_offload_reuse_cycle(monkeypatch):
    s = _make_scheduler(monkeypatch)
    # Two blocks, so the reload also pins down that every allocated block id
    # comes back in meta.loads, not just the first.
    req = _Request([_Feature("h1", length=2)])

    # Step A: first sight — allocate and save.
    assert s.lookup_cache_item("h1") is ECLookupResult.MISS
    assert s.has_cache_item("h1") is False
    assert s.ensure_cache_available(req, 0) is True
    s.update_state_after_alloc(req, 0)
    meta_a = s.build_connector_meta(scheduler_output=None)
    assert "h1" in meta_a.saves
    assert meta_a.loads == {}
    # Not ready until the worker reports the save memcpy complete.
    assert s.lookup_cache_item("h1") is ECLookupResult.HIT_PENDING
    assert s.has_cache_item("h1") is False

    # Worker reports the save copy finished → entry becomes ready.
    s.update_connector_output(_WorkerOutput(saves=["h1"]))
    assert s.lookup_cache_item("h1") is ECLookupResult.HIT
    assert s.has_cache_item("h1") is True

    # Step C: reload now works — entry is ready at update_state_after_alloc time.
    s.update_state_after_alloc(req, 0)
    meta_c = s.build_connector_meta(scheduler_output=None)
    assert "h1" in meta_c.loads
    assert _load_blocks(meta_c, "h1") == meta_a.saves["h1"]

    s.shutdown()


def test_has_cache_item_false_when_not_consumer(monkeypatch):
    s = _make_scheduler(monkeypatch, ec_role="ec_producer")
    assert s.has_cache_item("anything") is False
    s.shutdown()


def test_connector_keys_on_identifier_not_mm_hash(monkeypatch):
    """The connector must key the encoder cache on feature.identifier (what
    has_cache_item is called with), NOT feature.mm_hash."""
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("PROC_KEY", length=1, identifier="ENC_KEY")])
    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "ENC_KEY" in meta.saves
    assert "PROC_KEY" not in meta.saves
    # Not ready until the completion report.
    assert s.has_cache_item("ENC_KEY") is False
    # After the report it becomes ready — keyed on identifier.
    s.update_connector_output(_WorkerOutput(saves=["ENC_KEY"]))
    assert s.has_cache_item("ENC_KEY") is True
    assert s.has_cache_item("PROC_KEY") is False
    s.shutdown()


def test_cpu_region_fifo_eviction(monkeypatch):
    # Region holds exactly 2 one-block encodings.
    s = _make_scheduler(monkeypatch, num_blocks=2)

    # Fill with A and B, marking each ready via a completion report.
    for h in ("A", "B"):
        s.update_state_after_alloc(_Request([_Feature(h, length=1)]), 0)
        s.build_connector_meta(scheduler_output=None)
        s.update_connector_output(_WorkerOutput(saves=[h]))
    assert s.has_cache_item("A") is True
    assert s.has_cache_item("B") is True

    # Allocate C: must evict A (oldest) to make room.
    s.update_state_after_alloc(_Request([_Feature("C", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)
    assert s.has_cache_item("A") is False  # evicted
    assert s.has_cache_item("B") is True


def test_events_follow_save_completion_and_eviction(monkeypatch):
    # Go through the connector: the engine scheduler drains its take_events().
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()), num_blocks=1, block_size_bytes=_BS
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)
    s = ECCPUConnector(
        create_ec_vllm_config(
            ec_events_config=ECEventsConfig(enable_ec_cache_events=True)
        ),
        ECConnectorRole.SCHEDULER,
    )
    s.update_state_after_alloc(_Request([_Feature("A", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)
    # The save is not loadable until the worker confirms the copy.
    assert s.take_events() == []
    s.update_connector_output(_WorkerOutput(saves=["A"]))
    assert s.take_events() == [ECStored(["A"], "CPU")]

    s.update_state_after_alloc(_Request([_Feature("B", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)
    assert s.take_events() == [ECRemoved(["A"], "CPU")]
    s.shutdown()


def test_events_disabled_without_config(monkeypatch):
    s = _make_scheduler(monkeypatch, num_blocks=1)
    s.update_state_after_alloc(_Request([_Feature("A", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)
    s.update_connector_output(_WorkerOutput(saves=["A"]))
    assert s.take_events() == []
    s.shutdown()


def test_multiple_mm_items_per_request(monkeypatch):
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("h1", length=1), _Feature("h2", length=1)])
    s.update_state_after_alloc(req, 0)
    s.update_state_after_alloc(req, 1)
    meta = s.build_connector_meta(scheduler_output=None)
    assert set(meta.saves) == {"h1", "h2"}

    # Worker reports both saves complete.
    s.update_connector_output(_WorkerOutput(saves=["h1", "h2"]))
    assert s.has_cache_item("h1") is True
    assert s.has_cache_item("h2") is True

    # Now reload both.
    s.update_state_after_alloc(req, 0)
    s.update_state_after_alloc(req, 1)
    meta2 = s.build_connector_meta(scheduler_output=None)
    assert set(meta2.loads) == {"h1", "h2"}
    s.shutdown()


def test_loads_only_serves_hashes_touched_this_step(monkeypatch):
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=2)
    _seed_cached(s, "b", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "a" in meta.loads
    assert "b" not in meta.loads
    s.shutdown()


def test_repeated_reload_same_step_loads_once(monkeypatch):
    """The same mm_hash requested twice in one step must appear in
    meta.loads exactly once."""
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert list(meta.loads.keys()).count("a") == 1
    s.shutdown()


def test_cancel_pending_load_unpins_cache_before_dispatch(monkeypatch):
    s = _make_scheduler(monkeypatch, num_blocks=2)
    try:
        _seed_cached(s, "a", n_blocks=2)
        s.update_state_after_alloc(_Request([_Feature("a")]), 0)

        assert s.cancel_pending_load("a")
        assert not s.cancel_pending_load("a")
        s.update_state_after_alloc(_Request([_Feature("b", length=2)]), 0)
        meta = s.build_connector_meta(scheduler_output=None)

        assert not meta.loads
        assert "b" in meta.saves
    finally:
        s.shutdown()


def test_load_not_emitted_for_uncached_entry(monkeypatch):
    """A feature that was never saved must not appear in meta.loads."""
    s = _make_scheduler(monkeypatch)
    s.update_state_after_alloc(_Request([_Feature("missing")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert meta.loads == {}
    s.shutdown()


def test_load_pin_protects_blocks_until_completion(monkeypatch):
    """Loaded blocks stay pinned until the worker reports the load memcpy
    complete. Observable: a save that needs eviction cannot reclaim a
    still-pinned loaded entry, but can once the completion report arrives."""
    # 2 blocks, both occupied by "a" (ready).
    s = _make_scheduler(monkeypatch, num_blocks=2)
    _seed_cached(s, "a", n_blocks=2)

    # Load "a" — pins it.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "a" in meta.loads
    (transfer_id,) = _load_ids(meta)

    # Try to save "b" (needs 2 blocks, but "a" is pinned) — must fail.
    s.update_state_after_alloc(_Request([_Feature("b", length=2)]), 0)
    meta2 = s.build_connector_meta(scheduler_output=None)
    assert "b" not in meta2.saves  # can't evict pinned "a"

    # The one participant reports the load complete → "a" unpins. Now "b" can
    # evict it.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    s.update_state_after_alloc(_Request([_Feature("b", length=2)]), 0)
    meta3 = s.build_connector_meta(scheduler_output=None)
    assert "b" in meta3.saves
    s.shutdown()


def _can_evict(s: ECCPUScheduler, mm_hash: str, n_blocks: int) -> bool:
    """Whether a new save of `mm_hash` can claim `n_blocks`, i.e. whether the
    blocks currently held by other entries are reclaimable."""
    s.update_state_after_alloc(_Request([_Feature(mm_hash, length=n_blocks)]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    return mm_hash in meta.saves


def test_load_needs_every_participant_before_unpin(monkeypatch):
    """With two participating ranks, one report must not release the pin.

    This is the multi-rank case: each rank copies the same CPU blocks into its
    own GPU memory, so the blocks stay in use until the last rank is done.
    """
    s = _make_scheduler(monkeypatch, num_blocks=2, tensor_parallel_size=2)
    _seed_cached(s, "a", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_output=None))

    # First rank reports: still in use by the second, so "a" must hold.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert _can_evict(s, "b", 2) is False
    assert s.has_pending_push_work() is True

    # Second rank reports: now it is genuinely free.
    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert s.has_pending_push_work() is False
    assert _can_evict(s, "c", 2) is True
    s.shutdown()


def test_ray_load_needs_every_participant_before_unpin(monkeypatch):
    """RayExecutorV2 aggregates one report per TP x PCP rank, so a single
    report must not release the pin either."""
    s = _make_scheduler(
        monkeypatch,
        num_blocks=2,
        tensor_parallel_size=2,
        executor_backend="ray",
    )
    _seed_cached(s, "a", n_blocks=2)

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (transfer_id,) = _load_ids(s.build_connector_meta(scheduler_output=None))

    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert _can_evict(s, "b", 2) is False
    assert s.has_pending_push_work() is True

    s.update_connector_output(_WorkerOutput(loads=[transfer_id]))
    assert s.has_pending_push_work() is False
    assert _can_evict(s, "c", 2) is True
    s.shutdown()


def test_late_report_does_not_release_a_later_load_of_same_hash(monkeypatch):
    """A straggling report from one dispatch must not release the pin taken by
    a subsequent dispatch of the same mm_hash.

    This is what the transfer id is for: mm_hash identifies a cache entry, not
    a transfer, so it cannot tell the two dispatches apart.
    """
    s = _make_scheduler(monkeypatch, num_blocks=2, tensor_parallel_size=2)
    _seed_cached(s, "a", n_blocks=2)

    # First dispatch, fully reported by both ranks → pin released.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (first_id,) = _load_ids(s.build_connector_meta(scheduler_output=None))
    s.update_connector_output(_WorkerOutput(loads=[first_id, first_id]))
    assert s.has_pending_push_work() is False

    # Second dispatch of the same hash takes a fresh pin.
    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    (second_id,) = _load_ids(s.build_connector_meta(scheduler_output=None))
    assert second_id != first_id

    # A replayed report for the first dispatch must be ignored entirely.
    s.update_connector_output(_WorkerOutput(loads=[first_id, first_id]))
    assert s.has_pending_push_work() is True
    assert _can_evict(s, "b", 2) is False
    s.shutdown()


def test_region_full_skips_save_and_never_blocks(monkeypatch):
    """When the region is fully occupied by pinned entries, new saves are
    silently skipped and ensure_cache_available never blocks."""
    s = _make_scheduler(monkeypatch, num_blocks=1)
    _seed_cached(s, "pinned", n_blocks=1)
    s._cache.pin("pinned")

    req = _Request([_Feature("new", length=1)])
    assert s.ensure_cache_available(req, 0) is True

    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "new" not in meta.saves
    assert s.has_cache_item("new") is False

    s._cache.unpin("pinned")
    s.shutdown()


def test_oversized_remote_encoding_is_rejected_before_alloc(monkeypatch):
    """A remote encoding larger than the region is refused before alloc.

    Admission treats `_RemoteUnavailable` as a fallback, so the error must be
    raised here instead of tripping the cache's internal assertion or waiting
    for a transfer that can never fit.
    """
    s = _make_scheduler(monkeypatch, num_blocks=2, ec_role="ec_consumer")
    width = s._vllm_config.model_config.get_inputs_embeds_size()
    size_bytes = 5 * width * s._dtype.itemsize

    with pytest.raises(sched_mod._RemoteUnavailable, match="shared region"):
        s._start_xfer("big", {}, size_bytes, (5, width))
    assert s._cache.get("big") is None
    s.shutdown()


def test_producer_only_never_emits_loads(monkeypatch):
    """A producer-only scheduler must never populate meta.loads, even when
    entries are ready."""
    s = _make_scheduler(monkeypatch, ec_role="ec_producer")
    req = _Request([_Feature("h1", length=1)])

    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "h1" in meta.saves
    assert meta.loads == {}

    s.update_connector_output(_WorkerOutput(saves=["h1"]))

    # Even if we re-encounter the same feature, no load.
    s.update_state_after_alloc(req, 0)
    meta2 = s.build_connector_meta(scheduler_output=None)
    assert meta2.loads == {}
    s.shutdown()


def test_consumer_only_never_emits_saves(monkeypatch):
    """A consumer-only scheduler must never populate meta.saves."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    _seed_cached(s, "a", n_blocks=1)

    req = _Request([_Feature("a", length=1)])
    s.update_state_after_alloc(req, 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert meta.saves == {}
    assert "a" in meta.loads
    s.shutdown()


def test_consumer_only_has_cache_item(monkeypatch):
    """Consumer-only: has_cache_item works normally for ready entries."""
    s = _make_scheduler(monkeypatch, ec_role="ec_consumer")
    assert s.has_cache_item("a") is False
    _seed_cached(s, "a", n_blocks=1)
    assert s.has_cache_item("a") is True
    s.shutdown()


def test_save_not_emitted_for_already_cached_entry(monkeypatch):
    """An entry already in the cache (from a prior save) must not trigger
    a second allocation or appear in meta.saves again."""
    s = _make_scheduler(monkeypatch)
    req = _Request([_Feature("h1", length=1)])

    # First encounter → save.
    s.update_state_after_alloc(req, 0)
    meta1 = s.build_connector_meta(scheduler_output=None)
    assert "h1" in meta1.saves

    # Second encounter (same step or later) → no save.
    s.update_state_after_alloc(req, 0)
    meta2 = s.build_connector_meta(scheduler_output=None)
    assert "h1" not in meta2.saves
    s.shutdown()


# ── completion reporting (update_connector_output) ──────────────────────────


def test_update_connector_output_ignores_foreign_meta(monkeypatch):
    """A worker output whose payload is not an ECCPUWorkerMetadata is a
    no-op — no cache mutation, no crash."""
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=1)

    class _Foreign:
        ec_connector_worker_meta = object()

    s.update_connector_output(_Foreign())  # must not raise
    assert s.has_cache_item("a") is True
    s.shutdown()


def test_update_connector_output_ignores_unknown_report(monkeypatch):
    """Reports for a never-seen save hash or a transfer id this scheduler never
    dispatched are dropped rather than mutating unrelated state."""
    s = _make_scheduler(monkeypatch)
    s.update_connector_output(_WorkerOutput(saves=["gone"], loads=[4242]))
    assert s.has_cache_item("gone") is False
    s.shutdown()


# ── has_pending_push_work ───────────────────────────────────────────────────


def test_has_pending_push_work_tracks_inflight_save(monkeypatch):
    """A dispatched-but-unconfirmed save keeps push work pending until the
    completion report marks it ready."""
    s = _make_scheduler(monkeypatch)
    assert s.has_pending_push_work() is False

    s.update_state_after_alloc(_Request([_Feature("h1", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)
    assert s.has_pending_push_work() is True  # save not yet confirmed

    s.update_connector_output(_WorkerOutput(saves=["h1"]))
    assert s.has_pending_push_work() is False
    s.shutdown()


def test_has_pending_push_work_tracks_inflight_load(monkeypatch):
    """A dispatched-but-unconfirmed load keeps push work pending until the
    unpin completion report arrives."""
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "a", n_blocks=1)
    assert s.has_pending_push_work() is False  # ready + unpinned

    s.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert s.has_pending_push_work() is True  # pinned, awaiting unpin

    s.update_connector_output(_WorkerOutput(loads=_load_ids(meta)))
    assert s.has_pending_push_work() is False
    s.shutdown()


def test_request_shutdown_drops_p2p_keep_alive(monkeypatch):
    """An idle P2P scheduler stops keeping the engine alive at shutdown."""
    s = _make_scheduler(monkeypatch)
    s._nixl_enabled = True
    s._producer_session = MagicMock()
    s._producer_session.has_in_flight.return_value = False
    assert s.has_pending_push_work() is True

    s.request_shutdown()
    assert s.has_pending_push_work() is False
    s._producer_session.stop_granting.assert_called_once_with()

    s._nixl_enabled = False
    s.shutdown()


def test_request_shutdown_keeps_inflight_read_grant_pending(monkeypatch):
    s = _make_scheduler(monkeypatch)
    _seed_cached(s, "h1", n_blocks=1)
    data = MagicMock()
    data.get_agent_metadata.return_value = b"meta"
    data.get_mem_descriptor.return_value = b"desc"
    s._nixl_enabled = True
    s._producer_session = ProducerSession(
        transport=MagicMock(), data=data, cache=s._cache, compat_hash="hash"
    )
    req = XferReq(
        mm_hash="h1", compatibility_hash="hash", session_id="sess", request_id=1
    )
    assert s._producer_session._grant_or_nack(req).status == XferStatus.OK

    s.request_shutdown()
    assert s.has_pending_push_work() is True

    data.get_new_notifs.return_value = {"agent": [b"sess:1:h1"]}
    s.build_connector_meta(scheduler_output=None)
    assert s.has_pending_push_work() is False

    s._nixl_enabled = False
    s.shutdown()


def test_request_shutdown_keeps_inflight_work_pending(monkeypatch):
    """In-flight work still holds the engine after a shutdown request."""
    s = _make_scheduler(monkeypatch)
    s._nixl_enabled = True
    s.update_state_after_alloc(_Request([_Feature("h1", length=1)]), 0)
    s.build_connector_meta(scheduler_output=None)

    s.request_shutdown()
    assert s.has_pending_push_work() is True

    s.update_connector_output(_WorkerOutput(saves=["h1"]))
    assert s.has_pending_push_work() is False

    s._nixl_enabled = False
    s.shutdown()


def test_connector_forwards_request_shutdown(monkeypatch):
    c = _make_events_connector(monkeypatch, num_blocks=4)
    c.connector_scheduler._nixl_enabled = True
    assert c.has_pending_push_work() is True

    c.request_shutdown()
    assert c.has_pending_push_work() is False

    c.connector_scheduler._nixl_enabled = False
    c.shutdown()


# ── reset ───────────────────────────────────────────────────────────────────


def test_connector_reset_drops_ready_entries(monkeypatch):
    """After a weight update the region's encodings are stale: a connector
    reset must stop serving them and return their blocks."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    monkeypatch.setattr(ECCPUConnector, "_make_scheduler", lambda self, cfg: s)
    connector = ECCPUConnector(create_ec_vllm_config(), ECConnectorRole.SCHEDULER)
    _seed_cached(s, "a", n_blocks=2)

    connector.reset()

    assert connector.has_cache_item("a") is False
    connector.update_state_after_alloc(_Request([_Feature("a")]), 0)
    meta = connector.build_connector_meta(scheduler_output=None)
    # No load of the stale copy; the re-encoded output is saved fresh instead.
    assert meta.loads == {}
    assert "a" in meta.saves
    s.shutdown()


def test_reset_does_not_serve_entries_in_flight_at_reset(monkeypatch):
    """Entries held across a reset (a dispatched load, an unconfirmed save)
    keep their blocks until released, then are dropped instead of served."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    _seed_cached(s, "loading", n_blocks=1)
    s.update_state_after_alloc(_Request([_Feature("loading")]), 0)
    s.update_state_after_alloc(_Request([_Feature("saving")]), 0)
    meta = s.build_connector_meta(scheduler_output=None)
    assert "saving" in meta.saves

    s.reset()
    assert _can_evict(s, "c", 1) is False  # both blocks still held

    s.update_connector_output(_WorkerOutput(saves=["saving"], loads=_load_ids(meta)))
    assert s.has_cache_item("loading") is False
    assert s.has_cache_item("saving") is False
    assert s.has_pending_push_work() is False
    assert _can_evict(s, "d", 2) is True
    s.shutdown()


def _make_events_connector(monkeypatch, num_blocks: int) -> ECCPUConnector:
    region = ECSharedRegion(
        engine_id=str(uuid.uuid4()), num_blocks=num_blocks, block_size_bytes=_BS
    )
    monkeypatch.setattr(sched_mod, "create_ec_shared_region", lambda cfg: region)
    return ECCPUConnector(
        create_ec_vllm_config(
            ec_events_config=ECEventsConfig(enable_ec_cache_events=True)
        ),
        ECConnectorRole.SCHEDULER,
    )


def test_reset_drops_events_queued_before_it(monkeypatch):
    """The engine publishes `AllECCleared` before draining connector events,
    so a pre-reset `ECStored` drained afterwards would announce a stale entry."""
    c = _make_events_connector(monkeypatch, num_blocks=1)
    c.update_state_after_alloc(_Request([_Feature("A", length=1)]), 0)
    c.build_connector_meta(scheduler_output=None)
    c.update_connector_output(_WorkerOutput(saves=["A"]))  # queues ECStored

    c.reset()
    assert c.take_events() == []
    c.shutdown()


def test_reset_save_in_flight_reports_no_store(monkeypatch):
    """A save dispatched before the reset and confirmed after it holds a
    pre-reset embedding, so it must not be announced."""
    c = _make_events_connector(monkeypatch, num_blocks=1)
    c.update_state_after_alloc(_Request([_Feature("A", length=1)]), 0)
    c.build_connector_meta(scheduler_output=None)

    c.reset()
    c.update_connector_output(_WorkerOutput(saves=["A"]))
    assert c.take_events() == []
    assert c.has_cache_item("A") is False
    c.shutdown()


# ── shutdown ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("backend", "keeps_name"), [("ray", False), ("mp", True)])
def test_scheduler_unlinks_the_region_at_startup_only_with_ray(
    monkeypatch, backend, keeps_name
):
    """Ray kills workers without running their cleanup, so the name must be gone
    while both sides still share the memory. A snapshot of a local engine needs
    the name."""
    engine_id = str(uuid.uuid4())
    worker_region, scheduler_region = (
        ECSharedRegion(engine_id=engine_id, num_blocks=2, block_size_bytes=_BS)
        for _ in range(2)
    )
    monkeypatch.setattr(
        sched_mod, "create_ec_shared_region", lambda cfg: scheduler_region
    )
    config = create_ec_vllm_config()
    config.parallel_config.distributed_executor_backend = backend
    s = ECCPUScheduler(config)
    try:
        assert os.path.exists(worker_region._mmap_path) == keeps_name
        worker_region.blocks[1].fill_(7)
        assert (scheduler_region.blocks[1] == 7).all()
    finally:
        s.shutdown()
        worker_region.cleanup()


def test_shutdown_disables_roles_and_cleans_region(monkeypatch):
    """After shutdown the scheduler serves no items and the region is
    cleaned up."""
    s = _make_scheduler(monkeypatch, num_blocks=2)
    _seed_cached(s, "a", n_blocks=2)
    assert s.has_cache_item("a") is True

    s.shutdown()
    assert s.has_cache_item("a") is False  # consumer role disabled


# ── collect_stats ────────────────────────────────────────────────────────────


def test_collect_stats_false_propagates_metadata_and_skips_stats(monkeypatch):
    s = _make_scheduler(monkeypatch, num_blocks=4)
    req = _Request([_Feature("a", 2)])

    # Default collect_stats=True records counters and propagates True.
    s._record_fallback(req, "a")
    assert s.build_connector_meta(MagicMock()).collect_stats is True
    assert s.get_ec_connector_stats() is not None

    # Disabling collect_stats clears queued stats, skips future counters,
    # and propagates collect_stats=False in step metadata.
    s._record_fallback(_Request([_Feature("b", 2)]), "b")
    s.set_collect_stats(False)
    assert s.get_ec_connector_stats() is None

    s.prepare_local_save(_Request([_Feature("c", 2)]), 0)
    s._record_fallback(_Request([_Feature("d", 2)]), "d")
    meta = s.build_connector_meta(MagicMock())
    assert meta.collect_stats is False
    assert s.get_ec_connector_stats() is None
