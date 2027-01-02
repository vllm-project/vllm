# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for P2PSecondaryTierManager.

Tests the manager's job routing, session lifecycle, and result collection
using fake transport and session objects.
"""

from __future__ import annotations

import logging
import mmap
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from tests.v1.kv_offload.conftest import (
    TEST_HASH_ALGO,
    elapse_p2p_retention_window,
    make_offloading_config,
    positions_for,
)
from tests.v1.kv_offload.tiering.test_tiering_offloading import _mock_mmap_region
from vllm.utils.hashing import get_hash_fn_by_name, sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import (
    DEFAULT_NONE_HASH_SEED,
    hash_block_tokens,
    init_none_hash,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    OffloadKey,
    OffloadPolicy,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec, CPUOffloadingMetrics
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    TieringOffloadingMetrics,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.example.manager import ExampleSecondaryTierManager
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    JobKind,
    TieringOffloadingManager,
    TieringTransferJob,
)
from vllm.v1.kv_offload.tiering.p2p import manager as manager_module
from vllm.v1.kv_offload.tiering.p2p.manager import (
    _RECONNECT_MAX_BACKOFF_S,
    _RETAINED_HOLD_CAP_S,
    _UNBOUND_STORE_TIMEOUT_S,
    P2PSecondaryTierManager,
    _parse_dest,
    _parse_source,
)
from vllm.v1.kv_offload.tiering.p2p.session import (
    LoadResult,
    SessionCloseResult,
    SessionPollResult,
    StoreResult,
)
from vllm.v1.kv_offload.tiering.p2p.session.client import _LOOKUP_TIMEOUT_S
from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
    TYPE_KEY,
    ConnectMsg,
    DisconnectMsg,
    TransferDoneMsg,
)
from vllm.v1.kv_offload.tiering.p2p.session.server import StoreDrainResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parent_ctx(view, lock=None):
    return ParentContext(lock or threading.Lock(), view)


def _remote_prefiller_kv_params(
    remote_host: str = "10.0.0.1",
    remote_port: int = 8000,
    kv_request_id: str = "req-1",
) -> dict:
    """Decoder-side kv_transfer_params: `remote_prefiller` sub-dict carries
    kv_request_id + remote_host + remote_port."""
    return {
        "remote_prefiller": {
            "kv_request_id": kv_request_id,
            "remote_host": remote_host,
            "remote_port": remote_port,
        },
    }


def _remote_kv_source_kv_params(
    remote_host: str = "10.0.0.1",
    remote_port: int = 8000,
    kv_request_id: str = "req-1",
) -> dict:
    """Symmetric-P2P consumer kv_transfer_params: `remote_kv_source` sub-dict has
    the same shape as `remote_prefiller` (kv_request_id + remote_host + port)."""
    return {
        "remote_kv_source": {
            "kv_request_id": kv_request_id,
            "remote_host": remote_host,
            "remote_port": remote_port,
        },
    }


def _remote_decoder_kv_params(kv_request_id: str = "req-1") -> dict:
    """Prefiller-side kv_transfer_params: `remote_decoder` sub-dict carries
    kv_request_id only."""
    return {"remote_decoder": {"kv_request_id": kv_request_id}}


def _req_context(kv_params: dict | None = None, req_id: str = "test") -> ReqContext:
    return ReqContext(req_id=req_id, kv_transfer_params=kv_params)


def _open_request(
    monkeypatch: pytest.MonkeyPatch,
    mgr: P2PSecondaryTierManager,
    kv_params: dict | None = None,
    req_id: str = "test",
) -> ReqContext:
    """Start a request on a stubbed manager whose outbound sessions open."""
    monkeypatch.setattr(
        mgr, "_get_or_create_session", lambda peer_id: _FakeSession(peer_id=peer_id)
    )
    ctx = _req_context(kv_params, req_id=req_id)
    mgr.on_new_request(ctx)
    return ctx


def _job_metadata(
    job_id: int,
    keys: list[OffloadKey] | None = None,
    chunk_ids: list[int] | None = None,
    kv_params: dict | None = None,
    req_id: str = "test",
    is_promotion: bool = False,
) -> TransferJob:
    if keys is None:
        keys = [OffloadKey(b"key1")]
    if chunk_ids is None:
        chunk_ids = list(range(len(keys)))
    if is_promotion:
        return TieringTransferJob(
            job_id=job_id,
            keys=keys,
            kind=JobKind.PROMOTION,
            alloc_fn=lambda requested_keys, _positions, _ctx: (
                list(requested_keys),
                np.array(chunk_ids),
            ),
            req_context=_req_context(kv_params, req_id=req_id),
        )
    return TieringTransferJob(
        job_id=job_id,
        keys=keys,
        chunk_ids=np.array(chunk_ids),
        kind=JobKind.STORE,
        req_context=_req_context(kv_params, req_id=req_id),
    )


def _fill_chunks(
    view: memoryview,
    row_bytes: int,
    chunk_ids: Sequence[int],
    pattern: bytes = b"\x5a",
) -> None:
    flat = view.cast("B")
    repeats = (row_bytes + len(pattern) - 1) // len(pattern)
    row = (pattern * repeats)[:row_bytes]
    for chunk_id in chunk_ids:
        start = int(chunk_id) * row_bytes
        dest = flat[start : start + row_bytes]
        if dest:
            dest[:] = row[: len(dest)]


def _make_manager(lock: threading.Lock | None = None) -> P2PSecondaryTierManager:
    """Create a manager with stubbed __init__."""
    mgr = P2PSecondaryTierManager.__new__(P2PSecondaryTierManager)
    mgr.tier_type = "p2p"
    mgr.manager_lock = lock or threading.Lock()
    mgr._bp_detector = None
    mgr._local_id = "127.0.0.1:7777"
    mgr._hash_seed = "0"
    mgr._reference_hash = b"reference"
    mgr._block_size_bytes = 16
    mgr._primary_kv_view = memoryview(bytearray(128 * 16)).cast("B", shape=(128, 16))
    mgr._finished_jobs = []
    mgr._failed_req_ids = set()
    mgr._fetching = {}
    mgr._load_job_to_req_id = {}
    mgr._load_sentinels = {}
    mgr._destination_validation_failures = {}
    mgr._sessions = {}
    mgr._reaped_sessions = []
    mgr._reconnect_backoff = {}
    mgr._data_plane_faults = {}
    mgr._kv_to_session = {}
    mgr._kv_to_req_ids = {}
    mgr._unbound_stores = {}
    mgr._skipped_prefill_ids = set()
    mgr._reaped_stores = {}
    mgr._unbound_store_timeout_s = _UNBOUND_STORE_TIMEOUT_S
    mgr._failed_serve_ctxs = []
    mgr._retained = {}
    mgr._retained_force_released = 0
    return mgr


def _attach_fake_transports(mgr: P2PSecondaryTierManager) -> None:
    """Give a stubbed manager inert control/data transports.

    The shipped configuration runs the tier-poll thread, which drives
    _poll_once() -> _control.poll()/session.poll() and shutdown()'s
    _control.close()/_data.close(). A stub built with __new__ has none.
    """

    class _Control:
        def poll(self):
            return []

        def close(self) -> None:
            pass

    class _Data:
        def remove_remote_peer(self, pid):
            pass

        def cancel(self, ids, mode="immediate"):
            return []

        def poll(self, peer_id=None):
            return SimpleNamespace(done=[], failed=[])

        def close(self) -> None:
            pass

    mgr._control = _Control()
    mgr._data = _Data()


def _init_offloading_spec(
    *,
    store_triggers: tuple[StoreTrigger, ...] = (StoreTrigger.ON_COMPUTE,),
    hash_algo: str = TEST_HASH_ALGO,
) -> SimpleNamespace:
    """Minimal offloading_spec for driving the real __init__."""
    return SimpleNamespace(
        config=SimpleNamespace(
            parallel=SimpleNamespace(data_parallel_index=0),
            cache=SimpleNamespace(hash_algo=hash_algo),
        ),
        async_init=False,
        blocks_per_chunk=1,
        store_triggers=store_triggers,
    )


def _make_real_load_manager(
    monkeypatch: pytest.MonkeyPatch,
    view: memoryview | None = None,
    num_chunks: int = 2,
    row_bytes: int = 16,
    lock: threading.Lock | None = None,
) -> tuple[P2PSecondaryTierManager, memoryview, _FakeSession]:
    """Build a real manager with the fake session harness and CPU memory."""
    monkeypatch.setattr(manager_module, "NixlTransport", lambda *a, **k: object())
    monkeypatch.setattr(manager_module, "ZmqTransport", lambda *a, **k: object())
    monkeypatch.setattr(
        manager_module.FileMapper,
        "from_offloading_spec",
        lambda **k: SimpleNamespace(get_run_config=lambda: {}),
    )
    if view is None:
        view = memoryview(bytearray(num_chunks * row_bytes)).cast(
            "B", shape=(num_chunks, row_bytes)
        )
    mgr = P2PSecondaryTierManager(
        offloading_spec=_init_offloading_spec(),
        parent_ctx=_parent_ctx(view, lock),
    )
    mgr._control = SimpleNamespace(poll=lambda: [])
    peer_id = "10.0.0.1:8000"
    session = _FakeSession(peer_id=peer_id)
    mgr._sessions[peer_id] = session
    return mgr, view, session


# ---------------------------------------------------------------------------
# Tests for __init__ hash seed resolution
# ---------------------------------------------------------------------------


class TestInitHashSeed:
    def _build(
        self, monkeypatch, hash_algo: str = TEST_HASH_ALGO
    ) -> P2PSecondaryTierManager:
        monkeypatch.setattr(manager_module, "NixlTransport", lambda *a, **k: object())
        monkeypatch.setattr(manager_module, "ZmqTransport", lambda *a, **k: object())
        monkeypatch.setattr(
            manager_module.FileMapper,
            "from_offloading_spec",
            lambda **k: SimpleNamespace(get_run_config=lambda: {}),
        )
        return P2PSecondaryTierManager(
            offloading_spec=_init_offloading_spec(hash_algo=hash_algo),
            parent_ctx=_parent_ctx(memoryview(bytearray(16))),
        )

    def test_missing_pythonhashseed_uses_default(self, monkeypatch):
        """P2P falls back to the deterministic default seed when unset."""
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        mgr = self._build(monkeypatch)
        init_none_hash(sha256)
        assert mgr._get_hash_seed() == DEFAULT_NONE_HASH_SEED

    def test_pythonhashseed_set_succeeds(self, monkeypatch):
        """With PYTHONHASHSEED set, the handshake advertises it."""
        monkeypatch.setenv("PYTHONHASHSEED", "12345")
        mgr = self._build(monkeypatch)
        init_none_hash(sha256)
        assert mgr._get_hash_seed() == "12345"

    def test_seed_resolved_after_init_none_hash(self, monkeypatch):
        """The seed is read lazily, not at construction time.

        This tier is built before init_none_hash runs, and a non-cryptographic
        hash algorithm seeds NONE_HASH randomly, so resolving in __init__ would
        advertise a value that does not match the NONE_HASH actually in use.
        """
        monkeypatch.delenv("PYTHONHASHSEED", raising=False)
        mgr = self._build(monkeypatch)
        assert mgr._hash_seed is None
        monkeypatch.setattr(
            manager_module, "get_none_hash_seed", lambda: "random-seed-abc"
        )
        assert mgr._get_hash_seed() == "random-seed-abc"

    @pytest.mark.parametrize(
        "algo, other", [("sha256", "sha256_cbor"), ("sha256_cbor", "sha256")]
    )
    def test_reference_hash_depends_only_on_the_algorithm(
        self, monkeypatch, algo, other
    ):
        """NONE_HASH is process-global: a second engine may set it with another
        algorithm, and the tier is built before its own engine sets it."""
        monkeypatch.setattr(kv_cache_utils, "_NONE_HASH_SEED", None)
        # Set before deleting: it may not exist yet, and this restores it.
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", b"", raising=False)
        monkeypatch.delattr(kv_cache_utils, "NONE_HASH")
        before = self._build(monkeypatch, hash_algo=algo)._reference_hash

        monkeypatch.setenv("PYTHONHASHSEED", "1")
        init_none_hash(get_hash_fn_by_name(other))

        assert self._build(monkeypatch, hash_algo=algo)._reference_hash == before
        assert self._build(monkeypatch, hash_algo=other)._reference_hash != before

    @pytest.mark.parametrize("algo", ["sha256", "sha256_cbor"])
    def test_reference_hash_is_computed_like_a_block_hash(self, monkeypatch, algo):
        """Else equal reference hashes would say nothing about real blocks."""
        parent, tokens, extra_keys = ConnectMsg.REFERENCE_BLOCK
        mgr = self._build(monkeypatch, hash_algo=algo)
        assert mgr._reference_hash == hash_block_tokens(
            get_hash_fn_by_name(algo), parent, tokens, extra_keys
        )


class TestBackpressureRejected:
    def _patch_transports(self, monkeypatch) -> None:
        monkeypatch.setattr(manager_module, "NixlTransport", lambda *a, **k: object())
        monkeypatch.setattr(manager_module, "ZmqTransport", lambda *a, **k: object())
        monkeypatch.setattr(
            manager_module.FileMapper,
            "from_offloading_spec",
            lambda **k: SimpleNamespace(get_run_config=lambda: {}),
        )

    def test_explicit_backpressure_detector_rejected(self, monkeypatch):
        """An explicitly configured detector must fail fast for P2P.

        The generic store-latency detector cannot fail fast in PD mode and
        rendezvous time makes store latency an unreliable pressure signal,
        so P2P rejects it rather than degrading silently.
        """
        self._patch_transports(monkeypatch)
        with pytest.raises(ValueError, match="not supported for the P2P"):
            P2PSecondaryTierManager(
                offloading_spec=_init_offloading_spec(),
                parent_ctx=_parent_ctx(memoryview(bytearray(16))),
                backpressure_detector=object(),
            )

    def test_no_detector_constructs_normally(self, monkeypatch):
        self._patch_transports(monkeypatch)
        mgr = P2PSecondaryTierManager(
            offloading_spec=_init_offloading_spec(),
            parent_ctx=_parent_ctx(memoryview(bytearray(16))),
        )
        assert mgr.bp_detector is None


@pytest.mark.parametrize("access_mode", ["readwrite", "write", "read"])
def test_p2p_on_preemption_requires_read_only(monkeypatch, access_mode):
    monkeypatch.setattr(manager_module, "NixlTransport", lambda *a, **k: object())
    monkeypatch.setattr(manager_module, "ZmqTransport", lambda *a, **k: object())
    monkeypatch.setattr(
        manager_module.FileMapper,
        "from_offloading_spec",
        lambda **k: SimpleNamespace(get_run_config=lambda: {}),
    )
    spec = _init_offloading_spec(store_triggers=(StoreTrigger.ON_PREEMPTION,))
    parent = _parent_ctx(memoryview(bytearray(16)))
    if access_mode == "read":
        mgr = P2PSecondaryTierManager(spec, parent, access_mode=access_mode)
        assert not mgr.access_mode.can_write
    else:
        with pytest.raises(ValueError, match="writable P2P secondary tier"):
            P2PSecondaryTierManager(spec, parent, access_mode=access_mode)


# ---------------------------------------------------------------------------
# Tests for _peer_id_from_params
# ---------------------------------------------------------------------------


class TestPeerIdFromParams:
    def test_valid_params(self):
        result = manager_module._peer_id_from_params(
            {"remote_host": "10.0.0.1", "remote_port": 8000}
        )
        assert result == "10.0.0.1:8000"

    def test_missing_host(self):
        result = manager_module._peer_id_from_params({"remote_port": 8000})
        assert result is None

    def test_missing_port(self):
        result = manager_module._peer_id_from_params({"remote_host": "10.0.0.1"})
        assert result is None

    def test_empty_dict(self):
        result = manager_module._peer_id_from_params({})
        assert result is None


# ---------------------------------------------------------------------------
# Tests for lookup
# ---------------------------------------------------------------------------


class TestLookup:
    def test_lookup_returns_miss_without_kv_params(self, monkeypatch):
        mgr = _make_manager()
        ctx = _open_request(monkeypatch, mgr, kv_params=None)
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.MISS

    def test_lookup_returns_miss_without_required_fields(self, monkeypatch):
        mgr = _make_manager()
        ctx = _open_request(
            monkeypatch, mgr, kv_params={"remote_prefiller": {"remote_host": "x"}}
        )
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.MISS

    def test_lookup_returns_hit_for_valid_request(self, monkeypatch):
        mgr = _make_manager()
        ctx = _open_request(monkeypatch, mgr, kv_params=_remote_prefiller_kv_params())
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.HIT

    def test_lookup_returns_miss_for_failed_request(self, monkeypatch):
        mgr = _make_manager()
        ctx = _open_request(
            monkeypatch,
            mgr,
            _remote_prefiller_kv_params(kv_request_id="req-1"),
            req_id="req-1",
        )
        mgr._failed_req_ids.add(ctx.req_id)
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.MISS

    def test_lookup_returns_hit_for_different_request_id(self, monkeypatch):
        mgr = _make_manager()
        mgr._failed_req_ids.add("req-1")
        ctx = _open_request(
            monkeypatch,
            mgr,
            _remote_prefiller_kv_params(kv_request_id="req-2"),
            req_id="req-2",
        )
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.HIT

    def test_lookup_returns_miss_without_prefill_key(self, monkeypatch):
        """No `remote_prefiller` sub-dict means the request was not routed for
        remote prefill — local prefill should run instead, so lookup()
        returns MISS even when a stale `remote_decoder` block is present."""
        mgr = _make_manager()
        ctx = _open_request(monkeypatch, mgr, kv_params=_remote_decoder_kv_params())
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.MISS


# ---------------------------------------------------------------------------
# Tests for on_new_request offload policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kv_params,expected",
    [
        (_remote_decoder_kv_params(), OffloadPolicy.REQUEST_LEVEL),
        (None, OffloadPolicy.CHUNK_LEVEL),
        (_remote_prefiller_kv_params(), OffloadPolicy.CHUNK_LEVEL),
        ({"remote_decoder": {}}, OffloadPolicy.CHUNK_LEVEL),
    ],
    ids=["producer", "plain", "consumer", "producer_no_id"],
)
def test_on_new_request_policy(monkeypatch, kv_params, expected):
    """Only a producer leg carrying a kv_request_id widens to REQUEST_LEVEL."""
    mgr = _make_manager()
    monkeypatch.setattr(mgr, "_get_or_create_session", lambda peer_id: None)
    assert mgr.on_new_request(_req_context(kv_params=kv_params)).policy is expected


@pytest.mark.parametrize(
    "kv_params,expect_p2p_store",
    [
        (None, False),
        (_remote_prefiller_kv_params(), False),
        (_remote_decoder_kv_params(), True),
    ],
    ids=["local", "consumer", "producer"],
)
def test_primary_store_only_cascades_to_p2p_for_producers(
    monkeypatch, manager_lock, kv_params, expect_p2p_store
):
    p2p = _make_manager(manager_lock)
    p2p.locality = None
    _attach_fake_transports(p2p)
    monkeypatch.setattr(p2p, "_get_or_create_session", lambda peer_id: None)
    region = _mock_mmap_region(4)
    example = ExampleSecondaryTierManager(
        offloading_spec=SimpleNamespace(),
        parent_ctx=ParentContext(manager_lock, region.create_kv_memoryview()),
        tier_type="example",
    )
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=region)
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[p2p, example],
        tier_poll_interval_s=0,
    )
    ctx = ReqContext(req_id="req", kv_transfer_params=kv_params)
    keys = [OffloadKey(b"new-chunk")]
    try:
        tiering.on_new_request(ctx)
        assert (
            tiering.prepare_store(keys, [16], ctx, trigger=StoreTrigger.ON_COMPUTE)
            is not None
        )
        tiering.complete_store(keys, [16], ctx, trigger=StoreTrigger.ON_COMPUTE)

        # No P2P submission also means no primary read/pin or job accounting.
        assert {job.tier_idx for job in tiering._jobs.values()} == (
            {0, 1} if expect_p2p_store else {1}
        )
        assert example.lookup([keys[0]], ctx)[0] is LookupResult.HIT
        assert bool(p2p._unbound_stores) is expect_p2p_store
    finally:
        tiering.shutdown()


# ---------------------------------------------------------------------------
# Tests for serve_external_requests
# ---------------------------------------------------------------------------


class _RecordingParent:
    """Minimal ParentManager stub recording on_request_finished calls."""

    def __init__(self) -> None:
        self.finished: list[str] = []

    def on_new_request(self, ctx):
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        return RequestOffloadingContext()

    def lookup(self, keys, ctx):
        return [LookupResult.MISS] * len(keys)

    def claim_hits(self, keys, ctx):
        raise AssertionError("unreachable")

    def on_request_finished(self, ctx) -> None:
        self.finished.append(ctx.req_id)

    def on_demand(self, keys, at) -> None:
        pass


class _RecordingSession:
    """Fake P2PSession that records the parent it was served with."""

    def __init__(self) -> None:
        self.served_with: list[object] = []

    def serve_external_requests(self, parent) -> None:
        self.served_with.append(parent)

    def take_resolved_lookups(self) -> list[str]:
        return []


class TestServeExternalRequests:
    def test_flushes_failed_serve_ctxs_then_serves_each_session(self):
        """serve_external_requests releases the failed serves left by
        reaped sessions via parent.on_request_finished (clearing the
        queue), then delegates to every live session with the same parent."""
        mgr = _make_manager()
        ctx = ReqContext(req_id="p2p:peer:req-1:lu1")
        mgr._failed_serve_ctxs = [ctx]
        sess_a = _RecordingSession()
        sess_b = _RecordingSession()
        mgr._sessions = {"a": sess_a, "b": sess_b}  # type: ignore[dict-item]  # P2PSession stand-in

        parent = _RecordingParent()
        mgr.serve_external_requests(parent)

        # Failed serve released and queue cleared.
        assert parent.finished == ["p2p:peer:req-1:lu1"]
        assert mgr._failed_serve_ctxs == []
        # Every live session served with the same parent handle.
        assert sess_a.served_with == [parent]
        assert sess_b.served_with == [parent]

    def test_no_failed_serves_still_serves_sessions(self):
        mgr = _make_manager()
        sess = _RecordingSession()
        mgr._sessions = {"a": sess}  # type: ignore[dict-item]  # P2PSession stand-in

        parent = _RecordingParent()
        mgr.serve_external_requests(parent)

        assert parent.finished == []
        assert sess.served_with == [parent]


# ---------------------------------------------------------------------------
# Tests for submit_store
# ---------------------------------------------------------------------------


class TestSubmitStore:
    @pytest.mark.parametrize("params", [{}, {"remote_decoder": None}])
    def test_no_decode_succeeds_immediately(self, params):
        """An absent or null `remote_decoder` permits a local store."""
        mgr = _make_manager()
        job = _job_metadata(job_id=1, kv_params=params)
        mgr.submit_store(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=True)]

    def test_missing_kv_request_id_fails(self):
        """Missing kv_request_id inside `remote_decoder` fails the job."""
        mgr = _make_manager()
        params: dict = {"remote_decoder": {}}
        job = _job_metadata(job_id=1, kv_params=params)
        mgr.submit_store(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]

    def test_no_binding_yet_parks_in_unbound_stores(self):
        """submit_store without a bound session buffers the batch keyed
        by kv_request_id; no session is pre-created (peer_id is unknown
        to the producer at store time)."""
        mgr = _make_manager()
        job = _job_metadata(
            job_id=1,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[3, 4],
            kv_params=_remote_decoder_kv_params(kv_request_id="req-1"),
        )
        mgr.submit_store(job)

        assert mgr._sessions == {}
        assert mgr._finished_jobs == []
        batches = mgr._unbound_stores["req-1"]
        assert len(batches) == 1
        assert (
            batches[0].job_id,
            list(batches[0].keys),
            list(batches[0].block_ids),
        ) == (
            1,
            [b"k1", b"k2"],
            [3, 4],
        )

    def test_routes_to_bound_session(self):
        """If a session has already received FetchMsg for this
        kv_request_id (so _kv_to_session is populated), submit_store
        forwards directly to that session rather than re-buffering."""
        mgr = _make_manager()
        bound = _FakeSession(peer_id="10.0.0.1:8000", connected=True)
        mgr._kv_to_session["req-1"] = bound
        # Note: _sessions is intentionally untouched — this test isolates
        # the kv_request_id → session fast path.
        job = _job_metadata(
            job_id=7,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[3, 4],
            kv_params=_remote_decoder_kv_params(kv_request_id="req-1"),
        )
        mgr.submit_store(job)

        assert len(bound.stores_added) == 1
        kv_req_id, keys, _, job_id = bound.stores_added[0]
        assert (kv_req_id, keys, job_id) == ("req-1", [b"k1", b"k2"], 7)
        assert mgr._unbound_stores == {}
        assert mgr._finished_jobs == []

    def test_extra_top_level_keys_are_ignored(self):
        """Producer-side kv_transfer_params should not pre-create a
        session even when a stale caller still passes a top-level
        `remote_host`/`remote_port` next to `remote_decoder`."""
        mgr = _make_manager()
        params = _remote_decoder_kv_params()
        params["remote_host"] = "stale"
        params["remote_port"] = 12345
        job = _job_metadata(job_id=1, kv_params=params)
        mgr.submit_store(job)
        # No session pre-created, no peer-keyed state.
        assert mgr._sessions == {}
        assert "req-1" in mgr._unbound_stores


# ---------------------------------------------------------------------------
# Tests for submit_load
# ---------------------------------------------------------------------------


class TestSubmitLoad:
    def test_missing_params_fails(self):
        """Missing required kv_params fields fails the job."""
        mgr = _make_manager()
        job = _job_metadata(job_id=1, kv_params={})
        mgr.submit_load(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]

    def test_empty_keys_succeeds_immediately(self):
        """Empty key list succeeds immediately."""
        mgr = _make_manager()
        job = _job_metadata(
            job_id=1, keys=[], chunk_ids=[], kv_params=_remote_prefiller_kv_params()
        )
        mgr.submit_load(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=True)]

    def test_no_session_fails(self):
        """No session for peer fails and marks request failed."""
        mgr = _make_manager()
        job = _job_metadata(
            job_id=1, kv_params=_remote_prefiller_kv_params(), req_id="req-1"
        )
        mgr.submit_load(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]
        assert "req-1" in mgr._failed_req_ids

    def test_happy_path_with_active_session(self):
        """When the peer's session exists, submit_load forwards to
        session.request_blocks and does NOT add a finished result yet."""
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        existing = _FakeSession(peer_id=peer_id, connected=True)
        mgr._sessions[peer_id] = existing
        job = _job_metadata(
            job_id=42,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[5, 6],
            kv_params=_remote_prefiller_kv_params(kv_request_id="req-42"),
        )
        mgr.submit_load(job)

        assert existing.requests == [(42, "req-42")]
        assert mgr._finished_jobs == []
        assert "req-42" not in mgr._failed_req_ids

    @pytest.mark.parametrize("request_finished", [False, True])
    def test_untouched_destinations_fail_sentinel_validation(
        self, monkeypatch, request_finished
    ):
        mgr, view, session = _make_real_load_manager(monkeypatch)
        _fill_chunks(view, 16, [0], b"S")
        _fill_chunks(view, 16, [1], b"T")
        job = _job_metadata(
            job_id=101,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[0, 1],
            kv_params=_remote_prefiller_kv_params(kv_request_id="sentinel-req"),
            req_id="sentinel-req",
            is_promotion=True,
        )
        errors: list[str] = []
        monkeypatch.setattr(
            manager_module.logger,
            "error",
            lambda fmt, *args: errors.append(fmt % args),
        )
        mgr.on_new_request(job.req_context)

        mgr.submit_load(job)
        session._loads = [
            LoadResult(
                101,
                "sentinel-req",
                True,
                request_finished=request_finished,
            )
        ]

        assert list(mgr.get_finished_jobs()) == [JobResult(101, False)]
        assert ("sentinel-req" in mgr._failed_req_ids) is not request_finished
        assert errors
        assert "peer=10.0.0.1:8000" in errors[0]
        assert "kv_request_id=sentinel-req" in errors[0]
        assert mgr._destination_validation_failures["10.0.0.1:8000"] == 1
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_partially_overwritten_destinations_fail_sentinel_validation(
        self, monkeypatch
    ):
        mgr, view, session = _make_real_load_manager(monkeypatch)
        _fill_chunks(view, 16, [0], b"S")
        _fill_chunks(view, 16, [1], b"T")
        job = _job_metadata(
            job_id=102,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[0, 1],
            kv_params=_remote_prefiller_kv_params(),
            is_promotion=True,
        )

        mgr.submit_load(job)
        # Stop halfway through chunk 0 and fully write chunk 1.
        view.cast("B")[:8] = b"P" * 8
        _fill_chunks(view, 16, [1], b"R")
        session._loads = [LoadResult(102, "req-1", True)]

        assert list(mgr.get_finished_jobs()) == [
            JobResult(
                102,
                False,
                successful_keys=(OffloadKey(b"k2"),),
            )
        ]
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_partial_peer_success_cannot_publish_untouched_destination(
        self, monkeypatch
    ):
        """A peer-reported partial prefix still needs its claimed chunk written."""
        mgr, view, session = _make_real_load_manager(monkeypatch)
        key1 = OffloadKey(b"k1")
        key2 = OffloadKey(b"k2")
        job = _job_metadata(
            job_id=104,
            keys=[key1, key2],
            chunk_ids=[0, 1],
            kv_params=_remote_prefiller_kv_params(),
            is_promotion=True,
        )
        mgr.submit_load(job)
        session._loads = [
            LoadResult(
                104,
                "req-1",
                False,
                successful_keys=[key2],
            )
        ]

        assert list(mgr.get_finished_jobs()) == [JobResult(104, False)]
        assert mgr._destination_validation_failures["10.0.0.1:8000"] == 1

    def test_fully_overwritten_destinations_pass_sentinel_validation(self, monkeypatch):
        mgr, view, session = _make_real_load_manager(monkeypatch)
        job = _job_metadata(
            job_id=103,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[0, 1],
            kv_params=_remote_prefiller_kv_params(),
        )

        mgr.submit_load(job)
        _fill_chunks(view, 16, [0], b"R")
        _fill_chunks(view, 16, [1], b"Q")
        session._loads = [LoadResult(103, "req-1", True)]

        assert list(mgr.get_finished_jobs()) == [JobResult(103, True)]
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_sentinel_guards_reject_invalid_and_overlapping_blocks(self, monkeypatch):
        mgr, _, session = _make_real_load_manager(monkeypatch)
        params = _remote_prefiller_kv_params()

        duplicate = _job_metadata(
            job_id=201,
            keys=[OffloadKey(b"k1"), OffloadKey(b"k2")],
            chunk_ids=[0, 0],
            kv_params=params,
            is_promotion=True,
        )
        with pytest.raises(ValueError, match="duplicate destination block ids"):
            mgr.submit_load(duplicate)

        out_of_range = _job_metadata(
            job_id=202,
            keys=[OffloadKey(b"k1")],
            chunk_ids=[999],
            kv_params=params,
            is_promotion=True,
        )
        with pytest.raises(ValueError, match="out-of-range destination blocks"):
            mgr.submit_load(out_of_range)
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}
        assert session.requests == []

        first = _job_metadata(
            job_id=203,
            keys=[OffloadKey(b"k1")],
            chunk_ids=[0],
            kv_params=params,
            is_promotion=True,
        )
        mgr.submit_load(first)
        sentinel = mgr._load_sentinels[203]

        overlapping = _job_metadata(
            job_id=204,
            keys=[OffloadKey(b"k2")],
            chunk_ids=[0],
            kv_params=params,
            is_promotion=True,
        )
        with pytest.raises(RuntimeError, match="already guarded by load job 203"):
            mgr.submit_load(overlapping)

        assert mgr._load_sentinels == {203: sentinel}
        assert mgr._load_job_to_req_id == {203: "test"}
        assert session.requests == [(203, "req-1")]

    def test_sentinel_state_clears_when_request_blocks_raises(self, monkeypatch):
        mgr, _, session = _make_real_load_manager(monkeypatch)
        job = _job_metadata(
            job_id=211,
            chunk_ids=[0],
            kv_params=_remote_prefiller_kv_params(),
            is_promotion=True,
        )

        def request_blocks_raises(*args):
            raise RuntimeError("send failed")

        monkeypatch.setattr(session, "request_blocks", request_blocks_raises)
        with pytest.raises(RuntimeError, match="send failed"):
            mgr.submit_load(job)

        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_sentinel_state_clears_when_session_is_reaped(self, monkeypatch):
        mgr, _, session = _make_real_load_manager(monkeypatch)
        job = _job_metadata(
            job_id=221,
            chunk_ids=[0],
            kv_params=_remote_prefiller_kv_params(),
            is_promotion=True,
        )
        mgr.submit_load(job)
        session.alive = False
        session._close_jobs = [221]
        mgr._data = SimpleNamespace(remove_remote_peer=lambda _pid: None)

        assert list(mgr.get_finished_jobs()) == [JobResult(221, False)]
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_sentinel_failure_does_not_poison_later_loads_on_session(self, monkeypatch):
        mgr, view, session = _make_real_load_manager(monkeypatch)
        first = _job_metadata(
            job_id=231,
            keys=[OffloadKey(b"k1")],
            chunk_ids=[0],
            kv_params=_remote_prefiller_kv_params(kv_request_id="first"),
            req_id="first",
            is_promotion=True,
        )
        mgr.submit_load(first)
        session._loads = [LoadResult(231, "first", True)]

        assert list(mgr.get_finished_jobs()) == [JobResult(231, False)]
        assert mgr._load_sentinels == {}

        second = _job_metadata(
            job_id=232,
            keys=[OffloadKey(b"k2")],
            chunk_ids=[0],
            kv_params=_remote_prefiller_kv_params(kv_request_id="second"),
            req_id="second",
            is_promotion=True,
        )
        mgr.submit_load(second)
        view.cast("B")[:16] = b"R" * 16
        session._loads = [LoadResult(232, "second", True)]

        assert list(mgr.get_finished_jobs()) == [JobResult(232, True)]
        assert mgr._load_sentinels == {}
        assert mgr._load_job_to_req_id == {}

    def test_failed_load_does_not_publish_stale_destination_as_a_hit(
        self, monkeypatch, manager_lock
    ):
        primary = CPUPrimaryTierOffloadingManager(
            num_chunks=1, mmap_region=_mock_mmap_region(1, row_bytes=64)
        )
        mgr, view, session = _make_real_load_manager(
            monkeypatch, view=primary.get_kv_memoryview(), lock=manager_lock
        )
        tiering = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=primary,
            secondary_tiers=[mgr],
            tier_poll_interval_s=0.0,
        )
        ctx = _req_context(_remote_prefiller_kv_params())
        tiering.on_new_request(ctx)
        key = OffloadKey(b"stale-key")
        job = TieringTransferJob(
            job_id=104,
            keys=[key],
            kind=JobKind.PROMOTION,
            req_context=ctx,
            alloc_fn=lambda keys, positions, req_ctx: tiering._promotion_allocation(
                0, keys, positions, req_ctx
            ),
        )
        tiering._register_job(job, tier_idx=0)
        _fill_chunks(view, 64, [0], b"S")

        mgr.submit_load(job)
        session._loads = [LoadResult(104, "req-1", True)]
        tiering._process_finished_jobs()

        assert primary.lookup([key], ctx)[0] is LookupResult.MISS

    @pytest.mark.parametrize("symmetric", [False, True])
    @pytest.mark.parametrize("empty", [False, True])
    def test_pd_lookup_misses_after_first_fetch(self, monkeypatch, symmetric, empty):
        """Only a nonempty PD fetch consumes the request's one-time supply."""
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        session = _FakeSession(peer_id=peer_id)
        if symmetric:
            monkeypatch.setattr(
                session, "register_lookup", lambda *_: True, raising=False
            )
        mgr._sessions[peer_id] = session
        params = (
            _remote_kv_source_kv_params()
            if symmetric
            else _remote_prefiller_kv_params()
        )
        job = _job_metadata(
            job_id=1,
            keys=[] if empty else [OffloadKey(b"prompt")],
            chunk_ids=[] if empty else [0],
            kv_params=params,
        )
        ctx = job.req_context
        mgr.on_new_request(ctx)
        assert mgr.lookup([OffloadKey(b"prompt")], ctx)[0] is LookupResult.HIT

        mgr.submit_load(job)

        expected = (
            LookupResult.MISS if not symmetric and not empty else LookupResult.HIT
        )
        assert mgr.lookup([OffloadKey(b"prompt")], ctx)[0] is expected
        assert mgr.lookup([OffloadKey(b"generated")], ctx)[0] is expected
        # A fresh request has its own handoff, even with the same transfer ID.
        fresh = _req_context(kv_params=params, req_id="fresh")
        mgr.on_new_request(fresh)
        assert mgr.lookup([OffloadKey(b"prompt")], fresh)[0] is LookupResult.HIT

    def test_missing_consumer_flag_fails(self):
        """Peer fields present but neither do_remote_prefill nor
        do_p2p_fetch is set — submit_load fails the job rather than
        emit a stray FetchMsg."""
        mgr = _make_manager()
        params = {
            "remote_host": "10.0.0.1",
            "remote_port": 8000,
            "kv_request_id": "req-1",
        }
        job = _job_metadata(job_id=1, kv_params=params)
        mgr.submit_load(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]


# ---------------------------------------------------------------------------
# Tests for promotion latency metrics
# ---------------------------------------------------------------------------


class TestPromotionLatency:
    def test_p2p_load_without_transfer_time_records_promotion_latency(
        self, manager_lock
    ):
        """P2P load results omit transfer_time; the manager records promotion
        latency from job creation to completion."""
        p2p_tier = _make_manager(manager_lock)
        primary_tier = CPUPrimaryTierOffloadingManager(
            num_chunks=5, mmap_region=_mock_mmap_region(5)
        )
        tiering_manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=primary_tier,
            secondary_tiers=[p2p_tier],
            tier_poll_interval_s=0.0,
        )

        def primary_alloc_fn(keys, _positions, ctx):
            return tiering_manager._promotion_allocation(0, keys, {}, ctx)

        def write_destination(_job_id: int, block_ids: list[int]) -> None:
            _fill_chunks(
                p2p_tier._primary_kv_view,
                p2p_tier._block_size_bytes,
                block_ids,
                b"R",
            )

        session = _FakeSession(
            peer_id="10.0.0.1:8000",
            loads=[LoadResult(job_id=42, kv_request_id="req-1", success=True)],
            on_load=write_destination,
        )
        p2p_tier._sessions[session.peer_id] = session
        p2p_tier._control = SimpleNamespace(poll=lambda: [])

        ctx = _req_context(_remote_prefiller_kv_params())
        tiering_manager.on_new_request(ctx)
        job = TieringTransferJob(
            job_id=42,
            keys=[OffloadKey(b"key1")],
            kind=JobKind.PROMOTION,
            req_context=ctx,
            alloc_fn=primary_alloc_fn,
        )
        tiering_manager._register_job(job, tier_idx=0)

        reported_results: list[JobResult] = []
        get_finished_jobs = p2p_tier.get_finished_jobs

        def capture_finished_jobs():
            results = list(get_finished_jobs())
            reported_results.extend(results)
            return results

        p2p_tier.get_finished_jobs = capture_finished_jobs  # type: ignore[method-assign]
        p2p_tier.submit_load(job)
        assert session.requests == [(42, "req-1")]

        tiering_manager._process_finished_jobs()

        assert reported_results == [JobResult(job_id=42, success=True)]
        assert reported_results[0].transfer_time is None
        stats = tiering_manager.get_stats()
        assert stats is not None
        observations = stats.data["data"][TieringOffloadingMetrics.PROMOTION_LATENCY]
        assert len(observations[("1:p2p", "success")]) == 1


def test_pd_partial_promotion_does_not_refetch_tail(manager_lock):
    """A full primary must not turn a deferred PD tail into a second fetch."""
    from tests.v1.kv_offload.tiering.p2p.test_sessions import (
        FakeConnection,
        FakeDataTransport,
        _activate,
    )
    from vllm.v1.kv_offload.tiering.p2p.session import P2PSession
    from vllm.v1.kv_offload.tiering.p2p.session.protocol import FetchMsg

    peer = "10.0.0.1:8000"
    p2p_tier = _make_manager(manager_lock)
    p2p_tier.locality = None
    _attach_fake_transports(p2p_tier)
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=3, mmap_region=_mock_mmap_region(3)
    )
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[p2p_tier],
        tier_poll_interval_s=0.0,
    )
    conn = FakeConnection(peer_id=peer)
    session = P2PSession(
        peer_id=peer,
        local_id=p2p_tier._local_id,
        transport=FakeDataTransport(),
        local_block_len=4096,
        local_hash_seed="0",
        local_reference_hash=b"reference",
        conn=conn,
    )
    _activate(session, conn, peer_id=peer)
    p2p_tier._sessions[peer] = session

    # An in-flight write leaves only two chunks available for the PD prompt.
    other = ReqContext(req_id="other", kv_transfer_params=None)
    filler = OffloadKey(b"filler")
    assert primary.prepare_write([filler], {}, other) is not None
    ctx = ReqContext(req_id="pd", kv_transfer_params=_remote_prefiller_kv_params())
    tiering.on_new_request(ctx)
    prompt = [OffloadKey(f"prompt-{i}".encode()) for i in range(3)]

    def prefix_lookup():
        results = []
        for key in prompt:
            results.append(tiering.lookup([key], ctx)[0])
            if results[-1] is LookupResult.MISS:
                break
        return results

    def sent_fetch_rounds():
        return [
            msg[FetchMsg.ROUND_SEQ]
            for msg in conn._sent
            if msg[TYPE_KEY] == FetchMsg.TYPE
        ]

    pending = [LookupResult.HIT_PENDING] * len(prompt)
    assert prefix_lookup() == pending
    # The primary takes two chunks: the whole prompt is refused, and its
    # prefix commits and issues the single PD fetch.
    assert tiering.commit_hits(prompt, [16, 32, 48], ctx) is None
    assert tiering.commit_hits(prompt[:2], [16, 32], ctx) is not None
    tiering.on_schedule_end(
        ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=())
    )
    assert sent_fetch_rounds() == [0]

    # Free space before the deferred rescan: the tail the fetch left out must
    # still MISS, and the repeat commit fetches nothing more.
    primary.complete_write([filler], {}, other, success=False)
    assert primary._get_num_free_chunks() == 1
    assert prefix_lookup() == [*pending[:2], LookupResult.MISS]
    assert tiering.commit_hits(prompt[:2], [16, 32], ctx) is not None
    tiering.on_schedule_end(
        ScheduleEndContext(new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=())
    )
    assert sent_fetch_rounds() == [0]


def test_timed_out_load_holds_chunks_until_abort_ack(monkeypatch, manager_lock):
    """A timed-out P2P load fails at once but keeps its primary chunk out of
    the free pool: the peer may still be writing it. The AbortAck frees it."""
    from tests.v1.kv_offload.tiering.p2p.test_sessions import (
        FakeConnection,
        FakeDataTransport,
        _activate,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.tiering.p2p.session import P2PSession
    from vllm.v1.kv_offload.tiering.p2p.session import client as client_module
    from vllm.v1.kv_offload.tiering.p2p.session.client import _PD_LOAD_TIMEOUT_S
    from vllm.v1.kv_offload.tiering.p2p.session.protocol import AbortAckMsg

    now = [1000.0]
    monkeypatch.setattr(client_module.time, "monotonic", lambda: now[0])
    peer = "10.0.0.1:8000"
    p2p_tier = _make_manager(manager_lock)
    p2p_tier._control = SimpleNamespace(poll=lambda: [])
    region = _mock_mmap_region(4)
    primary = CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=region)
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=primary,
        secondary_tiers=[p2p_tier],
        tier_poll_interval_s=0.0,
    )
    conn = FakeConnection(peer_id=peer)
    session = P2PSession(
        peer_id=peer,
        local_id=p2p_tier._local_id,
        transport=FakeDataTransport(),
        local_block_len=4096,
        local_hash_seed="0",
        local_reference_hash=b"reference",
        conn=conn,
    )
    _activate(session, conn, peer_id=peer)
    p2p_tier._sessions[peer] = session

    key = OffloadKey(b"remote-block")
    ctx = _req_context(_remote_prefiller_kv_params())
    tiering.on_new_request(ctx)
    prepared = primary.prepare_write([key], {}, ctx)
    assert prepared is not None
    assert isinstance(prepared.store_spec, CPULoadStoreSpec)

    def alloc_fn(keys, _positions, _ctx):
        chunk_ids = prepared.store_spec.chunk_ids  # type: ignore[attr-defined]
        tiering._metrics.on_promotion_allocated(0, len(chunk_ids))
        return (list(keys), chunk_ids)

    job = TieringTransferJob(
        job_id=7,
        keys=[key],
        kind=JobKind.PROMOTION,
        req_context=ctx,
        alloc_fn=alloc_fn,
    )
    tiering._register_job(job, tier_idx=0)
    p2p_tier.submit_load(job)
    free_before = primary._get_num_free_chunks()

    now[0] += _PD_LOAD_TIMEOUT_S + 1.0
    tiering._process_finished_jobs()
    assert 7 not in tiering._jobs
    assert primary.lookup([key], ctx)[0] is LookupResult.MISS
    assert primary.num_deferred_release_chunks == 1
    assert primary._get_num_free_chunks() == free_before

    conn.enqueue(
        {
            TYPE_KEY: AbortAckMsg.TYPE,
            AbortAckMsg.KV_REQUEST_ID: "req-1",
            AbortAckMsg.ROUND_SEQ: 0,
        }
    )
    tiering._process_finished_jobs()
    assert primary.num_deferred_release_chunks == 0
    assert primary._get_num_free_chunks() == free_before + 1


# ---------------------------------------------------------------------------
# Tests for on_request_finished
# ---------------------------------------------------------------------------


class TestOnRequestFinished:
    def test_finished_inflight_load_does_not_leak_failed_id(self):
        mgr, peer = _build_paired_managers()
        params = _remote_prefiller_kv_params("B", 2, kv_request_id="req-finish")
        ctx = _req_context(params)
        mgr.on_new_request(ctx)
        job = _job_metadata(7, kv_params=params)
        mgr.submit_load(job)
        mgr.on_request_finished(ctx)
        results = list(mgr.get_finished_jobs())
        assert len(results) == 1 and results[0].job_id == 7
        assert not results[0].success
        assert mgr._failed_req_ids == set()

    def test_on_request_finished_drops_fetching_state(self, monkeypatch):
        """Finished consumer state is removed, so reusing the req_id for a
        local request does not inherit the old routing state."""
        mgr = _make_manager()
        ctx = _open_request(monkeypatch, mgr, kv_params=_remote_prefiller_kv_params())
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.HIT

        mgr.on_request_finished(ctx)

        reused = _req_context(kv_params=None, req_id=ctx.req_id)
        mgr.on_new_request(reused)
        assert mgr.lookup([OffloadKey(b"key")], reused)[0] is LookupResult.MISS

    def test_submit_store_and_load_after_request_finished(self):
        """Transfers submitted after on_request_finished still resolve their
        roles from the job's ReqContext."""
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        session = _FakeSession(peer_id=peer_id, connected=True)
        mgr._sessions[peer_id] = session

        store_params = _remote_decoder_kv_params(kv_request_id="store-req")
        store_job = _job_metadata(job_id=1, kv_params=store_params)
        mgr.on_new_request(store_job.req_context)
        mgr.on_request_finished(store_job.req_context)
        mgr.submit_store(store_job)
        assert "store-req" in mgr._unbound_stores
        assert mgr._finished_jobs == []

        load_params = _remote_prefiller_kv_params(kv_request_id="load-req")
        load_job = _job_metadata(job_id=2, kv_params=load_params)
        mgr.on_new_request(load_job.req_context)
        mgr.on_request_finished(load_job.req_context)
        mgr.submit_load(load_job)
        assert session.requests == [(2, "load-req")]
        assert mgr._finished_jobs == []

    def _make_with_failed(self) -> P2PSecondaryTierManager:
        mgr = _make_manager()
        mgr._failed_req_ids = {"req-1"}
        return mgr

    def test_prunes_failed_req_ids(self):
        mgr = self._make_with_failed()
        ctx = _req_context(
            kv_params=_remote_prefiller_kv_params(kv_request_id="req-1"),
            req_id="req-1",
        )
        mgr.on_request_finished(ctx)
        assert "req-1" not in mgr._failed_req_ids

    def test_no_kv_params_does_nothing(self):
        mgr = self._make_with_failed()
        ctx = _req_context(kv_params=None)
        mgr.on_request_finished(ctx)
        assert "req-1" in mgr._failed_req_ids

    def test_no_kv_request_id_does_nothing(self):
        mgr = self._make_with_failed()
        ctx = _req_context(kv_params={"remote_host": "x", "remote_port": 1})
        mgr.on_request_finished(ctx)
        assert "req-1" in mgr._failed_req_ids

    def test_decoder_side_calls_session_finish_request(self):
        """Decoder-side finish (`remote_prefiller` set) still routes via peer_id
        because the consumer addresses the producer it loaded from. The
        session's finish_request cancels the client-role load."""
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        session = _FakeSession(peer_id=peer_id)
        mgr._sessions[peer_id] = session
        ctx = _req_context(kv_params=_remote_prefiller_kv_params(kv_request_id="req-1"))
        mgr.on_request_finished(ctx)
        assert session.finishes == ["req-1"]
        assert session.notify_finishes == ["req-1"]

    def test_decoder_with_submitted_fetch_does_not_send_another_terminal(self):
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        session = _FakeSession(peer_id=peer_id)
        mgr._sessions[peer_id] = session
        ctx = _req_context(kv_params=_remote_prefiller_kv_params(kv_request_id="req-1"))
        job = _job_metadata(1, kv_params=ctx.kv_transfer_params)
        mgr.on_new_request(job.req_context)
        mgr.submit_load(job)
        mgr.on_request_finished(job.req_context)
        assert session.finishes == ["req-1"]
        assert not session.notify_finishes

    def test_p2p_consumer_side_calls_session_finish_request(self):
        """Symmetric-P2P consumer finish (`remote_kv_source` set) routes via peer_id
        so the session drops any pending lookups (cancel_lookups) and
        cancels any inbound load."""
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        session = _FakeSession(peer_id=peer_id)
        mgr._sessions[peer_id] = session
        ctx = _req_context(kv_params=_remote_kv_source_kv_params(kv_request_id="req-1"))
        mgr.on_request_finished(ctx)
        assert session.finishes == ["req-1"]
        assert not session.notify_finishes

    def test_prefiller_bound_id_routes_via_kv_to_session(self):
        """Prefiller-side finish for an id whose session is already bound
        (FetchMsg received) routes via _kv_to_session and pops the entry."""
        mgr = _make_manager()
        bound = _FakeSession(peer_id="some-peer:1", connected=True)
        mgr._kv_to_session["req-1"] = bound
        ctx = _req_context(kv_params=_remote_decoder_kv_params(kv_request_id="req-1"))
        mgr.on_request_finished(ctx)
        assert bound.finishes == ["req-1"]
        assert "req-1" not in mgr._kv_to_session

    @pytest.mark.parametrize("shared_session", [False, True])
    @pytest.mark.parametrize("shared_request_id", [False, True])
    def test_dual_role_finish_cleans_both_sessions(
        self, shared_session, shared_request_id
    ):
        """Finish each distinct session/request pair exactly once."""
        mgr = _make_manager()
        source = _FakeSession(peer_id="source:1", connected=True)
        decoder = (
            source
            if shared_session
            else _FakeSession(peer_id="decoder:2", connected=True)
        )
        source_id = "req-1"
        dest_id = source_id if shared_request_id else "req-2"
        mgr._sessions[source.peer_id] = source
        mgr._sessions[decoder.peer_id] = decoder
        mgr._kv_to_session[dest_id] = decoder
        params = _remote_kv_source_kv_params(
            remote_host="source", remote_port=1, kv_request_id=source_id
        )
        params["remote_decoder"] = {"kv_request_id": dest_id}

        mgr.on_request_finished(_req_context(kv_params=params))

        if shared_session:
            assert source.finishes == (
                [source_id] if shared_request_id else [source_id, dest_id]
            )
        else:
            assert source.finishes == [source_id]
            assert decoder.finishes == [dest_id]
        assert dest_id not in mgr._kv_to_session

    def test_prefiller_unbound_id_leaves_batches_parked(self):
        """Prefiller-side finish for an id with parked unbound batches
        and no session binding is a no-op on `_unbound_stores`. The
        parked batches survive until a peer fetches them or the
        `_reap_unbound_stores` timeout fires — `on_request_finished`
        must not evict them."""
        from vllm.v1.kv_offload.tiering.p2p.manager import _UnboundStoreBatch

        mgr = _make_manager()
        mgr._unbound_stores["req-1"] = [
            _UnboundStoreBatch(job_id=10, keys=[OffloadKey(b"k")], block_ids=[0]),
            _UnboundStoreBatch(job_id=11, keys=[OffloadKey(b"k2")], block_ids=[1]),
        ]
        ctx = _req_context(kv_params=_remote_decoder_kv_params(kv_request_id="req-1"))
        mgr.on_request_finished(ctx)
        assert "req-1" in mgr._unbound_stores
        assert [b.job_id for b in mgr._unbound_stores["req-1"]] == [10, 11]
        outcomes = {(r.job_id, r.success) for r in mgr._finished_jobs}
        assert (10, False) not in outcomes
        assert (11, False) not in outcomes


# ---------------------------------------------------------------------------
# Tests for get_finished_jobs
# ---------------------------------------------------------------------------


class _FakeServerHalf:
    def __init__(self) -> None:
        self._inflight: dict[int, object] = {}

    @property
    def has_inflight_transfers(self) -> bool:
        return bool(self._inflight)


class _FakeClientHalf:
    def __init__(self) -> None:
        self._inbound: dict[int, object] = {}

    @property
    def has_active_loads(self) -> bool:
        return bool(self._inbound)


class _FakeSession:
    """Fake bidirectional session that returns canned poll() results."""

    def __init__(
        self,
        peer_id: str = "fake:1",
        alive: bool = True,
        connected: bool = True,
        loads: list[LoadResult] | None = None,
        stores: list[StoreResult] | None = None,
        new_fetch_ids: list[str] | None = None,
        close_jobs: list[int] | None = None,
        close_req_ids: list[str] | None = None,
        close_stores: list[int] | None = None,
        close_failed_serves: list[ReqContext] | None = None,
        last_activity_at: float | None = None,
        close_retained: dict[int, frozenset[int]] | None = None,
        on_load: Callable[[int, list[int]], None] | None = None,
    ) -> None:
        self.peer_id = peer_id
        self.alive = alive
        self.connected = connected
        self.ready = True
        self.death_reason = "control connection lost"
        self.data_plane_fault: str | None = None
        self._loads = loads or []
        self._stores = stores or []
        self._new_fetch_ids = new_fetch_ids or []
        self._close_jobs = close_jobs or []
        self._close_req_ids = close_req_ids or []
        self._close_stores = close_stores or []
        self._close_failed_serves = close_failed_serves or []
        self._close_retained = close_retained or {}
        self.requests: list[tuple[int, str]] = []
        self.stores_added: list[tuple[str, list, object, int]] = []
        self.attached: list[object] = []
        self.finishes: list[str] = []
        self.notify_finishes: list[str] = []
        self.demand_reports: list[object] = []
        self._resolved_lookups: list[str] = []
        self._on_load = on_load
        self._load_blocks: dict[int, list[int]] = {}
        self.last_activity_at: float = (
            last_activity_at if last_activity_at is not None else time.monotonic()
        )
        # Mirror P2PSession._server._inflight (transfer_id → handle) and
        # P2PSession._client.has_active_loads for the shutdown-drain and
        # drain_jobs paths. Tests populate _server._inflight when needed.
        self._server = _FakeServerHalf()
        self._client = _FakeClientHalf()

    @property
    def has_pending_work(self) -> bool:
        return self._client.has_active_loads or self._server.has_inflight_transfers

    @property
    def inflight_transfer_ids(self) -> tuple[int, ...]:
        return tuple(self._server._inflight)

    def report_demand(self, parent) -> None:
        self.demand_reports.append(parent)

    def serve_external_requests(self, parent) -> None:
        pass

    def poll(self):
        if self._on_load is not None:
            for lr in self._loads:
                if lr.success:
                    self._on_load(lr.job_id, self._load_blocks.pop(lr.job_id, []))
        result = SessionPollResult(
            loads=self._loads,
            stores=self._stores,
            new_fetch_ids=self._new_fetch_ids,
        )
        self._loads = []
        self._stores = []
        self._new_fetch_ids = []
        return result

    def take_resolved_lookups(self) -> list[str]:
        resolved = self._resolved_lookups
        self._resolved_lookups = []
        return resolved

    def drain_stores(self, kv_request_ids=None):
        return StoreDrainResult([], set())

    def request_blocks(self, job_id, kv_request_id, keys, block_ids):
        self.requests.append((job_id, kv_request_id))
        self._load_blocks[job_id] = [int(block_id) for block_id in block_ids]

    def add_stored_blocks(self, kv_request_id, keys, block_ids, job_id):
        self.stores_added.append((kv_request_id, list(keys), block_ids, job_id))

    def attach_connection(self, conn):
        self.attached.append(conn)
        self.connected = True

    def finish_request(self, kv_request_id, *, notify_peer=False):
        self.finishes.append(kv_request_id)
        if notify_peer:
            self.notify_finishes.append(kv_request_id)

    def abort_loads(self):
        pass

    def close(self):
        return SessionCloseResult(
            failed_jobs=self._close_jobs,
            failed_req_ids=self._close_req_ids,
            stores=[
                s
                if isinstance(s, StoreResult)
                else StoreResult(job_id=s, success=False)
                for s in self._close_stores
            ],
            failed_serves=self._close_failed_serves,
            retained=self._close_retained,
        )


class TestGetFinished:
    def _make(self) -> P2PSecondaryTierManager:
        mgr = _make_manager()
        mgr._finished_jobs = [
            JobResult(job_id=1, success=True),
            JobResult(job_id=2, success=False),
        ]

        class FakeControl:
            def poll(self):
                return []

        mgr._control = FakeControl()
        mgr._data = None
        return mgr

    def test_drains_finished_jobs(self):
        """get_finished_jobs returns and clears accumulated results."""
        mgr = self._make()
        results = list(mgr.get_finished_jobs())
        assert len(results) == 2
        assert JobResult(job_id=1, success=True) in results
        assert JobResult(job_id=2, success=False) in results
        # Second call returns empty.
        assert list(mgr.get_finished_jobs()) == []

    def test_signals_resolved_lookups(self):
        """A resolved probe is forwarded to the parent by request id."""
        mgr = _make_manager()
        mgr._control = SimpleNamespace(poll=lambda: [])
        mgr._data = None
        calls: list[str] = []

        class FakeParent:
            def refresh_request(self, req_id):
                calls.append(req_id)

        session = _FakeSession(peer_id="peer:1")
        session._resolved_lookups = ["kv-1"]
        mgr._sessions[session.peer_id] = session
        mgr._kv_to_req_ids["kv-1"] = {"req-1"}

        mgr.serve_external_requests(FakeParent())
        assert calls == ["req-1"]

    def test_reaps_dead_sessions(self):
        """Dead connected sessions are removed and their pending jobs failed."""

        class FakeData:
            def remove_remote_peer(self, pid):
                pass

        mgr = self._make()
        mgr._data = FakeData()
        dead = _FakeSession(
            peer_id="dead:1234",
            alive=False,
            connected=True,
            close_jobs=[20],
            close_req_ids=["req-load"],
            close_stores=[10, 11],
        )
        mgr._sessions["dead:1234"] = dead
        mgr.on_new_request(
            _req_context(
                _remote_prefiller_kv_params(
                    remote_host="dead", remote_port=1234, kv_request_id="req-load"
                ),
                req_id="req-load",
            )
        )

        results = list(mgr.get_finished_jobs())
        # 2 baseline + 1 failed load + 2 failed stores
        assert len(results) == 5
        assert JobResult(job_id=10, success=False) in results
        assert JobResult(job_id=11, success=False) in results
        assert JobResult(job_id=20, success=False) in results
        assert "dead:1234" not in mgr._sessions
        assert "req-load" in mgr._failed_req_ids

    def test_reap_fails_probes(self):
        """A reaped session's in-flight lookups land in _failed_req_ids so
        the consumer's lookup() returns MISS instead of RETRY forever."""

        class FakeData:
            def remove_remote_peer(self, pid):
                pass

        mgr = self._make()
        mgr._data = FakeData()
        dead = _FakeSession(
            peer_id="dead:1234",
            alive=False,
            connected=True,
            close_req_ids=["req-probe-1", "req-probe-2"],
        )
        mgr._sessions["dead:1234"] = dead
        for req_id in ("req-probe-1", "req-probe-2"):
            mgr.on_new_request(
                _req_context(
                    _remote_kv_source_kv_params(
                        remote_host="dead", remote_port=1234, kv_request_id=req_id
                    ),
                    req_id=req_id,
                )
            )

        list(mgr.get_finished_jobs())
        assert "dead:1234" not in mgr._sessions
        assert "req-probe-1" in mgr._failed_req_ids
        assert "req-probe-2" in mgr._failed_req_ids

    def test_unbound_store_kept_within_timeout(self):
        """Recently-parked unbound stores stay across a poll."""
        mgr = self._make()
        from vllm.v1.kv_offload.tiering.p2p.manager import _UnboundStoreBatch

        mgr._unbound_stores["req-fresh"] = [
            _UnboundStoreBatch(job_id=99, keys=[OffloadKey(b"k")], block_ids=[0])
        ]
        list(mgr.get_finished_jobs())
        assert "req-fresh" in mgr._unbound_stores

    def test_unbound_store_reaped_after_timeout(self):
        """Unbound stores past the reap deadline surface as failed and their
        kv_request_id lands in _reaped_stores so a late FetchMsg is rejected
        instead of parking demand nothing can satisfy."""
        from vllm.v1.kv_offload.tiering.p2p.manager import _UnboundStoreBatch

        mgr = self._make()
        stale = _UnboundStoreBatch(job_id=10, keys=[OffloadKey(b"k")], block_ids=[0])
        # Backdate the submission so the head batch is past the deadline.
        stale.submitted_at = time.monotonic() - _UNBOUND_STORE_TIMEOUT_S - 1.0
        mgr._unbound_stores["req-stale"] = [
            stale,
            _UnboundStoreBatch(job_id=11, keys=[OffloadKey(b"k2")], block_ids=[1]),
        ]

        results = list(mgr.get_finished_jobs())

        assert "req-stale" not in mgr._unbound_stores
        # 2 baseline + 2 buffered stores
        assert JobResult(job_id=10, success=False) in results
        assert JobResult(job_id=11, success=False) in results
        assert "req-stale" in mgr._reaped_stores

    def test_submit_store_parks_unbound_batch(self):
        """submit_store on an unbound id appends a batch with a fresh
        submitted_at stamp so the unbound-store sweep can age it out."""
        mgr = _make_manager()
        job = _job_metadata(
            job_id=1, kv_params=_remote_decoder_kv_params(kv_request_id="req-1")
        )
        before = time.monotonic()
        mgr.submit_store(job)
        after = time.monotonic()
        batches = mgr._unbound_stores["req-1"]
        assert len(batches) == 1
        assert before <= batches[0].submitted_at <= after


# ---------------------------------------------------------------------------
# has_pending_work
# ---------------------------------------------------------------------------


class TestHasPendingWork:
    """has_pending_work() reports peer-originated work that still needs a step.

    Idle peer polling is left to the tier-poll thread, so a quiescent tier must
    report False and let pause and graceful shutdown observe an idle engine.
    The tiering manager adds the keep-alive itself when no thread services the
    tier.
    """

    def test_idle_manager_reports_no_pending_work(self):
        """With no sessions and no jobs, the tier is idle."""
        mgr = _make_manager()
        assert mgr.has_pending_work() is False

    def test_connected_idle_session_is_not_pending_work(self):
        """An idle connected session is not work: polling it is the
        tier-poll thread's job, not a reason to keep the engine stepping."""
        mgr = _make_manager()
        mgr._sessions["peer:1"] = _FakeSession(peer_id="peer:1", connected=True)
        assert mgr.has_pending_work() is False

    def test_session_with_outstanding_transfer_is_pending_work(self):
        """A session with an in-flight load keeps the engine stepping until
        the transfer is drained."""
        mgr = _make_manager()
        session = _FakeSession(peer_id="peer:1", connected=True)
        session._client._inbound[1] = object()
        mgr._sessions["peer:1"] = session
        assert mgr.has_pending_work() is True

    def test_finished_jobs_awaiting_handoff_is_pending_work(self):
        """Results not yet returned by get_finished_jobs() need a step."""
        mgr = _make_manager()
        mgr._finished_jobs.append(JobResult(job_id=1, success=True))
        assert mgr.has_pending_work() is True

    def test_parked_unbound_store_is_pending_work(self):
        """A parked store still pins primary slots until it is fetched or
        reaped, so it keeps the engine stepping."""
        from vllm.v1.kv_offload.tiering.p2p.manager import _UnboundStoreBatch

        mgr = _make_manager()
        mgr._unbound_stores["req-1"] = [
            _UnboundStoreBatch(job_id=1, keys=[OffloadKey(b"k")], block_ids=[0])
        ]
        assert mgr.has_pending_work() is True

    def test_failed_serve_ctx_awaiting_release_is_pending_work(self):
        """A synthetic lookup ctx still owing parent.on_request_finished must
        be flushed on the next serve_external_requests()."""
        mgr = _make_manager()
        mgr._failed_serve_ctxs.append(_req_context(kv_params=None))
        assert mgr.has_pending_work() is True

    @pytest.mark.cpu_test
    def test_B2_idle_manager_does_not_keep_engine_busy(self, manager_lock):
        """A quiescent P2P tier must let pause and shutdown observe idle.

        The shipped configuration runs the tier-poll thread, which services
        idle peers between steps; the tier must not keep EngineCore.has_work()
        True just for that.
        """
        from unittest.mock import MagicMock

        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
            _ManagerResults,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
            OffloadingConnector,
        )
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.engine.core import EngineCoreProc
        from vllm.v1.kv_offload.tiering.manager import (
            CPUPrimaryTierOffloadingManager,
            TieringOffloadingManager,
        )

        p2p = _make_manager(manager_lock)
        _attach_fake_transports(p2p)
        mmap_region = MagicMock()
        view = memoryview(np.zeros((1, 16), dtype=np.int8))
        mmap_region.create_kv_memoryview.return_value = view
        manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=CPUPrimaryTierOffloadingManager(1, mmap_region),
            secondary_tiers=[p2p],
        )
        try:
            connector_scheduler = object.__new__(OffloadingConnectorScheduler)
            connector_scheduler.manager = manager
            connector_scheduler._job_statuses = {}
            connector_scheduler._reset_fence = {}
            connector_scheduler._manager_results = _ManagerResults(
                pending=manager.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                    )
                )
            )
            connector = object.__new__(OffloadingConnector)
            connector.connector_scheduler = connector_scheduler
            scheduler = object.__new__(Scheduler)
            scheduler._pause_state = PauseState.PAUSED_NEW
            scheduler.running = []
            scheduler.waiting = []
            scheduler.kv_holding_waiting = []
            scheduler.async_kv_waiting = []
            scheduler.num_waiting_for_streaming_input = 0
            scheduler.dropped_streaming_updates = []
            scheduler.finished_req_ids = set()
            scheduler.requests = {}
            scheduler.connector = connector
            scheduler.ec_connector = None
            core = object.__new__(EngineCoreProc)
            core.scheduler = scheduler
            core.engines_running = False
            core.batch_queue = None

            assert core._pause_complete() is True
        finally:
            manager.shutdown()

    @pytest.mark.cpu_test
    def test_B2_no_poll_thread_keeps_engine_busy(self, manager_lock):
        """With the tier-poll thread disabled the engine tick is the only
        driver, so the tiering manager must keep the engine stepping."""
        from unittest.mock import MagicMock

        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.scheduler import (  # noqa: E501
            OffloadingConnectorScheduler,
            _ManagerResults,
        )
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
            OffloadingConnector,
        )
        from vllm.v1.core.sched.interface import PauseState
        from vllm.v1.core.sched.scheduler import Scheduler
        from vllm.v1.engine.core import EngineCoreProc
        from vllm.v1.kv_offload.tiering.manager import (
            CPUPrimaryTierOffloadingManager,
            TieringOffloadingManager,
        )

        p2p = _make_manager(manager_lock)
        _attach_fake_transports(p2p)
        mmap_region = MagicMock()
        view = memoryview(np.zeros((1, 16), dtype=np.int8))
        mmap_region.create_kv_memoryview.return_value = view
        manager = TieringOffloadingManager(
            lock=manager_lock,
            primary_tier=CPUPrimaryTierOffloadingManager(1, mmap_region),
            secondary_tiers=[p2p],
            tier_poll_interval_s=0,
        )
        try:
            assert manager._tier_poll_thread is None
            connector_scheduler = object.__new__(OffloadingConnectorScheduler)
            connector_scheduler.manager = manager
            connector_scheduler._job_statuses = {}
            connector_scheduler._reset_fence = {}
            connector_scheduler._manager_results = _ManagerResults(
                pending=manager.on_schedule_end(
                    ScheduleEndContext(
                        new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                    )
                )
            )
            connector = object.__new__(OffloadingConnector)
            connector.connector_scheduler = connector_scheduler
            scheduler = object.__new__(Scheduler)
            scheduler._pause_state = PauseState.PAUSED_NEW
            scheduler.running = []
            scheduler.waiting = []
            scheduler.kv_holding_waiting = []
            scheduler.async_kv_waiting = []
            scheduler.num_waiting_for_streaming_input = 0
            scheduler.dropped_streaming_updates = []
            scheduler.finished_req_ids = set()
            scheduler.requests = {}
            scheduler.connector = connector
            scheduler.ec_connector = None
            core = object.__new__(EngineCoreProc)
            core.scheduler = scheduler
            core.engines_running = False
            core.batch_queue = None

            assert core._pause_complete() is False
        finally:
            manager.shutdown()


# ---------------------------------------------------------------------------
# Shutdown drain
# ---------------------------------------------------------------------------


class _ShutdownFakeData:
    """Fake DataTransport that records cancel/poll/close calls and
    drives the wait-cancel loop with a scriptable `still` queue."""

    def __init__(self, still_queue: list[list[int]] | None = None) -> None:
        # Each list in still_queue is the set of ids the next
        # cancel(mode="wait") should report as still inflight. The last
        # entry repeats once exhausted.
        self._still_queue = list(still_queue) if still_queue else [[]]
        self.cancel_calls: list[tuple[list[int], str]] = []
        self.poll_calls: int = 0
        self.close_calls: int = 0

    def cancel(self, transfer_ids, mode: str = "immediate") -> list[int]:
        ids = list(transfer_ids)
        self.cancel_calls.append((ids, mode))
        if mode == "wait":
            if len(self._still_queue) > 1:
                return list(self._still_queue.pop(0))
            return list(self._still_queue[0])
        return []

    def poll(self, peer_id=None):
        self.poll_calls += 1

        class _Empty:
            done: list[int] = []
            failed: list[int] = []

        return _Empty()

    def close(self) -> None:
        self.close_calls += 1


class _ShutdownFakeControl:
    def __init__(self) -> None:
        self.close_calls: int = 0

    def close(self) -> None:
        self.close_calls += 1


class TestShutdownDrain:
    """shutdown() drains inflight transfers via cancel(mode='wait')
    before calling _data.close(), with a 3s deadline fallback to
    cancel(mode='immediate')."""

    def _prep(
        self,
        still_queue: list[list[int]] | None = None,
        inflight_ids: list[int] | None = None,
    ) -> tuple[P2PSecondaryTierManager, _ShutdownFakeData, _ShutdownFakeControl]:
        mgr = _make_manager()
        data = _ShutdownFakeData(still_queue=still_queue)
        control = _ShutdownFakeControl()
        mgr._data = data
        mgr._control = control
        if inflight_ids:
            session = _FakeSession(peer_id="peer:1", connected=True)
            session._server._inflight = {tid: object() for tid in inflight_ids}
            mgr._sessions["peer:1"] = session
        return mgr, data, control

    def test_shutdown_drains_inflight_via_wait_cancel(self):
        # First cancel(wait) returns the input still inflight; second returns [].
        mgr, data, control = self._prep(
            still_queue=[[42, 43], []],
            inflight_ids=[42, 43],
        )
        mgr.shutdown()

        wait_calls = [c for c in data.cancel_calls if c[1] == "wait"]
        immediate_calls = [c for c in data.cancel_calls if c[1] == "immediate"]
        assert len(wait_calls) >= 1
        assert wait_calls[0][0] == [42, 43]
        assert immediate_calls == []
        # poll() was driven between cancel attempts.
        assert data.poll_calls >= 1
        # _data and _control were closed exactly once each, after the drain.
        assert data.close_calls == 1
        assert control.close_calls == 1

    def test_shutdown_force_cancels_after_timeout(self, monkeypatch):
        # Drain never completes — wait-cancel keeps returning the inflight set.
        # Use a synthetic clock so the test does not depend on real wallclock
        # being able to advance in <50ms on a loaded CI node:
        #   call 1 (deadline calc): 100.0  -> deadline = 100.05
        #   call 2 (loop predicate): 100.0 -> enters loop, one wait-cancel
        #   call 3 (loop predicate): 100.06 -> exits, force-cancel runs
        monkeypatch.setattr(manager_module, "_SHUTDOWN_DRAIN_TIMEOUT_S", 0.05)
        monkeypatch.setattr(manager_module, "_DRAIN_SLEEP_S", 0.0)
        times = iter([100.0, 100.0, 100.06])
        # Patch via a fake module on `manager_module.time` so we do not mutate
        # the global `time` module — other code in the process (e.g. the
        # buildkite test collector's pytest_runtest_logreport hook) calls
        # time.monotonic() before monkeypatch teardown.
        fake_time = SimpleNamespace(monotonic=lambda: next(times), sleep=time.sleep)
        monkeypatch.setattr(manager_module, "time", fake_time)

        mgr, data, control = self._prep(
            still_queue=[[42]],
            inflight_ids=[42],
        )
        mgr.shutdown()

        wait_calls = [c for c in data.cancel_calls if c[1] == "wait"]
        immediate_calls = [c for c in data.cancel_calls if c[1] == "immediate"]
        assert len(wait_calls) == 1
        assert wait_calls[0][0] == [42]
        assert immediate_calls == [([42], "immediate")]
        assert data.close_calls == 1
        assert control.close_calls == 1

    def test_shutdown_no_inflight_skips_drain(self):
        mgr, data, control = self._prep()
        mgr.shutdown()

        assert data.cancel_calls == []
        assert data.poll_calls == 0
        assert data.close_calls == 1
        assert control.close_calls == 1


# ---------------------------------------------------------------------------
# Bidirectional regression test — both managers act as client AND server
# toward each other on the same peer_id. This is the case the unification
# is meant to fix.
# ---------------------------------------------------------------------------


class _LoopbackControl:
    """In-memory control transport that pairs two managers head-to-head.

    Each manager hands its outbound message buffer to the other's inbound
    queue on poll(). connect() returns a connection whose send() writes
    into the peer's inbound side; recv() reads what the peer's connect-or-
    poll path delivered for us.
    """

    def __init__(self, local_id: str) -> None:
        self._local_id = local_id
        self._peer: _LoopbackControl | None = None
        self._inbound_outbound: dict[str, _LoopbackConnection] = {}
        # Pending inbound for a peer that has not yet been registered.
        self._pending: list[tuple[str, dict]] = []

    def pair(self, peer: _LoopbackControl) -> None:
        self._peer = peer
        peer._peer = self

    def connect(self, peer_id: str):
        if peer_id in self._inbound_outbound:
            raise AssertionError(f"already connected to {peer_id}")
        conn = _LoopbackConnection(self, peer_id)
        self._inbound_outbound[peer_id] = conn
        return conn

    def poll(self):
        # Drain whatever the peer has sent toward us.
        new = []
        if self._peer is not None:
            for pid, msg in self._peer._drain_outbound_to(self._local_id):
                conn = self._inbound_outbound.get(pid)
                if conn is None:
                    conn = _LoopbackConnection(self, pid)
                    self._inbound_outbound[pid] = conn
                    new.append(conn)
                conn._inbox.append(msg)
        return new

    def _drain_outbound_to(self, peer_local_id: str):
        # Peer is calling our poll → return all messages we've sent toward
        # peer_local_id (which is the peer's own local_id).
        out: list[tuple[str, dict]] = []
        for conn in list(self._inbound_outbound.values()):
            # Each outgoing message goes to peer_local_id and is tagged
            # with the sender's local_id (i.e., self._local_id).
            for msg in conn._outbox:
                out.append((self._local_id, msg))
            conn._outbox.clear()
        return out

    def close(self):
        for conn in self._inbound_outbound.values():
            conn.close()
        self._inbound_outbound.clear()


class _LoopbackConnection:
    def __init__(self, transport: _LoopbackControl, peer_id: str) -> None:
        self._transport = transport
        self.peer_id = peer_id
        self._inbox: list[dict] = []
        self._outbox: list[dict] = []
        self._closed = False

    @property
    def alive(self) -> bool:
        return not self._closed

    def send(self, msg: dict) -> None:
        if self._closed:
            raise RuntimeError("send on closed conn")
        self._outbox.append(msg)

    def recv(self) -> list[dict]:
        msgs = self._inbox
        self._inbox = []
        return msgs

    def mark_dead(self) -> None:
        self._closed = True

    def close(self) -> None:
        self._closed = True


class _FakeData:
    """Minimal NIXL fake that lets matched transfers complete on the next poll."""

    def __init__(self, local_id: str) -> None:
        self._local_id = local_id
        self.block_len = 4096
        self.base_addr = 0x1000
        self.num_blocks = 16
        self.config_fingerprint = ""
        self.connect_compat_fields = {}
        self._remote_peers: dict[str, dict] = {}
        self._remote_memory: dict[str, tuple[memoryview, int]] = {}
        self._inflight_done: list[int] = []
        self._next_id = 0

    def get_agent_metadata(self) -> bytes:
        return f"meta-{self._local_id}".encode()

    def add_remote_peer(
        self, peer_id, agent_metadata, base_addr, num_blocks, block_len
    ) -> None:
        self._remote_peers[peer_id] = {
            "agent_metadata": agent_metadata,
            "base_addr": base_addr,
            "num_blocks": num_blocks,
            "block_len": block_len,
        }

    def add_remote_peer_async(
        self, peer_id, agent_metadata, base_addr, num_blocks, block_len
    ):
        future: Future[None] = Future()
        self.add_remote_peer(peer_id, agent_metadata, base_addr, num_blocks, block_len)
        future.set_result(None)
        return future

    def remove_remote_peer(self, peer_id: str) -> None:
        self._remote_peers.pop(peer_id, None)

    def register_remote_memory(
        self, peer_id: str, view: memoryview, block_size_bytes: int
    ) -> None:
        self._remote_memory[peer_id] = (view, block_size_bytes)

    def write_blocks(self, peer_id, local_idxs, remote_idxs):
        if peer_id not in self._remote_peers:
            return None
        remote = self._remote_memory.get(peer_id)
        if remote is not None:
            view, block_size_bytes = remote
            _fill_chunks(view, block_size_bytes, remote_idxs, uuid.uuid4().bytes)
        tid = self._next_id
        self._next_id += 1
        self._inflight_done.append(tid)
        return tid

    def poll(self, peer_id=None):
        from vllm.v1.kv_offload.tiering.p2p.data.base import PollResult

        done = self._inflight_done[:]
        self._inflight_done.clear()
        return PollResult(done=done, failed=[])

    def cancel(self, transfer_ids) -> None:
        pass

    def close(self) -> None:
        pass


def _build_paired_managers(
    lock: threading.Lock | None = None,
) -> tuple[P2PSecondaryTierManager, P2PSecondaryTierManager]:
    """Two managers each acting as both client and server toward the other.

    Wires _LoopbackControl pair + per-side _FakeData so transfers complete
    on the next poll. The test drives polling by calling get_finished_jobs(),
    which invokes _poll_once synchronously on the calling thread.
    """
    lock = lock or threading.Lock()
    mgr_a = _make_manager(lock)
    mgr_b = _make_manager(lock)
    mgr_a._local_id = "A:1"
    mgr_b._local_id = "B:2"

    ctrl_a = _LoopbackControl(mgr_a._local_id)
    ctrl_b = _LoopbackControl(mgr_b._local_id)
    ctrl_a.pair(ctrl_b)

    mgr_a._control = ctrl_a
    mgr_b._control = ctrl_b
    data_a = _FakeData(mgr_a._local_id)
    data_b = _FakeData(mgr_b._local_id)
    data_a.register_remote_memory(
        mgr_b._local_id, mgr_b._primary_kv_view, mgr_b._block_size_bytes
    )
    data_b.register_remote_memory(
        mgr_a._local_id, mgr_a._primary_kv_view, mgr_a._block_size_bytes
    )
    mgr_a._data = data_a
    mgr_b._data = data_b

    return mgr_a, mgr_b


class TestBidirectionalManager:
    """Two managers each load FROM and serve TO the other over a single peer."""

    def test_retired_unsent_fetch_releases_parked_producer_blocks(
        self, lookup_clock, monkeypatch
    ):
        from vllm.v1.kv_offload.tiering.p2p.session.client import _PD_LOAD_TIMEOUT_S

        monkeypatch.setenv("VLLM_P2P_HANDSHAKE_TIMEOUT_S", "120")
        consumer, producer = _build_paired_managers()
        producer.submit_store(
            _job_metadata(9, kv_params=_remote_decoder_kv_params("retired"))
        )
        params = _remote_prefiller_kv_params("B", 2, kv_request_id="retired")
        consumer.on_new_request(_req_context(params))
        consumer.submit_load(_job_metadata(7, kv_params=params))
        lookup_clock.now = _PD_LOAD_TIMEOUT_S + 1
        failed = list(consumer.get_finished_jobs())
        assert len(failed) == 1 and failed[0].job_id == 7 and not failed[0].success
        producer_results: list[JobResult] = []
        for _ in range(10):
            producer_results.extend(producer.get_finished_jobs())
            list(consumer.get_finished_jobs())
        assert "retired" not in producer._unbound_stores
        assert [r.job_id for r in producer_results] == [9]

    def test_unanswered_lookup_falls_back_to_local_prefill(self, lookup_clock):
        mgr_a, mgr_b = _build_paired_managers()
        ctx = _req_context(_remote_kv_source_kv_params("B", 2))
        mgr_a.on_new_request(ctx)
        for _ in range(3):
            list(mgr_a.get_finished_jobs())
            list(mgr_b.get_finished_jobs())
        assert mgr_a._sessions["B:2"].ready
        assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.RETRY
        mgr_a.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )

        # Stop the server's progress without closing its live connection.
        lookup_clock.now = _LOOKUP_TIMEOUT_S - 1
        assert list(mgr_a.get_finished_jobs()) == []
        assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.RETRY
        lookup_clock.now = _LOOKUP_TIMEOUT_S
        assert list(mgr_a.get_finished_jobs()) == []
        assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.MISS
        assert "B:2" not in mgr_a._sessions
        assert "B:2" not in mgr_a._data._remote_peers  # type: ignore[attr-defined]  # _FakeData

        # A replacement session must not restart the expired request's probes.
        mgr_a._sessions["B:2"] = _FakeSession(peer_id="B:2")
        assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.MISS
        mgr_a.on_request_finished(ctx)
        assert ctx.req_id not in mgr_a._failed_req_ids

    def test_lookup_before_handshake_ack_falls_back_to_local_prefill(self):
        """A probe never waits on a pending handshake: a gone peer would hold
        it until VLLM_P2P_HANDSHAKE_TIMEOUT_S. The peer gets no lookup."""
        mgr_a, _ = _build_paired_managers()
        ctx = _req_context(_remote_kv_source_kv_params("B", 2))
        mgr_a.on_new_request(ctx)
        list(mgr_a.get_finished_jobs())
        assert not mgr_a._sessions["B:2"].ready

        assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.MISS
        mgr_a.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        sent = mgr_a._control._inbound_outbound["B:2"]._outbox  # type: ignore[attr-defined]  # _LoopbackControl
        assert [m[TYPE_KEY] for m in sent] == [ConnectMsg.TYPE]

    def test_failed_registration_drops_the_peer_session(self, monkeypatch):
        """B registered A and waits for A's ack when A fails to register B.

        B must drop that session: a reconnect from A landing in it would be
        acked without B's ConnectMsg, so A would look B up without having
        registered it. Real managers on real ZMQ transports; only the NIXL
        agent is faked.
        """
        from unittest.mock import MagicMock

        import zmq

        from tests.v1.kv_offload.conftest import make_offloading_config
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
        from vllm.v1.kv_offload.tiering.p2p.data import nixl as nixl_module

        from .test_zmq_transport import _free_port

        agents: list[MagicMock] = []

        def make_agent(name, _config):
            agent = MagicMock()
            agent.get_agent_metadata.return_value = name.encode()
            agent.add_remote_agent.side_effect = lambda metadata: metadata.decode()
            agents.append(agent)
            return agent

        monkeypatch.setattr(nixl_module, "_NixlAgent", make_agent)
        monkeypatch.setattr(nixl_module, "_NixlAgentConfig", MagicMock())
        warnings: list[str] = []
        monkeypatch.setattr(
            manager_module.logger,
            "warning",
            lambda msg, *args, **_: warnings.append(msg % args if args else msg),
        )
        spec = CPUOffloadingSpec(make_offloading_config())
        managers: list[P2PSecondaryTierManager] = []

        def build() -> tuple[P2PSecondaryTierManager, str]:
            last_err: Exception | None = None
            for _ in range(8):
                port = _free_port()
                try:
                    mgr = P2PSecondaryTierManager(
                        spec,
                        _parent_ctx(memoryview(np.zeros((8, 1024), dtype=np.uint8))),
                        host="127.0.0.1",
                        port=port,
                    )
                except (zmq.ZMQError, OSError) as e:
                    last_err = e
                    continue
                managers.append(mgr)
                return mgr, f"127.0.0.1:{port}"
            assert last_err is not None
            raise last_err

        def poll_until(condition) -> bool:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                for mgr in managers:
                    list(mgr.get_finished_jobs())
                if condition():
                    return True
                time.sleep(0.005)
            return False

        try:
            mgr_a, peer_a = build()
            agent_a = agents[-1]
            agent_a.add_remote_agent.side_effect = RuntimeError(
                "NIXL_ERR_INVALID_PARAM"
            )
            mgr_b, peer_b = build()
            host, port = peer_b.rsplit(":", 1)
            mgr_a.on_new_request(
                ReqContext(
                    req_id="req-1",
                    kv_transfer_params=_remote_kv_source_kv_params(host, int(port)),
                )
            )
            assert poll_until(lambda: agent_a.add_remote_agent.called)
            assert poll_until(lambda: peer_b not in mgr_a._sessions)
            assert poll_until(lambda: peer_a not in mgr_b._sessions), (
                "B kept its session for A"
            )
            assert any(
                peer_b in w and w.endswith("data-plane fault #1") for w in warnings
            )
        finally:
            for mgr in managers:
                mgr.shutdown()

    @staticmethod
    def _zmq_manager_pair():
        """Two managers on real ZMQ transports, and a monitor on B's ROUTER."""
        import zmq

        from .test_zmq_transport import _make_transport

        managers, transports = [], []
        for _ in range(2):
            mgr = _make_manager()
            transport, port = _make_transport()
            mgr._control = transport
            mgr._local_id = f"127.0.0.1:{port}"
            mgr._data = _FakeData(mgr._local_id)
            managers.append(mgr)
            transports.append(transport)
        monitor = transports[1]._router.get_monitor_socket(
            zmq.EVENT_HANDSHAKE_SUCCEEDED | zmq.EVENT_DISCONNECTED
        )
        return managers, monitor

    @staticmethod
    def _close_zmq_managers(managers, monitor) -> None:
        monitor.close(linger=0)
        # Avoid queuing shutdown messages to an already closed peer.
        for mgr in managers:
            mgr._control.close()
            mgr.shutdown()

    @staticmethod
    def _poll_until(managers, condition) -> None:
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline:
            for mgr in managers:
                list(mgr.get_finished_jobs())
            if condition():
                return
            time.sleep(0.005)
        pytest.fail("P2P session did not reach the expected state")

    @staticmethod
    def _both_ready(mgr_a, mgr_b) -> bool:
        peer_a, peer_b = mgr_a._local_id, mgr_b._local_id
        return (
            peer_b in mgr_a._sessions
            and peer_a in mgr_b._sessions
            and mgr_a._sessions[peer_b].ready
            and mgr_b._sessions[peer_a].ready
        )

    def test_lookup_expiry_allows_zmq_reconnect(self, lookup_clock):
        """The peer must retire the timed-out session before a new handshake.

        B is not polled between A's teardown and the reconnect's handshake, so
        B's ROUTER still holds the old pipe, and A's goodbye and new ConnectMsg
        reach B in the same poll.
        """
        import zmq

        from .test_zmq_transport import _wait_for_router_event

        (mgr_a, mgr_b), monitor = self._zmq_manager_pair()
        try:
            peer_a, peer_b = mgr_a._local_id, mgr_b._local_id
            port_b = int(peer_b.rsplit(":", 1)[1])

            def poll_until(condition):
                self._poll_until((mgr_a, mgr_b), condition)

            ctx = _req_context(_remote_kv_source_kv_params("127.0.0.1", port_b))
            mgr_a.on_new_request(ctx)
            poll_until(lambda: self._both_ready(mgr_a, mgr_b))
            old_peer_session = mgr_b._sessions[peer_a]
            assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.RETRY
            mgr_a.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
                )
            )

            lookup_clock.now = _LOOKUP_TIMEOUT_S
            list(mgr_a.get_finished_jobs())
            assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.MISS
            assert peer_b not in mgr_a._sessions
            _wait_for_router_event(monitor, zmq.EVENT_DISCONNECTED)

            new_ctx = _req_context(
                _remote_kv_source_kv_params("127.0.0.1", port_b, "req-2"), "test-2"
            )
            mgr_a.on_new_request(new_ctx)
            _wait_for_router_event(monitor, zmq.EVENT_HANDSHAKE_SUCCEEDED)
            poll_until(lambda: self._both_ready(mgr_a, mgr_b))
            assert mgr_b._sessions[peer_a] is not old_peer_session
            assert mgr_a.lookup([b"key"], ctx)[0] == LookupResult.MISS
        finally:
            self._close_zmq_managers((mgr_a, mgr_b), monitor)

    def test_reconnect_replaces_session_the_peer_left(self):
        """A reconnect replaces the session its peer dropped without a word.

        A's connection to B dies without a disconnect reaching B, so B's
        session for A is still open when A's new ConnectMsg arrives.
        """
        (mgr_a, mgr_b), monitor = self._zmq_manager_pair()
        try:
            peer_a, peer_b = mgr_a._local_id, mgr_b._local_id
            port_b = int(peer_b.rsplit(":", 1)[1])

            def poll_until(condition):
                self._poll_until((mgr_a, mgr_b), condition)

            mgr_a.on_new_request(
                _req_context(_remote_kv_source_kv_params("127.0.0.1", port_b))
            )
            poll_until(lambda: self._both_ready(mgr_a, mgr_b))
            old_peer_session = mgr_b._sessions[peer_a]

            mgr_a._sessions[peer_b]._conn.mark_dead()
            list(mgr_a.get_finished_jobs())
            assert peer_b not in mgr_a._sessions
            assert old_peer_session.alive

            mgr_a.on_new_request(
                _req_context(
                    _remote_kv_source_kv_params("127.0.0.1", port_b, "req-2"), "test-2"
                )
            )
            poll_until(lambda: self._both_ready(mgr_a, mgr_b))
            assert mgr_b._sessions[peer_a] is not old_peer_session
        finally:
            self._close_zmq_managers((mgr_a, mgr_b), monitor)

    def test_rejected_connect_tells_the_peer(self):
        """A peer whose ConnectMsg is rejected learns it before its own timeout.

        A ROUTER keeps answering the peer's heartbeats after this side gives up
        on the connection, so only a DisconnectMsg tells the peer.
        """
        (mgr_a, mgr_b), monitor = self._zmq_manager_pair()
        try:
            peer_b = mgr_b._local_id
            port_b = int(peer_b.rsplit(":", 1)[1])

            def reject(*args, **kwargs):
                raise ValueError("unusable agent metadata")

            mgr_b._data.add_remote_peer_async = reject
            mgr_a.on_new_request(
                _req_context(_remote_kv_source_kv_params("127.0.0.1", port_b))
            )
            assert peer_b in mgr_a._sessions
            self._poll_until((mgr_a, mgr_b), lambda: peer_b not in mgr_a._sessions)
        finally:
            self._close_zmq_managers((mgr_a, mgr_b), monitor)

    def test_both_loads_succeed(self):
        mgr_a, mgr_b = _build_paired_managers()

        a_loads_kv = "req-AtoB-load"  # A loads, B serves
        b_loads_kv = "req-BtoA-load"  # B loads, A serves

        a_decoder_params = {
            "remote_prefiller": {
                "kv_request_id": a_loads_kv,
                "remote_host": "B",
                "remote_port": 2,
            },
        }
        b_decoder_params = {
            "remote_prefiller": {
                "kv_request_id": b_loads_kv,
                "remote_host": "A",
                "remote_port": 1,
            },
        }
        a_prefiller_params = {"remote_decoder": {"kv_request_id": b_loads_kv}}
        b_prefiller_params = {"remote_decoder": {"kv_request_id": a_loads_kv}}

        # 1. Both sides open client-role sessions toward the peer.
        mgr_a.on_new_request(_req_context(a_decoder_params))
        mgr_b.on_new_request(_req_context(b_decoder_params))

        # 2. Both sides store the blocks the peer will fetch.
        mgr_a.submit_store(
            _job_metadata(
                job_id=100,
                keys=[OffloadKey(b"a-block")],
                chunk_ids=[0],
                kv_params=a_prefiller_params,
            )
        )
        mgr_b.submit_store(
            _job_metadata(
                job_id=200,
                keys=[OffloadKey(b"b-block")],
                chunk_ids=[0],
                kv_params=b_prefiller_params,
            )
        )

        # 3. Both sides submit loads.
        mgr_a.submit_load(
            _job_metadata(
                job_id=101,
                keys=[OffloadKey(b"b-block")],
                chunk_ids=[0],
                kv_params=a_decoder_params,
            )
        )
        mgr_b.submit_load(
            _job_metadata(
                job_id=201,
                keys=[OffloadKey(b"a-block")],
                chunk_ids=[0],
                kv_params=b_decoder_params,
            )
        )

        # 4. Drive several poll iterations on each side. Each
        # get_finished_jobs() call invokes _poll_once synchronously.
        all_a: list[JobResult] = []
        all_b: list[JobResult] = []
        for _ in range(8):
            all_a.extend(list(mgr_a.get_finished_jobs()))
            all_b.extend(list(mgr_b.get_finished_jobs()))

        # Both load jobs and both store jobs must complete successfully.
        a_ok = {r.job_id for r in all_a if r.success}
        b_ok = {r.job_id for r in all_b if r.success}
        # A: load job 101 + store job 100
        assert 101 in a_ok, f"A loads succeeded: {a_ok}"
        assert 100 in a_ok, f"A stores succeeded: {a_ok}"
        # B: load job 201 + store job 200
        assert 201 in b_ok, f"B loads succeeded: {b_ok}"
        assert 200 in b_ok, f"B stores succeeded: {b_ok}"

    def test_late_fetch_after_reap_fails_immediately(self, monkeypatch):
        """A fetch for a reaped kv_request_id fails in one round trip.

        The producer drops parked blocks once unbound_store_timeout_s
        expires. A consumer whose fetch arrives after that must learn on the
        next tick via TransferDoneMsg(success=False) — not stall for
        _PD_LOAD_TIMEOUT_S and then take the abort path.
        """
        from vllm.v1.kv_offload.tiering.p2p.session.client import (
            _PD_LOAD_TIMEOUT_S,
        )

        mgr_a, mgr_b = _build_paired_managers()
        kv_id = "req-late"

        # Record every message type leaving the consumer, so the assertion
        # below can prove no abort was ever needed.
        sent_from_a: list[str] = []
        ctrl_a = mgr_a._control
        assert isinstance(ctrl_a, _LoopbackControl)
        drain = ctrl_a._drain_outbound_to

        def recording_drain(peer_local_id: str):
            out = drain(peer_local_id)
            sent_from_a.extend(msg.get("type") for _, msg in out)
            return out

        monkeypatch.setattr(ctrl_a, "_drain_outbound_to", recording_drain)

        # Producer parks the blocks, then reaps them before any fetch lands.
        mgr_b.submit_store(
            _job_metadata(
                job_id=200,
                keys=[OffloadKey(b"b-block")],
                chunk_ids=[0],
                kv_params={"remote_decoder": {"kv_request_id": kv_id}},
            )
        )
        mgr_b._unbound_store_timeout_s = 0.0
        reap_results = list(mgr_b.get_finished_jobs())
        assert JobResult(job_id=200, success=False) in reap_results
        assert kv_id in mgr_b._reaped_stores

        # Consumer now asks for the blocks that no longer exist.
        consumer_params = {
            "remote_prefiller": {
                "kv_request_id": kv_id,
                "remote_host": "B",
                "remote_port": 2,
            },
        }
        mgr_a.on_new_request(_req_context(consumer_params, req_id=kv_id))
        mgr_a.submit_load(
            _job_metadata(
                job_id=101,
                keys=[OffloadKey(b"b-block")],
                chunk_ids=[0],
                kv_params=consumer_params,
                req_id=kv_id,
            )
        )

        started = time.monotonic()
        all_a: list[JobResult] = []
        for _ in range(8):
            all_a.extend(list(mgr_a.get_finished_jobs()))
            list(mgr_b.get_finished_jobs())
        elapsed = time.monotonic() - started

        assert JobResult(job_id=101, success=False) in all_a, all_a
        assert kv_id in mgr_a._failed_req_ids
        assert "abort_fetch" not in sent_from_a, sent_from_a
        assert elapsed < _PD_LOAD_TIMEOUT_S


# ---------------------------------------------------------------------------
# _accept_new_peers — duplicate connection rejection
# ---------------------------------------------------------------------------


class _RecordingConn:
    """Inbound connection stub that records close()/peer_id only."""

    def __init__(self, peer_id: str) -> None:
        self.peer_id = peer_id
        self.close_calls: int = 0

    def close(self) -> None:
        self.close_calls += 1


class TestAcceptNewPeers:
    """A second inbound from an already-connected peer is rejected and the
    new conn is closed; the existing session is left untouched."""

    def test_duplicate_connection_is_closed_and_existing_session_untouched(self):
        mgr = _make_manager()
        peer_id = "10.0.0.1:8000"
        existing = _FakeSession(peer_id=peer_id, connected=True)
        mgr._sessions[peer_id] = existing

        new_conn = _RecordingConn(peer_id)
        mgr._accept_new_peers([new_conn])  # type: ignore[list-item]  # ControlConnection stand-in

        # Manager swallowed the ValueError and closed the duplicate conn.
        assert new_conn.close_calls == 1
        # Existing session was NOT re-attached.
        assert existing.attached == []
        # Session map unchanged.
        assert mgr._sessions[peer_id] is existing

    def test_creates_session_for_new_peer(self):
        """An inbound conn from a peer with no existing session creates
        a fresh connected session and registers it under conn.peer_id.
        The prefiller has no pre-created pending session anymore — the
        first signal of a peer's existence is its inbound connection."""

        class FakeData:
            block_len = 4096
            base_addr = 0x1000
            num_blocks = 16
            config_fingerprint = ""
            connect_compat_fields = {}

            def get_agent_metadata(self):
                return b"meta"

            def add_remote_peer(self, *args, **kwargs):
                pass

            def add_remote_peer_async(self, *args, **kwargs):
                future: Future[None] = Future()
                future.set_result(None)
                return future

        mgr = _make_manager()
        mgr._data = FakeData()
        peer_id = "10.0.0.1:8000"

        # Real ControlConnection-shaped fake: send/close/peer_id only.
        sent: list[dict] = []

        class _Conn:
            def __init__(self, pid: str) -> None:
                self.peer_id = pid
                self.alive = True

            def send(self, msg: dict) -> None:
                sent.append(msg)

            def close(self) -> None:
                self.alive = False

        mgr._accept_new_peers([_Conn(peer_id)])  # type: ignore[list-item]  # ControlConnection stand-in

        assert peer_id in mgr._sessions
        assert mgr._sessions[peer_id].connected is True
        # Session sent its ConnectMsg on the new connection.
        assert any(m for m in sent)


# ---------------------------------------------------------------------------
# _poll_once orchestration
# ---------------------------------------------------------------------------


class TestPollOnce:
    """_poll_once must drain control, poll every session, surface results,
    and reap dead sessions."""

    def test_orchestrates_poll_and_reap(self):
        mgr = _make_manager()

        # Alive session whose poll() returns one load + one store.
        peer_alive = "10.0.0.2:9000"
        alive = _FakeSession(
            peer_id=peer_alive,
            alive=True,
            connected=True,
            loads=[LoadResult(job_id=11, kv_request_id="req-11", success=True)],
            stores=[StoreResult(job_id=22, success=True)],
        )
        mgr._sessions[peer_alive] = alive

        # Dead session whose pending close() jobs surface as failures.
        peer_dead = "10.0.0.3:9999"
        dead = _FakeSession(
            peer_id=peer_dead,
            alive=False,
            connected=True,
            close_jobs=[33],
            close_req_ids=["req-33"],
            close_stores=[44],
        )
        mgr._sessions[peer_dead] = dead
        mgr.on_new_request(
            _req_context(
                _remote_prefiller_kv_params(
                    remote_host="10.0.0.3", remote_port=9999, kv_request_id="req-33"
                ),
                req_id="req-33",
            )
        )

        class _Ctrl:
            def poll(self_inner):
                return []

        class _Data:
            def remove_remote_peer(self_inner, pid):
                pass

        mgr._control = _Ctrl()
        mgr._data = _Data()

        mgr._poll_once()

        # Every session was polled — alive's results landed.
        # Dead session was reaped — its close() failures landed.
        finished = mgr._finished_jobs
        ok = {(r.job_id, r.success) for r in finished}
        assert (11, True) in ok  # alive load result
        assert (22, True) in ok  # alive store result
        assert (33, False) in ok  # dead session's pending load
        assert (44, False) in ok  # dead session's pending store
        assert "req-33" in mgr._failed_req_ids
        assert peer_dead not in mgr._sessions
        assert peer_alive in mgr._sessions

    def test_failed_load_carries_its_deferred_release(self):
        """A session's deferred release reaches the engine's JobResult, so the
        TieringManager holds the load's chunks until the event is set."""
        mgr = _make_manager()
        peer = "10.0.0.2:9000"
        release = threading.Event()
        mgr._sessions[peer] = _FakeSession(
            peer_id=peer,
            loads=[
                LoadResult(
                    job_id=11,
                    kv_request_id="req-11",
                    success=False,
                    deferred_release=release,
                )
            ],
        )
        mgr.on_new_request(
            _req_context(
                _remote_prefiller_kv_params(
                    remote_host="10.0.0.2", remote_port=9000, kv_request_id="req-11"
                ),
                req_id="req-11",
            )
        )

        class _Ctrl:
            def poll(self_inner):
                return []

        mgr._control = _Ctrl()
        mgr._poll_once()

        (result,) = mgr._finished_jobs
        assert (result.job_id, result.success) == (11, False)
        assert result.deferred_release is release
        assert "req-11" in mgr._failed_req_ids

    def test_new_fetch_id_binds_and_replays_unbound_batches(self):
        """When session.poll() reports a kv_request_id whose FetchMsg
        arrived this tick, the manager binds it to that session and
        replays every parked submit_store batch via add_stored_blocks."""
        from vllm.v1.kv_offload.tiering.p2p.manager import _UnboundStoreBatch

        mgr = _make_manager()
        peer = "10.0.0.1:8000"
        sess = _FakeSession(
            peer_id=peer,
            alive=True,
            connected=True,
            new_fetch_ids=["req-1"],
        )
        mgr._sessions[peer] = sess
        mgr._unbound_stores["req-1"] = [
            _UnboundStoreBatch(job_id=5, keys=[OffloadKey(b"k1")], block_ids=[0]),
            _UnboundStoreBatch(job_id=6, keys=[OffloadKey(b"k2")], block_ids=[1]),
        ]

        class _Ctrl:
            def poll(self_inner):
                return []

        mgr._control = _Ctrl()
        mgr._poll_once()

        assert mgr._kv_to_session["req-1"] is sess
        assert "req-1" not in mgr._unbound_stores
        replayed = [
            (kv_req_id, list(keys), job_id)
            for kv_req_id, keys, _, job_id in sess.stores_added
        ]
        assert replayed == [("req-1", [b"k1"], 5), ("req-1", [b"k2"], 6)]

    def test_new_fetch_id_with_no_unbound_still_binds(self):
        """A FetchMsg for a kv_request_id with no parked batches still
        records the binding so subsequent submit_stores route fast."""
        mgr = _make_manager()
        peer = "10.0.0.1:8000"
        sess = _FakeSession(
            peer_id=peer,
            alive=True,
            connected=True,
            new_fetch_ids=["req-fast"],
        )
        mgr._sessions[peer] = sess

        class _Ctrl:
            def poll(self_inner):
                return []

        mgr._control = _Ctrl()
        mgr._poll_once()

        assert mgr._kv_to_session["req-fast"] is sess
        assert sess.stores_added == []

    @pytest.mark.parametrize("request_finished", [False, True])
    def test_failed_load_records_kv_request_id(self, request_finished):
        """An unfinished failed load records its id so future lookups return MISS.
        Finished requests still complete jobs without retaining their ids."""
        mgr = _make_manager()
        peer = "10.0.0.1:8000"
        sess = _FakeSession(
            peer_id=peer,
            alive=True,
            connected=True,
            loads=[
                LoadResult(
                    job_id=5,
                    kv_request_id="req-5",
                    success=False,
                    request_finished=request_finished,
                )
            ],
        )
        mgr._sessions[peer] = sess
        mgr.on_new_request(
            _req_context(
                _remote_prefiller_kv_params(
                    remote_host="10.0.0.1", remote_port=8000, kv_request_id="req-5"
                ),
                req_id="req-5",
            )
        )

        class _Ctrl:
            def poll(self_inner):
                return []

        mgr._control = _Ctrl()

        mgr._poll_once()

        assert mgr._finished_jobs == [JobResult(job_id=5, success=False)]
        assert ("req-5" in mgr._failed_req_ids) is not request_finished


# ---------------------------------------------------------------------------
# drain_jobs
# ---------------------------------------------------------------------------


class _DrainCtrl:
    """Trivial control fake whose poll() returns an empty list."""

    def poll(self):
        return []


class TestDrainJobs:
    def test_returns_immediately_when_quiescent(self):
        """No sessions and no inflight: drain_jobs returns without sleeping."""
        mgr = _make_manager()
        mgr._control = _DrainCtrl()

        sleeps: list[float] = []
        # If drain_jobs sleeps when nothing is pending, that's a regression.
        import vllm.v1.kv_offload.tiering.p2p.manager as m

        original_sleep = m.time.sleep
        m.time.sleep = lambda s: sleeps.append(s)
        try:
            mgr.drain_jobs()
        finally:
            m.time.sleep = original_sleep

        assert sleeps == []

    def test_returns_when_session_has_no_inflight_or_inbound(self):
        """A session with empty _inbound and _inflight does not block drain."""
        mgr = _make_manager()
        mgr._control = _DrainCtrl()
        mgr._sessions["peer:1"] = _FakeSession(peer_id="peer:1")
        # Should return on the first iteration.
        mgr.drain_jobs()

    def test_logs_warning_after_5s_then_completes(self, monkeypatch):
        """A session that stays inflight past 5s triggers the warning, and
        once it clears the loop returns."""
        mgr = _make_manager()
        mgr._control = _DrainCtrl()
        sess = _FakeSession(peer_id="peer:1")
        sess._server._inflight = {1: object()}  # non-empty
        mgr._sessions["peer:1"] = sess

        # Synthetic monotonic clock: 100.0 for the start stamp, then 106.0
        # for the first elapsed-check (past the 5s warning threshold), then
        # steady at 106.0 for any later checks.
        clock = iter([100.0, 106.0])

        def fake_monotonic() -> float:
            try:
                return next(clock)
            except StopIteration:
                return 106.0

        monkeypatch.setattr(manager_module, "_DRAIN_SLEEP_S", 0.0)

        # Spy on the warning logger directly — vllm's logger does not
        # propagate to root, so caplog can't see it.
        warnings: list[str] = []

        def record_warning(msg, *args, **_kwargs):
            warnings.append(msg % args if args else msg)

        monkeypatch.setattr(manager_module.logger, "warning", record_warning)

        # Clear inflight after the first sleep so drain can exit on the
        # next iteration's `pending` check.
        n_sleeps = 0

        def clearing_sleep(_s):
            nonlocal n_sleeps
            n_sleeps += 1
            sess._server._inflight = {}

        # Patch via a fake module on `manager_module.time` so we do not mutate
        # the global `time` module — other code in the process (e.g. the
        # buildkite test collector's pytest_runtest_logreport hook) calls
        # time.monotonic() before monkeypatch teardown.
        fake_time = SimpleNamespace(monotonic=fake_monotonic, sleep=clearing_sleep)
        monkeypatch.setattr(manager_module, "time", fake_time)

        mgr.drain_jobs()

        assert any("still draining after 5s" in w for w in warnings), warnings


# ---------------------------------------------------------------------------
# on_schedule_end
# ---------------------------------------------------------------------------


class TestOnScheduleEnd:
    def test_is_noop(self):
        """on_schedule_end is a documented no-op; just confirm it doesn't
        raise and doesn't mutate state."""
        mgr = _make_manager()
        before_sessions = dict(mgr._sessions)
        before_jobs = list(mgr._finished_jobs)
        assert (
            mgr.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=[], preempted_req_ids=(), live_plan_req_ids=()
                )
            )
            is None
        )
        assert mgr._sessions == before_sessions
        assert mgr._finished_jobs == before_jobs


# ---------------------------------------------------------------------------
# Connection death mid-transfer (real P2PSession via paired managers)
# ---------------------------------------------------------------------------


class TestConnectionDeathMidTransfer:
    """When a peer's control connection dies while a load is in flight,
    the load surfaces as failed and its kv_request_id lands in
    _failed_req_ids so future lookups route to local prefill. The
    prefiller-side store no longer travels through the session at store
    time (it's parked in _unbound_stores keyed by kv_request_id), so its
    cleanup on connection death is via on_request_finished or the
    unbound-store timeout — covered separately below."""

    def test_dead_connection_with_pending_work_surfaces_failures(self):
        mgr_a, mgr_b = _build_paired_managers()

        a_decoder_params = {
            "remote_prefiller": {
                "kv_request_id": "req-load",
                "remote_host": "B",
                "remote_port": 2,
            },
        }
        a_prefiller_params = {"remote_decoder": {"kv_request_id": "req-store"}}

        # Open the outbound session A->B and submit one load + one store.
        mgr_a.on_new_request(_req_context(a_decoder_params, req_id="req-load"))
        mgr_a.submit_store(
            _job_metadata(
                job_id=900,
                keys=[OffloadKey(b"a-block")],
                chunk_ids=[0],
                kv_params=a_prefiller_params,
            )
        )
        mgr_a.submit_load(
            _job_metadata(
                job_id=901,
                keys=[OffloadKey(b"b-block")],
                chunk_ids=[0],
                kv_params=a_decoder_params,
                req_id="req-load",
            )
        )

        # Drain anything the loopback can deliver synchronously, but stop
        # before the remote side has had time to complete the transfers.
        list(mgr_a.get_finished_jobs())

        # Sanity: store 900 is parked in unbound_stores, not in any
        # session — the producer no longer learns the peer at store time.
        assert "req-store" in mgr_a._unbound_stores

        # Kill the control connection out from under the session.
        peer_id = "B:2"
        sess = mgr_a._sessions[peer_id]
        assert sess._conn is not None
        sess._conn.mark_dead()

        # Reap surfaces the load (which lived inside the session) as
        # failed. The store 900 is not session-scoped — it survives the
        # session reap and waits for the unbound-store timeout.
        results: list[JobResult] = []
        for _ in range(3):
            results.extend(list(mgr_a.get_finished_jobs()))

        outcomes = {(r.job_id, r.success) for r in results}
        assert (901, False) in outcomes, f"load should fail: {outcomes}"
        assert (900, False) not in outcomes, f"store should still be parked: {outcomes}"
        assert "req-load" in mgr_a._failed_req_ids
        # Session removed.
        assert peer_id not in mgr_a._sessions
        # Store batch is still parked.
        assert "req-store" in mgr_a._unbound_stores

        # The engine signals the producer's request is done. That is a
        # no-op for the parked batch — `on_request_finished` does not
        # evict unbound stores; only `_reap_unbound_stores` does, after
        # the unbound-store timeout. Job 900 stays unfinished here.
        mgr_a.on_request_finished(_req_context(a_prefiller_params))
        finishes = {(r.job_id, r.success) for r in mgr_a._finished_jobs}
        assert (900, False) not in finishes
        assert (900, True) not in finishes
        assert "req-store" in mgr_a._unbound_stores

    def test_unbound_replay_on_faulting_tick_surfaces_failed_store(self):
        """Unbound store bound on a peer-fault tick must still report failure."""
        from vllm.v1.kv_offload.tiering.p2p.data.base import PollResult
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import FetchMsg

        mgr_a, mgr_b = _build_paired_managers()
        params_b = _remote_prefiller_kv_params("A", 1, kv_request_id="req-fault")
        mgr_b.on_new_request(_req_context(params_b, req_id="req-fault"))
        list(mgr_b.get_finished_jobs())
        list(mgr_a.get_finished_jobs())
        list(mgr_b.get_finished_jobs())

        # Park an unbound store on producer mgr_a before FetchMsg arrives.
        mgr_a.submit_store(
            _job_metadata(
                job_id=77,
                keys=[OffloadKey(b"k1")],
                chunk_ids=[0],
                kv_params=_remote_decoder_kv_params("req-fault"),
            )
        )
        # Deliver a FetchMsg directly into A's inbound connection alongside a
        # data-plane peer fault on the same poll tick so A disconnects, binds
        # and finalizes job 77 into _pending_store_results, and reaps B:2.
        conn_to_b = mgr_a._sessions["B:2"]._conn
        assert isinstance(conn_to_b, _LoopbackConnection)
        conn_to_b._inbox.append(
            {
                TYPE_KEY: FetchMsg.TYPE,
                FetchMsg.ROUND_SEQ: 0,
                FetchMsg.KV_REQUEST_ID: "req-fault",
                FetchMsg.KEYS: [b"k1"],
                FetchMsg.BLOCK_INDEXES: [0],
            }
        )
        orig_poll = mgr_a._data.poll
        mgr_a._data.poll = lambda peer_id=None: PollResult(
            done=orig_poll(peer_id).done,
            failed=[],
            peer_fault="NIXL_ERR_REMOTE_DISCONNECT" if peer_id == "B:2" else None,
        )

        results = list(mgr_a.get_finished_jobs())
        assert results.count(JobResult(job_id=77, success=False)) == 1


# ---------------------------------------------------------------------------
# Tests for host/port resolution in __init__ (env-var defaults)
# ---------------------------------------------------------------------------


class TestBindHostPortDefaults:
    """host/port fall back to VLLM_P2P_SIDE_CHANNEL_* when not in config."""

    @staticmethod
    def _construct(
        monkeypatch,
        dp_index=0,
        calls: dict | None = None,
        async_init=False,
        **kwargs,
    ) -> P2PSecondaryTierManager:
        """Build a manager with the transports/file-mapper stubbed out.

        The host is used verbatim (no resolution). The transport constructor
        args are recorded into `calls` (when given) so tests can assert the
        ZMQ identity (`host:port`) stays decoupled from the NIXL agent name
        (a uuid).
        """
        monkeypatch.setenv("PYTHONHASHSEED", "0")
        monkeypatch.setattr(
            manager_module,
            "FileMapper",
            SimpleNamespace(
                from_offloading_spec=lambda **_: SimpleNamespace(
                    get_run_config=lambda: {}
                )
            ),
        )
        recorded: dict = {} if calls is None else calls
        monkeypatch.setattr(
            manager_module,
            "NixlTransport",
            lambda agent_name, *a, **k: (
                recorded.update(nixl_name=agent_name, nixl_kwargs=k)
                or SimpleNamespace()
            ),
        )
        monkeypatch.setattr(
            manager_module,
            "ZmqTransport",
            lambda local_id, host, port, *a, **k: (
                recorded.update(zmq_id=local_id, zmq_host=host, zmq_port=port)
                or SimpleNamespace()
            ),
        )
        spec = SimpleNamespace(
            async_init=async_init,
            blocks_per_chunk=1,
            store_triggers=(StoreTrigger.ON_COMPUTE,),
            config=SimpleNamespace(
                parallel=SimpleNamespace(data_parallel_index=dp_index),
                cache=SimpleNamespace(hash_algo=TEST_HASH_ALGO),
            ),
        )
        return P2PSecondaryTierManager(spec, _parent_ctx(memoryview(b"")), **kwargs)

    def test_defaults_from_env_unset(self, monkeypatch):
        monkeypatch.delenv("VLLM_P2P_SIDE_CHANNEL_HOST", raising=False)
        monkeypatch.delenv("VLLM_P2P_SIDE_CHANNEL_PORT", raising=False)
        mgr = self._construct(monkeypatch)
        # localhost default is used verbatim as the dial-back identity.
        assert mgr._local_id == "localhost:5710"

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_SIDE_CHANNEL_HOST", "10.1.2.3")
        monkeypatch.setenv("VLLM_P2P_SIDE_CHANNEL_PORT", "5799")
        mgr = self._construct(monkeypatch)
        assert mgr._local_id == "10.1.2.3:5799"

    def test_explicit_config_wins(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_SIDE_CHANNEL_HOST", "10.1.2.3")
        monkeypatch.setenv("VLLM_P2P_SIDE_CHANNEL_PORT", "5799")
        mgr = self._construct(monkeypatch, host="192.0.2.5", port=6001)
        assert mgr._local_id == "192.0.2.5:6001"

    def test_dp_index_offsets_default_port(self, monkeypatch):
        monkeypatch.delenv("VLLM_P2P_SIDE_CHANNEL_HOST", raising=False)
        monkeypatch.delenv("VLLM_P2P_SIDE_CHANNEL_PORT", raising=False)
        mgr = self._construct(monkeypatch, dp_index=2)
        assert mgr._local_id == "localhost:5712"

    def test_dp_index_offsets_explicit_port(self, monkeypatch):
        mgr = self._construct(monkeypatch, dp_index=1, host="192.0.2.5", port=6000)
        assert mgr._local_id == "192.0.2.5:6001"

    @pytest.mark.parametrize("dp_index", [0, 1])
    @pytest.mark.parametrize(
        "port",
        [0, -1, 65536, True, 6000.5, "6000", [6000]],
    )
    def test_invalid_port_rejected(self, monkeypatch, port, dp_index):
        message = f"port must be an integer in 1-65535, got {port!r}"
        with pytest.raises(ValueError) as exc_info:
            self._construct(monkeypatch, dp_index=dp_index, port=port)
        assert str(exc_info.value) == message

    @pytest.mark.parametrize(("port", "dp_index"), [(65535, 1), (1, -1)])
    def test_port_with_dp_offset_out_of_range_rejected(
        self, monkeypatch, port, dp_index
    ):
        message = (
            f"port + data_parallel_index must be in 1-65535, got {port} + {dp_index}"
        )
        with pytest.raises(ValueError) as exc_info:
            self._construct(monkeypatch, dp_index=dp_index, port=port)
        assert str(exc_info.value) == message

    @pytest.mark.parametrize("async_init", [False, True])
    @pytest.mark.parametrize("num_threads", [0, -1, True, False, 2.5, "4", None])
    def test_invalid_num_threads_rejected(self, monkeypatch, num_threads, async_init):
        calls: dict = {}
        with pytest.raises(ValueError) as exc_info:
            self._construct(
                monkeypatch, calls=calls, async_init=async_init, num_threads=num_threads
            )
        assert str(exc_info.value) == (
            f"num_threads must be a positive integer, got {num_threads!r}"
        )
        # Rejected before the control socket opens.
        assert "zmq_id" not in calls

    @pytest.mark.parametrize(("port", "dp_index"), [(65535, 0), (65534, 1)])
    def test_highest_port_accepted(self, monkeypatch, port, dp_index):
        mgr = self._construct(monkeypatch, dp_index=dp_index, port=port)
        assert mgr._local_id.endswith(":65535")

    @pytest.mark.parametrize(
        "timeout_s",
        [
            0,
            -0.5,
            True,
            False,
            None,
            "",
            "2.5",
            [],
            float("nan"),
            float("inf"),
            10**400,
        ],
    )
    def test_invalid_unbound_store_timeout_rejected(self, monkeypatch, timeout_s):
        with pytest.raises(
            ValueError,
            match="unbound_store_timeout_s must be a positive finite number",
        ):
            self._construct(monkeypatch, unbound_store_timeout_s=timeout_s)

    @pytest.mark.parametrize(
        "bind_host", ["localhost", "127.0.0.1", "::1", "0.0.0.0", "::", "192.0.2.5"]
    )
    def test_host_used_verbatim(self, monkeypatch, bind_host):
        # The host is never rewritten — loopbacks and wildcards alike become
        # the dial-back identity verbatim (mirrors the NIXL connector).
        mgr = self._construct(monkeypatch, host=bind_host, port=5710)
        assert mgr._local_id == f"{bind_host}:5710"

    def test_nixl_name_decoupled_from_identity(self, monkeypatch):
        # The ZMQ identity is the verbatim host:port; the NIXL agent name is a
        # uuid, distinct from the identity and never used as an address.
        calls: dict = {}
        mgr = self._construct(monkeypatch, calls=calls, host="127.0.0.1", port=5710)
        assert calls["zmq_host"] == "127.0.0.1"
        assert calls["zmq_port"] == 5710
        assert calls["zmq_id"] == "127.0.0.1:5710"
        assert mgr._local_id == "127.0.0.1:5710"
        # nixl_name is a valid uuid4 and not the host:port identity.
        nixl_name = calls["nixl_name"]
        assert nixl_name != mgr._local_id
        assert uuid.UUID(nixl_name).version == 4

    def test_ucx_backend_params_forwarded_to_transport(self, monkeypatch):
        # A tier config's ucx_backend_params must reach the data transport;
        # the transport tests cannot see this link.
        calls: dict = {}
        self._construct(
            monkeypatch,
            calls=calls,
            ucx_backend_params={"ucx_error_handling_mode": "none"},
        )
        assert calls["nixl_kwargs"]["ucx_backend_params"] == {
            "ucx_error_handling_mode": "none"
        }

    def test_same_host_port_gets_distinct_nixl_names(self, monkeypatch):
        # The original collision: two peers sharing a host:port must still get
        # distinct NIXL agent names so add_remote_agent doesn't reject a remote
        # whose name equals the local. The per-process uuid guarantees this.
        mgr_a = self._construct(monkeypatch, host="localhost", port=5710)
        mgr_b = self._construct(monkeypatch, host="localhost", port=5710)
        assert mgr_a._local_id == mgr_b._local_id == "localhost:5710"
        assert mgr_a._nixl_agent_name != mgr_b._nixl_agent_name


# ---------------------------------------------------------------------------
# Tests for session capacity limit (VLLM_P2P_MAX_PEERS)
# ---------------------------------------------------------------------------


class TestSessionCapLimit:
    """_get_or_create_session and _accept_new_peers reject new peers when
    the session count reaches VLLM_P2P_MAX_PEERS."""

    def _make_with_control(self):
        mgr = _make_manager()
        created = []

        class FakeControl:
            def connect(self, peer_id):
                conn = _RecordingConn(peer_id)
                created.append(conn)
                return conn

            def poll(self):
                return []

        class FakeData:
            block_len = 4096
            base_addr = 0x1000
            num_blocks = 16
            config_fingerprint = ""
            connect_compat_fields = {}

            def get_agent_metadata(self):
                return b"meta"

            def add_remote_peer(self, *a, **k):
                pass

            def remove_remote_peer(self, pid):
                pass

        mgr._control = FakeControl()
        mgr._data = FakeData()
        return mgr, created

    def test_outbound_rejected_at_capacity(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "2")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr, created = self._make_with_control()
        mgr._sessions["peer-a:1"] = _FakeSession(peer_id="peer-a:1")
        mgr._sessions["peer-b:2"] = _FakeSession(peer_id="peer-b:2")

        result = mgr._get_or_create_session("peer-c:3")
        assert result is None
        assert "peer-c:3" not in mgr._sessions
        assert len(created) == 0

    def test_on_new_request_records_failure_on_cap(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr, _ = self._make_with_control()
        mgr._sessions["existing:1"] = _FakeSession(peer_id="existing:1")

        ctx = _req_context(
            kv_params=_remote_prefiller_kv_params(
                remote_host="10.0.0.2", remote_port=9000, kv_request_id="req-cap"
            ),
            req_id="req-cap",
        )
        mgr.on_new_request(ctx)
        assert "req-cap" in mgr._failed_req_ids
        assert mgr.lookup([OffloadKey(b"key")], ctx)[0] is LookupResult.MISS

    def test_inbound_rejected_at_capacity(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr, _ = self._make_with_control()
        mgr._sessions["existing:1"] = _FakeSession(peer_id="existing:1")

        conn = _RecordingConn("new-peer:2")
        mgr._accept_new_peers([conn])
        assert conn.close_calls == 1
        assert "new-peer:2" not in mgr._sessions

    def test_existing_session_reused_below_cap(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr, _ = self._make_with_control()
        existing = _FakeSession(peer_id="existing:1")
        mgr._sessions["existing:1"] = existing

        result = mgr._get_or_create_session("existing:1")
        assert result is existing


# ---------------------------------------------------------------------------
# Tests for graceful error boundary in _get_or_create_session
# ---------------------------------------------------------------------------


class TestGetOrCreateSessionErrorBoundary:
    def test_connect_failure_returns_none(self):
        mgr = _make_manager()

        class FailingControl:
            def connect(self, peer_id):
                raise RuntimeError("socket exhausted")

            def poll(self):
                return []

        mgr._control = FailingControl()
        result = mgr._get_or_create_session("bad:1")
        assert result is None
        assert "bad:1" not in mgr._sessions

    def test_session_construction_failure_closes_conn(self):
        """connect() succeeding but P2PSession construction failing must
        close the conn so it is not left registered without a session."""
        mgr = _make_manager()
        created: list[_RecordingConn] = []

        class RaisingConn(_RecordingConn):
            def send(self, msg):
                raise RuntimeError("send failed during connect")

        class Control:
            def connect(self, peer_id):
                conn = RaisingConn(peer_id)
                created.append(conn)
                return conn

            def poll(self):
                return []

        class FakeData:
            block_len = 4096
            base_addr = 0x1000
            num_blocks = 16
            config_fingerprint = ""
            connect_compat_fields = {}

            def get_agent_metadata(self):
                return b"meta"

        mgr._control = Control()
        mgr._data = FakeData()
        result = mgr._get_or_create_session("bad:2")
        assert result is None
        assert "bad:2" not in mgr._sessions
        assert len(created) == 1
        assert created[0].close_calls == 1


# ---------------------------------------------------------------------------
# Tests for idle session eviction
# ---------------------------------------------------------------------------


class TestIdleSessionEviction:
    def _make_with_fake_data(self):
        mgr = _make_manager()

        class FakeControl:
            def poll(self):
                return []

        class FakeData:
            def remove_remote_peer(self, pid):
                pass

        mgr._control = FakeControl()
        mgr._data = FakeData()
        return mgr

    def test_idle_session_evicted(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "10")
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)
        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr = self._make_with_fake_data()
        idle_session = _FakeSession(
            peer_id="idle:1",
            last_activity_at=time.monotonic() - 20,
        )
        mgr._sessions["idle:1"] = idle_session

        mgr._reap_idle_sessions()
        assert "idle:1" not in mgr._sessions

    def test_idle_session_kept_below_headroom(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "10")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)
        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr = self._make_with_fake_data()
        idle_session = _FakeSession(
            peer_id="idle:1",
            last_activity_at=time.monotonic() - 20,
        )
        mgr._sessions["idle:1"] = idle_session

        mgr._reap_idle_sessions()
        assert "idle:1" in mgr._sessions

    def test_active_session_kept(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "10")
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)
        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr = self._make_with_fake_data()
        active = _FakeSession(
            peer_id="active:1",
            last_activity_at=time.monotonic(),
        )
        mgr._sessions["active:1"] = active

        mgr._reap_idle_sessions()
        assert "active:1" in mgr._sessions

    def test_session_with_pending_work_not_evicted(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "1")
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)
        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)

        mgr = self._make_with_fake_data()
        busy = _FakeSession(
            peer_id="busy:1",
            last_activity_at=time.monotonic() - 100,
        )
        busy._server._inflight[1] = object()
        mgr._sessions["busy:1"] = busy

        mgr._reap_idle_sessions()
        assert "busy:1" in mgr._sessions

    def test_disabled_when_zero(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "0")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)

        mgr = self._make_with_fake_data()
        old = _FakeSession(
            peer_id="old:1",
            last_activity_at=time.monotonic() - 999999,
        )
        mgr._sessions["old:1"] = old

        mgr._reap_idle_sessions()
        assert "old:1" in mgr._sessions


# ---------------------------------------------------------------------------
# Reconnect backoff after a data-plane fault
# ---------------------------------------------------------------------------


class _RetiringFakeData:
    """Fake DataTransport whose retired transfers stop on demand."""

    def __init__(self) -> None:
        self.stopped: list[int] = []
        self.force_released: list[int] = []
        self.removed: list[str] = []

    def remove_remote_peer(self, pid) -> None:
        self.removed.append(pid)

    def poll_retired(self) -> list[int]:
        stopped, self.stopped = self.stopped, []
        return stopped

    def force_release_retired(self, transfer_ids) -> None:
        self.force_released.extend(transfer_ids)


class TestRetainedTransfers:
    """A reaped session's still-running transfers keep their source pins
    until the transport reports them stopped, or the hold cap expires."""

    PEER = "10.0.0.1:8000"

    def _reap(self, retained, close_stores=None):
        mgr = _make_manager()
        data = _RetiringFakeData()
        mgr._data = data
        mgr._sessions[self.PEER] = _FakeSession(
            peer_id=self.PEER,
            alive=False,
            connected=True,
            close_stores=close_stores,
            close_retained=retained,
        )
        mgr._reap_dead_sessions()
        return mgr, data

    def test_reap_holds_pins_until_transfer_stops(self):
        mgr, data = self._reap({7: frozenset({1})}, close_stores=[2])
        assert mgr._finished_jobs == [JobResult(job_id=2, success=False)]
        assert data.removed == [self.PEER]

        mgr._poll_retained()
        assert mgr._finished_jobs == [JobResult(job_id=2, success=False)]

        data.stopped = [7]
        mgr._poll_retained()
        assert mgr._finished_jobs[-1] == JobResult(job_id=1, success=False)
        assert mgr._retained == {}

    def test_shared_job_held_until_last_transfer_stops(self):
        mgr, data = self._reap({7: frozenset({1}), 8: frozenset({1})})
        data.stopped = [7]
        mgr._poll_retained()
        assert mgr._finished_jobs == []
        data.stopped = [8]
        mgr._poll_retained()
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]

    def test_hold_cap_force_releases(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(manager_module.time, "monotonic", lambda: now[0])
        mgr, data = self._reap({7: frozenset({1})})

        now[0] += _RETAINED_HOLD_CAP_S - 1
        mgr._poll_retained()
        assert data.force_released == []

        now[0] += 1
        mgr._poll_retained()
        assert data.force_released == [7]
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]
        assert mgr._retained_force_released == 1
        assert mgr._retained == {}

    def test_idle_eviction_retains_too(self, monkeypatch):
        monkeypatch.setenv("VLLM_P2P_IDLE_TIMEOUT_S", "10")
        monkeypatch.setenv("VLLM_P2P_MAX_PEERS", "1")
        import vllm.envs

        vllm.envs.__dict__.pop("VLLM_P2P_IDLE_TIMEOUT_S", None)
        vllm.envs.__dict__.pop("VLLM_P2P_MAX_PEERS", None)
        mgr = _make_manager()
        mgr._data = _RetiringFakeData()
        mgr._sessions[self.PEER] = _FakeSession(
            peer_id=self.PEER,
            last_activity_at=time.monotonic() - 20,
            close_retained={7: frozenset({1})},
        )
        mgr._reap_idle_sessions()
        assert self.PEER not in mgr._sessions
        assert mgr._retained[7][:2] == (self.PEER, frozenset({1}))
        assert mgr._finished_jobs == []

    def test_shutdown_fails_retained_jobs(self):
        mgr, _ = self._reap({7: frozenset({1})})
        mgr._data = _ShutdownFakeData()
        mgr._control = _ShutdownFakeControl()
        mgr.shutdown()
        assert JobResult(job_id=1, success=False) in mgr._finished_jobs
        assert mgr._retained == {}

    def test_outbound_waits_for_retained_transfers(self):
        """A new session would load the peer's NIXL agent under the same
        name while the reaped one's registration still holds it."""
        mgr, data = self._reap({7: frozenset({1})})

        class NoConnect:
            def connect(self, peer_id):
                raise AssertionError("connect() while transfers are retained")

        mgr._control = NoConnect()
        assert mgr._get_or_create_session(self.PEER) is None

        data.stopped = [7]
        mgr._poll_retained()
        assert not mgr._retained_peer(self.PEER)

    def test_inbound_is_told_to_disconnect_while_retained(self):
        mgr, data = self._reap({7: frozenset({1})})

        class Conn(_RecordingConn):
            def __init__(self, peer_id: str) -> None:
                super().__init__(peer_id)
                self.sent: list[dict] = []

            def send(self, msg: dict) -> None:
                self.sent.append(msg)

        conn = Conn(self.PEER)
        mgr._accept_new_peers([conn])
        assert conn.sent == [{TYPE_KEY: DisconnectMsg.TYPE}]
        assert conn.close_calls == 1
        assert self.PEER not in mgr._sessions

        data.stopped = [7]
        mgr._poll_retained()
        assert not mgr._retained_peer(self.PEER)

    def test_other_peers_are_not_held(self):
        mgr, _ = self._reap({7: frozenset({1})})
        assert not mgr._retained_peer("10.0.0.2:8000")

    def test_drain_jobs_waits_for_retained_transfers(self, monkeypatch):
        """reset_cache() asserts every job finished once drain_jobs()
        returns, so a retained transfer's store jobs must be settled."""
        mgr, data = self._reap({7: frozenset({1})})
        mgr._control = _DrainCtrl()
        polls = [0]

        def poll_retired():
            polls[0] += 1
            return [7] if polls[0] == 3 else []

        data.poll_retired = poll_retired
        monkeypatch.setattr(manager_module.time, "sleep", lambda s: None)
        mgr.drain_jobs()

        assert polls[0] == 3
        assert mgr._retained == {}
        assert JobResult(job_id=1, success=False) in mgr._finished_jobs


def test_reset_cache_aborts_load_from_silent_peer(monkeypatch, manager_lock):
    """A decoder's reset must not wait out the load timeout of a fetch its
    prefiller never serves: the drain aborts the load, fails it at once, and
    returns as soon as the AbortAck releases the chunk."""
    from tests.v1.kv_offload.tiering.p2p.test_sessions import (
        FakeConnection,
        FakeDataTransport,
        _activate,
    )
    from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
    from vllm.v1.kv_offload.tiering.p2p.session import P2PSession
    from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
        AbortAckMsg,
        AbortFetchMsg,
    )

    peer = "10.0.0.1:8000"
    p2p_tier = _make_manager()
    p2p_tier._control = _DrainCtrl()
    primary = CPUPrimaryTierOffloadingManager(
        num_chunks=4, mmap_region=_mock_mmap_region(4)
    )
    tiering = TieringOffloadingManager(
        primary_tier=primary,
        secondary_tiers=[p2p_tier],
        tier_poll_interval_s=0.0,
        lock=manager_lock,
    )
    conn = FakeConnection(peer_id=peer)
    session = P2PSession(
        peer_id=peer,
        local_id=p2p_tier._local_id,
        transport=FakeDataTransport(),
        local_block_len=4096,
        local_hash_seed="0",
        local_reference_hash=b"reference",
        conn=conn,
    )
    _activate(session, conn, peer_id=peer)
    p2p_tier._sessions[peer] = session

    key = OffloadKey(b"remote-block")
    ctx = _req_context(_remote_prefiller_kv_params())
    prepared = primary.prepare_write([key], {}, ctx)
    assert prepared is not None
    assert isinstance(prepared.store_spec, CPULoadStoreSpec)

    def alloc_fn(keys, _positions, _ctx):
        chunk_ids = prepared.store_spec.chunk_ids  # type: ignore[attr-defined]
        tiering._metrics.on_promotion_allocated(0, len(chunk_ids))
        return (list(keys), chunk_ids)

    job = TieringTransferJob(
        job_id=7,
        keys=[key],
        kind=JobKind.PROMOTION,
        req_context=ctx,
        alloc_fn=alloc_fn,
    )
    tiering.on_new_request(ctx)
    tiering._register_job(job, tier_idx=0)
    p2p_tier.submit_load(job)

    sleeps = [0]

    def ack_after_abort(_s):
        # The silent prefiller answers only the drain's AbortFetch; without
        # one the drain would spin until the load timeout.
        sleeps[0] += 1
        assert sleeps[0] < 5, "drain_jobs waited on a load no peer will write"
        if any(m[TYPE_KEY] == AbortFetchMsg.TYPE for m in conn._sent):
            conn.enqueue(
                {
                    TYPE_KEY: AbortAckMsg.TYPE,
                    AbortAckMsg.KV_REQUEST_ID: "req-1",
                    AbortAckMsg.ROUND_SEQ: 0,
                }
            )

    monkeypatch.setattr(manager_module.time, "sleep", ack_after_abort)
    tiering.reset_cache()

    assert 7 not in tiering._jobs
    assert session.alive
    assert primary.num_deferred_release_chunks == 0


def test_reaped_session_still_reports_its_demand():
    """A peer that dies mid-fetch is reaped before its demands are reported."""
    mgr = _make_manager()
    mgr._data = SimpleNamespace(remove_remote_peer=lambda pid: None)  # type: ignore[assignment]
    session = _FakeSession(alive=False)
    mgr._sessions[session.peer_id] = session  # type: ignore[assignment]
    mgr._reap_dead_sessions()

    parent = _RecordingParent()
    mgr.report_demand(parent)  # type: ignore[arg-type]
    mgr.report_demand(parent)  # type: ignore[arg-type]
    assert session.demand_reports == [parent]


class TestReconnectBackoff:
    """A peer whose session ended on a data-plane fault reconnects at once the
    first time; repeats back off from 1 s up to _RECONNECT_MAX_BACKOFF_S."""

    PEER = "10.0.0.1:8000"

    def _reap(self, mgr: P2PSecondaryTierManager, fault: str | None) -> None:
        class FakeData:
            def remove_remote_peer(self, pid):
                pass

        mgr._data = FakeData()
        session = _FakeSession(peer_id=self.PEER, alive=False, connected=True)
        session.data_plane_fault = fault
        mgr._sessions[self.PEER] = session
        mgr._reap_dead_sessions()

    def test_backoff_doubles_up_to_max(self):
        mgr = _make_manager()
        waits = []
        for _ in range(9):
            self._reap(mgr, "NIXL_ERR_REMOTE_DISCONNECT")
            waits.append(mgr._reconnect_backoff[self.PEER][0])
        assert waits == [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0, 60.0]
        assert waits[-1] == _RECONNECT_MAX_BACKOFF_S

    def test_first_fault_reconnects_at_once(self):
        mgr = _make_manager()
        self._reap(mgr, "NIXL_ERR_REMOTE_DISCONNECT")
        assert mgr._reconnect_wait(self.PEER) <= 0

    def test_control_plane_death_does_not_back_off(self):
        mgr = _make_manager()
        for _ in range(3):
            self._reap(mgr, None)
        assert self.PEER not in mgr._reconnect_backoff

    def test_healthy_peer_resets_backoff(self):
        mgr = _make_manager()
        self._reap(mgr, "fault")
        self._reap(mgr, "fault")
        backoff, _ = mgr._reconnect_backoff[self.PEER]
        assert backoff == 1.0
        # The previous wait then expired more than the max ago (no fault
        # since; no successful transfer is required).
        mgr._reconnect_backoff[self.PEER] = (
            backoff,
            time.monotonic() - _RECONNECT_MAX_BACKOFF_S - 1.0,
        )
        self._reap(mgr, "fault")
        assert mgr._reconnect_backoff[self.PEER][0] == 0.0

    def test_peer_down_log_counts_faults_across_backoff_reset(self, monkeypatch):
        warnings: list[str] = []

        def record_warning(msg, *args, **_kwargs):
            warnings.append(msg % args if args else msg)

        monkeypatch.setattr(manager_module.logger, "warning", record_warning)
        mgr = _make_manager()
        self._reap(mgr, "fault")
        self._reap(mgr, "fault")
        # Let the backoff expire: the count must keep growing regardless.
        backoff, _ = mgr._reconnect_backoff[self.PEER]
        mgr._reconnect_backoff[self.PEER] = (
            backoff,
            time.monotonic() - _RECONNECT_MAX_BACKOFF_S - 1.0,
        )
        self._reap(mgr, "fault")
        self._reap(mgr, None)

        assert mgr._data_plane_faults[self.PEER] == 3
        assert warnings[0].endswith("; data-plane fault #1")
        assert warnings[1].endswith("; data-plane fault #2; reconnect backoff 1s")
        assert warnings[2].endswith("; data-plane fault #3")
        # A control-plane death neither counts nor reports a fault.
        assert "data-plane fault" not in warnings[3]

    def test_outbound_connect_is_skipped_during_backoff(self):
        mgr = _make_manager()
        self._reap(mgr, "fault")
        self._reap(mgr, "fault")

        class NoConnect:
            def connect(self, peer_id):
                raise AssertionError("connect() during reconnect backoff")

        mgr._control = NoConnect()
        assert mgr._get_or_create_session(self.PEER) is None

    def test_inbound_is_told_to_disconnect_during_backoff(self):
        mgr = _make_manager()
        self._reap(mgr, "fault")
        self._reap(mgr, "fault")

        class Conn(_RecordingConn):
            def __init__(self, peer_id: str) -> None:
                super().__init__(peer_id)
                self.sent: list[dict] = []

            def send(self, msg: dict) -> None:
                self.sent.append(msg)

        conn = Conn(self.PEER)
        mgr._accept_new_peers([conn])  # type: ignore[list-item]
        assert conn.sent == [{TYPE_KEY: DisconnectMsg.TYPE}]
        assert conn.close_calls == 1
        assert self.PEER not in mgr._sessions


# ---------------------------------------------------------------------------
# Serving a peer while a cache reset holds primary chunks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("num_held", [4, 3])
def test_reset_held_chunks_protect_peer_promotions(
    monkeypatch, manager_lock, num_held: int
):
    consumer, server = _build_paired_managers(manager_lock)
    region = _mock_mmap_region(4)
    example = ExampleSecondaryTierManager(
        offloading_spec=SimpleNamespace(),
        parent_ctx=ParentContext(manager_lock, region.create_kv_memoryview()),
        tier_type="example",
    )
    key = OffloadKey(b"secondary-only")
    example.chunks[key] = True
    promotions: list[TransferJob] = []
    submit_load = example.submit_load

    def record_submit_load(job: TransferJob) -> None:
        promotions.append(job)
        submit_load(job)

    monkeypatch.setattr(example, "submit_load", record_submit_load)
    # Drive the server's polls on this thread, once per step.
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=4, mmap_region=region),
        secondary_tiers=[example, server],
        tier_poll_interval_s=0,
    )
    step_end = ScheduleEndContext(
        new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
    )

    def peer_lookup(kv_request_id: str) -> LookupResult:
        ctx = ReqContext(
            req_id=kv_request_id,
            kv_transfer_params=_remote_kv_source_kv_params("B", 2, kv_request_id),
        )
        consumer.on_new_request(ctx)
        for _ in range(3):
            list(consumer.get_finished_jobs())
            tiering.on_schedule_end(step_end)
        assert consumer.lookup([key], ctx)[0] is LookupResult.RETRY
        consumer.on_schedule_end(step_end)
        # The server receives the LookupMsg and serves it in one step.
        tiering.on_schedule_end(step_end)
        list(consumer.get_finished_jobs())
        return consumer.lookup([key], ctx)[0]

    try:
        local_ctx = ReqContext(req_id="local-store")
        flushed = [OffloadKey(f"flushed-{i}".encode()) for i in range(num_held)]
        tiering.on_new_request(local_ctx)
        store = tiering.prepare_store(
            flushed,
            positions_for(flushed),
            local_ctx,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert store is not None and isinstance(store.store_spec, CPULoadStoreSpec)
        held_ids = set(store.store_spec.chunk_ids.tolist())
        tiering.reset_cache(flushed)

        assert peer_lookup("req-held") is LookupResult.HIT
        held_params = _remote_kv_source_kv_params("B", 2, "req-held")
        consumer.submit_load(
            _job_metadata(6, [key], [0], held_params, req_id="req-held")
        )
        tiering.on_schedule_end(step_end)
        if num_held == 4:
            # All slots held: fetch fails cleanly with no promotion, then
            # succeeds for a fresh request after on_reset_flushed().
            assert list(consumer.get_finished_jobs()) == [JobResult(6, False)]
            assert promotions == []

            tiering.on_reset_flushed()
            assert peer_lookup("req-released") is LookupResult.HIT
            params = _remote_kv_source_kv_params("B", 2, "req-released")
            consumer.submit_load(
                _job_metadata(7, [key], [0], params, req_id="req-released")
            )
            tiering.on_schedule_end(step_end)
            assert [job.keys for job in promotions] == [[key]]
            tiering.on_schedule_end(step_end)
            assert list(consumer.get_finished_jobs()) == [JobResult(7, True)]
        else:
            # Spare slot available: peer promotion uses only the unheld chunk.
            assert [job.keys for job in promotions] == [[key]]
            assert set(promotions[0].chunk_ids.tolist()).isdisjoint(held_ids)
            tiering.on_schedule_end(step_end)
            assert list(consumer.get_finished_jobs()) == [JobResult(6, True)]
    finally:
        tiering.shutdown()


# ---------------------------------------------------------------------------
# Idleness while serving peers
# ---------------------------------------------------------------------------


def _producer_with_cpu_hit(
    key: OffloadKey,
    tier_poll_interval_s: float | None = None,
    *,
    manager_lock: threading.Lock,
) -> tuple[P2PSecondaryTierManager, TieringOffloadingManager]:
    """A consumer paired with a lone-P2P producer whose CPU tier holds key."""
    consumer, server = _build_paired_managers(manager_lock)
    kwargs = {}
    if tier_poll_interval_s is not None:
        kwargs["tier_poll_interval_s"] = tier_poll_interval_s
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(
            num_chunks=4, mmap_region=_mock_mmap_region(4)
        ),
        secondary_tiers=[server],
        **kwargs,
    )
    seed_ctx = ReqContext(req_id="seed")
    with tiering.lock:
        assert (
            tiering.primary_tier.prepare_store(
                [key], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.complete_store(
            [key], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
    return consumer, tiering


def _peer_hit(
    consumer: P2PSecondaryTierManager,
    tiering: TieringOffloadingManager,
    key: OffloadKey,
    step_producer: bool,
) -> ReqContext:
    step_end = ScheduleEndContext(
        new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
    )
    host, port = "B", 2
    ctx = ReqContext(
        req_id="req-peer",
        kv_transfer_params=_remote_kv_source_kv_params(host, port, "req-peer"),
    )
    consumer.on_new_request(ctx)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        list(consumer.get_finished_jobs())
        if step_producer:
            with tiering.lock:
                tiering.on_schedule_end(step_end)
        # A probe before the handshake ack falls back to local prefill (MISS).
        session = consumer._sessions.get(f"{host}:{port}")
        if session is not None and session.ready:
            result = consumer.lookup([key], ctx)[0]
            if result is LookupResult.HIT:
                return ctx
            assert result is LookupResult.RETRY
            consumer.on_schedule_end(step_end)
        time.sleep(0.001)
    raise AssertionError("peer lookup did not reach HIT")


@pytest.mark.cpu_test
def test_peer_hit_can_be_evicted_before_fetch(manager_lock):
    key = OffloadKey(b"resident")
    consumer, tiering = _producer_with_cpu_hit(
        key, tier_poll_interval_s=0, manager_lock=manager_lock
    )
    try:
        ctx = _peer_hit(consumer, tiering, key, step_producer=True)
        replacement = tiering.primary_tier.prepare_write(
            [OffloadKey(bytes([i])) for i in range(4)], {}, ReqContext(req_id="new")
        )
        assert replacement is not None and replacement.evicted_keys == [key]
        consumer.submit_load(_job_metadata(7, [key], [0], ctx.kv_transfer_params))
        producer = tiering.secondary_tiers[0]
        assert not list(producer.get_finished_jobs())
        assert producer.has_pending_work()
        tiering.on_schedule_end(ScheduleEndContext([], (), ()))
        assert list(consumer.get_finished_jobs()) == [JobResult(7, False)]
        assert not producer.has_pending_work()
    finally:
        tiering.shutdown()
        consumer.shutdown()


def _peer_hits(
    consumer: P2PSecondaryTierManager,
    tiering: TieringOffloadingManager,
    keys: list[OffloadKey],
    req_id: str,
) -> ReqContext:
    step_end = ScheduleEndContext([], (), ())
    ctx = ReqContext(
        req_id=req_id,
        kv_transfer_params=_remote_kv_source_kv_params("B", 2, req_id),
    )
    consumer.on_new_request(ctx)
    for _ in range(3):
        list(consumer.get_finished_jobs())
        tiering.on_schedule_end(step_end)
    assert consumer.lookup(keys, ctx) == [LookupResult.RETRY] * len(keys)
    consumer.on_schedule_end(step_end)
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        tiering.on_schedule_end(step_end)
        list(consumer.get_finished_jobs())
        if consumer.lookup(keys, ctx) == [LookupResult.HIT] * len(keys):
            return ctx
        time.sleep(0.001)
    raise AssertionError(f"peer lookup for {keys} did not reach HIT")


@pytest.mark.cpu_test
def test_streaming_fetch_releases_resident_pin_before_pending_lands(manager_lock):
    """Streaming a resident chunk unpins it before a landing sibling arrives."""
    key_a, key_b = OffloadKey(b"resident"), OffloadKey(b"landing")
    consumer, tiering = _producer_with_cpu_hit(
        key_a, tier_poll_interval_s=0, manager_lock=manager_lock
    )
    primary = tiering.primary_tier
    step_end = ScheduleEndContext([], (), ())
    try:
        # Park key_b as write-in-flight (1 slot); key_a takes 1 of 4 slots.
        writer_ctx = ReqContext(req_id="writer-b")
        assert primary.prepare_write([key_b], {key_b: 32}, writer_ctx) is not None
        assert primary.lookup([key_b], writer_ctx) == [LookupResult.HIT_PENDING]

        ctx = _peer_hits(consumer, tiering, [key_a, key_b], "req-stream")
        consumer.submit_load(
            _job_metadata(
                7, [key_a, key_b], [0, 1], ctx.kv_transfer_params, req_id=ctx.req_id
            )
        )
        tiering.on_schedule_end(step_end)
        tiering.on_schedule_end(step_end)
        assert list(consumer.get_finished_jobs()) == []
        assert primary.is_evictable(key_a) is True

        # Competing 3-slot write succeeds only because key_a unpinned early.
        competing_keys = [OffloadKey(f"comp-{i}".encode()) for i in range(3)]
        competing = primary.prepare_write(competing_keys, {}, ReqContext(req_id="comp"))
        assert competing is not None
        assert competing.evicted_keys == [key_a]

        primary.complete_write([key_b], {key_b: 32}, writer_ctx, True)
        tiering.on_schedule_end(step_end)
        assert list(consumer.get_finished_jobs()) == [JobResult(7, True)]
    finally:
        tiering.shutdown()
        consumer.shutdown()


@pytest.mark.cpu_test
def test_streaming_fetch_reuses_resident_slot_for_async_secondary_promotion(
    manager_lock,
):
    """On a 1-slot primary holding A with B on an async secondary tier,
    streaming A frees its slot before B promotes to finish the 2-chunk fetch."""
    from vllm.v1.kv_offload.async_lookup import AsyncLookupManager

    key_a, key_b = OffloadKey(b"resident-a"), OffloadKey(b"secondary-b")

    class _AsyncSecondaryTier(ExampleSecondaryTierManager):
        def __init__(self, parent_ctx: ParentContext) -> None:
            super().__init__(
                CPUOffloadingSpec(make_offloading_config()), parent_ctx, "async-sec"
            )
            chunks = self.chunks

            class _Lookup(AsyncLookupManager):
                def batch_lookup(self, keys):
                    return [k in chunks for k in keys]

            self._lookup_mgr = _Lookup(tier_type="async-sec")

        def lookup(self, keys, req_context):
            return [
                LookupResult.RETRY
                if r is None
                else (LookupResult.HIT if r else LookupResult.MISS)
                for r in self._lookup_mgr.lookup(keys, req_context)
            ]

        def on_schedule_end(self, context):
            self._lookup_mgr.flush()

        def on_request_finished(self, req_context):
            self._lookup_mgr.cleanup(req_context.req_id)

        def shutdown(self):
            self._lookup_mgr.shutdown()

    consumer, server = _build_paired_managers(manager_lock)
    region = _mock_mmap_region(1)
    secondary = _AsyncSecondaryTier(
        ParentContext(manager_lock, region.create_kv_memoryview())
    )
    secondary.chunks[key_b] = True
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=1, mmap_region=region),
        secondary_tiers=[secondary, server],
        tier_poll_interval_s=0,
    )
    step_end = ScheduleEndContext([], (), ())
    try:
        seed_ctx = ReqContext(req_id="seed")
        assert (
            tiering.primary_tier.prepare_store(
                [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.complete_store(
            [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )

        ctx = _peer_hits(consumer, tiering, [key_a, key_b], "req-one-slot")
        consumer.submit_load(
            _job_metadata(
                7, [key_a, key_b], [0, 1], ctx.kv_transfer_params, req_id=ctx.req_id
            )
        )
        results: list[JobResult] = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not results:
            tiering.on_schedule_end(step_end)
            results = list(consumer.get_finished_jobs())
            time.sleep(0.001)
        assert results == [JobResult(7, True)]
    finally:
        tiering.shutdown()
        consumer.shutdown()


class _DeferredLoadSecondaryTier(ExampleSecondaryTierManager):
    """Secondary tier whose loads stay unmaterialized until explicitly run."""

    def __init__(self, parent_ctx: ParentContext) -> None:
        super().__init__(
            CPUOffloadingSpec(make_offloading_config()), parent_ctx, "deferred-sec"
        )
        self.pending_loads: list[TransferJob] = []

    def submit_load(self, job_metadata: TransferJob) -> None:
        self.pending_loads.append(job_metadata)


@pytest.mark.cpu_test
def test_streaming_fetch_fails_fast_when_promoted_chunk_is_invalidated(manager_lock):
    """If a chunk queued for secondary promotion is invalidated in primary while
    a streaming peer fetch waits on it, the producer rejects the fetch on the
    next step instead of waiting for the serve timeout."""
    from tests.v1.kv_offload.tiering.test_tiering_offloading import (
        _invalidate_request_ctx,
    )

    key_a, key_b = OffloadKey(b"resident-a"), OffloadKey(b"secondary-b")
    consumer, server = _build_paired_managers(manager_lock)
    region = _mock_mmap_region(3)
    secondary = _DeferredLoadSecondaryTier(
        ParentContext(manager_lock, region.create_kv_memoryview())
    )
    secondary.chunks[key_b] = True
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=3, mmap_region=region),
        secondary_tiers=[secondary, server],
        tier_poll_interval_s=0,
    )
    step_end = ScheduleEndContext([], (), ())
    try:
        seed_ctx = ReqContext(req_id="seed")
        assert (
            tiering.primary_tier.prepare_store(
                [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.complete_store(
            [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )

        ctx = _peer_hits(consumer, tiering, [key_a, key_b], "req-inv")
        consumer.submit_load(
            _job_metadata(
                7, [key_a, key_b], [0, 1], ctx.kv_transfer_params, req_id=ctx.req_id
            )
        )
        tiering.on_schedule_end(step_end)
        tiering.on_schedule_end(step_end)
        assert len(secondary.pending_loads) == 1
        assert list(consumer.get_finished_jobs()) == []

        inv_ctx = _invalidate_request_ctx("inv-writer")
        tiering.primary_tier.on_new_request(inv_ctx)
        assert (
            tiering.primary_tier.prepare_store(
                [key_b], [16], inv_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.on_request_finished(inv_ctx)
        assert tiering.primary_tier.is_invalidated(key_b)

        finished: list[JobResult] = []
        for _ in range(3):
            tiering.on_schedule_end(step_end)
            finished = list(consumer.get_finished_jobs())
            if finished:
                break
        assert finished == [JobResult(7, False)]
    finally:
        tiering.shutdown()
        consumer.shutdown()


@pytest.mark.cpu_test
def test_streaming_fetch_claims_chunk_stored_locally_before_promotion_runs(
    manager_lock,
):
    """If a local GPU store lands a chunk in primary while a secondary promotion
    for the same key has not materialized yet, the streaming peer fetch claims
    and streams the ready primary chunk immediately."""
    key_a, key_b = OffloadKey(b"resident-a"), OffloadKey(b"secondary-b")
    consumer, server = _build_paired_managers(manager_lock)
    region = _mock_mmap_region(3)
    secondary = _DeferredLoadSecondaryTier(
        ParentContext(manager_lock, region.create_kv_memoryview())
    )
    secondary.chunks[key_b] = True
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=3, mmap_region=region),
        secondary_tiers=[secondary, server],
        tier_poll_interval_s=0,
    )
    step_end = ScheduleEndContext([], (), ())
    try:
        seed_ctx = ReqContext(req_id="seed")
        assert (
            tiering.primary_tier.prepare_store(
                [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.complete_store(
            [key_a], [16], seed_ctx, trigger=StoreTrigger.ON_COMPUTE
        )

        ctx = _peer_hits(consumer, tiering, [key_a, key_b], "req-local-hit")
        consumer.submit_load(
            _job_metadata(
                7, [key_a, key_b], [0, 1], ctx.kv_transfer_params, req_id=ctx.req_id
            )
        )
        tiering.on_schedule_end(step_end)
        tiering.on_schedule_end(step_end)
        assert len(secondary.pending_loads) == 1
        assert list(consumer.get_finished_jobs()) == []

        writer_ctx = ReqContext(req_id="local-writer")
        tiering.primary_tier.on_new_request(writer_ctx)
        assert (
            tiering.primary_tier.prepare_store(
                [key_b], [16], writer_ctx, trigger=StoreTrigger.ON_COMPUTE
            )
            is not None
        )
        tiering.primary_tier.complete_store(
            [key_b], [16], writer_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        tiering.primary_tier.on_request_finished(writer_ctx)
        assert tiering.primary_tier.lookup([key_b], writer_ctx) == [LookupResult.HIT]

        finished: list[JobResult] = []
        for _ in range(3):
            tiering.on_schedule_end(step_end)
            finished = list(consumer.get_finished_jobs())
            if finished:
                break
        assert finished == [JobResult(7, True)]
    finally:
        tiering.shutdown()
        consumer.shutdown()


@pytest.mark.cpu_test
@pytest.mark.parametrize("fetch", [False, True])
def test_peer_lookup_counts_as_demand_only_after_fetch(fetch, manager_lock):
    key = OffloadKey(b"resident")
    consumer, tiering = _producer_with_cpu_hit(
        key, tier_poll_interval_s=0, manager_lock=manager_lock
    )
    try:
        ctx = _peer_hit(consumer, tiering, key, step_producer=True)
        if fetch:
            consumer.submit_load(_job_metadata(7, [key], [0], ctx.kv_transfer_params))
        else:
            consumer.on_request_finished(ctx)
        step = ScheduleEndContext([], (), ())
        tiering.on_schedule_end(step)
        assert tiering.primary_tier.is_evictable(key) is (not fetch)
        assert list(consumer.get_finished_jobs()) == (
            [JobResult(7, True)] if fetch else []
        )
        tiering.on_schedule_end(step)

        primary = tiering.primary_tier
        replacement = primary.prepare_write(
            [OffloadKey(bytes([i])) for i in range(4)], {}, ReqContext(req_id="new")
        )
        assert replacement is not None and replacement.evicted_keys == [key]
        stats = primary.get_stats()
        assert stats is not None
        evictions = stats.data["data"][CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS]
        assert evictions == {("true" if fetch else "false",): 1}
        first_demands = stats.data["data"].get(
            CPUOffloadingMetrics.CPU_CHUNK_TIME_TO_FIRST_DEMAND, {}
        )
        assert len(first_demands.get((), [])) == int(fetch)
    finally:
        tiering.shutdown()
        consumer.shutdown()


@pytest.mark.cpu_test
def test_pd_store_counts_only_fetched_keys_as_demand(manager_lock):
    """A prefiller job stores two keys and the decoder fetches one of them."""
    fetched, unfetched = OffloadKey(b"fetched"), OffloadKey(b"unfetched")
    consumer, tiering = _producer_with_cpu_hit(
        fetched, tier_poll_interval_s=0, manager_lock=manager_lock
    )
    (producer,) = tiering.secondary_tiers
    primary = tiering.primary_tier
    step_end = ScheduleEndContext([], (), ())
    try:
        seed_ctx = ReqContext(req_id="seed")
        trigger = StoreTrigger.ON_COMPUTE
        assert primary.prepare_store([unfetched], [16], seed_ctx, trigger=trigger)
        primary.complete_store([unfetched], [16], seed_ctx, trigger=trigger)

        ctx = _req_context(_remote_prefiller_kv_params("B", 2))
        consumer.on_new_request(ctx)
        for _ in range(3):
            list(consumer.get_finished_jobs())
            tiering.on_schedule_end(step_end)
        consumer.submit_load(_job_metadata(10, [fetched], [0], ctx.kv_transfer_params))
        tiering.on_schedule_end(step_end)
        job = tiering._claim(
            [fetched, unfetched],
            {},
            _req_context(_remote_decoder_kv_params()),
            0,
            kind=JobKind.STORE,
        ).job
        assert job is not None
        producer.submit_store(job)
        tiering.on_schedule_end(step_end)
        assert list(consumer.get_finished_jobs()) == [JobResult(10, True)]
        assert not tiering._jobs

        replacement = primary.prepare_write(
            [OffloadKey(bytes([i])) for i in range(4)], {}, ReqContext(req_id="new")
        )
        assert replacement is not None
        assert set(replacement.evicted_keys) == {fetched, unfetched}
        stats = primary.get_stats()
        assert stats is not None
        evictions = stats.data["data"][CPUOffloadingMetrics.CPU_CHUNK_EVICTIONS]
        assert evictions == {("true",): 1, ("false",): 1}
    finally:
        tiering.shutdown()
        consumer.shutdown()


class TestIdleWhileServingPeers:
    @pytest.mark.cpu_test
    def test_peer_hit_does_not_block_idleness(self, manager_lock):
        """A lone-P2P producer with a live tier-poll thread serves a whole peer
        request without an engine step, so its pin must not count as pending
        work, and the fetch must still complete and release the pin."""
        key = OffloadKey(b"cpu-resident")
        consumer, tiering = _producer_with_cpu_hit(key, manager_lock=manager_lock)
        try:
            assert tiering._tier_poll_thread is not None
            ctx = _peer_hit(consumer, tiering, key, step_producer=False)
            with tiering.lock:
                assert not tiering._jobs
                assert tiering.has_pending_work() is False

            def alloc_fn(keys, _positions, _ctx):
                tiering._metrics.on_promotion_allocated(0, 1)
                return (list(keys), np.array([0], dtype=np.int32))

            consumer.submit_load(
                TieringTransferJob(
                    job_id=7,
                    keys=[key],
                    kind=JobKind.PROMOTION,
                    req_context=ctx,
                    alloc_fn=alloc_fn,
                )
            )
            results: list[JobResult] = []
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                results.extend(consumer.get_finished_jobs())
                with tiering.lock:
                    if not tiering._jobs and results:
                        break
                time.sleep(0.001)
            assert JobResult(job_id=7, success=True) in results
            with tiering.lock:
                assert not tiering._jobs
        finally:
            tiering.shutdown()

    @pytest.mark.cpu_test
    def test_peer_hit_without_poll_thread_is_pending(self, manager_lock):
        """With the tier-poll thread disabled only a step completes the
        fetch, so the engine must keep stepping."""
        key = OffloadKey(b"cpu-resident")
        consumer, tiering = _producer_with_cpu_hit(
            key, tier_poll_interval_s=0, manager_lock=manager_lock
        )
        try:
            assert tiering._tier_poll_thread is None
            _peer_hit(consumer, tiering, key, step_producer=True)
            assert not tiering._jobs
            assert tiering.has_pending_work() is True
        finally:
            tiering.shutdown()


class _ControlledDrainData(_FakeData):
    """Hold external transfers and inject peer traffic at an exact poll."""

    def __init__(self, local_id):
        super().__init__(local_id)
        self.hold = False
        self.on_poll = None

    def poll(self, peer_id=None):
        from vllm.v1.kv_offload.tiering.p2p.data.base import PollResult

        if self.on_poll is not None:
            self.on_poll()
        if self.hold:
            return PollResult(done=[], failed=[])
        return super().poll(peer_id)


@pytest.fixture
def drain_transports():
    return [_ControlledDrainData("A:1"), _ControlledDrainData("B:2")]


@pytest.fixture
def drain_peers(monkeypatch, drain_transports, manager_lock, request):
    """Real managers and sessions; only the wire transports are in memory."""
    init_none_hash(sha256)
    a = _LoopbackControl("A:1")
    b = _LoopbackControl("B:2")
    a.pair(b)
    controls = {"A:1": a, "B:2": b}
    monkeypatch.setattr(
        manager_module, "ZmqTransport", lambda local_id, *_: controls[local_id]
    )
    transports = iter(drain_transports)
    monkeypatch.setattr(
        manager_module, "NixlTransport", lambda *_, **__: next(transports)
    )
    spec = CPUOffloadingSpec(make_offloading_config())
    second_spec = CPUOffloadingSpec(make_offloading_config())
    second_spec.async_init = getattr(request, "param", False)
    peers = [
        P2PSecondaryTierManager(
            peer_spec,
            _parent_ctx(
                memoryview(bytearray(16 * 4096)).cast("B", shape=(16, 4096)),
                manager_lock,
            ),
            host=host,
            port=port,
        )
        for peer_spec, host, port in [(spec, "A", 1), (second_spec, "B", 2)]
    ]
    drain_transports[0].register_remote_memory(
        peers[1]._local_id, peers[1]._primary_kv_view, peers[1]._block_size_bytes
    )
    drain_transports[1].register_remote_memory(
        peers[0]._local_id, peers[0]._primary_kv_view, peers[0]._block_size_bytes
    )
    try:
        yield peers
    finally:
        for peer in peers:
            peer.shutdown()


@pytest.mark.parametrize("drain_peers", [True], indirect=True)
def test_decoder_fetch_is_rejected_for_skipped_prefill(drain_peers, monkeypatch):
    decoder, prefiller = drain_peers
    prefill = ReqContext(
        req_id="prefill", kv_transfer_params=_remote_decoder_kv_params()
    )
    assert not prefiller.on_new_request(prefill).receives_stores
    prefiller.on_request_finished(prefill)
    elapse_p2p_retention_window(monkeypatch)
    list(prefiller.get_finished_jobs())

    decode = ReqContext(
        req_id="decode", kv_transfer_params=_remote_prefiller_kv_params("B", 2)
    )
    decoder.on_new_request(decode)
    prefiller.start_background_init()
    prefiller._finish_background_init()
    for _ in range(3):
        list(decoder.get_finished_jobs())
        list(prefiller.get_finished_jobs())
    decoder.submit_load(
        TieringTransferJob(
            1,
            decode,
            [OffloadKey(b"key")],
            kind=JobKind.PROMOTION,
            alloc_fn=lambda keys, _positions, ctx: (list(keys), np.array([0])),
        )
    )
    list(prefiller.get_finished_jobs())
    assert list(decoder.get_finished_jobs()) == [JobResult(1, False)]


@pytest.mark.parametrize("drain_peers", [True], indirect=True)
def test_p2p_registration_only_enables_new_requests(drain_peers):
    ready, warming = drain_peers
    old = ReqContext(
        req_id="old",
        kv_transfer_params=_remote_prefiller_kv_params("B", 2)
        | _remote_decoder_kv_params(),
    )
    new = ReqContext(
        req_id="new",
        kv_transfer_params=_remote_prefiller_kv_params("A", 1)
        | _remote_decoder_kv_params(),
    )
    key = OffloadKey(b"key")

    # A ready sibling can populate routing metadata on the same request.
    assert ready.on_new_request(old).receives_stores
    assert not warming.on_new_request(old).receives_stores
    assert warming.lookup([key], old)[0] is LookupResult.MISS
    warming.start_background_init()
    warming._finish_background_init()
    assert warming.is_ready()
    assert warming.lookup([key], old)[0] is LookupResult.MISS
    warming.submit_store(
        TieringTransferJob(1, old, [key], kind=JobKind.STORE, chunk_ids=np.array([0]))
    )
    assert list(warming.get_finished_jobs()) == [JobResult(1, False)]
    assert warming.on_new_request(new).policy is OffloadPolicy.REQUEST_LEVEL
    assert warming.lookup([key], new)[0] is LookupResult.HIT
    warming.on_request_finished(old)
    assert warming.lookup([key], new)[0] is LookupResult.HIT
    warming.on_request_finished(new)
    ready.on_request_finished(old)


@pytest.mark.parametrize("bound", [False, True])
def test_drain_fails_unfetched_stores_and_rejects_late_fetch(drain_peers, bound):
    """Reset must release every queued pin without offering stale chunk ids."""
    consumer, producer = drain_peers
    ctx = _req_context(_remote_prefiller_kv_params("B", 2))
    consumer.on_new_request(ctx)
    for _ in range(3):
        list(consumer.get_finished_jobs())
        list(producer.get_finished_jobs())

    key = OffloadKey(b"unfetched")
    if bound:
        first = OffloadKey(b"first")
        consumer.submit_load(_job_metadata(10, [first], [0], ctx.kv_transfer_params))
        list(producer.get_finished_jobs())
        producer.submit_store(
            _job_metadata(11, [first], [0], _remote_decoder_kv_params())
        )
        assert list(producer.get_finished_jobs()) == [JobResult(11, True)]
        assert list(consumer.get_finished_jobs()) == [JobResult(10, True)]

    for job_id in (20, 21):
        producer.submit_store(
            _job_metadata(job_id, [key], [job_id - 20], _remote_decoder_kv_params())
        )
    producer.drain_jobs()
    assert sorted(producer.get_finished_jobs(), key=lambda result: result.job_id) == [
        JobResult(20, False),
        JobResult(21, False),
    ]
    producer.drain_jobs()
    assert list(producer.get_finished_jobs()) == []

    consumer.submit_load(_job_metadata(30, [key], [1], ctx.kv_transfer_params))
    list(producer.get_finished_jobs())
    assert list(consumer.get_finished_jobs()) == [JobResult(30, False)]
    producer.submit_store(_job_metadata(31, [key], [0], _remote_decoder_kv_params()))
    assert list(producer.get_finished_jobs()) == [JobResult(31, False)]


def test_reset_cache_releases_parked_p2p_slots(drain_peers, manager_lock):
    """The real tiering reset can reclaim every slot held for an absent decoder."""
    _, producer = drain_peers
    region = SharedOffloadRegion(
        engine_id=str(uuid.uuid4()),
        num_chunks=8,
        rank=0,
        kv_bytes_per_chunk=mmap.PAGESIZE,
        cpu_page_size=mmap.PAGESIZE,
        unlink_owner=True,
    )
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=region),
        secondary_tiers=[producer],
        tier_poll_interval_s=0,
    )
    ctx = _req_context(_remote_decoder_kv_params())
    keys = [OffloadKey(b"one"), OffloadKey(b"two")]
    try:
        tiering.on_new_request(ctx)
        store = tiering.prepare_store(
            keys, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert store is not None
        tiering.complete_store(
            store.keys_to_store, [16, 32], ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        tiering.on_schedule_end(ScheduleEndContext([], (), ()))
        tiering.reset_cache()
        tiering.on_reset_flushed()
        assert all(result is LookupResult.MISS for result in tiering.lookup(keys, ctx))
        new_keys = [OffloadKey(str(i).encode()) for i in range(8)]
        replacement = tiering.prepare_store(
            new_keys,
            positions_for(new_keys),
            ctx,
            trigger=StoreTrigger.ON_COMPUTE,
        )
        assert replacement is not None
        assert len(replacement.keys_to_store) == 8
    finally:
        tiering.shutdown()
        region.cleanup()


def test_drain_rejects_fetch_arriving_mid_poll(drain_peers, drain_transports):
    """A fetch arriving during drain must not leave a live producer binding."""
    consumer, producer = drain_peers
    ctx = _req_context(_remote_prefiller_kv_params("B", 2, "active"))
    consumer.on_new_request(ctx)
    for _ in range(3):
        list(consumer.get_finished_jobs())
        list(producer.get_finished_jobs())
    key = OffloadKey(b"active")
    consumer.submit_load(_job_metadata(1, [key], [0], ctx.kv_transfer_params))
    list(producer.get_finished_jobs())
    producer.submit_store(
        _job_metadata(2, [key], [0], _remote_decoder_kv_params("active"))
    )
    data = drain_transports[1]
    data.hold = True
    late_ctx = _req_context(_remote_prefiller_kv_params("B", 2, "late"))
    consumer.on_new_request(late_ctx)
    polls = 0

    def peer_traffic():
        nonlocal polls
        polls += 1
        if polls == 1:
            consumer.submit_load(
                _job_metadata(3, [key], [1], late_ctx.kv_transfer_params)
            )
        elif polls == 3:
            data.hold = False

    data.on_poll = peer_traffic
    producer.drain_jobs()
    assert list(producer.get_finished_jobs()) == [JobResult(2, True)]
    assert sorted(consumer.get_finished_jobs(), key=lambda result: result.job_id) == [
        JobResult(1, True),
        JobResult(3, False),
    ]
    producer.submit_store(
        _job_metadata(4, [key], [1], _remote_decoder_kv_params("late"))
    )
    assert list(producer.get_finished_jobs()) == [JobResult(4, False)]


@pytest.mark.parametrize("fetch_before_reset", [False, True])
def test_reset_symmetric_lookup_rounds(drain_peers, manager_lock, fetch_before_reset):
    """Old HITs fail promptly after reset; fresh lookups can reuse a completed id."""
    consumer, producer = drain_peers
    region = SharedOffloadRegion(
        engine_id=str(uuid.uuid4()),
        num_chunks=8,
        rank=0,
        kv_bytes_per_chunk=mmap.PAGESIZE,
        cpu_page_size=mmap.PAGESIZE,
        unlink_owner=True,
    )
    tiering = TieringOffloadingManager(
        lock=manager_lock,
        primary_tier=CPUPrimaryTierOffloadingManager(num_chunks=8, mmap_region=region),
        secondary_tiers=[producer],
        tier_poll_interval_s=0,
    )
    key = OffloadKey(b"symmetric")
    local_ctx = ReqContext(req_id="local")
    ctx = _req_context(_remote_kv_source_kv_params("B", 2, "symmetric"))
    step = ScheduleEndContext([], (), ())

    def store():
        output = tiering.prepare_store(
            [key], [16], local_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        assert output is not None
        tiering.complete_store(
            output.keys_to_store, [16], local_ctx, trigger=StoreTrigger.ON_COMPUTE
        )
        tiering.on_schedule_end(step)

    def lookup():
        assert consumer.lookup([key], ctx)[0] is LookupResult.RETRY
        consumer.on_schedule_end(step)
        tiering.on_schedule_end(step)
        list(consumer.get_finished_jobs())
        assert consumer.lookup([key], ctx)[0] is LookupResult.HIT

    try:
        tiering.on_new_request(local_ctx)
        consumer.on_new_request(ctx)
        for _ in range(3):
            list(consumer.get_finished_jobs())
            tiering.on_schedule_end(step)
        store()
        lookup()
        if fetch_before_reset:
            consumer.submit_load(_job_metadata(1, [key], [0], ctx.kv_transfer_params))
            tiering.on_schedule_end(step)
            assert list(consumer.get_finished_jobs()) == [JobResult(1, True)]

        tiering.reset_cache()
        tiering.on_reset_flushed()
        if fetch_before_reset:
            store()
            lookup()
        consumer.submit_load(_job_metadata(2, [key], [0], ctx.kv_transfer_params))
        tiering.on_schedule_end(step)
        assert list(consumer.get_finished_jobs()) == [JobResult(2, fetch_before_reset)]
    finally:
        tiering.shutdown()
        region.cleanup()


# ---------------------------------------------------------------------------
# Tests for non-dict role params rejection
# ---------------------------------------------------------------------------


class TestNonDictRoleParamsRejected:
    """Non-dict role values must not crash EngineCore.

    Consumer roles (remote_prefiller / remote_kv_source) are treated as
    absent. A present but malformed remote_decoder is a remote-decode
    signal and must fail closed.
    """

    @pytest.mark.parametrize(
        "bad_value",
        [
            "not-a-dict",
            42,
            ["a", "list"],
            True,
        ],
    )
    def test_non_dict_remote_prefiller_treated_as_absent(self, bad_value):
        assert _parse_source({"remote_prefiller": bad_value}) is None

    @pytest.mark.parametrize(
        "bad_value",
        [
            "not-a-dict",
            42,
            ["a", "list"],
            True,
        ],
    )
    def test_non_dict_remote_decoder_fails_closed(self, bad_value):
        dest = _parse_dest({"remote_decoder": bad_value})
        assert dest is not None
        assert dest.kv_request_id is None

    @pytest.mark.parametrize(
        "bad_value",
        [
            "not-a-dict",
            42,
            ["a", "list"],
            True,
        ],
    )
    def test_non_dict_remote_kv_source_treated_as_absent(self, bad_value):
        assert _parse_source({"remote_kv_source": bad_value}) is None

    @pytest.mark.parametrize(
        "bad_params",
        [
            "not-a-dict",
            42,
            ["a", "list"],
            True,
        ],
    )
    def test_non_dict_kv_params_treated_as_absent(self, bad_params):
        assert _parse_source(bad_params) is None
        assert _parse_dest(bad_params) is None

    @pytest.mark.parametrize("request_id", [17, ["id"], {"id": "req"}])
    def test_non_string_transfer_ids_do_not_become_routing_keys(self, request_id):
        source = _parse_source(
            {
                "remote_prefiller": {
                    "remote_host": "host",
                    "remote_port": 8000,
                    "kv_request_id": request_id,
                }
            }
        )
        assert source is None

        dest = _parse_dest({"remote_decoder": {"kv_request_id": request_id}})
        assert dest is not None
        assert dest.kv_request_id is None

    def test_manager_survives_malformed_prefiller_role(self):
        """Full manager flow: malformed remote_prefiller does not crash
        on_new_request or lookup — the request is handled locally."""
        mgr = _make_manager()
        ctx = _req_context(kv_params={"remote_prefiller": "not-a-dict"})
        result = mgr.on_new_request(ctx)
        assert result.policy is OffloadPolicy.CHUNK_LEVEL
        assert mgr.lookup([b"key"], ctx)[0] is LookupResult.MISS

    def test_malformed_decoder_role_fails_store(self):
        """Malformed remote_decoder does not crash; submit_store fails
        closed instead of succeeding as a local store."""
        mgr = _make_manager()
        ctx = _req_context(kv_params={"remote_decoder": "not-a-dict"})
        result = mgr.on_new_request(ctx)
        assert result.policy is OffloadPolicy.CHUNK_LEVEL
        job = _job_metadata(job_id=1, kv_params={"remote_decoder": "not-a-dict"})
        mgr.submit_store(job)
        assert mgr._finished_jobs == [JobResult(job_id=1, success=False)]

    def test_manager_survives_malformed_kv_source_role(self):
        """Malformed remote_kv_source does not crash — request handled
        locally."""
        mgr = _make_manager()
        ctx = _req_context(kv_params={"remote_kv_source": "not-a-dict"})
        result = mgr.on_new_request(ctx)
        assert result.policy is OffloadPolicy.CHUNK_LEVEL
        assert mgr.lookup([b"key"], ctx)[0] is LookupResult.MISS


@pytest.mark.parametrize("park_before_finish", [False, True])
def test_pd_terminal_rejects_late_stores(monkeypatch, lookup_clock, park_before_finish):
    """A finished local-hit consumer must not pin later prefill chunks."""
    controls = {}

    def make_control(local_id, host, port):
        controls[local_id] = _LoopbackControl(local_id)
        return controls[local_id]

    monkeypatch.setattr(manager_module, "ZmqTransport", make_control)
    monkeypatch.setattr(
        manager_module, "NixlTransport", lambda name, view, **kw: _FakeData(name)
    )
    init_none_hash(sha256)
    spec = CPUOffloadingSpec(make_offloading_config())
    consumer = P2PSecondaryTierManager(
        spec, _parent_ctx(memoryview(bytearray(4096))), host="A", port=1
    )
    producer = P2PSecondaryTierManager(
        spec, _parent_ctx(memoryview(bytearray(4096))), host="B", port=2
    )
    controls["A:1"].pair(controls["B:2"])

    def poll():
        results: list[JobResult] = []
        for _ in range(4):
            results.extend(producer.get_finished_jobs())
            list(consumer.get_finished_jobs())
        return results

    try:
        ctx = _req_context(_remote_prefiller_kv_params("B", 2, "local-hit"))
        consumer.on_new_request(ctx)
        poll()
        if park_before_finish:
            producer.submit_store(
                _job_metadata(0, kv_params=_remote_decoder_kv_params("local-hit"))
            )
        consumer.on_request_finished(ctx)
        assert poll() == ([JobResult(0, False)] if park_before_finish else [])
        for job_id in (1, 2):
            lookup_clock.now = float(job_id)
            producer.submit_store(
                _job_metadata(job_id, kv_params=_remote_decoder_kv_params("local-hit"))
            )
            assert poll() == [JobResult(job_id, False)]
            assert "local-hit" not in producer._unbound_stores
        producer.submit_store(
            _job_metadata(3, kv_params=_remote_decoder_kv_params("other"))
        )
        assert poll() == []
        assert "other" in producer._unbound_stores
    finally:
        consumer.shutdown()
        producer.shutdown()


class TestFailedRequestIsolation:
    """Regression tests for #72478: per-request failure isolation across
    session-admission failure, peer churn, and shared kv_request_id."""

    @staticmethod
    def _ready_session(mgr: P2PSecondaryTierManager, peer: str):
        from tests.v1.kv_offload.tiering.p2p.test_sessions import (
            FakeConnection,
            FakeDataTransport,
            _activate,
        )
        from vllm.v1.kv_offload.tiering.p2p.session import P2PSession

        conn = FakeConnection(peer_id=peer)
        session = P2PSession(
            peer_id=peer,
            local_id=mgr._local_id,
            transport=FakeDataTransport(),
            local_block_len=4096,
            local_hash_seed="0",
            local_reference_hash=b"reference",
            conn=conn,
        )
        _activate(session, conn, peer_id=peer)
        return session, conn

    def test_partial_fetch_keeps_the_prefix_and_allows_later_probes(self):
        from tests.v1.kv_offload.tiering.p2p.test_sessions import _answer_lookup

        mgr = _make_manager()
        _attach_fake_transports(mgr)
        peer = "10.0.0.1:8000"
        session, conn = self._ready_session(mgr, peer)
        mgr._sessions[peer] = session
        params = _remote_kv_source_kv_params()
        ctx = _req_context(params)
        mgr.on_new_request(ctx)
        keys = [OffloadKey(b"z"), OffloadKey(b"a")]
        for key in keys:
            assert mgr.lookup([key], ctx)[0] is LookupResult.RETRY
        session.flush_pending_lookups()
        _answer_lookup(session, conn, dict.fromkeys(keys, True))
        mgr.submit_load(_job_metadata(7, keys, kv_params=params))
        _fill_chunks(mgr._primary_kv_view, mgr._block_size_bytes, [0], b"R")
        conn.enqueue(
            {
                TYPE_KEY: TransferDoneMsg.TYPE,
                TransferDoneMsg.KV_REQUEST_ID: "req-1",
                TransferDoneMsg.ROUND_SEQ: 0,
                TransferDoneMsg.SUCCESS: False,
                TransferDoneMsg.SUCCESSFUL_PREFIX_LEN: 1,
            }
        )
        assert list(mgr.get_finished_jobs()) == [
            JobResult(7, False, successful_keys=keys[:1])
        ]
        assert mgr.lookup([keys[1]], ctx)[0] is LookupResult.MISS
        assert mgr.lookup([OffloadKey(b"next")], ctx)[0] is LookupResult.RETRY

    def test_admission_failure_does_not_revive_or_collide_after_peer_recovery(
        self, monkeypatch
    ):
        """5-step repro from #72478:
        1. Request A fails session admission while peer P is unreachable.
        2. Peer P recovers; Request B with the same kv_request_id is admitted.
        3. Request B finishes.
        4. Live Request A must still MISS and fail submit_load without touching P.
        5. Request C with the same kv_request_id probes and fetches cleanly,
           unaffected when A later finishes."""
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
            FetchMsg,
            LookupRespMsg,
        )

        mgr = _make_manager()
        _attach_fake_transports(mgr)
        peer = "10.0.0.1:8000"
        params = _remote_kv_source_kv_params(
            remote_host="10.0.0.1", remote_port=8000, kv_request_id="shared"
        )
        key = OffloadKey(b"k1")

        # Step 1: Peer P unreachable when A is admitted.
        monkeypatch.setattr(mgr, "_get_or_create_session", lambda pid: None)
        ctx_a = _req_context(params, req_id="req-A")
        mgr.on_new_request(ctx_a)
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.MISS

        # Step 2: Peer P recovers; Request B with same kv_request_id is admitted.
        session, conn = self._ready_session(mgr, peer)
        mgr._sessions[peer] = session
        monkeypatch.setattr(
            mgr, "_get_or_create_session", lambda pid: mgr._sessions.get(pid)
        )
        ctx_b = _req_context(params, req_id="req-B")
        mgr.on_new_request(ctx_b)
        assert mgr.lookup([key], ctx_b)[0] is LookupResult.RETRY

        # Step 3: Request B finishes.
        mgr.on_request_finished(ctx_b)

        # Step 4: Request A is still live — must NOT revive or touch session.
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.MISS
        assert "shared" not in session._client._requests
        job_a = _job_metadata(job_id=10, keys=[key], kv_params=params, req_id="req-A")
        mgr.submit_load(job_a)
        assert list(mgr.get_finished_jobs()) == [JobResult(job_id=10, success=False)]

        # Step 5: Request C is admitted, probes -> HIT, A finishes, C fetches cleanly.
        ctx_c = _req_context(params, req_id="req-C")
        mgr.on_new_request(ctx_c)
        assert mgr.lookup([key], ctx_c)[0] is LookupResult.RETRY
        mgr.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        conn.enqueue(
            {
                TYPE_KEY: LookupRespMsg.TYPE,
                LookupRespMsg.KV_REQUEST_ID: "shared",
                LookupRespMsg.KEYS: [b"k1"],
                LookupRespMsg.HITS: [True],
            }
        )
        list(mgr.get_finished_jobs())
        assert mgr.lookup([key], ctx_c)[0] is LookupResult.HIT

        # A finishing must not wipe C's probes on peer P's session.
        mgr.on_request_finished(ctx_a)
        assert mgr.lookup([key], ctx_c)[0] is LookupResult.HIT

        sent_before = len(conn._sent)
        job_c = _job_metadata(job_id=20, keys=[key], kv_params=params, req_id="req-C")
        mgr.submit_load(job_c)
        fetches = [m for m in conn._sent[sent_before:] if m[TYPE_KEY] == FetchMsg.TYPE]
        assert len(fetches) == 1
        assert fetches[0][FetchMsg.KEYS] == [key]

    def test_failed_request_on_one_peer_does_not_affect_same_kv_id_on_other_peer(
        self, monkeypatch
    ):
        """Admission failure on peer P1 must not poison another request using
        the same kv_request_id on peer P2, and P2 finishing must not revive P1."""
        mgr = _make_manager()
        _attach_fake_transports(mgr)
        s2, _ = self._ready_session(mgr, "peer-2:8000")
        mgr._sessions["peer-2:8000"] = s2
        monkeypatch.setattr(
            mgr, "_get_or_create_session", lambda pid: mgr._sessions.get(pid)
        )

        params_p1 = _remote_kv_source_kv_params(
            remote_host="peer-1", remote_port=8000, kv_request_id="shared"
        )
        params_p2 = _remote_kv_source_kv_params(
            remote_host="peer-2", remote_port=8000, kv_request_id="shared"
        )
        key = OffloadKey(b"k1")

        ctx_1 = _req_context(params_p1, req_id="req-1")
        ctx_2 = _req_context(params_p2, req_id="req-2")
        mgr.on_new_request(ctx_1)  # peer-1 unavailable -> admission failure
        mgr.on_new_request(ctx_2)  # peer-2 healthy

        assert mgr.lookup([key], ctx_1)[0] is LookupResult.MISS
        assert mgr.lookup([key], ctx_2)[0] is LookupResult.RETRY

        # peer-1 recovers and ctx_2 finishes; ctx_1 must remain permanently failed.
        s1, _ = self._ready_session(mgr, "peer-1:8000")
        mgr._sessions["peer-1:8000"] = s1
        mgr.on_request_finished(ctx_2)
        assert mgr.lookup([key], ctx_1)[0] is LookupResult.MISS
        assert "shared" not in s1._client._requests

    def test_reaped_session_request_does_not_revive_on_replacement_session(
        self, monkeypatch
    ):
        """After a request's session dies and is reaped, a later request
        finishing the same kv_request_id on a replacement session must not
        revive the stale request or let it cancel a third request."""
        mgr = _make_manager()
        _attach_fake_transports(mgr)
        peer = "10.0.0.1:8000"
        params = _remote_kv_source_kv_params(
            remote_host="10.0.0.1", remote_port=8000, kv_request_id="shared"
        )
        key = OffloadKey(b"k1")

        s1, conn1 = self._ready_session(mgr, peer)
        mgr._sessions[peer] = s1
        monkeypatch.setattr(
            mgr, "_get_or_create_session", lambda pid: mgr._sessions.get(pid)
        )
        ctx_a = _req_context(params, req_id="req-A")
        mgr.on_new_request(ctx_a)
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.RETRY

        # Session 1 dies and is reaped.
        conn1.mark_dead()
        list(mgr.get_finished_jobs())
        assert peer not in mgr._sessions

        # Replacement session comes up; Request B opens and finishes.
        s2, _ = self._ready_session(mgr, peer)
        mgr._sessions[peer] = s2
        ctx_b = _req_context(params, req_id="req-B")
        mgr.on_new_request(ctx_b)
        assert mgr.lookup([key], ctx_b)[0] is LookupResult.RETRY
        mgr.on_request_finished(ctx_b)

        # Stale Request A must stay MISS and not touch replacement session s2.
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.MISS
        job_a = _job_metadata(job_id=11, keys=[key], kv_params=params, req_id="req-A")
        mgr.submit_load(job_a)
        assert list(mgr.get_finished_jobs()) == [JobResult(job_id=11, success=False)]

        # Request C probes s2; A finishing must not wipe C's probes on s2.
        ctx_c = _req_context(params, req_id="req-C")
        mgr.on_new_request(ctx_c)
        assert mgr.lookup([key], ctx_c)[0] is LookupResult.RETRY
        mgr.on_request_finished(ctx_a)
        assert "shared" in s2._client._requests

    def test_shared_kv_request_id_double_fetch_fails_gracefully_through_manager(
        self, caplog
    ):
        """Even if two fetches collide on shared ClientRole state for the same
        kv_request_id, the second load fails via JobResult(success=False)
        instead of crashing EngineCore with AssertionError."""
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import LookupRespMsg

        mgr = _make_manager()
        _attach_fake_transports(mgr)
        peer = "10.0.0.1:8000"
        session, conn = self._ready_session(mgr, peer)
        mgr._sessions[peer] = session
        params = _remote_kv_source_kv_params(
            remote_host="10.0.0.1", remote_port=8000, kv_request_id="shared"
        )
        key = OffloadKey(b"k1")

        ctx_a = _req_context(params, req_id="req-A")
        ctx_b = _req_context(params, req_id="req-B")
        mgr.on_new_request(ctx_a)
        mgr.on_new_request(ctx_b)
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.RETRY
        mgr.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        conn.enqueue(
            {
                TYPE_KEY: LookupRespMsg.TYPE,
                LookupRespMsg.KV_REQUEST_ID: "shared",
                LookupRespMsg.KEYS: [b"k1"],
                LookupRespMsg.HITS: [True],
            }
        )
        list(mgr.get_finished_jobs())
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.HIT
        assert mgr.lookup([key], ctx_b)[0] is LookupResult.HIT

        mgr.submit_load(
            _job_metadata(job_id=1, keys=[key], kv_params=params, req_id="req-A")
        )
        with caplog.at_level(logging.ERROR):
            mgr.submit_load(
                _job_metadata(
                    job_id=2,
                    keys=[key],
                    chunk_ids=[1],
                    kv_params=params,
                    req_id="req-B",
                )
            )

        assert "no active probes" in caplog.text
        assert mgr.has_pending_work()
        assert list(mgr.get_finished_jobs()) == [JobResult(job_id=2, success=False)]

    def _shared_kv_id_double_fetch(self, caplog):
        """Drive two live requests sharing (session, kv_request_id='shared')
        through double fetch, stopping after B's job 2 fails while A's job 1
        remains in flight."""
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
            FetchMsg,
            LookupRespMsg,
        )

        mgr = _make_manager()
        _attach_fake_transports(mgr)
        peer = "10.0.0.1:8000"
        session, conn = self._ready_session(mgr, peer)
        mgr._sessions[peer] = session
        params = _remote_kv_source_kv_params(
            remote_host="10.0.0.1", remote_port=8000, kv_request_id="shared"
        )
        key = OffloadKey(b"k1")

        ctx_a = _req_context(params, req_id="req-A")
        ctx_b = _req_context(params, req_id="req-B")
        mgr.on_new_request(ctx_a)
        mgr.on_new_request(ctx_b)
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.RETRY
        mgr.on_schedule_end(
            ScheduleEndContext(
                new_req_ids=[], preempted_req_ids=[], live_plan_req_ids=()
            )
        )
        conn.enqueue(
            {
                TYPE_KEY: LookupRespMsg.TYPE,
                LookupRespMsg.KV_REQUEST_ID: "shared",
                LookupRespMsg.KEYS: [b"k1"],
                LookupRespMsg.HITS: [True],
            }
        )
        list(mgr.get_finished_jobs())
        assert mgr.lookup([key], ctx_a)[0] is LookupResult.HIT
        assert mgr.lookup([key], ctx_b)[0] is LookupResult.HIT

        mgr.submit_load(
            _job_metadata(job_id=1, keys=[key], kv_params=params, req_id="req-A")
        )
        with caplog.at_level(logging.ERROR):
            mgr.submit_load(
                _job_metadata(
                    job_id=2,
                    keys=[key],
                    chunk_ids=[1],
                    kv_params=params,
                    req_id="req-B",
                )
            )
        assert "no active probes" in caplog.text
        assert list(mgr.get_finished_jobs()) == [JobResult(job_id=2, success=False)]

        assert any(
            m[TYPE_KEY] == FetchMsg.TYPE
            and m[FetchMsg.KV_REQUEST_ID] == "shared"
            and m[FetchMsg.ROUND_SEQ] == 0
            and m[FetchMsg.KEYS]
            for m in conn._sent
        )
        load_a = session._client._requests["shared"].loads[0]
        assert load_a.job_id == 1
        assert load_a.aborted_at is None
        return mgr, session, conn, ctx_a, ctx_b, load_a

    def test_failed_duplicate_fetch_does_not_poison_original_request(self, caplog):
        """Failing req-B's job 2 must only mark req-B failed, never req-A."""
        mgr, *_ = self._shared_kv_id_double_fetch(caplog)
        assert "req-B" in mgr._failed_req_ids
        assert "req-A" not in mgr._failed_req_ids

    def test_finishing_failed_duplicate_request_does_not_abort_original_load(
        self, caplog
    ):
        """Finishing req-B while req-A still owns an active load on the same
        (session, kv_request_id) must not emit AbortFetch for req-A."""
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import AbortFetchMsg

        mgr, _, conn, _, ctx_b, load_a = self._shared_kv_id_double_fetch(caplog)
        sent_before = len(conn._sent)
        mgr.on_request_finished(ctx_b)
        aborts = [
            m
            for m in conn._sent[sent_before:]
            if m[TYPE_KEY] == AbortFetchMsg.TYPE
            and m[AbortFetchMsg.KV_REQUEST_ID] == "shared"
            and m[AbortFetchMsg.ROUND_SEQ] == 0
        ]
        assert aborts == []
        assert load_a.aborted_at is None

    def test_original_load_completes_after_failed_duplicate_request_finishes(
        self, caplog
    ):
        """After req-B finishes, req-A's in-flight job 1 must still complete
        with success=True when TransferDone arrives, and req-A finishing later
        must clean up session state."""
        from vllm.v1.kv_offload.tiering.p2p.session.protocol import (
            AbortAckMsg,
            AbortFetchMsg,
            TransferDoneMsg,
        )

        mgr, session, conn, ctx_a, ctx_b, _ = self._shared_kv_id_double_fetch(caplog)
        mgr.on_request_finished(ctx_b)
        results = list(mgr.get_finished_jobs())
        _fill_chunks(mgr._primary_kv_view, mgr._block_size_bytes, [0], b"R")
        conn.enqueue(
            {
                TYPE_KEY: TransferDoneMsg.TYPE,
                TransferDoneMsg.KV_REQUEST_ID: "shared",
                TransferDoneMsg.SUCCESS: True,
                TransferDoneMsg.ROUND_SEQ: 0,
            }
        )
        if any(m[TYPE_KEY] == AbortFetchMsg.TYPE for m in conn._sent):
            conn.enqueue(
                {
                    TYPE_KEY: AbortAckMsg.TYPE,
                    AbortAckMsg.KV_REQUEST_ID: "shared",
                    AbortAckMsg.ROUND_SEQ: 0,
                }
            )
        for _ in range(3):
            results.extend(mgr.get_finished_jobs())
        job1 = [(r.job_id, r.success) for r in results if r.job_id == 1]
        assert job1 == [(1, True)]

        # When the original request finally finishes, session state is pruned.
        mgr.on_request_finished(ctx_a)
        assert "shared" not in session._client._requests
