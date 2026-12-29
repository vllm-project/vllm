# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
import tempfile
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest
import zmq

from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import CircuitBreaker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (  # noqa: E501
    LOCAL_CACHED_HASH,
    BlobBlockHashes,
    ChunkedTokenDatabase,
    MooncakeLookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import PoolKey
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (  # noqa: E501
    LOOKUP_MSG,
    LOOKUP_SUFFIX_MSG,
    encode_lookup_response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.selective_lease import (  # noqa: E501
    SelectiveLookupLease,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (  # noqa: E501
    MooncakeStoreService,
)

pytestmark = pytest.mark.cpu_test

LOOKUP_TIMEOUT_S = 0.5


@pytest.fixture
def lookup_service(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Iterator[tuple[worker.LookupKeyClient, zmq.Socket]]:
    monkeypatch.setattr(worker, "LOOKUP_BREAKER_COOLDOWN_S", 0.5)
    monkeypatch.setattr(
        worker, "LOOKUP_BREAKER_FAILURE_THRESHOLD", getattr(request, "param", 1)
    )
    # Keep Unix socket paths below the platform limit.
    with tempfile.TemporaryDirectory(prefix="mc-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        config = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "lookup_prefetch_limit": 1,
                    "lookup_timeout_s": LOOKUP_TIMEOUT_S,
                },
            ),
        )
        context = zmq.Context()
        peer = context.socket(zmq.REP)
        peer.setsockopt(zmq.RCVTIMEO, 2000)
        peer.bind(worker.get_zmq_rpc_path_lookup(config))
        client = worker.LookupKeyClient(config)
        try:
            yield client, peer
        finally:
            client.executor.shutdown(wait=True, cancel_futures=True)
            client.close()
            client.ctx.term()
            peer.close(linger=0)
            context.term()


def _resolve_lookup(
    client: worker.LookupKeyClient, req_id: str, mode: str
) -> MooncakeLookupResult:
    if mode == "prefetch":
        assert client.prefetch(req_id, 128, [])
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.lookup(req_id, 128, [], non_block=mode != "blocking")
        if result is not None:
            return result
        threading.Event().wait(0.001)
    raise AssertionError("lookup remained pending")


@pytest.mark.parametrize("mode", ["blocking", "async", "prefetch"])
def test_slow_lookup_returns_miss_and_recovers_without_stale_reply(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket], mode: str
) -> None:
    client, peer = lookup_service
    release_reply = threading.Event()
    errors: list[Exception] = []

    def serve() -> None:
        try:
            peer.recv_multipart()
            assert release_reply.wait(10)
            peer.send(encode_lookup_response(MooncakeLookupResult(32)))
            peer.recv_multipart()
            peer.send(encode_lookup_response(MooncakeLookupResult(16)))
        except Exception as exc:
            errors.append(exc)

    server = threading.Thread(target=serve)
    server.start()
    with ThreadPoolExecutor(max_workers=1) as requests:
        try:
            # The outer timeout also makes this test fail promptly on the base.
            result = requests.submit(_resolve_lookup, client, "slow", mode).result(5)
            assert result.hit_length == 0
            assert client.circuit_breaker.is_open
            result = client.lookup("skip", 128, [])
            assert result is not None
            assert result.hit_length == 0

            # Recovery must ignore the abandoned request's 32-token reply.
            release_reply.set()
            deadline = time.monotonic() + 5
            while client.circuit_breaker.is_open:
                assert time.monotonic() < deadline
                threading.Event().wait(0.001)
            result = client.lookup("recovered", 128, [])
            assert result is not None
            assert result.hit_length == 16
            assert not client.circuit_breaker.is_open
        finally:
            release_reply.set()
            server.join(10)
    assert not server.is_alive()
    assert not errors


@pytest.mark.parametrize("mode", ["blocking", "async", "prefetch"])
def test_lookup_expiring_in_queue_returns_miss_without_failure(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket], mode: str
) -> None:
    client, _ = lookup_service
    release_executor = threading.Event()
    client.executor.submit(release_executor.wait)
    with ThreadPoolExecutor(max_workers=1) as requests:
        try:
            result = requests.submit(_resolve_lookup, client, "queued", mode).result(5)
            assert result.hit_length == 0
            # The lookup never reached the store, so the breaker stays closed.
            assert not client.circuit_breaker.is_open
        finally:
            client.discard("queued")
            release_executor.set()


def test_circuit_breaker_reopens_after_failed_retry(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    breaker = CircuitBreaker("Test", 30, failure_threshold=3, probe_window_s=5)
    assert not breaker.is_open
    for _ in range(2):
        breaker.record_failure()
        assert not breaker.is_open
    breaker.record_success()
    for _ in range(2):
        breaker.record_failure()
        assert not breaker.is_open
    breaker.record_failure()
    assert breaker.is_open
    assert "3 consecutive failures; skipping requests for 30 seconds" in caplog.text
    clock[0] = 130
    assert not breaker.is_open
    # After the cooldown a single probe is admitted; others keep skipping.
    assert breaker.allow()
    assert breaker.is_open
    assert not breaker.allow()
    breaker.record_failure()
    clock[0] = 159
    assert breaker.is_open
    clock[0] = 160
    assert breaker.allow()
    # A probe that never reports back frees the slot after the probe window.
    clock[0] = 164
    assert not breaker.allow()
    clock[0] = 165
    assert breaker.allow()
    breaker.record_success()
    assert not breaker.is_open
    assert breaker.allow()
    assert breaker.allow()


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
def test_failed_lookup_counts_once_toward_threshold(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    # The bound peer sends no replies; each request times out once.
    for index in range(3):
        result = client.lookup(f"failed-{index}", 128, [])
        assert result is not None
        assert result.hit_length == 0
        assert client.circuit_breaker.is_open == (index == 2)


@pytest.mark.parametrize("lookup_service", [2], indirect=True)
def test_lookup_started_after_deadline_does_not_update_breaker(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    client.circuit_breaker.record_failure()
    release_executor = threading.Event()
    client.executor.submit(release_executor.wait)
    try:
        assert client.lookup("queued", 128, [], non_block=True) is None
        # Skip polling past the deadline so the lookup starts late, not cancelled.
        threading.Event().wait(LOOKUP_TIMEOUT_S + 0.1)
    finally:
        release_executor.set()
    client.executor.submit(lambda: None).result(timeout=5)
    result = client.lookup("queued", 128, [], non_block=True)
    assert result is not None
    assert result.hit_length == 0
    assert not client.circuit_breaker.is_open
    # Neither a failure nor a success: the earlier failure still counts.
    result = client.lookup("failed", 128, [])
    assert result is not None
    assert result.hit_length == 0
    assert client.circuit_breaker.is_open


@pytest.mark.parametrize("lookup_service", [3], indirect=True)
def test_cached_hit_does_not_reset_newer_failures(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, peer = lookup_service

    def serve() -> None:
        peer.recv_multipart()
        peer.send(encode_lookup_response(MooncakeLookupResult(16)))

    server = threading.Thread(target=serve)
    server.start()
    try:
        assert _resolve_lookup(client, "cached", "async").hit_length == 16
        for index in range(3):
            result = client.lookup(f"failed-{index}", 128, [])
            assert result is not None
            assert result.hit_length == 0
            assert client.circuit_breaker.is_open == (index == 2)
            if index < 2:
                result = client.lookup("cached", 128, [], non_block=True)
                assert result is not None
                assert result.hit_length == 16
    finally:
        server.join(10)
    assert not server.is_alive()


def test_suffix_lookup_wire_sends_only_suffix_hashes(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    """Suffix lookup must send LOOKUP_SUFFIX_MSG with only the uncached tail."""
    client, peer = lookup_service
    hashes = [i.to_bytes(4, "big") for i in range(10)]
    received: list[list[bytes]] = []

    def serve() -> None:
        frames = peer.recv_multipart()
        received.append(frames)
        peer.send(encode_lookup_response(MooncakeLookupResult(144)))

    server = threading.Thread(target=serve)
    server.start()
    try:
        res = client.lookup(
            "suffix-req",
            161,
            hashes,
            skip_tokens=112,
            skip_hashes=7,
        )
        assert res is not None and res.hit_length == 144
    finally:
        server.join(10)

    assert len(received) == 1
    frames = received[0]
    assert len(frames) == 5
    assert frames[0] == LOOKUP_SUFFIX_MSG
    assert int.from_bytes(frames[1], "big") == 161
    assert int.from_bytes(frames[2], "big") == 4
    # Only the 3 suffix hashes (indices 7, 8, 9) are sent over ZMQ.
    assert frames[3] == b"".join(hashes[7:])
    assert int.from_bytes(frames[4], "big") == 112


def test_suffix_lookup_reuses_matching_prefetch_and_rescues_l1_hole(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    """Reuse a prefetch that already hit past skip_tokens; re-query on miss."""
    client, peer = lookup_service
    hashes = [i.to_bytes(4, "big") for i in range(8)]
    seen_tags: list[bytes] = []

    def serve() -> None:
        # Req 1: prefetch returns hit=96 (> skip_tokens=64) -> reused, 1 RPC.
        f1 = peer.recv_multipart()
        seen_tags.append(f1[0])
        peer.send(encode_lookup_response(MooncakeLookupResult(96)))
        # Req 2: prefetch returns 0 (L1 hole) -> suffix fallback rescues 96.
        f2 = peer.recv_multipart()
        seen_tags.append(f2[0])
        peer.send(encode_lookup_response(MooncakeLookupResult(0)))
        f3 = peer.recv_multipart()
        seen_tags.append(f3[0])
        peer.send(encode_lookup_response(MooncakeLookupResult(96)))

    server = threading.Thread(target=serve)
    server.start()
    try:
        assert client.prefetch("hit-req", 129, hashes)
        res1 = client.lookup("hit-req", 129, hashes, skip_tokens=64, skip_hashes=4)
        assert res1 is not None and res1.hit_length == 96

        assert client.prefetch("hole-req", 129, hashes)
        res2 = client.lookup("hole-req", 129, hashes, skip_tokens=64, skip_hashes=4)
        assert res2 is not None and res2.hit_length == 96
    finally:
        server.join(10)

    assert seen_tags == [LOOKUP_MSG, LOOKUP_MSG, LOOKUP_SUFFIX_MSG]


def test_blob_block_hashes_skip_hashes_returns_local_sentinel() -> None:
    suffix = [b"h3", b"h4"]
    view = BlobBlockHashes(memoryview(b"".join(suffix)), hash_len=2, skip_hashes=3)
    assert len(view) == 5
    assert view[0] is LOCAL_CACHED_HASH
    assert view[2] is LOCAL_CACHED_HASH
    assert bytes(view[3]) == b"h3"
    assert bytes(view[4]) == b"h4"
    assert bytes(view[-1]) == b"h4"


def test_suffix_lookup_hybrid_swa_mamba_and_selective_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Suffix lookup handles SWA crossing skip_tokens, Mamba tail, and lease."""
    from types import SimpleNamespace

    import torch

    from vllm.v1.core.kv_cache_utils import BlockHash
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        MambaManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        MambaSpec,
        ManagerConfig,
    )

    bs = 16
    groups = [
        KVCacheGroup(
            kv_cache_specs={
                "fa": AttentionSpec(
                    block_size=bs, num_kv_heads=4, head_size=32, dtype=torch.bfloat16
                ),
            },
            manager_config=ManagerConfig(
                FullAttentionManager, FullAttentionManager.Params()
            ),
            block_size=bs,
        ),
        KVCacheGroup(
            kv_cache_specs={
                "swa": AttentionSpec(
                    block_size=bs, num_kv_heads=4, head_size=32, dtype=torch.bfloat16
                ),
            },
            manager_config=ManagerConfig(
                SlidingWindowManager,
                SlidingWindowManager.Params(sliding_window=64),
            ),
            block_size=bs,
        ),
        KVCacheGroup(
            kv_cache_specs={
                "mamba": MambaSpec(
                    block_size=bs, shapes=((4, 32),), dtypes=(torch.bfloat16,)
                ),
            },
            manager_config=ManagerConfig(
                MambaManager, MambaManager.Params(enable_prefix_caching=True)
            ),
            block_size=bs,
        ),
    ]
    hashes = [BlockHash(f"blk{i:05d}".encode()) for i in range(8)]
    # Local HBM covers blocks 0..3 (skip_tokens=64). Store lacks blocks 0..3
    # (L1 hole!) and only holds suffix blocks 4, 5 for FA & SWA plus Mamba
    # checkpoint at block 5 -> hit_length = 96, SWA window [32, 96) crosses 64.
    probed: list[list[str]] = []
    leased: list[list[str]] = []
    present: set[str] = {
        PoolKey.build_key_string("g0_r0", hashes[4].hex()),
        PoolKey.build_key_string("g0_r0", hashes[5].hex()),
        PoolKey.build_key_string("g1_r0", hashes[4].hex()),
        PoolKey.build_key_string("g1_r0", hashes[5].hex()),
        PoolKey.build_key_string("g2_r0", hashes[5].hex()),
    }

    class _FakeStore:
        def batch_probe_key(self, keys: list[str]) -> list[int]:
            probed.append(list(keys))
            return [1 if k in present else 0 for k in keys]

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            leased.append(list(keys))
            return [1 if k in present else 0 for k in keys]

    store = _FakeStore()
    w = object.__new__(worker.MooncakeStoreWorker)
    w._capacity_only = False
    w.store = store
    w.store_service = MooncakeStoreService(store)
    w.hash_block_size = bs
    w._kv_cache_groups = groups
    w.coord = worker.MooncakeStoreCoordinator(
        groups, scheduler_block_size=bs, hash_block_size=bs
    )
    w.token_dbs = [
        ChunkedTokenDatabase(
            metadata=None,  # type: ignore[arg-type]
            chunk_size=bs,
            store_layout=SimpleNamespace(block_size=bs, hash_block_size=bs),  # type: ignore[arg-type]
        )
        for _ in groups
    ]
    w._lookup_key_prefixes = [[f"g{i}_r0"] for i in range(len(groups))]
    w._record_kv_connector_operation = lambda *a, **kw: None
    w.kv_send_thread = None
    w._selective_lease = SelectiveLookupLease(
        store, w.token_dbs, groups, w._lookup_key_prefixes, lambda *a, **kw: None
    )

    with tempfile.TemporaryDirectory(prefix="mc-suf-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        cfg = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"lookup_timeout_s": 5.0},
            ),
        )
        srv = worker.LookupKeyServer(w, cfg)
        cli = worker.LookupKeyClient(cfg)
        try:
            res = cli.lookup("hyb", 129, hashes, skip_tokens=64, skip_hashes=4)
            assert res is not None and res.hit_length == 96
        finally:
            srv.running = False
            with contextlib.suppress(Exception):
                cli.executor.submit(
                    cli._request, (b"__stop__",), time.monotonic() + 2.0
                ).result(timeout=2.5)
            srv.thread.join(timeout=2.0)
            cli.executor.shutdown(wait=True, cancel_futures=True)
            cli.close()
            cli.ctx.term()
            srv.close()
            srv.ctx.term()

    # None of blocks 0..3 were probed or leased for any group (FA, SWA, Mamba).
    local_hexes = {h.hex() for h in hashes[:4]}
    assert probed and all(k.rsplit("@", 1)[-1] not in local_hexes for k in probed[0])
    assert len(leased) == 1
    assert set(leased[0]) == present


def test_suffix_lookup_rejects_mismatched_skip_args(
    lookup_service: tuple[worker.LookupKeyClient, zmq.Socket],
) -> None:
    client, _ = lookup_service
    hashes = [b"h0", b"h1"]
    with pytest.raises(ValueError, match="skip_tokens and skip_hashes"):
        client.lookup("bad-1", 33, hashes, skip_tokens=16)
    with pytest.raises(ValueError, match="skip_tokens and skip_hashes"):
        client.lookup("bad-2", 33, hashes, skip_hashes=1)
