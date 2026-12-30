# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import tempfile
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.test_mooncake_store_worker import (
    _install_fake_mooncake,
    _make_bare_worker,
    _make_kv_cache_config,
    _make_vllm_config,
    _patch_worker_runtime,
    _rebuild_token_dbs,
    _write_mooncake_config,
)
from vllm.config import DeviceConfig, KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    scheduler as mooncake_store_scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import PoolKey
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = pytest.mark.cpu_test


def _make_hybrid_worker(
    *,
    block_size: int = 16,
    sliding_window: int = 32,
    fast_hybrid_lookup: bool = True,
) -> mooncake_store_worker.MooncakeStoreWorker:
    w = _make_bare_worker(block_size=block_size)
    full = AttentionSpec(
        block_size=block_size, num_kv_heads=8, head_size=64, dtype=None
    )
    swa = sliding_window_layer(
        block_size=block_size,
        num_kv_heads=8,
        head_size=64,
        dtype=None,
        sliding_window=sliding_window,
    )
    w._kv_cache_groups = [
        make_kv_cache_group(["full"], full),
        make_kv_cache_group(["swa"], swa),
    ]
    w.coord = mooncake_store_worker.MooncakeStoreCoordinator(
        w._kv_cache_groups,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    _rebuild_token_dbs(w)
    w._fast_hybrid_lookup_enabled = fast_hybrid_lookup
    return w


def _key(w: mooncake_store_worker.MooncakeStoreWorker, g_idx: int, h: bytes) -> str:
    return PoolKey.build_key_string(w._lookup_key_prefixes[g_idx][0], h.hex())


def test_fast_hybrid_lookup_miss_short_circuits_in_one_key() -> None:
    w = _make_hybrid_worker(fast_hybrid_lookup=True)
    hashes = [f"b{i:02d}".encode() for i in range(10)]
    calls: list[list[str]] = []

    def _exists(keys: list[str]) -> list[int]:
        calls.append(list(keys))
        return [0] * len(keys)

    w.store.batch_is_exist.side_effect = _exists
    # Local HBM already has 4 blocks (64 tokens); Stage 1 probes ONLY block 4.
    res = w.lookup(161, hashes, min_hit_tokens=64)
    assert res is not None
    assert res.hit_length == 0
    assert calls == [[_key(w, 0, hashes[4])]]


def test_fast_hybrid_lookup_hit_scans_fa_and_swa_tail_only() -> None:
    w = _make_hybrid_worker(block_size=16, sliding_window=32, fast_hybrid_lookup=True)
    hashes = [f"b{i:02d}".encode() for i in range(10)]
    # Store has FA blocks 0..7 (128 tokens) and SWA tail blocks 6..7 only.
    present = {
        *(_key(w, 0, hashes[i]) for i in range(8)),
        _key(w, 1, hashes[6]),
        _key(w, 1, hashes[7]),
    }
    calls: list[list[str]] = []

    def _exists(keys: list[str]) -> list[int]:
        calls.append(list(keys))
        return [1 if k in present else 0 for k in keys]

    w.store.batch_is_exist.side_effect = _exists
    res = w.lookup(161, hashes, min_hit_tokens=64)
    assert res is not None
    assert res.hit_length == 128
    # 3 compact RPCs: 1-key probe (b4), remaining FA (b5..b9), SWA tail (b6..b7).
    assert len(calls) == 3
    assert calls[0] == [_key(w, 0, hashes[4])]
    assert calls[1] == [_key(w, 0, hashes[i]) for i in range(5, 10)]
    # Pre-window SWA blocks (b0..b5) were never probed.
    assert calls[2] == [_key(w, 1, hashes[6]), _key(w, 1, hashes[7])]


def test_fast_hybrid_lookup_falls_back_to_earlier_swa_tail() -> None:
    w = _make_hybrid_worker(block_size=16, sliding_window=32, fast_hybrid_lookup=True)
    hashes = [f"b{i:02d}".encode() for i in range(10)]
    # FA has blocks 0..7 (128 tokens), but SWA tail at 128 (b7) was evicted;
    # earlier turn boundary at 96 (b4..b5) is still present.
    present = {
        *(_key(w, 0, hashes[i]) for i in range(8)),
        _key(w, 1, hashes[4]),
        _key(w, 1, hashes[5]),
    }
    calls: list[list[str]] = []

    def _exists(keys: list[str]) -> list[int]:
        calls.append(list(keys))
        return [1 if k in present else 0 for k in keys]

    w.store.batch_is_exist.side_effect = _exists
    res = w.lookup(161, hashes, min_hit_tokens=64)
    assert res is not None
    assert res.hit_length == 96
    # 4th RPC is the rare fallback covering SWA blocks down to min_candidate_len.
    assert len(calls) == 4
    assert _key(w, 1, hashes[4]) in calls[3]
    assert _key(w, 1, hashes[5]) in calls[3]


def test_fast_hybrid_lookup_error_returns_none_and_default_off_uses_generic() -> None:
    w_fast = _make_hybrid_worker(fast_hybrid_lookup=True)
    hashes = [f"b{i:02d}".encode() for i in range(6)]
    w_fast.store.batch_is_exist.return_value = [-1]
    assert w_fast.lookup(97, hashes) is None

    # Disabled by default: single generic batch_is_exist covering all groups.
    w_default = _make_hybrid_worker(fast_hybrid_lookup=False)
    calls: list[list[str]] = []

    def _exists(keys: list[str]) -> list[int]:
        calls.append(list(keys))
        return [0] * len(keys)

    w_default.store.batch_is_exist.side_effect = _exists
    res = w_default.lookup(97, hashes)
    assert res is not None
    assert res.hit_length == 0
    assert len(calls) == 1
    assert len(calls[0]) == 12  # 6 FA + 6 SWA blocks in one generic batch


def test_lookup_one_namespace_opt_in_and_dcp_pcp_guard() -> None:
    w = _make_bare_worker(block_size=16)
    w.tp_size = 8
    w.num_kv_head = 8
    w.dcp_size = 1
    w.pcp_size = 1

    # Default OFF: expands across all 8 TP shards.
    w._lookup_one_namespace = False
    _rebuild_token_dbs(w)
    assert len(w._lookup_key_prefixes[0]) == 8

    # Opt-in ON with dcp=1, pcp=1: collapses to 1 canonical namespace.
    w._lookup_one_namespace = True
    _rebuild_token_dbs(w)
    assert len(w._lookup_key_prefixes[0]) == 1

    # Guarded when dcp_size > 1: keeps full DCP namespace expansion.
    w.dcp_size = 2
    _rebuild_token_dbs(w)
    assert len(w._lookup_key_prefixes[0]) == 8


def test_local_preferred_segment_opt_in_and_explicit_precedence(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg_path = _write_mooncake_config(
        tmp_path,
        {
            "metadata_server": "http://metadata/endpoint",
            "protocol": "tcp",
            "device_name": "",
            "master_server_address": "10.0.0.7:50051",
            "global_segment_size": 1024 * 1024,
        },
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", cfg_path)

    # Opt-in local_preferred_segment resolves to store.get_hostname() without
    # emitting the embedded-mode idle-segment warning.
    store = MagicMock()
    store.setup.return_value = 0
    store.get_hostname.return_value = "10.0.0.1:15000"
    _install_fake_mooncake(monkeypatch, store)
    _patch_worker_runtime(monkeypatch)
    with caplog.at_level("WARNING"):
        w = mooncake_store_worker.MooncakeStoreWorker(
            _make_vllm_config(extra_config={"local_preferred_segment": True}),
            _make_kv_cache_config(),
        )
    assert w.preferred_segment == "10.0.0.1:15000"
    assert w.store_replicate_config.preferred_segment == "10.0.0.1:15000"
    assert "rank-contributed segments will be idle" not in caplog.text

    # Explicit preferred_segment takes precedence over local_preferred_segment.
    w_explicit = mooncake_store_worker.MooncakeStoreWorker(
        _make_vllm_config(
            extra_config={
                "local_preferred_segment": True,
                "preferred_segment": "10.0.0.9:50053",
            }
        ),
        _make_kv_cache_config(),
    )
    assert w_explicit.preferred_segment == "10.0.0.9:50053"
    assert w_explicit.store_replicate_config.preferred_segment == "10.0.0.9:50053"


def test_scheduler_lookup_from_local_hit_and_zmq_wire_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Scheduler-side: skip prefetch, skip full local hit, pass min_hit_tokens.
    sched = object.__new__(mooncake_store_scheduler.MooncakeStoreScheduler)
    sched.enable_lookup = True
    sched.lookup_async = True
    sched.load_async = True
    sched.lookup_from_local_hit = True
    sched.enable_partial_hash_hits = False
    sched._block_size = 16
    sched._hash_block_size = 16
    sched._load_failed_req_ids = set()
    sched.load_specs = {}
    sched.client = MagicMock()
    sched.client.lookup.return_value = MooncakeLookupResult(96)

    req = SimpleNamespace(
        request_id="req-1",
        num_tokens=100,
        block_hashes=[b"0" * 8] * 6,
        skip_reading_external_kv=False,
    )
    # Blind prefetch skipped when lookup_from_local_hit=True.
    sched.start_lookup_prefetch(req)
    sched.client.prefetch.assert_not_called()

    # Full local hit (max_usable = ((100 - 1) // 16) * 16 = 96): zero RPCs.
    assert sched.get_num_new_matched_tokens(req, 96) == (0, False)
    sched.client.lookup.assert_not_called()

    # Partial local hit (32 < 96): passes min_hit_tokens=32.
    assert sched.get_num_new_matched_tokens(req, 32) == (64, True)
    sched.client.lookup.assert_called_once_with(
        "req-1", 100, req.block_hashes, non_block=True, min_hit_tokens=32
    )

    # 2. ZMQ LookupKeyClient <-> LookupKeyServer roundtrip with 4 and 5 frames.
    with tempfile.TemporaryDirectory(prefix="mc-fast-", dir="/tmp") as rpc_dir:
        monkeypatch.setenv("VLLM_RPC_BASE_PATH", rpc_dir)
        cfg = VllmConfig(
            device_config=DeviceConfig("cpu"),
            kv_transfer_config=KVTransferConfig(
                kv_connector="MooncakeStoreConnector",
                kv_role="kv_both",
                kv_connector_extra_config={"lookup_timeout_s": 2.0},
            ),
        )
        received: list[tuple[int, int, int]] = []
        fake_worker = MagicMock()

        def _fake_lookup(num_tokens, block_hashes, min_hit_tokens=0):
            received.append((num_tokens, len(block_hashes), min_hit_tokens))
            return MooncakeLookupResult(max(min_hit_tokens, 64))

        fake_worker.lookup.side_effect = _fake_lookup
        server = mooncake_store_worker.LookupKeyServer(fake_worker, cfg)
        client = mooncake_store_worker.LookupKeyClient(cfg)
        try:
            r0 = client.lookup("r0", 128, [b"a" * 8] * 8, min_hit_tokens=0)
            r1 = client.lookup("r1", 128, [b"a" * 8] * 8, min_hit_tokens=64)
            assert r0 is not None and r0.hit_length == 64
            assert r1 is not None and r1.hit_length == 64
            assert received == [(128, 8, 0), (128, 8, 64)]
        finally:
            server.running = False
            client.executor.shutdown(wait=True, cancel_futures=True)
            client.close()
            client.ctx.term()
            server.close()


def test_register_kv_caches_resolves_private_device_pool_id() -> None:
    """Private device pools (e.g. --draft-kv-pool) carry group.pool_id != 0."""
    w = object.__new__(mooncake_store_worker.MooncakeStoreWorker)
    w.store = MagicMock()
    w.store.register_buffer.return_value = 0
    w.store_service = mooncake_store_worker.MooncakeStoreService(w.store)
    w._capacity_only = False
    w._reuse_pd_transfer_engine = False
    w.can_put = False
    w.kv_send_thread = None
    w.kv_recv_threads = []
    w.num_recv_threads = 0
    w._device_regions = {}
    w._released_regions = set()

    main_group = SimpleNamespace(layer_names=["main0"], host_resident=False, pool_id=0)
    draft_group = SimpleNamespace(
        layer_names=["draft0"], host_resident=False, pool_id=1
    )
    host_group = SimpleNamespace(layer_names=["host0"], host_resident=True)
    w._kv_cache_groups = [main_group, draft_group, host_group]

    pool_counts = {0: 10, 1: 4, 2: 6}
    w._kv_cache_config = SimpleNamespace(
        host_pool_id=2,
        pool_num_blocks=lambda pid: pool_counts[pid],
    )
    layouts = [MagicMock(), MagicMock(), MagicMock()]
    w.token_dbs = [SimpleNamespace(store_layout=lay) for lay in layouts]

    w.register_kv_caches(
        {
            "main0": torch.zeros((10, 4), dtype=torch.float16),
            "draft0": torch.zeros((4, 4), dtype=torch.float16),
            "host0": torch.zeros((6, 4), dtype=torch.float16),
        }
    )
    assert layouts[0].register_kv_caches.call_args.args[1] == 10
    assert layouts[1].register_kv_caches.call_args.args[1] == 4
    assert layouts[2].register_kv_caches.call_args.args[1] == 6
