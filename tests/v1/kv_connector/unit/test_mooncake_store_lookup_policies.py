# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mooncake store lookup policies: probing from the local GPU hit (with the
re-probe when it shrinks), representative-key lookups, and arrival-time
lookups on the client."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    make_kv_cache_group,
)
from tests.v1.kv_connector.unit.test_mooncake_store_hma_e2e import (
    _build_worker_with_dict_store,
    _DictStore,
    _full_plus_mamba_worker,
    _minimal_vllm_config,
    _register_block_caches,
    _store_keys,
)
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import (
    _make_bare_scheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    worker as mooncake_store_worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    MooncakeLookupResult,
)
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheTensor

from .utils import create_vllm_config


class _RecordingStore(_DictStore):
    """Dict store that records every existence check."""

    def __init__(self):
        super().__init__()
        self.exist_calls: list[list[str]] = []

    def batch_is_exist(self, keys):
        self.exist_calls.append(list(keys))
        return super().batch_is_exist(keys)


def _hashes(n: int) -> list[BlockHash]:
    return [BlockHash(bytes([i + 1]) * 4) for i in range(n)]


def _two_attention_group_worker(store):
    """Two full-attention KV cache groups: one lookup group, one class."""
    spec = AttentionSpec(block_size=16, num_kv_heads=8, head_size=64, dtype=None)
    cfg = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[
            KVCacheTensor(
                size=8 * spec.page_size_bytes,
                layers=[name],
                layer_stride=8 * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
            for name in ("L0", "L2")
        ],
        kv_cache_groups=[
            make_kv_cache_group(["L0"], spec),
            make_kv_cache_group(["L2"], spec),
        ],
    )
    worker = _build_worker_with_dict_store(_minimal_vllm_config(16), cfg, store)
    _register_block_caches(worker, cfg)
    return worker


def _put(worker, store, g_idx, hashes):
    for h in hashes:
        for key in _store_keys(worker, g_idx, h):
            store._data[key] = b"x"


# ----------------------------------------------------------------------------
# lookup_from_local_hit
# ----------------------------------------------------------------------------


def test_lookup_from_local_hit_skips_units_below_the_local_hit():
    store = _RecordingStore()
    worker = _full_plus_mamba_worker(store, partial_hash_hits=True)
    assert worker.coord.enable_partial_hash_hits
    hs = _hashes(16)  # 64 tokens of 4-token hash units
    for g_idx in range(2):
        _put(worker, store, g_idx, hs)

    full = worker.lookup(65, hs)
    full_keys = len(store.exist_calls[-1])
    store.exist_calls.clear()

    partial = worker.lookup(65, hs, known_prefix_tokens=32)
    probed = store.exist_calls[-1]

    assert partial.hit_length == full.hit_length == 64
    assert partial.known_prefix_tokens == 32
    assert len(probed) < full_keys
    skipped = {h.hex() for h in hs[:8]}
    assert not any(key.rsplit("@", 1)[-1] in skipped for key in probed)


def test_lookup_ignores_the_local_hit_without_partial_hash_hits():
    store = _RecordingStore()
    worker = _full_plus_mamba_worker(store)
    hs = _hashes(4)
    for g_idx in range(2):
        _put(worker, store, g_idx, hs)
    worker.lookup(65, hs)
    full_keys = store.exist_calls[-1]
    store.exist_calls.clear()

    assert worker.lookup(65, hs, known_prefix_tokens=32).hit_length == 64
    assert store.exist_calls[-1] == full_keys


class _ReprobeClient:
    def __init__(self, results):
        self.results = list(results)
        self.calls: list[dict] = []
        self.discarded: list[str] = []

    def lookup(self, req_id, num_tokens, block_hashes, non_block=False, **kwargs):
        self.calls.append({"non_block": non_block, **kwargs})
        return self.results.pop(0)

    def discard(self, req_id):
        self.discarded.append(req_id)


def _request(num_tokens=96, num_prompt_tokens=200):
    return SimpleNamespace(
        request_id="req-0",
        num_tokens=num_tokens,
        num_prompt_tokens=num_prompt_tokens,
        block_hashes=[b"h"] * (num_tokens // 16),
        shared_prefix_boundary=0,
    )


def test_scheduler_reprobes_when_the_local_hit_shrank():
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    scheduler.lookup_from_local_hit = True
    scheduler.client = _ReprobeClient(
        [
            MooncakeLookupResult(64, known_prefix_tokens=48),
            MooncakeLookupResult(64, known_prefix_tokens=32),
        ]
    )

    assert scheduler.get_num_new_matched_tokens(_request(), 32) == (32, True)
    assert scheduler.client.discarded == ["req-0"]
    assert scheduler.client.calls == [
        {"non_block": False, "known_prefix_tokens": 32},
        {"non_block": False, "known_prefix_tokens": 32},
    ]


def test_scheduler_passes_no_local_hit_by_default():
    scheduler = _make_bare_scheduler()
    scheduler.load_async = True
    scheduler.client = _ReprobeClient([MooncakeLookupResult(64)])
    assert scheduler.get_num_new_matched_tokens(_request(), 32) == (32, True)
    assert scheduler.client.calls == [{"non_block": False}]


# ----------------------------------------------------------------------------
# Representative-key lookups
# ----------------------------------------------------------------------------


def test_rep_lookup_plan_groups_identical_attention_groups():
    worker = _two_attention_group_worker(_DictStore())
    assert worker._rep_lookup_plan() == {0: (0, 1)}


def test_rep_lookup_probes_one_key_per_unit_when_every_key_exists():
    store = _RecordingStore()
    worker = _two_attention_group_worker(store)
    hs = _hashes(4)
    _put(worker, store, 0, hs)
    _put(worker, store, 1, hs)
    full = worker.lookup(65, hs)
    full_probe = store.exist_calls[-1]
    store.exist_calls.clear()

    worker._rep_members = worker._rep_lookup_plan()
    rep = worker.lookup(65, hs)

    assert rep.hit_length == full.hit_length == 64
    # The representative probe, then the check of every loaded key.
    assert len(store.exist_calls) == 2
    assert len(store.exist_calls[0]) == len(full_probe) // 2
    assert sorted(store.exist_calls[1]) == sorted(full_probe)


def test_rep_lookup_falls_back_to_the_full_probe_on_a_missing_member():
    store = _RecordingStore()
    worker = _two_attention_group_worker(store)
    hs = _hashes(4)
    _put(worker, store, 0, hs)
    _put(worker, store, 1, hs[:3])
    expected = worker.lookup(65, hs).hit_length
    store.exist_calls.clear()

    worker._rep_members = worker._rep_lookup_plan()
    assert worker.lookup(65, hs).hit_length == expected == 48
    # Representative probe, failed check, full probe.
    assert len(store.exist_calls) == 3


# ----------------------------------------------------------------------------
# LookupKeyClient: local-hit frame, arrival lookups, hints
# ----------------------------------------------------------------------------


def _client(**extra):
    vllm_config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=extra or None,
    )
    with patch.object(mooncake_store_worker, "make_zmq_socket") as make_socket:
        client = mooncake_store_worker.LookupKeyClient(vllm_config)
    return client, make_socket.return_value


def test_client_sends_the_local_hit_frame():
    client, socket = _client()
    socket.recv.return_value = (48).to_bytes(4, "big")
    try:
        result = client.lookup("r", 96, [b"h" * 4], known_prefix_tokens=32)
        assert result is not None and result.hit_length == 48
        assert result.known_prefix_tokens == 32
        frames = socket.send_multipart.call_args[0][0]
        assert len(frames) == 5
        assert int.from_bytes(frames[4], "big") == 32

        client.lookup("r2", 96, [b"h" * 4])
        assert len(socket.send_multipart.call_args[0][0]) == 4
    finally:
        client.close()


def test_arrival_lookup_is_adopted_and_reused():
    client, socket = _client()
    socket.recv.return_value = (32).to_bytes(4, "big")
    owner = object()
    try:
        assert client.prefetch_at_arrival("r", 48, [b"h" * 4], owner)
        # Never replaces an existing lookup.
        assert not client.prefetch_at_arrival("r", 48, [b"h" * 4], owner)
        client._lookups["r"].future.result(timeout=5)
        assert client.peek_hit("r") == 32
        assert not client.lookup_in_flight("r")
        assert not client.adopt("r", object())
        assert client.adopt("r", owner)
        # Adopted: a late arrival-handled release keeps it.
        client.release_unadopted("r", owner)
        assert client.lookup("r", 48, [b"h" * 4]).hit_length == 32
        assert socket.send_multipart.call_count == 1
    finally:
        client.close()


def test_unadopted_arrival_lookup_is_released():
    client, socket = _client()
    socket.recv.return_value = (32).to_bytes(4, "big")
    owner = object()
    try:
        assert client.prefetch_at_arrival("r", 48, [b"h" * 4], owner)
        client.release_unadopted("r", owner)
        assert "r" not in client._lookups
        assert client.peek_hit("r") is None
    finally:
        client.close()


def test_invalidate_all_drops_every_lookup():
    client, socket = _client()
    socket.recv.return_value = (32).to_bytes(4, "big")
    try:
        client.prefetch_at_arrival("a", 48, [b"h" * 4], object())
        client.prefetch_at_arrival("b", 48, [b"h" * 4], object())
        client.invalidate_all()
        assert client._lookups == {}
        assert client._arrival_owner == {}
    finally:
        client.close()


def _arrival_request(**overrides):
    fields = dict(
        request_id="r",
        num_tokens=48,
        block_hashes=[b"h0", b"h1", b"h2"],
        skip_reading_external_kv=False,
        resumable=False,
        abort_immediately=False,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class _ArrivalClient:
    def __init__(self):
        self.arrivals: list[str] = []

    def prefetch_at_arrival(self, req_id, num_tokens, block_hashes, owner):
        self.arrivals.append(req_id)
        return True


@pytest.mark.parametrize(
    ("config", "overrides", "started"),
    [
        ({}, {}, False),
        ({"lookup_at_arrival": True}, {}, True),
        ({"lookup_at_arrival": True, "lookup_from_local_hit": True}, {}, False),
        ({"lookup_at_arrival": True}, {"resumable": True}, False),
        ({"lookup_at_arrival": True}, {"abort_immediately": True}, False),
        ({"lookup_at_arrival": True}, {"num_tokens": 8}, False),
    ],
)
def test_scheduler_starts_arrival_lookups_only_when_selected(
    config, overrides, started
):
    scheduler = _make_bare_scheduler()
    for key, value in config.items():
        setattr(scheduler, key, value)
    scheduler.client = _ArrivalClient()
    scheduler.on_request_arrival(_arrival_request(**overrides))
    assert scheduler.client.arrivals == (["r"] if started else [])
