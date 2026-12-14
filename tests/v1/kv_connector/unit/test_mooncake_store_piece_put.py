# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import collections
import ctypes
import sys
import threading
import types
from typing import Any, cast

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    data,
    layout,
    store_service,
    worker,
)
from vllm.v1.core.kv_cache_utils import BlockHash

BoundaryPut, ReqMeta = data.BoundaryPut, data.ReqMeta
KeyMetadata = layout.KeyMetadata
MOONCAKE_OBJECT_ALREADY_EXISTS = store_service.MOONCAKE_OBJECT_ALREADY_EXISTS
MooncakeStoreService = store_service.MooncakeStoreService
KVCacheStoreRecvingThread = worker.KVCacheStoreRecvingThread
KVCacheStoreSendingThread = worker.KVCacheStoreSendingThread
MooncakeStoreWorker = worker.MooncakeStoreWorker

pytestmark = pytest.mark.cpu_test

FakePieceTarget = collections.namedtuple(
    "FakePieceTarget", "offset total_size write_id"
)
FakePutItem = collections.namedtuple("FakePutItem", "key ptrs sizes target")


def _config(group_ids=None):
    return types.SimpleNamespace(group_ids=group_ids)


def _object(data: bytes | int, total_pieces: int = 1, published: bool = False):
    return types.SimpleNamespace(
        data=bytearray(data),
        total_pieces=total_pieces,
        pieces=set(),
        published=published,
    )


def Memory(payload):
    data = bytearray(payload)
    array = (ctypes.c_ubyte * len(payload)).from_buffer(data)
    return types.SimpleNamespace(
        data=data,
        _array=array,
        size=len(payload),
        addr=ctypes.addressof(array),
        snapshot=lambda: bytes(data),
    )


def _read_ptrs(ptrs, sizes):
    return b"".join(ctypes.string_at(p, s) for p, s in zip(ptrs, sizes, strict=True))


def _write_ptrs(ptrs, sizes, data, offset):
    for ptr, size in zip(ptrs, sizes, strict=True):
        data[offset : offset + size] = ctypes.string_at(ptr, size)
        offset += size


class FakeMooncakeStore:
    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}
        self.piece_put_calls: list[tuple[list[Any], Any]] = []
        self.whole_put_calls: list[tuple[list[str], Any]] = []
        self.get_into_ranges_calls = 0
        self.snapshot_prepare_calls = 0
        self.piece_result_override: list[int] | None = None
        self.piece_put_error: Exception | None = None
        self.is_exist_error: Exception | None = None
        self.short_read_keys: set[str] = set()
        self.negative_read_keys: dict[str, int] = {}
        self.shape_mismatch_keys: set[str] = set()

    def batch_piece_put(self, items, config):
        self.piece_put_calls.append((list(items), getattr(config, "group_ids", None)))
        if self.piece_put_error is not None:
            raise self.piece_put_error
        if self.piece_result_override is not None:
            return list(self.piece_result_override)
        results = []
        for item in items:
            size = sum(item.sizes)
            start, end = item.target.offset, item.target.offset + size
            obj = self.objects.get(item.key)
            if start < 0 or end > item.target.total_size:
                results.append(-1)
                continue
            if obj is not None and len(obj.data) != item.target.total_size:
                results.append(-1)
                continue
            piece = start // size
            if obj is None:
                obj = _object(item.target.total_size, item.target.total_size // size)
                self.objects[item.key] = obj
            elif piece in obj.pieces:
                results.append(MOONCAKE_OBJECT_ALREADY_EXISTS)
                continue
            _write_ptrs(item.ptrs, item.sizes, obj.data, start)
            obj.pieces.add(piece)
            obj.published = len(obj.pieces) == obj.total_pieces
            results.append(0)
        return results

    def batch_put_from_multi_buffers(self, keys, addrs, sizes, config):
        self.whole_put_calls.append((list(keys), getattr(config, "group_ids", None)))
        results = []
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            if key in self.objects:
                results.append(MOONCAKE_OBJECT_ALREADY_EXISTS)
                continue
            payload = _read_ptrs(key_addrs, key_sizes)
            self.objects[key] = _object(payload, published=True)
            results.append(0)
        return results

    def batch_get_into_multi_buffers(self, keys, addrs, sizes):
        results = []
        for key, key_addrs, key_sizes in zip(keys, addrs, sizes, strict=True):
            obj = self.objects.get(key)
            if obj is None or not obj.published:
                results.append(-1)
                continue
            offset = 0
            for ptr, size in zip(key_addrs, key_sizes, strict=True):
                ctypes.memmove(ptr, bytes(obj.data[offset : offset + size]), size)
                offset += size
            results.append(sum(key_sizes))
        return results

    def batch_is_exist(self, keys):
        if self.is_exist_error is not None:
            raise self.is_exist_error
        return [
            int(obj is not None and obj.published)
            for obj in map(self.objects.get, keys)
        ]

    def prepare_get_into_ranges_snapshot(self, keys):
        self.snapshot_prepare_calls += 1
        return {key: self.objects.get(key) for key in keys}

    def _read_ranges(self, objects, buffers, all_keys, *ranges):
        dsts, srcs, sizes = ranges
        results: list[list[list[int]]] = [[[] for _ in keys] for keys in all_keys]
        for bi, keys in enumerate(all_keys):
            for ki, key in enumerate(keys):
                obj = objects.get(key)
                for dst, src, size in zip(
                    dsts[bi][ki], srcs[bi][ki], sizes[bi][ki], strict=True
                ):
                    if obj is None or not obj.published:
                        results[bi][ki].append(-1)
                    elif key in self.negative_read_keys:
                        results[bi][ki].append(self.negative_read_keys[key])
                    else:
                        actual = size // 2 if key in self.short_read_keys else size
                        ctypes.memmove(
                            buffers[bi] + dst,
                            bytes(obj.data[src : src + actual]),
                            actual,
                        )
                        results[bi][ki].append(actual)
                if key in self.shape_mismatch_keys:
                    results[bi][ki].append(-1)
        return results

    def get_into_ranges_from_snapshot(self, snapshot, buffers, *ranges):
        return self._read_ranges(snapshot, buffers, *ranges)

    def get_into_ranges(self, buffers, *ranges):
        self.get_into_ranges_calls += 1
        return self._read_ranges(self.objects, buffers, *ranges)


@pytest.fixture(autouse=True)
def install_fake_mooncake_store(monkeypatch: pytest.MonkeyPatch) -> None:
    store_module: Any = types.ModuleType("mooncake.store")
    store_module.PieceTarget = FakePieceTarget
    store_module.PutItem = FakePutItem
    mooncake_module: Any = types.ModuleType("mooncake")
    mooncake_module.store = store_module
    mooncake_module.__path__ = []
    monkeypatch.setitem(sys.modules, "mooncake", mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)


def _bare_worker(tp_rank, tp_size, dcp_size, factors, *, enable_piece_put=True):
    worker = MooncakeStoreWorker.__new__(MooncakeStoreWorker)
    worker.enable_piece_put = enable_piece_put
    worker.tp_rank, worker.tp_size, worker.dcp_size = tp_rank, tp_size, dcp_size
    worker.dcp_rank = tp_rank % dcp_size if dcp_size > 1 else 0
    worker.pp_rank, worker.pp_size, worker.pcp_size = 0, 1, 1
    worker.hash_block_size = 16
    worker.store_tp_size = None
    worker._group_tp_replication_factors = factors
    worker._kv_cache_groups = cast(
        Any,
        [
            types.SimpleNamespace(
                block_size=16,
                prefix_cacheable=True,
                layer_names=["layer"],
                kv_cache_specs={"layer": object()},
            )
            for _ in factors
        ],
    )
    worker._group_piece_specs = worker._compute_group_piece_specs()
    return worker


def _build_databases(worker):
    metadata = KeyMetadata("test-model", worker.tp_rank, 0, worker.dcp_rank, (0, 2))
    return worker._build_token_databases(metadata, None)


def _service(store, *memories):
    service = MooncakeStoreService(store)
    service.set_registered_regions({memory.addr: memory.size for memory in memories})
    return service


def _put(service, key, addrs, sizes, piece, num_pieces, tp_rank=0):
    return service.piece_put(
        [key],
        [addrs],
        [sizes],
        [piece],
        [num_pieces],
        _config(),
        tp_rank=tp_rank,
    )


def _piece_put(store, key, memory, piece, num_pieces, tp_rank=0):
    service = MooncakeStoreService(store)
    return _put(service, key, [memory.addr], [memory.size], piece, num_pieces, tp_rank)


def _prewrite_pieces(store, key, *, tp_size, skip, payload):
    for rank in range(tp_size):
        if rank != skip:
            assert _piece_put(
                store, key, Memory(payload(rank)), rank, tp_size, rank
            ) == [0]


def _make_sending_thread(service, *, tp_rank, group_piece_specs, config=None):
    return KVCacheStoreSendingThread(
        service,
        cast(Any, None),
        [],
        16,
        tp_rank,
        (8, 1),
        "kv_producer",
        threading.Event(),
        replicate_config=config or _config(),
        group_piece_specs=group_piece_specs,
    )


def _make_recving_thread(service, *, tp_rank, group_piece_specs):
    return KVCacheStoreRecvingThread(
        service,
        cast(Any, None),
        [],
        16,
        tp_rank,
        threading.Event(),
        group_piece_specs=group_piece_specs,
    )


def test_piece_put_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    worker = _bare_worker(0, 4, 1, (1,))
    ok = types.SimpleNamespace(enable_offload=False)
    for store, message in (
        (types.SimpleNamespace(get_into_ranges=lambda *_: []), "batch_piece_put"),
        (types.SimpleNamespace(batch_piece_put=lambda *_: []), "snapshot range-get"),
    ):
        worker.store = cast(Any, store)
        with pytest.raises(RuntimeError, match=message):
            worker._validate_piece_put_support(ok)
    worker.store = cast(
        Any,
        types.SimpleNamespace(
            batch_piece_put=lambda *_: [],
            prepare_get_into_ranges_snapshot=lambda *_: None,
            get_into_ranges_from_snapshot=lambda *_: [],
        ),
    )
    worker._validate_piece_put_support(ok)
    with pytest.raises(ValueError, match="enable_offload"):
        worker._validate_piece_put_support(types.SimpleNamespace(enable_offload=True))
    monkeypatch.setitem(
        sys.modules, "mooncake.store", types.ModuleType("mooncake.store")
    )
    with pytest.raises(RuntimeError, match="PieceTarget"):
        worker._validate_piece_put_support(ok)
    worker.store_tp_size = 8
    with pytest.raises(ValueError, match="store_tp_size"):
        worker._compute_group_piece_specs()


def test_piece_put_namespace_and_specs() -> None:
    disabled = _bare_worker(3, 8, 1, (8, 1), enable_piece_put=False)
    assert disabled._group_piece_specs == ((0, 1), (0, 1))
    assert _bare_worker(3, 8, 1, (1,))._group_piece_specs == ((3, 8),)
    assert _bare_worker(3, 8, 1, (2,))._group_piece_specs == ((1, 4),)
    assert _bare_worker(3, 8, 1, (8,))._group_piece_specs == ((0, 1),)
    assert _bare_worker(3, 4, 4, (1,))._group_piece_specs == ((3, 4),)
    for dcp_size, factor in ((1, 1), (2, 1), (4, 1), (1, 2)):
        worker = _bare_worker(0, 4, dcp_size, (factor,))
        db = _build_databases(worker)[0]
        assert f"@pieceput:tp4_dcp{dcp_size}_f{factor}" in db.store_layout.key_for(
            0, BlockHash(b"\x10" * 32)
        )
        worker.token_dbs = [db]
        worker._init_lookup_key_prefixes()
        assert len(worker._lookup_key_prefixes[0]) == 1


def test_gqa_piece_put_scatter_gather() -> None:
    tp_size = 8
    store = FakeMooncakeStore()
    worker = _bare_worker(0, tp_size, 1, (1,))
    db = _build_databases(worker)[0]
    key = db.store_layout.key_for(0, BlockHash(b"\x11" * 32))
    for rank in range(tp_size):
        first, second = Memory(bytes([rank]) * 12), Memory(bytes([rank + 64]) * 20)
        service = _service(store, first, second)
        assert _put(
            service, key, [first.addr, second.addr], [12, 20], rank, tp_size, rank
        ) == [0]
        assert store.batch_is_exist([key]) == [int(rank == tp_size - 1)]
    assert {
        item.target.write_id for items, _ in store.piece_put_calls for item in items
    } == {key.rsplit("@", 1)[-1]}
    for rank in range(tp_size):
        first, second = Memory(b"\x00" * 12), Memory(b"\x00" * 20)
        service = _service(store, first, second)
        assert service.piece_get(
            [key], [[first.addr, second.addr]], [[12, 20]], [rank]
        ) == [32]
        assert first.snapshot() == bytes([rank]) * 12
        assert second.snapshot() == bytes([rank + 64]) * 20


def test_partial_replication_uses_one_piece_per_replica_group() -> None:
    tp_size, factor, num_pieces = 8, 2, 4
    store = FakeMooncakeStore()
    hashes = [BlockHash(bytes([index]) * 32) for index in range(2)]
    worker = _bare_worker(0, tp_size, 1, (factor,))
    db = _build_databases(worker)[0]
    keys = [db.store_layout.key_for(0, block_hash) for block_hash in hashes]
    for rank in range(tp_size):
        chunk = rank % factor
        memory = Memory(bytes([rank, chunk]) * 16)
        assert _put(
            MooncakeStoreService(store),
            keys[chunk],
            [memory.addr],
            [32],
            rank // factor,
            num_pieces,
            rank,
        ) == [0]
    for chunk in range(2):
        obj = store.objects[keys[chunk]]
        assert obj.published and obj.pieces == set(range(num_pieces))
        assert bytes(obj.data) == b"".join(
            bytes([piece * factor + chunk % factor, chunk]) * 16
            for piece in range(num_pieces)
        )
    for rank in range(tp_size):
        chunk = (rank + 1) % factor
        target = Memory(b"\x00" * 32)
        assert _service(store, target).piece_get(
            [keys[chunk]], [[target.addr]], [[32]], [rank // factor]
        ) == [32]
        writer = (rank // factor) * factor + chunk % factor
        assert target.snapshot() == bytes([writer, chunk]) * 16


def test_replicated_mla_bypasses_piece_put() -> None:
    store = FakeMooncakeStore()
    service = _service(store)
    config = _config(group_ids=["original"])
    sending = _make_sending_thread(
        service, tp_rank=0, group_piece_specs=((0, 1),), config=config
    )
    memory = Memory(b"mla-data")
    key = "model@tp_rank:0@group:0@hash"
    assert sending._put_batch([key], [[memory.addr]], [[memory.size]], [0], ["g0"]) == [
        0
    ]
    assert store.whole_put_calls[-1][1] == ["g0"]
    assert store.piece_put_calls == []
    target = Memory(b"\x00" * memory.size)
    recving = _make_recving_thread(service, tp_rank=0, group_piece_specs=((0, 1),))
    assert recving._get_batch([key], [[target.addr]], [[target.size]], [0]) == [
        memory.size
    ]
    assert target.snapshot() == b"mla-data"


def test_hybrid_groups_split_batch_and_restore_group_ids() -> None:
    tp_rank, tp_size = 2, 8
    worker = _bare_worker(tp_rank, tp_size, 1, (8, 1))
    assert worker._group_piece_specs == ((0, 1), (tp_rank, tp_size))
    store = FakeMooncakeStore()
    whole, piece = Memory(b"whole-key"), Memory(bytes([tp_rank]) * 8)
    whole_key, piece_key = "whole@hash", "piece@hash"
    _prewrite_pieces(
        store,
        piece_key,
        tp_size=tp_size,
        skip=tp_rank,
        payload=lambda rank: bytes([rank]) * 8,
    )
    service = _service(store, whole, piece)
    config = _config(group_ids=["g0", "g1"])
    sending = _make_sending_thread(
        service,
        tp_rank=tp_rank,
        group_piece_specs=worker._group_piece_specs,
        config=config,
    )
    assert sending._put_batch(
        [whole_key, piece_key],
        [[whole.addr], [piece.addr]],
        [[whole.size], [piece.size]],
        [0, 1],
        ["g0", "g1"],
    ) == [0, 0]
    assert store.whole_put_calls[-1][1] == ["g0"]
    assert store.piece_put_calls[-1][1] == ["g1"]
    whole_target = Memory(b"\x00" * whole.size)
    piece_target = Memory(b"\x00" * piece.size)
    recving = _make_recving_thread(
        service, tp_rank=tp_rank, group_piece_specs=worker._group_piece_specs
    )
    assert recving._get_batch(
        [whole_key, piece_key],
        [[whole_target.addr], [piece_target.addr]],
        [[whole_target.size], [piece_target.size]],
        [0, 1],
    ) == [whole_target.size, piece_target.size]
    store.piece_put_error = RuntimeError("piece put failed")
    with pytest.raises(RuntimeError, match="piece put failed"):
        sending._put_batch([piece_key], [[piece.addr]], [[piece.size]], [1], ["g1"])
    assert config.group_ids == ["g0", "g1"]


def test_hybrid_boundary_put_uses_piece_put() -> None:
    tp_rank, tp_size = 2, 8
    worker = _bare_worker(tp_rank, tp_size, 1, (8, 1))
    dbs = _build_databases(worker)
    store = FakeMooncakeStore()
    boundary_hash = BlockHash(b"\x33" * 32)
    boundary_key = dbs[1].store_layout.key_for(0, boundary_hash)
    _prewrite_pieces(
        store,
        boundary_key,
        tp_size=tp_size,
        skip=tp_rank,
        payload=lambda rank: bytes([rank]) * 8,
    )
    store.piece_put_calls.clear()
    cache = torch.zeros((2, 8), dtype=torch.uint8)
    cache[1].fill_(tp_rank)
    dbs[1].store_layout.register_kv_caches([cache], 2, layer_names=["layer"])
    config = _config(group_ids=["original-0", "original-1"])
    sending = _make_sending_thread(
        MooncakeStoreService(store),
        tp_rank=tp_rank,
        group_piece_specs=worker._group_piece_specs,
        config=config,
    )
    sending.token_databases = dbs
    sending.coord = cast(Any, types.SimpleNamespace(hash_block_size=16))
    sending.group_participates, sending.enable_group_semantics = [True, True], True
    sending.supports_group_ids = True
    req_meta = ReqMeta(
        req_id="req",
        token_len_chunk=16,
        block_ids=([0], [1]),
        block_hashes=[boundary_hash],
        boundary_puts=[BoundaryPut(group_id=1, block_id=1, num_tokens=16)],
    )
    assert sending._maybe_offload_boundary_states(req_meta)
    assert len(store.piece_put_calls) == 1
    assert sending._maybe_offload_boundary_states(req_meta)
    assert len(store.piece_put_calls) == 1


def test_dcp_piece_put_collapses_ranks_to_one_key() -> None:
    tp_size = dcp_size = 4
    store = FakeMooncakeStore()
    worker = _bare_worker(0, tp_size, dcp_size, (1,))
    db = _build_databases(worker)[0]
    key = db.store_layout.key_for(0, BlockHash(b"\x44" * 32))
    assert "@pieceput:tp4_dcp4_f1" in key and "@tp_rank:0" in key
    worker.token_dbs = [db]
    worker._init_lookup_key_prefixes()
    assert len(worker._lookup_key_prefixes[0]) == 1
    for rank in range(tp_size):
        memory = Memory(bytes([rank]) * 8)
        assert _piece_put(store, key, memory, rank, tp_size, rank) == [0]
    for rank in range(tp_size):
        target = Memory(b"\x00" * 8)
        assert _service(store, target).piece_get(
            [key], [[target.addr]], [[target.size]], [rank]
        ) == [8]
        assert target.snapshot() == bytes([rank]) * 8


def test_piece_put_rotation_preserves_order_and_group_ids() -> None:
    store = FakeMooncakeStore()
    service = MooncakeStoreService(store)
    config = _config(group_ids=["g0", "g1", "g2", "g3"])
    memories = [Memory(bytes([index]) * 10) for index in range(4)]
    keys = [f"key-{index}@hash" for index in range(4)]
    args = (
        keys,
        [[memory.addr] for memory in memories],
        [[memory.size] for memory in memories],
        [0, 1, 2, 3],
        [4, 4, 4, 4],
    )
    store.piece_result_override = [0, -2, 0, -3]
    assert service.piece_put(*args, config, tp_rank=2) == [0, -3, 0, -2]
    items, rotated_group_ids = store.piece_put_calls[0]
    assert [item.key for item in items] == [
        "key-2@hash",
        "key-3@hash",
        "key-0@hash",
        "key-1@hash",
    ]
    assert rotated_group_ids == ["g2", "g3", "g0", "g1"]
    assert config.group_ids == ["g0", "g1", "g2", "g3"]


def test_object_already_exists_semantics() -> None:
    store = FakeMooncakeStore()
    service = _service(store)
    config = _config()
    key = "model@tp_rank:0@group:0@hash"
    first, second = Memory(b"piece-0"), Memory(b"piece-1")
    args = ([key], [[first.addr]], [[first.size]], [0], [2], config)
    assert service.piece_put(*args) == [0]
    assert store.batch_is_exist([key]) == [0]
    assert service.piece_put(*args) == [MOONCAKE_OBJECT_ALREADY_EXISTS]
    assert service.piece_put(
        [key], [[second.addr]], [[second.size]], [1], [2], config
    ) == [0]
    assert service.piece_put(*args) == [0]
    store.is_exist_error = RuntimeError("exists check failed")
    assert service.piece_put(
        [key, "new@hash"],
        [[first.addr], [first.addr]],
        [[first.size], [first.size]],
        [0, 0],
        [2, 2],
        config,
    ) == [MOONCAKE_OBJECT_ALREADY_EXISTS, 0]


def test_piece_get_error_handling_and_multi_buffer() -> None:
    store = FakeMooncakeStore()
    source = Memory(b"01234567")
    keys = ["good@hash", "short@hash", "negative@hash", "shape@hash"]
    assert store.batch_put_from_multi_buffers(
        keys, [[source.addr]] * 4, [[source.size]] * 4, _config()
    ) == [0, 0, 0, 0]
    store.short_read_keys.add("short@hash")
    store.negative_read_keys["negative@hash"] = -42
    store.shape_mismatch_keys.add("shape@hash")
    targets = [Memory(b"\x00" * 8) for _ in keys]
    service = _service(store, *targets)
    assert service.piece_get(
        keys,
        [[target.addr] for target in targets],
        [[target.size] for target in targets],
        [0, 0, 0, 0],
    ) == [8, -1, -42, -1]
    halves = [Memory(b"abcdefgh"), Memory(b"ijklmnop")]
    assert store.batch_put_from_multi_buffers(
        ["spread@hash"],
        [[halves[0].addr, halves[1].addr]],
        [[8, 8]],
        _config(),
    ) == [0]
    left, right = Memory(b"\x00" * 8), Memory(b"\x00" * 8)
    service.set_registered_regions({left.addr: left.size, right.addr: right.size})
    assert service.piece_get(
        ["spread@hash"], [[left.addr, right.addr]], [[8, 8]], [0]
    ) == [16]
    assert (left.snapshot(), right.snapshot()) == (b"abcdefgh", b"ijklmnop")


def test_piece_get_falls_back_to_get_into_ranges() -> None:
    class LegacyStore(FakeMooncakeStore):
        prepare_get_into_ranges_snapshot = None  # type: ignore[assignment]
        get_into_ranges_from_snapshot = None  # type: ignore[assignment]

    store = LegacyStore()
    source = Memory(b"legacy!!")
    assert store.batch_put_from_multi_buffers(
        ["legacy@hash"], [[source.addr]], [[source.size]], _config()
    ) == [0]
    target = Memory(b"\x00" * 8)
    assert _service(store, target).piece_get(
        ["legacy@hash"], [[target.addr]], [[target.size]], [0]
    ) == [8]
    assert target.snapshot() == b"legacy!!"
    assert (store.snapshot_prepare_calls, store.get_into_ranges_calls) == (0, 1)
