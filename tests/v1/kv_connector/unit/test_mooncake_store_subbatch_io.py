# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for sub-batch and parallel `MooncakeStoreService` I/O."""

import ctypes
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
from transformers import OPTConfig

import vllm.config as vcfg
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    connector,
    store_service,
)
from vllm.distributed.mooncake_store import MooncakeStoreConfig

from .test_mooncake_store_connector import _make_kv_cache_config
from .test_mooncake_store_worker import _patch_worker_runtime

MooncakeStoreService = store_service.MooncakeStoreService

pytestmark = pytest.mark.skip_global_cleanup


class _MemoryStore:
    def __init__(self, pb: Any = None, gb: Any = None) -> None:
        self._lock, self.data, self.closed = threading.Lock(), {}, False
        self.puts: list[tuple[list[str], Any, int]] = []
        self.gets: list[tuple[list[str], int]] = []
        self.pb, self.gb = pb, gb

    def setup(self, *_a: Any, **_kw: Any) -> int:
        return 0

    def close(self) -> None:
        self.closed = True

    def batch_put_from_multi_buffers(self, k: Any, a: Any, s: Any, c: Any) -> Any:
        if self.pb:
            self.pb.wait()
        blobs = {x: b"".join(map(ctypes.string_at, p, n)) for x, p, n in zip(k, a, s)}
        with self._lock:
            self.puts.append((list(k), c, threading.get_ident()))
            self.data.update(blobs)
        return [0] * len(k)

    def batch_get_into_multi_buffers(self, k: Any, a: Any, s: Any) -> list[int]:
        if self.gb:
            self.gb.wait()
        with self._lock:
            self.gets.append((list(k), threading.get_ident()))
            blobs = [self.data.get(x) for x in k]
        for b, ka, ks in zip(blobs, a, s):
            if b is not None and len(b) == sum(ks):
                for i, (p, n) in enumerate(zip(ka, ks)):
                    ctypes.memmove(p, b[sum(ks[:i]) : sum(ks[: i + 1])], n)
        return [len(b) if b and len(b) == sum(ks) else -1 for b, ks in zip(blobs, s)]


_PYBIND_DEFAULTS: dict[str, Any] = {
    "replica_num": 1,
    "nof_replica_num": 0,
    "dfs_replica_num": 0,
    "soft_pin_action": 0,
    "soft_pin_ttl_ms": None,
    "with_hard_pin": False,
    "preferred_segments": [],
    "preferred_nof_segments": [],
    "preferred_segment": "",
    "prefer_alloc_in_same_node": False,
    "data_type": 0,
    "group_ids": None,
    "preferred_hca_names": None,
}


class _PybindStyleReplicateConfig:
    """Property-only uncopyable config mirroring pybind11 `ReplicateConfig`."""

    __slots__ = ("_d",)

    def __init__(self) -> None:
        object.__setattr__(
            self,
            "_d",
            {
                k: list(v) if isinstance(v, list) else v
                for k, v in _PYBIND_DEFAULTS.items()
            },
        )

    def __copy__(self) -> "_PybindStyleReplicateConfig":
        raise TypeError("cannot pickle 'mooncake._store.ReplicateConfig' object")


for _field in _PYBIND_DEFAULTS:
    setattr(
        _PybindStyleReplicateConfig,
        _field,
        property(
            lambda self, f=_field: self._d[f],
            lambda self, v, f=_field: self._d.__setitem__(f, v),
        ),
    )


def _alloc(pairs: list[tuple[bytes, bytes]]) -> tuple[Any, Any, list[list[int]]]:
    csb = ctypes.create_string_buffer
    bufs = [(csb(a, len(a)), csb(b, len(b))) for a, b in pairs]
    addrs = [[ctypes.addressof(a), ctypes.addressof(b)] for a, b in bufs]
    return bufs, addrs, [[len(a), len(b)] for a, b in pairs]


def _ktc(extra: dict[str, Any]) -> vcfg.KVTransferConfig:
    name = "MooncakeStoreConnector"
    return vcfg.KVTransferConfig(
        kv_connector=name, kv_role="kv_both", kv_connector_extra_config=extra
    )


@pytest.mark.cpu_test
def test_default_service_single_batch_and_empty_fast_path() -> None:
    """Default service (`io_subbatch_size=0, io_workers=1`) spawns no pool."""
    store, cfg = _MemoryStore(), _PybindStyleReplicateConfig()
    svc = MooncakeStoreService(store)
    assert (svc.io_subbatch_size, svc.io_workers, svc._io_executor) == (0, 1, None)
    assert svc.put([], [], [], None) == [] and svc.get([], [], []) == []
    assert store.puts == [] and store.gets == []
    src = [(b"h0:", b"t0"), (b"h1:", b"t1")]
    (_sb, sa, sz), (dst, da, _) = _alloc(src), _alloc([(bytes(3), bytes(2))] * 2)
    assert svc.put(["k0", "k1"], sa, sz, cfg) == [0, 0]
    assert len(store.puts) == 1 and store.puts[0][:2] == (["k0", "k1"], cfg)
    assert svc.get(["k0", "k1"], da, sz) == [5, 5] and len(store.gets) == 1
    assert [(a.raw, b.raw) for a, b in dst] == src
    svc.close()
    svc.close()


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("sb", "wk"),
    [(v, 1) for v in (-1, True, False, "4", 1.5)]
    + [(0, v) for v in (0, -2, True, "2")],
)
def test_validation_rejects_invalid_io_config(sb: Any, wk: Any) -> None:
    """`resolve_io_config` and `_validate_kv_cache_config` reject bad values."""
    is_w = type(sb) is int and sb == 0
    msg = "io_workers must be a pos" if is_w else "io_subbatch_size must be a non-neg"
    extra = {"io_subbatch_size": sb, "io_workers": wk}
    dc, kv_cfg = vcfg.DeviceConfig("cpu"), _make_kv_cache_config()
    cfg = vcfg.VllmConfig(device_config=dc, kv_transfer_config=_ktc(extra))
    with pytest.raises(ValueError, match=msg):
        connector.MooncakeStoreConnector._validate_kv_cache_config(cfg, kv_cfg)
    with pytest.raises(ValueError, match=msg):
        store_service.resolve_io_config(extra)
    with pytest.raises(ValueError, match=msg):
        MooncakeStoreService(None, io_subbatch_size=sb, io_workers=wk)


@pytest.mark.cpu_test
def test_sequential_subbatching_alignment_and_error_codes() -> None:
    """`io_subbatch_size=3, io_workers=1` splits 8 keys into `[3, 3, 2]`."""
    p, g = [], []
    pr = {"k0": [0, -7, 0], "k3": [0], "k6": [0, -9]}
    gr = {"k0": [10, 11, -3], "k3": [12, 13, 14], "k6": []}
    stub = SimpleNamespace(
        batch_put_from_multi_buffers=lambda k, a, s, _: p.append((k, a, s)) or pr[k[0]],
        batch_get_into_multi_buffers=lambda k, a, s: g.append((k, a, s)) or gr[k[0]],
    )
    svc = MooncakeStoreService(stub, io_subbatch_size=3, io_workers=1)
    keys, addrs = [f"k{i}" for i in range(8)], [[10 + i, 20 + i] for i in range(8)]
    sizes = [[16, 32 + i] for i in range(8)]
    splits = [(keys[s:e], addrs[s:e], sizes[s:e]) for s, e in ((0, 3), (3, 6), (6, 8))]
    assert svc.put(keys, addrs, sizes, None) == [0, -7, 0, -1, -1, -1, 0, -9]
    assert svc.get(keys, addrs, sizes) == [10, 11, -3, 12, 13, 14, -1, -1]
    assert svc._io_executor is None and p == splits and g == splits


@pytest.mark.cpu_test
def test_parallel_subbatch_fanout_with_barrier_and_byte_integrity() -> None:
    """`Barrier(3)` proves concurrent 3-thread execution for `put` and `get`."""
    store = _MemoryStore(*(threading.Barrier(3, timeout=5) for _ in (0, 1)))
    svc = MooncakeStoreService(store, io_subbatch_size=2, io_workers=3)
    try:
        keys = [f"c{i}" for i in range(6)]
        s = [(f"k{i}\x00".encode(), f"v{i:03d}".encode()) for i in range(6)]
        (_sb, sa, sz), (dst, da, _) = _alloc(s), _alloc([(bytes(3), bytes(4))] * 6)
        assert svc.put(keys, sa, sz, None) == [0] * 6
        assert sorted(c[0] for c in store.puts) == [keys[0:2], keys[2:4], keys[4:6]]
        assert len({c[2] for c in store.puts}) == 3
        del store.data["c3"]
        exp = [-1 if i == 3 else 7 for i in range(6)]
        assert svc.get(keys, da, sz) == exp and len({c[1] for c in store.gets}) == 3
        for i, ((ba, bb), pair) in enumerate(zip(dst, s)):
            assert (ba.raw, bb.raw) == ((bytes(3), bytes(4)) if i == 3 else pair)
    finally:
        svc.close()


@pytest.mark.cpu_test
@pytest.mark.parametrize("pybind_style", [True, False])
def test_replicate_config_slicing_concurrent(pybind_style: bool) -> None:
    """Only `group_ids` slices per sub-batch; `preferred_segments` & all fields keep."""
    store = _MemoryStore(pb=threading.Barrier(3, timeout=5.0))
    svc = MooncakeStoreService(store, io_subbatch_size=2, io_workers=3)
    try:
        ks, (_b, addrs, sizes) = [f"k{i}" for i in range(6)], _alloc([(b"a", b"b")] * 6)
        # Set replica_num == len(preferred_segments) == len(ks) so accidental
        # key-range slicing of preferred_segments would corrupt replica count.
        groups, segs = [f"g{i}" for i in range(6)], [f"seg-{i}" for i in range(6)]
        cfg: Any = _PybindStyleReplicateConfig() if pybind_style else SimpleNamespace()
        cfg.replica_num, cfg.nof_replica_num, cfg.dfs_replica_num = 6, 1, 2
        cfg.soft_pin_action, cfg.soft_pin_ttl_ms, cfg.with_hard_pin = 2, 5000, True
        cfg.preferred_segment, cfg.prefer_alloc_in_same_node = "owner", True
        cfg.preferred_segments, cfg.preferred_nof_segments = list(segs), ["nof-0"]
        cfg.data_type, cfg.preferred_hca_names = 2, ["mlx5_0"]
        cfg.group_ids = list(groups)
        assert svc.put(ks, addrs, sizes, cfg) == [0] * 6
        assert (cfg.group_ids, cfg.preferred_segments) == (groups, segs)
        by_k = {ck[0]: cc for ck, cc, _ in store.puts}
        for fk, sl in (("k0", slice(0, 2)), ("k2", slice(2, 4)), ("k4", slice(4, 6))):
            sub = by_k[fk]
            assert sub is not cfg and sub.group_ids == groups[sl]
            assert sub.preferred_segments == segs and sub.replica_num == 6
            assert (sub.nof_replica_num, sub.dfs_replica_num) == (1, 2)
            assert (sub.soft_pin_action, sub.soft_pin_ttl_ms) == (2, 5000)
            assert sub.with_hard_pin and sub.prefer_alloc_in_same_node
            assert (sub.preferred_segment, sub.preferred_nof_segments) == (
                "owner",
                ["nof-0"],
            )
            assert (sub.data_type, sub.preferred_hca_names) == (2, ["mlx5_0"])
        store.pb = None
        plain: Any = _PybindStyleReplicateConfig()
        plain.preferred_segments = ["seg-a", "seg-b"]
        plain.replica_num = 2
        assert svc.put(ks, addrs, sizes, plain) == [0] * 6
        assert all(cc is plain for _, cc, _ in store.puts[-3:])
    finally:
        svc.close()


def test_real_mooncake_replicate_config_subbatch_slicing() -> None:
    """Validate `_slice_replicate_config` on real `mooncake.store.ReplicateConfig`."""
    ms = pytest.importorskip("mooncake.store", exc_type=ImportError)
    store = _MemoryStore(pb=threading.Barrier(3, timeout=5.0))
    svc = MooncakeStoreService(store, io_subbatch_size=2, io_workers=3)
    try:
        ks, (_b, addrs, sizes) = [f"k{i}" for i in range(6)], _alloc([(b"a", b"b")] * 6)
        groups, segs = [f"g{i}" for i in range(6)], [f"seg-{i}" for i in range(6)]
        cfg = ms.ReplicateConfig()
        cfg.replica_num = 6
        cfg.nof_replica_num = 1
        cfg.dfs_replica_num = 2
        cfg.soft_pin_action = ms.SoftPinAction.DISABLE
        cfg.soft_pin_ttl_ms = 5000
        cfg.with_hard_pin = True
        cfg.preferred_segments = list(segs)
        cfg.preferred_nof_segments = ["nof-0"]
        cfg.preferred_segment = "owner-seg"
        cfg.prefer_alloc_in_same_node = True
        cfg.data_type = ms.ObjectDataType.TENSOR
        if hasattr(cfg, "preferred_hca_names"):
            cfg.preferred_hca_names = ["mlx5_0"]
        cfg.group_ids = list(groups)

        assert svc.put(ks, addrs, sizes, cfg) == [0] * 6
        by_k = {ck[0]: cc for ck, cc, _ in store.puts}
        pub_fields = [
            name
            for name, member in type(cfg).__dict__.items()
            if not name.startswith("_")
            and isinstance(
                member,
                (property, types.GetSetDescriptorType, types.MemberDescriptorType),
            )
        ]
        assert "group_ids" in pub_fields
        for fk, sl in (("k0", slice(0, 2)), ("k2", slice(2, 4)), ("k4", slice(4, 6))):
            sub = by_k[fk]
            assert isinstance(sub, ms.ReplicateConfig) and sub is not cfg
            for field in pub_fields:
                expected = groups[sl] if field == "group_ids" else getattr(cfg, field)
                assert getattr(sub, field) == expected, f"Mismatch on {field}"

        store.pb = None
        plain = ms.ReplicateConfig()
        plain.replica_num = 2
        plain.preferred_segments = ["seg-0", "seg-1"]
        assert svc.put(ks, addrs, sizes, plain) == [0] * 6
        assert all(cc is plain for _, cc, _ in store.puts[-3:])
    finally:
        svc.close()


@pytest.mark.cpu_test
@pytest.mark.parametrize("op", ["put", "get"])
def test_exception_waits_for_inflight_siblings(op: str) -> None:
    """A failing sub-batch waits for sibling sub-batches before propagating."""
    wave = threading.Barrier(2, timeout=5.0)
    sb2_on, release, sb1_ok, sb2_ok = (threading.Event() for _ in range(4))

    def run(keys: list[str], *_a: Any) -> list[int]:
        if keys[0] == "k0":
            wave.wait()
            raise RuntimeError(f"{op} boom")
        (wave.wait if keys[0] == "k2" else sb2_on.set)()
        assert release.wait(timeout=5.0)
        (sb1_ok if keys[0] == "k2" else sb2_ok).set()
        return [0, 0]

    stub = SimpleNamespace(batch_put_from_multi_buffers=run)
    stub.batch_get_into_multi_buffers = run
    svc = MooncakeStoreService(stub, io_subbatch_size=2, io_workers=2)
    keys, addrs, sizes = [f"k{i}" for i in range(6)], [[i] for i in range(6)], [[8]] * 6
    tail = (None,) if op == "put" else ()
    with ThreadPoolExecutor(1) as caller:
        fut = caller.submit(getattr(svc, op), keys, addrs, sizes, *tail)
        try:
            assert sb2_on.wait(timeout=5.0) and not fut.done()
        finally:
            release.set()
            svc.close()
        with pytest.raises(RuntimeError, match=f"{op} boom"):
            fut.result(timeout=5.0)
    assert sb1_ok.is_set() and sb2_ok.is_set() and svc._io_executor is None


@pytest.mark.cpu_test
def test_connector_wires_io_config(monkeypatch: Any, tmp_path: Any) -> None:
    """Connector/worker wire `io_subbatch_size`/`io_workers` and close cleanly."""
    store = _MemoryStore()
    fake_mod, m_pkg = types.ModuleType("mooncake.store"), types.ModuleType("mooncake")
    fake_mod.__dict__["MooncakeDistributedStore"] = lambda: store
    fake_mod.__dict__["ReplicateConfig"] = _PybindStyleReplicateConfig
    m_pkg.__dict__["store"] = fake_mod
    monkeypatch.setitem(sys.modules, "mooncake", m_pkg)
    monkeypatch.setitem(sys.modules, "mooncake.store", fake_mod)
    _patch_worker_runtime(monkeypatch)
    mc = MooncakeStoreConfig("http://127.0.0.1:8080", "127.0.0.1:50051", "tcp", "")
    monkeypatch.setattr(MooncakeStoreConfig, "load_from_config", lambda: mc)
    d = str(tmp_path)
    hf = OPTConfig(architectures=["OPTForCausalLM"], num_hidden_layers=2)
    monkeypatch.setattr("vllm.config.model.get_config", lambda *_a, **_k: hf)
    m_cfg = vcfg.ModelConfig(d, tokenizer=d, skip_tokenizer_init=True)
    c_cfg = vcfg.CacheConfig(block_size=16, enable_prefix_caching=True)
    c_cfg.kv_cache_layout = "LBNHC"
    s_cfg = vcfg.SchedulerConfig(max_model_len=512, is_encoder_decoder=False)
    cfg = vcfg.VllmConfig(
        model_config=m_cfg,
        cache_config=c_cfg,
        scheduler_config=s_cfg,
        device_config=vcfg.DeviceConfig("cpu"),
        kv_transfer_config=_ktc({"io_subbatch_size": 16, "io_workers": 3}),
    )
    kv = _make_kv_cache_config()
    conn = connector.MooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv)
    try:
        assert conn.connector_worker is not None
        svc = conn.connector_worker.store_service
        assert (svc.io_subbatch_size, svc.io_workers) == (16, 3) and svc._io_executor
    finally:
        conn.shutdown()
    assert conn.connector_worker.store_service._io_executor is None and store.closed
    conn.shutdown()
