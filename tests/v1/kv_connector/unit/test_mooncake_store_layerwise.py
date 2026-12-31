# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for MooncakeStoreConnector stage-grouped layerwise transfer."""

from __future__ import annotations

import ctypes
import itertools
import sys
import threading
import types
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import torch

import vllm.config as vcfg
import vllm.envs as envs
import vllm.v1.core.sched.output as sched_out
from tests.v1.core.utils import new_kv_cache_group
from tests.v1.kv_connector.unit.test_mooncake_store_scheduler import _pool_kv_manager
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import (
    data,
    scheduler,
    worker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layout import (
    RankLocalStoreLayout,
)
from vllm.forward_context import ForwardContext
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheMemory,
    KVCacheTensor,
    KVCacheViews,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
NUM_LAYERS = 6
NUM_BLOCKS = 12
NUM_KV_HEADS = 2
HEAD_SIZE = 8
_LAYERS = [f"layers.{i}.self_attn" for i in range(NUM_LAYERS)]
_NEXT_PORT = itertools.count(19100)
_FWD_CTX = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})


def _rw_ranges(
    buf: bytearray | bytes,
    r_a: Sequence[int],
    r_s: Sequence[int],
    r_o: Sequence[int],
    mask: bytearray | None = None,
) -> int:
    if any(o < 0 or o + s > len(buf) for s, o in zip(r_s, r_o, strict=True)):
        return -1
    for a, s, o in zip(r_a, r_s, r_o, strict=True):
        if mask is not None:
            assert isinstance(buf, bytearray)
            buf[o : o + s] = ctypes.string_at(a, s)
            mask[o : o + s] = b"\x01" * s
        else:
            ctypes.memmove(a, bytes(buf[o : o + s]), s)
    return sum(r_s)


class _InMemoryMooncakeSessionStore:
    """Thread-safe in-memory Mooncake store supporting bulk and Session APIs."""

    def __init__(
        self,
        *,
        fail_put_range_call_idx: int | None = None,
        fail_get_range_call_idx: int | None = None,
        gate_get_range_call: tuple[int, threading.Event, threading.Event] | None = None,
    ) -> None:
        self._committed, self._put_sessions, self._get_sessions = {}, {}, {}
        self.is_exist_calls, self.put_session_start_calls = [], []
        self.put_range_calls, self.put_session_revoke_calls = [], []
        self.get_range_calls, self.get_session_end_calls = [], []
        self.fail_put_range_call_idx, self.fail_get_range_call_idx = (
            fail_put_range_call_idx,
            fail_get_range_call_idx,
        )
        self.gate_get_range_call, self.put_stage_events = gate_get_range_call, {}
        self.put_end_event, self.put_revoke_event = threading.Event(), threading.Event()
        self._lock = threading.Lock()

    def setup(self, *_a: Any, **_kw: Any) -> int:
        return 0

    close = register_buffer = unregister_buffer = setup

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        with self._lock:
            self.is_exist_calls.append(list(keys))
            return [int(k in self._committed) for k in keys]

    def batch_put_from_multi_buffers(
        self, keys: Any, addrs: Any, sizes: Any, _cfg: Any = None
    ) -> list[int]:
        with self._lock:
            for k, r_a, r_s in zip(keys, addrs, sizes, strict=True):
                self._committed[k] = b"".join(
                    ctypes.string_at(a, s) for a, s in zip(r_a, r_s, strict=True)
                )
        self.put_end_event.set()
        return [0] * len(keys)

    def batch_get_into_multi_buffers(self, keys: Any, addrs: Any, sizes: Any) -> Any:
        with self._lock:
            return [
                _rw_ranges(buf, r_a, r_s, list(itertools.accumulate([0, *r_s[:-1]])))
                if (buf := self._committed.get(k)) is not None and sum(r_s) == len(buf)
                else -1
                for k, r_a, r_s in zip(keys, addrs, sizes, strict=True)
            ]

    def batch_put_session_start(self, keys: Any, sizes: Any, _cfg: Any = None) -> Any:
        with self._lock:
            self.put_session_start_calls.append(list(keys))
            return [
                (self._put_sessions.__setitem__(k, (bytearray(sz), bytearray(sz))) or 0)
                if k not in self._put_sessions and sz > 0
                else -1
                for k, sz in zip(keys, sizes, strict=True)
            ]

    def batch_put_from_multi_buffer_ranges(
        self, keys: Any, addrs: Any, sizes: Any, offs: Any
    ) -> list[int]:
        with self._lock:
            idx = len(self.put_range_calls)
            self.put_range_calls.append(list(keys))
            out = (
                [-1] * len(keys)
                if self.fail_put_range_call_idx == idx
                else [
                    -1
                    if (s := self._put_sessions.get(k)) is None
                    else _rw_ranges(s[0], r_a, r_s, r_o, s[1])
                    for k, r_a, r_s, r_o in zip(keys, addrs, sizes, offs, strict=True)
                ]
            )
            ev = self.put_stage_events.get(idx)
        if ev is not None:
            ev.set()
        return out

    def batch_put_session_end(self, keys: list[str]) -> list[int]:
        with self._lock:
            out = [
                (self._committed.__setitem__(k, bytes(s[0])) or 0)
                if (s := self._put_sessions.pop(k, None)) is not None and all(s[1])
                else -1
                for k in keys
            ]
        self.put_end_event.set()
        return out

    def batch_put_session_revoke(self, keys: list[str]) -> list[int]:
        with self._lock:
            self.put_session_revoke_calls.append(list(keys))
            out = [0 if self._put_sessions.pop(k, None) else -1 for k in keys]
        self.put_revoke_event.set()
        return out

    def batch_get_session_start(self, keys: list[str]) -> list[int]:
        with self._lock:
            return [
                (self._get_sessions.__setitem__(k, b) or 0)
                if (b := self._committed.get(k)) is not None
                and k not in self._get_sessions
                else -1
                for k in keys
            ]

    def _get_ranges_impl(
        self, keys: Any, addrs: Any, sizes: Any, offs: Any
    ) -> list[int]:
        with self._lock:
            idx = len(self.get_range_calls)
            self.get_range_calls.append(list(keys))
            gate, fail_idx = self.gate_get_range_call, self.fail_get_range_call_idx
        if gate is not None and gate[0] == idx:
            gate[1].set()
            gate[2].wait(timeout=5.0)
        if fail_idx == idx:
            return [-1] * len(keys)
        with self._lock:
            return [
                -1
                if (b := self._get_sessions.get(k)) is None
                else _rw_ranges(b, r_a, r_s, r_o)
                for k, r_a, r_s, r_o in zip(keys, addrs, sizes, offs, strict=True)
            ]

    batch_get_into_multi_buffer_ranges = _get_ranges_impl

    def batch_get_session_end(self, keys: list[str]) -> list[int]:
        with self._lock:
            self.get_session_end_calls.append(list(keys))
            return [0 if self._get_sessions.pop(k, None) else -1 for k in keys]


class _Legacy0313SessionStore:
    """Store exposing `batch_get_from_multi_buffer_ranges` without `into`."""

    def __init__(self, inner: _InMemoryMooncakeSessionStore) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        if name == "batch_get_into_multi_buffer_ranges":
            raise AttributeError(name)
        if name == "batch_get_from_multi_buffer_ranges":
            return self._inner._get_ranges_impl
        return getattr(self._inner, name)


def _install_store_env(
    monkeypatch: pytest.MonkeyPatch, base_dir: Path, store: Any
) -> Path:
    model_dir = base_dir / "test-llama"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        f'{{"architectures":["LlamaForCausalLM"],"model_type":"llama",'
        f'"hidden_size":{NUM_KV_HEADS * HEAD_SIZE},"intermediate_size":64,'
        f'"num_attention_heads":{NUM_KV_HEADS},"num_key_value_heads":{NUM_KV_HEADS},'
        f'"num_hidden_layers":{NUM_LAYERS},"vocab_size":256,'
        f'"max_position_embeddings":1024}}',
        encoding="utf-8",
    )
    mc_cfg = base_dir / "mooncake.json"
    mc_cfg.write_text(
        '{"metadata_server":"P2PHANDSHAKE","master_server_address":"127.0.0.1:50051",'
        '"global_segment_size":"64MB","local_buffer_size":"64MB",'
        '"protocol":"tcp","device_name":""}',
        encoding="utf-8",
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(mc_cfg))

    @dataclass
    class _FakeRepCfg:
        preferred_segment: str = ""
        group_ids: list[str] = field(default_factory=list)

    fake_store_mod = types.ModuleType("mooncake.store")
    fake_store_mod.__dict__["MooncakeDistributedStore"] = lambda: store
    fake_store_mod.__dict__["ReplicateConfig"] = _FakeRepCfg
    fake_mc_mod = types.ModuleType("mooncake")
    fake_mc_mod.__dict__["store"] = fake_store_mod
    monkeypatch.setitem(sys.modules, "mooncake", fake_mc_mod)
    monkeypatch.setitem(sys.modules, "mooncake.store", fake_store_mod)

    servers: dict[int, Any] = {}

    class _InProcessLookup:
        def __init__(self, first: Any, second: vcfg.VllmConfig | None = None) -> None:
            cfg = first if second is None else second
            assert cfg.kv_transfer_config is not None
            extra = cfg.kv_transfer_config.kv_connector_extra_config
            self._port = int(extra.get("lookup_rpc_port", 0))
            self._is_srv = second is not None
            if self._is_srv:
                servers[self._port] = first

        def lookup(
            self, _rid: str, n_tok: int, hashes: list[Any], non_block: bool = False
        ) -> data.MooncakeLookupResult:
            del non_block
            srv = servers.get(self._port)
            res = srv.lookup(n_tok, hashes) if srv is not None else None
            return data.MooncakeLookupResult(0) if res is None else res

        prefetch = lambda self, *_a: False
        discard = lambda self, _rid: None
        reset = lambda self: True

        def close(self) -> None:
            if self._is_srv:
                servers.pop(self._port, None)

    group = type("_Grp", (), {"world_size": 1, "rank_in_group": 0})()
    monkeypatch.setattr(scheduler, "LookupKeyClient", _InProcessLookup)
    for attr, val in (
        ("LookupKeyServer", _InProcessLookup),
        ("get_tensor_model_parallel_rank", lambda: 0),
        ("get_tensor_model_parallel_world_size", lambda: 1),
        ("get_pcp_group", lambda: group),
        ("get_dcp_group", lambda: group),
        ("get_ip", lambda: "127.0.0.1"),
    ):
        monkeypatch.setattr(worker, attr, val)
    return model_dir


def _make_vllm_config(
    model_dir: Path, *, extra_config: dict[str, Any] | None = None
) -> vcfg.VllmConfig:
    cache_cfg = vcfg.CacheConfig(
        block_size=BLOCK_SIZE,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
    )
    cache_cfg.kv_cache_layout = "LBHNC"
    model_cfg = vcfg.ModelConfig(
        str(model_dir), skip_tokenizer_init=True, dtype="float16", max_model_len=512
    )
    kv_cfg = vcfg.KVTransferConfig(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config=dict(extra_config or {}),
    )
    return vcfg.VllmConfig(
        model_config=model_cfg,
        cache_config=cache_cfg,
        kv_transfer_config=kv_cfg,
        device_config=vcfg.DeviceConfig("cpu"),
    )


def _make_kv_cache_config(
    *, hisparse_host_num_blocks: int | None = None
) -> KVCacheConfig:
    from .utils import as_single_stage

    spec = AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=torch.float16,
    )
    b_bytes = 2 * BLOCK_SIZE * NUM_KV_HEADS * HEAD_SIZE * 2
    tensors = [
        KVCacheTensor(NUM_BLOCKS * b_bytes, [n], NUM_BLOCKS * b_bytes, b_bytes)
        for n in _LAYERS
    ]
    return as_single_stage(
        KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=tensors,
            kv_cache_groups=[new_kv_cache_group(_LAYERS, spec)],
            hisparse_host_num_blocks=hisparse_host_num_blocks,
        )
    )


def _allocate_kv_caches(
    *, outermost: bool = False, seed: int | None = None
) -> dict[str, torch.Tensor]:
    shape = (NUM_BLOCKS, 2, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE)
    if outermost:
        backing = torch.zeros(
            (NUM_BLOCKS, NUM_LAYERS, 2, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE),
            dtype=torch.float16,
        )
        caches = {n: backing[:, idx] for idx, n in enumerate(_LAYERS)}
    else:
        caches = {n: torch.zeros(shape, dtype=torch.float16) for n in _LAYERS}
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        for idx, n in enumerate(_LAYERS):
            vals = torch.randint(1, 1000, shape, generator=gen, dtype=torch.int16)
            caches[n].copy_(vals.to(torch.float16) + float(idx))
    return caches


_SP = SamplingParams(max_tokens=4, temperature=0.0)


def _make_request(req_id: str, token_ids: list[int]) -> Request:
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK_SIZE, sha256)
    return Request(
        req_id, token_ids, sampling_params=_SP, pooling_params=None, block_hasher=hasher
    )


def _sched_output(
    new_items: Sequence[tuple[Request, list[int], int, int]] = (),
    *,
    cached: sched_out.CachedRequestData | None = None,
    cached_sched: tuple[str, list[int], int] | None = None,
) -> sched_out.SchedulerOutput:
    new_reqs: list[sched_out.NewRequestData] = []
    num_sched: dict[str, int] = {}
    tables: dict[str, tuple[list[int], ...]] = {}
    for req, blks, n_comp, n_sc in new_items:
        req.num_computed_tokens = n_comp
        new_reqs.append(
            sched_out.NewRequestData.from_request(
                req, (list(blks),), list(req.prompt_token_ids)
            )
        )
        num_sched[req.request_id], tables[req.request_id] = n_sc, (list(blks),)
    if cached_sched is not None:
        rid, blks, n_sc = cached_sched
        num_sched[rid], tables[rid] = n_sc, (list(blks),)
    state = (
        sched_out.KVConnectorBlockState(set(tables), tables.__getitem__, {})
        if tables
        else None
    )
    empty_c = cached or sched_out.CachedRequestData.make_empty()
    return sched_out.SchedulerOutput(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=empty_c,
        num_scheduled_tokens=num_sched,
        total_num_scheduled_tokens=sum(num_sched.values()),
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        kv_connector_block_state=state,
    )


@dataclass
class _ConnectorPair:
    cfg: vcfg.VllmConfig
    sched: MooncakeStoreConnector
    worker: MooncakeStoreConnector
    pool: BlockPool
    caches: dict[str, torch.Tensor]

    @property
    def layout(self) -> Any:
        assert self.worker.connector_worker is not None
        return self.worker.connector_worker.token_dbs[0].store_layout

    def blocks(self, ids: Sequence[int]) -> KVCacheBlocks:
        return KVCacheBlocks(tuple([[self.pool.blocks[b] for b in ids]]))

    def seed_blocks(
        self,
        store: _InMemoryMooncakeSessionStore,
        req: Request,
        src: dict[str, torch.Tensor] | None = None,
    ) -> None:
        bufs = src or self.caches
        for idx, blk in enumerate((1, 2)):
            key = self.layout.key_for(0, req.block_hashes[idx])
            store._committed[key] = b"".join(
                bufs[n][blk].numpy().tobytes() for n in _LAYERS
            )

    def schedule_new(
        self, items: Sequence[tuple[Request, list[int], int]]
    ) -> tuple[Any, list[tuple[int, bool]]]:
        matches: list[tuple[int, bool]] = []
        step_items: list[tuple[Request, list[int], int, int]] = []
        for req, blks, n_sched in items:
            matched, is_async = self.sched.get_num_new_matched_tokens(req, 0)
            matches.append((matched, is_async))
            self.sched.update_state_after_alloc(req, self.blocks(blks), matched)
            step_items.append((req, blks, matched, n_sched))
        return self.sched.build_connector_meta(_sched_output(step_items)), matches

    def run_layers(self, names: Sequence[str] = _LAYERS, *, save: bool = True) -> None:
        dummy: Any = None
        for name in names:
            self.worker.wait_for_layer_load(name)
            if save:
                self.worker.save_kv_layer(name, self.caches[name], dummy)

    def run_forward(self, meta: Any, *, load: bool = True, save: bool = True) -> None:
        self.worker.bind_connector_metadata(meta)
        if load:
            self.worker.start_load_kv(_FWD_CTX)
        self.run_layers(save=save)
        self.worker.wait_for_save()

    def drain_save(self, done_ev: threading.Event) -> data.MooncakeStoreWorkerMetadata:
        assert done_ev.wait(timeout=5.0)
        assert self.worker.connector_worker is not None
        assert self.worker.connector_worker.kv_send_thread is not None
        self.worker.connector_worker.kv_send_thread.request_queue.join()
        worker_meta = self.worker.build_connector_worker_meta()
        self.worker.clear_connector_metadata()
        assert isinstance(worker_meta, data.MooncakeStoreWorkerMetadata)
        self.sched.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=worker_meta)
        )
        return worker_meta


@contextmanager
def _open_pair(
    model_dir: Path,
    *,
    use_layerwise: bool = True,
    interval: int = 2,
    extra: dict[str, Any] | None = None,
    outermost: bool = False,
    seed: int | None = None,
) -> Generator[_ConnectorPair]:
    kv_cfg = _make_kv_cache_config()
    cfg_extra: dict[str, Any] = {
        "use_layerwise": use_layerwise,
        "lookup_rpc_port": next(_NEXT_PORT),
    }
    if use_layerwise:
        cfg_extra["layerwise_transfer_interval"] = interval
        cfg_extra["layerwise_prefetch_stages"] = 2
    if extra:
        cfg_extra.update(extra)
    cfg = _make_vllm_config(model_dir, extra_config=cfg_extra)
    worker = MooncakeStoreConnector(cfg, KVConnectorRole.WORKER, kv_cache_config=kv_cfg)
    sched = MooncakeStoreConnector(
        cfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg
    )
    try:
        pool = BlockPool(NUM_BLOCKS, enable_caching=True, hash_block_size=BLOCK_SIZE)
        sched.bind_gpu_block_pool(pool)
        sched.bind_kv_cache_manager(_pool_kv_manager(pool))
        caches = _allocate_kv_caches(outermost=outermost, seed=seed)
        memory = KVCacheMemory((), (tuple(caches.values()),), (), {})
        worker.register_kv_caches(KVCacheViews(caches, memory, ()))
        yield _ConnectorPair(cfg, sched, worker, pool, caches)
    finally:
        if sched.connector_scheduler is not None:
            sched.connector_scheduler.client.close()
        if worker.connector_worker and worker.connector_worker.lookup_server:
            worker.connector_worker.lookup_server.close()
        worker.shutdown()


def test_requires_piecewise_and_config_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify PIECEWISE CUDA graph hook, strict config validation, and sync load."""
    store = _InMemoryMooncakeSessionStore()
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    kv_cfg = _make_kv_cache_config()

    assert not MooncakeStoreConnector.requires_piecewise_for_cudagraph({})
    assert not MooncakeStoreConnector.requires_piecewise_for_cudagraph(
        {"use_layerwise": False}
    )
    assert MooncakeStoreConnector.requires_piecewise_for_cudagraph(
        {"use_layerwise": True}
    )

    lw_on = {"use_layerwise": True}
    for bad_extra in (
        {"use_layerwise": "true"},
        {"use_layerwise": 1},
        {**lw_on, "layerwise_transfer_interval": 0},
        {**lw_on, "layerwise_transfer_interval": -1},
        {**lw_on, "layerwise_transfer_interval": True},
        {**lw_on, "layerwise_prefetch_stages": 0},
        {**lw_on, "layerwise_prefetch_stages": False},
        {**lw_on, "store_tp_size": 2},
        {**lw_on, "enable_store_tp_lcm": True, "prefill_tp_sizes": [2]},
    ):
        with pytest.raises(ValueError):
            MooncakeStoreConnector(
                _make_vllm_config(model_dir, extra_config=bad_extra),
                KVConnectorRole.SCHEDULER,
                kv_cache_config=kv_cfg,
            )

    lw_cfg = _make_vllm_config(model_dir, extra_config=lw_on)
    with pytest.raises(ValueError, match="HiSparse"):
        hs_cfg = _make_kv_cache_config(hisparse_host_num_blocks=4)
        MooncakeStoreConnector(
            lw_cfg, KVConnectorRole.SCHEDULER, kv_cache_config=hs_cfg
        )
    full_cfg = _make_vllm_config(model_dir, extra_config=lw_on)
    full_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    with pytest.raises(ValueError, match="CUDA graph"):
        MooncakeStoreConnector(
            full_cfg, KVConnectorRole.SCHEDULER, kv_cache_config=kv_cfg
        )

    with _open_pair(model_dir, extra={"load_async": True}, seed=7) as pair:
        assert pair.sched.connector_scheduler is not None
        assert pair.worker.connector_worker is not None
        assert not pair.sched.connector_scheduler.load_async
        assert not pair.worker.connector_worker.load_async

        req = _make_request("req-sync-check", list(range(40)))
        for chunk_idx in range(2):
            for shard_id in pair.layout.local_shard_ids:
                key = pair.layout.key_for(shard_id, req.block_hashes[chunk_idx])
                addrs, sizes, _ = pair.layout.prepare_values(
                    [(0, BLOCK_SIZE)], [chunk_idx + 1], [shard_id]
                )
                store.batch_put_from_multi_buffers([key], addrs, sizes)
        assert pair.sched.get_num_new_matched_tokens(req, 0) == (32, False)


@pytest.mark.parametrize("block_outermost", [False, True], ids=["per_layer", "shared"])
@pytest.mark.parametrize("store_pp_size", [None, 2], ids=["pp_range1", "pp_range2"])
def test_layerwise_put_to_bulk_get_and_bulk_put_to_layerwise_get(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    block_outermost: bool,
    store_pp_size: int | None,
) -> None:
    """Verify O(M) key parity and byte-exact round-trip in both directions."""
    s0_done, s1_done = threading.Event(), threading.Event()
    store = _InMemoryMooncakeSessionStore()
    store.put_stage_events = {0: s0_done, 1: s1_done}
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    base = {"store_pp_size": store_pp_size} if store_pp_size is not None else {}

    with (
        _open_pair(model_dir, extra=base, outermost=block_outermost, seed=101) as lw,
        _open_pair(
            model_dir, use_layerwise=False, extra=base, outermost=block_outermost
        ) as bulk,
    ):
        lw_layout, bulk_layout = lw.layout, bulk.layout
        assert isinstance(lw_layout, RankLocalStoreLayout)
        for sid in lw_layout.local_shard_ids:
            b_a, b_s, _ = lw_layout.prepare_values([(0, BLOCK_SIZE)], [1], [sid])
            l_a, l_s, l_o, _ = lw_layout.prepare_layer_values(
                [(0, BLOCK_SIZE)], [1], [sid], _LAYERS
            )
            assert (l_a, l_s, l_o[0][0]) == (b_a, b_s, 0)
            assert sum(l_s[0]) == lw_layout.shard_object_size(sid)

        tokens_a = list(range(10, 50))
        req_a = _make_request("req-lw-put", tokens_a)
        meta_a, matches_a = lw.schedule_new([(req_a, [1, 2, 3], 40)])
        assert matches_a == [(0, False)]

        expected_keys = [
            bulk_layout.key_for(sid, req_a.block_hashes[idx])
            for idx in range(2)
            for sid in bulk_layout.local_shard_ids
        ]
        assert len(expected_keys) == 2 * (2 if store_pp_size == 2 else 1)

        lw.worker.bind_connector_metadata(meta_a)
        for stage_names, stage_ev in ((_LAYERS[:2], s0_done), (_LAYERS[2:4], s1_done)):
            lw.run_layers(stage_names)
            assert stage_ev.wait(timeout=5.0)
            assert store.batch_is_exist(expected_keys) == [0] * len(expected_keys)
        lw.run_layers(_LAYERS[4:])
        lw.worker.wait_for_save()
        assert store.put_end_event.wait(timeout=5.0)
        lw.worker.clear_connector_metadata()
        assert not store._put_sessions and set(store._committed) == set(expected_keys)
        assert store.batch_is_exist(expected_keys) == [1] * len(expected_keys)

        req_b = _make_request("req-bulk-get", tokens_a)
        assert bulk.sched.get_num_new_matched_tokens(req_b, 0) == (32, True)
        bulk.sched.update_state_after_alloc(req_b, bulk.blocks([5, 6]), 32)
        bulk.worker.bind_connector_metadata(
            bulk.sched.build_connector_meta(_sched_output())
        )
        bulk.worker.start_load_kv(_FWD_CTX)
        assert bulk.worker.connector_worker is not None
        for rt in bulk.worker.connector_worker.kv_recv_threads:
            rt.request_queue.join()
        bulk.worker.clear_connector_metadata()
        for name in _LAYERS:
            assert torch.equal(bulk.caches[name][5:7], lw.caches[name][1:3])

        store._committed.clear()
        store.put_end_event.clear()
        bulk_src = _allocate_kv_caches(outermost=block_outermost, seed=202)
        for name in _LAYERS:
            bulk.caches[name][7:10].copy_(bulk_src[name][7:10])
            lw.caches[name].zero_()

        tokens_c = list(range(100, 140))
        req_c = _make_request("req-bulk-put", tokens_c)
        meta_c, matches_c = bulk.schedule_new([(req_c, [7, 8, 9], 40)])
        assert matches_c[0][0] == 0
        assert isinstance(meta_c, data.MooncakeStoreConnectorMetadata)
        assert bulk.worker.connector_worker.kv_send_thread is not None
        for req_meta in meta_c.requests:
            if req_meta.can_save:
                req_meta.current_event = None
                bulk.worker.connector_worker.kv_send_thread.add_request(req_meta)
        assert store.put_end_event.wait(timeout=5.0)
        bulk.worker.connector_worker.kv_send_thread.request_queue.join()

        req_d = _make_request("req-lw-get", tokens_c)
        meta_d, matches_d = lw.schedule_new([(req_d, [2, 4, 10], 8)])
        assert matches_d == [(32, False)]
        lw.worker.bind_connector_metadata(meta_d)
        lw.worker.start_load_kv(_FWD_CTX)
        for stage_idx in range(3):
            first, second = _LAYERS[stage_idx * 2], _LAYERS[stage_idx * 2 + 1]
            lw.worker.wait_for_layer_load(first)
            for layer_name in (first, second):
                assert torch.equal(lw.caches[layer_name][2], bulk.caches[layer_name][7])
                assert torch.equal(lw.caches[layer_name][4], bulk.caches[layer_name][8])
            lw.worker.wait_for_layer_load(second)
        lw.worker.wait_for_save()
        assert not store._get_sessions and len(store.get_session_end_calls) >= 1
        assert lw.worker.get_block_ids_with_load_errors() == set()
        lw.worker.clear_connector_metadata()


@pytest.mark.parametrize(
    "start_load_after_wait_for_save",
    [False, True],
    ids=["post_forward_order", "after_wait_for_save"],
)
def test_cold_save_v2_model_runner_ordering_retires_store_job_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    start_load_after_wait_for_save: bool,
) -> None:
    """Cold prefill saves stage-by-stage when start_load_kv runs after forward."""
    store = _InMemoryMooncakeSessionStore()
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    with _open_pair(model_dir, seed=303) as pair:
        req = _make_request("req-v2-cold", list(range(32)))
        meta, matches = pair.schedule_new([(req, [1, 2], 32)])
        assert matches == [(0, False)]
        assert pair.sched.has_pending_push_work() is True

        pair.worker.bind_connector_metadata(meta)
        pair.run_layers()
        calls = (
            (pair.worker.wait_for_save, lambda: pair.worker.start_load_kv(_FWD_CTX))
            if start_load_after_wait_for_save
            else (
                lambda: pair.worker.start_load_kv(_FWD_CTX),
                pair.worker.wait_for_save,
            )
        )
        for fn in calls:
            fn()
        pair.drain_save(store.put_end_event)
        assert not pair.sched.has_pending_push_work()
        assert len(store.put_range_calls) == 3 and len(store._committed) == 2


def test_multi_request_shared_prefix_dedup_and_existing_key_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shared prefix blocks open one session per missing key and skip existing."""
    store = _InMemoryMooncakeSessionStore()
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    no_lookup = {"enable_lookup": False}
    with _open_pair(model_dir, interval=3, extra=no_lookup, seed=404) as pair:
        shared_prefix = list(range(50, 82))
        req_a = _make_request("req-a", shared_prefix + list(range(100, 116)))
        req_b = _make_request("req-b", shared_prefix + list(range(200, 216)))
        k0, k1, k2a = (pair.layout.key_for(0, req_a.block_hashes[i]) for i in range(3))
        k2b = pair.layout.key_for(0, req_b.block_hashes[2])
        addrs0, sizes0, _ = pair.layout.prepare_values([(0, BLOCK_SIZE)], [1], [0])
        store.batch_put_from_multi_buffers([k0], addrs0, sizes0)
        store.put_end_event.clear()

        meta, _ = pair.schedule_new([(req_a, [1, 2, 3], 48), (req_b, [1, 2, 4], 48)])
        assert isinstance(meta, data.MooncakeStoreConnectorMetadata)
        assert sum(r.can_save for r in meta.requests) == 2
        pair.run_forward(meta, load=False, save=True)
        assert len(pair.drain_save(store.put_end_event).completed_saves) == 2
        assert not pair.sched.has_pending_push_work()
        started = [k for call in store.put_session_start_calls for k in call]
        assert k0 not in started and sorted(started) == sorted([k1, k2a, k2b])


def test_put_range_failure_revokes_session_and_retries_next_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failed put range revokes uncommitted key, retires job, and retries."""
    store = _InMemoryMooncakeSessionStore(fail_put_range_call_idx=1)
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    with _open_pair(model_dir, extra={"save_decode_cache": True}, seed=505) as pair:
        req = _make_request("req-put-fail", list(range(32)))
        blocks = [1, 2]
        meta1, _ = pair.schedule_new([(req, blocks, 16)])
        pair.run_forward(meta1, load=False, save=True)
        pair.drain_save(store.put_revoke_event)

        assert len(store.put_session_revoke_calls) == 1
        assert not store._put_sessions and store._committed == {}
        assert not pair.sched.has_pending_push_work()

        store.fail_put_range_call_idx = None
        store.put_end_event.clear()
        cached = sched_out.CachedRequestData([req.request_id], [[]], [None], [16], [0])
        meta2 = pair.sched.build_connector_meta(
            _sched_output(cached=cached, cached_sched=(req.request_id, blocks, 16))
        )
        pair.run_forward(meta2, load=False, save=True)
        pair.drain_save(store.put_end_event)
        assert len(store._committed) == 2


@pytest.mark.parametrize("use_legacy_0313", [False, True], ids=["v0314", "v0313"])
def test_get_range_failure_and_legacy_0313_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_legacy_0313: bool
) -> None:
    """Verify 0.3.13 fallback works and failed range GET reports invalid blocks."""
    raw_store = _InMemoryMooncakeSessionStore()
    exposed: Any = _Legacy0313SessionStore(raw_store) if use_legacy_0313 else raw_store
    model_dir = _install_store_env(monkeypatch, tmp_path, exposed)
    with _open_pair(model_dir) as pair:
        src_caches = _allocate_kv_caches(seed=606)
        tokens = list(range(20, 60))
        req_ok = _make_request("req-get-ok", tokens)
        pair.seed_blocks(raw_store, req_ok, src_caches)

        meta_ok, matches_ok = pair.schedule_new([(req_ok, [3, 4, 5], 8)])
        assert matches_ok[0][0] == 32
        pair.run_forward(meta_ok, load=True, save=False)
        assert not pair.worker.get_block_ids_with_load_errors()
        assert not raw_store._get_sessions
        for name in _LAYERS:
            assert torch.equal(pair.caches[name][3:5], src_caches[name][1:3])
        pair.worker.clear_connector_metadata()

        raw_store.fail_get_range_call_idx = len(raw_store.get_range_calls) + 1
        req_fail = _make_request("req-get-fail", tokens)
        meta_fail, matches_f = pair.schedule_new([(req_fail, [6, 7, 8], 8)])
        assert matches_f[0][0] == 32
        pair.run_forward(meta_fail, load=True, save=False)

        assert pair.worker.get_block_ids_with_load_errors() == {6, 7}
        assert "req-get-fail" in pair.worker.get_transfer_results(set()).failed_recving
        assert not raw_store._get_sessions
        pair.worker.clear_connector_metadata()


def test_wait_for_layer_load_timeout_records_errors_and_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hanging stage load must record invalid blocks and raise RuntimeError."""
    entered_s1, release_s1 = threading.Event(), threading.Event()
    store = _InMemoryMooncakeSessionStore(
        gate_get_range_call=(1, entered_s1, release_s1)
    )
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    monkeypatch.setattr(envs, "VLLM_MOONCAKE_CONNECTOR_TIMEOUT", 0.05)

    with _open_pair(model_dir, seed=707) as pair:
        req = _make_request("req-timeout", list(range(70, 110)))
        pair.seed_blocks(store, req)
        meta, matches = pair.schedule_new([(req, [8, 9, 10], 8)])
        assert matches[0][0] == 32
        pair.worker.bind_connector_metadata(meta)
        pair.worker.start_load_kv(_FWD_CTX)
        try:
            pair.worker.wait_for_layer_load(_LAYERS[0])
            pair.worker.wait_for_layer_load(_LAYERS[1])
            assert entered_s1.wait(timeout=5.0)
            with pytest.raises(RuntimeError, match="Timed out waiting for Mooncake"):
                pair.worker.wait_for_layer_load(_LAYERS[2])
            assert pair.worker.get_block_ids_with_load_errors() == {8, 9}
            failed = pair.worker.get_transfer_results(set()).failed_recving
            assert "req-timeout" in failed
        finally:
            release_s1.set()
            pair.worker.clear_connector_metadata()


def test_sync_load_and_new_block_save_in_same_step_and_tainted_load_revokes_put(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sync load + new prefill block saves in one step; load error revokes put."""
    store = _InMemoryMooncakeSessionStore()
    model_dir = _install_store_env(monkeypatch, tmp_path, store)
    with _open_pair(model_dir, seed=808) as pair:
        req_clean = _make_request("req-mixed-clean", list(range(120, 172)))
        pair.seed_blocks(store, req_clean)
        key_block2_clean = pair.layout.key_for(0, req_clean.block_hashes[2])

        meta_clean, matches = pair.schedule_new([(req_clean, [4, 5, 6, 7], 20)])
        assert matches == [(32, False)]
        pair.run_forward(meta_clean, load=True, save=True)
        pair.drain_save(store.put_end_event)
        assert key_block2_clean in store._committed
        assert store.is_exist_calls[-1] == [key_block2_clean]

        req_t = _make_request(
            "req-mixed-tainted", list(range(120, 152)) + list(range(220, 240))
        )
        key_b2_t = pair.layout.key_for(0, req_t.block_hashes[2])
        store.fail_get_range_call_idx = len(store.get_range_calls) + 1
        store.put_revoke_event.clear()
        meta_t, matches_t = pair.schedule_new([(req_t, [8, 9, 10, 11], 20)])
        assert matches_t[0][0] == 32
        pair.run_forward(meta_t, load=True, save=True)
        pair.drain_save(store.put_revoke_event)
        assert key_b2_t not in store._committed
        assert pair.worker.get_block_ids_with_load_errors() == {8, 9}
        assert not pair.sched.has_pending_push_work()
