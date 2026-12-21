# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cross-process HiSparse host mappings, with CPU-only registration."""

import mmap
import multiprocessing as mp
import weakref
from contextlib import closing, contextmanager
from copy import copy
from dataclasses import replace
from functools import partial

import pytest
import torch

from vllm.platforms.interface import Platform, PlatformEnum
from vllm.v1.hisparse import backend as backend_module
from vllm.v1.hisparse.backend import HiSparseBackend
from vllm.v1.hisparse.host_mapping import (
    HiSparseHostLayout,
    HiSparseHostPoolSession,
    HostMappingCleanupError,
    open_mmap_host_pool,
)
from vllm.v1.kv_cache_interface import (
    HiSparseHotPageSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheTensor,
    MLAAttentionSpec,
)

PAGE = mmap.PAGESIZE


class _CPUPlatform(Platform):
    _enum = PlatformEnum.CPU

    @classmethod
    def get_hisparse_backend_cls(cls):
        return f"{__name__}._CPUBackend"


class _CPUBackend(HiSparseBackend):
    def __init__(self, fail_at=None):
        self.pins = []
        self.fail_at = fail_at
        self.fail_unpin = False

    def check_available(self):
        pass

    def create_cache_ops(self, runtime):
        return torch.ops._C_cache_ops

    def pin_tensor(self, tensor):
        if len(self.pins) == self.fail_at:
            raise RuntimeError("registration failed")
        self.pins.append(tensor.data_ptr())

    def unpin_tensor(self, tensor):
        if self.fail_unpin:
            raise RuntimeError("unregistration failed")
        assert self.pins.pop() == tensor.data_ptr()

    def open_dp_host_pool(self, *, session, layout, kv_transfer_config):
        ranges = ((0, layout.storage_bytes),)
        return open_mmap_host_pool(
            session, layout, backend=self, registration_ranges=ranges
        )


def _transfer():
    from vllm.config import KVTransferConfig

    return KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={"host_pool_gib": 1},
    )


def _config(names=("a", "b"), dtype=torch.float16, topk=None):
    from vllm.v1.core.single_type_kv_cache_manager import HiSparseHostManager

    spec = MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=PAGE // 128,
        dtype=dtype,
        max_tp_shards=1,
        topk_buffer_width=topk,
    )
    group = KVCacheGroup.from_layers(
        {name: HiSparseHostManager.layer_config(spec) for name in names},
        host_resident=True,
    )
    tensor = KVCacheTensor(
        size=len(names) * PAGE,
        layers=list(names),
        layer_stride=PAGE,
        block_stride=spec.page_size_bytes,
        host_resident=True,
    )
    return KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[tensor],
        kv_cache_groups=[group],
        hisparse_host_num_blocks=4,
        hisparse_host_block_stride=len(names) * spec.page_size_bytes,
    )


def _layout(config, layout=KVCacheLayout.LBNHC, kernel_block_size=16):
    return HiSparseHostLayout.from_config(
        config,
        config.kv_cache_tensors[0].size,
        config.segments(layout),
        config.layer_spans(layout),
        layout=layout,
        kernel_block_size=kernel_block_size,
    )


def _peer_update(session):
    # Reverse spec insertion order but keep both layers at their original offsets.
    config = _config(("b", "a"))
    config.kv_cache_tensors[0].layers.reverse()
    layout = _layout(config)
    with closing(open_mmap_host_pool(session, layout, backend=_CPUBackend())) as peer:
        for layer, (name, (segment,)) in enumerate(layout.layer_spans):
            assert name == ("a", "b")[layer]
            start = segment.offset + 3 * segment.block_stride
            assert (peer.registered[start : start + segment.length] == 10 + layer).all()
            peer.registered[start : start + segment.length].fill_(20 + layer)


def test_dp_host_mapping_shares_pages_and_survives_peer_exit(tmp_path):
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    backend = _CPUBackend()
    with closing(open_mmap_host_pool(session, layout, backend=backend)) as mapping:
        expected = torch.zeros(layout.storage_bytes, dtype=torch.int8)
        # Check the last block independently of the peer's span calculation.
        for i in range(2):
            start = i * PAGE + 3 * PAGE // 4
            mapping.registered[start : (i + 1) * PAGE].fill_(10 + i)
            expected[start : (i + 1) * PAGE].fill_(20 + i)
        proc = mp.get_context("spawn").Process(
            target=_peer_update, args=(replace(session, dp_rank=1),)
        )
        proc.start()
        try:
            proc.join(timeout=120)
            assert proc.exitcode == 0
        finally:
            if proc.is_alive():
                proc.terminate()
                proc.join()
        assert torch.equal(mapping.registered, expected)
    assert not backend.pins
    other = _layout(_config(topk=8))
    with closing(open_mmap_host_pool(session, other, backend=backend)) as late:
        assert torch.equal(late.registered, expected)


@pytest.mark.parametrize(
    "change", ["order", "dtype", "layout", "kernel", "dp_size", "backing"]
)
def test_dp_host_mapping_rejects_same_size_mismatch(tmp_path, change):
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    backend = _CPUBackend()
    open_mmap_host_pool(session, layout, backend=backend).close()
    if change == "order":
        swapped = _config()
        swapped.kv_cache_tensors[0].layers.reverse()
        layout = _layout(swapped)
    elif change == "dtype":
        layout = _layout(_config(dtype=torch.bfloat16))
    elif change == "layout":
        layout = _layout(_config(), layout=KVCacheLayout.LBHNC)
    elif change == "kernel":
        layout = _layout(_config(), kernel_block_size=8)
    elif change == "dp_size":
        session = replace(session, dp_size=3)
    else:
        path = tmp_path / "main_kv.mmap"
        path.rename(tmp_path / "original")
        path.write_bytes(bytes(layout.storage_bytes))
    with pytest.raises(ValueError, match="mismatch"):
        open_mmap_host_pool(replace(session, dp_rank=1), layout, backend=backend)
    assert not backend.pins


def test_dp_creation_retries_after_partial_manifest_write(tmp_path, monkeypatch):
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    backend = _CPUBackend()
    path = tmp_path / "main_kv.layout"
    original_open = type(path).open

    def fail_write(file, *args, **kwargs):
        stream = original_open(file, *args, **kwargs)
        if file == path:
            write = stream.write

            def partial_write(data):
                write(data[:1])
                raise OSError("manifest full")

            stream.write = partial_write
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(type(path), "open", fail_write)
        with pytest.raises(OSError, match="manifest full"):
            open_mmap_host_pool(session, layout, backend=backend)
    assert not (tmp_path / "main_kv.mmap").exists()
    with closing(open_mmap_host_pool(session, layout, backend=backend)) as mapping:
        assert mapping.registered.numel() == layout.storage_bytes


def test_dp_cuda_registration_is_opt_in_and_launch_scoped(tmp_path, monkeypatch):
    from vllm.utils import host_memory

    class CudaPlatform(Platform):
        _enum = PlatformEnum.CUDA

    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    monkeypatch.setattr(backend_module, "current_platform", _CPUPlatform())
    cuda = backend_module.CUDAHiSparseBackend()
    registrar = _CPUBackend()
    monkeypatch.setattr(cuda, "pin_tensor", registrar.pin_tensor)
    monkeypatch.setattr(cuda, "unpin_tensor", registrar.unpin_tensor)
    kwargs = dict(layout=layout, kv_transfer_config=_transfer())
    for impl in (HiSparseBackend(), cuda):
        with pytest.raises(NotImplementedError):
            impl.open_dp_host_pool(session=session, **kwargs)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(backend_module, "current_platform", CudaPlatform())
    monkeypatch.setattr(
        host_memory,
        "host_registration_ranges",
        partial(host_memory.host_registration_ranges, max_chunk_bytes=PAGE),
    )
    other = tmp_path / "other"
    other.mkdir()
    with closing(cuda.open_dp_host_pool(session=session, **kwargs)) as a:
        a.registered[PAGE] = 19
        second = replace(session, directory=str(other))
        with closing(cuda.open_dp_host_pool(session=second, **kwargs)) as b:
            ranges = a.registration_tensors + b.registration_tensors
            assert [t.nbytes for t in ranges] == [PAGE] * 4
            assert [t.data_ptr() for t in ranges] == registrar.pins
            assert b.registered[PAGE] == 0
            del ranges
    assert not registrar.pins


def test_dp_partial_registration_leaves_peer_mapping_live(tmp_path):
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    backend = _CPUBackend(fail_at=1)
    with closing(open_mmap_host_pool(session, layout, backend=_CPUBackend())) as owner:
        owner.registered[PAGE] = 17
        with pytest.raises(RuntimeError, match="registration failed"):
            open_mmap_host_pool(
                replace(session, dp_rank=1),
                layout,
                backend=backend,
                registration_ranges=((0, PAGE), (PAGE, layout.storage_bytes)),
            )
        assert not backend.pins
        assert owner.registered[PAGE] == 17
        with closing(open_mmap_host_pool(session, layout, backend=backend)) as retry:
            assert retry.registered[PAGE] == 17


def test_dp_rollback_retries_only_live_registrations(tmp_path):
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    layout = _layout(_config())
    backend = _CPUBackend(fail_at=1)
    backend.fail_unpin = True
    with pytest.raises(HostMappingCleanupError, match="unregistration failed") as err:
        open_mmap_host_pool(
            session,
            layout,
            backend=backend,
            registration_ranges=((0, PAGE), (PAGE, layout.storage_bytes)),
        )
    mapping = err.value.mapping
    del err
    assert backend.pins == [mapping.registered.data_ptr()]
    # A failed rollback must leave the backend usable by another launch.
    other = tmp_path / "other"
    other.mkdir()
    backend.fail_at = None
    session = replace(session, directory=str(other))
    with closing(open_mmap_host_pool(session, layout, backend=backend)) as live:
        assert backend.pins[-1] == live.registered.data_ptr()
        backend.fail_unpin = False
    assert backend.pins == [mapping.registered.data_ptr()]
    mapping.close()
    mapping.close()
    assert not backend.pins


def test_dp_last_page_must_fit_view_even_when_storage_has_padding():
    config = _config()
    config.hisparse_host_block_stride = PAGE
    config.kv_cache_tensors[0].offset += 16
    with pytest.raises(ValueError, match="host page range"):
        _layout(config)


def test_dp_mapping_rounds_only_the_tail_of_a_tp1_plan(tmp_path):
    config = _config(names=("a",))
    config.hisparse_host_num_blocks = 3
    config.kv_cache_tensors[0].size = 3 * PAGE // 4
    layout = _layout(config)
    assert layout.storage_bytes == PAGE
    assert layout.view_bytes == 3 * PAGE // 4
    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    with closing(open_mmap_host_pool(session, layout, backend=_CPUBackend())) as m:
        assert m.registered.numel() == PAGE


@contextmanager
def _cpu_worker(monkeypatch):
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
        HiSparseConnectorWorker,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        HiSparseDeviceManager,
        HiSparseHotManager,
    )
    from vllm.v1.hisparse import binding, runtime
    from vllm.v1.worker.cpu.block_table import CPUBlockTables

    # The CPU-only torch build has no pinned allocator for staging buffers.
    empty = torch.empty

    def cpu_empty(*args, pin_memory=False, **kwargs):
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(runtime, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(backend_module, "current_platform", _CPUPlatform())
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"))
    cfg.kv_transfer_config = _transfer()
    cfg.cache_config.kv_cache_layout = "BLNHC"
    config = _config(("a",))
    page = PAGE // 4
    for suffix, spec, manager in (
        ("device", HiSparsePageSpec, HiSparseDeviceManager.config()),
        ("hot", HiSparseHotPageSpec, HiSparseHotManager.config(blocks_per_request=1)),
    ):
        name = f"a.hisparse_{suffix}"
        layer = KVCacheLayerConfig(manager, spec(block_size=16, page_size=page))
        config.kv_cache_groups.append(KVCacheGroup.from_layers({name: layer}))
        config.kv_cache_tensors.append(KVCacheTensor(page, [name], page, page))
    device = torch.device("cpu")
    nreq = cfg.scheduler_config.max_num_seqs
    resolved = runtime.ResolvedHiSparseConfig(1, 16, 1)
    context = cfg.compilation_config.static_forward_context
    for name, target in (("a", None), ("reader", "a")):
        attention = torch.nn.Module()
        attention.is_draft_layer = False
        attention.kv_sharing_target_layer_name = target
        state = runtime.HiSparseRuntime(
            resolved, nreq, PAGE // 128, torch.float16, device
        )
        attention.hisparse_cache = runtime.HiSparseCacheHandle(state)
        context[name] = attention
    sizes = [16] * 3
    init = partial(
        binding.init_hisparse_kv_cache,
        config,
        device,
        kernel_block_sizes=sizes,
        vllm_config=cfg,
        forward_context=context,
        block_tables=CPUBlockTables(sizes, nreq, 16, [4] * 3, device),
    )
    try:
        yield HiSparseConnectorWorker(cfg, config), init
    finally:
        runtime.drop_hisparse_host_pool(cfg)


def test_dp_binding_reuses_only_the_same_launch_and_layout(tmp_path, monkeypatch):
    from vllm.v1.hisparse.binding import unbind_hisparse_caches

    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    with _cpu_worker(monkeypatch) as (worker, init):
        cfg = worker.vllm_config

        def reject_parallel(key):
            other = copy(cfg)
            other.parallel_config = copy(cfg.parallel_config)
            setattr(other.parallel_config, key, 2)
            with pytest.raises(NotImplementedError, match="TP=PCP"):
                init(host_pool_session=session, vllm_config=other)

        for axis in ("tensor", "prefill_context", "pipeline", "decode_context"):
            reject_parallel(f"{axis}_parallel_size")
        other = copy(cfg)
        other.kv_transfer_config = None
        with pytest.raises(NotImplementedError, match="standalone"):
            init(host_pool_session=session, vllm_config=other)
        assert not list(tmp_path.iterdir())
        first = init(host_pool_session=session)
        first["a"][3].fill_(12)
        context = cfg.compilation_config.static_forward_context
        unbind_hisparse_caches(context)
        second = init(host_pool_session=session)
        worker.register_kv_caches(second)
        handle = context["a"].hisparse_cache
        pool = handle.runtime.host_pool
        assert (
            second.memory.registration_tensors[1][0]
            is pool.dp_mapping.registration_tensors[0]
        )
        assert first.memory.base_tensors[1] is second.memory.base_tensors[1]
        assert first.memory.base_tensors[0] is not second.memory.base_tensors[0]
        address = pool.registered.data_ptr()
        with pytest.raises(ValueError, match="without its session"):
            init()
        with pytest.raises(ValueError, match="different"):
            init(host_pool_session=replace(session, dp_rank=1))
        with pytest.raises(ValueError, match="different"):
            init(host_pool_session=session, kernel_block_sizes=[8, 16, 16])
        reject_parallel("prefill_context_parallel_size")
        options = cfg.kv_transfer_config.kv_connector_extra_config
        with monkeypatch.context() as patch:
            patch.setitem(options, "host_pool_gib", 2)
            with pytest.raises(ValueError, match="different"):
                init(host_pool_session=session)
        assert worker.backend.pins == [address]
        assert handle.runtime.host_pool is pool
        assert (second["a"][3] == 12).all()
        del first, second
        worker.shutdown()


@pytest.mark.parametrize("stage", ["bind", "register", "shutdown"])
def test_dp_failed_unbind_blocks_reuse_until_shutdown(tmp_path, monkeypatch, stage):
    from vllm.v1.hisparse import runtime

    class FailOnce(runtime.HiSparseCacheHandle):
        attempts = 0

        def unbind_cache(self):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("unbind failed")
            super().unbind_cache()

    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    with _cpu_worker(monkeypatch) as (worker, init):
        cfg = worker.vllm_config
        context = cfg.compilation_config.static_forward_context
        owner = FailOnce(context["a"].hisparse_cache.runtime)
        context["a"].hisparse_cache = owner
        reader = context["reader"].hisparse_cache.runtime
        with pytest.raises(RuntimeError, match="unbind failed") as error:
            if stage == "bind":
                reader.kv_dtype = torch.int8
                init(host_pool_session=session)
            else:
                views = init(host_pool_session=session)
                if stage == "register":
                    cfg.scheduler_config.max_num_seqs += 1
                try:
                    worker.register_kv_caches(views)
                finally:
                    views.clear()
                worker.shutdown()
        if stage != "shutdown":
            assert error.value.__context__ is not None
        assert reader.host_pool is None and worker.backend.pins
        del error
        with pytest.raises(RuntimeError, match="teardown"):
            init(host_pool_session=session)
        worker.shutdown()
        worker.shutdown()
        assert owner.attempts == 2 and owner.runtime.host_pool is None
        assert not worker.backend.pins


@pytest.mark.parametrize("failure", [None, "init", "drain"])
def test_dp_worker_shutdown_releases_readers(tmp_path, monkeypatch, failure):
    from vllm.v1.hisparse import runtime

    session = HiSparseHostPoolSession(str(tmp_path), 0, 2)
    with _cpu_worker(monkeypatch) as (worker, init):
        views = init(host_pool_session=session)
        cfg = worker.vllm_config
        context = cfg.compilation_config.static_forward_context
        owner, reader = (
            context[name].hisparse_cache.runtime for name in ("a", "reader")
        )
        pool = owner.host_pool
        assert reader.host_pool is pool
        registered = weakref.ref(pool.registered)
        if failure == "init":
            cfg.scheduler_config.max_num_seqs += 1
            with monkeypatch.context() as patch:
                patch.setattr(worker.backend, "fail_unpin", True)
                with pytest.raises(RuntimeError, match="unregistration failed"):
                    worker.register_kv_caches(views)
        else:
            worker.register_kv_caches(views)
        views.clear()
        if failure == "drain":

            def fail_drain():
                raise RuntimeError("stream still busy")

            with monkeypatch.context() as patch:
                patch.setattr(torch.accelerator, "synchronize", fail_drain)
                with pytest.raises(RuntimeError, match="stream still busy"):
                    worker.shutdown()
        if failure:
            assert worker.backend.pins
            with pytest.raises(RuntimeError, match="teardown"):
                runtime.get_hisparse_host_pool(cfg, worker.kv_cache_config)
        worker.shutdown()
        assert not worker.backend.pins
        assert not worker.host_caches
        assert owner.host_pool is reader.host_pool is None
        assert reader.cache_ops is None
        assert registered() is None
