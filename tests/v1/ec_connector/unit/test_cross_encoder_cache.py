# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import json
import sys
import threading
import weakref
from concurrent.futures import Future
from dataclasses import replace
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    backend as store_backend,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    loading as store_loading,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    store_client,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
    build_embedding_namespace,
    make_embedding_key,
)
from vllm.distributed.ec_transfer.ec_events import ECStored

pytestmark = pytest.mark.cpu_test
KEY = (
    "test@embedding@model:model@revision:revision"
    "@encoder:encoder@dtype:torch.float32@protocol:v3"
)
SPEC = TensorSpec((2, 2), "torch.float32", 16)


def test_embedding_key_combines_namespace_and_identifier():
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector_extra_config.update(
        embedding_cache_prefix="team@cache", embedding_model_identity="shared/model"
    )
    config.model_config.revision = "rev:1"
    config.model_config.dtype = torch.float32
    config.model_config.multimodal_config = None
    assert make_embedding_key(build_embedding_namespace(config), "image@1") == (
        "team@cache@embedding@model:shared/model@revision:rev:1"
        "@encoder:encoder:default@dtype:torch.float32@protocol:v3@id:image@1"
    )


def test_shared_reuse_requires_content_stable_identifiers():
    """Encoder-only cache-off rendering uses process-local counter identifiers."""
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector = "ECMooncakeConnector"
    config.ec_transfer_config.ec_connector_extra_config["cross_encoder_cache"] = True
    config.model_config.multimodal_config = MultiModalConfig(mm_processor_cache_gb=0)
    config.lora_config = None
    with pytest.raises(ValueError, match="mm_processor_cache_gb"):
        MooncakeECConfig.from_vllm_config(config)


class MemoryStore:
    """Only the native boundary is faked; codec, resolver and publisher are real."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.registered: dict[int, int] = {}

    def close(self):
        return 0

    def batch_is_exist(self, keys):
        return [int(k in self.objects) for k in keys]

    def register_buffer(self, addr, size):
        self.registered[addr] = size
        return 0

    def unregister_buffer(self, addr):
        del self.registered[addr]
        return 0

    def batch_put_from_multi_buffers(self, keys, pointers, sizes, config):
        [key], [ptrs], [lengths] = keys, pointers, sizes
        self.objects[key] = b"".join(
            ctypes.string_at(p, n) for p, n in zip(ptrs, lengths, strict=True)
        )
        return [0]

    def batch_get_into(self, keys, pointers, sizes):
        results = []
        for key, ptr, size in zip(keys, pointers, sizes, strict=True):
            assert any(
                base <= ptr and ptr + size <= base + capacity
                for base, capacity in self.registered.items()
            )
            obj = self.objects.get(key)
            if obj is None:
                results.append(-704)
            elif len(obj) > size:
                results.append(-600)
            else:
                ctypes.memmove(ptr, obj, len(obj))
                results.append(len(obj))
        return results


@pytest.fixture
def backend(request):
    instance = store_backend.MooncakeEmbeddingStoreBackend(
        store_client.MooncakeEmbeddingStoreClient(
            MemoryStore(), read_buffer_bytes=1024, **getattr(request, "param", {})
        ),
        KEY,
        max_pending_bytes=2 * 1024**3,
    )
    yield instance
    # Some tests deliberately poison I/O; always stop the Python executor.
    instance._executor.shutdown(wait=True)
    if not instance.store_client._poisoned and (
        instance.store_client._read_buffer is not None
        or instance.store_client._put_header is not None
    ):
        instance.store_client.close()


def test_tensor_round_trip(backend):
    client, native = backend.store_client, backend.store_client.store
    native.register_buffer = MagicMock(wraps=native.register_buffer)
    header_ptr = None
    for index, dtype in enumerate((torch.float16, torch.bfloat16, torch.float32)):
        tensor = torch.arange(6, dtype=dtype).reshape(index + 1, -1)
        key = make_embedding_key(KEY, str(dtype))
        client.put_tensor(key, tensor)
        pointer = ctypes.addressof(client._put_header)
        header_ptr = header_ptr or pointer
        assert pointer == header_ptr
        expected = TensorSpec(tuple(tensor.shape), str(dtype), tensor.nbytes)
        with torch.device("meta"):
            loaded = client.load_tensors({key: expected}, "cpu")[key]
        assert client._read_buffer.device.type == "cpu"
        assert loaded.dtype == dtype and torch.equal(loaded, tensor)
        assert len(native.objects[key]) == 24 + tensor.nbytes
    assert (
        sum(c.args[0] == header_ptr for c in native.register_buffer.call_args_list) == 1
    )
    assert len(native.registered) == 2


@pytest.mark.parametrize(
    "mode,offload,preferred_segment",
    [
        ("embedded", False, None),
        ("embedded", True, "owner:50053"),
        ("standalone-store", False, "owner:50053"),
    ],
)
def test_store_factory_connects_configured_ssd_and_preserves_ram(
    tmp_path, monkeypatch, offload, mode, preferred_segment
):
    """Production creation must reach the native Store for SSD configurations."""
    native = MemoryStore()
    setup = MagicMock(return_value=0)
    monkeypatch.setattr(native, "setup", setup, raising=False)
    replication = MagicMock()
    replication.preferred_segment = ""
    module: Any = ModuleType("mooncake.store")
    module.MooncakeDistributedStore = lambda: native
    module.ObjectDataType = MagicMock()
    module.ReplicateConfig = lambda: replication
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    monkeypatch.setattr(store_client, "get_ip", lambda: "127.0.0.1")
    path = tmp_path / "store.json"
    path.write_text(
        json.dumps(
            {
                "mode": mode,
                "global_segment_size": 0 if mode == "standalone-store" else 1048576,
                "protocol": "tcp",
                "enable_offload": offload,
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(path))
    if preferred_segment is None:
        monkeypatch.delenv("MOONCAKE_PREFERRED_SEGMENT", raising=False)
    else:
        monkeypatch.setenv("MOONCAKE_PREFERRED_SEGMENT", preferred_segment)
    client = store_client.create_mooncake_embedding_store_client()
    try:
        assert setup.call_args.args[2] == (0 if mode == "standalone-store" else 1048576)
        assert setup.call_args.kwargs == (
            {"enable_ssd_offload": True} if mode == "embedded" and offload else {}
        )
        tensor = torch.ones(2, 2)
        client.put_tensor("key", tensor)
        restored = client.load_tensors({"key": SPEC}, "cpu")
        assert torch.equal(restored["key"], tensor)
        assert replication.preferred_segment == (preferred_segment or "")
    finally:
        client.close()


@pytest.mark.parametrize(
    "mismatch",
    ["shape", "dtype", "magic", "short-data"],
)
def test_incompatible_output_is_a_miss(backend, mismatch):
    key = make_embedding_key(KEY, "a")
    dtype = torch.float16 if mismatch == "dtype" else torch.float32
    backend.store_client.put_tensor(key, torch.ones(2, 2, dtype=dtype))
    objects = backend.store_client.store.objects
    if mismatch == "magic":
        objects[key] = b"\0" * 4 + objects[key][4:]
    elif mismatch == "short-data":
        objects[key] = objects[key][:-1]
    expected = replace(SPEC, shape=(4, 1)) if mismatch == "shape" else SPEC
    outputs: dict[str, torch.Tensor] = {}
    assert not backend.resolve_inputs({"a": expected}, outputs, "cpu")
    assert not outputs
    tensor = torch.ones(2, 2)
    backend.store_client.put_tensor(
        make_embedding_key(backend.namespace, "valid"), tensor
    )
    assert backend.resolve_inputs({"valid": SPEC}, outputs, "cpu") == {"valid"}
    assert torch.equal(outputs["valid"], tensor)
    assert len(backend.store_client.store.registered) == 2


@pytest.mark.parametrize(
    "operation",
    ["put", "rejected-put"],
)
def test_native_io_owners(backend, operation):
    """Uncertain I/O retains owners; completed rejection frees them even via Future."""
    native, client = backend.store_client.store, backend.store_client
    put = native.batch_put_from_multi_buffers
    backend.max_pending_bytes = SPEC.nbytes
    tensor = torch.ones(2, 2)
    owner = weakref.ref(tensor)
    rejected = operation == "rejected-put"
    native.batch_put_from_multi_buffers = MagicMock(
        return_value=[-1700 if rejected else -800]
    )
    assert backend._enqueue_save("a", tensor)
    future = backend._pending["a"][0]
    with pytest.raises(store_client.EmbeddingStoreError):
        future.result(timeout=5)
    del tensor
    gc.collect()
    if rejected:
        assert owner() is None  # A live Future must not retain the tensor.
        tensor = torch.ones(4, 4)  # Too large for admission after reaping.
        caller_owner = weakref.ref(tensor)
        backend._step_candidates = {"next"}
        backend.save_output("next", tensor)
        del tensor
        gc.collect()
        assert caller_owner() is None
        assert backend._pending_bytes == 0 and len(native.registered) == 1
        header = client._put_header
        native.batch_put_from_multi_buffers = put
        client.put_tensor("retry", torch.ones(1, 4))
        assert client._put_header is header
    else:
        assert owner() is not None and native.registered
        header = bytes(client._put_header)
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            client.put_tensor("retry", torch.ones(1, 4))
        assert bytes(client._put_header) == header
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            client.close()


@pytest.mark.parametrize("rejected", [False, True])
def test_shared_storage_budget_is_released_after_last_publication(backend, rejected):
    batch = torch.arange(16, dtype=torch.float32).view(4, 4)
    first: Future[None] = Future()
    last: Future[None] = Future()
    separate: Future[None] = Future()
    backend.max_pending_bytes = batch.nbytes
    with patch.object(backend._executor, "submit", side_effect=[first, last, separate]):
        assert backend._enqueue_save("a", batch[:2])
        assert backend._enqueue_save("b", batch[2:])
        assert backend._pending_bytes == batch.nbytes
        assert not backend._enqueue_save("a", batch[:2])
        if rejected:
            first.set_exception(store_client.EmbeddingStoreOperationError("rejected"))
        else:
            first.set_result(None)
        backend.reap()
        assert backend._pending_bytes == batch.nbytes
        assert not backend._enqueue_save("c", torch.ones(2, 2))
        last.set_result(None)
        backend.reap()
        assert backend._pending_bytes == 0
        assert backend._enqueue_save("c", torch.ones(2, 2))
        assert backend._pending_bytes == 16
        separate.set_result(None)
        backend.reap()
        assert backend._pending_bytes == 0


def _store_request(request_id, expected):
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    offset = 0
    features = []
    for identifier, spec in expected.items():
        features.append(
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier=identifier,
                mm_position=PlaceholderRange(offset=offset, length=spec.shape[0]),
            )
        )
        offset += spec.shape[0]
    return Request(
        request_id,
        [1] * max(offset, 1),
        SamplingParams(max_tokens=1),
        None,
        mm_features=features,
    )


class _ReadAdmission:
    """Use real requests and the real cache manager in receive-range tests."""

    def __init__(self, buffer_bytes=80):
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        self.manager = EncoderCacheManager(32, enable_events=True)
        self.allocator = store_loading.EncoderCacheAllocator(self.manager, 32)
        self.loader = store_loading.StoreLoadScheduler(buffer_bytes)
        self.requests = {}

    def ensure(self, request_id, expected):
        request = self.requests.setdefault(
            request_id, _store_request(request_id, expected)
        )
        indices = {f.identifier: i for i, f in enumerate(request.mm_features)}
        return self.loader.ensure(
            request_id,
            expected,
            lambda keys: self.allocator(request, [indices[k] for k in keys], 0),
        )

    def request_finished(self, request_id):
        self.allocator.request_finished(request_id)
        self.loader.request_finished(request_id)
        self.manager.free(self.requests[request_id])

    def consume(self, *request_ids):
        """Simulate model consumption, separately from Store completion."""
        for request_id in request_ids:
            self.manager.free(self.requests[request_id])

    def reset(self):
        self.manager.reset()
        self.loader.reset()


def _read_admission(buffer_bytes=80):
    return _ReadAdmission(buffer_bytes)


def test_background_read_is_shared_and_last_cancel_waits_for_gpu_copy():
    admission = _read_admission(buffer_bytes=40)
    assert not admission.ensure("first", {"a": SPEC})
    starts = admission.loader.metadata()
    assert not admission.ensure("second", {"a": SPEC})
    assert not admission.loader.metadata()
    assert admission.manager.num_free_slots == 30
    admission.request_finished("first")
    admission.loader.complete(dict.fromkeys(starts, True), set())
    assert not admission.ensure("second", {"a": SPEC})
    admission.request_finished("second")
    assert admission.manager.num_freeable_slots == 30
    assert admission.loader.pending("a")
    admission.loader.complete({}, set(starts))
    assert admission.manager.num_freeable_slots == 32
    assert not admission.loader.has_pending()
    assert not admission.ensure("third", {"b": SPEC})
    # A load cancelled before dispatch can roll back immediately.
    admission.request_finished("third")
    assert not admission.loader.metadata()
    assert (
        admission.manager.get_cached_num_encoder_embeds(admission.requests["third"], 0)
        is None
    )


class _GatedReadStore(MemoryStore):
    """Only the external GET boundary is blocked; CPU reads/copies are real."""

    def __init__(self, identifiers):
        super().__init__()
        self.entered = {
            make_embedding_key(KEY, key): threading.Event() for key in identifiers
        }
        self.release = {key: threading.Event() for key in self.entered}

    def batch_get_into(self, keys, pointers, sizes):
        [key] = keys
        self.entered[key].set()
        assert self.release[key].wait(10), "test did not release native GET"
        return super().batch_get_into(keys, pointers, sizes)


def _wait_store_reads(worker, expected):
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        reads = {load_id: future for load_id, (_, future) in worker._reads.items()}
        if expected <= reads.keys() and all(
            reads[load_id].done() for load_id in expected
        ):
            return {load_id: reads[load_id].result() for load_id in expected}, set()
    pytest.fail("background GET did not complete")


@pytest.mark.parametrize("hit", [False, True])
def test_finished_store_task_reports_once_and_keeps_cached_embedding(hit):
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    expected = torch.arange(4, dtype=torch.float32).view(2, 2)
    if hit:
        client.put_tensor(make_embedding_key(KEY, "a"), expected)
    worker = store_loading.StoreLoadWorker(client, KEY)
    cache: dict[str, torch.Tensor] = {}
    try:
        worker.submit("old", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        _wait_store_reads(worker, {"old"})
        report = worker.progress(cache, "cpu", lambda tensor, key: None)
        assert report == (({}, {"old"}) if hit else ({"old": False}, set()))
        assert worker.progress(cache, "cpu", lambda tensor, key: None) == ({}, set())
        # The returned report survives task cleanup, and the range is reusable.
        client.put_tensor(make_embedding_key(KEY, "b"), expected + 10)
        worker.submit("new", store_loading.StoreLoadSpec("b", SPEC, 0), "cpu")
        _wait_store_reads(worker, {"new"})
        assert worker.progress(cache, "cpu", lambda tensor, key: None) == ({}, {"new"})
        assert report == (({}, {"old"}) if hit else ({"old": False}, set()))
        assert torch.equal(cache["b"], expected + 10)
        if hit:
            assert torch.equal(cache["a"], expected)
        else:
            assert "a" not in cache
    finally:
        worker.shutdown()
        client.close()


def test_background_uncertain_ssd_read_retains_registration():
    class TimeoutStore(MemoryStore):
        def batch_get_into(self, keys, pointers, sizes):
            return [-901] * len(keys)

    native = TimeoutStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    worker = store_loading.StoreLoadWorker(client, KEY)
    worker.submit("timeout", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
    try:
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            _wait_store_reads(worker, {"timeout"})
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            client.close()
    finally:
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            worker.shutdown()
    assert native.registered


@pytest.fixture
def controlled_gpu_copy(monkeypatch):
    """Emulate only GPU runtime calls; keep Store codec and loader objects real."""
    from contextlib import contextmanager

    class Stream:
        def __init__(self):
            self.dependencies = []

        def wait_event(self, event):
            self.dependencies.append(event)

    class Event:
        def __init__(self):
            self.finished = threading.Event()
            self.waiting = threading.Event()
            self.recorded_stream = None

        def record(self, stream):
            self.recorded_stream = stream

        def query(self):
            return self.finished.is_set()

        def synchronize(self):
            self.waiting.set()
            assert self.finished.wait(5), "CPU unexpectedly waited for H2D"

    compute, copying, event = Stream(), Stream(), Event()
    active, allocations, consumers = [], [], []
    original_empty = torch.empty

    @contextmanager
    def stream_context(stream):
        active.append(stream)
        try:
            yield
        finally:
            active.pop()

    def allocate(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            allocations.append(active[-1])
            kwargs["device"] = "cpu"
        return original_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch, "Stream", lambda **kwargs: copying)
    monkeypatch.setattr(torch, "Event", lambda: event)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda device: compute)
    monkeypatch.setattr(store_client.current_platform, "stream", stream_context)
    monkeypatch.setattr(
        torch.Tensor, "record_stream", lambda tensor, stream: consumers.append(stream)
    )
    return compute, copying, event, allocations, consumers


@pytest.fixture
def store_admission_scheduler(monkeypatch, request):
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    monkeypatch.setattr(scheduler, "ensure_mooncake_available", lambda: None)
    config = create_ec_vllm_config(
        ec_role="ec_producer", dtype=torch.float32, encoder_output_widths={"image": 2}
    )
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_prefetch=False,
        store_read_buffer_bytes=getattr(request, "param", 80),
    )
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
        scheduler_prefetch,
    )

    monkeypatch.setattr(
        scheduler_prefetch,
        "create_mooncake_embedding_prefetch_client",
        lambda size: store_client.MooncakeEmbeddingStoreClient(
            MemoryStore(), read_buffer_bytes=size
        ),
    )
    instance = scheduler.ECMooncakeScheduler(config)
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.worker_prefetch import (  # noqa: E501
        WorkerPinnedLoader,
        notification_address,
    )

    native = MemoryStore()
    worker_client = store_client.MooncakeEmbeddingStoreClient(
        native,
        read_buffer_bytes=config.ec_transfer_config.ec_connector_extra_config[
            "store_read_buffer_bytes"
        ],
    )
    instance._test_worker = WorkerPinnedLoader(
        worker_client, KEY, min(40, worker_client._read_buffer_bytes - 1), "cpu"
    )
    instance._test_worker.start_notifications(
        notification_address(instance._control_addr)
    )
    manager = EncoderCacheManager(16, enable_events=True)
    instance.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    instance.bind_encoder_cache_allocator(manager, 8)
    try:
        yield instance, manager
    finally:
        instance.close()
        instance._test_worker.shutdown()
        worker_client.close()


def _empty_store_step():
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput

    return SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )


@pytest.mark.parametrize("first_result", ["hit", "miss", "cancel"])
@pytest.mark.parametrize("store_admission_scheduler", [96], indirect=True)
def test_store_loads_capacity_prefix_then_retries_deferred_picture(
    store_admission_scheduler, first_result
):
    """ABC fits over two steps; deferring C must not turn it into a Store miss."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    image = TensorSpec((8, 2), "torch.float32", 64)
    request = _store_request("abc", dict.fromkeys("abc", image))

    assert not scheduler.ensure_cache_available(request, 0)
    assert manager.num_free_slots == 0
    first = scheduler.build_connector_meta(_empty_store_step()).store_loads
    # The CPU range holds one image, but both device reservations exist.
    assert [spec.identifier for spec in first.values()] == ["a"]

    def complete(loads, success=True):
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_read_results={} if success else dict.fromkeys(loads, False),
                    store_copy_done=set(loads) if success else set(),
                )
            )
        )

    if first_result == "cancel":
        scheduler.request_finished(request)
        manager.free(request)
        complete(first)
        assert manager.num_freeable_slots == 16
        assert not scheduler.build_connector_meta(_empty_store_step()).store_loads
        return

    complete(first, success=first_result == "hit")
    second = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in second.values()] == ["b"]
    complete(second)
    assert scheduler.ensure_cache_available(request, 0)
    assert not scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert manager.get_freed_mm_hashes() == (["a"] if first_result == "miss" else [])

    # Follow the core scheduler's normal hit/allocate and consumption sequence.
    for i in (0, 1):
        if not manager.check_and_update_cache(request, i):
            assert first_result == "miss" and i == 0
            assert manager.can_allocate(request, i, 8, 0)
            manager.allocate(request, i)
    assert not manager.can_allocate(request, 2, 8, 0)
    assert manager.num_freeable_slots == 0
    for i in (0, 1):
        manager.free_encoder_input(request, i)

    # Only advancing past AB makes their slots available to C.
    assert not scheduler.ensure_cache_available(request, 16)
    assert len(manager.get_freed_mm_hashes()) == 1
    third = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in third.values()] == ["c"]
    complete(third)
    assert scheduler.ensure_cache_available(request, 16)
    assert manager.get_cached_num_encoder_embeds(request, 2) == 8
    assert manager.num_freeable_slots == 8
    manager.free_encoder_input(request, 2)  # Model consumes C.
    assert manager.num_freeable_slots == 16


@pytest.mark.parametrize("result", ["hit", "miss", "cancel", "owner-cancel"])
def test_store_admission_allocates_before_get_and_waits_through_h2d(
    store_admission_scheduler, controlled_gpu_copy, result
):
    """Exercise scheduler admission, real CPU GET, and controlled H2D completion."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    _, _, event, allocations, _ = controlled_gpu_copy
    first = _store_request("first", {"a": SPEC})
    shared = _store_request("shared", {"a": SPEC})
    native = _GatedReadStore("a")
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    expected = torch.arange(4, dtype=torch.float32).view(2, 2)
    if result != "miss":
        client.put_tensor(make_embedding_key(KEY, "a"), expected)
    worker = store_loading.StoreLoadWorker(client, KEY)
    cache: dict[str, torch.Tensor] = {}
    try:
        assert not scheduler.ensure_cache_available(first, 0)
        assert manager.num_free_slots == 14
        assert manager.take_events() == []
        meta = scheduler.build_connector_meta(_empty_store_step())
        (load_id,) = meta.store_loads
        worker.submit(load_id, meta.store_loads[load_id], "cpu")
        assert native.entered[make_embedding_key(KEY, "a")].wait(5)
        # Bookkeeping alone must not make another request treat this as a hit.
        assert manager.get_cached_num_encoder_embeds(shared, 0) is None
        assert not manager.check_and_update_cache(shared, 0)
        assert not scheduler.ensure_cache_available(shared, 0)
        assert not scheduler.ensure_cache_available(first, 0)
        assert manager.num_free_slots == 14 and not allocations
        # A different request can still acquire normal encoder space.
        other = _store_request("other", {"b": SPEC})
        assert manager.can_allocate(other, 0, 8, 0)
        manager.allocate(other, 0)
        assert manager.take_events() == [ECStored(["b"], "GPU")]
        if result in ("cancel", "owner-cancel"):
            scheduler.request_finished(first)
            manager.free(first)
            if result == "cancel":
                scheduler.request_finished(shared)
                manager.free(shared)
            assert manager.num_freeable_slots == 12
        native.release[make_embedding_key(KEY, "a")].set()
        _wait_store_reads(worker, {load_id})
        reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_read_results=reads, store_copy_done=copied
                )
            )
        )
        assert manager.take_events() == []
        if result == "miss":
            assert not cache and not allocations
            assert manager.get_cached_num_encoder_embeds(first, 0) is None
            assert scheduler.ensure_cache_available(first, 0)
            assert scheduler.ensure_cache_available(shared, 0)
        else:
            assert not cache and len(allocations) == 1
            assert not copied and not event.waiting.is_set()
            if result in ("hit", "owner-cancel"):
                if result == "hit":
                    assert not scheduler.ensure_cache_available(first, 0)
                assert not scheduler.ensure_cache_available(shared, 0)
            event.finished.set()
            reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
            scheduler.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                        store_read_results=reads, store_copy_done=copied
                    )
                )
            )
            assert torch.equal(cache["a"], expected)
            assert manager.take_events() == [ECStored(["a"], "GPU")]
            scheduler.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                        store_read_results=reads, store_copy_done=copied
                    )
                )
            )
            assert manager.take_events() == []
            if result in ("hit", "owner-cancel"):
                if result == "hit":
                    assert scheduler.ensure_cache_available(first, 0)
                assert scheduler.ensure_cache_available(shared, 0)
                assert manager.check_and_update_cache(shared, 0)
                assert manager.num_free_slots == 12
            else:
                assert manager.num_freeable_slots == 14
        meta = scheduler.build_connector_meta(_empty_store_step())
    finally:
        native.release[make_embedding_key(KEY, "a")].set()
        event.finished.set()
        worker.shutdown()
        client.close()


def test_shared_get_does_not_delay_new_picture_on_real_scheduler(
    store_admission_scheduler,
):
    """A blocked native GET must not prevent the next request's new GET."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    first = _store_request("R1", {"a": SPEC})
    second = _store_request("R2", dict.fromkeys("ab", SPEC))
    native = _GatedReadStore("ab")
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    worker = store_loading.StoreLoadWorker(client, KEY)
    cache: dict[str, torch.Tensor] = {}
    for identifier in "ab":
        client.put_tensor(make_embedding_key(KEY, identifier), torch.ones(2, 2))
    try:
        assert not scheduler.ensure_cache_available(first, 0)
        meta = scheduler.build_connector_meta(_empty_store_step())
        load_id_a, spec_a = next(iter(meta.store_loads.items()))
        worker.submit(load_id_a, spec_a, "cpu")
        assert native.entered[make_embedding_key(KEY, "a")].wait(5)
        assert not scheduler.ensure_cache_available(second, 0)
        meta = scheduler.build_connector_meta(_empty_store_step())
        assert [spec.identifier for spec in meta.store_loads.values()] == ["b"]
        load_id_b, spec_b = next(iter(meta.store_loads.items()))
        worker.submit(load_id_b, spec_b, "cpu")
        assert native.entered[make_embedding_key(KEY, "b")].wait(5)
        assert manager.num_free_slots == 12  # a is not charged twice.
        native.release[make_embedding_key(KEY, "b")].set()
        _wait_store_reads(worker, {load_id_b})
        results, copied = worker.progress(cache, "cpu", lambda tensor, key: None)
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_read_results=results, store_copy_done=copied
                )
            )
        )
        assert set(cache) == {"b"}
        assert manager.num_freeable_slots == 12
        assert not scheduler.ensure_cache_available(second, 0)
        native.release[make_embedding_key(KEY, "a")].set()
        _wait_store_reads(worker, {load_id_a})
        results, copied = worker.progress(cache, "cpu", lambda tensor, key: None)
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_read_results=results, store_copy_done=copied
                )
            )
        )
        assert set(cache) == {"a", "b"}
        assert scheduler.ensure_cache_available(first, 0)
        assert scheduler.ensure_cache_available(second, 0)
        assert manager.num_freeable_slots == 12
        manager.free(first)
        manager.free(second)
        assert manager.num_freeable_slots == 16
        assert not manager.request_cached_ids
    finally:
        for release in native.release.values():
            release.set()
        worker.shutdown()
        client.close()


def _wait_store_prefetch(loader):
    import time

    deadline = time.monotonic() + 5
    while loader._prefetch_buffer.stats()["active_reads"]:
        assert time.monotonic() < deadline, "Store prefetch failed to drain"
        time.sleep(0.001)


def test_store_prefetch_reuses_ready_bytes_without_second_get(monkeypatch):
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=160)
    client.put_tensor(make_embedding_key(KEY, "a"), torch.arange(4.0).reshape(2, 2))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=80)
    cache = {}
    try:
        loader.prefetch({"early": {"a": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        assert native.batch_get_into.call_count == 1
        assert not cache and not loader._copying
        loader.submit("demand", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        assert loader._reads["demand"][0].offset >= 80
        seen = []
        loader.progress(
            cache,
            "cpu",
            lambda t, key: seen.append((key, loader._publishing_store_identifier)),
        )
        assert torch.equal(cache["a"], torch.arange(4.0).reshape(2, 2))
        assert native.batch_get_into.call_count == 1
        assert seen == [("a", "a")]
        assert loader._prefetch_buffer.stats()["ready_hits"] == 1
    finally:
        loader.shutdown()
        client.close()
    assert not native.registered


@pytest.mark.parametrize("budget", [-1, True, 80, 81])
def test_store_prefetch_config_rejects_unbounded_or_overlapping_arena(budget):
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_read_buffer_bytes=80,
        store_prefetch_buffer_bytes=budget,
    )
    with pytest.raises(ValueError, match="store_prefetch_buffer_bytes"):
        MooncakeECConfig.from_vllm_config(config)


@pytest.mark.parametrize("enabled", [False, True])
def test_store_prefetch_unified_configuration_and_buffer_split(enabled):
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True, store_prefetch=enabled, store_read_buffer_bytes=80
    )
    parsed = MooncakeECConfig.from_vllm_config(config)
    assert parsed.store_prefetch is enabled
    assert parsed.store_prefetch_buffer_bytes == (40 if enabled else 0)


def test_store_prefetch_miss_frees_bytes_and_is_not_reused_by_next_request():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    native.batch_is_exist = MagicMock(side_effect=AssertionError("extra EXISTS RPC"))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({"old": {"a": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        stats = loader._prefetch_buffer.stats()
        assert stats["retained_bytes"] == stats["buffered_items"] == 0
        assert stats["tracked_items"] == 1  # only a bounded request result remains
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        loader.prefetch({"new": {"a": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        loader.submit("new", store_loading.StoreLoadSpec("a", SPEC, 0, "new"), "cpu")
        assert _wait_store_reads(loader, {"new"}) == ({"new": True}, set())
        cache = {}
        loader.progress(cache, "cpu", lambda *_: None)
        assert torch.equal(cache["a"], torch.ones(2, 2))
        assert native.batch_get_into.call_count == 2
        assert loader._prefetch_buffer.stats()["retained_bytes"] == 0
    finally:
        loader.shutdown()
        client.close()


def test_scheduler_read_client_uses_rdma_without_cuda_or_owned_store_memory(
    monkeypatch,
):
    from types import SimpleNamespace

    native = MemoryStore()
    native.setup = MagicMock(return_value=0)
    module = ModuleType("mooncake.store")
    module.MooncakeDistributedStore = lambda: native
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    monkeypatch.setattr(
        store_client.MooncakeStoreConfig,
        "load_from_config",
        lambda: SimpleNamespace(
            protocol="rdma",
            device_name="mlx5_6",
            device_name_per_gpu=None,
            metadata_server="P2PHANDSHAKE",
            master_server_address="127.0.0.1:50051",
            tenant_id="team",
        ),
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        MagicMock(side_effect=AssertionError("Scheduler CUDA context")),
    )
    client = store_client.create_mooncake_embedding_prefetch_client(40)
    assert native.setup.call_args.args[2:6] == (0, 0, "rdma", "mlx5_6")
    assert native.setup.call_args.kwargs == {"tenant_id": "team"}
    client.close()


def test_worker_notification_no_forward_entrypoint_uses_prefetched_bytes():
    from types import SimpleNamespace

    from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorBase
    from vllm.distributed.ec_transfer.ec_connector.mooncake.worker import (
        ECMooncakeWorker,
    )
    from vllm.v1.worker.gpu.ec_connector import ActiveECConnector

    loader, sender, client, native = _worker_notifier_pair()
    client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    worker = object.__new__(ECMooncakeWorker)
    worker._output_store = MagicMock()
    worker._store_loader = loader
    worker._buffer_device = "cpu"
    worker._bind_push_source = MagicMock()
    try:
        sender.add("r", {"a": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        meta = ECMooncakeConnectorMetadata(
            store_loads={"L": store_loading.StoreLoadSpec("a", SPEC, 0, "r")},
        )
        connector = MagicMock(spec=ECConnectorBase)
        connector.is_producer = True
        connector.is_consumer = False
        connector.start_save_caches.side_effect = lambda **kw: worker.start_save_caches(
            meta, **kw
        )
        connector.get_finished.return_value = (None, None)
        connector.build_connector_worker_meta.return_value = ECMooncakeWorkerMetadata()
        cache = {}
        with patch(
            "vllm.v1.worker.gpu.ec_connector.get_ec_transfer", return_value=connector
        ):
            active = ActiveECConnector(SimpleNamespace(), cache)
        active.no_forward(
            SimpleNamespace(ec_connector_metadata=meta, finished_req_ids=set())
        )
        assert torch.equal(cache["a"], torch.ones(2, 2))
        assert native.batch_get_into.call_count == 1
        assert loader.stats()["retained_bytes"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def _worker_notifier_pair(size=240, quota=80, workers=4):
    import uuid

    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.worker_prefetch import (  # noqa: E501
        PrefetchNotifier,
        WorkerPinnedLoader,
    )

    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=size)
    loader = WorkerPinnedLoader(client, KEY, quota, "cpu", prefetch_workers=workers)
    address = "ipc://@ec-prefetch-test-" + uuid.uuid4().hex
    loader.start_notifications(address)
    sender = PrefetchNotifier(address, timeout_s=5)
    return loader, sender, client, native


def _wait_worker_prefetch(loader):
    import time

    deadline = time.monotonic() + 5
    while loader.stats()["active_reads"]:
        assert time.monotonic() < deadline
        time.sleep(0.001)


@pytest.mark.parametrize("workers", [2, 4])
def test_worker_notification_cancel_keeps_running_destination_until_get_done(workers):
    loader, sender, client, native = _worker_notifier_pair(80, 40, workers=workers)
    entered, release = threading.Event(), threading.Event()
    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        read = native.batch_get_into

        def blocked(*args):
            entered.set()
            assert release.wait(5)
            return read(*args)

        native.batch_get_into = blocked
        sender.add("r", {"a": SPEC})
        assert entered.wait(5)
        sender.cancel("r")
        sender.flush()
        assert loader.stats()["retained_bytes"] == 40
        release.set()
        _wait_worker_prefetch(loader)
        assert loader.stats()["retained_bytes"] == 0
    finally:
        release.set()
        sender.close()
        loader.shutdown()
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_worker_notification_unsafe_get_keeps_registered_pool_and_stops_threads(
    workers,
):
    loader, sender, client, native = _worker_notifier_pair(workers=workers)
    entered, release = threading.Event(), threading.Event()

    def unsafe(*args):
        entered.set()
        assert release.wait(5)
        return [-901]

    native.batch_get_into = unsafe
    try:
        sender.add("r", {"a": SPEC})
        sender.flush()
        assert entered.wait(5)
        release.set()
        future = loader.pool.arena._entries["a"].future
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            future.result(timeout=5)
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            loader.stats()
    finally:
        release.set()
        sender.close()
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            loader.shutdown()
    assert (
        loader.pool.arena._executor._shutdown and loader.pool._demand_executor._shutdown
    )
    assert loader._notification_server is None
    assert native.registered and client._read_buffer is not None
    with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
        client.close()


def test_incremental_worker_descriptor_backpressure_does_not_break_formal_get():
    import time

    loader, sender, client, native = _worker_notifier_pair()
    try:
        loader._metadata_limit_bytes = 1
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        sender.add("r", {"a": SPEC})
        sender.flush()
        assert (
            loader.stats()["metadata_backpressure"] == 1
            and loader.stats()["submitted"] == 0
        )
        loader.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        cache = {}
        deadline = time.monotonic() + 5
        while "a" not in cache:
            loader.progress(cache, "cpu", lambda *_: None)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert torch.equal(cache["a"], torch.ones(2, 2))
        assert loader.stats()["retained_bytes"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()
