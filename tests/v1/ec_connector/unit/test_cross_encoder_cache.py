# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import json
import struct
import sys
import threading
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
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
from vllm.distributed.ec_transfer.ec_events import AllECCleared, ECStored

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


@pytest.mark.parametrize("capacity", [80, 120])
def test_batch_reads_reuse_registration_without_aliasing_outputs(backend, capacity):
    client, native = backend.store_client, backend.store_client.store
    client._read_buffer_bytes = capacity
    tensors = {key: torch.full((2, 2), float(i)) for i, key in enumerate("abc")}
    for key, tensor in tensors.items():
        client.put_tensor(key, tensor)
    native.register_buffer = MagicMock(wraps=native.register_buffer)
    native.unregister_buffer = MagicMock(wraps=native.unregister_buffer)
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    expected = dict.fromkeys(tensors, SPEC)
    first = client.load_tensors(expected, "cpu")
    for key, tensor in tensors.items():
        native.objects[key] = native.objects[key][:24] + struct.pack(
            "<4f", *[tensor[0, 0].item() + 10] * 4
        )
    second = client.load_tensors(expected, "cpu")
    assert all(torch.equal(first[key], tensor) for key, tensor in tensors.items())
    assert all(torch.equal(second[key], tensor + 10) for key, tensor in tensors.items())
    assert native.batch_get_into.call_count == (4 if capacity == 80 else 2)
    native.register_buffer.assert_called_once()
    native.unregister_buffer.assert_not_called()
    client.close()
    assert native.unregister_buffer.call_count == 2
    assert not native.registered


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


def test_embedded_setup_keeps_tenant_and_shared_transfer_engine():
    from vllm.distributed.mooncake_store import (
        MooncakeStoreConfig,
        setup_mooncake_store,
    )

    config = MooncakeStoreConfig(
        metadata_server="P2PHANDSHAKE",
        master_server_address="127.0.0.1:50051",
        protocol="tcp",
        device_name="",
        global_segment_size=1048576,
        enable_offload=True,
        tenant_id="encoder-team",
    )
    native = MagicMock()
    native.setup.return_value = 0
    engine = object()
    setup_mooncake_store(native, config, "127.0.0.1", engine=engine)
    assert native.setup.call_args.kwargs == {
        "tenant_id": "encoder-team",
        "engine": engine,
        "enable_ssd_offload": True,
    }
    assert native.setup.call_args.args[2] == 1048576
    assert native.setup.call_args.args[5] == ""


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


def test_loading_cached_inputs_preserves_prepared_publications(backend):
    """Reading other inputs must not replace this step's PUT candidates."""
    tensor = torch.ones(2, 2)
    backend.prepare_saves({"fallback": SPEC})
    assert not backend.resolve_inputs({"missing": SPEC}, {}, "cpu")
    backend.save_output("fallback", tensor)
    backend.save_output("missing", tensor)
    backend.shutdown()
    native = backend.store_client.store
    assert make_embedding_key(KEY, "fallback") in native.objects
    assert make_embedding_key(KEY, "missing") not in native.objects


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


@pytest.mark.parametrize("outcome", ["ready", "rollback", "reset"])
def test_reserved_encoder_output_is_hidden_until_completed(outcome):
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    manager = EncoderCacheManager(4, enable_events=True)
    owner = _store_request("owner", {"image": SPEC})
    shared = _store_request("shared", {"image": SPEC})
    assert manager.can_allocate(owner, 0, 4, 0)
    manager.reserve(owner, 0)
    assert manager.num_free_slots == manager.num_freeable_slots == 2
    assert manager.get_cached_num_encoder_embeds(shared, 0) is None
    assert not manager.check_and_update_cache(shared, 0)
    assert not manager.can_allocate(shared, 0, 4, 0)
    assert not manager.get_cached_input_ids(shared)
    assert manager.take_events() == []
    if outcome == "ready":
        manager.cache_output(owner, 0)
        manager.cache_output(owner, 0)
        assert manager.get_cached_num_encoder_embeds(shared, 0) == 2
        assert manager.check_and_update_cache(shared, 0)
        assert manager.num_free_slots == manager.num_freeable_slots == 2
        assert manager.take_events() == [ECStored(["image"], "GPU")]
    else:
        if outcome == "rollback":
            assert manager.try_rollback_allocations(owner, [0])
        else:
            manager.reset()
        manager.cache_output(owner, 0)
        assert manager.num_free_slots == manager.num_freeable_slots == 4
        assert manager.get_cached_num_encoder_embeds(shared, 0) is None
        assert manager.take_events() == ([AllECCleared()] if outcome == "reset" else [])
        # Rollback and reset also remove the pending marker for a future load.
        manager.allocate(owner, 0)
        assert manager.get_cached_num_encoder_embeds(shared, 0) == 2
        assert manager.take_events() == [ECStored(["image"], "GPU")]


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


@pytest.mark.parametrize("cancel_head", [False, True])
def test_store_dispatch_does_not_let_small_reads_bypass_blocked_head(cancel_head):
    """Let active I/O drain so a queued large image can acquire enough space."""
    admission = _read_admission(buffer_bytes=80)
    assert not admission.ensure("A", dict.fromkeys(("A1", "A2"), SPEC))
    active = admission.loader.metadata()
    assert [spec.identifier for spec in active.values()] == ["A1", "A2"]
    first, second = active
    large = TensorSpec((3, 2), "torch.float32", 24)
    assert not admission.ensure("B", {"B1": large})
    assert not admission.loader.metadata()
    admission.loader.complete({}, {first})
    for index in range(4):
        name = f"C{index}"
        assert not admission.ensure(name, {name: SPEC})
        # Each small image would fit the hole but must wait behind B1.
        assert not admission.loader.metadata()
    if cancel_head:
        admission.request_finished("B")
        starts = admission.loader.metadata()
        assert [spec.identifier for spec in starts.values()] == ["C0"]
        assert not admission.loader.pending("B1")
    else:
        admission.loader.complete({}, {second})
        starts = admission.loader.metadata()
        assert [spec.identifier for spec in starts.values()] == ["B1"]
        admission.loader.complete({}, set(starts))
        following = admission.loader.metadata()
        assert [spec.identifier for spec in following.values()] == ["C0", "C1"]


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


def test_background_reset_drains_reads_and_clears_tasks():
    native = _GatedReadStore("a")
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    worker = store_loading.StoreLoadWorker(client, KEY)
    try:
        worker.submit("old", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        assert native.entered[make_embedding_key(KEY, "a")].wait(5)
        with ThreadPoolExecutor(max_workers=1) as executor:
            resetting = executor.submit(worker.reset)
            assert not resetting.done()
            native.release[make_embedding_key(KEY, "a")].set()
            resetting.result(timeout=5)
        assert worker.poll() == ({}, set())
    finally:
        native.release[make_embedding_key(KEY, "a")].set()
        worker.shutdown()
        client.close()


def test_owner_buffer_exhaustion_rolls_back_and_allows_encoding():
    """An owner rejection must free the reservation and leave the slab reusable."""

    class ExhaustedStore(MemoryStore):
        def batch_get_into(self, keys, pointers, sizes):
            if make_embedding_key(KEY, "a") in keys:
                return [-10] * len(keys)  # BUFFER_OVERFLOW, before transfer.
            return super().batch_get_into(keys, pointers, sizes)

    native = ExhaustedStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    worker = store_loading.StoreLoadWorker(client, KEY)
    admission = _read_admission(buffer_bytes=40)
    cache: dict[str, torch.Tensor] = {}
    try:
        assert not admission.ensure("first", {"a": SPEC})
        starts = admission.loader.metadata()
        load_id, spec = next(iter(starts.items()))
        worker.submit(load_id, spec, "cpu")
        results, copied = _wait_store_reads(worker, {load_id})
        assert results == {load_id: False} and not copied
        assert not admission.loader.complete(results, copied)
        assert not cache and not admission.manager.take_events()
        assert admission.manager.num_free_slots == 32
        request = admission.requests["first"]
        assert admission.manager.get_cached_num_encoder_embeds(request, 0) is None
        # This request proceeds through normal encoding instead of retrying GET.
        assert admission.ensure("first", {"a": SPEC})
        admission.manager.allocate(request, 0)
        assert admission.manager.get_cached_num_encoder_embeds(request, 0) == 2
        assert not admission.ensure("next", {"b": SPEC})
        following = admission.loader.metadata()
        next_load_id, next_spec = next(iter(following.items()))
        assert next_spec.offset == spec.offset
        client.put_tensor(make_embedding_key(KEY, "b"), torch.ones(2, 2))
        # Exercise the next native GET against the same registered receive range.
        worker.submit(next_load_id, next_spec, "cpu")
        assert _wait_store_reads(worker, {next_load_id}) == (
            {next_load_id: True},
            set(),
        )
        worker.progress(cache, "cpu", lambda tensor, identifier: None)
        assert torch.equal(cache["b"], torch.ones(2, 2))
    finally:
        worker.shutdown()
        client.close()
    assert not native.registered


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


def test_background_registration_rejection_is_safe_encoding_fallback():
    class RejectedRegistrationStore(MemoryStore):
        def register_buffer(self, addr, size):
            return -600

    native = RejectedRegistrationStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    worker = store_loading.StoreLoadWorker(client, KEY)
    try:
        worker.submit("rejected", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        assert worker.poll() == ({"rejected": False}, set())
    finally:
        worker.shutdown()
        client.close()
    assert not native.registered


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


@pytest.mark.parametrize("completion", ["normal", "reset"])
def test_h2d_returns_without_cpu_wait_but_holds_receive_range(
    controlled_gpu_copy, completion
):
    compute, copying, event, allocations, consumers = controlled_gpu_copy
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    expected = torch.arange(4, dtype=torch.float32).view(2, 2)
    client.put_tensor(make_embedding_key(KEY, "a"), expected)
    worker = store_loading.StoreLoadWorker(client, KEY)
    cache: dict[str, torch.Tensor] = {}
    try:
        worker.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        _wait_store_reads(worker, {"a"})
        worker.consume({"a"}, "cuda")
        assert not event.waiting.is_set()
        assert allocations == [copying] and consumers == [compute]
        assert event.recorded_stream is copying and compute.dependencies == []
        assert not cache
        assert worker.poll(cache) == ({"a": True}, set())
        with pytest.raises(ValueError, match="Overlapping"):
            worker.submit("b", store_loading.StoreLoadSpec("b", SPEC, 0), "cpu")
        if completion == "normal":
            event.finished.set()
            assert worker.poll(cache) == ({}, {"a"})
            assert torch.equal(cache["a"], expected)
            assert worker.poll() == ({}, set())
        else:
            with ThreadPoolExecutor(max_workers=1) as executor:
                reset = executor.submit(worker.reset)
                assert event.waiting.wait(5) and not reset.done()
                event.finished.set()
                reset.result(timeout=5)
            assert worker.poll() == ({}, set())
            assert not cache
    finally:
        event.finished.set()
        worker.shutdown()
        client.close()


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


@pytest.mark.parametrize("store_admission_scheduler", [96], indirect=True)
@pytest.mark.parametrize("tail", ["c", "d"])
def test_store_prefix_preserves_later_hit_and_evicts_unrelated_data(
    store_admission_scheduler, tail
):
    """Loading A must evict old D, preserving the B hit needed by this step."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    image = TensorSpec((8, 2), "torch.float32", 64)
    old = _store_request("old", dict.fromkeys("bd", image))
    for i in (0, 1):
        manager.allocate(old, i)
    manager.free(old)
    request = _store_request("abc", dict.fromkeys(("a", "b", tail), image))

    assert not scheduler.ensure_cache_available(request, 0)
    assert manager.get_freed_mm_hashes() == ["d"]
    assert manager.get_cached_num_encoder_embeds(request, 1) == 8
    loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in loads.values()] == ["a"]
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_copy_done=set(loads)
            )
        )
    )
    assert scheduler.ensure_cache_available(request, 0)
    assert manager.get_cached_num_encoder_embeds(request, 0) == 8
    assert manager.get_cached_num_encoder_embeds(request, 1) == 8
    assert manager.num_freeable_slots == 0
    manager.free(request)  # Model consumes the restored prefix.
    assert manager.num_freeable_slots == 16
    assert not scheduler.build_connector_meta(_empty_store_step()).store_loads


@pytest.mark.parametrize("store_admission_scheduler", [96], indirect=True)
def test_store_prefix_waits_for_active_io_before_using_newly_freed_capacity(
    store_admission_scheduler,
):
    """A capacity increase must not replace an in-flight load's owner callback."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    image = TensorSpec((8, 2), "torch.float32", 64)
    old = _store_request("old", {"d": image})
    manager.allocate(old, 0)
    request = _store_request("abc", dict.fromkeys("abc", image))
    assert not scheduler.ensure_cache_available(request, 0)
    first = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in first.values()] == ["a"]
    manager.free(old)
    assert not scheduler.ensure_cache_available(request, 0)
    assert not scheduler.build_connector_meta(_empty_store_step()).store_loads
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_copy_done=set(first)
            )
        )
    )
    assert not scheduler.ensure_cache_available(request, 0)
    second = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in second.values()] == ["b"]
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_copy_done=set(second)
            )
        )
    )
    assert scheduler.ensure_cache_available(request, 0)
    assert manager.get_cached_num_encoder_embeds(request, 0) == 8
    assert manager.get_cached_num_encoder_embeds(request, 1) == 8
    assert manager.num_freeable_slots == 0
    manager.free(request)  # Model consumes the restored prefix.
    assert manager.num_freeable_slots == 16


@pytest.mark.parametrize("store_admission_scheduler", [96], indirect=True)
def test_shared_store_prefix_does_not_attempt_deferred_picture(
    store_admission_scheduler,
):
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    image = TensorSpec((8, 2), "torch.float32", 64)
    owners = [_store_request(key, {key: image}) for key in "ab"]
    for owner in owners:
        assert not scheduler.ensure_cache_available(owner, 0)
    request = _store_request("abc", dict.fromkeys("abc", image))
    assert not scheduler.ensure_cache_available(request, 0)
    assert manager.num_free_slots == 0
    for key in "ab":
        loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
        assert [spec.identifier for spec in loads.values()] == [key]
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_copy_done=set(loads)
                )
            )
        )
        if key == "a":
            assert manager.num_freeable_slots == 0
            assert not scheduler.ensure_cache_available(request, 0)
    assert scheduler.ensure_cache_available(request, 0)
    assert manager.num_freeable_slots == 0
    manager.free(request)
    for owner in owners:
        manager.free(owner)
    assert manager.num_freeable_slots == 16
    assert not scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert not scheduler.ensure_cache_available(request, 16)
    loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in loads.values()] == ["c"]
    scheduler.request_finished(request)
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_copy_done=set(loads)
            )
        )
    )
    assert manager.num_freeable_slots == 16
    assert not manager.request_cached_ids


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


def test_async_admission_uses_existing_cache_capacity_and_preserves_mismatches():
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    manager = EncoderCacheManager(8)
    allocator = store_loading.EncoderCacheAllocator(manager, 8)
    request = _store_request("first", {"a": SPEC})
    assert manager.can_allocate(request, 0, 8, 0)
    manager.allocate(request, 0)
    different = _store_request(
        "different", {"a": TensorSpec((3, 2), "torch.float32", 24)}
    )
    assert allocator(different, [0], 0) is None
    assert manager.num_free_slots == 6
    assert manager.get_cached_num_encoder_embeds(different, 0) == 2


@pytest.mark.parametrize("role", ["ec_both", "ec_consumer"])
def test_cross_encoder_store_admission_keeps_encoder_only_role_requirement(role):
    config = create_ec_vllm_config(ec_role=role)
    config.ec_transfer_config.ec_connector_extra_config["cross_encoder_cache"] = True
    with pytest.raises(ValueError, match="Encoder-only producer"):
        MooncakeECConfig.from_vllm_config(config)


def test_rejected_store_group_does_not_evict_unrelated_ready_data():
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    manager = EncoderCacheManager(4)
    existing = _store_request("existing", {"existing-image": SPEC})
    manager.allocate(existing, 0)
    manager.free(existing)
    request = _store_request("B", dict.fromkeys(("B1", "B2", "B3"), SPEC))
    allocator = store_loading.EncoderCacheAllocator(manager, 8)
    assert allocator(request, [0, 1, 2], 0) is None
    assert manager.get_cached_num_encoder_embeds(existing, 0) == 2
    assert manager.get_freed_mm_hashes() == []
    assert manager.num_free_slots == 2
    assert manager.num_freeable_slots == 4


def test_store_group_can_use_entire_cache_without_fixed_headroom():
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    manager = EncoderCacheManager(4)
    allocator = store_loading.EncoderCacheAllocator(manager, 8)
    first = _store_request("B", dict.fromkeys(("B1", "B2"), SPEC))
    other = _store_request("C", dict.fromkeys(("C1", "C2"), SPEC))
    leases = allocator(first, [0, 1], 0)
    assert leases is not None
    assert manager.num_free_slots == 0
    assert allocator(other, [0, 1], 0) is None
    assert not manager.get_cached_input_ids(other)
    for release in leases.values():
        release(True)
    manager.free(first)
    assert allocator(other, [0, 1], 0) is not None


def test_store_group_preserves_existing_hits_while_checking_capacity():
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    manager = EncoderCacheManager(4)
    allocator = store_loading.EncoderCacheAllocator(manager, 8)
    first = _store_request("B", dict.fromkeys(("B1", "B2"), SPEC))
    assert manager.can_allocate(first, 0, 8, 0)
    manager.allocate(first, 0)
    manager.free(first)
    large = TensorSpec((4, 2), "torch.float32", 32)
    too_large = _store_request("C", {"B1": SPEC, "C1": large})
    assert allocator(too_large, [1], 0) is None
    assert manager.get_cached_num_encoder_embeds(first, 0) == 2
    assert manager.num_freeable_slots == 4
    leases = allocator(first, [1], 0)
    assert leases is not None
    assert manager.get_cached_num_encoder_embeds(first, 0) == 2
    assert manager.num_free_slots == 0
    leases["B2"](True)
    assert manager.num_freeable_slots == 0
    assert manager.get_cached_input_ids(first) == {0, 1}
    manager.free(first)
    assert manager.num_freeable_slots == 4


@pytest.mark.parametrize("missing_second", [False, True])
def test_batched_store_get_and_h2d_reuse_one_cpu_picture_range(
    controlled_gpu_copy, missing_second
):
    _, _, event, _, _ = controlled_gpu_copy
    admission = _read_admission(buffer_bytes=40)
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=40)
    expected = torch.arange(4, dtype=torch.float32).view(2, 2)
    client.put_tensor(make_embedding_key(KEY, "B1"), expected)
    if not missing_second:
        client.put_tensor(make_embedding_key(KEY, "B2"), expected + 10)
    worker = store_loading.StoreLoadWorker(client, KEY)
    cache: dict[str, torch.Tensor] = {}
    try:
        assert not admission.ensure("B", dict.fromkeys(("B1", "B2"), SPEC))
        assert admission.manager.num_free_slots == 28
        starts = admission.loader.metadata()
        load_id, spec = next(iter(starts.items()))
        worker.submit(load_id, spec, "cpu")
        _wait_store_reads(worker, {load_id})
        reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
        admission.loader.complete(reads, copied)
        assert not cache and not admission.loader.metadata()
        event.finished.set()
        reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
        admission.loader.complete(reads, copied)
        assert torch.equal(cache["B1"], expected)
        assert admission.manager.num_freeable_slots == 28
        # B1 cannot be evicted while B2 waits for this same source range.
        other = _store_request(
            "other", {"x": TensorSpec((30, 2), "torch.float32", 240)}
        )
        assert not admission.manager.can_allocate(other, 0, 32, 0)
        starts = admission.loader.metadata()
        load_id, spec = next(iter(starts.items()))
        assert spec.identifier == "B2" and spec.offset == 0
        event.finished.clear()
        worker.submit(load_id, spec, "cpu")
        _wait_store_reads(worker, {load_id})
        reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
        admission.loader.complete(reads, copied)
        if missing_second:
            assert "B2" not in cache
            assert (
                admission.manager.get_cached_num_encoder_embeds(
                    admission.requests["B"], 1
                )
                is None
            )
        else:
            assert not copied and "B2" not in cache
            assert admission.manager.num_freeable_slots == 28
            event.finished.set()
            reads, copied = worker.progress(cache, "cuda", lambda tensor, key: None)
            admission.loader.complete(reads, copied)
            assert torch.equal(cache["B2"], expected + 10)
        assert admission.manager.get_cached_input_ids(admission.requests["B"]) == (
            {0} if missing_second else {0, 1}
        )
        admission.consume("B")
        assert admission.manager.num_freeable_slots == 32
        assert not admission.loader.metadata()
    finally:
        event.finished.set()
        worker.shutdown()
        client.close()


@pytest.mark.parametrize("buffer_bytes", [40, 80])
def test_merged_store_reads_keep_request_order_and_batch_by_receive_capacity(
    buffer_bytes,
):
    admission = _read_admission(buffer_bytes=buffer_bytes)
    assert not admission.ensure("R1", dict.fromkeys("ab", SPEC))
    assert not admission.ensure("R2", dict.fromkeys("bc", SPEC))
    assert not admission.ensure("R3", {"d": SPEC})
    assert admission.manager.num_free_slots == 24  # b is reserved only once.
    assert not admission.ensure("R2", dict.fromkeys("bc", SPEC))
    order: list[str] = []
    while admission.loader.pending("d"):
        starts = admission.loader.metadata()
        assert starts
        order.extend(spec.identifier for spec in starts.values())
        assert len(starts) <= buffer_bytes // 40
        admission.loader.complete({}, set(starts))
    assert order == list("abcd")
    admission.consume("R1", "R2", "R3")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


@pytest.mark.parametrize("cancel", ["owner", "dependent", "both"])
@pytest.mark.parametrize("dispatch", [False, True])
def test_merged_store_cancellation_releases_groups_after_last_io(cancel, dispatch):
    admission = _read_admission()
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", dict.fromkeys("ab", SPEC))
    starts = admission.loader.metadata() if dispatch else {}
    if cancel in ("owner", "both"):
        admission.request_finished("R1")
    if cancel in ("dependent", "both"):
        admission.request_finished("R2")
    if dispatch:
        assert admission.manager.num_freeable_slots == 28
        admission.loader.complete({}, set(starts))
    else:
        remaining = admission.loader.metadata()
        identifiers = [spec.identifier for spec in remaining.values()]
        assert identifiers == (
            list("ab") if cancel == "owner" else ["a"] if cancel == "dependent" else []
        )
        admission.loader.complete({}, set(remaining))
    admission.consume("R1", "R2")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


@pytest.mark.parametrize("outcome", ["success", "miss", "cancel"])
def test_all_shared_store_group_holds_outputs_until_its_dependencies_finish(outcome):
    first = "a"
    admission = _read_admission()
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", {"b": SPEC})
    assert not admission.ensure("R3", dict.fromkeys("ab", SPEC))
    assert not admission.ensure("R3", dict.fromkeys("ab", SPEC))
    assert admission.manager.num_free_slots == 28
    starts = admission.loader.metadata()
    load_ids = {spec.identifier: load_id for load_id, spec in starts.items()}
    assert set(load_ids) == {"a", "b"}
    admission.request_finished("R1")
    admission.request_finished("R2")
    admission.loader.complete({}, {load_ids[first]})
    assert admission.manager.num_freeable_slots == 28
    assert not admission.ensure("R3", dict.fromkeys("ab", SPEC))
    other = "b" if first == "a" else "a"
    if outcome == "cancel":
        admission.request_finished("R3")
        assert admission.manager.num_freeable_slots == 30
    if outcome == "miss":
        admission.loader.complete({load_ids[other]: False}, set())
    else:
        admission.loader.complete({}, {load_ids[other]})
    admission.consume("R3")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


def test_oversized_shared_store_group_does_not_hold_ab_while_waiting_for_c():
    # The cache fits two images; R3 needs three. Reject its whole load group.
    image = TensorSpec((16, 2), "torch.float32", 128)
    admission = _read_admission(buffer_bytes=304)
    assert not admission.ensure("R1", {"a": image})
    assert not admission.ensure("R2", {"b": image})
    assert not admission.ensure("R3", dict.fromkeys("abc", image))
    assert admission.manager.num_free_slots == 0
    starts = admission.loader.metadata()
    load_ids = {spec.identifier: load_id for load_id, spec in starts.items()}
    assert set(load_ids) == {"a", "b"}
    admission.loader.complete({}, {load_ids["a"]})
    assert admission.manager.num_freeable_slots == 0
    admission.consume("R1")
    assert admission.manager.num_freeable_slots == 16
    assert not admission.ensure("R3", {"b": image, "c": image})
    assert admission.manager.num_freeable_slots == 16
    admission.loader.complete({}, {load_ids["b"]})
    admission.consume("R2")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids
    assert admission.ensure("R3", {"c": image})
    assert not admission.loader.metadata()
    # Normal encoding can reclaim a completed image for c.
    request = admission.requests["R3"]
    assert admission.manager.can_allocate(request, 2, 32, 0)
    admission.manager.allocate(request, 2)
    admission.manager.free(request)
    assert admission.manager.num_freeable_slots == 32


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


@pytest.mark.parametrize("failed", ["a", "b"])
def test_merged_store_failure_releases_only_its_own_reservation(failed):
    admission = _read_admission()
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", dict.fromkeys("ab", SPEC))
    starts = admission.loader.metadata()
    load_ids = {spec.identifier: load_id for load_id, spec in starts.items()}
    assert set(load_ids) == {"a", "b"}
    admission.loader.complete({load_ids[failed]: False}, set())
    assert admission.manager.num_free_slots == 30
    missing_index = 0 if failed == "a" else 1
    assert (
        admission.manager.get_cached_num_encoder_embeds(
            admission.requests["R2"], missing_index
        )
        is None
    )
    assert not admission.manager.take_events()
    succeeded = "b" if failed == "a" else "a"
    admission.loader.complete({}, {load_ids[succeeded]})
    admission.consume("R1", "R2")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids
    assert admission.manager.take_events() == [ECStored([succeeded], "GPU")]
    # A new request can reuse the failed key without a stale group reference.
    assert not admission.ensure("R3", {failed: SPEC})
    following = admission.loader.metadata()
    admission.loader.complete({}, set(following))
    admission.consume("R3")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


def test_cancelled_sharer_releases_completed_sibling_without_waiting_for_owner():
    admission = _read_admission()
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", dict.fromkeys("ab", SPEC))
    starts = admission.loader.metadata()
    load_ids = {spec.identifier: load_id for load_id, spec in starts.items()}
    admission.loader.complete({}, {load_ids["b"]})
    assert admission.manager.num_freeable_slots == 28
    admission.request_finished("R2")
    assert admission.manager.num_freeable_slots == 30
    assert admission.loader.pending("a")
    admission.loader.complete({}, {load_ids["a"]})
    admission.consume("R1")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


def test_merged_store_reset_ignores_completions_from_discarded_groups():
    admission = _read_admission()
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", dict.fromkeys("ab", SPEC))
    old = admission.loader.metadata()
    admission.reset()
    assert admission.manager.take_events() == [AllECCleared()]
    assert not admission.ensure("R1", {"a": SPEC})
    assert not admission.ensure("R2", dict.fromkeys("ab", SPEC))
    current = admission.loader.metadata()
    assert set(old).isdisjoint(current)
    admission.loader.complete(dict.fromkeys(old, False), set(old))
    assert admission.manager.num_free_slots == 28
    assert not admission.manager.take_events()
    admission.loader.complete({}, set(current))
    admission.consume("R1", "R2")
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids


def _wait_store_prefetch(loader):
    import time

    deadline = time.monotonic() + 5
    while loader._prefetch_buffer.stats()["active_reads"]:
        assert time.monotonic() < deadline, "Store prefetch failed to drain"
        time.sleep(0.001)


def test_store_prefetch_arrival_sends_metadata_without_gpu_reservation(
    store_admission_scheduler,
):
    scheduler, manager = store_admission_scheduler
    scheduler._prefetch_buffer_bytes = 40
    request = _store_request("early", {"a": SPEC})
    free = manager.num_free_slots
    scheduler.on_new_request(request)
    assert not scheduler.has_pending_push_work()
    meta = scheduler.build_connector_meta(_empty_store_step())
    assert not hasattr(meta, "store_prefetch_notification")
    scheduler._scheduler_prefetch.flush()
    assert scheduler._test_worker.stats()["submitted"] == 1
    assert not meta.store_loads
    assert manager.num_free_slots == free
    scheduler.request_finished(request)
    meta = scheduler.build_connector_meta(_empty_store_step())
    scheduler._scheduler_prefetch.flush()
    assert scheduler._test_worker.stats()["registered_prefetch_requests"] == 0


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


def test_store_prefetch_range_cannot_be_reused_until_copy_completes(monkeypatch):
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    for key in ("a", "b"):
        client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
    loader = store_loading.StoreLoadWorker(
        client, KEY, prefetch_buffer_bytes=40, max_prefetch_items=1
    )
    finished = threading.Event()
    monkeypatch.setattr(
        client, "copy_completed", lambda copy, wait=False: finished.is_set()
    )
    cache = {}
    try:
        loader.prefetch({"early": {"a": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        loader.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        loader.progress(cache, "cpu", lambda *_: None)
        assert not cache and loader._prefetch_buffer.stats()["leased_items"] == 1
        assert not loader._prefetch_buffer.submit(
            store_loading.StoreLoadSpec("b", SPEC, -1, "next")
        )
        finished.set()
        loader.progress(cache, "cpu", lambda *_: None)
        assert loader._prefetch_buffer.stats()["leased_items"] == 0
        assert loader._prefetch_buffer.stats()["buffered_items"] == 0
        assert loader._prefetch_buffer.stats()["retained_bytes"] == 0
        assert loader._prefetch_buffer.submit(
            store_loading.StoreLoadSpec("b", SPEC, -1, "next")
        )
        _wait_store_prefetch(loader)
        assert loader._prefetch_buffer.stats()["released_after_copy"] == 1
        assert loader._prefetch_buffer.stats()["discarded_ready"] == 0
        assert loader._prefetch_buffer.stats()["peak_bytes"] <= 40
    finally:
        finished.set()
        loader.shutdown()
        client.close()


def test_store_prefetch_inflight_get_is_joined_not_duplicated():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    entered, release = threading.Event(), threading.Event()
    original = native.batch_get_into

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    native.batch_get_into = MagicMock(side_effect=blocked)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({"early": {"a": SPEC}}, set(), "cpu")
        assert entered.wait(5)
        loader.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        loader.prefetch({}, {"early"}, "cpu")
        assert loader._prefetch_buffer.stats()["joined_inflight"] == 1
        assert loader._prefetch_buffer.stats()["leased_items"] == 1
        release.set()
        assert _wait_store_reads(loader, {"a"}) == ({"a": True}, set())
        cache = {}
        loader.progress(cache, "cpu", lambda *_: None)
        assert "a" in cache and native.batch_get_into.call_count == 1
    finally:
        release.set()
        loader.shutdown()
        client.close()


def test_store_prefetch_cancel_does_not_recycle_active_writer():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    entered, release = threading.Event(), threading.Event()

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return True

    arena = EmbeddingPrefetchBuffer(blocked, start=40, size=40, max_items=1)
    try:
        assert arena.submit(store_loading.StoreLoadSpec("a", SPEC, -1, "cancelled"))
        assert entered.wait(5)
        arena.release_request("cancelled")
        assert not arena.submit(store_loading.StoreLoadSpec("b", SPEC, -1, "new"))
        assert arena.stats()["active_reads"] == 1
        release.set()
        arena.reset()
        assert arena.stats()["retained_bytes"] == 0
    finally:
        release.set()
        arena.shutdown()


def test_store_prefetch_miss_and_full_arena_preserve_normal_get():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    client.put_tensor(make_embedding_key(KEY, "present"), torch.ones(2, 2))
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({"r": {"absent": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        assert loader._prefetch_buffer.stats()["misses"] == 1
        loader.submit(
            "normal",
            store_loading.StoreLoadSpec("present", SPEC, 0),
            "cpu",
        )
        assert _wait_store_reads(loader, {"normal"}) == ({"normal": True}, set())
        cache = {}
        loader.progress(cache, "cpu", lambda *_: None)
        assert torch.equal(cache["present"], torch.ones(2, 2))
        with pytest.raises(ValueError, match="overlaps"):
            loader.submit(
                "bad", store_loading.StoreLoadSpec("present", SPEC, 40), "cpu"
            )
        loader.reset()
        assert loader._prefetch_buffer.stats()["buffered_items"] == 0
    finally:
        loader.shutdown()
        client.close()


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


def test_store_prefetch_uncertain_native_get_retains_memory_and_stops_threads():
    class TimeoutStore(MemoryStore):
        def batch_get_into(self, keys, pointers, sizes):
            return [-901] * len(keys)

    native = TimeoutStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    loader.prefetch({"early": {"a": SPEC}}, set(), "cpu")
    try:
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            _wait_store_prefetch(loader)
    finally:
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            loader.shutdown()
    assert loader._prefetch_buffer._closed
    with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
        client.close()
    assert native.registered


def test_scheduler_prefetch_get_finishes_before_worker_receives_any_step(
    store_admission_scheduler,
):
    scheduler, manager = store_admission_scheduler
    scheduler._prefetch_buffer_bytes = 40
    request = _store_request("early", {"a": SPEC})
    scheduler.on_new_request(request)
    scheduler._scheduler_prefetch.flush()
    prefetch = scheduler._test_worker.pool
    _wait_window_reads(prefetch.arena)
    assert prefetch.stats()["misses"] == 1
    assert prefetch.stats()["submitted"] == 1
    assert not prefetch._leases  # not admitted to GPU or sent to Worker
    assert manager.num_free_slots == manager.num_freeable_slots


@pytest.mark.parametrize("prefetch", [False, True])
def test_store_prefetch_get_handles_hit_and_miss_without_exists(prefetch):
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=160)
    client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    native.batch_is_exist = MagicMock(side_effect=AssertionError("extra EXISTS RPC"))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    loader = store_loading.StoreLoadWorker(
        client, KEY, prefetch_buffer_bytes=80 if prefetch else 0
    )
    try:
        if prefetch:
            loader.prefetch({"r": {"a": SPEC, "absent": SPEC}}, set(), "cpu")
            _wait_store_prefetch(loader)
        loader.submit("hit", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu")
        assert _wait_store_reads(loader, {"hit"}) == ({"hit": True}, set())
        cache = {}
        loader.progress(cache, "cpu", lambda *_: None)
        assert torch.equal(cache["a"], torch.ones(2, 2))
        if prefetch:
            assert loader._prefetch_buffer.stats()["retained_bytes"] == 0
            assert loader._prefetch_buffer.stats()["released_after_copy"] == 1
        loader.submit(
            "miss", store_loading.StoreLoadSpec("absent", SPEC, 0, "r"), "cpu"
        )
        assert _wait_store_reads(loader, {"miss"}) == ({"miss": False}, set())
        assert native.batch_is_exist.call_count == 0
        assert native.batch_get_into.call_count == 2
        if prefetch:
            assert loader._prefetch_buffer.stats()["negative_hits"] == 1
    finally:
        loader.shutdown()
        client.close()


def test_store_prefetch_waits_for_all_copy_users_then_releases_immediately():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    arena = EmbeddingPrefetchBuffer(lambda spec: True, start=40, size=40, max_items=1)
    spec = store_loading.StoreLoadSpec("a", SPEC, 0, "r")
    try:
        assert arena.submit(spec)
        first, future = arena.acquire(spec)
        second, _ = arena.acquire(spec)
        future.result(timeout=5)
        assert first.offset == second.offset == 40
        arena.release("a", copied=True)
        assert arena.stats()["retained_bytes"] == 40
        arena.release("a", copied=True)
        assert arena.stats()["retained_bytes"] == 0
        assert arena.stats()["buffered_items"] == 0
        assert arena.stats()["released_after_copy"] == 1
        assert arena.acquire(spec) is None  # no reusable CPU cache retained
    finally:
        arena.shutdown()


def test_store_prefetch_completed_unconsumed_buffer_released_on_request_finish():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    arena = EmbeddingPrefetchBuffer(lambda spec: True, start=40, size=40, max_items=1)
    spec = store_loading.StoreLoadSpec("a", SPEC, -1, "r")
    try:
        assert arena.submit(spec)
        arena._entries["a"].future.result(timeout=5)
        arena.release_request("r")
        assert arena.stats()["retained_bytes"] == 0
        assert arena.stats()["released_on_finish"] == 1
    finally:
        arena.shutdown()


@pytest.mark.parametrize(
    "obsolete",
    [
        "store_lookup_prefetch",
        "store_lookup_prefetch_ttl_s",
        "store_cpu_prefetch_bytes",
    ],
)
def test_store_prefetch_old_configuration_has_explicit_migration_error(obsolete):
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector_extra_config[obsolete] = False
    with pytest.raises(ValueError, match="was replaced by store_prefetch"):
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


def test_store_prefetch_miss_cannot_hide_later_publication_from_new_demand():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({"old": {"a": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        # The new request did not prefetch; its demand must not inherit old miss.
        loader.submit("new", store_loading.StoreLoadSpec("a", SPEC, 0, "new"), "cpu")
        assert _wait_store_reads(loader, {"new"}) == ({"new": True}, set())
        cache = {}
        loader.progress(cache, "cpu", lambda *_: None)
        assert torch.equal(cache["a"], torch.ones(2, 2))
        loader.prefetch({}, {"old"}, "cpu")
        assert loader._prefetch_buffer.stats()["tracked_items"] == 0
    finally:
        loader.shutdown()
        client.close()


def _window_specs(count):
    return [
        store_loading.StoreLoadSpec(str(i), SPEC, 0, "R" + str(i)) for i in range(count)
    ]


def _wait_window_reads(arena):
    import time

    deadline = time.monotonic() + 5
    while arena.stats()["active_reads"]:
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_prefetch_window_twenty_requests_survive_four_full_rounds_then_refill():
    from collections import Counter

    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    calls = []
    arena = EmbeddingPrefetchBuffer(
        lambda spec: calls.append(spec.identifier) or True,
        start=400,
        size=400,
        max_items=20,
    )
    specs = _window_specs(20)
    try:
        arena.update_window(specs)
        _wait_window_reads(arena)
        assert arena.stats()["submitted"] == 10
        assert arena.stats()["pending_items"] == 10
        for _ in range(4):
            arena.update_window(specs)
            assert arena.stats()["submitted"] == 10
            assert arena.stats()["retained_bytes"] == 400
            assert arena.stats()["pending_items"] == 10
        # A confirmed completed copy returns a range and immediately fills it
        # from the deferred FIFO, without waiting for another scheduler round.
        for spec in specs[:10]:
            assert arena.acquire(spec) is not None
            arena.release(spec.identifier, copied=True)
        _wait_window_reads(arena)
        assert arena.stats()["submitted"] == 20
        assert arena.stats()["pending_items"] == 0
        assert arena.stats()["peak_bytes"] <= 400
        assert Counter(calls) == Counter(str(i) for i in range(20))
        # Replayed/stale window snapshots must not read consumed images again.
        arena.update_window(specs)
        assert arena.stats()["submitted"] == 20
    finally:
        arena.shutdown()


def test_prefetch_window_gets_execute_concurrently_without_blocking_admission():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    release, two_started = threading.Event(), threading.Event()
    lock = threading.Lock()
    active = peak = 0

    def read(spec):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                two_started.set()
        assert release.wait(5)
        with lock:
            active -= 1
        return True

    arena = EmbeddingPrefetchBuffer(read, start=320, size=320, max_items=8, workers=2)
    try:
        arena.update_window(_window_specs(8))
        assert two_started.wait(5), "GETs were serialized instead of overlapping"
        assert arena.stats()["submitted"] == 8
        assert arena.stats()["active_reads"] == 8
        assert peak == 2
        release.set()
        _wait_window_reads(arena)
        assert arena.stats()["completed"] == 8
        assert peak == 2
    finally:
        release.set()
        arena.shutdown()


def test_prefetch_window_cancelled_and_demand_started_items_do_not_get_retried():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    calls = []
    arena = EmbeddingPrefetchBuffer(
        lambda spec: calls.append(spec.identifier) or True,
        start=40,
        size=40,
        max_items=3,
    )
    specs = _window_specs(3)
    try:
        arena.update_window(specs)
        _wait_window_reads(arena)
        assert arena.stats()["pending_items"] == 2
        arena.release_request("R1")
        assert arena.acquire(specs[2]) is None  # formal demand takes over
        assert arena.stats()["pending_items"] == 0
        assert arena.acquire(specs[0]) is not None
        arena.release("0", copied=True)
        arena.update_window([specs[0], specs[2]])
        assert calls == ["0"]
        assert arena.stats()["pending_items"] == 0
    finally:
        arena.shutdown()


def test_prefetch_window_removal_preserves_active_writer_until_next_round():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    entered, release = threading.Event(), threading.Event()
    calls = []

    def read(spec):
        calls.append(spec.identifier)
        entered.set()
        assert release.wait(5)
        return True

    arena = EmbeddingPrefetchBuffer(read, start=40, size=40, max_items=1)
    specs = _window_specs(2)
    try:
        arena.update_window(specs[:1])
        assert entered.wait(5)
        arena.update_window(specs[1:])
        assert arena.stats()["pending_items"] == 1
        assert calls == ["0"]
        release.set()
        _wait_window_reads(arena)
        arena.update_window(specs[1:])
        _wait_window_reads(arena)
        assert calls == ["0", "1"]
        assert arena.stats()["peak_bytes"] == 40
    finally:
        release.set()
        arena.shutdown()


def test_scheduler_incremental_add_only_no_scan_or_idle_step_resend(
    store_admission_scheduler,
):
    scheduler, manager = store_admission_scheduler
    scheduler._prefetch_buffer_bytes = 40
    for i in range(300):
        scheduler.on_new_request(_store_request("R" + str(i), {str(i): SPEC}))
    notifier = scheduler._scheduler_prefetch
    notifier.flush()
    before = notifier.stats()
    for _ in range(100):
        meta = scheduler.build_connector_meta(_empty_store_step())
        assert not meta.store_loads
        assert not scheduler.has_pending_push_work()
    assert notifier.stats()["sequence"] == before["sequence"] == 300
    assert notifier.stats()["added_requests"] == 300
    assert not hasattr(scheduler, "_store_prefetch_requests")
    assert not hasattr(scheduler, "_build_prefetch_window")
    assert scheduler._test_worker.stats()["registered_prefetch_requests"] == 300
    scheduler.request_finished(_store_request("R299", {"299": SPEC}))
    notifier.flush()
    assert scheduler._test_worker.stats()["registered_prefetch_requests"] == 299


def test_prefetch_pending_queue_cleared_before_reset_can_refill():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    for key in ("a", "b"):
        client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({"r": {"a": SPEC, "b": SPEC}}, set(), "cpu")
        _wait_store_prefetch(loader)
        assert loader._prefetch_buffer.stats()["pending_items"] == 1
        loader.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        loader.reset()
        assert native.batch_get_into.call_count == 1
        assert loader._prefetch_buffer.stats()["pending_items"] == 0
        assert loader._prefetch_buffer.stats()["retained_bytes"] == 0
    finally:
        loader.shutdown()
        client.close()


def test_prefetch_empty_candidate_queue_does_not_allocate_cpu_slab():
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    loader = store_loading.StoreLoadWorker(client, KEY, prefetch_buffer_bytes=40)
    try:
        loader.prefetch({}, set(), "cpu")
        assert client._read_buffer is None
        assert not native.registered
        assert loader._prefetch_buffer.stats()["pending_items"] == 0
    finally:
        loader.shutdown()
        client.close()


def _make_scheduler_prefetch(size=80, max_items=4):
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.scheduler_prefetch import (  # noqa: E501
        SchedulerEmbeddingPrefetch,
    )

    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=size)
    return SchedulerEmbeddingPrefetch(KEY, size, max_items, client=client), native


def test_scheduler_shared_read_copy_and_ack_lifetime(monkeypatch):
    prefetch, native = _make_scheduler_prefetch(40)
    value = torch.arange(4.0).reshape(2, 2)
    prefetch.client.put_tensor(make_embedding_key(KEY, "a"), value)
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    worker_client = store_client.MooncakeEmbeddingStoreClient(
        MemoryStore(), read_buffer_bytes=40
    )
    worker_client.store.batch_get_into = MagicMock(
        side_effect=AssertionError("Worker must not GET shared data")
    )
    worker = store_loading.StoreLoadWorker(worker_client, KEY)
    try:
        prefetch.update({"r": {"a": SPEC}})
        _wait_window_reads(prefetch.arena)
        spec = store_loading.StoreLoadSpec("a", SPEC, 0, "r")
        assert prefetch.ready("L", spec)
        load = prefetch.dispatch({"L": spec})["L"]
        worker.submit_shared("L", load, prefetch.descriptor, "cpu")
        reader = worker._shared_sources["L"]
        assert reader.region._is_creator is False
        assert (
            reader.client._read_buffer.untyped_storage().data_ptr()
            != prefetch.client._read_buffer.untyped_storage().data_ptr()
        )
        assert prefetch.stats()["retained_bytes"] == 40
        finished = threading.Event()
        monkeypatch.setattr(
            reader.client, "copy_completed", lambda copy, wait=False: finished.is_set()
        )
        monkeypatch.setattr(
            worker_client,
            "copy_completed",
            MagicMock(side_effect=AssertionError("wrong source completion client")),
        )
        cache = {}
        results, copied = worker.progress(cache, "cpu", lambda *_: None)
        assert results == {"L": True} and not copied and not cache
        prefetch.complete(results, copied)
        assert prefetch.stats()["retained_bytes"] == 40
        finished.set()
        results, copied = worker.progress(cache, "cpu", lambda *_: None)
        assert copied == {"L"}
        assert torch.equal(cache["a"], value)
        assert (
            prefetch.stats()["retained_bytes"] == 40
        )  # Worker completion alone does not free it
        prefetch.complete(results, copied)
        assert prefetch.stats()["retained_bytes"] == 0
        assert native.batch_get_into.call_count == 1
        assert worker_client.store.batch_get_into.call_count == 0
    finally:
        worker.shutdown()
        worker_client.close()
        prefetch.close()


def test_scheduler_inflight_join_waits_without_second_get():
    prefetch, native = _make_scheduler_prefetch(40)
    prefetch.client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    started, release = threading.Event(), threading.Event()
    original = native.batch_get_into

    def blocked(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    native.batch_get_into = MagicMock(side_effect=blocked)
    try:
        prefetch.update({"r": {"a": SPEC}})
        assert started.wait(5)
        spec = store_loading.StoreLoadSpec("a", SPEC, 0, "r")
        for _ in range(4):
            assert not prefetch.ready("L", spec)
        assert prefetch.stats()["borrowed_loads"] == 1
        release.set()
        _wait_window_reads(prefetch.arena)
        assert prefetch.ready("L", spec)
        assert prefetch.dispatch({"L": spec})["L"].success
        assert native.batch_get_into.call_count == 1
        prefetch.complete({}, {"L"})
    finally:
        release.set()
        prefetch.close()


def test_scheduler_miss_is_forwarded_without_worker_get():
    prefetch, native = _make_scheduler_prefetch(40)
    try:
        prefetch.update({"r": {"absent": SPEC}})
        _wait_window_reads(prefetch.arena)
        spec = store_loading.StoreLoadSpec("absent", SPEC, 0, "r")
        assert prefetch.ready("L", spec)
        assert not prefetch.dispatch({"L": spec})["L"].success
        prefetch.complete({"L": False}, set())
        assert (
            prefetch.stats()["borrowed_loads"]
            == prefetch.stats()["retained_bytes"]
            == 0
        )
    finally:
        prefetch.close()


def test_scheduler_cancel_does_not_release_an_active_get_destination():
    prefetch, native = _make_scheduler_prefetch(40)
    prefetch.client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    started, release = threading.Event(), threading.Event()
    original = native.batch_get_into

    def blocked(*args):
        started.set()
        assert release.wait(5)
        return original(*args)

    native.batch_get_into = blocked
    try:
        prefetch.update({"r": {"a": SPEC}})
        assert started.wait(5)
        assert not prefetch.ready("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r"))
        prefetch.request_finished("r")
        prefetch.reconcile(set())
        assert prefetch.stats()["retained_bytes"] == 40
        release.set()
        _wait_window_reads(prefetch.arena)
        prefetch.reconcile(set())
        assert prefetch.stats()["retained_bytes"] == 0
    finally:
        release.set()
        prefetch.close()


def test_scheduler_formal_fallback_is_not_prefetched_again():
    prefetch, native = _make_scheduler_prefetch(40)
    try:
        spec = store_loading.StoreLoadSpec("a", SPEC, 0, "r")
        _wait_shared_ready(prefetch, "L", spec)
        prefetch.update({"r": {"a": SPEC}})
        assert prefetch.stats()["submitted"] == 0
    finally:
        prefetch.close()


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


def test_scheduler_shared_pending_start_is_retained_until_get_done():
    prefetch, native = _make_scheduler_prefetch(40)
    prefetch.client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    entered, release = threading.Event(), threading.Event()
    read = native.batch_get_into

    def blocked(*args):
        entered.set()
        assert release.wait(5)
        return read(*args)

    native.batch_get_into = blocked
    scheduler = store_loading.StoreLoadScheduler(40)
    released = []
    try:
        prefetch.update({"r": {"a": SPEC}})
        assert entered.wait(5)
        assert not scheduler.ensure(
            "r",
            {"a": SPEC},
            lambda keys: {"a": lambda success: released.append(success)},
        )
        for _ in range(4):
            assert scheduler.metadata(prefetch.ready) == {}
        release.set()
        _wait_window_reads(prefetch.arena)
        starts = scheduler.metadata(prefetch.ready)
        assert len(starts) == 1
        shared = prefetch.dispatch(starts)
        assert len(shared) == 1
        assert scheduler.metadata(prefetch.ready) == {}
        prefetch.complete({}, set(starts))
        scheduler.complete({}, set(starts))
        assert released == [True]
    finally:
        release.set()
        prefetch.close()


def test_scheduler_unsafe_borrowed_get_retains_mapping_and_closes_threads():
    prefetch, native = _make_scheduler_prefetch(40)
    entered, release = threading.Event(), threading.Event()

    def unsafe(*args):
        entered.set()
        assert release.wait(5)
        return [-901]

    native.batch_get_into = unsafe
    prefetch.update({"r": {"a": SPEC}})
    assert entered.wait(5)
    assert not prefetch.ready("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r"))
    release.set()
    with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
        prefetch._leases["L"].future.result(timeout=5)
    with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
        prefetch.close()
    assert prefetch.arena._executor._shutdown
    assert prefetch.client._poisoned
    assert prefetch.client._read_buffer is not None
    assert native.registered


def test_scheduler_later_request_does_not_duplicate_an_active_normal_get():
    prefetch, native = _make_scheduler_prefetch(40)
    try:
        _wait_shared_ready(
            prefetch, "L", store_loading.StoreLoadSpec("a", SPEC, 0, "r1")
        )
        prefetch.update({"r2": {"a": SPEC}})
        assert prefetch.stats()["submitted"] == 0
        prefetch.complete({"L": False}, set())
        prefetch.update({"r3": {"a": SPEC}})
        _wait_window_reads(prefetch.arena)
        assert prefetch.stats()["submitted"] == 1
    finally:
        prefetch.close()


def _wait_shared_ready(prefetch, load_id, spec):
    import time

    deadline = time.monotonic() + 5
    while not prefetch.ready(load_id, spec):
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_shared_pool_prefetch_quota_and_demand_borrow_all_free_bytes():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    arena = EmbeddingPrefetchBuffer(
        lambda spec: True, start=0, size=240, max_items=8, byte_limit=80
    )
    specs = _window_specs(7)
    try:
        arena.update_window(specs[:3])
        _wait_window_reads(arena)
        assert arena.stats()["prefetch_bytes"] == 80
        assert arena.stats()["pending_items"] == 1
        actual = [arena.reserve_demand(str(i), specs[i]) for i in range(3, 7)]
        assert all(spec is not None for spec in actual)
        assert arena.stats()["demand_bytes"] == 160
        assert arena.stats()["retained_bytes"] == 240
        spans = [
            (entry.spec.offset, entry.spec.offset + 40)
            for entry in arena._entries.values()
        ]
        spans += [(spec.offset, spec.offset + 40) for spec in actual]
        spans.sort()
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        for i in range(3, 7):
            arena.release_demand(str(i))
        assert arena.acquire(specs[0]) is not None
        arena.release("0", copied=True)
        _wait_window_reads(arena)
        assert (
            arena.stats()["prefetch_bytes"] == 80
        )  # released quota filled by queued image2
        assert arena.stats()["peak_bytes"] <= 240
    finally:
        arena.discard_pending()
        arena.shutdown()


def test_shared_pool_formal_read_can_use_entire_pool_and_reclaim_ready_prefetch():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    arena = EmbeddingPrefetchBuffer(
        lambda spec: True, start=0, size=240, max_items=8, byte_limit=80
    )
    big = store_loading.StoreLoadSpec(
        "big", TensorSpec((1, 54), "torch.float32", 216), 0, "formal"
    )
    try:
        arena.update_window(_window_specs(2))
        _wait_window_reads(arena)
        assert arena.stats()["prefetch_bytes"] == 80
        actual = arena.reserve_demand("big", big)
        assert actual is not None and actual.offset == 0
        assert arena.stats()["demand_bytes"] == 240
        assert arena.stats()["prefetch_bytes"] == 0
        assert arena.stats()["reclaimed_for_demand"] == 2
        arena.release_demand("big")
    finally:
        arena.shutdown()


def test_shared_pool_cannot_reclaim_active_get_or_borrowed_h2d():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    entered, release = threading.Event(), threading.Event()

    def read(spec):
        entered.set()
        assert release.wait(5)
        return True

    arena = EmbeddingPrefetchBuffer(read, start=0, size=80, max_items=4, byte_limit=40)
    small = _window_specs(1)[0]
    big = store_loading.StoreLoadSpec(
        "big", TensorSpec((2, 7), "torch.float32", 56), 0, "formal"
    )
    try:
        arena.update_window([small])
        assert entered.wait(5)
        assert arena.reserve_demand("big", big) is None
        release.set()
        _wait_window_reads(arena)
        assert arena.acquire(small) is not None
        assert arena.reserve_demand("big", big) is None
        arena.release("0", copied=True)
        assert arena.reserve_demand("big", big) is not None
        arena.release_demand("big")
    finally:
        release.set()
        arena.shutdown()


def test_unified_pool_scheduler_demand_and_prefetch_exact_tensors_no_worker_get():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.scheduler_prefetch import (  # noqa: E501
        SchedulerEmbeddingPrefetch,
    )

    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=240)
    prefetch = SchedulerEmbeddingPrefetch(KEY, 240, 8, client=client, prefetch_bytes=80)
    for i in range(6):
        client.put_tensor(make_embedding_key(KEY, str(i)), torch.full((2, 2), float(i)))
    native.batch_get_into = MagicMock(wraps=native.batch_get_into)
    dummy = store_client.MooncakeEmbeddingStoreClient(
        MemoryStore(), read_buffer_bytes=240
    )
    dummy.store.batch_get_into = MagicMock(side_effect=AssertionError("Worker GET"))
    worker = store_loading.StoreLoadWorker(dummy, KEY)
    specs = _window_specs(6)
    try:
        prefetch.update({"R0": {"0": SPEC}, "R1": {"1": SPEC}})
        _wait_window_reads(prefetch.arena)
        for i in range(2, 6):
            _wait_shared_ready(prefetch, str(i), specs[i])
        assert prefetch.stats()["demand_bytes"] == 160
        assert prefetch.stats()["prefetch_bytes"] == 80
        assert prefetch.stats()["retained_bytes"] == 240
        for i in range(6):
            load_id = str(i)
            _wait_shared_ready(prefetch, load_id, specs[i])
            load = prefetch.dispatch({load_id: specs[i]})[load_id]
            worker.submit_shared(load_id, load, prefetch.descriptor, "cpu")
            cache = {}
            results, copied = worker.progress(cache, "cpu", lambda *_: None)
            assert torch.equal(cache[str(i)], torch.full((2, 2), float(i)))
            prefetch.complete(results, copied)
        assert native.batch_get_into.call_count == 6
        assert dummy.store.batch_get_into.call_count == 0
        assert dummy._read_buffer is None
        assert prefetch.stats()["retained_bytes"] == 0
    finally:
        worker.shutdown()
        dummy.close()
        prefetch.close()


def test_shared_pool_public_size_configuration_and_alias_conflict():
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    extra = config.ec_transfer_config.ec_connector_extra_config
    extra.update(
        cross_encoder_cache=True,
        store_cpu_buffer_bytes=240,
        store_prefetch_buffer_bytes=80,
    )
    parsed = MooncakeECConfig.from_vllm_config(config)
    assert (
        parsed.store_read_buffer_bytes == 240
        and parsed.store_prefetch_buffer_bytes == 80
    )
    extra["store_read_buffer_bytes"] = 160
    with pytest.raises(ValueError, match="conflicts"):
        MooncakeECConfig.from_vllm_config(config)


def test_shared_pool_prefetch_can_allocate_beyond_quota_offset():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.prefetch import (  # noqa: E501
        EmbeddingPrefetchBuffer,
    )

    arena = EmbeddingPrefetchBuffer(
        lambda spec: True, start=0, size=240, max_items=8, byte_limit=80
    )
    demand = store_loading.StoreLoadSpec(
        "formal", TensorSpec((1, 34), "torch.float32", 136), 0, "formal"
    )
    try:
        actual = arena.reserve_demand("formal", demand)
        assert actual.offset == 0
        arena.update_window(_window_specs(2))
        _wait_window_reads(arena)
        assert {entry.spec.offset for entry in arena._entries.values()} == {160, 200}
        assert arena.stats()["prefetch_bytes"] == 80
        assert arena.stats()["retained_bytes"] == 240
        arena.release_demand("formal")
    finally:
        arena.shutdown()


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


def test_enqueue_notification_worker_get_before_any_model_step(monkeypatch):
    # This path must not create a shared-memory mapping or Scheduler native client.
    import os

    monkeypatch.setattr(
        os, "statvfs", MagicMock(side_effect=AssertionError("unexpected /dev/shm"))
    )
    loader, sender, client, native = _worker_notifier_pair()
    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        native.batch_get_into = MagicMock(wraps=native.batch_get_into)
        sender.add("r", {"a": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert native.batch_get_into.call_count == 1
        assert loader.stats()["completed"] == 1
        assert not loader._reads and not loader._waiting and not loader._copying
        assert (
            loader.stats()["worker_side"] == 1 and loader.stats()["scheduler_side"] == 0
        )
        loader.submit("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        cache = {}
        results, copied = loader.progress(cache, "cpu", lambda *_: None)
        assert copied == {"L"} and torch.equal(cache["a"], torch.ones(2, 2))
        assert loader.stats()["retained_bytes"] == 0
        assert native.batch_get_into.call_count == 1
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_notification_independent_while_main_thread_is_busy():
    import time

    loader, sender, client, native = _worker_notifier_pair()
    entered, release = threading.Event(), threading.Event()
    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        read = native.batch_get_into

        def blocked(*args):
            entered.set()
            assert release.wait(5)
            return read(*args)

        native.batch_get_into = blocked
        started = time.monotonic()
        sender.add("r", {"a": SPEC})
        assert time.monotonic() - started < 0.5
        # No Worker model callback is invoked; only its receiver and GET threads run.
        assert entered.wait(5)
        sender.flush()
        assert loader.stats()["active_reads"] == 1
        release.set()
        _wait_worker_prefetch(loader)
    finally:
        release.set()
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_pool_delay_h2d_protects_range_and_releases_locally(monkeypatch):
    loader, sender, client, native = _worker_notifier_pair(80, 40)
    done = threading.Event()
    try:
        for key in ("a", "b"):
            client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
        monkeypatch.setattr(
            client, "copy_completed", lambda copy, wait=False: done.is_set()
        )
        sender.add("r1", {"a": SPEC})
        sender.add("r2", {"b": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        loader.submit("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r1"), "cpu")
        cache = {}
        results, copied = loader.progress(cache, "cpu", lambda *_: None)
        assert results == {"L": True} and not copied and not cache
        assert loader.stats()["leased_items"] == 1
        assert loader.stats()["pending_items"] == 1
        done.set()
        _, copied = loader.progress(cache, "cpu", lambda *_: None)
        assert copied == {"L"}
        _wait_worker_prefetch(loader)
        assert (
            loader.stats()["submitted"] == 2
        )  # locally refilled, no Scheduler ack needed
        assert loader.stats()["retained_bytes"] == 40
    finally:
        done.set()
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_notification_reset_barrier_prevents_stale_snapshot_restart():
    loader, sender, client, native = _worker_notifier_pair()
    try:
        sequence = sender.add("old", {"a": SPEC})
        old = {
            "events": [
                dict(
                    sequence=sequence,
                    kind="add",
                    request="old",
                    items=[["a", list(SPEC.shape), SPEC.dtype, SPEC.nbytes]],
                )
            ]
        }
        sender.flush()
        _wait_worker_prefetch(loader)
        sender.reset()
        stats = loader.stats()
        before = stats["submitted"]
        assert stats["retained_bytes"] == stats["pending_items"] == 0
        loader.apply_notification(old)
        assert loader.stats()["submitted"] == before
        assert loader.stats()["notification_sequence"] > old["events"][0]["sequence"]
        sender.add("new", {"b": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert loader.stats()["submitted"] == before + 1
    finally:
        sender.close()
        loader.shutdown()
        client.close()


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


def test_incremental_events_not_lost_before_worker_ready_and_queue_exceeds128():
    import uuid

    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.worker_prefetch import (  # noqa: E501
        PrefetchNotifier,
        WorkerPinnedLoader,
    )

    address = "ipc://@ec-incremental-delayed-" + uuid.uuid4().hex
    sender = PrefetchNotifier(address, timeout_s=5)
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=240)
    loader = WorkerPinnedLoader(client, KEY, 80, "cpu")
    try:
        for i in range(300):
            client.put_tensor(make_embedding_key(KEY, str(i)), torch.ones(2, 2))
            assert sender.add("R" + str(i), {str(i): SPEC})
        assert sender.stats()["added_requests"] == 300
        loader.start_notifications(address)
        sender.flush()
        _wait_worker_prefetch(loader)
        stats = loader.stats()
        assert stats["registered_prefetch_requests"] == 300
        assert stats["submitted"] == 2 and stats["pending_items"] == 298
        assert stats["prefetch_bytes"] == 80
        sender.reset()
        assert loader.stats()["retained_bytes"] == loader.stats()["pending_items"] == 0
        assert loader.stats()["registered_prefetch_requests"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_pool_requests_pinned_torch_empty_without_shared_memory(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.worker_prefetch import (  # noqa: E501
        WorkerPinnedLoader,
    )

    allocations = []
    original = torch.empty

    def allocate(*args, **kwargs):
        allocations.append(dict(kwargs))
        return original(*args, **dict(kwargs, pin_memory=False))

    monkeypatch.setattr(torch, "empty", allocate)
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=240)
    loader = WorkerPinnedLoader(client, KEY, 80, "cuda")
    try:
        assert len(allocations) == 1
        assert (
            allocations[0]["device"] == "cpu" and allocations[0]["pin_memory"] is True
        )
        assert loader.pool.client is client
        assert client._read_buffer.numel() == 240
    finally:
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


def test_incremental_queue_two_hundred_images_consumed_without_resending_adds():
    import time

    loader, sender, client, native = _worker_notifier_pair(240, 80)
    try:
        for i in range(200):
            client.put_tensor(
                make_embedding_key(KEY, str(i)), torch.full((2, 2), float(i))
            )
        native.batch_get_into = MagicMock(wraps=native.batch_get_into)
        for i in range(200):
            sender.add("R" + str(i), {str(i): SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert loader.stats()["pending_items"] == 198
        for i in range(200):
            key = str(i)
            loader.submit(
                key, store_loading.StoreLoadSpec(key, SPEC, 0, "R" + key), "cpu"
            )
            cache = {}
            deadline = time.monotonic() + 5
            while key not in cache:
                loader.progress(cache, "cpu", lambda *_: None)
                assert time.monotonic() < deadline
                time.sleep(0.001)
            assert torch.equal(cache[key], torch.full((2, 2), float(i)))
        assert native.batch_get_into.call_count == 200
        assert sender.stats()["sequence"] == 200  # no per-step resends
        assert loader.stats()["retained_bytes"] == loader.stats()["pending_items"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_incremental_priority_and_cancel_affect_only_worker_pending_queue():
    loader, sender, client, native = _worker_notifier_pair(80, 40)
    try:
        for key in "abc":
            client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
        native.batch_get_into = MagicMock(wraps=native.batch_get_into)
        for key in "abc":
            sender.add(key, {key: SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert list(loader.pool.arena._pending) == ["b", "c"]
        sender.prioritize(["c"])
        sender.cancel("b")
        sender.flush()
        assert list(loader.pool.arena._pending) == ["c"]
        loader.submit("a", store_loading.StoreLoadSpec("a", SPEC, 0, "a"), "cpu")
        loader.progress({}, "cpu", lambda *_: None)
        _wait_worker_prefetch(loader)
        assert native.batch_get_into.call_count == 2
        assert native.batch_get_into.call_args.args[0] == [make_embedding_key(KEY, "c")]
        assert loader.stats()["priority_events"] == 1
        assert loader.stats()["pending_cancelled"] == 1
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_incremental_notification_byte_backpressure_preserves_control_events():
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.worker_prefetch import (  # noqa: E501
        PrefetchNotifier,
    )

    loader, original, client, native = _worker_notifier_pair()
    original.close()
    sender = PrefetchNotifier(
        loader._notification_server.address, timeout_s=5, max_pending_bytes=1
    )
    try:
        assert sender.add("r", {"a": SPEC}) is False
        assert sender.stats()["add_backpressure"] == 1
        sender.cancel("r")
        sender.flush()
        sender.reset()
        assert loader.stats()["cancel_events"] == 1
        assert loader.stats()["submitted"] == 0
    finally:
        sender.close()
        loader.shutdown()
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


def test_late_incremental_add_after_formal_get_completion_does_not_get_again():
    import time

    loader, sender, client, native = _worker_notifier_pair()
    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        native.batch_get_into = MagicMock(wraps=native.batch_get_into)
        loader.submit("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        cache = {}
        deadline = time.monotonic() + 5
        while "a" not in cache:
            loader.progress(cache, "cpu", lambda *_: None)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert native.batch_get_into.call_count == 1
        assert loader.stats()["retained_bytes"] == 0
        # ADD arrives after demand has already completed and disappeared from
        # the active normal-load map. It must not revive a speculative GET.
        sender.add("r", {"a": SPEC})
        sender.flush()
        assert loader.stats()["pending_items"] == loader.stats()["active_reads"] == 0
        assert native.batch_get_into.call_count == 1
        sender.cancel("r")
        sender.flush()
        assert not loader.pool.arena._consumed
        assert not loader.pool.arena._consumed_requests
        assert not loader.pool.arena._request_keys
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_formal_takeover_removes_deferred_prefetch_even_when_no_range_available():
    import time

    loader, sender, client, native = _worker_notifier_pair(80, 40)
    release = threading.Event()
    entered = threading.Event()
    try:
        for key in "abc":
            client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
        original = native.batch_get_into

        def blocked(keys, *args):
            if keys == [make_embedding_key(KEY, "b")]:
                entered.set()
                assert release.wait(5)
            return original(keys, *args)

        native.batch_get_into = MagicMock(side_effect=blocked)
        for key in "abc":
            sender.add(key, {key: SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        loader.submit("A", store_loading.StoreLoadSpec("a", SPEC, 0, "a"), "cpu")
        # Hold A as an admitted H2D user without publishing it yet.
        assert loader.pool.ready("A", loader._waiting["A"])
        loader.submit("B", store_loading.StoreLoadSpec("b", SPEC, 0, "b"), "cpu")
        assert not loader.pool.ready("B", loader._waiting["B"])
        assert entered.wait(5)
        assert "b" not in loader.pool.arena._pending
        loader.submit("C", store_loading.StoreLoadSpec("c", SPEC, 0, "c"), "cpu")
        assert not loader.pool.ready(
            "C", loader._waiting["C"]
        )  # both40-byte ranges protected
        assert "c" not in loader.pool.arena._pending
        assert "C" in loader._waiting
        release.set()
        cache = {}
        deadline = time.monotonic() + 5
        while not all(key in cache for key in "abc"):
            loader.progress(cache, "cpu", lambda *_: None)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert native.batch_get_into.call_count == 3
        assert loader.stats()["retained_bytes"] == loader.stats()["pending_items"] == 0
    finally:
        release.set()
        sender.close()
        loader.shutdown()
        client.close()


def test_cancel_cleans_formal_takeover_marker_when_add_was_never_delivered():
    import time

    loader, sender, client, native = _worker_notifier_pair()
    try:
        loader.submit("missing", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        deadline = time.monotonic() + 5
        while True:
            results, _ = loader.progress({}, "cpu", lambda *_: None)
            if results.get("missing") is False:
                break
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert ("r", "a") in loader.pool.arena._consumed
        sender.cancel("r")
        sender.flush()
        assert (
            not loader.pool.arena._consumed and not loader.pool.arena._consumed_requests
        )
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_prefetch_over_128_admitted_by_bytes_and_refills_after_h2d():
    # 40 bytes/object: 200 fit the speculative quota, 250 the unified pool.
    # This must cross the former 128-entry gate, stop by bytes, and retain FIFO.
    import time

    loader, sender, client, native = _worker_notifier_pair(10000, 8000)
    try:
        for i in range(300):
            client.put_tensor(make_embedding_key(KEY, str(i)), torch.ones(2, 2))
        native.batch_get_into = MagicMock(wraps=native.batch_get_into)
        for i in range(300):
            sender.add("R" + str(i), {str(i): SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        stats = loader.stats()
        assert stats["submitted"] == stats["buffered_items"] == 200
        assert stats["prefetch_bytes"] == stats["peak_bytes"] == 8000
        assert stats["pending_items"] == 100
        assert native.batch_get_into.call_count == 200
        for i in range(300):
            key = str(i)
            loader.submit(
                key, store_loading.StoreLoadSpec(key, SPEC, 0, "R" + key), "cpu"
            )
            cache = {}
            deadline = time.monotonic() + 5
            while key not in cache:
                loader.progress(cache, "cpu", lambda *_: None)
                assert time.monotonic() < deadline
                time.sleep(0.001)
            assert torch.equal(cache[key], torch.ones(2, 2))
            assert loader.stats()["prefetch_bytes"] <= 8000
            assert loader.stats()["retained_bytes"] <= 10000
        assert native.batch_get_into.call_count == 300
        assert loader.stats()["retained_bytes"] == loader.stats()["pending_items"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_worker_prefetch_misses_do_not_exhaust_item_slots_or_payload_bytes():
    # Misses retain request-scoped metadata, never block later hits by item count.
    loader, sender, client, native = _worker_notifier_pair(10000, 8000)
    try:
        for i in range(140):
            sender.add("R" + str(i), {str(i): SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert loader.stats()["misses"] == 140
        assert loader.stats()["prefetch_bytes"] == 0
        for i in range(140, 280):
            client.put_tensor(make_embedding_key(KEY, str(i)), torch.ones(2, 2))
            sender.add("R" + str(i), {str(i): SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        stats = loader.stats()
        assert stats["submitted"] == stats["tracked_items"] == 280
        assert stats["completed"] == stats["buffered_items"] == 140
        assert stats["prefetch_bytes"] == 5600
        assert stats["pending_items"] == 0
        sender.reset()
        assert loader.stats()["retained_bytes"] == loader.stats()["tracked_items"] == 0
    finally:
        sender.close()
        loader.shutdown()
        client.close()


def test_store_save_over_128_items_uses_storage_byte_budget_only(backend):
    # Keep all futures pending: the former item cap must not reject tiny tensors.
    futures = [Future() for _ in range(300)]
    backend.max_pending_bytes = 300 * 16
    try:
        with patch.object(backend._executor, "submit", side_effect=futures):
            for i in range(300):
                assert backend._enqueue_save(str(i), torch.ones(2, 2))
            assert backend._pending_bytes == 4800
            assert not backend._enqueue_save("over-budget", torch.ones(2, 2))
        stats = backend.save_admission_stats()
        assert stats["pending_items"] == stats["high_water_pending_items"] == 300
        assert stats["byte_limit"] == 1
        assert "max_pending_items" not in stats and "item_limit" not in stats
        for future in futures:
            future.set_result(None)
        backend.reap()
        assert backend._pending_bytes == 0 and not backend._pending
    finally:
        for future in futures:
            if not future.done():
                future.set_result(None)
        backend.reap()


def test_formal_store_scheduler_over_128_uses_receive_bytes_not_item_cap():
    # GPU admission accepts the whole group. CPU ranges serialize the reads.
    scheduler = store_loading.StoreLoadScheduler(40)
    outputs = {str(i): SPEC for i in range(300)}
    published = []

    def reserve(keys):
        return {
            key: lambda success, key=key: published.append((key, success))
            for key in keys
        }

    assert not scheduler.ensure("r", outputs, reserve)
    assert len(scheduler._entries) == 300
    for _ in range(300):
        loads = scheduler.metadata()
        assert len(loads) == 1
        load_id, spec = next(iter(loads.items()))
        assert spec.offset == 0
        assert 24 + spec.output.nbytes == 40
        scheduler.complete({load_id: True}, {load_id})
    assert len(published) == 300 and all(success for _, success in published)
    assert not scheduler.has_pending()


def test_diagnostic_native_capacity_code_preserved_without_retry():
    native = MemoryStore()
    native.batch_put_from_multi_buffers = MagicMock(return_value=[-200])
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=240)
    try:
        with pytest.raises(store_client.EmbeddingStoreOperationError) as caught:
            client.put_tensor("capacity", torch.ones(2, 2))
        assert caught.value.native_code == -200
        assert "native_code=-200" in str(caught.value)
        assert native.batch_put_from_multi_buffers.call_count == 1
    finally:
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_optimized_notification_proceeds_during_model_copy_submission(workers):
    # Artificially pause model copy setup: receiver must still register ADD.
    loader, sender, client, native = _worker_notifier_pair(workers=workers)
    entered, release = threading.Event(), threading.Event()
    original = store_loading.StoreLoadWorker.progress
    failures = []

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    def run():
        try:
            loader.progress({}, "cpu", lambda *_: None)
        except BaseException as e:
            failures.append(e)

    worker = threading.Thread(target=run)
    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        with patch.object(store_loading.StoreLoadWorker, "progress", paused):
            worker.start()
            assert entered.wait(5)
            sender.add("r", {"a": SPEC})
            sender.flush()
            _wait_worker_prefetch(loader)
            assert loader.stats()["completed"] == 1
            assert not release.is_set()  # progress remains paused but ADD/GET finished
            release.set()
            worker.join(5)
        assert not worker.is_alive() and not failures
    finally:
        release.set()
        if worker.is_alive():
            worker.join(5)
        sender.close()
        loader.shutdown()
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_optimized_reset_waits_for_progress_without_blocking_state_lock(workers):
    import time

    loader, sender, client, native = _worker_notifier_pair(workers=workers)
    entered, release, reset_done = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    original = store_loading.StoreLoadWorker.progress
    failures = []

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    def progress():
        try:
            loader.progress({}, "cpu", lambda *_: None)
        except BaseException as e:
            failures.append(e)

    def reset():
        try:
            sender.reset()
            reset_done.set()
        except BaseException as e:
            failures.append(e)

    model = threading.Thread(target=progress)
    control = threading.Thread(target=reset)
    try:
        with patch.object(store_loading.StoreLoadWorker, "progress", paused):
            model.start()
            assert entered.wait(5)
            control.start()
            # State queries remain usable while RESET waits for model progress.
            deadline = time.monotonic() + 5
            while not sender.stats()["pending_events"]:
                assert time.monotonic() < deadline
                time.sleep(0.001)
            assert loader.stats()["retained_bytes"] == 0
            assert not reset_done.is_set()
            release.set()
            model.join(5)
            control.join(5)
        assert not model.is_alive() and not control.is_alive()
        assert reset_done.is_set() and not failures
    finally:
        release.set()
        for thread in (model, control):
            if thread.is_alive():
                thread.join(5)
        sender.close()
        loader.shutdown()
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_optimized_formal_submit_starts_get_before_progress_and_deduplicates_add(
    workers,
):
    loader, sender, client, native = _worker_notifier_pair(workers=workers)
    entered, release = threading.Event(), threading.Event()
    original = native.batch_get_into

    def read(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    try:
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
        native.batch_get_into = MagicMock(side_effect=read)
        loader.submit("L", store_loading.StoreLoadSpec("a", SPEC, 0, "r"), "cpu")
        assert entered.wait(5)  # no progress() call was needed to start the read
        sender.add("r", {"a": SPEC})
        sender.flush()
        assert loader.stats()["submitted"] == 0
        release.set()
        import time

        cache = {}
        deadline = time.monotonic() + 5
        while "a" not in cache:
            loader.progress(cache, "cpu", lambda *_: None)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert native.batch_get_into.call_count == 1
    finally:
        release.set()
        sender.close()
        loader.shutdown()
        client.close()


def test_optimized_copy_stream_reused_without_real_cuda(monkeypatch):
    import contextlib

    from vllm.platforms import current_platform

    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    original_empty = torch.empty
    stream_factory = MagicMock(side_effect=lambda **_: object())
    event_factory = MagicMock(side_effect=lambda: MagicMock())
    monkeypatch.setattr(torch, "Stream", stream_factory)
    monkeypatch.setattr(torch, "Event", event_factory)
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda _: object())
    monkeypatch.setattr(current_platform, "stream", lambda _: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *_: None)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *args, **kwargs: original_empty(*args, **{**kwargs, "device": "cpu"}),
    )
    try:
        client.prepare_read_buffer(torch.device("cpu"))
        copies = [
            client.copy_tensor_from_buffer("a", SPEC, 0, torch.device("cuda"))
            for _ in range(3)
        ]
        assert stream_factory.call_count == 1
        assert event_factory.call_count == 3
        assert all(copy.stream is copies[0].stream for copy in copies)
        assert len({id(copy.ready) for copy in copies}) == 3
    finally:
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_optimized_cancel_during_copy_keeps_borrowed_range_and_refills_afterward(
    workers,
):
    loader, sender, client, native = _worker_notifier_pair(80, 40, workers=workers)
    entered, release = threading.Event(), threading.Event()
    original = client.copy_tensor_from_buffer
    errors = []
    cache = {}

    def copy(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    def progress():
        try:
            loader.progress(cache, "cpu", lambda *_: None)
        except BaseException as e:
            errors.append(e)

    thread = threading.Thread(target=progress)
    try:
        for key in "ab":
            client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
        sender.add("ra", {"a": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        loader.submit("La", store_loading.StoreLoadSpec("a", SPEC, 0, "ra"), "cpu")
        with patch.object(client, "copy_tensor_from_buffer", copy):
            thread.start()
            assert entered.wait(5)
            sender.add("rb", {"b": SPEC})
            sender.cancel("ra")
            sender.flush()
            with loader.pool.arena._lock:
                assert loader.pool.arena._entries["a"].users == 1
                assert "b" in loader.pool.arena._pending
            assert loader.stats()["prefetch_bytes"] == 40
            release.set()
            thread.join(5)
        assert not thread.is_alive() and not errors
        assert torch.equal(cache["a"], torch.ones(2, 2))
        _wait_worker_prefetch(loader)
        assert "b" in loader.pool.arena._entries
        assert loader.stats()["released_after_copy"] == 1
    finally:
        release.set()
        if thread.is_alive():
            thread.join(5)
        sender.close()
        loader.shutdown()
        client.close()


@pytest.mark.parametrize("workers", [2, 4])
def test_configured_prefetch_parallelism_is_bounded_and_formal_get_stays_independent(
    workers,
):
    # Block speculative native reads: configured parallelism must be reached,
    # and a formal demand must still complete on its independent executor.
    loader, sender, client, native = _worker_notifier_pair(640, 480, workers=workers)
    gate, saturated = threading.Event(), threading.Event()
    guard = threading.Lock()
    active = peak = calls = 0
    original = native.batch_get_into

    def read(*args, **kwargs):
        nonlocal active, peak, calls
        if "prefetch" not in threading.current_thread().name:
            return original(*args, **kwargs)
        with guard:
            active += 1
            calls += 1
            peak = max(peak, active)
            if active == workers:
                saturated.set()
        try:
            assert gate.wait(5)
            return original(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    try:
        for key in [str(i) for i in range(8)] + ["formal"]:
            client.put_tensor(make_embedding_key(KEY, key), torch.ones(2, 2))
        native.batch_get_into = read
        sender.add("r", {str(i): SPEC for i in range(8)})
        sender.flush()
        assert saturated.wait(5)
        loader.submit("L", store_loading.StoreLoadSpec("formal", SPEC, 0, "d"), "cpu")
        import time

        cache = {}
        deadline = time.monotonic() + 5
        while "formal" not in cache:
            loader.progress(cache, "cpu", lambda *_: None)
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert torch.equal(cache["formal"], torch.ones(2, 2))
        assert not gate.is_set()
        gate.set()
        _wait_worker_prefetch(loader)
        assert peak == workers and calls == 8
        sender.reset()
        assert loader.stats()["retained_bytes"] == 0
        assert loader.stats()["pending_items"] == 0
        # Reset leaves this configured executor usable for another request.
        sender.add("r2", {"0": SPEC})
        sender.flush()
        _wait_worker_prefetch(loader)
        assert loader.stats()["completed"] == 9
    finally:
        gate.set()
        sender.close()
        loader.shutdown()
        client.close()
    assert not any(t.is_alive() for t in loader.pool.arena._executor._threads)


@pytest.mark.parametrize("workers", [2, 4, None])
def test_prefetch_workers_connector_config_default_and_override(workers):
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_read_buffer_bytes=80,
    )
    if workers is not None:
        config.ec_transfer_config.ec_connector_extra_config[
            "store_prefetch_workers"
        ] = workers
    assert MooncakeECConfig.from_vllm_config(config).store_prefetch_workers == (
        workers or 4
    )


@pytest.mark.parametrize("workers", [0, -1, True, 2.5, "bad"])
def test_prefetch_workers_reject_invalid_connector_config(workers):
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        store_prefetch_workers=workers
    )
    with pytest.raises(ValueError, match="store_prefetch_workers"):
        MooncakeECConfig.from_vllm_config(config)
