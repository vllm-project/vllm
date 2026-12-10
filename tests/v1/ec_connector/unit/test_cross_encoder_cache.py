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
        max_pending_items=32,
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
    backend.max_pending_items = 2
    backend.max_pending_bytes = batch.nbytes
    with patch.object(backend._executor, "submit", side_effect=[first, last, separate]):
        assert backend._enqueue_save("a", batch[:2])
        assert backend._enqueue_save("b", batch[2:])
        assert backend._pending_bytes == batch.nbytes
        assert not backend._enqueue_save("a", batch[:2])
        assert not backend._enqueue_save("extra", batch[:1])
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


def test_lookup_prefetch_consumes_only_requested_keys(backend):
    lookup = store_loading.StoreLookupPrefetcher(
        backend.lookup_inputs, max_items=2, ttl_s=2
    )
    try:
        assert lookup.submit("request", {"cat": SPEC, "missing": SPEC})
        result, _ = lookup._entries["request"].future.result(timeout=5)
        assert lookup.take("request", {"cat": SPEC}) == {"cat": False}
        assert result == {"missing": False}
        assert lookup.take("request", {"cat": SPEC}) == {}
        assert not lookup.submit("too-large", dict.fromkeys(("a", "b"), SPEC))
        assert lookup.submit("next", {"dog": SPEC})
        assert lookup.take("request", {"missing": SPEC}) == {"missing": False}
        assert lookup.take("request", {"missing": SPEC}) is None
    finally:
        lookup.shutdown()


def test_partial_lookup_consumption_does_not_refresh_ttl(backend, monkeypatch):
    lookup = store_loading.StoreLookupPrefetcher(
        backend.lookup_inputs, max_items=3, ttl_s=2
    )
    try:
        assert lookup.submit("request", dict.fromkeys(("a", "b", "c"), SPEC))
        _, completed = lookup._entries["request"].future.result(timeout=5)
        monkeypatch.setattr(store_loading.time, "monotonic", lambda: completed + 1)
        assert lookup.take("request", {"a": SPEC}, wait=False) == {"a": False}
        assert lookup.take("request", {"b": SPEC}, wait=False) == {"b": False}
        monkeypatch.setattr(store_loading.time, "monotonic", lambda: completed + 2.5)
        assert lookup.take("request", {"c": SPEC}, wait=False) is None
        assert lookup.submit("next", dict.fromkeys(("a", "b", "c"), SPEC))
    finally:
        lookup.shutdown()


def test_cancelled_running_lookup_remains_bounded_and_cannot_feed_new_request(
    backend, monkeypatch
):
    started, release = threading.Event(), threading.Event()
    native = backend.store_client.store
    original = native.batch_is_exist

    def exists(keys):
        started.set()
        assert release.wait(5)
        return original(keys)

    monkeypatch.setattr(native, "batch_is_exist", exists)
    lookup = store_loading.StoreLookupPrefetcher(
        backend.lookup_inputs,
        max_items=1,
        ttl_s=2,
    )
    try:
        assert lookup.submit("old", {"cat": SPEC})
        future = lookup._entries["old"].future
        assert started.wait(5)
        lookup.cancel("old")
        assert lookup.take("old", {"cat": SPEC}) is None
        assert not lookup.submit("new", {"cat": SPEC})
        release.set()
        future.result(timeout=5)
        assert lookup.submit("new", {"cat": SPEC})
        assert lookup.take("new", {"cat": SPEC}) == {"cat": False}
        assert backend.store_client._read_buffer is None
    finally:
        release.set()
        lookup.shutdown()


@pytest.mark.parametrize("lookup_failure", [False, True])
def test_scheduler_starts_lookup_before_worker_step(
    monkeypatch, tmp_path, lookup_failure
):
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
    from vllm.v1.request import Request

    monkeypatch.setattr(scheduler, "ensure_mooncake_available", lambda: None)
    monkeypatch.setenv("VLLM_HOST_IP", "127.0.0.1")
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_lookup_prefetch=True,
    )
    store_config = tmp_path / "store.json"
    store_config.write_text(
        json.dumps(
            {
                "mode": "standalone-store",
                "global_segment_size": 0,
                "local_buffer_size": 1048576,
                "enable_offload": True,
                "tenant_id": "encoder-team",
                "device_name_per_gpu": ["must-not-use-gpu"],
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(store_config))
    entered, release = threading.Event(), threading.Event()
    setups = []
    closed = threading.Event()

    class LookupStore(MemoryStore):
        def setup(self, *args, **kwargs):
            setups.append((args, kwargs))
            return 0

        def batch_is_exist(self, keys):
            entered.set()
            assert release.wait(5), "lookup was not released"
            if lookup_failure:
                raise OSError("Store unavailable")
            assert keys == [
                make_embedding_key(build_embedding_namespace(config), "cat")
            ]
            return [1]

        def close(self):
            assert release.is_set()
            closed.set()
            return super().close()

    native = LookupStore()
    module: Any = ModuleType("mooncake.store")
    module.MooncakeDistributedStore = lambda: native
    monkeypatch.setitem(sys.modules, "mooncake", ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", module)
    instance = scheduler.ECMooncakeScheduler(config)
    assert len(setups) == 1  # Ready before the first request arrives.
    assert not entered.is_set()
    request = Request(
        "request",
        [1, 2],
        SamplingParams(max_tokens=1),
        None,
        mm_features=[
            MultiModalFeatureSpec(
                data=None,
                modality="image",
                identifier="cat",
                mm_position=PlaceholderRange(offset=0, length=2),
            )
        ],
    )
    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )
    try:
        from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

        manager = EncoderCacheManager(32)
        instance.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
        instance.bind_encoder_cache_allocator(manager, 32)
        instance.on_new_request(request)
        # Query the native Store directly before any Worker model step.
        assert entered.wait(5)
        (tag,) = instance._lookup_requests.values()
        assert instance._lookup_prefetcher is not None
        release.set()
        future = instance._lookup_prefetcher._entries[tag].future
        if lookup_failure:
            with pytest.raises(store_client.EmbeddingStoreOperationError):
                future.result(timeout=5)
        else:
            future.result(timeout=5)
        assert not instance.ensure_cache_available(request, 0)
        meta = instance.build_connector_meta(output)
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        assert meta.store_lookup_hints == ({} if lookup_failure else {"cat": True})
        assert [spec.identifier for spec in meta.store_loads.values()] == ["cat"]
        assert instance.has_pending_push_work()
        instance.request_finished(request)
        instance.on_new_request(request)
        meta = instance.build_connector_meta(output)
        assert isinstance(meta, ECMooncakeConnectorMetadata)
        assert tag not in instance._lookup_prefetcher._entries
        instance.reset()
        assert not instance._lookup_requests
    finally:
        release.set()
        instance.close()
    assert closed.is_set()
    assert len(setups) == 1
    args, kwargs = setups[0]
    assert args[2:6] == (0, 0, "tcp", "")
    assert kwargs == {"tenant_id": "encoder-team"}
    assert not native.registered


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
        self.loader = store_loading.StoreLoadScheduler(buffer_bytes, 32)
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
        self.loader.request_finished(request_id)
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
        worker.submit(load_id, spec, "cpu", lookup_hint=True)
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
        worker.submit(next_load_id, next_spec, "cpu", lookup_hint=True)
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
    worker.submit(
        "timeout", store_loading.StoreLoadSpec("a", SPEC, 0), "cpu", lookup_hint=True
    )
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
        store_lookup_prefetch=False,
        store_read_buffer_bytes=getattr(request, "param", 80),
    )
    instance = scheduler.ECMooncakeScheduler(config)
    manager = EncoderCacheManager(16, enable_events=True)
    instance.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    instance.bind_encoder_cache_allocator(manager, 8)
    try:
        yield instance, manager
    finally:
        instance.close()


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
        worker.submit(load_id, meta.store_loads[load_id], "cpu", lookup_hint=True)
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
        worker.submit(load_id, spec, "cpu", lookup_hint=True)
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
        worker.submit(load_id, spec, "cpu", lookup_hint=True)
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
    assert admission.manager.num_freeable_slots == 16
    assert not admission.ensure("R3", {"b": image, "c": image})
    assert admission.manager.num_freeable_slots == 16
    admission.loader.complete({}, {load_ids["b"]})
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
        worker.submit(load_id_a, spec_a, "cpu", lookup_hint=True)
        assert native.entered[make_embedding_key(KEY, "a")].wait(5)
        assert not scheduler.ensure_cache_available(second, 0)
        meta = scheduler.build_connector_meta(_empty_store_step())
        assert [spec.identifier for spec in meta.store_loads.values()] == ["b"]
        load_id_b, spec_b = next(iter(meta.store_loads.items()))
        worker.submit(load_id_b, spec_b, "cpu", lookup_hint=True)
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
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids
    assert admission.manager.take_events() == [ECStored([succeeded], "GPU")]
    # A new request can reuse the failed key without a stale group reference.
    assert not admission.ensure("R3", {failed: SPEC})
    following = admission.loader.metadata()
    admission.loader.complete({}, set(following))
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
    assert admission.manager.num_freeable_slots == 32
    assert not admission.manager.request_cached_ids
