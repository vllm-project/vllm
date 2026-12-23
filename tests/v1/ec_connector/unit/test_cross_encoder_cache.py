# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import threading
import time
import weakref
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakeWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    backend as store_backend,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    store_client,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
    make_embedding_key,
)

pytestmark = pytest.mark.cpu_test
KEY = (
    "test@embedding@model:model@revision:revision"
    "@encoder:encoder@dtype:torch.float32@protocol:v3"
)
SPEC = TensorSpec((2, 2), "torch.float32", 16)


class MemoryStore:
    """Only the native boundary is faked; codec, resolver and publisher are real."""

    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.read_keys: list[str] = []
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
        self.read_keys.extend(keys)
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


@pytest.mark.parametrize("mode", ["embedded", "standalone-store"])
@pytest.mark.parametrize("offload", [False, True])
def test_embedding_ssd_setup_is_local_to_ec(monkeypatch, mode, offload):
    """EC retains SSD setup without changing the shared KV setup helper."""
    import sys
    from types import ModuleType

    from vllm.distributed.mooncake_store import (
        MooncakeStoreConfig,
        setup_mooncake_store,
    )

    class NativeStore(MemoryStore):
        def setup(self, *args, **kwargs):
            self.setup_kwargs = kwargs
            return 0

    class ReplicateConfig:
        pass

    class ObjectDataType:
        TENSOR = 1

    native = NativeStore()
    binding = ModuleType("mooncake.store")
    monkeypatch.setattr(
        binding, "MooncakeDistributedStore", lambda: native, raising=False
    )
    monkeypatch.setattr(binding, "ReplicateConfig", ReplicateConfig, raising=False)
    monkeypatch.setattr(binding, "ObjectDataType", ObjectDataType, raising=False)
    monkeypatch.setitem(sys.modules, "mooncake.store", binding)
    config = MooncakeStoreConfig(
        metadata_server="metadata",
        master_server_address="master:50051",
        protocol="tcp",
        device_name="",
        mode=mode,
        enable_offload=offload,
        tenant_id="ec-test",
        global_segment_size=1024 if mode == "embedded" else 0,
    )
    monkeypatch.setattr(MooncakeStoreConfig, "load_from_config", lambda: config)
    monkeypatch.setattr(store_client, "get_ip", lambda: "127.0.0.1")
    client = store_client.create_mooncake_embedding_store_client()
    try:
        assert native.setup_kwargs.get("enable_ssd_offload", False) == (
            mode == "embedded" and offload
        )
        assert native.setup_kwargs["tenant_id"] == "ec-test"
        kv_native = NativeStore()
        setup_mooncake_store(kv_native, config, "127.0.0.1")
        assert "enable_ssd_offload" not in kv_native.setup_kwargs
        assert kv_native.setup_kwargs["tenant_id"] == "ec-test"
    finally:
        client.close()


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
    backend.submit_deferred(["a"])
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
    backend.max_pending_bytes = batch.nbytes
    assert backend._enqueue_save("a", batch[:2])
    assert backend._enqueue_save("b", batch[2:])
    first = backend._pending["a"][0]
    last = backend._pending["b"][0]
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
    separate = backend._pending["c"][0]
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


@pytest.fixture
def store_admission_scheduler(monkeypatch, request):
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    monkeypatch.setattr(scheduler, "ensure_mooncake_available", lambda: None)

    class ExistingStore(MemoryStore):
        def batch_is_exist(self, keys):
            return [1] * len(keys)

    monkeypatch.setattr(
        scheduler,
        "create_mooncake_embedding_lookup_client",
        lambda: store_client.MooncakeEmbeddingStoreClient(ExistingStore()),
    )
    config = create_ec_vllm_config(
        ec_role="ec_producer", dtype=torch.float32, encoder_output_widths={"image": 2}
    )
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_read_buffer_bytes=getattr(request, "param", 80),
    )
    instance = scheduler.ECMooncakeScheduler(config)
    manager = EncoderCacheManager(16, enable_events=True)
    instance.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    instance.bind_store_load_reservation(manager)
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


@pytest.mark.parametrize(
    "disable_chunking,a_offset,warm_cache",
    [(False, 576, False), (True, 574, False), (False, 576, True)],
)
def test_core_scheduler_loads_only_this_steps_images(
    monkeypatch, disable_chunking, a_offset, warm_cache
):
    """Text-only steps do no Store I/O; an A load never reserves future B."""
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as sched
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.outputs import ECConnectorOutput
    from vllm.v1.request import RequestStatus

    class ExistingStore(MemoryStore):
        def __init__(self):
            super().__init__()
            self.queries = []

        def batch_is_exist(self, keys):
            self.queries.append(list(keys))
            return [1] * len(keys)

    native = ExistingStore()
    monkeypatch.setattr(sched, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(
        sched,
        "create_mooncake_embedding_lookup_client",
        lambda: store_client.MooncakeEmbeddingStoreClient(native),
    )
    config = ECTransferConfig(
        ec_connector="ECMooncakeConnector",
        ec_role="ec_producer",
        ec_connector_extra_config={
            "cross_encoder_cache": True,
            "store_read_buffer_bytes": 80,
        },
    )
    config.mm_encoder_output_widths = {"image": 2}
    scheduler = create_scheduler(
        model="llava-hf/llava-1.5-7b-hf",
        max_num_seqs=8,
        max_num_batched_tokens=576,
        max_model_len=4096,
        disable_chunked_mm_input=disable_chunking,
        use_ec_connector=config,
        ec_role="ec_producer",
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=2304,
        mm_hashes_list=[["a", "b"]],
        mm_positions=[
            [
                PlaceholderRange(offset=a_offset, length=4),
                PlaceholderRange(offset=a_offset + 1152, length=4),
            ]
        ],
    )
    scheduler.add_request(request)
    manager = scheduler.encoder_cache_manager
    try:
        first = scheduler.schedule()
        assert first.num_scheduled_tokens[request.request_id] == a_offset
        assert isinstance(first.ec_connector_metadata, ECMooncakeConnectorMetadata)
        assert not first.ec_connector_metadata.store_loads
        assert not native.queries
        assert not manager.num_embeds_by_hash

        if warm_cache:
            image = TensorSpec(
                (manager.cache_size, 2), "torch.float16", 4 * manager.cache_size
            )
            seed = _store_request("seed", {"old": image})
            assert manager.can_allocate(seed, 0, manager.cache_size, 0)
            manager.allocate(seed, 0)
            manager.free(seed)

        (sharer,) = create_requests(
            num_requests=1,
            num_tokens=32,
            mm_hashes_list=[["a"]],
            mm_positions=[[PlaceholderRange(offset=0, length=4)]],
            req_ids=["sharer"],
        )
        (other,) = create_requests(num_requests=1, num_tokens=8, req_ids=["other"])
        scheduler.add_request(sharer)
        scheduler.add_request(other)
        second = scheduler.schedule()
        assert isinstance(second.ec_connector_metadata, ECMooncakeConnectorMetadata)
        loads = second.ec_connector_metadata.store_loads
        assert [spec.identifier for spec in loads.values()] == ["a"]
        assert request.request_id not in second.num_scheduled_tokens
        assert sharer.request_id not in second.num_scheduled_tokens
        assert second.num_scheduled_tokens[other.request_id] == 8
        assert set(manager.num_embeds_by_hash) == {"a"}
        assert manager.num_free_slots == manager.cache_size - 4
        assert [len(query) for query in native.queries] == [1]
        scheduler.finish_requests(sharer.request_id, RequestStatus.FINISHED_ABORTED)
        scheduler.finish_requests(other.request_id, RequestStatus.FINISHED_ABORTED)

        scheduler.ec_connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_copy_done=set(loads)
                )
            )
        )
        for _ in range(2):
            step = scheduler.schedule()
            assert step.num_scheduled_tokens[request.request_id] == 576
            assert isinstance(step.ec_connector_metadata, ECMooncakeConnectorMetadata)
            assert not step.ec_connector_metadata.store_loads
            assert "b" not in manager.num_embeds_by_hash
            assert len(native.queries) == 1
        last = scheduler.schedule()
        assert isinstance(last.ec_connector_metadata, ECMooncakeConnectorMetadata)
        assert [
            spec.identifier for spec in last.ec_connector_metadata.store_loads.values()
        ] == ["b"]
        assert [len(query) for query in native.queries] == [1, 1]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("outcome", ["hit", "miss", "cancel", "unsafe"])
def test_demand_read_preserves_reservations_until_completion(
    store_admission_scheduler, outcome
):
    """Pending GET holds capacity; completion copies bytes or safely refunds."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (  # noqa: E501
        StoreLoadWorker,
    )
    from vllm.v1.outputs import ECConnectorOutput

    entered, finish = threading.Event(), threading.Event()

    class DelayedStore(MemoryStore):
        def batch_is_exist(self, keys):
            # Keep testing GET miss/unsafe completion after a positive lookup.
            return [1] * len(keys)

        def batch_get_into(self, keys, pointers, sizes):
            entered.set()
            assert finish.wait(5)
            if outcome == "unsafe":
                return [-901] * len(keys)
            return super().batch_get_into(keys, pointers, sizes)

    native = DelayedStore()
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    loader = StoreLoadWorker(client, KEY)
    scheduler, manager = store_admission_scheduler
    request = _store_request("R", {"a": SPEC})
    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    try:
        if outcome in {"hit", "cancel"}:
            client.put_tensor(make_embedding_key(KEY, "a"), value)
        assert not scheduler.prepare_encoder_inputs(
            request, list(range(len(request.mm_features)))
        )
        assert manager.num_free_slots == 14
        loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
        for load_id, spec in loads.items():
            loader.submit(load_id, spec, "cpu")
        assert entered.wait(5)
        cache = {}
        assert loader.progress(cache, "cpu", lambda *args: None) == ({}, set())
        assert not cache
        if outcome == "cancel":
            scheduler.request_finished(request)
            manager.free(request)
            assert manager.num_freeable_slots == 14
        finish.set()
        deadline = time.monotonic() + 5

        def progress():
            while True:
                results, copied = loader.progress(cache, "cpu", lambda *args: None)
                if results or copied:
                    return results, copied
                assert time.monotonic() < deadline
                time.sleep(0.001)

        if outcome == "unsafe":
            with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
                progress()
            assert manager.num_freeable_slots == 14
            assert native.registered and client._poisoned
            return
        results, copied = progress()
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_read_results=results, store_copy_done=copied
                )
            )
        )
        if outcome in {"hit", "cancel"}:
            assert torch.equal(cache["a"], value)
        else:
            assert not cache
            assert manager.num_free_slots == 16
        if outcome != "cancel":
            assert scheduler.prepare_encoder_inputs(
                request, list(range(len(request.mm_features)))
            )
            scheduler.request_finished(request)
            manager.free(request)
        assert manager.num_freeable_slots == 16
        loader.reset()
    finally:
        finish.set()
        if client._poisoned:
            with pytest.raises(store_client.EmbeddingStoreError):
                loader.shutdown()
        else:
            loader.shutdown()
            client.close()


@pytest.mark.parametrize("outcome", ["hit", "miss", "mixed", "error", "evicted"])
def test_scheduler_lookup_selects_get_or_local_encode(monkeypatch, outcome):
    """Miss reaches local allocation immediately; only hits reserve restoration."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as sched
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
        loading,
    )
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (  # noqa: E501
        build_embedding_namespace,
    )
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.outputs import ECConnectorOutput

    class LookupStore(MemoryStore):
        def __init__(self):
            super().__init__()
            self.queries = []

        def batch_is_exist(self, keys):
            self.queries.append((threading.get_ident(), list(keys)))
            if outcome == "error":
                raise OSError("lookup failed")
            results = super().batch_is_exist(keys)
            if outcome == "evicted":
                self.objects.clear()
            return results

    native = LookupStore()
    lookup = store_client.MooncakeEmbeddingStoreClient(native)
    monkeypatch.setattr(sched, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(
        sched, "create_mooncake_embedding_lookup_client", lambda: lookup
    )
    config = create_ec_vllm_config(
        ec_role="ec_producer", dtype=torch.float32, encoder_output_widths={"image": 2}
    )
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_read_buffer_bytes=80,
    )
    scheduler = sched.ECMooncakeScheduler(config)
    manager = EncoderCacheManager(16)
    scheduler.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    scheduler.bind_store_load_reservation(manager)
    namespace = build_embedding_namespace(config)
    client = store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=80)
    loader = loading.StoreLoadWorker(client, namespace)
    expected = {"a": SPEC, "b": SPEC} if outcome == "mixed" else {"a": SPEC}
    request = _store_request("R", expected)
    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    hit = outcome in {"hit", "mixed", "evicted"}
    try:
        if hit:
            client.put_tensor(make_embedding_key(namespace, "a"), value)
        assert scheduler.prepare_encoder_inputs(
            request, list(range(len(request.mm_features)))
        ) == (not hit)
        assert native.queries == [
            (
                threading.get_ident(),
                [make_embedding_key(namespace, key) for key in expected],
            )
        ]
        assert manager.num_free_slots == (14 if hit else 16)
        metadata = scheduler.build_connector_meta(_empty_store_step())
        assert isinstance(metadata, ECMooncakeConnectorMetadata)
        loads = metadata.store_loads
        assert [spec.identifier for spec in loads.values()] == (["a"] if hit else [])
        if hit:
            for load_id, spec in loads.items():
                loader.submit(load_id, spec, "cpu")
            cache = {}
            deadline = time.monotonic() + 5
            while True:
                results, copied = loader.progress(cache, "cpu", lambda *args: None)
                if results or copied:
                    break
                assert time.monotonic() < deadline
                time.sleep(0.001)
            scheduler.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                        store_read_results=results, store_copy_done=copied
                    )
                )
            )
            assert scheduler.prepare_encoder_inputs(
                request, list(range(len(request.mm_features)))
            )
            assert len(native.queries) == 1  # No Worker query or repeated query.
            if outcome != "evicted":
                assert torch.equal(cache["a"], value)
        local_ids = (
            [1]
            if outcome == "mixed"
            else ([0] if outcome in {"miss", "error", "evicted"} else [])
        )
        for i in local_ids:
            assert manager.can_allocate(request, i, 8, 0)
            manager.allocate(request, i)
        scheduler.request_finished(request)
        manager.free(request)
        assert manager.num_freeable_slots == 16
        # Negative results belong to a request, not a global TTL cache.
        scheduler.reset()
    finally:
        loader.shutdown()
        scheduler.close()
        client.close()


@pytest.mark.parametrize(
    "option",
    ["store_prefetch", "store_prefetch_buffer_bytes", "store_prefetch_workers"],
)
def test_removed_prefetch_options_are_rejected(option):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
        MooncakeECConfig,
    )

    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector_extra_config[option] = 1
    with pytest.raises(ValueError, match="prefetch was removed"):
        MooncakeECConfig.from_vllm_config(config)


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

    assert not scheduler.prepare_encoder_inputs(request, [0, 1])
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
    assert scheduler.prepare_encoder_inputs(request, [0, 1])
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
    assert manager.can_allocate(request, 2, 8, 0)
    assert not scheduler.prepare_encoder_inputs(request, [2])
    assert len(manager.get_freed_mm_hashes()) == 1
    third = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in third.values()] == ["c"]
    complete(third)
    assert scheduler.prepare_encoder_inputs(request, [2])
    assert manager.get_cached_num_encoder_embeds(request, 2) == 8
    assert manager.num_freeable_slots == 8
    manager.free_encoder_input(request, 2)  # Model consumes C.
    assert manager.num_freeable_slots == 16


@pytest.mark.parametrize("outcome", ["hit", "miss", "cancel"])
@pytest.mark.parametrize("store_admission_scheduler", [96], indirect=True)
def test_store_group_keeps_existing_cache_until_load_finishes(
    store_admission_scheduler, outcome
):
    """Group cleanup preserves live request references and releases every I/O pin."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    image = TensorSpec((8, 2), "torch.float32", 64)
    seed = _store_request("seed", {"a": image})
    assert manager.can_allocate(seed, 0, 8, 0)
    manager.allocate(seed, 0)
    manager.free(seed)
    request = _store_request("ab", dict.fromkeys("ab", image))

    assert manager.check_and_update_cache(request, 0)
    assert manager.can_allocate(request, 1, 8, 0)
    assert not scheduler.prepare_encoder_inputs(request, [1])
    loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert [spec.identifier for spec in loads.values()] == ["b"]
    assert manager.num_freeable_slots == 0
    if outcome == "cancel":
        scheduler.request_finished(request)
        manager.free(request)
        assert manager.num_freeable_slots == 8
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_read_results=dict.fromkeys(loads, False)
                if outcome == "miss"
                else {},
                store_copy_done=set() if outcome == "miss" else set(loads),
            )
        )
    )
    assert manager.cached["a"] == (set() if outcome == "cancel" else {"ab"})
    assert manager.get_cached_input_ids(request) == (
        set() if outcome == "cancel" else ({0} if outcome == "miss" else {0, 1})
    )
    scheduler.request_finished(request)
    manager.free(request)
    assert manager.num_freeable_slots == 16


@pytest.mark.parametrize("cancel_owner", [False, True])
@pytest.mark.parametrize("hit", [False, True])
def test_shared_store_load_survives_one_request_cancellation(
    store_admission_scheduler, cancel_owner, hit
):
    """One reservation covers both waiters and remains safe across cancellation."""
    from vllm.v1.outputs import ECConnectorOutput

    scheduler, manager = store_admission_scheduler
    owner = _store_request("owner", {"a": SPEC})
    sharer = _store_request("sharer", {"a": SPEC})
    assert not scheduler.prepare_encoder_inputs(owner, [0])
    loads = scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert len(loads) == 1
    assert not scheduler.prepare_encoder_inputs(sharer, [], blocked_input_id=0)
    assert not scheduler.build_connector_meta(_empty_store_step()).store_loads
    assert manager.num_free_slots == 14  # Not charged twice.
    assert manager.get_cached_num_encoder_embeds(sharer, 0) is None
    cancelled, survivor = (owner, sharer) if cancel_owner else (sharer, owner)
    scheduler.request_finished(cancelled)
    manager.free(cancelled)
    assert manager.num_freeable_slots == 14
    scheduler.update_connector_output(
        ECConnectorOutput(
            ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                store_read_results={} if hit else dict.fromkeys(loads, False),
                store_copy_done=set(loads) if hit else set(),
            )
        )
    )
    assert scheduler.prepare_encoder_inputs(survivor, [0])
    assert manager.get_cached_num_encoder_embeds(survivor, 0) == (2 if hit else None)
    assert not manager.get_cached_input_ids(cancelled)
    scheduler.request_finished(survivor)
    manager.free(survivor)
    assert manager.num_freeable_slots == 16


@pytest.mark.parametrize("result", [0, -1700, -800])
@pytest.mark.parametrize("partial", [False, True])
def test_shared_put_pool_keeps_bytes_until_both_readers_finish(result, partial):
    """P2P completion cannot recycle a slab still being read by Store."""
    import threading

    from vllm.distributed.ec_transfer.ec_connector.mooncake.memory import (
        ProducerMemoryPool,
    )

    class Transfer:
        def register_memory(self, tensor):
            return 0

        def unregister_memory(self, tensor):
            return True

    class SharedStore(MemoryStore):
        def __init__(self):
            super().__init__()
            self.entered, self.finish = threading.Event(), threading.Event()
            self.observed = {}

        def batch_put_from_multi_buffers(self, keys, pointers, sizes, config):
            self.entered.set()
            assert self.finish.wait(5)
            for key, ptrs, lengths in zip(keys, pointers, sizes, strict=True):
                for pointer, length in zip(ptrs, lengths, strict=True):
                    assert any(
                        base <= pointer and pointer + length <= base + n
                        for base, n in self.registered.items()
                    )
                self.observed[key] = b"".join(
                    ctypes.string_at(p, n) for p, n in zip(ptrs, lengths, strict=True)
                )
            return [result] * len(keys)

    native = SharedStore()
    client = store_client.MooncakeEmbeddingStoreClient(native)
    publisher = store_backend.MooncakeEmbeddingStoreBackend(
        client, KEY, max_pending_bytes=1024
    )
    pool = ProducerMemoryPool(512, Transfer())
    values = [
        torch.arange(4, dtype=torch.float32).reshape(2, 2),
        torch.arange(4, dtype=torch.float16).reshape(1, 4),
    ]
    publisher.prepare_saves({key: SPEC for key in ("a", "b")})
    keys = ["a"] if partial else ["a", "b"]
    for key, value in zip(keys, values[: len(keys)], strict=True):
        publisher.save_output(key, value)
    staged = pool.stage(values)
    assert staged is not None
    client.register_put_pool(pool.tensor)
    client.register_put_pool(pool.tensor)  # Same pool must not be registered twice.
    released = threading.Event()

    def retain(indices):
        lease = pool.retain(staged, indices)

        def complete(safe):
            if safe:
                pool.release(lease)
            else:
                pool.poison(lease)
            released.set()

        return complete

    try:
        publisher.submit_deferred(["a", "b"], staged.tensors, retain=retain)
        assert native.entered.wait(5)
        pool.release(staged)  # P2P is done, PUT still has a reader.
        assert pool.stage(values) is None
        if partial:
            reused = pool.stage([values[1]])
            assert reused is not None
            assert reused.tensors[0].data_ptr() == staged.tensors[1].data_ptr()
            # Overwrite the released sibling while native PUT still reads A.
            reused.tensors[0].fill_(99)
            pool.release(reused)
        native.finish.set()
        assert released.wait(5)
        if result == -800:
            with pytest.raises(store_client.EmbeddingStoreError):
                publisher.reap()
            assert client._poisoned and len(native.registered) == 2
            with pytest.raises(RuntimeError, match="unconfirmed"):
                pool.close()
        else:
            publisher.reap()
            again = pool.stage(values)
            assert again is not None
            pool.release(again)
            assert publisher._pending_bytes == 0
            publisher.shutdown()
            pool.close()
            assert not native.registered
        for key, value in zip(keys, values[: len(keys)], strict=True):
            blob = native.observed[make_embedding_key(KEY, key)]
            store_client._validate_mooncake_tensor_metadata(
                key,
                blob[:24],
                TensorSpec(tuple(value.shape), str(value.dtype), value.nbytes),
            )
            assert blob[24:] == bytes(value.view(torch.uint8).view(-1))
    finally:
        native.finish.set()
        publisher._executor.shutdown(wait=True)


@pytest.mark.parametrize(
    "capacity,poisoned",
    [(512, False), (1, False), (512, True), (512, "exception")],
    ids=["pool", "full", "poisoned", "poisoned-with-exception"],
)
def test_worker_sends_same_bytes_to_pd_and_store_with_pool_fallback(
    monkeypatch, caplog, capacity, poisoned
):
    """Exercise real Worker submission, native boundaries only are replaced."""
    import threading

    from vllm.distributed.ec_transfer.ec_connector.mooncake import transfer, worker
    from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
        ECMooncakeConnectorMetadata,
        ECMooncakePushSpec,
    )

    destination = torch.zeros(2, 2)
    completed, entered, finish = threading.Event(), threading.Event(), threading.Event()
    observed = []
    registered = set()

    class Engine:
        def get_rpc_port(self):
            return 12345

        def initialize(self, *args):
            return 0

        def batch_register_memory(self, addresses, sizes):
            registered.update(addresses)
            return 0

        def batch_unregister_memory(self, addresses):
            registered.difference_update(addresses)
            return 0

        def unregister_memory(self, address):
            registered.remove(address)
            return 0

        def batch_transfer_sync_write(self, session, sources, destinations, lengths):
            observed.extend(sources)
            for source, target, n in zip(sources, destinations, lengths, strict=True):
                ctypes.memmove(target, source, n)
            return 0

    class Control:
        def __init__(self, timeout):
            pass

        def close(self):
            pass

        def discover_shards(self, address):
            return [address]

        def request(self, address, data):
            if data["op"] == "reserve":
                return dict(
                    dst_session="pd",
                    dst_ptr=destination.data_ptr(),
                    nbytes=destination.nbytes,
                    reservation_id="reservation",
                )
            if data["op"] == "complete_batch":
                completed.set()
                return {"items": [{"completed": True} for _ in data["items"]]}
            raise AssertionError(data)

    class Native(MemoryStore):
        def batch_put_from_multi_buffers(self, keys, pointers, sizes, config):
            entered.set()
            assert finish.wait(5)
            assert pointers[0][1] == observed[0]
            return super().batch_put_from_multi_buffers(keys, pointers, sizes, config)

    native = Native()
    client = store_client.MooncakeEmbeddingStoreClient(native)
    monkeypatch.setattr(worker, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(transfer, "TransferEngine", Engine)
    monkeypatch.setattr(worker, "ControlClient", Control)
    monkeypatch.setattr(
        store_client, "create_mooncake_embedding_store_client", lambda **kw: client
    )
    config = create_ec_vllm_config(ec_role="ec_producer")
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_buffer_device = "cpu"
    config.ec_transfer_config.ec_buffer_size = capacity
    config.ec_transfer_config.ec_connector_extra_config.update(cross_encoder_cache=True)
    instance = worker.ECMooncakeWorker(config)
    instance.start_services()
    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    quarantined = None
    if poisoned:
        quarantined = instance._producer_memory.stage([torch.full_like(value, 99)])
        assert quarantined is not None
        if poisoned == "exception":
            try:
                raise RuntimeError("unconfirmed test I/O")
            except RuntimeError:
                instance._producer_memory.poison(quarantined)
        else:
            instance._producer_memory.poison(quarantined)
        instance._producer_memory.poison(quarantined)
    metadata = ECMooncakeConnectorMetadata(
        pushes=[ECMooncakePushSpec("a", 16, (2, 2), "float32", "tcp://pd", "T", "R")],
        store_candidates={"a": SPEC},
    )
    try:
        instance.start_save_caches(metadata, {})
        instance.save_caches({"a": value}, "a")
        instance.build_connector_worker_meta()
        assert completed.wait(5)  # PD is notified even while PUT is blocked.
        assert entered.wait(5)
        assert torch.equal(destination, value)
        assert (
            observed[0] != value.data_ptr()
            if capacity > 1 and not poisoned
            else observed[0] == value.data_ptr()
        )
        finish.set()
    finally:
        finish.set()
        if poisoned:
            with pytest.raises(RuntimeError, match="unconfirmed"):
                instance.close()
        else:
            instance.close()
    blob = next(iter(native.objects.values()))
    assert blob[24:] == bytes(value.view(torch.uint8).view(-1))
    assert not native.registered
    if quarantined is not None:
        instance._producer_memory.release(quarantined)
        assert quarantined.tensors[0].data_ptr() in registered
        assert torch.equal(quarantined.tensors[0], torch.full_like(value, 99))
        assert instance._producer_memory.stage([value]) is None
        records = [
            record
            for record in caplog.records
            if "Producer pool has unconfirmed I/O" in record.getMessage()
        ]
        assert len(records) == 1
        assert records[0].levelname == "ERROR" and records[0].stack_info
        if poisoned == "exception":
            assert records[0].exc_info[0] is RuntimeError
    else:
        assert not registered


@pytest.mark.parametrize("result", [0, -200, -800])
def test_put_pool_quota_preserves_p2p_and_releases_only_safe_puts(result):
    """A slow PUT can pin one aligned range, while excess saves still publish."""
    import threading

    from vllm.distributed.ec_transfer.ec_connector.mooncake.memory import (
        ProducerMemoryPool,
    )

    class Transfer:
        def register_memory(self, tensor):
            return 0

        def unregister_memory(self, tensor):
            return True

    class Store(MemoryStore):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.finish = threading.Event()

        def batch_put_from_multi_buffers(self, keys, pointers, sizes, config):
            self.entered.set()
            assert self.finish.wait(5)
            if result == 0:
                return super().batch_put_from_multi_buffers(
                    keys, pointers, sizes, config
                )
            return [result] * len(keys)

    native = Store()
    client = store_client.MooncakeEmbeddingStoreClient(native)
    publisher = store_backend.MooncakeEmbeddingStoreBackend(
        client,
        KEY,
        max_pending_bytes=1024,
        max_put_pool_bytes=256,
    )
    pool = ProducerMemoryPool(512, Transfer())
    values = [torch.arange(4, dtype=torch.float32).reshape(2, 2) for _ in range(2)]
    publisher.prepare_saves({key: SPEC for key in ("a", "b")})
    for key, value in zip(("a", "b"), values):
        publisher.save_output(key, value)
    staged = pool.stage(values)
    assert staged is not None
    client.register_put_pool(pool.tensor)
    settled = threading.Event()

    def retain(indices):
        lease = pool.retain(staged, indices)

        def release(safe):
            if safe:
                pool.release(lease)
            else:
                pool.poison(lease)
            settled.set()

        return release

    try:
        publisher.submit_deferred(
            ["a", "b"],
            staged.tensors,
            retain=retain,
            pool_region_bytes=[size for _, size in staged.regions],
        )
        assert native.entered.wait(5)
        assert publisher._put_pool_bytes == 256
        assert publisher._deferred == {"b"}
        pool.release(staged)
        reused = pool.stage([values[1]])
        assert reused is not None  # P2P-only sibling is not pinned by PUT.
        reused.tensors[0].fill_(99)
        pool.release(reused)
        publisher.submit_deferred(["a", "b"])  # Existing original-tensor fallback.
        native.finish.set()
        assert settled.wait(5)
        publisher._executor.shutdown(wait=True)
        if result == -800:
            with pytest.raises(store_client.EmbeddingStoreError):
                publisher.reap()
            assert publisher._put_pool_bytes == 256
        else:
            publisher.reap()
            assert publisher._put_pool_bytes == 0
            assert not publisher._deferred
            if result == 0:
                assert len(native.objects) == 2
                assert all(
                    obj.endswith(values[0].numpy().tobytes())
                    for obj in native.objects.values()
                )
    finally:
        native.finish.set()
        publisher._executor.shutdown(wait=True)
        if not client._poisoned:
            client.close()
            pool.close()


@pytest.mark.parametrize("limit", [1, 256, 1024])
def test_put_pool_limit_config_is_independent_of_pending_storage(limit):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
        MooncakeECConfig,
    )

    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector_extra_config.update(
        store_max_put_pool_bytes=limit,
        store_max_pending_bytes=4096,
    )
    parsed = MooncakeECConfig.from_vllm_config(config)
    assert parsed.store_max_put_pool_bytes == limit
    assert parsed.store_max_pending_bytes == 4096


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
@pytest.mark.parametrize(
    "option", ["store_max_put_pool_bytes", "store_max_pending_items"]
)
def test_store_limit_rejects_invalid_configuration(limit, option):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
        MooncakeECConfig,
    )

    config = create_ec_vllm_config(ec_role="ec_producer")
    config.ec_transfer_config.ec_connector_extra_config[option] = limit
    with pytest.raises(ValueError, match=option):
        MooncakeECConfig.from_vllm_config(config)


@pytest.mark.parametrize("limit", [None, 1, 32])
def test_pending_item_limit_is_opt_in(limit):
    """The default admits more than 32 outputs; configured limits bound PUTs."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake.config import (
        MooncakeECConfig,
    )

    config = create_ec_vllm_config(ec_role="ec_producer")
    if limit is not None:
        config.ec_transfer_config.ec_connector_extra_config[
            "store_max_pending_items"
        ] = limit
    parsed = MooncakeECConfig.from_vllm_config(config)
    assert parsed.store_max_pending_items == limit
    native = MemoryStore()
    client = store_client.MooncakeEmbeddingStoreClient(native)
    publisher = store_backend.MooncakeEmbeddingStoreBackend(
        client,
        KEY,
        max_pending_bytes=1024,
        max_pending_items=parsed.store_max_pending_items,
    )
    outputs = {str(i): SPEC for i in range(33)}
    try:
        publisher.prepare_saves(outputs)
        for identifier in outputs:
            publisher.save_output(identifier, torch.ones(2, 2))
        publisher.submit_deferred(list(outputs))
        publisher.shutdown()
        assert len(native.objects) == (33 if limit is None else limit)
        assert publisher._pending_bytes == 0
    finally:
        publisher.shutdown()
