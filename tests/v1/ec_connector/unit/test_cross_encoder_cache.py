# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import threading
import weakref
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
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


def test_worker_notification_cancel_keeps_running_destination_until_get_done():
    workers = 4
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
