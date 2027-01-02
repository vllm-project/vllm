# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc
import struct
import sys
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
from vllm.config import MultiModalConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorRole
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.connector import (
    ECMooncakeConnector,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.metadata import (
    ECMooncakeConnectorMetadata,
    ECMooncakePushSpec,
    ECMooncakeWorkerMetadata,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store import (
    backend as store_backend,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake.store import store_client
from vllm.distributed.ec_transfer.ec_connector.mooncake.store.data import (
    TensorSpec,
    build_embedding_namespace,
    make_embedding_key,
)
from vllm.multimodal.inputs import PlaceholderRange
from vllm.v1.core.sched.output import SchedulerOutput

pytestmark = pytest.mark.cpu_test
KEY = (
    "test@embedding@model:model@revision:revision"
    "@encoder:encoder@dtype:torch.float32@protocol:v3"
)
SPEC = TensorSpec((2, 2), "torch.float32", 16)


def test_push_shapes_follow_each_modality(monkeypatch):
    """Each push is sized at its modality's measured encoder output width.
    Items that bypass the encoder have no width and are not pushed."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler

    monkeypatch.setattr(scheduler, "ensure_mooncake_available", lambda: None)
    widths = {"image": 8192, "audio": 2048}
    config = create_ec_vllm_config(ec_role="ec_producer", encoder_output_widths=widths)
    config.model_config.multimodal_config = MultiModalConfig(
        limit_per_prompt={"video": 0}
    )
    modalities = [*widths, "video", "prompt_embeds"]
    request = SimpleNamespace(
        request_id="mixed",
        mm_features=[
            SimpleNamespace(
                identifier=m, modality=m, mm_position=PlaceholderRange(i, length=1)
            )
            for i, m in enumerate(modalities)
        ],
        get_num_encoder_embeds=lambda index: 2,
        ec_transfer_params={
            "consumer_zmq": "tcp://consumer:1234",
            "ec_items": [{"mm_hash": m, "transfer_id": m} for m in modalities],
        },
    )
    instance = scheduler.ECMooncakeScheduler(config)
    try:
        assert instance.ensure_cache_available(request, 0)
        for index in range(len(modalities)):
            instance.update_state_after_alloc(request, index)
        metadata = instance.build_connector_meta(
            SimpleNamespace(free_encoder_mm_hashes=[], preempted_req_ids=set())
        )
        assert isinstance(metadata, ECMooncakeConnectorMetadata)
        assert [spec.shape for spec in metadata.pushes] == [(2, 8192), (2, 2048)]
    finally:
        instance.close()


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


class MemoryTransferEngine:
    """In-memory implementation of the native registration and P2P boundary."""

    def __init__(self):
        self.registered = set()
        self.reject_registration = False
        self.reject_unregistration = False

    def initialize(self, *args):
        return 0

    def get_rpc_port(self):
        return 12345

    def batch_register_memory(self, addresses, sizes):
        if self.reject_registration:
            return -1
        self.registered.update(addresses)
        return 0

    def batch_unregister_memory(self, addresses):
        if self.reject_unregistration:
            return -1
        self.registered.difference_update(addresses)
        return 0

    def unregister_memory(self, address):
        self.registered.remove(address)
        return 0

    def batch_transfer_sync_write(self, session, sources, destinations, lengths):
        for source, target, n in zip(sources, destinations, lengths, strict=True):
            ctypes.memmove(target, source, n)
        return 0


@pytest.fixture
def backend():
    instance = store_backend.MooncakeEmbeddingStoreBackend(
        store_client.MooncakeEmbeddingStoreClient(
            MemoryStore(), read_buffer_bytes=1024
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


@pytest.mark.parametrize("mode", ["miss", "oversized"])
def test_unloadable_inputs_do_not_allocate_staging(backend, mode):
    client, native = backend.store_client, backend.store_client.store
    client._read_buffer_bytes = 39
    if mode == "oversized":
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2))
    native.register_buffer = MagicMock(wraps=native.register_buffer)
    assert not backend.resolve_inputs({"a": SPEC}, {}, "cpu")
    assert client._read_buffer is None
    if mode == "miss":
        assert client._put_header is None
        client.close()
    native.register_buffer.assert_not_called()


@pytest.mark.parametrize(
    "results", [[40, -800], [40], [40, True], [[40], [40]], None, [40, 41]]
)
def test_unsafe_batch_result_retains_whole_staging(backend, results):
    client, native = backend.store_client, backend.store_client.store
    native.batch_get_into = MagicMock(return_value=results)
    native.unregister_buffer = MagicMock(wraps=native.unregister_buffer)
    for _ in range(2):
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            client.load_tensors(dict.fromkeys("ab", SPEC), "cpu")
    native.batch_get_into.assert_called_once()
    with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
        client.close()
    native.unregister_buffer.assert_not_called()
    assert client._read_buffer is client._unsafe_owners[0]


@pytest.mark.parametrize("failure", ["allocation", "copy", "record", "completion"])
def test_copy_failure_preserves_staging_lifetime(backend, failure):
    """Emulate CUDA allocation/event boundaries without requiring a GPU."""
    client = backend.store_client
    for key in "ab":
        client.put_tensor(key, torch.ones(2, 2))
    allocate, copy = torch.empty, torch.Tensor.copy_
    targets: list[torch.Tensor] = []
    copies: list[torch.Tensor] = []
    ready = MagicMock()
    if failure == "record":
        ready.record.side_effect = RuntimeError("record failure")
    elif failure == "completion":
        ready.synchronize.side_effect = RuntimeError("copy failure")

    def allocate_on_cpu(*args, **kwargs):
        is_target = kwargs.get("device") == torch.device("cuda")
        if is_target and targets and failure == "allocation":
            raise torch.OutOfMemoryError("allocation failure")
        kwargs.update(device="cpu", pin_memory=False)
        tensor = allocate(*args, **kwargs)
        if is_target:
            targets.append(tensor)
        return tensor

    def record_copy(target, source, **kwargs):
        if copies and failure == "copy":
            raise RuntimeError("copy failure")
        copies.append(target)
        return copy(target, source, **kwargs)

    with (
        patch.object(torch, "empty", side_effect=allocate_on_cpu),
        patch.object(torch, "Event", return_value=ready),
        patch.object(torch.accelerator, "current_stream"),
        patch.object(torch.Tensor, "copy_", new=record_copy),
        pytest.raises(RuntimeError, match="allocation failure|unconfirmed"),
    ):
        client.load_tensors(dict.fromkeys("ab", SPEC), "cuda")
    if failure == "allocation":
        assert not copies and not client._poisoned
    else:
        assert len(copies) == (1 if failure == "copy" else 2)
        assert client._poisoned
        assert any(owner is client._read_buffer for owner in client._unsafe_owners)
        assert any(owner is ready for owner in client._unsafe_owners)
        assert all(
            any(owner is target for owner in client._unsafe_owners)
            for target in targets
        )
        with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
            client.close()


def test_non_matrix_output_is_rejected_before_registration(backend):
    client = backend.store_client
    client.store.register_buffer = MagicMock()
    with pytest.raises(store_client.EmbeddingStoreOperationError, match="2D"):
        client.put_tensor(make_embedding_key(KEY, "a"), torch.ones(2, 2, 2))
    client.store.register_buffer.assert_not_called()


def make_worker(backend, monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.mooncake.worker import (
        ECMooncakeWorker,
    )

    worker = object.__new__(ECMooncakeWorker)
    worker.is_producer = True
    worker.is_consumer = False
    worker._output_store = backend
    worker._store_loader = None
    worker._store_read_results = {}
    worker._store_copy_done = set()
    worker._buffer_device = "cpu"
    worker._producer_pushes = MagicMock()
    worker._producer_pushes.reserve.return_value = (MagicMock(), True)
    worker._producer_pushes.poll.return_value = []
    worker._producer_pushes.cancel_requests.return_value = []
    worker._producer_pushes.pending = False
    worker._producer_pushes.bind_source.return_value = False
    worker._control_executor = MagicMock()
    worker._consumer_memory = MagicMock()
    worker._consumer_memory.drain_reclaimed.return_value = set()
    worker._completed_loads = set()
    worker._failed_loads = set()
    worker._failed_saves = set()
    worker._push_ready = threading.Event()
    monkeypatch.setattr(worker, "_flush_pending_pushes", MagicMock())
    monkeypatch.setattr(
        worker, "_bind_push_source", MagicMock(wraps=worker._bind_push_source)
    )
    connector = object.__new__(ECMooncakeConnector)
    connector._worker = worker
    connector._role = ECConnectorRole.WORKER
    connector._is_producer = True
    connector._is_consumer = False
    connector._connector_metadata = None
    return connector


@pytest.mark.parametrize(
    "mode",
    [
        "miss",
        "legacy",
        "hit",
        "partial",
        "get-failure",
        "short-data",
        "lease-expired",
        "registration-failure",
    ],
)
def test_reuse_pipeline(backend, mode, monkeypatch):
    from vllm.multimodal.inputs import (
        MultiModalFeatureSpec,
        MultiModalKwargsItem,
        PlaceholderRange,
    )
    from vllm.v1.worker.gpu.ec_connector import ActiveECConnector
    from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
    from vllm.v1.worker.gpu.mm.encoder_runner import EncoderRunner
    from vllm.v1.worker.gpu.model_states.interface import ModelState

    native = backend.store_client.store
    values = {"a": 1.0, "b": 2.0, "c": 3.0}
    if mode == "legacy":
        old_namespace = KEY.replace("@protocol:v3", "@protocol:v2")
        for key in "abc":
            native.objects[make_embedding_key(old_namespace, key)] = b"old format"
    if mode == "partial":
        hits = {"a", "c"}
    elif mode not in ("miss", "legacy"):
        hits = set("abc")
    else:
        hits = set()
    for key in hits:
        backend.store_client.put_tensor(
            make_embedding_key(KEY, key), torch.full((2, 2), values[key])
        )
    if mode == "short-data":
        key = make_embedding_key(KEY, "b")
        native.objects[key] = native.objects[key][:-1]
        hits.remove("b")
    if mode in ("get-failure", "lease-expired"):
        read = native.batch_get_into

        def failed_read(keys, pointers, sizes):
            results = read(keys, pointers, sizes)
            results[keys.index(make_embedding_key(KEY, "b"))] = (
                -707 if mode == "lease-expired" else -704
            )
            return results

        native.batch_get_into = failed_read
        hits.remove("b")
    if mode == "registration-failure":
        native.register_buffer = MagicMock(return_value=-500)
        hits.clear()
    connector = make_worker(backend, monkeypatch)
    metadata = ECMooncakeConnectorMetadata(
        store_candidates=dict.fromkeys("abc", SPEC),
        pushes=[
            ECMooncakePushSpec(
                mm_hash=k,
                shape=(2, 2),
                dtype="float32",
                nbytes=16,
                consumer_zmq="ipc:///tmp/test",
                transfer_id=k,
                request_id="req",
            )
            for k in "abc"
        ],
    )
    cache = EncoderCache()
    cache.mm_features["req"] = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem({}),
            modality="image",
            identifier=k,
            mm_position=PlaceholderRange(offset=i * 2, length=2),
        )
        for i, k in enumerate("abc")
    ]
    runner = EncoderRunner(
        model=None,
        max_num_tokens=8,
        hidden_size=2,
        encoder_cache=cache,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    runner.enable_timing = False
    missing = [k for k in "abc" if k not in hits]
    runner.execute_mm_encoder = MagicMock(
        return_value=[torch.full((2, 2), values[k] + 10) for k in missing]
    )
    state = SimpleNamespace(encoder_runner=runner, encoder_cache=cache)
    with patch(
        "vllm.v1.worker.gpu.ec_connector.get_ec_transfer", return_value=connector
    ):
        adapter = ActiveECConnector(SimpleNamespace(), cache.encoder_outputs)
    with adapter.maybe_get_output(
        SimpleNamespace(ec_connector_metadata=metadata, finished_req_ids=set())
    ) as output:
        assert runner.prepare_mm_inputs({"req": [0, 1, 2]})[0] == missing
        ModelState.execute_mm_encoder(state, {"req": [0, 1, 2]})
    assert runner.execute_mm_encoder.call_count == bool(missing)
    assert output is not None
    assert isinstance(output.ec_connector_worker_meta, ECMooncakeWorkerMetadata)
    assert output.ec_connector_worker_meta.pending_saves is False
    assert all(
        torch.equal(
            cache.encoder_outputs[k],
            torch.full((2, 2), values[k] + (0 if k in hits else 10)),
        )
        for k in "abc"
    )
    assert {
        c.args[1] for c in connector._worker._bind_push_source.call_args_list
    } == set("abc")
    backend.shutdown()
    assert not native.registered
    if mode in ("miss", "legacy"):
        other = store_backend.MooncakeEmbeddingStoreBackend(
            store_client.MooncakeEmbeddingStoreClient(native, read_buffer_bytes=1024),
            KEY,
            max_pending_items=32,
            max_pending_bytes=2 * 1024**3,
        )
        try:
            loaded: dict[str, torch.Tensor] = {}
            assert other.resolve_inputs(
                dict.fromkeys("abc", SPEC),
                loaded,
                "cpu",
            ) == set("abc")
            assert all(torch.equal(loaded[k], cache.encoder_outputs[k]) for k in "abc")
        finally:
            other.shutdown()


@pytest.mark.parametrize(
    "mismatch",
    ["revision", "shape", "dtype", "magic", "short-header", "short-data", "long-data"],
)
def test_incompatible_output_is_a_miss(backend, mismatch):
    key = make_embedding_key(KEY, "a")
    dtype = torch.float16 if mismatch == "dtype" else torch.float32
    backend.store_client.put_tensor(key, torch.ones(2, 2, dtype=dtype))
    if mismatch == "revision":
        backend.namespace = KEY.replace("@revision:revision", "@revision:other")
    objects = backend.store_client.store.objects
    if mismatch == "magic":
        objects[key] = b"\0" * 4 + objects[key][4:]
    elif mismatch == "short-header":
        objects[key] = objects[key][:23]
    elif mismatch == "short-data":
        objects[key] = objects[key][:-1]
    elif mismatch == "long-data":
        objects[key] += b"extra"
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


@pytest.mark.parametrize("shared,failure", [(False, "exception"), (True, "malformed")])
def test_lookup_failure_releases_publication_without_poisoning(
    backend, shared, failure
):
    """A failed lookup submits no payload I/O and permits later Store operations."""
    native = backend.store_client.store
    lookup = native.batch_is_exist
    put = native.batch_put_from_multi_buffers
    lookup_failed = False
    puts = []
    settled = threading.Event()
    releases = []

    def failing_lookup(keys):
        nonlocal lookup_failed
        if not lookup_failed:
            lookup_failed = True
            if failure == "exception":
                raise RuntimeError("lookup unavailable")
            return []
        return lookup(keys)

    def record_put(*args):
        puts.append(args[0])
        return put(*args)

    def release(safe):
        releases.append(safe)
        settled.set()

    native.batch_is_exist = failing_lookup
    native.batch_put_from_multi_buffers = record_put
    value = torch.ones(2, 2)
    backend.prepare_saves({"a": SPEC})
    backend.save_output("a", value)
    if shared:
        backend.store_client.register_put_pool(value)
    backend.submit_deferred(["a"], [value] if shared else None, release=release)
    assert settled.wait(5)
    assert not puts
    assert releases == [True]
    backend.reap()
    backend.store_client.put_tensor("retry", value.clone())
    loaded = backend.store_client.load_tensors({"retry": SPEC}, "cpu")
    assert torch.equal(loaded["retry"], value)


def test_fallback_put_failure_is_isolated_to_the_failed_item(backend):
    """A rejected middle PUT preserves earlier success and later publication."""
    native = backend.store_client.store
    put = native.batch_put_from_multi_buffers
    keys = {identifier: make_embedding_key(KEY, identifier) for identifier in "abc"}
    attempts = []
    settled = threading.Event()
    releases = []

    def failing_put(pool_keys, pointers, sizes, config):
        attempts.extend(pool_keys)
        if pool_keys == [keys["b"]]:
            return [-200]
        return put(pool_keys, pointers, sizes, config)

    def release(safe):
        releases.append(safe)
        settled.set()

    native.batch_put_from_multi_buffers = failing_put
    values = {
        identifier: torch.full((2, 2), float(i)) for i, identifier in enumerate("abc")
    }
    backend.prepare_saves(dict.fromkeys("abc", SPEC))
    for identifier, value in values.items():
        backend.save_output(identifier, value)
    futures = [backend._pending[identifier][0] for identifier in "abc"]
    backend.submit_deferred(list("abc"), release=release)
    assert settled.wait(5)
    errors = [future.exception(timeout=5) for future in futures]
    assert [error is not None for error in errors] == [False, True, False]
    assert isinstance(errors[1], store_client.EmbeddingStoreOperationError)
    assert attempts == list(keys.values())
    assert releases == [True]
    loaded = backend.store_client.load_tensors({keys[k]: SPEC for k in "ac"}, "cpu")
    assert all(torch.equal(loaded[keys[k]], values[k]) for k in "ac")
    assert keys["b"] not in native.objects
    backend.reap()
    assert not backend._pending and backend._pending_bytes == 0


def test_shared_put_attributes_rejections_after_filtering_hits(backend):
    client = backend.store_client
    native = client.store
    keys = [make_embedding_key(KEY, k) for k in "abcd"]
    pool = torch.arange(16, dtype=torch.float32).reshape(4, 2, 2)
    client.put_tensor(keys[1], pool[1].clone())
    client.register_put_pool(pool)
    put = native.batch_put_from_multi_buffers
    attempts = []

    def partial_put(batch, pointers, sizes, config):
        attempts.extend(batch)
        return [
            -200 if key == keys[2] else put([key], [ptrs], [lengths], config)[0]
            for key, ptrs, lengths in zip(batch, pointers, sizes, strict=True)
        ]

    native.batch_put_from_multi_buffers = partial_put
    backend.prepare_saves(dict.fromkeys("abcd", SPEC))
    for identifier, value in zip("abcd", pool, strict=True):
        backend.save_output(identifier, value)
    futures = [backend._pending[k][0] for k in "abcd"]
    backend.submit_deferred(list("abcd"), list(pool))
    errors = [future.exception(timeout=5) for future in futures]
    assert attempts == [keys[0], keys[2], keys[3]]
    assert isinstance(errors[2], store_client.EmbeddingStoreOperationError)
    assert errors[:2] == [None, None] and errors[3] is None
    assert set(native.objects) == {keys[0], keys[1], keys[3]}
    backend.reap()
    assert not backend._pending and backend._pending_bytes == 0


def test_partial_registration_rejection_releases_publication(backend):
    """A rejected header registration must not prevent a later publication."""
    native = backend.store_client.store
    register = native.register_buffer
    put = native.batch_put_from_multi_buffers
    native.register_buffer = lambda addr, size: (
        -500 if size == 24 else register(addr, size)
    )
    native.batch_put_from_multi_buffers = MagicMock()
    tensor = torch.ones(2, 2)
    owner = weakref.ref(tensor)
    assert backend._enqueue_save("a", tensor)
    storage_owner = weakref.ref(tensor.untyped_storage())
    future = backend._pending["a"][0]
    backend.submit_deferred(["a"])
    with pytest.raises(store_client.EmbeddingStoreOperationError, match="register"):
        future.result(timeout=5)
    del tensor
    gc.collect()
    assert owner() is None and not native.registered
    native.batch_put_from_multi_buffers.assert_not_called()
    backend.prepare_saves({})
    backend.resolve_inputs({}, {}, "cpu")
    assert backend._pending_bytes == 0
    gc.collect()
    assert storage_owner() is None  # The failed Future is still alive.
    assert backend.store_client._put_header is None
    native.register_buffer = register
    native.batch_put_from_multi_buffers = put
    backend.store_client.put_tensor("retry", torch.ones(2, 2))
    assert len(native.registered) == 1


@pytest.mark.parametrize(
    "operation",
    ["read-unregister", "header-unregister", "put", "rejected-put", "unregister"],
)
def test_native_io_owners(backend, operation):
    """Uncertain I/O retains owners; completed rejection frees them even via Future."""
    native, client = backend.store_client.store, backend.store_client
    put = native.batch_put_from_multi_buffers
    backend.max_pending_bytes = SPEC.nbytes
    tensor = torch.ones(2, 2)
    owner = weakref.ref(tensor)
    rejected = operation == "rejected-put"
    if operation in ("read-unregister", "header-unregister"):
        key = make_embedding_key(KEY, "a")
        client.put_tensor(key, tensor)
        if operation == "read-unregister":
            client.load_tensors({key: SPEC}, "cpu")
        native.unregister_buffer = MagicMock(return_value=-500)
        with pytest.raises(store_client.EmbeddingStoreError, match="unregister"):
            client.close()
        owner = weakref.ref(
            client._read_buffer
            if operation == "read-unregister"
            else client._put_header
        )
    else:
        if operation == "unregister":
            native.unregister_buffer = MagicMock(return_value=-500)
        else:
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


def test_save_output_polls_deferred_saves_only_after_completion(backend):
    """Each settled batch triggers just one scan of deferred saves."""

    class CountingFuture(Future[None]):
        polls = 0

        def done(self):
            self.polls += 1
            return super().done()

    backend.prepare_saves(dict.fromkeys("abcd", SPEC))
    tensor = torch.ones(2, 2)
    with patch.object(store_backend, "Future", CountingFuture):
        backend.save_output("a", tensor)
    deferred = backend._pending["a"][0]
    backend.save_output("b", tensor)
    assert deferred.polls == 0

    backend.submit_deferred(["b"])
    backend._pending["b"][0].result(timeout=5)
    backend.save_output("c", tensor)
    backend.save_output("d", tensor)
    assert deferred.polls == 1
    assert set(backend._pending) == {"a", "c", "d"}


@pytest.mark.parametrize("rejected", [False, True])
def test_save_output_reuses_settled_publication_budget(backend, rejected):
    """A completed or rejected PUT frees both budgets for the next output."""
    backend.max_pending_items = 1
    backend.max_pending_bytes = SPEC.nbytes
    if rejected:
        backend.store_client.store.batch_put_from_multi_buffers = lambda *args: [-200]
    backend.prepare_saves({"a": SPEC, "b": SPEC})
    backend.save_output("a", torch.ones(2, 2))
    backend.submit_deferred(["a"])
    error = backend._pending["a"][0].exception(timeout=5)
    assert (error is not None) == rejected

    backend.save_output("b", torch.ones(2, 2))
    assert set(backend._pending) == {"b"}
    assert backend._pending_bytes == SPEC.nbytes


def test_save_output_propagates_fatal_publication_error(backend):
    """An unconfirmed PUT stays charged and fails every subsequent save."""
    backend.store_client.store.batch_put_from_multi_buffers = lambda *args: [-800]
    backend.prepare_saves({"a": SPEC, "b": SPEC})
    backend.save_output("a", torch.ones(2, 2))
    backend.submit_deferred(["a"])
    error = backend._pending["a"][0].exception(timeout=5)

    for _ in range(2):
        with pytest.raises(store_client.EmbeddingStoreError) as exc:
            backend.save_output("b", torch.ones(2, 2))
        assert exc.value is error
    assert backend._pending_bytes == SPEC.nbytes


def test_publication_budget_charges_and_releases_backing_storage(backend):
    tensor = torch.arange(16, dtype=torch.float32)[:4].view(2, 2)
    owner = weakref.ref(tensor)
    backend.max_pending_items = 1
    backend.max_pending_bytes = tensor.nbytes
    assert not backend._enqueue_save("a", tensor)
    backend.max_pending_bytes = 64
    assert backend._enqueue_save("a", tensor)
    future = backend._pending["a"][0]
    storage_owner = weakref.ref(tensor.untyped_storage())
    assert not backend._enqueue_save("b", tensor)
    del tensor
    gc.collect()
    backend.reap()  # The final step-end poll precedes publication completion.
    assert owner() is not None
    backend.submit_deferred(["a"])
    future.result(timeout=5)
    assert owner() is None and storage_owner() is not None

    def load_after_reaping(*args):
        assert not backend._pending and backend._pending_bytes == 0
        assert storage_owner() is None
        return {}

    backend.prepare_saves({"b": SPEC})
    with patch.object(backend.store_client, "load_tensors", load_after_reaping):
        assert not backend.resolve_inputs({"b": SPEC}, {}, "cpu")


@pytest.mark.parametrize("rejected", [False, True])
def test_shared_storage_budget_is_released_after_last_publication(backend, rejected):
    batch = torch.arange(16, dtype=torch.float32).view(4, 4)
    backend.max_pending_items = 2
    backend.max_pending_bytes = batch.nbytes
    assert backend._enqueue_save("a", batch[:2])
    assert backend._enqueue_save("b", batch[2:])
    first = backend._pending["a"][0]
    last = backend._pending["b"][0]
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
    separate = backend._pending["c"][0]
    separate.set_result(None)
    backend.reap()
    assert backend._pending_bytes == 0


@pytest.mark.parametrize("shared_storage", [False, True])
def test_completion_race_preserves_failure_and_reclaims_other_items(
    backend, shared_storage
):
    class RacingFuture(Future[None]):
        def done(self):
            observed = super().done()
            if not observed:
                self.set_exception(store_client.EmbeddingStoreError("uncertain"))
            return observed

    racing = RacingFuture()
    other: Future[None] = Future()
    tensor = torch.ones(2, 2)
    other_tensor = tensor[:1] if shared_storage else torch.ones(2, 2)
    with patch.object(store_backend, "Future", side_effect=[racing, other]):
        assert backend._enqueue_save("race", tensor)
        assert backend._enqueue_save("other", other_tensor)
    backend.reap()
    assert backend._pending_bytes == (16 if shared_storage else 32)
    other.set_result(None)
    with pytest.raises(store_client.EmbeddingStoreError):
        backend.reap()
    assert backend._pending_bytes == 16
    with pytest.raises(store_client.EmbeddingStoreError):
        backend._enqueue_save("later", torch.ones(2, 2))


def test_readiness_and_shutdown_do_not_block_p2p_completion(backend, monkeypatch):
    ready, waiting, entered = [threading.Event() for _ in range(3)]

    original = backend._executor.shutdown

    def closing(*args, **kwargs):
        entered.set()
        return original(*args, **kwargs)

    native = backend.store_client.store

    def close_store():
        assert ready.is_set() and not native.registered
        assert backend._pending_bytes == 0
        return 0

    native.close = MagicMock(side_effect=close_store)
    put = native.batch_put_from_multi_buffers

    def waiting_put(*args):
        waiting.set()
        assert ready.wait(5)
        assert backend.store_client._put_header is not None and native.registered
        return put(*args)

    native.batch_put_from_multi_buffers = waiting_put
    connector = make_worker(backend, monkeypatch)
    connector.bind_connector_metadata(
        ECMooncakeConnectorMetadata(store_candidates={"a": SPEC})
    )
    cache: dict[str, torch.Tensor] = {}
    with (
        patch.object(
            store_backend, "_record_tensor_ready_event", return_value=MagicMock()
        ),
        patch.object(backend._executor, "shutdown", side_effect=closing),
        ThreadPoolExecutor(max_workers=1) as closer,
    ):
        connector.start_save_caches(encoder_cache=cache)
        cache["a"] = torch.arange(4, dtype=torch.float32).view(2, 2)
        connector.save_caches(cache, "a")
        assert connector.build_connector_worker_meta().pending_saves is False
        assert waiting.wait(5) and not backend.store_client.store.objects
        close = closer.submit(backend.shutdown)
        try:
            assert entered.wait(5) and not close.done()
            assert not backend._enqueue_save("late", torch.ones(2, 2))
        finally:
            ready.set()
        close.result(timeout=5)
    native.close.assert_called_once_with()
    assert not backend.store_client.store.registered and backend._pending_bytes == 0

    assert backend.store_client.store.objects[make_embedding_key(KEY, "a")][
        24:
    ] == struct.pack("<4f", 0, 1, 2, 3)


@pytest.fixture
def store_admission_scheduler(monkeypatch):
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
        store_read_buffer_bytes=80,
    )
    instance = ECMooncakeConnector(config, ECConnectorRole.SCHEDULER)
    manager = EncoderCacheManager(16, enable_events=True)
    instance.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    instance.bind_encoder_cache_reservation(manager.reserve_loads)
    try:
        yield instance, manager
    finally:
        instance.shutdown()


def test_core_scheduler_loads_only_this_steps_images(monkeypatch):
    """Text-only steps do no Store I/O; an A load never reserves future B."""
    from tests.v1.core.utils import create_requests, create_scheduler
    from vllm.config import ECTransferConfig
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as sched
    from vllm.multimodal.inputs import PlaceholderRange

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
        use_ec_connector=config,
        ec_role="ec_producer",
    )
    (request,) = create_requests(
        num_requests=1,
        num_tokens=2304,
        mm_hashes_list=[["a", "b"]],
        mm_positions=[
            [
                PlaceholderRange(offset=576, length=4),
                PlaceholderRange(offset=1728, length=4),
            ]
        ],
    )
    scheduler.add_request(request)
    manager = scheduler.encoder_cache_manager
    try:
        first = scheduler.schedule()
        assert first.num_scheduled_tokens[request.request_id] == 576
        assert isinstance(first.ec_connector_metadata, ECMooncakeConnectorMetadata)
        assert not first.ec_connector_metadata.store_loads
        assert not native.queries
        assert not manager.num_embeds_by_hash

        (other,) = create_requests(num_requests=1, num_tokens=8, req_ids=["other"])
        scheduler.add_request(other)
        second = scheduler.schedule()
        assert isinstance(second.ec_connector_metadata, ECMooncakeConnectorMetadata)
        loads = second.ec_connector_metadata.store_loads
        assert [spec.identifier for spec in loads.values()] == ["a"]
        assert request.request_id not in second.num_scheduled_tokens
        assert second.num_scheduled_tokens[other.request_id] == 8
        assert set(manager.num_embeds_by_hash) == {"a"}
        assert manager.num_free_slots == manager.cache_size - 4
        assert [len(query) for query in native.queries] == [1]

        from vllm.v1.outputs import ECConnectorOutput, ModelRunnerOutput
        from vllm.v1.request import RequestStatus

        (conflicting,) = create_requests(
            num_requests=1,
            num_tokens=8,
            mm_hashes_list=[["a"]],
            mm_positions=[[PlaceholderRange(offset=0, length=8)]],
            req_ids=["conflicting"],
        )
        scheduler.add_request(conflicting)
        blocked = scheduler.schedule()
        assert conflicting.request_id in scheduler.encoder_cache_mismatch_reqs
        assert isinstance(blocked.ec_connector_metadata, ECMooncakeConnectorMetadata)
        assert not blocked.ec_connector_metadata.store_loads
        assert manager.get_cached_num_encoder_embeds(request, 0) is None
        scheduler.update_from_output(blocked, ModelRunnerOutput(req_ids=[]))
        assert conflicting.status == RequestStatus.FINISHED_ERROR
        assert manager.num_free_slots == manager.cache_size - 4

        scheduler.ec_connector.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=ECMooncakeWorkerMetadata(
                    store_copy_done=set(loads)
                )
            )
        )
        assert manager.get_cached_num_encoder_embeds(request, 0) == 4
        assert request.request_id in scheduler.schedule().num_scheduled_tokens
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "outcome",
    ["miss", "shared-cancel", "unsafe", "mixed-size"],
)
def test_demand_read_preserves_reservations_until_completion(
    store_admission_scheduler, outcome
):
    """Pending GET holds capacity; completion copies bytes or safely refunds."""
    from tests.v1.core.utils import create_requests
    from vllm.distributed.ec_transfer.ec_connector.mooncake.store.loading import (  # noqa: E501
        StoreLoadWorker,
    )
    from vllm.multimodal.inputs import PlaceholderRange
    from vllm.v1.outputs import ECConnectorOutput

    entered, finish = threading.Event(), threading.Event()

    class DelayedStore(MemoryStore):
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
    request, shared_request = create_requests(
        num_requests=2,
        num_tokens=12,
        mm_hashes_list=[
            ["oversized", "a"] if outcome == "mixed-size" else ["a"],
            ["a"],
        ],
        mm_positions=[
            [PlaceholderRange(offset=0, length=8), PlaceholderRange(offset=8, length=2)]
            if outcome == "mixed-size"
            else [PlaceholderRange(offset=0, length=2)],
            [PlaceholderRange(offset=0, length=2)],
        ],
        req_ids=["R", "S"],
    )
    value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    survivor = None
    try:
        if outcome in {"shared-cancel", "mixed-size"}:
            client.put_tensor(make_embedding_key(KEY, "a"), value)
        if outcome == "mixed-size":
            client.put_tensor(make_embedding_key(KEY, "oversized"), torch.ones(8, 2))
        assert not scheduler.prepare_encoder_inputs(
            request, list(range(len(request.mm_features)))
        )
        assert manager.num_free_slots == 14
        if outcome == "shared-cancel":
            survivor = shared_request
            assert not scheduler.prepare_encoder_inputs(survivor, [0])
            assert manager.num_free_slots == 14
        loads = scheduler.build_connector_meta(SchedulerOutput.make_empty()).store_loads
        assert [spec.identifier for spec in loads.values()] == ["a"]
        for load_id, spec in loads.items():
            loader.submit(load_id, spec, "cpu")
        assert entered.wait(5)
        cache = {}
        assert loader.progress(cache, lambda *args: None) == ({}, set())
        assert not cache
        if outcome == "shared-cancel":
            scheduler.request_finished(request)
            manager.free(request)
            assert manager.num_freeable_slots == 14
        finish.set()
        deadline = time.monotonic() + 5

        def progress():
            while True:
                results, copied = loader.progress(cache, lambda *args: None)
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
        if outcome in {"shared-cancel", "mixed-size"}:
            assert torch.equal(cache["a"], value)
        else:
            assert not cache
            assert manager.num_free_slots == 16
        if survivor is not None:
            assert scheduler.prepare_encoder_inputs(survivor, [0])
            assert manager.get_cached_num_encoder_embeds(survivor, 0) == 2
            assert not manager.get_cached_input_ids(request)
            scheduler.request_finished(survivor)
            manager.free(survivor)
        else:
            assert scheduler.prepare_encoder_inputs(
                request, list(range(len(request.mm_features)))
            )
            if outcome == "mixed-size":
                assert "oversized" not in cache
                assert manager.get_cached_num_encoder_embeds(request, 1) == 2
                assert manager.can_allocate(request, 0, 8, 0)
                manager.allocate(request, 0)
                assert manager.num_free_slots == 6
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


@pytest.mark.parametrize(
    "capacity,outcome",
    [
        (256, "pool"),
        (1, "full"),
        (256, "unsafe-put"),
        (256, "reservation-race"),
        (256, "fanout-error"),
        (256, "warm-fanout-error"),
    ],
)
def test_worker_sends_same_bytes_to_pd_and_store_with_pool_fallback(
    monkeypatch, capacity, outcome
):
    """Exercise real Worker submission, native boundaries only are replaced."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake import transfer, worker

    destination = torch.zeros(2, 2)
    completed, entered, finish = threading.Event(), threading.Event(), threading.Event()
    observed = []
    allow_failure = threading.Event()
    abandoned = threading.Event()
    fanout_error = outcome.endswith("fanout-error")

    class Engine(MemoryTransferEngine):
        def batch_transfer_sync_write(self, session, sources, destinations, lengths):
            observed.extend(sources)
            if fanout_error:
                return -1
            return super().batch_transfer_sync_write(
                session, sources, destinations, lengths
            )

    class Control:
        def __init__(self, timeout):
            pass

        def close(self):
            pass

        def discover_shards(self, address, *, timeout_s=None):
            return [address]

        def request(self, address, data, *, timeout_s=None):
            if data["op"] == "reserve":
                if outcome == "reservation-race":
                    assert allow_failure.wait(5)
                    raise TimeoutError("reservation failed during source handoff")
                return dict(
                    dst_session="pd",
                    dst_ptr=destination.data_ptr(),
                    nbytes=destination.nbytes,
                    reservation_id="reservation",
                )
            if data["op"] == "complete_batch":
                completed.set()
                return {"items": [{"completed": True} for _ in data["items"]]}
            if data["op"] == "cancel" and fanout_error:
                abandoned.set()
                return {"cancelled": True}
            raise AssertionError(data)

    class Native(MemoryStore):
        def batch_put_from_multi_buffers(self, keys, pointers, sizes, config):
            if outcome == "warm-fanout-error":
                return super().batch_put_from_multi_buffers(
                    keys, pointers, sizes, config
                )
            entered.set()
            assert finish.wait(5)
            assert pointers[0][1] == (
                value.data_ptr() if outcome == "reservation-race" else observed[0]
            )
            result = super().batch_put_from_multi_buffers(keys, pointers, sizes, config)
            return [-800] if outcome == "unsafe-put" else result

    engine = Engine()
    registered = engine.registered
    native = Native()
    client = store_client.MooncakeEmbeddingStoreClient(native)
    monkeypatch.setattr(worker, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(transfer, "TransferEngine", lambda: engine)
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
    key = make_embedding_key(instance._output_store.namespace, "a")
    if outcome == "warm-fanout-error":
        client.put_tensor(key, value)
    metadata = ECMooncakeConnectorMetadata(
        pushes=[ECMooncakePushSpec("a", 16, (2, 2), "float32", "tcp://pd", "T", "R")],
        store_candidates={} if outcome == "warm-fanout-error" else {"a": SPEC},
    )
    try:
        instance.start_save_caches(metadata, {})

        def pause_before_bind(frame, event, arg):
            if (
                event == "call"
                and frame.f_code is worker.ECMooncakeWorker._bind_push_source.__code__
            ):
                allow_failure.set()
                deadline = time.monotonic() + 5
                while instance._producer_pushes.pending:
                    assert time.monotonic() < deadline
                    time.sleep(0.001)
            return None

        previous_trace = sys.gettrace()
        try:
            if outcome == "reservation-race":
                sys.settrace(pause_before_bind)
            instance.save_caches({"a": value}, "a")
        finally:
            sys.settrace(previous_trace)
        instance.build_connector_worker_meta()
        if fanout_error:
            assert abandoned.wait(5)
            assert not completed.is_set()
            # P2P failure must leave Store usable, including when PUT owns no lease.
            assert client.batch_exists([key]) == [outcome == "warm-fanout-error"]
            instance.get_finished(set())
            if outcome == "warm-fanout-error":
                assert not entered.is_set()
                reusable = instance._producer_memory.stage([value])
                assert reusable is not None
                instance._producer_memory.release(reusable)
                assert torch.equal(client.load_tensors({key: SPEC}, "cpu")[key], value)
            else:
                assert entered.wait(5)
                assert instance._producer_memory.stage([value]) is None
        elif outcome == "reservation-race":
            assert entered.wait(5)
            assert not observed and not instance._output_store._deferred
        else:
            assert entered.wait(5)
            assert completed.wait(5)  # PD is notified even while PUT is blocked.
            if outcome in {"pool", "unsafe-put"}:
                assert instance._producer_memory.stage([value]) is None
            assert torch.equal(destination, value)
            assert (
                observed[0] != value.data_ptr()
                if capacity > 1
                else observed[0] == value.data_ptr()
            )
        finish.set()
    finally:
        finish.set()
        if outcome == "unsafe-put":
            with pytest.raises(store_client.EmbeddingStoreError, match="unconfirmed"):
                instance.close()
        else:
            instance.close()
    blob = next(iter(native.objects.values()))
    assert blob[24:] == bytes(value.view(torch.uint8).view(-1))
    if outcome == "unsafe-put":
        assert native.registered and registered
        assert instance._producer_memory.stage([value]) is None
        return
    assert not native.registered
    assert not registered


@pytest.fixture
def mooncake_source_transport(monkeypatch):
    from vllm.distributed.ec_transfer.ec_connector.mooncake import transfer

    engine = MemoryTransferEngine()
    monkeypatch.setattr(transfer, "TransferEngine", lambda: engine)
    transport = transfer.MooncakeTransfer("127.0.0.1", "tcp")
    try:
        yield transport, engine
    finally:
        transport.close()


@pytest.mark.parametrize("mode", ["new", "shared", "same-batch"])
def test_source_size_conflict_preserves_registration_ownership(
    mooncake_source_transport, mode
):
    """A rejected batch must neither invent registrations nor leak shared refs."""
    transport, engine = mooncake_source_transport
    original, other = torch.ones(4), torch.ones(4)
    if mode == "same-batch":
        initial = []
        conflicting = [other[:1], other]
    else:
        initial = transport.acquire_sources(
            [original, other] if mode == "shared" else [original]
        )
        conflicting = [other, original[:1]]
    with pytest.raises(RuntimeError, match="changed size"):
        transport.acquire_sources(conflicting)
    if mode != "shared":
        acquired = transport.acquire_sources([other, other])
        assert other.data_ptr() in engine.registered
        assert transport.release_sources(acquired)
    assert transport.release_sources(initial)
    assert not engine.registered


@pytest.mark.parametrize("retained", [False, True])
def test_registration_failure_keeps_existing_owners(
    mooncake_source_transport, retained
):
    """New registration failure preserves active and failed-unregister owners."""
    transport, engine = mooncake_source_transport
    original = torch.ones(4)
    owner = weakref.ref(original)
    initial = transport.acquire_sources([original])
    if retained:
        engine.reject_unregistration = True
        assert not transport.release_sources(initial)
        engine.reject_unregistration = False
    engine.reject_registration = True
    with pytest.raises(RuntimeError, match="source registration failed"):
        transport.acquire_sources([original, torch.ones(4)])
    del original
    gc.collect()
    assert owner() is not None
    transport.close()
    gc.collect()
    assert owner() is None
    assert not engine.registered


@pytest.fixture
def thread_start_failure(monkeypatch):
    def reject_next(prefix):
        start = threading.Thread.start
        rejected = False

        def start_or_reject(thread, *args, **kwargs):
            nonlocal rejected
            if thread.name.startswith(prefix) and not rejected:
                rejected = True
                raise RuntimeError("can't start new thread")
            return start(thread, *args, **kwargs)

        monkeypatch.setattr(threading.Thread, "start", start_or_reject)

    return reject_next


@pytest.mark.parametrize("failure", ["start", "tracking"])
def test_fanout_rejects_unaccepted_tasks(monkeypatch, thread_start_failure, failure):
    """A failed submission cannot run later or outlive its fanout."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake import worker

    monkeypatch.setattr(worker, "ensure_mooncake_available", lambda: None)
    instance = worker.ECMooncakeWorker(create_ec_vllm_config(ec_role="ec_producer"))
    calls = []

    def reject_tracking(index, future):
        raise RuntimeError("tracking failed")

    if failure == "start":
        thread_start_failure("ec-mooncake-shard")
    try:
        with pytest.raises(worker._FanoutError):
            instance._run_fanout(
                [lambda: None, lambda: calls.append("old-write")],
                reject_tracking if failure == "tracking" else None,
            )
        instance._run_fanout([lambda: None, lambda: None])
    finally:
        instance.close()
    assert not calls


def test_producer_submission_failure_retries_once(thread_start_failure):
    """Retrying batch submission must not execute it twice."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
        ProducerPushManager,
    )

    manager = ProducerPushManager()
    record, _ = manager.reserve(
        ECMooncakePushSpec("a", 16, (2, 2), "float32", "tcp://pd", "T", "R"), Future
    )
    record.reservation_future.set_result([])
    assert manager.bind_source("a", torch.ones(2, 2), None)
    calls = []

    def run_batch(records):
        calls.append(records[0].spec.transfer_id)
        manager.begin_writing(records[0])
        manager.begin_notifying(records)
        manager.complete(records)

    thread_start_failure("review-producer")
    with ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="review-producer"
    ) as pool:
        with pytest.raises(RuntimeError, match="can't start"):
            manager.submit_batches(pool, run_batch)
        manager.submit_batches(pool, run_batch)
    assert calls == ["T"]
    assert not manager.poll()
    assert not manager.pending


@pytest.mark.parametrize("then", ["encoded", "cancelled"])
def test_reserved_push_waiting_for_its_image_is_not_pending(then):
    """A paused engine never encodes the image, so the push must let it go idle."""
    from vllm.distributed.ec_transfer.ec_connector.mooncake.producer import (
        ProducerPushManager,
    )

    manager = ProducerPushManager()
    record, _ = manager.reserve(
        ECMooncakePushSpec("a", 16, (2, 2), "float32", "tcp://pd", "T", "R"), Future
    )
    assert manager.pending
    record.reservation_future.set_result([])
    assert not manager.pending

    if then == "encoded":
        manager.bind_source("a", torch.ones(2, 2), None)
    else:
        manager.cancel_requests({"R"})
    assert manager.pending


def test_producer_pool_orders_each_copy_stream_after_initial_allocation(monkeypatch):
    """CPU tensors emulate CUDA storage; assert ordering before real copies."""
    from contextlib import contextmanager

    from vllm.distributed.ec_transfer.ec_connector.mooncake import transfer
    from vllm.distributed.ec_transfer.ec_connector.mooncake.memory import (
        ProducerMemoryPool,
    )

    ready, allocation_stream = MagicMock(), MagicMock()
    active = threading.local()
    streams = []
    allocate = torch.empty

    class CudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda")

        def copy_(self, source, **kwargs):
            assert active.stream.wait_event.call_count == 1
            assert active.stream.wait_event.call_args.args == (ready,)
            assert ready.record.call_args.args == (allocation_stream,)
            return super().copy_(source)

    @contextmanager
    def activate(stream):
        active.stream = stream
        yield

    def new_stream(**kwargs):
        stream = MagicMock()
        streams.append(stream)
        return stream

    native = MagicMock()
    native.initialize.return_value = native.batch_register_memory.return_value = 0
    native.unregister_memory.return_value = 0
    monkeypatch.setattr(transfer, "TransferEngine", lambda: native)
    monkeypatch.setattr(
        torch,
        "empty",
        lambda *a, **kw: allocate(*a, **{**kw, "device": "cpu"}).as_subclass(
            CudaTensor
        ),
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda: ready)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: allocation_stream)
    monkeypatch.setattr(torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(torch.cuda, "stream", activate)
    transport = transfer.MooncakeTransfer("127.0.0.1", "tcp")
    pool = ProducerMemoryPool(256, transport)
    source = torch.arange(4, dtype=torch.float32).reshape(2, 2).as_subclass(CudaTensor)

    def copy_twice():
        for _ in range(2):
            staged = pool.stage([source])
            assert torch.equal(staged.tensors[0], source)
            pool.release(staged)

    copy_twice()
    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(copy_twice).result(timeout=5)
    assert ready.record.call_count == 1 and len(streams) == 2
    pool.close()
    transport.close()
