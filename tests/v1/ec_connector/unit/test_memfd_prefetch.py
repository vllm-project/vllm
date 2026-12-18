# SPDX-License-Identifier: Apache-2.0
"""CPU-only shared-memory and Scheduler-to-Worker state-machine checks."""

import json
import subprocess
import sys
import threading
import time

import pytest
import torch

from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
    MemoryStore,
    store_admission_scheduler,  # noqa: F401
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
    make_embedding_key,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (
    StoreLoadSpec,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.memfd_prefetch import (  # noqa: E501
    MemfdSchedulerPrefetch,
    MemfdWorkerLoader,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.memfd_region import (  # noqa: E501
    MemfdRegion,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.store_client import (  # noqa: E501
    EmbeddingStoreError,
    MooncakeEmbeddingStoreClient,
)

pytestmark = pytest.mark.cpu_test
SPEC = TensorSpec((2, 2), "torch.float32", 16)


def wait(predicate):
    deadline = time.monotonic() + 5
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("CPU future timed out")
        time.sleep(0.001)


def make_pool(size=160, quota=80, workers=4):
    native = MemoryStore()
    client = MooncakeEmbeddingStoreClient(native, read_buffer_bytes=size)
    tensor = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    client.put_tensor(make_embedding_key("test", "a"), tensor)
    client.put_tensor(make_embedding_key("test", "b"), tensor + 1)
    pool = MemfdSchedulerPrefetch("test", size, quota, workers=workers, client=client)
    return pool, native, tensor


def test_memfd_fresh_process_and_bidirectional_visibility():
    region = MemfdRegion(4096)
    try:
        region.blocks[10] = 17
        child = """
import json,sys
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
    memfd_region,
)
MemfdRegion = memfd_region.MemfdRegion
MemfdDescriptor = memfd_region.MemfdDescriptor  # noqa: E501
r=MemfdRegion.attach(MemfdDescriptor(**json.loads(sys.argv[1])))
assert int(r.blocks[10])==17
r.blocks[11]=33
r.cleanup()
"""
        from dataclasses import asdict

        subprocess.run(
            [sys.executable, "-c", child, json.dumps(asdict(region.descriptor))],
            check=True,
            timeout=30,
            close_fds=True,
        )
        assert int(region.blocks[11]) == 33
    finally:
        region.cleanup()


@pytest.mark.parametrize("missing", [False, True])
def test_scheduler_get_worker_copy_and_ack(missing):
    pool, native, tensor = make_pool()
    worker_client = MooncakeEmbeddingStoreClient(MemoryStore(), read_buffer_bytes=160)
    loader = MemfdWorkerLoader(worker_client, "test")
    identifier = "missing" if missing else "a"
    spec = StoreLoadSpec(identifier, SPEC, 0, "R")
    try:
        pool.add("R", {identifier: SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert pool.ready("L", spec)
        shared = pool.dispatch({"L": spec})
        assert worker_client._read_buffer is None
        loader.submit_memfd(shared, pool.descriptor, "cpu", pool.stats())
        cache = {}
        results, copied = loader.progress(cache, "cpu", lambda *args: None)
        if missing:
            assert results == {"L": False} and not copied and not cache
        else:
            assert copied == {"L"} and torch.equal(cache["a"], tensor)
            assert pool.stats()["leased_items"] == 1
            assert worker_client._read_buffer is None
        pool.complete(results, copied)
        assert pool.stats()["leased_items"] == 0
        assert pool.stats()["demand_bytes"] == 0
    finally:
        loader.shutdown()
        pool.close()
        worker_client.close()
    assert not native.registered


def test_formal_read_without_add_uses_same_shared_pool():
    pool, _, _ = make_pool()
    try:
        spec = StoreLoadSpec("a", SPEC, 0, "R")
        pool.ready("L", spec)
        wait(lambda: pool.ready("L", spec))
        assert pool.stats()["demand_items"] == 1
        pool.add("R", {"a": SPEC})
        assert pool.stats()["submitted"] == 0
        shared = pool.dispatch({"L": spec})
        assert shared["L"].success
        pool.complete({}, {"L"})
        assert pool.stats()["demand_items"] == 0
    finally:
        pool.close()


def test_quota_pending_refill_after_ack():
    pool, _, _ = make_pool(size=120, quota=40)
    try:
        pool.add("A", {"a": SPEC})
        pool.add("B", {"b": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert pool.stats()["prefetch_bytes"] == 40
        assert pool.stats()["pending_items"] == 1
        spec = StoreLoadSpec("a", SPEC, 0, "A")
        assert pool.ready("L", spec)
        pool.dispatch({"L": spec})
        pool.complete({}, {"L"})
        wait(lambda: pool.stats()["completed"] == 2)
        assert pool.stats()["prefetch_bytes"] <= 40
        assert pool.stats()["pending_items"] == 0
    finally:
        pool.close()


def test_duplicate_requests_share_get_and_hold_until_all_acks():
    pool, native, _ = make_pool()
    calls = []
    original = native.batch_get_into

    def counted(*args):
        calls.append(args[0])
        return original(*args)

    native.batch_get_into = counted
    try:
        pool.add("R1", {"a": SPEC})
        pool.add("R2", {"a": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        a, b = StoreLoadSpec("a", SPEC, 0, "R1"), StoreLoadSpec("a", SPEC, 0, "R2")
        assert pool.ready("L1", a) and pool.ready("L2", b)
        pool.dispatch({"L1": a, "L2": b})
        pool.complete({}, {"L1"})
        assert pool.stats()["leased_items"] == 1
        pool.complete({}, {"L2"})
        assert pool.stats()["leased_items"] == 0 and len(calls) == 1
    finally:
        pool.close()


def test_cancel_inflight_get_retains_ownership_until_native_finishes():
    pool, native, _ = make_pool()
    entered, release = threading.Event(), threading.Event()
    original = native.batch_get_into

    def slow(*args):
        entered.set()
        assert release.wait(5)
        return original(*args)

    native.batch_get_into = slow
    try:
        pool.add("R", {"a": SPEC})
        assert entered.wait(5)
        pool.cancel("R")
        assert pool.stats()["active_reads"] == 1
        assert pool.stats()["retained_bytes"] >= 40
    finally:
        release.set()
        pool.close()


def test_uncertain_get_is_fatal_not_cache_miss():
    pool, native, _ = make_pool()
    native.batch_get_into = lambda *args: [-901]
    try:
        spec = StoreLoadSpec("a", SPEC, 0, "R")
        pool.ready("L", spec)
        wait(lambda: pool._normal_loads["L"].future.done())
        with pytest.raises(EmbeddingStoreError):
            pool.dispatch({"L": spec})
        with pytest.raises(EmbeddingStoreError):
            pool.close()
        assert pool.client._read_buffer is not None
        assert pool.region.blocks is not None
    finally:
        # Fake native implementation has no actual in-flight transfer.
        # Only this mock test may manually remove the simulated poison.
        pool.client._poisoned = False
        pool.client.close()
        pool.region.cleanup()


def test_worker_h2d_completion_ack_controls_shared_range(monkeypatch):
    pool, _, _ = make_pool()
    client = MooncakeEmbeddingStoreClient(MemoryStore(), read_buffer_bytes=160)
    loader = MemfdWorkerLoader(client, "test")
    done = threading.Event()
    try:
        pool.add("R", {"a": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        spec = StoreLoadSpec("a", SPEC, 0, "R")
        assert pool.ready("L", spec)
        loader.submit_memfd(
            pool.dispatch({"L": spec}), pool.descriptor, "cpu", pool.stats()
        )
        source = next(iter(loader._shared_readers.values()))
        monkeypatch.setattr(
            source.client, "copy_completed", lambda copy, wait=False: done.is_set()
        )
        cache = {}
        results, copied = loader.progress(cache, "cpu", lambda *args: None)
        assert results == {"L": True} and not copied and not cache
        pool.complete(results, copied)
        pool.cancel("R")
        assert pool.stats()["leased_items"] == 1
        done.set()
        results, copied = loader.progress(cache, "cpu", lambda *args: None)
        assert copied == {"L"}
        pool.complete(results, copied)
        assert pool.stats()["leased_items"] == 0
    finally:
        done.set()
        loader.shutdown()
        pool.close()
        client.close()


def test_shared_negative_is_request_scoped():
    pool, native, _ = make_pool(size=320, quota=160)
    try:
        pool.add("R", {"missing": SPEC})
        pool.add("S", {"missing": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert not pool.arena.consume_completed_misses("stranger", {"missing": SPEC})
        assert pool.arena.consume_completed_misses("R", {"missing": SPEC})
        assert not pool.arena.consume_completed_misses("R", {"missing": SPEC})
        assert pool.arena.consume_completed_misses("S", {"missing": SPEC})
        assert pool.stats()["leased_items"] == 0
    finally:
        pool.close()
    assert not native.registered


@pytest.mark.parametrize("identifiers", [["missing"], ["missing", "other-missing"]])
def test_real_connector_admits_completed_misses_without_reserving(
    store_admission_scheduler,  # noqa: F811 - pytest fixture injection
    identifiers,
):
    from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
        _empty_store_step,
        _store_request,
    )

    scheduler, manager = store_admission_scheduler
    pool, native, _ = make_pool(size=320, quota=160)
    scheduler._scheduler_prefetch = pool
    scheduler._memfd_prefetch = True
    scheduler._prefetch_buffer_bytes = 320
    request = _store_request("R", {key: SPEC for key in identifiers})
    scheduler.on_new_request(request)
    wait(lambda: pool.stats()["active_reads"] == 0)
    assert scheduler.ensure_cache_available(request, 0)
    assert manager.num_free_slots == 16
    assert not manager.request_cached_ids
    assert not scheduler._store_loading.has_pending()
    meta = scheduler.build_connector_meta(_empty_store_step())
    assert not meta.store_shared_loads
    assert meta.store_prefetch_stats["scheduler_miss_fastpath"] == len(identifiers)
    assert scheduler.ensure_cache_available(request, 0)
    assert pool.stats()["scheduler_miss_fastpath"] == len(identifiers)
    scheduler.request_finished(request)
    assert "R" not in scheduler._store_loading._tried


def test_actual_connector_rolls_back_miss_before_worker_and_retries_normal_encode(
    store_admission_scheduler,  # noqa: F811 - pytest fixture injection
):
    from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
        _empty_store_step,
        _store_request,
    )

    scheduler, manager = store_admission_scheduler
    pool, native, _ = make_pool(size=320, quota=160)
    scheduler._scheduler_prefetch = pool
    scheduler._memfd_prefetch = True
    request = _store_request("R", {"missing": SPEC})
    scheduler.on_new_request(request)
    wait(lambda: pool.stats()["active_reads"] == 0)
    assert not scheduler.ensure_cache_available(request, 0)
    assert manager.num_free_slots == 14
    meta = scheduler.build_connector_meta(_empty_store_step())
    assert not meta.store_shared_loads
    assert meta.store_prefetch_stats["scheduler_miss_fastpath"] == 1
    assert manager.num_free_slots == 16
    assert not scheduler._store_loading.has_pending()
    assert scheduler.ensure_cache_available(request, 0)
    assert not scheduler.build_connector_meta(_empty_store_step()).store_shared_loads
    assert pool.stats()["scheduler_miss_fastpath"] == 1
    # The same requested identifier was tried once, not an infinite miss retry.
    assert not manager.request_cached_ids


def test_actual_scheduler_shared_metadata_and_completion(monkeypatch):
    from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
        _empty_store_step,
        _store_request,
    )
    from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
    from vllm.distributed.ec_transfer.ec_connector.mooncake import metadata as meta
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as sched
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
        memfd_prefetch as shared,
    )
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.outputs import ECConnectorOutput

    monkeypatch.setattr(sched, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(
        shared,
        "create_mooncake_embedding_prefetch_client",
        lambda size: MooncakeEmbeddingStoreClient(
            MemoryStore(), read_buffer_bytes=size
        ),
    )
    config = create_ec_vllm_config(
        ec_role="ec_producer", dtype=torch.float32, encoder_output_widths={"image": 2}
    )
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_prefetch=True,
        store_prefetch_backend="memfd",
        store_cpu_buffer_bytes=160,
        store_prefetch_buffer_bytes=80,
    )
    scheduler = sched.ECMooncakeScheduler(config)
    manager = EncoderCacheManager(16)
    scheduler.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    scheduler.bind_encoder_cache_allocator(manager, 8)
    loader_client = MooncakeEmbeddingStoreClient(MemoryStore(), read_buffer_bytes=160)
    loader = MemfdWorkerLoader(loader_client, "unused")
    try:
        pool = scheduler._scheduler_prefetch
        value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        pool.client.put_tensor(make_embedding_key(pool.namespace, "a"), value)
        request = _store_request("R", {"a": SPEC})
        scheduler.on_new_request(request)
        wait(lambda: pool.stats()["completed"] == 1)
        assert manager.num_free_slots == 16  # prefetch requires no GPU admission
        assert not scheduler.ensure_cache_available(request, 0)
        step = scheduler.build_connector_meta(_empty_store_step())
        assert not step.store_loads and len(step.store_shared_loads) == 1
        assert step.store_prefetch_stats["scheduler_side"] == 1
        # Exercise the real Scheduler output encoding, not only Python objects.
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

        decoder = MsgpackDecoder(type(step))
        step = decoder.decode(MsgpackEncoder().encode(step))
        loader.submit_memfd(
            step.store_shared_loads,
            step.store_shared_region,
            "cpu",
            step.store_prefetch_stats,
        )
        cache = {}
        results, copied = loader.progress(cache, "cpu", lambda *args: None)
        assert copied and torch.equal(cache["a"], value)
        scheduler.update_connector_output(
            ECConnectorOutput(
                ec_connector_worker_meta=meta.ECMooncakeWorkerMetadata(
                    store_read_results=results, store_copy_done=copied
                )
            )
        )
        assert scheduler.ensure_cache_available(request, 0)
        assert pool.stats()["leased_items"] == 0
        scheduler.request_finished(request)
        scheduler.reset()
        loader.reset()
    finally:
        loader.shutdown()
        scheduler.close()
        loader_client.close()


@pytest.mark.parametrize("outcome", ["miss", "hit", "mixed", "shared-miss", "unsafe"])
def test_completed_pending_miss_is_consumed_before_next_admission(monkeypatch, outcome):
    """A completed miss must not need another metadata/Worker round to encode."""
    from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
        _empty_store_step,
        _store_request,
    )
    from tests.v1.ec_connector.unit.utils import create_ec_vllm_config
    from vllm.distributed.ec_transfer.ec_connector.mooncake import metadata as meta
    from vllm.distributed.ec_transfer.ec_connector.mooncake import scheduler as sched
    from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding import (
        memfd_prefetch as shared,
    )
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
    from vllm.v1.outputs import ECConnectorOutput

    entered, finish = threading.Event(), threading.Event()

    class DelayedStore(MemoryStore):
        def __init__(self):
            super().__init__()
            self.read_count = 0

        def batch_get_into(self, keys, pointers, sizes):
            self.read_count += len(keys)
            entered.set()
            assert finish.wait(5), "test did not release the native GET"
            if outcome == "unsafe":
                return [-901] * len(keys)
            return super().batch_get_into(keys, pointers, sizes)

    native = DelayedStore()
    monkeypatch.setattr(sched, "ensure_mooncake_available", lambda: None)
    monkeypatch.setattr(
        shared,
        "create_mooncake_embedding_prefetch_client",
        lambda size: MooncakeEmbeddingStoreClient(native, read_buffer_bytes=size),
    )
    config = create_ec_vllm_config(
        ec_role="ec_producer", dtype=torch.float32, encoder_output_widths={"image": 2}
    )
    config.model_config.multimodal_config = None
    config.lora_config = None
    config.ec_transfer_config.ec_connector_extra_config.update(
        cross_encoder_cache=True,
        store_prefetch=True,
        store_prefetch_backend="memfd",
        store_cpu_buffer_bytes=320,
        store_prefetch_buffer_bytes=160,
    )
    scheduler = sched.ECMooncakeScheduler(config)
    manager = EncoderCacheManager(16)
    scheduler.bind_encoder_cache_query(manager.get_cached_num_encoder_embeds)
    scheduler.bind_encoder_cache_allocator(manager, 8)
    pool = scheduler._scheduler_prefetch
    identifiers = (
        ["a", "missing"]
        if outcome == "mixed"
        else ["a" if outcome == "hit" else "missing"]
    )
    expected = {key: SPEC for key in identifiers}
    request = _store_request("R", expected)
    other = _store_request("S", expected) if outcome == "shared-miss" else None
    loader_client = MooncakeEmbeddingStoreClient(MemoryStore(), read_buffer_bytes=320)
    loader = MemfdWorkerLoader(loader_client, "unused")
    try:
        value = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        pool.client.put_tensor(make_embedding_key(pool.namespace, "a"), value)
        scheduler.on_new_request(request)
        assert entered.wait(2)
        assert not scheduler.ensure_cache_available(request, 0)
        if other is not None:
            scheduler.on_new_request(other)
            assert not scheduler.ensure_cache_available(other, 0)
        assert not scheduler.build_connector_meta(
            _empty_store_step()
        ).store_shared_loads
        assert manager.num_free_slots == 16 - 2 * len(expected)
        assert not scheduler.ensure_cache_available(request, 0)
        finish.set()
        wait(lambda: pool.stats()["active_reads"] == 0)
        if outcome == "unsafe":
            with pytest.raises(EmbeddingStoreError, match="unconfirmed"):
                scheduler.ensure_cache_available(request, 0)
            assert native.registered
            return
        # This check happens BEFORE another metadata build. All misses can encode.
        assert scheduler.ensure_cache_available(request, 0) == ("a" not in expected)
        if other is not None:
            assert scheduler.ensure_cache_available(other, 0)
        step = scheduler.build_connector_meta(_empty_store_step())
        assert len(step.store_shared_loads) == int("a" in expected)
        if step.store_shared_loads:
            loader.submit_memfd(
                step.store_shared_loads, step.store_shared_region, "cpu", pool.stats()
            )
            cache = {}
            results, copied = loader.progress(cache, "cpu", lambda *args: None)
            assert torch.equal(cache["a"], value)
            scheduler.update_connector_output(
                ECConnectorOutput(
                    ec_connector_worker_meta=meta.ECMooncakeWorkerMetadata(
                        store_read_results=results, store_copy_done=copied
                    )
                )
            )
        assert scheduler.ensure_cache_available(request, 0)
        assert native.read_count == len(expected)
        assert not scheduler.build_connector_meta(
            _empty_store_step()
        ).store_shared_loads
        assert pool.stats()["leased_items"] == 0
        assert manager.num_free_slots == (14 if "a" in expected else 16)
    finally:
        finish.set()
        loader.shutdown()
        if outcome == "unsafe":
            with pytest.raises(RuntimeError, match="unconfirmed"):
                scheduler.close()
        else:
            scheduler.close()
        loader_client.close()
