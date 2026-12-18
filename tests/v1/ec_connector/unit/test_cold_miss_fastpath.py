from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
    store_admission_scheduler,  # noqa: F401
)
from tests.v1.ec_connector.unit.test_memfd_prefetch import (
    SPEC,
    MemfdWorkerLoader,
    MemoryStore,
    MooncakeEmbeddingStoreClient,
    make_pool,
    torch,
    wait,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.loading import (
    StoreLoadScheduler,
)
from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.memfd_prefetch import (  # noqa: E501
    MemfdSchedulerPrefetch,
)

"""Real CPU memfd and scheduler state-machine proof; no GPU/native RDMA."""


pytestmark = pytest.mark.cpu_test


def dispatch_ready(pool, loading):
    starts = loading.metadata(ready=pool.ready)
    count = pool.stats()["scheduler_miss_fastpath"]
    hits = pool.resolve_completed_misses(starts, loading)
    misses = {key: False for key in starts if key not in hits}
    assert pool.stats()["scheduler_miss_fastpath"] == count + len(misses)
    return pool.dispatch(hits), misses


def split_completed_misses(pool, starts):
    return MemfdSchedulerPrefetch.resolve_completed_misses(pool, starts, None)


@pytest.mark.parametrize(
    "identifiers", [["missing"], ["a"], ["a", "missing"], ["missing", "other-missing"]]
)
def test_confirmed_miss_skips_worker_and_hit_still_copies_and_acks(identifiers):
    pool, native, tensor = make_pool(size=320, quota=160)
    loading = StoreLoadScheduler(320)
    releases = []
    workerclient = MooncakeEmbeddingStoreClient(MemoryStore(), read_buffer_bytes=320)
    worker = MemfdWorkerLoader(workerclient, "test")
    expected = {key: SPEC for key in identifiers}

    def reserve(keys):
        return {
            key: lambda success, k=key: releases.append((k, success)) for key in keys
        }

    try:
        pool.add("R", expected)
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert not loading.ensure("R", expected, reserve)
        loads, misses = dispatch_ready(pool, loading)
        assert len(misses) == sum(key != "a" for key in identifiers)
        assert len(loads) == sum(key == "a" for key in identifiers)
        assert all(load.success for load in loads.values())
        assert sum(not success for key, success in releases) == len(misses)
        if loads:
            worker.submit_memfd(loads, pool.descriptor, "cpu", pool.stats())
            cache = {}
            results, copied = worker.progress(cache, "cpu", lambda *a: None)
            assert torch.equal(cache["a"], tensor)
            pool.complete(results, copied)
            loading.complete(results, copied)
        assert not loading.has_pending()
        assert loading.ensure("R", expected, reserve)
        assert pool.stats()["leased_items"] == 0 and pool.stats()["demand_bytes"] == 0
        assert sorted(releases) == sorted((key, key == "a") for key in identifiers)
    finally:
        worker.shutdown()
        pool.close()
        workerclient.close()
    assert not native.registered


def test_inflight_or_dispatched_task_cannot_be_released():
    for dispatched, done in [(False, False), (True, True)]:
        future = Future()
        if done:
            future.set_result(False)
        lease = SimpleNamespace(dispatched=dispatched, future=future)
        pool = SimpleNamespace(_leases={"L": lease}, _normal_loads={})
        with pytest.raises(RuntimeError):
            split_completed_misses(pool, {"L": object()})


def test_failed_future_is_not_silently_converted_to_cache_miss():
    future = Future()
    future.set_exception(ValueError("native failure"))
    pool = SimpleNamespace(
        _leases={"L": SimpleNamespace(dispatched=False, future=future)},
        _normal_loads={},
    )
    with pytest.raises(ValueError, match="native failure"):
        split_completed_misses(pool, {"L": object()})


def test_cancellation_during_inflight_get_retains_existing_lifecycle():
    pool, native, _ = make_pool()
    loading = StoreLoadScheduler(160)
    try:
        pool.add("R", {"missing": SPEC})
        assert not loading.ensure(
            "R",
            {"missing": SPEC},
            lambda keys: {key: lambda success: None for key in keys},
        )
        loading.request_finished("R")
        pool.cancel("R")
        wait(lambda: pool.stats()["active_reads"] == 0)
        pool.reconcile(loading.live_load_ids())
        assert not loading.has_pending()
        assert pool.stats()["leased_items"] == 0
    finally:
        pool.close()
    assert not native.registered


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


def test_actual_scheduler_remains_runnable_for_waiting_requests_after_empty_step():
    from vllm.v1.core.sched.scheduler import Scheduler

    # The supported TP-only topology does not enable the PP idle-step fence.
    fake = SimpleNamespace(_idle_step=None, has_requests=lambda: True)
    assert Scheduler.should_schedule(fake)
