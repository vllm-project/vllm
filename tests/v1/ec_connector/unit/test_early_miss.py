from concurrent.futures import Future

import pytest

from tests.v1.ec_connector.unit.test_cross_encoder_cache import (
    store_admission_scheduler,  # noqa: F401
)
from tests.v1.ec_connector.unit.test_memfd_prefetch import SPEC, make_pool, wait

pytestmark = pytest.mark.cpu_test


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


def test_mixed_group_is_not_partially_consumed():
    pool, native, _ = make_pool(size=320, quota=160)
    try:
        pool.add("R", {"missing": SPEC, "a": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        assert not pool.arena.consume_completed_misses(
            "R", {"missing": SPEC, "a": SPEC}
        )
        assert pool.arena.consume_completed_misses("R", {"missing": SPEC})
    finally:
        pool.close()
    assert not native.registered


def test_active_or_exceptional_get_is_not_a_negative():
    pool, native, _ = make_pool()
    try:
        pool.add("R", {"missing": SPEC})
        wait(lambda: pool.stats()["active_reads"] == 0)
        entry = pool.arena._entries["missing"]
        original = entry.future
        try:
            entry.future = Future()
            assert not pool.arena.consume_completed_misses("R", {"missing": SPEC})
            entry.future.set_exception(ValueError("unsafe"))
            with pytest.raises(ValueError, match="unsafe"):
                pool.arena.consume_completed_misses("R", {"missing": SPEC})
        finally:
            entry.future = original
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
