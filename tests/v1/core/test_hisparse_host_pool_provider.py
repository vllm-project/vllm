# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for HiSparse host pool reservation and release."""

import numpy as np
import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import CacheConfig, KVTransferConfig, SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnector,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.hisparse import host_pool_provider
from vllm.v1.hisparse.backend import HiSparseBackend
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.host_pool_provider import (
    BusyBlocks,
    HostPoolReservation,
    PartialReservation,
)
from vllm.v1.hisparse.layout import HISPARSE_HOT_SUFFIX
from vllm.v1.hisparse.runtime import drop_hisparse_host_pool, get_hisparse_host_pool
from vllm.v1.request import RequestStatus

from .test_prefix_caching import (
    HISPARSE_BLOCK_SIZE as B,
)
from .test_prefix_caching import (
    _allocate_scheduled,
    _finish_hisparse_step,
    _publish_hisparse_pages,
    make_hisparse_kv_cache_config,
    make_request,
)

pytestmark = pytest.mark.cpu_test


class FakeProvider:
    """A session over a shared set of pages. Different engines reuse local IDs."""

    # Keep host scheduling jitter out of capacity tests.
    call_timeout_s = 1.0

    def __init__(self, free):
        self.free = free
        self.pages = {}
        self.aborts = []
        self.closed = False
        self.retry_next = False
        self.deferred_releases = None
        self.attempts = []
        self.generations = []

    def reserve_blocks(self, block_ids, generation, deadline):
        self.attempts.append(block_ids)
        self.generations.append(generation)
        busy = tuple(i for i in block_ids if i in self.pages)
        if busy:
            return BusyBlocks(busy)
        for block_id in block_ids:
            if not self.free:
                return HostPoolReservation.NO_CAPACITY
            self.pages[block_id] = (generation, self.free.pop())
        if self.retry_next:
            self.retry_next = False
            return HostPoolReservation.RETRY
        return HostPoolReservation.MAPPED

    def abort_reservation(self, generation, *, may_be_live, deadline):
        self.aborts.append((generation, may_be_live))
        if not may_be_live:
            self.release_blocks(tuple((i, generation) for i in self.pages))

    def release_blocks(self, block_bindings):
        if self.deferred_releases is not None:
            self.deferred_releases.extend(block_bindings)
            return
        for i, generation in block_bindings:
            if i in self.pages and self.pages[i][0] == generation:
                self.free.add(self.pages.pop(i)[1])

    def close(self):
        self.closed = True


class PartialProvider(FakeProvider):
    def reserve_blocks(self, block_ids, generation, deadline):
        # Grant non-contiguous IDs when the batch exceeds available capacity.
        order = block_ids[::2] + block_ids[1::2]
        result = super().reserve_blocks(order, generation, deadline)
        if result is HostPoolReservation.NO_CAPACITY:
            ids = tuple(i for i in order if i in self.pages)
            if ids:
                return PartialReservation(ids)
        return result


def engine(provider, *, caching=False, device=128, host=17):
    init_none_hash(sha256)
    config = make_hisparse_kv_cache_config(device, host, num_device_groups=2)
    manager = KVCacheManager(
        config,
        max_model_len=256,
        scheduler_block_size=B,
        hash_block_size=B,
        enable_caching=caching,
    )
    get_hisparse_coordinator(manager, provider=provider)
    return manager


def request(name, pages):
    return make_request(name, list(range(pages * B)), B, sha256)


@pytest.mark.parametrize("probe_blocks", [1, 3])
def test_host_reservation_ignores_extra_lookahead_probe(monkeypatch, probe_blocks):
    provider = FakeProvider({1, 2, 3})
    m = engine(provider)
    estimate = m.coordinator.get_num_blocks_to_allocate

    def probe_lookahead(**kwargs):
        required = estimate(**kwargs)
        kwargs["num_tokens"] = probe_blocks * B
        estimate(**kwargs)
        return required

    monkeypatch.setattr(m.coordinator, "get_num_blocks_to_allocate", probe_lookahead)
    assert m.allocate_slots(request("a", 3), B, num_lookahead_tokens=B)
    assert len(provider.pages) == 2


def test_device_failure_and_partial_reservation_leave_all_groups_intact():
    provider = FakeProvider({1, 2})
    m = engine(provider, device=10)
    r = request("grow", 4)
    assert m.allocate_slots(r, 4 * B) is None
    assert not provider.attempts
    assert m.allocate_slots(r, B)
    r.num_computed_tokens = B
    ids = m.get_block_ids(r.request_id)
    free = m.get_num_free_blocks()
    pages = provider.pages.copy()
    assert m.allocate_slots(r, 2 * B) is None
    assert provider.aborts == [(provider.generations[1], False)]
    assert m.get_block_ids(r.request_id) == ids
    assert m.get_num_free_blocks() == free and provider.pages == pages
    assert m.allocate_slots(request("too-large", 4), 4 * B) is None
    assert len(provider.attempts) == 2
    provider.free.add(3)
    assert m.allocate_slots(r, 2 * B)


def test_host_refusal_defers_device_reclaim_until_retry():
    p = FakeProvider(set(range(6)))
    m = engine(p, device=25)
    r = request("transition", 8)
    assert _allocate_scheduled(m, r, 6 * B)
    r.num_computed_tokens = 6 * B
    _publish_hisparse_pages(m)
    co = get_hisparse_coordinator(m)
    for hot in co.hot_managers:
        hot.request_hot_buffer(r.request_id)

    # Six free blocks cover the next chunk, but not its hot buffers as well.
    assert m.get_num_free_blocks() == 6
    assert m.allocate_slots(r, 2 * B) is None
    assert m.get_num_free_blocks() == 6
    assert not any(hot.has_hot_buffer(r.request_id) for hot in co.hot_managers)

    p.free.update({6, 7})
    assert m.allocate_slots(r, 2 * B)
    assert all(hot.has_hot_buffer(r.request_id) for hot in co.hot_managers)


@pytest.mark.parametrize("failure", ["late", "timeout", "error"])
def test_failed_reservation_rolls_back_before_retry(failure, monkeypatch):
    class Interrupted(FakeProvider):
        def reserve_blocks(self, block_ids, generation, deadline):
            result = super().reserve_blocks(block_ids, generation, deadline)
            if len(self.attempts) > 1:
                return result
            if failure == "error":
                raise RuntimeError("lost reply")
            if failure == "timeout":
                raise TimeoutError
            monkeypatch.setattr(host_pool_provider, "monotonic", lambda: deadline + 1)
            return result

    p = Interrupted({1, 2})
    m = engine(p)
    r = request("retry", 1)
    if failure == "error":
        with pytest.raises(RuntimeError, match="lost reply"):
            m.allocate_slots(r, B, num_lookahead_tokens=1)
    else:
        assert m.allocate_slots(r, B, num_lookahead_tokens=1) is None
        # No more grants until the scheduler finishes this step.
        assert m.allocate_slots(r, B, num_lookahead_tokens=1) is None
        assert len(p.attempts) == 1
        get_hisparse_coordinator(m).advance_scheduled(())
    assert p.free == {1, 2} and not p.pages
    assert p.aborts == [(p.generations[0], False)]
    assert m.allocate_slots(r, B, num_lookahead_tokens=1)
    assert p.generations[1] > p.generations[0] and len(p.pages) == 2


@pytest.mark.parametrize("next_pages", [2, 3], ids=["partial", "exhausted"])
def test_full_prompt_reservation_covers_chunk_growth_and_cancellation(next_pages):
    provider = FakeProvider(set(range(4)))
    m = engine(provider, host=5)
    r = request("chunk", 4)
    assert m.allocate_slots(r, B, full_sequence_must_fit=True)
    assert not provider.free
    assert len(m.get_block_ids(r.request_id)[0]) == 1
    r.num_computed_tokens = B
    assert m.allocate_slots(r, next_pages * B)
    assert len(m.get_block_ids(r.request_id)[0]) == 1 + next_pages
    assert len(provider.attempts) == 1
    r.status = RequestStatus.FINISHED_ABORTED
    m.free(r)
    assert len(provider.free) == 4


@pytest.mark.parametrize("prompt, pages", [(3 * B, 4), (16 * B - 1, 16)])
def test_import_reserves_headroom_up_to_model_limit(prompt, pages):
    p = FakeProvider(set(range(pages - 1)))
    m = engine(p, host=18)
    r = make_request("import", list(range(prompt)), B, sha256)

    def admit():
        return m.allocate_slots(
            r,
            0,
            num_external_computed_tokens=B,
            delay_cache_blocks=True,
            full_sequence_must_fit=True,
            num_decode_step_tokens=3,
        )

    assert admit() is None
    assert not p.pages and len(p.attempts[0]) == pages
    p.free.add(pages)
    assert admit() and not p.free
    get_hisparse_coordinator(m).finish_host_import(
        r.request_id, failed=True, restore=False
    )
    # Only the received block stays attached until request teardown.
    assert len(p.pages) == 1 and len(p.free) == pages - 1
    m.free(r)
    assert len(p.free) == pages


def test_two_sessions_rebalance_only_after_write_completion():
    shared = set(range(12))
    p, d = FakeProvider(shared), FakeProvider(shared)
    prefill, decode = engine(p), engine(d)
    fixed_p, fixed_d = request("p", 3), request("d", 3)
    give, take = request("give", 6), request("take", 6)
    assert prefill.allocate_slots(fixed_p, 3 * B)
    assert _allocate_scheduled(prefill, give, 6 * B)
    assert decode.allocate_slots(fixed_d, 3 * B)
    assert (len(p.pages), len(d.pages)) == (9, 3)
    prefill.free(give)
    assert decode.allocate_slots(take, 6 * B) is None
    _publish_hisparse_pages(prefill)
    assert decode.allocate_slots(take, 6 * B)
    assert (len(p.pages), len(d.pages)) == (3, 9)
    assert {slot for _, slot in (*p.pages.values(), *d.pages.values())} == set(
        range(12)
    )
    prefill.free(fixed_p)
    decode.free(fixed_d)
    decode.free(take)
    assert shared == set(range(12))


def test_decode_import_uses_capacity_released_by_prefill():
    shared = {1, 2}
    prefill = engine(FakeProvider(shared))
    provider = FakeProvider(shared)
    decode = engine(provider)
    src, dst = request("src", 1), request("dst", 4)
    assert _allocate_scheduled(prefill, src, B)
    prefill.free(src)

    def admit():
        return decode.allocate_slots(
            dst,
            0,
            num_external_computed_tokens=B,
            delay_cache_blocks=True,
            num_decode_step_tokens=1,
        )

    # Freeing the request cannot fund decode until the prefill write completes.
    assert admit() is None
    _publish_hisparse_pages(prefill)
    assert admit()
    # Reserve the imported block and the first decode step, not the full prompt.
    assert len(provider.pages) == 2 and len(decode.get_block_ids("dst")[0]) == 1
    get_hisparse_coordinator(decode).finish_host_import(
        dst.request_id, failed=False, restore=False
    )
    dst.num_computed_tokens = B
    assert decode.allocate_slots(dst, 1)
    assert len(provider.attempts) == 2


def test_free_forwards_foreign_block_without_retiring_host_mapping():
    provider = FakeProvider({1})
    manager = engine(provider, host=2)
    pool = get_hisparse_coordinator(manager).provider_block_pool
    (device_block,) = manager.block_pool.get_new_blocks(1)
    req = request("host", 1)
    assert manager.allocate_slots(req, B)
    assert device_block.block_id in provider.pages

    pool.free_blocks([device_block])
    assert device_block.ref_cnt == 0
    assert device_block.block_id in provider.pages
    manager.free(req)
    assert not provider.pages


def test_failed_release_handoff_stops_admission():
    class UnavailableProvider(FakeProvider):
        def release_blocks(self, block_bindings):
            raise RuntimeError("release queue full")

    provider = UnavailableProvider({1})
    manager = engine(provider, host=2)
    first = request("first", 1)
    assert manager.allocate_slots(first, B)
    with pytest.raises(RuntimeError, match="release queue full"):
        manager.free(first)
    with pytest.raises(RuntimeError, match="requires recovery"):
        manager.allocate_slots(request("next", 1), B)
    assert len(provider.attempts) == 1


def test_abort_timeout_stops_admission_without_reissuing_the_grant():
    class UncertainProvider(FakeProvider):
        def abort_reservation(self, generation, *, may_be_live, deadline):
            self.aborts.append((generation, may_be_live))
            raise TimeoutError

    p = UncertainProvider({1})
    m = engine(p)
    r = request("unknown", 2)
    with pytest.raises(TimeoutError):
        m.allocate_slots(r, 2 * B)
    with pytest.raises(RuntimeError, match="requires recovery"):
        m.allocate_slots(r, B)
    assert p.aborts == [(p.generations[0], False)] and len(p.attempts) == 1


@pytest.mark.parametrize("importing", [False, True])
def test_failed_logical_commit_aborts_only_the_new_mapping(importing):
    p = FakeProvider(set(range(3)))
    m = engine(p, device=16)
    r = request("old", 2)
    assert m.allocate_slots(r, B)
    r.num_computed_tokens = B
    old = p.pages.copy()

    def fail_reuse(block):
        raise RuntimeError("owner lost")

    gpu = m.block_pool
    gpu.unpin_blocks(gpu.get_new_blocks(gpu.get_num_free_blocks()), fail_reuse)
    with pytest.raises(RuntimeError, match="owner lost"):
        if importing:
            m.allocate_slots(
                request("import", 1),
                0,
                num_external_computed_tokens=B,
                delay_cache_blocks=True,
            )
        else:
            m.allocate_slots(r, B)
    assert p.aborts == [(p.generations[1], True)] and old.items() <= p.pages.items()
    with pytest.raises(RuntimeError, match="requires recovery"):
        m.allocate_slots(r, B)


@pytest.mark.parametrize("provider", [FakeProvider, PartialProvider])
def test_prefix_survives_refusal_and_returns_capacity_only_on_eviction(provider):
    shared = set(range(4))
    p = provider(shared)
    m = engine(p, caching=True)
    first, second = request("first", 3), request("second", 6)
    assert _allocate_scheduled(m, first, 3 * B)
    _publish_hisparse_pages(m)
    m.free(first)
    hits, tokens, _ = m.get_computed_blocks(second)
    assert tokens == 3 * B
    before = p.pages.copy()
    assert m.allocate_slots(second, 3 * B, tokens, hits) is None
    assert p.pages == before and m.get_computed_blocks(second)[1] == tokens
    assert all(
        b.ref_cnt == 0 and b.block_id not in p.attempts[-1] for b in hits.blocks[0]
    )

    assert len(shared) == 1
    pool = get_hisparse_coordinator(m).provider_block_pool
    pool.evict_blocks({b.block_id for b in hits.blocks[0][1:]})
    assert len(shared) == 3
    assert m.get_computed_blocks(second)[1] == B
    assert m.reset_prefix_cache()
    assert not p.pages


@pytest.mark.parametrize(
    "provider, cached, attempts",
    [(PartialProvider, 3, [3]), (FakeProvider, 1, [3, 2])],
)
def test_reservation_reuses_only_missing_pages(provider, cached, attempts):
    p = provider(set(range(cached + 2)))
    m = engine(p, caching=True)
    seed = request("cached", cached)
    assert _allocate_scheduled(m, seed, cached * B)
    _publish_hisparse_pages(m)
    m.free(seed)

    other = make_request("different", [789] * (3 * B), B, sha256)
    assert m.allocate_slots(other, 3 * B)
    assert [len(ids) for ids in p.attempts[1:]] == attempts
    assert not p.free
    assert set(m.get_block_ids("different")[0]) <= p.pages.keys()
    assert m.get_computed_blocks(request("check", cached + 1))[1] == (cached - 1) * B


@pytest.mark.parametrize(
    "invalid",
    [
        *(PartialReservation(ids) for ids in [(), (1, 1), (99,), (True,), (1, 2, 3)]),
        *(BusyBlocks(ids) for ids in [(), (1, 1), (99,), (True,)]),
    ],
)
def test_invalid_reservation_aborts_before_commit(invalid):
    class InvalidProvider(FakeProvider):
        def reserve_blocks(self, block_ids, generation, deadline):
            super().reserve_blocks(block_ids, generation, deadline)
            return invalid

    provider = InvalidProvider({1, 2, 3})
    manager = engine(provider)
    with pytest.raises(ValueError, match="Invalid partial or busy"):
        manager.allocate_slots(request("bad", 3), 3 * B)
    assert not provider.pages and not any(manager.get_block_ids("bad"))
    assert provider.aborts == [(provider.generations[0], False)]


class WorkerProvider:
    def __init__(self):
        self.region = torch.empty(4096, dtype=torch.int8)
        self.closed = False

    def bind(self, size):
        if isinstance(self.region, host_pool_provider.HostKVBinding):
            return self.region
        return self.region[:size]

    def close(self):
        self.closed = True


class ProviderBackend(HiSparseBackend):
    def create_host_pool_provider(
        self, name, vllm_config, kv_cache_config, *, is_worker
    ):
        if name != "test":
            return super().create_host_pool_provider(
                name, vllm_config, kv_cache_config, is_worker=is_worker
            )
        return WorkerProvider() if is_worker else FakeProvider(set())


@pytest.fixture
def provider_transfer(monkeypatch):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: f"{__name__}.ProviderBackend",
    )
    return KVTransferConfig(
        kv_connector="HiSparseConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "host_pool_provider": {"provider": "test", "logical_capacity_gib": 1}
        },
    )


@pytest.fixture
def worker_config(provider_transfer):
    return create_test_vllm_config(
        model_config_kwargs={"hf_overrides": {"index_topk": 128}},
        kv_transfer_config=provider_transfer,
    )


@pytest.fixture
def worker_pool(worker_config):
    cache = make_hisparse_kv_cache_config(32, 16)
    pool = get_hisparse_host_pool(worker_config, cache)
    try:
        yield cache, pool
    finally:
        drop_hisparse_host_pool(worker_config)


def test_worker_uses_provider_region(worker_pool):
    _, pool = worker_pool
    backing = pool.allocate(1024)
    assert backing.data_ptr() == pool.provider.region.data_ptr()
    assert pool.allocate(1024) is pool.registered is backing
    assert not pool.pinned and not pool.provider.closed


def test_address_binding_does_not_register_a_host_tensor(worker_pool):
    class AddressBinding(host_pool_provider.HostKVBinding):
        def resolve_rows(self, layer_name, rows, counts):
            assert layer_name == "layer"
            return np.array([0, (1 << 63) + 32, 4096], dtype=np.uint64)[rows]

    _, pool = worker_pool
    binding = AddressBinding()
    pool.provider.region = binding
    assert pool.allocate(1024) is binding
    assert pool.backing is pool.registered is None
    assert pool.allocate(1024) is binding
    with pytest.raises(ValueError, match="size changed"):
        pool.allocate(2048)

    rows = np.array([2, 1])
    addresses = binding.row_addresses("layer", rows, 1, 2)
    assert addresses.dtype == np.int64
    assert addresses.view(np.uint64).tolist() == [4096, (1 << 63) + 32]
    with pytest.raises(ValueError, match="Invalid HiSparse host addresses"):
        binding.row_addresses("layer", np.array([0]), 1, 2)
    with pytest.raises(RuntimeError, match="block boundary"):
        binding.row_addresses("layer", rows, np.array([1, 2]), 2)


def test_failed_registration_closes_only_its_own_provider(worker_config, worker_pool):
    cache, pool = worker_pool
    specs = cache.kv_cache_groups[-1].kv_cache_specs
    specs["source" + HISPARSE_HOT_SUFFIX] = specs.pop("hot")
    connector = HiSparseConnector(worker_config, KVConnectorRole.WORKER, cache)
    pool.allocate(1024)
    with pytest.raises(KeyError, match="source"):
        connector.register_kv_caches({})
    assert pool.provider.closed
    replacement = get_hisparse_host_pool(worker_config, cache)
    assert replacement is not pool
    connector.shutdown()
    assert get_hisparse_host_pool(worker_config, cache) is replacement


def test_provider_shutdown_waits_for_device(worker_config, worker_pool, monkeypatch):
    cache, pool = worker_pool
    connector = HiSparseConnector(worker_config, KVConnectorRole.WORKER, cache)
    pool.allocate(1024)
    waits = []

    def synchronize():
        assert not pool.provider.closed
        waits.append(True)
        if len(waits) == 1:
            raise RuntimeError("sync")

    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda: torch.device("cpu")
    )
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)
    with pytest.raises(RuntimeError, match="sync"):
        connector.shutdown()
    assert not pool.provider.closed
    with pytest.raises(RuntimeError, match="closing"):
        get_hisparse_host_pool(worker_config, cache)
    connector.shutdown()
    assert len(waits) == 2 and pool.provider.closed


def test_invalid_worker_view_does_not_fall_back(worker_pool):
    _, pool = worker_pool
    with pytest.raises(ValueError, match="Invalid HiSparse host pool provider tensor"):
        pool.allocate(8192)
    assert pool.backing is None and pool.provider.closed


def test_unknown_provider_does_not_fall_back(worker_config):
    options = worker_config.kv_transfer_config.kv_connector_extra_config
    options["host_pool_provider"]["provider"] = "unknown"
    with pytest.raises(ValueError, match="host pool provider 'unknown'"):
        get_hisparse_host_pool(worker_config, make_hisparse_kv_cache_config(32, 16))


@pytest.fixture
def make_scheduler(provider_transfer, request):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.structured_output import StructuredOutputManager

    init_none_hash(sha256)

    def build(*, host=17, caching=False, role="kv_both", max_num_seqs=2):
        provider_transfer.kv_role = role
        config = create_test_vllm_config(
            model_config_kwargs={
                "max_model_len": 256,
                "hf_overrides": {"index_topk": 128},
            },
            kv_transfer_config=provider_transfer,
            scheduler_config=SchedulerConfig(
                max_model_len=256,
                is_encoder_decoder=False,
                max_num_seqs=max_num_seqs,
                async_scheduling=False,
            ),
            cache_config=CacheConfig(enable_prefix_caching=caching),
        )
        config.cache_config.num_gpu_blocks = 64
        scheduler = Scheduler(
            vllm_config=config,
            kv_cache_config=make_hisparse_kv_cache_config(64, host),
            block_size=B,
            collect_stats=True,
            structured_output_manager=StructuredOutputManager(config),
        )
        request.addfinalizer(scheduler.shutdown)
        pool = get_hisparse_coordinator(scheduler.kv_cache_manager).provider_block_pool
        return scheduler, pool.provider if pool is not None else None

    return build


@pytest.mark.parametrize("external", [False, True])
def test_single_batch_multi_connector_defers_only_external_pool(
    provider_transfer, make_scheduler, external
):
    options = provider_transfer.kv_connector_extra_config
    provider_transfer.kv_connector = "MultiConnector"
    child = {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": options if external else {"host_pool_gib": 1},
    }
    provider_transfer.kv_connector_extra_config = {"connectors": [child]}
    scheduler, _ = make_scheduler(role="kv_producer")
    assert scheduler.connector.requires_deferred_block_free is external
    assert scheduler.defer_block_free is external
    assert scheduler.defer_async_loads is external


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer", "kv_both"])
def test_abort_before_step_output_holds_tail(make_scheduler, role):
    scheduler, provider = make_scheduler(role=role)
    assert scheduler.connector.has_unordered_loads
    provider.free.add(1)
    scheduler.add_request(make_request("tail", [42], B, sha256))
    out = scheduler.schedule()
    assert not out.kv_connector_metadata.command.page_transfers
    scheduler.finish_requests(["tail"], RequestStatus.FINISHED_ABORTED)
    assert not provider.free
    _finish_hisparse_step(scheduler, out, {"tail": [7]})
    assert provider.free == {1}


def test_reset_preempted_request_releases_mapping(make_scheduler):
    scheduler, provider = make_scheduler(caching=True)
    provider.free.add(1)
    scheduler.add_request(make_request("one", [42], B, sha256))
    _finish_hisparse_step(scheduler, scheduler.schedule(), {"one": [7]})
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert not scheduler.running
    assert provider.free == {1}


def _step(scheduler):
    output = scheduler.schedule()
    scheduled = output.num_scheduled_tokens
    _finish_hisparse_step(scheduler, output, {rid: [7] for rid in scheduled})
    return scheduled


def test_decode_reuses_idle_prefix_before_preemption(make_scheduler):
    scheduler, provider = make_scheduler(host=9, caching=True)
    provider.free.update(range(4))
    seed = make_request(
        "seed", [42] * (3 * B), B, sha256, sampling_params=SamplingParams(max_tokens=1)
    )
    scheduler.add_request(seed)
    assert _step(scheduler) == {"seed": 3 * B}

    growing = request("growing", 1)
    scheduler.add_request(growing)
    assert _step(scheduler) == {"growing": B}
    assert not provider.free
    assert _step(scheduler) == {"growing": 1}
    assert growing.num_preemptions == 0
    assert len(provider.attempts) == 3


@pytest.mark.parametrize("released", [0, 1, 2], ids=["pending", "partial", "lost-ack"])
def test_delayed_cleanup_does_not_strand_logical_slots(
    make_scheduler, monkeypatch, released
):
    scheduler, provider = make_scheduler(host=18)  # 17 usable IDs plus the null block.
    provider.free.update(range(17))
    pool = get_hisparse_coordinator(scheduler.kv_cache_manager).provider_block_pool
    retired = []
    with monkeypatch.context() as patch:
        patch.setattr(provider, "release_blocks", retired.extend)
        scheduler.add_request(
            make_request(
                "seed",
                list(range(B + 1)),
                B,
                sha256,
                sampling_params=SamplingParams(max_tokens=1),
            )
        )
        assert _step(scheduler) == {"seed": B + 1}

    assert len(retired) == 2 and pool.get_num_free_blocks() == 17
    assert not scheduler.connector.has_pending_push_work()
    provider.release_blocks(retired[:released])
    scheduler.add_request(make_request("large", list(range(15 * B + 1)), B, sha256))
    scheduler.add_request(request("small", 1))
    if released < 2:
        assert not _step(scheduler)
        provider.release_blocks(retired)

    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {"large": 15 * B + 1, "small": B}
    pages = provider.pages.copy()
    assert len(pages) == 17
    # A late retry must not release the new generation of either ID.
    provider.release_blocks(retired)
    assert provider.pages == pages
    _finish_hisparse_step(scheduler, out, {"large": [7], "small": [8]})


@pytest.mark.parametrize("host", [17, 2], ids=["physical", "logical"])
def test_host_shortage_stops_waiting_queue_in_order(make_scheduler, host):
    scheduler, provider = make_scheduler(host=host)
    provider.free.add(1)
    small = request("small", 1)
    for r in (request("large", 3), request("medium", 2), small):
        scheduler.add_request(r)
    assert not _step(scheduler)
    assert [r.request_id for r in scheduler.waiting] == ["large", "medium", "small"]
    assert not provider.pages
    assert not scheduler.kv_cache_manager.get_block_ids("large")[0]

    if host == 2:
        assert not provider.attempts
        scheduler.finish_requests(["large", "medium"], RequestStatus.FINISHED_ABORTED)
        assert _step(scheduler) == {"small": B}
        assert not _step(scheduler)
        assert small.num_preemptions == 1
    else:
        provider.free.update({2, 3, 4, 5})
        assert _step(scheduler) == {"large": 3 * B, "medium": 2 * B}
        assert [r.request_id for r in scheduler.waiting] == ["small"]


def test_busy_slot_does_not_stall_running_peer(make_scheduler):
    scheduler, provider = make_scheduler(host=18, max_num_seqs=3)
    provider.free.update(range(17))
    retired = provider.deferred_releases = []
    for rid, length, outputs in (("grow", B, 2), ("peer", 1, 4), ("seed", 1, 1)):
        scheduler.add_request(
            make_request(
                rid,
                [1] * length,
                B,
                sha256,
                sampling_params=SamplingParams(max_tokens=outputs),
            )
        )
    assert _step(scheduler) == {"grow": B, "peer": 1, "seed": 1}
    provider.deferred_releases = None
    assert len(retired) == 1 and len(provider.free) == 14
    assert not _step(scheduler)
    assert _step(scheduler) == {"grow": 1, "peer": 1}
    for _ in range(2):
        assert _step(scheduler) == {"peer": 1}
    assert len(provider.aborts) == 1 and not scheduler.running
    provider.release_blocks(retired)
    assert len(provider.free) == 17


def test_busy_batch_keeps_usable_slots(make_scheduler):
    scheduler, provider = make_scheduler(host=5)
    provider.free.update(range(4))
    provider.reserve_blocks((1, 3), 0, float("inf"))
    scheduler.add_request(request("pair", 2))
    assert not _step(scheduler)
    assert not _step(scheduler)
    assert _step(scheduler) == {"pair": 2 * B}
    assert provider.attempts[1:] == [(1, 2), (2, 3), (2, 4)]


@pytest.mark.parametrize("host", [3, 4])
def test_busy_slot_reuses_idle_prefix_only_when_needed(host):
    p = FakeProvider(set(range(3)))
    m = engine(p, host=host, caching=True)
    seed = request("seed", 1)
    assert _allocate_scheduled(m, seed, B)
    _publish_hisparse_pages(m)
    m.free(seed)
    p.reserve_blocks((2,), 0, float("inf"))
    other = make_request("different", [789] * B, B, sha256)
    assert m.allocate_slots(other, B) is None
    get_hisparse_coordinator(m).advance_scheduled(())
    assert m.allocate_slots(other, B)
    assert m.get_computed_blocks(request("check", 2))[1] == (B if host == 4 else 0)


def test_retry_defers_preemption_and_new_admissions_for_one_step(make_scheduler):
    scheduler, provider = make_scheduler()
    provider.free.update({1, 2})
    growing = request("growing", 1)
    scheduler.add_request(growing)
    assert _step(scheduler) == {"growing": B}

    scheduler.add_request(request("waiting", 1))
    provider.retry_next = True
    assert not _step(scheduler)
    assert len(provider.attempts) == 2 and len(provider.free) == 1
    assert growing.status == RequestStatus.RUNNING and growing.num_preemptions == 0
    assert _step(scheduler) == {"growing": 1}


def test_preemption_releases_capacity_for_peer_growth(make_scheduler):
    scheduler, provider = make_scheduler()
    peer, other = make_scheduler()
    provider.free = other.free = {1, 2}

    def start(engine, name):
        r = make_request(
            name,
            list(range(B)),
            B,
            sha256,
            sampling_params=SamplingParams(max_tokens=2),
        )
        engine.add_request(r)
        assert _step(engine) == {name: B}
        return r

    growing = start(scheduler, "growing")
    other_req = start(peer, "peer")
    assert not provider.free
    assert not _step(scheduler)
    assert growing.num_preemptions == 1 and len(provider.free) == 1
    assert _step(peer) == {"peer": 1}
    assert other_req.is_finished() and other_req.num_preemptions == 0
    assert _step(scheduler) == {"growing": B + 1}
    assert growing.is_finished()
    assert provider.free == {1, 2}
