# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-worker integration with addressable read grants and real CPU rows."""

import hashlib
import time
from dataclasses import replace

import numpy as np
import pytest

from tests.config_utils import create_test_vllm_config
from tests.v1.core.test_hisparse_host_pool_provider import FakeProvider, ProviderBackend
from tests.v1.core.test_prefix_caching import (
    _allocate_scheduled,
    _publish_hisparse_pages,
    make_hisparse_kv_cache_config,
)
from vllm.config import CacheConfig, KVTransferConfig, SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVDelivery
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
    MultiKVConnectorWorkerMetadata,
)
from vllm.platforms import current_platform
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.host_pool_provider import (
    HostKVBinding,
    HostPageRef,
    HostPageSource,
    HostPoolReservation,
    HostViewProvider,
)
from vllm.v1.outputs import LogprobsLists
from vllm.v1.request import RequestStatus

from .test_hisparse_per_group_import import _drain_hisparse_transfers
from .test_per_group_prefix_coverage import _make_req, _PerGroupTestConnector
from .utils import create_model_runner_output, create_scheduler

pytestmark = pytest.mark.cpu_test

B = 128


class ArrayPool(FakeProvider, HostViewProvider, HostKVBinding):
    """Versioned, non-contiguous two-layer pages and a bounded private arena."""

    def __init__(self, capacity=16):
        super().__init__(set(range(capacity)))
        self.storage = np.full((capacity, 2, B), -1, dtype=np.int32)
        self.objects = {}
        self.denied = set()
        self.released = []

    def reserve_blocks_with_views(self, block_ids, generation, deadline, *, candidates):
        views = {
            i: ref
            for i, ref in candidates.items()
            if ref in self.objects and ref not in self.denied
        }
        for i, ref in views.items():
            self.pages[i] = (generation, ref)
        writable = tuple(i for i in block_ids if i not in views)
        result = self.reserve_blocks(writable, generation, deadline)
        return views if result is HostPoolReservation.MAPPED else result

    def release_blocks(self, block_bindings):
        for i, gen in block_bindings:
            if i in self.pages and self.pages[i][0] == gen:
                slot = self.pages.pop(i)[1]
                self.released.append((i, gen))
                if isinstance(slot, int):
                    self.free.add(slot)

    def page(self, i):
        _, slot = self.pages[i]
        if isinstance(slot, HostPageRef):
            return self.objects[slot]
        return self.storage[slot]

    def validate_write(self, block_ids):
        if any(isinstance(self.pages[i][1], HostPageRef) for i in block_ids):
            raise PermissionError("read-only host page")

    def resolve_rows(self, layer_name, rows, counts):
        layer = int(layer_name)
        return np.array(
            [self.page(row // B)[layer].ctypes.data + int(row % B) * 4 for row in rows],
            dtype=np.int64,
        )

    def gather(self, block_ids, positions):
        """Top-k uses logical rows even for aliased, non-consecutive objects."""
        rows = np.array([block_ids[t // B] * B + t % B for t in positions])
        values = []
        for layer in range(2):
            addresses = self.row_addresses(str(layer), rows, 1, B)
            values.append(
                [
                    self.page(row // B)[
                        layer, (int(ptr) - self.page(row // B)[layer].ctypes.data) // 4
                    ]
                    for row, ptr in zip(rows, addresses, strict=True)
                ]
            )
        return np.array(values)


class _ArrayBackend(ProviderBackend):
    def create_host_pool_provider(
        self, name, vllm_config, kv_cache_config, *, is_worker
    ):
        assert name == "array" and not is_worker
        return ArrayPool()


class _ArrayLoader(_PerGroupTestConnector, HostPageSource):
    def bind_kv_cache_manager(self, kv_cache_manager):
        self._manager = kv_cache_manager
        self.refs = {}
        self.copy_ranges = {}
        self.coverage = {}
        self.indexer_ranges = {}
        self.offers = []
        self.policy = None
        self.limit = None

    @property
    def coord(self):
        # The HiSparse child installs its provider when it binds, in either order.
        return get_hisparse_coordinator(self._manager)

    def get_num_new_matched_tokens_per_group(
        self, request, num_computed_tokens, local_computed_tokens_by_group
    ):
        rid = request.request_id
        if rid in self.coverage:
            ends = []
            for local, ranges in zip(
                local_computed_tokens_by_group[:2], self.coverage[rid], strict=True
            ):
                end = local
                for start, stop in sorted(ranges):
                    if start > end:
                        break
                    end = max(end, stop)
                ends.append(end)
            self.targets[rid] = (min(request.num_tokens, *ends), True)
        return super().get_num_new_matched_tokens_per_group(
            request, num_computed_tokens, local_computed_tokens_by_group
        )

    def get_host_page_refs(self, request, start_page, end_page):
        self.offers.append((request.request_id, start_page, end_page))
        return {p: self.refs[p] for p in range(start_page, end_page) if p in self.refs}

    def get_kv_load_failure_policy(self, request, end_token):
        return self.policy

    def get_max_recompute_tokens(self, request):
        return self.limit

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens:
            rid = request.request_id
            local, starts = next(
                (n, g) for r, n, g in reversed(self.per_group_calls) if r == rid
            )
            end = local + num_external_tokens
            self.copy_ranges[rid] = self.coord.get_host_copy_ranges(
                rid, min(starts[0], end), end
            )
            self.indexer_ranges[rid] = (min(starts[1], end), end)


def make_engine(monkeypatch, *, caching=True, async_scheduling=False, host_blocks=65):
    init_none_hash(sha256)
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: f"{__name__}._ArrayBackend",
    )
    children = [
        {
            "kv_connector": "HiSparseConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "host_pool_provider": {"provider": "array", "logical_capacity_gib": 1}
            },
        },
        {
            "kv_connector": "_ArrayLoader",
            "kv_connector_module_path": __name__,
            "kv_role": "kv_both",
        },
    ]
    config = create_test_vllm_config(
        model_config_kwargs={
            "max_model_len": 2048,
            "hf_overrides": {"index_topk": 128},
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"connectors": children},
        ),
        scheduler_config=SchedulerConfig(
            max_model_len=2048,
            max_num_batched_tokens=2048,
            is_encoder_decoder=False,
            max_num_seqs=4,
            async_scheduling=async_scheduling,
        ),
        cache_config=CacheConfig(block_size=B, enable_prefix_caching=caching),
    )
    scheduler = create_scheduler(
        config,
        num_blocks=128,
        kv_cache_config=make_hisparse_kv_cache_config(128, host_blocks, block_size=B),
        hash_block_size=B,
        scheduler_block_size=B,
    )
    assert isinstance(scheduler.connector, MultiConnector)
    loader = scheduler.connector.sub_connectors[1]
    assert isinstance(loader, _ArrayLoader)
    block_pool = loader.coord.provider_block_pool
    assert block_pool is not None
    return scheduler, loader, block_pool.provider


def install_pages(loader, pool, rows):
    for page in range(rows.shape[1] // B):
        view = rows[:, page * B : (page + 1) * B]
        ref = HostPageRef(
            f"main-{page}".encode(), hashlib.sha256(view.tobytes()).digest()
        )
        loader.refs[page] = ref
        view.setflags(write=False)
        pool.objects[ref] = view


def copy_rows(pool, ids, ranges, rows):
    for start, end in ranges:
        while start < end:
            page, offset = divmod(start, B)
            bid = ids[page]
            n = min(end - start, B - offset)
            pool.row_addresses("0", np.array([bid * B + offset]), n, B, writing=True)
            pool.page(bid)[:, offset : offset + n] = rows[:, start : start + n]
            start += n


def retire(scheduler, coord):
    _drain_hisparse_transfers(coord)
    assert scheduler.kv_cache_manager.reset_prefix_cache()
    scheduler.shutdown()


@pytest.mark.parametrize("target,async_load", [(896, True), (896, False), (999, True)])
def test_mixed_views_copy_and_replay(monkeypatch, target, async_load):
    scheduler, loader, pool = make_engine(monkeypatch)
    coord = loader.coord
    manager = scheduler.kv_cache_manager
    rows = np.arange(2048, dtype=np.int32).reshape(2, 1024)
    install_pages(loader, pool, rows)
    pool.denied.add(loader.refs[2])  # Remote-only page between local runs.
    req = _make_req("mixed", list(range(1000)), B)
    loader.targets["mixed"] = (target, async_load)
    scheduler.add_request(req)
    step = scheduler.schedule()
    assert loader.offers == [("mixed", 0, 7)]
    ids = manager.get_block_ids("mixed")[0]
    expected = ((256, 384),) + (((896, target),) if target > 896 else ())
    assert loader.copy_ranges["mixed"] == expected
    copy_rows(pool, ids, expected, rows)
    assert np.shares_memory(pool.page(ids[0]), rows)
    assert not np.shares_memory(pool.page(ids[2]), rows)
    with pytest.raises(PermissionError):
        copy_rows(pool, ids, [(0, 1)], rows)
    topk = [447, 1, 312, 895, 256, 311, target - 1]
    np.testing.assert_array_equal(pool.gather(ids, topk), rows[:, topk])
    if async_load:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.update_from_output(
            step, create_model_runner_output([], finished_recving={"mixed"})
        )
        step = scheduler.schedule()
    assert step.num_scheduled_tokens["mixed"] == 1000 - target
    assert all(
        not coord.is_read_only(t.host_block.block_id)
        for t in coord.pending_transfers.values()
    )
    _, _, device, _ = manager.get_blocks("mixed").blocks
    assert all(device[i].is_null for i in (0, 1, 3, 4, 5, 6))
    assert not coord.is_read_only(manager.get_block_ids("mixed")[0][7])
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(step, create_model_runner_output([req], use_eos=True))
    retire(scheduler, coord)
    assert not pool.pages and len(pool.free) == 16


def test_view_retry_uses_the_recycled_import_order(monkeypatch):
    scheduler, loader, pool = make_engine(monkeypatch)
    manager = scheduler.kv_cache_manager
    pool.free = {0, 1}
    warm = _make_req("warm", list(range(1000, 1000 + B)), B)
    assert _allocate_scheduled(manager, warm, B)
    cached = manager.get_block_ids("warm")[0][0]
    _publish_hisparse_pages(manager)
    manager.free(warm)

    rows = np.arange(8 * B, dtype=np.int32).reshape(2, 4 * B)
    install_pages(loader, pool, rows)
    pool.denied.add(loader.refs[0])
    req = _make_req("reorder", list(range(3 * B + 2)), B)
    loader.targets["reorder"] = (3 * B + 1, True)
    scheduler.add_request(req)
    load = scheduler.schedule()
    ids = manager.get_block_ids("reorder")[0]
    # The smaller retry adds a low ID to the sorted import batch.
    assert len(pool.aborts) == 1
    assert len(ids) == 4 and ids[0] == cached
    assert pool.pages[ids[1]][1] == loader.refs[1]
    assert pool.pages[ids[2]][1] == loader.refs[2]
    ranges = loader.copy_ranges["reorder"]
    assert ranges == ((0, B), (3 * B, 3 * B + 1))
    copy_rows(pool, ids, ranges, rows)
    positions = [0, B, 2 * B, 3 * B]
    np.testing.assert_array_equal(pool.gather(ids, positions), rows[:, positions])
    scheduler.update_from_output(
        load, create_model_runner_output([], finished_recving={"reorder"})
    )
    run = scheduler.schedule()
    _drain_hisparse_transfers(loader.coord)
    scheduler.update_from_output(run, create_model_runner_output([req], use_eos=True))
    retire(scheduler, loader.coord)
    assert not pool.pages


def test_borrowed_prefix_lives_until_last_local_reader(monkeypatch):
    scheduler, src, pool = make_engine(monkeypatch)
    manager, coord = scheduler.kv_cache_manager, src.coord
    tokens = list(range(3 * B))
    rows = np.arange(6 * B, dtype=np.int32).reshape(2, 3 * B)
    install_pages(src, pool, rows)
    first = _make_req("first", tokens + [812], B, max_tokens=2)
    second = _make_req("second", tokens + [913], B)
    src.targets["first"] = (len(tokens), True)
    scheduler.add_request(first)
    load = scheduler.schedule()
    scheduler.update_from_output(
        load, create_model_runner_output([], finished_recving={"first"})
    )
    step = scheduler.schedule()
    ids = manager.get_block_ids("first")[0][:3]
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(step, create_model_runner_output([first], token_id=11))
    scheduler.add_request(second)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens["second"] == 1
    assert manager.get_block_ids("second")[0][:3] == ids
    assert src.offers == [("first", 0, 3)]
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(
        step, create_model_runner_output([first, second], token_id=12)
    )
    assert first.is_finished() and not second.is_finished()
    assert all(coord.is_read_only(i) for i in ids)
    np.testing.assert_array_equal(pool.gather(ids, tokens), rows)
    step = scheduler.schedule()
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(
        step, create_model_runner_output([second], use_eos=True)
    )
    assert all(i not in pool.pages for i in ids)
    retire(scheduler, coord)
    assert not pool.pages


def test_ten_page_request_only_reserves_four_private_pages(monkeypatch):
    scheduler, src, pool = make_engine(monkeypatch)
    pool.free = set(range(4))
    rows = np.arange(12 * B, dtype=np.int32).reshape(2, 6 * B)
    install_pages(src, pool, rows)
    req = _make_req("six", list(range(10 * B - 1)), B)
    src.targets["six"] = (6 * B, True)
    scheduler.add_request(req)
    load = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert len(pool.pages) == 10 and not pool.free
    assert src.copy_ranges["six"] == ()
    assert len(pool.attempts) == 1 and len(pool.attempts[0]) == 4
    scheduler.update_from_output(
        load, create_model_runner_output([], finished_recving={"six"})
    )
    run = scheduler.schedule()
    ids = scheduler.kv_cache_manager.get_block_ids("six")[0]
    assert len(ids) == 10 and len(pool.attempts) == 1
    np.testing.assert_array_equal(pool.gather(ids, range(6 * B)), rows)
    _drain_hisparse_transfers(src.coord)
    scheduler.update_from_output(run, create_model_runner_output([req], use_eos=True))
    retire(scheduler, src.coord)
    assert not pool.pages and pool.free == set(range(4))


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_terminal_delivery_drains_after_last_forward(monkeypatch, async_scheduling):
    scheduler, loader, pool = make_engine(
        monkeypatch, async_scheduling=async_scheduling
    )
    coord = loader.coord
    req = _make_req("p", list(range(1000)), B, max_tokens=1)
    req.sampling_params.logprobs = 0
    scheduler.add_request(req)
    step = scheduler.schedule()
    ids = scheduler.kv_cache_manager.get_block_ids("p")[0]
    counts = dict.fromkeys(coord.pending_transfers, 1)
    assert len(counts) == 7
    receipt = {}

    def poll():
        publication = coord.get_host_publication(
            req, published_tokens=0, completed_tokens=1000, include_private_tail=True
        )
        if publication.private_tail is None:
            return None
        assert publication.block_ids == tuple(ids[:7])
        assert publication.private_tail == (ids[7], 104)
        receipt["confirmed"] = 1000
        return True

    monkeypatch.setattr(
        loader, "get_kv_delivery", lambda r: KVDelivery(time.monotonic() + 60, poll)
    )
    monkeypatch.setattr(
        loader,
        "request_finished_all_groups",
        lambda r, blocks: (False, {"do_remote_prefill": True, **receipt}),
    )
    result = create_model_runner_output([req], token_id=71)
    result.logprobs = LogprobsLists(np.array([[71]]), np.array([[-0.7]]), np.array([1]))
    assert not any(
        x.outputs for x in scheduler.update_from_output(step, result).values()
    )
    assert scheduler.has_unfinished_requests() and scheduler.has_requests()
    assert scheduler.kv_cache_manager.get_block_ids("p")[0] == ids
    for enqueued, completed in ((counts, {}), ({}, counts)):
        step = scheduler.schedule()
        assert step.total_num_scheduled_tokens == 0
        assert step.has_pending_kv_transfers
        meta = MultiKVConnectorWorkerMetadata(
            (HiSparseConnectorWorkerMetadata(enqueued, completed), None)
        )
        out = scheduler.update_from_output(
            step, create_model_runner_output([], kv_connector_worker_meta=meta)
        )
        if not completed:
            assert not any(x.outputs for x in out.values())
    client = out[req.client_index]
    (output,) = client.outputs
    assert output.kv_transfer_params["confirmed"] == 1000
    assert output.kv_transfer_params["remote_prefill_cached_tokens"] == 0
    assert output.new_token_ids == [71]
    assert client.packed_logprobs.slice_request(0).logprob_token_ids.tolist() == [[71]]
    assert not scheduler.has_unfinished_requests()
    assert req.request_id not in scheduler.requests
    retire(scheduler, coord)
    assert not pool.pages


@pytest.mark.parametrize("mode", ["failure", "timeout", "abort", "exception"])
def test_delivery_failure_is_request_local(monkeypatch, mode):
    scheduler, loader, pool = make_engine(monkeypatch)
    req = _make_req("p", [1, 2], B, max_tokens=1)
    other = _make_req("other", [3, 4], B, max_tokens=1)
    calls = []

    def poll():
        calls.append("poll")
        if mode == "exception":
            raise RuntimeError("backend failure")
        return None if mode == "abort" else False

    gate = KVDelivery(0 if mode == "timeout" else time.monotonic() + 60, poll)
    monkeypatch.setattr(loader, "get_kv_delivery", lambda r: gate if r is req else None)
    monkeypatch.setattr(
        loader,
        "request_finished_all_groups",
        lambda r, blocks: (False, {"key": r.request_id}),
    )
    scheduler.add_request(req)
    scheduler.add_request(other)
    step = scheduler.schedule()
    out = scheduler.update_from_output(
        step, create_model_runner_output([req, other], token_id=71)
    )
    outputs = {o.request_id: o for o in out[req.client_index].outputs}
    assert outputs["other"].kv_transfer_params == {"key": "other"}
    if mode == "abort":
        assert "p" not in outputs
        assert scheduler.finish_requests("p", RequestStatus.FINISHED_ABORTED) == [req]
        out = scheduler.update_from_output(
            scheduler.schedule(), create_model_runner_output([])
        )
        assert not any(x.outputs for x in out.values())
    else:
        assert outputs["p"].kv_transfer_params is None
        assert outputs["p"].new_token_ids == []
        assert outputs["p"].error.code == "kv_delivery_failed"
        assert req.status == RequestStatus.FINISHED_ERROR
    assert len(calls) == int(mode != "timeout")
    assert not scheduler.requests
    retire(scheduler, loader.coord)
    assert not pool.pages


def test_delivery_holds_runner_slot_until_finished_id(monkeypatch):
    scheduler, loader, pool = make_engine(monkeypatch)
    scheduler.max_num_active_reqs = 1
    first = _make_req("p", [1, 2], B, max_tokens=1)
    second = _make_req("q", [3, 4], B, max_tokens=1)
    ready = iter([None, True])
    gate = KVDelivery(time.monotonic() + 60, ready.__next__)
    monkeypatch.setattr(
        loader, "get_kv_delivery", lambda r: gate if r is first else None
    )
    scheduler.add_request(first)
    scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([first])
    )
    assert scheduler.get_request_counts() == (1, 0)
    scheduler.add_request(second)
    step = scheduler.schedule()
    assert not step.num_scheduled_tokens
    scheduler.update_from_output(step, create_model_runner_output([]))
    step = scheduler.schedule()
    assert "p" in step.finished_req_ids and "q" in step.num_scheduled_tokens
    scheduler.update_from_output(step, create_model_runner_output([second]))
    retire(scheduler, loader.coord)
    assert not pool.pages


def test_multiconnector_delivery_waits_for_all_required_sources(monkeypatch):
    scheduler, loader, pool = make_engine(monkeypatch)
    req = _make_req("multiple", [0, 1], B, max_tokens=1)
    first, second = scheduler.connector.sub_connectors
    monkeypatch.setattr(type(first), "requires_kv_delivery", True)
    deadline = time.monotonic() + 60
    ready = iter([True])
    waiting = iter([None, True])
    monkeypatch.setattr(
        first, "get_kv_delivery", lambda r: KVDelivery(deadline, ready.__next__)
    )
    monkeypatch.setattr(
        second, "get_kv_delivery", lambda r: KVDelivery(deadline, waiting.__next__)
    )
    scheduler.add_request(req)
    out = scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([req], token_id=71)
    )
    assert not any(x.outputs for x in out.values())
    out = scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([])
    )
    assert out[req.client_index].outputs[0].new_token_ids == [71]
    retire(scheduler, loader.coord)
    assert not pool.pages


def test_publication_waits_for_completed_pages_and_separates_tail(monkeypatch):
    scheduler, loader, pool = make_engine(monkeypatch)
    req = _make_req("p", list(range(1000)), B)
    scheduler.add_request(req)
    step = scheduler.schedule()
    coord = loader.coord
    ids = scheduler.kv_cache_manager.get_block_ids("p")[0]

    def plan(cursor, end, tail=False):
        return coord.get_host_publication(
            req,
            published_tokens=cursor,
            completed_tokens=end,
            include_private_tail=tail,
        )

    counts = dict.fromkeys(coord.pending_transfers, 1)
    assert len(counts) == 7
    coord.update_transfers(counts, {})
    assert plan(0, 1000).block_ids == ()
    coord.update_transfers({}, counts)
    assert plan(0, 895).end_token == 768
    assert plan(0, 999, True).private_tail is None
    assert plan(0, 1000).private_tail is None
    handoff = plan(0, 1000, True)
    assert handoff.block_ids == tuple(ids[:7])
    assert handoff.private_tail == (ids[7], 104)
    assert plan(896, 1000).block_ids == ()
    with pytest.raises(ValueError):
        plan(897, 1000)
    scheduler.update_from_output(step, create_model_runner_output([req], use_eos=True))
    assert plan(0, 1000).block_ids == ()
    retire(scheduler, coord)
    assert not pool.pages


def test_sealed_pages_rebind_without_overwriting_a_live_reader(monkeypatch):
    # Fill all four usable slots so the native free queue must reuse the IDs.
    scheduler, src, pool = make_engine(monkeypatch, host_blocks=5)
    manager, coord = scheduler.kv_cache_manager, src.coord
    host = coord.provider_block_pool
    req = _make_req("p", list(range(3 * B + 1)), B)
    scheduler.add_request(req)
    step = scheduler.schedule()
    ids = manager.get_block_ids("p")[0]
    rows = np.arange(6 * B, dtype=np.int32).reshape(2, 3 * B)
    copy_rows(pool, ids, [(0, 3 * B)], rows)
    _drain_hisparse_transfers(coord)
    plan = coord.get_host_publication(
        req,
        published_tokens=0,
        completed_tokens=req.num_tokens,
        include_private_tail=True,
    )
    assert plan.private_tail == (ids[3], 1)
    refs = {p: HostPageRef(bytes([p]), b"v1") for p in range(3)}
    blocks = [host.blocks[i] for i in plan.block_ids]
    assert all(b.block_hash is not None for b in blocks)
    host.touch(blocks)  # A local reader outlives the producer.
    coord.seal_host_publication(req, plan, refs)
    assert coord.get_host_copy_ranges("p", 0, req.num_tokens) == ((3 * B, 3 * B + 1),)
    assert not coord.build_row_mirrors([("p", 0, 3 * B)])
    with pytest.raises(ValueError, match="unowned"):
        coord.seal_host_publication(req, plan, refs)

    # Publish aliases, not copies. The external reader keeps these physical
    # slots after the local mapping is retired and its logical IDs reused.
    bindings = list(zip(plan.block_ids, plan.generations, strict=True))
    for page, (i, gen) in enumerate(bindings):
        assert pool.pages[i][0] == gen
        ref = refs[page]
        pool.objects[ref] = pool.page(i)
        pool.pages[i] = (gen, ref)
    with pytest.raises(PermissionError):
        copy_rows(pool, ids, [(0, B)], -rows)
    scheduler.update_from_output(step, create_model_runner_output([req], use_eos=True))
    assert all(coord.is_read_only(i) for i in plan.block_ids)
    host.free_blocks(blocks)
    assert all(pair in pool.released for pair in bindings)
    assert all(b.block_hash is None for b in blocks)

    other = _make_req("next", list(range(1000, 1000 + 4 * B)), B)
    scheduler.add_request(other)
    run = scheduler.schedule()
    recycled = manager.get_block_ids("next")[0]
    assert set(recycled) == set(ids)
    assert set(recycled[:3]) == set(plan.block_ids)
    assert all(pool.pages[i][0] != gen for i, gen in bindings)
    pool.release_blocks(bindings)  # Delayed release of the old mapping.
    copy_rows(pool, recycled, [(0, 3 * B)], -rows)
    np.testing.assert_array_equal(
        np.concatenate([pool.objects[r] for r in refs.values()], axis=1), rows
    )
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(run, create_model_runner_output([other], use_eos=True))
    retire(scheduler, coord)
    assert not pool.pages


def test_seal_rejects_stale_or_incomplete_publications_atomically(monkeypatch):
    scheduler, src, _ = make_engine(monkeypatch)
    manager, coord = scheduler.kv_cache_manager, src.coord
    req = _make_req("retry", list(range(3 * B + 1)), B)
    assert _allocate_scheduled(manager, req, req.num_tokens)
    req.num_computed_tokens = req.num_tokens

    def plan():
        return coord.get_host_publication(
            req, published_tokens=B, completed_tokens=req.num_tokens
        )

    refs = {p: HostPageRef(bytes([p]), b"v1") for p in (1, 2)}
    with pytest.raises(ValueError):
        coord.seal_host_publication(req, plan(), refs)
    _publish_hisparse_pages(manager)
    old = plan()
    impostor = _make_req("retry", list(range(req.num_tokens)), B)
    impostor.num_computed_tokens = req.num_tokens
    with pytest.raises(ValueError):
        coord.seal_host_publication(impostor, old, refs)
    with pytest.raises(ValueError):
        coord.seal_host_publication(req, old, {**refs, 3: refs[2]})
    with pytest.raises(ValueError):
        coord.seal_host_publication(
            req, replace(old, block_ids=old.block_ids[::-1]), refs
        )
    with pytest.raises(ValueError):
        coord.seal_host_publication(
            req, replace(old, generations=(old.generations[0], -1)), refs
        )
    assert not any(coord.is_read_only(i) for i in old.block_ids)
    # A resumed request can hit exactly the same mappings, even with the
    # same generations. Its previous publication is no longer authorized.
    manager.free(req)
    req.num_computed_tokens = 0
    hits, n, _ = manager.get_computed_blocks(req)
    assert n == 3 * B
    assert _allocate_scheduled(
        manager, req, 1, num_new_computed_tokens=n, new_computed_blocks=hits
    )
    req.num_computed_tokens = req.num_tokens
    current = plan()
    assert current.block_ids == old.block_ids
    assert current.generations == old.generations
    with pytest.raises(ValueError, match="Stale"):
        coord.seal_host_publication(req, old, refs)
    coord.seal_host_publication(req, current, refs)
    assert all(coord.is_read_only(i) for i in current.block_ids)
    manager.free(req)
    retire(scheduler, coord)


@pytest.mark.parametrize("cause", ["version", "capacity", "retry"])
def test_refused_view_grant_undoes_every_mapping(monkeypatch, cause):
    scheduler, loader, pool = make_engine(monkeypatch)
    req = _make_req("refused", list(range(400)), B)
    loader.targets["refused"] = (3 * B, True)
    install_pages(loader, pool, np.zeros((2, 3 * B), dtype=np.int32))
    scheduler.add_request(req)
    if cause == "version":
        reserve = pool.reserve_blocks_with_views

        def stale(*args, **kwargs):
            views = reserve(*args, **kwargs)
            views[next(iter(views))] = HostPageRef(b"main-0", b"old")
            return views

        monkeypatch.setattr(pool, "reserve_blocks_with_views", stale)
        with pytest.raises(ValueError, match="version"):
            scheduler.schedule()
    else:
        pool.retry_next = cause == "retry"
        if cause == "capacity":
            pool.free.clear()
        step = scheduler.schedule()
        assert not step.num_scheduled_tokens
    assert not pool.pages
    assert len(pool.aborts) == 1 and not pool.aborts[0][1]
    assert not any(scheduler.kv_cache_manager.get_block_ids("refused"))
    scheduler.shutdown()


@pytest.mark.parametrize("gap", [False, True])
def test_indexer_local_prefix_plus_verified_external_suffix(monkeypatch, gap):
    scheduler, src, pool = make_engine(monkeypatch)
    manager, coord = scheduler.kv_cache_manager, src.coord
    tokens = list(range(1025))
    warm = _make_req("warm", tokens[:384], B)
    assert _allocate_scheduled(manager, warm, 384) is not None
    _publish_hisparse_pages(manager)
    host, idx, _, _ = manager.get_block_ids("warm")
    manager.free(warm)
    coord.provider_block_pool.evict_blocks(set(host))

    rows = np.arange(2048, dtype=np.int32).reshape(2, 1024)
    install_pages(src, pool, rows)
    src.coverage["d"] = (
        [(0, 1024)],
        [(384, 640), (641 if gap else 640, 896)],
    )
    req = _make_req("d", tokens, B)
    scheduler.add_request(req)
    step = scheduler.schedule()
    end = 640 if gap else 896
    assert src.per_group_calls[-1][2] == (0, 384, 0, 0)
    assert src.indexer_ranges["d"] == (384, end)
    assert src.copy_ranges["d"] == ()
    assert manager.get_block_ids("d")[1][:3] == idx
    assert req.num_computed_tokens == end
    assert len(pool.free) == 16 - (9 - end // B)
    scheduler.update_from_output(
        step, create_model_runner_output([], finished_recving={"d"})
    )
    run = scheduler.schedule()
    assert run.num_scheduled_tokens["d"] == len(tokens) - end
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(run, create_model_runner_output([req], use_eos=True))
    retire(scheduler, coord)
    assert not pool.pages


@pytest.mark.parametrize("mode", ["abort", "fail", "recompute", "bounded"])
def test_import_loss_cannot_expose_or_reuse_a_borrowed_page(monkeypatch, mode):
    scheduler, src, pool = make_engine(monkeypatch)
    manager, coord = scheduler.kv_cache_manager, src.coord
    req = _make_req("loss", list(range(3 * B + 1)), B)
    install_pages(src, pool, np.ones((2, 3 * B), dtype=np.int32))
    src.targets["loss"] = (3 * B, True)
    src.policy = "fail" if mode == "fail" else "recompute"
    src.limit = 1 if mode == "bounded" else None
    scheduler.add_request(req)
    step = scheduler.schedule()
    ids = manager.get_block_ids("loss")[0]
    assert all(coord.is_read_only(i) for i in ids)
    generations = {i: pool.pages[i][0] for i in ids}
    if mode == "abort":
        scheduler.finish_requests(["loss"], RequestStatus.FINISHED_ABORTED)
        assert all(i in pool.pages for i in ids)
    # The lease expired *before* successful completion. No row was visible.
    src.targets.clear()
    scheduler.update_from_output(
        step,
        create_model_runner_output(
            [], failed_recving={"loss"}, finished_recving={"loss"}
        ),
    )
    if mode in ("recompute", "bounded"):
        retry = scheduler.schedule()
        if mode == "recompute":
            assert retry.num_scheduled_tokens == {"loss": req.num_tokens}
            assert not any(
                coord.is_read_only(i) for i in manager.get_block_ids("loss")[0]
            )
            _drain_hisparse_transfers(coord)
            scheduler.update_from_output(
                retry, create_model_runner_output([req], use_eos=True)
            )
        else:
            assert not retry.num_scheduled_tokens
            scheduler.update_from_output(retry, create_model_runner_output([]))
    if mode in ("fail", "bounded"):
        assert req.status == RequestStatus.FINISHED_ERROR
    if mode == "abort":
        assert req.status == RequestStatus.FINISHED_ABORTED
    assert all(
        (i, generation) in pool.released for i, generation in generations.items()
    )
    retire(scheduler, coord)
    assert not pool.pages


def test_aligned_full_prompt_excludes_replayed_page_and_keeps_old_release_safe(
    monkeypatch,
):
    # Fill all four usable slots so the native free queue must reuse the IDs.
    scheduler, src, pool = make_engine(monkeypatch, host_blocks=5)
    manager, coord = scheduler.kv_cache_manager, src.coord
    rows = np.arange(8 * B, dtype=np.int32).reshape(2, 4 * B)
    install_pages(src, pool, rows)
    req = _make_req("old", list(range(4 * B)), B)
    src.targets["old"] = (4 * B, True)
    scheduler.add_request(req)
    load = scheduler.schedule()
    ids = manager.get_block_ids("old")[0]
    assert src.copy_ranges["old"] == ((3 * B, 4 * B),)
    copy_rows(pool, ids, src.copy_ranges["old"], rows)
    stale = [(i, pool.pages[i][0]) for i in ids[:3]]
    scheduler.update_from_output(
        load, create_model_runner_output([], finished_recving={"old"})
    )
    run = scheduler.schedule()
    assert run.num_scheduled_tokens["old"] == 1
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(run, create_model_runner_output([req], use_eos=True))
    assert not any(coord.is_read_only(i) for i in ids)
    next_req = _make_req("next", list(range(512, 512 + 4 * B)), B)
    scheduler.add_request(next_req)
    run = scheduler.schedule()
    recycled = manager.get_block_ids("next")[0]
    assert set(recycled) == set(ids)
    assert set(recycled[:3]) == set(ids[:3])
    pool.release_blocks(stale)
    assert all(i in pool.pages for i in recycled)
    copy_rows(pool, recycled, [(0, 3 * B)], -rows)
    np.testing.assert_array_equal(rows[0], np.arange(4 * B))
    _drain_hisparse_transfers(coord)
    scheduler.update_from_output(
        run, create_model_runner_output([next_req], use_eos=True)
    )
    retire(scheduler, coord)
    assert not pool.pages


@pytest.mark.parametrize(
    "target,limit,end",
    [
        (768, 232, 768),
        (800, 232, 768),
        (800, 200, None),  # Fits only before clipping the partial Host page.
        (800, 1, None),
        (896, 104, 896),
        (999, 1, 999),
    ],
)
def test_admission_and_copy_use_the_adopted_group_target(
    monkeypatch, target, limit, end
):
    scheduler, src, pool = make_engine(monkeypatch)
    manager = scheduler.kv_cache_manager
    tokens = list(range(1000))
    rows = np.arange(2000, dtype=np.int32).reshape(2, 1000)
    warm = _make_req("warm", tokens[:896], B)
    assert _allocate_scheduled(manager, warm, 896) is not None
    host, idx, _, _ = manager.get_block_ids("warm")
    copy_rows(pool, host, [(0, 896)], rows)
    _publish_hisparse_pages(manager)
    manager.free(warm)
    manager.block_pool.evict_blocks({idx[3]})

    req = _make_req("d", tokens, B)
    src.coverage["d"] = ([(896, 999)], [(384, target)])
    src.limit = limit
    scheduler.add_request(req)
    load = scheduler.schedule()
    assert src.per_group_calls == [("d", 384, (896, 384, 0, 0))]
    if end is None:
        assert not src.alloc_calls and not any(manager.get_block_ids("d"))
        outputs = scheduler.update_from_output(load, create_model_runner_output([]))
        assert outputs[0].outputs[0].error.code == "kv_recompute_limit_exceeded"
    else:
        assert req.num_computed_tokens == end
        assert src.indexer_ranges["d"] == (384, end)
        assert src.copy_ranges["d"] == (((896, end),) if end > 896 else ())
        ids = manager.get_block_ids("d")[0]
        copy_rows(pool, ids, src.copy_ranges["d"], rows)
        positions = [0, 383, 384, end - 1]
        np.testing.assert_array_equal(pool.gather(ids, positions), rows[:, positions])
        scheduler.update_from_output(
            load, create_model_runner_output([], finished_recving={"d"})
        )
        run = scheduler.schedule()
        assert run.num_scheduled_tokens["d"] == 1000 - end
        _drain_hisparse_transfers(src.coord)
        scheduler.update_from_output(
            run, create_model_runner_output([req], use_eos=True)
        )
    retire(scheduler, src.coord)
    assert not pool.pages
