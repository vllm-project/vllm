# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Store Session boundaries. The only simulated I/O is the external Store."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
import torch
import zmq

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import worker
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.data import (
    ChunkedTokenDatabase,
    MooncakeLookupResult,
    MooncakeStoreConnectorMetadata,
    MooncakeStoreWorkerMetadata,
    TailKeyBoundary,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layerwise import (
    LayerwiseConfig,
    Plan,
    Ranges,
    ReadStep,
    WriteStep,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layerwise_plan import (
    Binding,
    Capability,
    TransferPlan,
    agree,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.protocol import (
    encode_lookup_response,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.scheduler import (
    MooncakeStoreScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

from .test_mooncake_store_connector import _make_kv_cache_config
from .test_mooncake_store_layout import _layer_names, _rank_local_layout
from .test_mooncake_store_worker import _make_load_req
from .utils import create_request, create_vllm_config

POINTS = ("L2", "L8", "L14", "L20")


class Store:
    """Records reservations, transfers and closures separately."""

    def __init__(self):
        self.calls = []
        self.closed = []
        self.published = []
        self.revoked = []
        self.start = None
        self.commit = None
        self.read = None
        self.release = Event()
        self.blocked = Event()
        self.block_at = -1

    def batch_get_session_start(self, keys):
        return self.start if self.start is not None else [0] * len(keys)

    def batch_get_into_multi_buffer_ranges(self, keys, addresses, sizes, offsets):
        self.calls.append(Ranges(keys, addresses, sizes, offsets))
        if len(self.calls) == self.block_at:
            self.blocked.set()
            assert self.release.wait(10)
        if self.read is not None:
            result, self.read = self.read, None
            return result
        return list(map(sum, sizes))

    def batch_get_session_end(self, keys):
        self.closed.append(keys)
        return 0

    def batch_put_session_start(self, keys, totals, config):
        return self.batch_get_session_start(keys)

    batch_put_from_multi_buffer_ranges = batch_get_into_multi_buffer_ranges

    def batch_put_session_end(self, keys):
        self.published.append(keys)
        return self.commit if self.commit is not None else [0] * len(keys)

    def batch_put_session_revoke(self, keys):
        self.revoked.append(keys)
        return [0] * len(keys)


def plan(key="a", base=100):
    return Plan.split(
        [key], [[base + i * 10 for i in range(4)]], [[4, 2, 6, 8]], [POINTS]
    )


def test_modes_and_capabilities():
    enabled = {"use_layerwise": True}
    assert LayerwiseConfig.parse({}) == LayerwiseConfig(False, False)
    assert LayerwiseConfig.parse(enabled, "kv_consumer") == LayerwiseConfig(True, False)
    assert LayerwiseConfig.parse(enabled | {"enable_lookup": False}) == LayerwiseConfig(
        False, True
    )
    assert LayerwiseConfig.parse(enabled | {"layerwise_put": False}) == LayerwiseConfig(
        True, False
    )
    with pytest.raises(ValueError, match="expects a boolean"):
        LayerwiseConfig.parse({"use_layerwise": "invalid"})
    with pytest.raises(ValueError, match="Unsupported"):
        LayerwiseConfig.parse(enabled | {"layerwise_prefetch_mode": "demand"})
    cfg = LayerwiseConfig.parse(enabled)
    cfg.check_sdk(Store(), can_put=True)
    with pytest.raises(RuntimeError, match="Session API"):
        cfg.check_sdk(object(), can_put=True)
    parent = KVTransferConfig(kv_connector="MultiConnector", kv_role="kv_both")
    child = {"kv_connector": "MooncakeStoreConnector", "kv_role": "kv_both"}
    assert MultiConnector._build_child_config(parent, child).kv_role == "kv_both"
    with pytest.raises(ValueError, match="direct"):
        MultiConnector._build_child_config(
            parent, child | {"kv_connector_extra_config": enabled}
        )


def test_tp_agreement_and_veto():
    cap = Capability((("K", "L2"),), order=("L2",), execution="breakable", get=True)
    reports = {(0, i): cap for i in range(8)}
    agree(reports, 8)
    with pytest.raises(RuntimeError, match="Incomplete"):
        agree(reports, 9)
    for other in (
        replace(cap, order=("L8",)),
        replace(cap, put=True),
        replace(cap, execution="eager"),
    ):
        with pytest.raises(ValueError, match="Inconsistent"):
            agree(reports | {(0, 1): other}, 8)
    merged = MooncakeStoreWorkerMetadata(votes={1: {0: True, 1: False}})
    merged.aggregate(MooncakeStoreWorkerMetadata(votes={1: {1: True}, 2: {0: True}}))
    assert merged.votes == {1: {0: True, 1: False}, 2: {0: True}}


@pytest.mark.parametrize(
    "layers,indexes,states", [(4, 4, 0), (78, 21, 0), (45, 11, 34)]
)
def test_nonuniform_sources(layers, indexes, states):
    ordinals = [2, 8, 14, 20] if layers == 4 else list(range(layers))
    bindings = [
        Binding(
            f"L{i}",
            i,
            f"I{i}" if n < indexes else None,
            state=n >= layers - states,
            replay=layers == 4 and i == 20,
        )
        for n, i in enumerate(ordinals)
    ]
    names = {b.name for b in bindings} | {
        b.index_cache for b in bindings if b.index_cache
    }
    p = TransferPlan.build(names, bindings[::-1])
    assert len(p.owners) == layers + indexes
    assert p.points == tuple(b.name for b in bindings)
    assert p.read_order[:states] == p.states
    assert p.replay == ({"L20"} if layers == 4 else set())
    for b in bindings[:indexes]:
        assert p.owners[b.index_cache] == b.name
    with pytest.raises(ValueError, match="Unbound"):
        TransferPlan.build(names | {"unowned"}, bindings)
    with pytest.raises(ValueError, match="ambiguous"):
        TransferPlan.build(names, bindings + bindings[:1])


def test_step_pipelining_and_shared_prefix():
    store = Store()
    store.block_at = 2
    shared = plan()
    with ThreadPoolExecutor(1) as pool:
        step = ReadStep(
            pool,
            store,
            POINTS,
            lambda: {"r": shared, "s": shared, "t": plan(base=200)},
            pytest.fail,
        )
        try:
            assert store.blocked.wait(5)
            step.wait("L2")
            step.wait("L2")
            assert len(store.calls) == 2
            assert store.calls[0].addresses == [[100, 200]]
            assert shared.ranges["L2"].addresses == [[100]]
            with pytest.raises(RuntimeError, match="Out-of-order"):
                step.wait("L14")
        finally:
            store.release.set()
        for p in POINTS[1:]:
            step.wait(p)
        step.close()
        assert [r.offsets[0] for r in store.calls] == [[i, i] for i in (0, 4, 6, 12)]
        assert store.closed == [["a"]]
        with pytest.raises(RuntimeError, match="Stale"):
            step.wait("L20")


@pytest.mark.parametrize("failure", ["open", "short", "negative"])
def test_localize_failure(failure):
    store = Store()
    cleaned = []
    if failure == "open":
        store.start = [-1, 0]
    else:
        store.read = [3 if failure == "short" else -1, 4]
    with ThreadPoolExecutor(1) as pool:
        step = ReadStep(
            pool,
            store,
            POINTS,
            lambda: {"r": plan(), "s": plan(), "t": plan("b", 200)},
            cleaned.append,
        )
        step.wait("L2")
        for point in POINTS[1:]:
            step.wait(point)
        step.close()
    assert step.failed_requests == {"r", "s"}
    assert [r.keys for r in cleaned] == [["a"]] * 4
    assert store.closed == ([["b"]] if failure == "open" else [["a", "b"]])
    assert all(r.keys == ["b"] for r in store.calls[1:])


@pytest.mark.parametrize("reply", [[], [5], [4, 0]])
def test_invalid_sdk_reply_does_not_signal_ready(reply):
    store = Store()
    store.read = reply
    with ThreadPoolExecutor(1) as pool:
        step = ReadStep(pool, store, POINTS, lambda: {"r": plan()}, pytest.fail)
        with pytest.raises(RuntimeError, match="range result"):
            step.wait("L2")
        with pytest.raises(RuntimeError, match="range result"):
            step.close(abort=True)
    assert store.closed == [["a"]]


def test_abort_does_not_end_inflight_dma():
    store = Store()
    store.block_at = 1
    with ThreadPoolExecutor(1) as pool:
        step = ReadStep(
            pool, store, POINTS, lambda: {"r": plan()}, pytest.fail, timeout=0.05
        )
        try:
            assert store.blocked.wait(5)
            with pytest.raises(TimeoutError):
                step.close(abort=True)
            assert not store.closed
        finally:
            store.release.set()
    assert len(store.calls) == 1
    assert store.closed == [["a"]]


class ProducerEvent:
    def synchronize(self):
        pass


@pytest.mark.parametrize("allow", [True, False])
def test_last_writer_and_rank_approval(allow):
    gate = Future()
    step = WriteStep(POINTS, (gate,), replay=frozenset(["L20"]))
    store = Store()
    job = step.iter_put(store, plan(), None, lambda: True)
    for point in POINTS:
        step.record(point, ProducerEvent)
        assert next(job) == (point != "L20")
    step.record("L20", ProducerEvent)
    assert not next(job)
    assert len(store.calls) == 3
    step.finish(ProducerEvent)
    assert next(job)
    assert not next(job)
    assert not store.published
    gate.set_result(allow)
    if allow:
        with pytest.raises(StopIteration) as result:
            next(job)
        assert result.value.value == [0]
        assert store.published == [["a"]]
        assert not store.revoked
    else:
        with pytest.raises(RuntimeError, match="rejected"):
            next(job)
        assert not store.published
        assert store.revoked == [["a"]]


@pytest.mark.parametrize("fault", ["reserve", "short", "commit", "abort"])
def test_revoke_only_unpublished(fault):
    store = Store()
    step = WriteStep(("A",))
    p = Plan.split(["a", "b"], [[1], [10]], [[2], [2]], [("A",), ("A",)])
    job = step.iter_put(store, p, None, lambda: True)
    if fault == "reserve":
        store.start = [0, -1]
    elif fault == "commit":
        store.commit = [0, -1]
    elif fault == "short":
        store.read = [1, 2]
    if fault == "abort":
        assert not next(job)
        step.abort()
    else:
        step.record("A", ProducerEvent)
        step.finish(ProducerEvent)
    if fault == "commit":
        assert next(job)
        with pytest.raises(StopIteration) as result:
            next(job)
        assert result.value.value == [0, -1]
        assert store.revoked == [["b"]]
    else:
        with pytest.raises((RuntimeError, CancelledError)):
            next(job)
        assert not store.published
        assert store.revoked == ([["a"]] if fault == "reserve" else [["a", "b"]])


@pytest.mark.parametrize("layerwise_get", [True, False])
def test_tail_lookup_uses_native_key(monkeypatch, layerwise_get):
    config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "use_layerwise": True,
            "layerwise_get": layerwise_get,
        },
    )
    # Use the actual lookup protocol without requiring an IPC filesystem.
    uri = "inproc://mooncake-tail"
    monkeypatch.setattr(worker, "get_zmq_rpc_path_lookup", lambda _: uri)
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    from .offloading_connector.utils import make_kv_cache_group
    from .utils import as_single_stage

    groups = [
        make_kv_cache_group(
            [f"g{size}"],
            AttentionSpec(
                block_size=size, num_kv_heads=1, head_size=64, dtype=torch.float16
            ),
        )
        for size in (4096, 128)
    ]
    kv = as_single_stage(
        KVCacheConfig(
            num_blocks=600,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            cache_hit_alignment_tokens=128,
        )
    )
    scheduler = MooncakeStoreScheduler(config, kv)
    try:
        assert (scheduler._block_size, scheduler._hash_block_size) == (4096, 128)
        assert scheduler.enable_partial_hash_hits
        with scheduler.client.ctx.socket(zmq.REP) as peer:
            peer.setsockopt(zmq.RCVTIMEO, 5000)
            peer.bind(uri)
            with ThreadPoolExecutor(1) as pool:
                for local, hit in (
                    (0, 65536),
                    (0, 65664),
                    (4096, 65664),
                    (128, 65536),
                ):
                    request = create_request(num_tokens=73728, block_size=128)
                    task = pool.submit(
                        scheduler.get_num_new_matched_tokens, request, local
                    )
                    peer.recv_multipart()
                    tail = (
                        TailKeyBoundary(0, 69632 if hit == 65664 else hit),
                        TailKeyBoundary(1, hit),
                    )
                    peer.send(encode_lookup_response(MooncakeLookupResult(hit, tail)))
                    assert task.result(5) == (hit - local, not layerwise_get)
                    assert (
                        scheduler.load_specs[request.request_id].tail_key_boundaries
                        == tail
                    )
    finally:
        scheduler.client.executor.shutdown(wait=True, cancel_futures=True)
        scheduler.client.close()
        scheduler.client.ctx.term()


@pytest.mark.parametrize("shared", [False, True])
def test_partial_hit_targets_and_object_order(shared):
    # Layer views share one backing buffer. The remote key uses the
    # physical boundary at 32 even though only 24 tokens are reusable.
    pages = torch.zeros(4, 2, 32, dtype=torch.uint8)
    caches = list(pages.unbind(dim=1))
    layout = _rank_local_layout(caches, 4, block_size=16, hash_block_size=8)
    names = _layer_names(range(2))
    layout.layer_owners = {name: name for name in names}
    layout.register_kv_caches(caches, 4, layer_names=names)
    if shared:
        # Re-register both segments under one attention + index owner.
        layout.layer_owners = dict.fromkeys(names, names[0])
        layout.register_kv_caches(caches, 4, layer_names=names)
        assert layout.segment_layers == [(names[0], names[0])]
    db = ChunkedTokenDatabase(layout.range_objects.metadata[0], 16, layout)
    coord = worker.MooncakeStoreCoordinator(
        _make_kv_cache_config().prefix_cacheable_groups,
        16,
        8,
        enable_partial_hash_hits=True,
    )
    receiver = worker.KVCacheStoreRecvingThread(
        store_service=worker.MooncakeStoreService(Store()),
        token_databases=[db],
        block_size=16,
        tp_rank=0,
        ready_event=Event(),
        coord=coord,
    )
    req = _make_load_req(
        "r",
        [b"one", b"two", b"three", b"four"],
        token_len=24,
        vllm_cached_tokens=16,
        tail_key_boundaries=(TailKeyBoundary(0, 32),),
    )
    req.block_ids = ([1, 3],)
    read = receiver.prepare_layer_load(req)
    assert read.keys == [layout.key_for(0, req.block_hashes[-1])]
    assert read.totals == [64]
    if shared:
        assert set(read.ranges) == {names[0]}
        row = read.ranges[names[0]]
        assert row.addresses == [[pages[3, i].data_ptr() for i in range(2)]]
        assert row.offsets == [[0, 32]]
        return
    for i, name in enumerate(names):
        assert read.ranges[name].addresses == [[pages[3, i].data_ptr()]]
        assert read.ranges[name].offsets == [[32 * i]]


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_sync_get_failure_discards_this_output_and_denies_save(monkeypatch, policy):
    from vllm.v1.request import RequestStatus

    from .utils import create_model_runner_output, create_scheduler

    config = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy=policy,
        kv_connector_extra_config={"use_layerwise": True},
    )
    config.scheduler_config.async_scheduling = False
    uri = "inproc://mooncake-fail"
    monkeypatch.setattr(worker, "get_zmq_rpc_path_lookup", lambda _: uri)
    engine = create_scheduler(config, num_blocks=64)
    connector = engine.connector
    assert isinstance(connector, MooncakeStoreConnector)
    assert connector.connector_scheduler is not None
    connector.set_xfer_handshake_metadata_pp_aware(
        {(0, 0): Capability((("layer", "layer"),), get=True, put=True)}
    )
    client = connector.connector_scheduler.client
    r = create_request(num_tokens=48)
    engine.add_request(r)
    block = config.cache_config.block_size
    try:
        with client.ctx.socket(zmq.REP) as peer, ThreadPoolExecutor(1) as pool:
            peer.setsockopt(zmq.RCVTIMEO, 5000)
            peer.bind(uri)
            task = pool.submit(engine.schedule)
            peer.recv_multipart()
            peer.send(encode_lookup_response(MooncakeLookupResult(block)))
            step = task.result(5)
        assert step.has_sync_kv_loads
        meta = step.kv_connector_metadata
        assert isinstance(meta, MooncakeStoreConnectorMetadata)
        assert meta.verify_id is not None
        load, save = meta.requests
        assert load.load_spec.can_load and not load.can_save
        assert save.layerwise_save and save.store_floor == block
        pinned, _ = connector.connector_scheduler._pinned_saves[save.store_job_id]
        assert pinned == save.block_ids[0][1:]
        result = create_model_runner_output(
            [r],
            token_id=123,
            failed_sync_recving={r.request_id},
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                votes={meta.verify_id: {0: False}}
            ),
        )
        engine.update_from_output(step, result)
        assert not r.output_token_ids
        if policy == "fail":
            assert r.status == RequestStatus.FINISHED_ERROR
        else:
            assert r.status == RequestStatus.PREEMPTED
        following = engine.schedule()
        decision = following.kv_connector_metadata
        assert isinstance(decision, MooncakeStoreConnectorMetadata)
        assert decision.decisions == {meta.verify_id: False}
        assert not following.has_sync_kv_loads
        if policy == "recompute":
            assert following.num_scheduled_tokens[r.request_id] == 48
    finally:
        client.close()
        client.ctx.term()


@pytest.mark.parametrize("fault", ["transport", "no_commit_status", "revoke"])
def test_unknown_store_outcome_is_fatal(fault):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.layerwise import (
        SessionStateError,
    )

    class Uncertain(Store):
        def batch_put_from_multi_buffer_ranges(self, keys, addresses, sizes, offsets):
            if fault == "transport":
                raise OSError("connection lost")
            return [3 if fault == "revoke" else 4]

        def batch_put_session_revoke(self, keys):
            self.revoked.append(keys)
            return [-1]

    store = Uncertain()
    store.commit = []
    step = WriteStep(("A",))
    step.record("A", ProducerEvent)
    step.finish(ProducerEvent)
    job = step.iter_put(
        store, Plan.split(["a"], [[1]], [[4]], [("A",)]), None, lambda: True
    )
    with pytest.raises(SessionStateError):
        list(job)
    assert store.revoked == ([["a"]] if fault == "revoke" else [])


def test_missing_callback_and_stale_producer():
    store = Store()
    with ThreadPoolExecutor(1) as pool:
        read = ReadStep(pool, store, POINTS, lambda: {"r": plan()}, pytest.fail)
        read.wait("L2")
        with pytest.raises(RuntimeError, match="Missing KV"):
            read.close()
    assert store.closed == [["a"]]
    write = WriteStep(POINTS)
    write.record("L2", ProducerEvent)
    with pytest.raises(RuntimeError, match="Unexpected rewrite"):
        write.record("L2", ProducerEvent)
    with pytest.raises(RuntimeError, match="Missing KV"):
        write.finish(ProducerEvent)
    with pytest.raises(RuntimeError, match="Stale"):
        write.record("L20", ProducerEvent)


@pytest.mark.parametrize(
    "load,save", [(False, False), (False, True), (True, False), (True, True)]
)
def test_source_transfers_use_this_steps_cache(monkeypatch, load, save):
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
        SupportsKVSourceTransfer,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
        ExampleConnector,
        ExampleConnectorMetadata,
    )
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.model_executor.layers.attention.kv_transfer_utils import (
        maybe_transfer_kv_source,
    )
    from vllm.v1.attention.backend import AttentionMetadata

    values = []

    class Source(ExampleConnector, SupportsKVSourceTransfer):
        load_kv_at_source = load
        save_kv_at_source = save

        def wait_for_layer_load(self, layer_name):
            assert layer_name == "index"
            layer.kv_cache.add_(1)

        def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
            assert layer_name == "source" and attn_metadata is metadata
            values.append(kv_layer.item())

    connector = Source(
        create_vllm_config(kv_connector="ExampleConnector", kv_role="kv_both"),
        KVConnectorRole.WORKER,
        _make_kv_cache_config(),
    )
    monkeypatch.setattr(kv_transfer_state, "_KV_CONNECTOR_AGENT", connector)
    for seed in (3, 17):
        layer = torch.nn.Module()
        layer.register_buffer("kv_cache", torch.tensor(seed))
        metadata = AttentionMetadata()
        ctx = ForwardContext({"source": layer}, {"source": metadata}, {})
        with override_forward_context(ctx):
            # A warm-up without bound metadata must not touch either cache.
            maybe_transfer_kv_source("index", save=False)
            maybe_transfer_kv_source("source", save=True)
            connector.bind_connector_metadata(ExampleConnectorMetadata())
            maybe_transfer_kv_source("index", save=False)
            layer.kv_cache.mul_(2)
            maybe_transfer_kv_source("source", save=True)
            connector.clear_connector_metadata()
            assert layer.kv_cache.item() == (seed + load) * 2
    assert values == ([(3 + load) * 2, (17 + load) * 2] if save else [])


def test_checkpoint_group_has_one_range_before_precopy_and_one_final_event():
    bindings = [
        Binding("S0", 0, state=True, route="tail"),
        Binding("A", 1, auxiliary=("I", "summary")),
        Binding("S2", 2, state=True, route="tail"),
        Binding("S3", 3, state=True, route="tail"),
    ]
    names = ["S2", "I", "S0", "A", "S3", "summary"]
    p = TransferPlan.build(set(names), bindings[::-1])
    assert p.read_order == ("S0", "A")
    assert p.points == ("A", "S0")
    assert p.tail == "S0"
    owners = tuple(p.owners[k] for k in names)
    assert owners == ("S0", "A", "S0", "A", "S0", "A")
    data = Plan.split(["k"], [[1, 2, 3, 4, 5, 6]], [[1] * 6], [owners])
    store = Store()
    with ThreadPoolExecutor(1) as pool:
        read = ReadStep(pool, store, p.read_order, lambda: {"r": data}, pytest.fail)
        read.wait("S0")
        read.wait("A")
        read.close()
    assert [r.offsets for r in store.calls] == [[[0, 2, 4]], [[1, 3, 5]]]
    gate = Future()
    step = WriteStep(p.points, (gate,), tail=p.tail)
    job = step.iter_put(store, data, None, lambda: True)
    with pytest.raises(RuntimeError, match="producer"):
        step.record("S0", ProducerEvent)
    step.record("A", ProducerEvent)
    assert next(job)
    assert store.calls[-1].offsets == [[1, 3, 5]]
    assert not next(job)
    assert not step.events["S0"].done()
    step.finish(ProducerEvent)
    assert next(job)
    assert store.calls[-1].offsets == [[0, 2, 4]]
    assert not next(job)
    assert not store.published
    gate.set_result(False)
    with pytest.raises(RuntimeError, match="rejected"):
        next(job)
    assert store.revoked == [["k"]] and not store.published


def test_tail_only_exempts_verified_states_from_producer_checks():
    with pytest.raises(ValueError, match="tail"):
        TransferPlan.build({"A"}, [Binding("A", 0, route="tail")])
    with pytest.raises(ValueError, match="tail"):
        WriteStep(("S", "A"), tail="S")
    with pytest.raises(ValueError, match="tail"):
        WriteStep(("S",), tail="S", replay=frozenset(["S"]))
    step = WriteStep(("A", "S"), tail="S")
    with pytest.raises(RuntimeError, match="Missing"):
        step.finish(ProducerEvent)
    assert step.events["S"].cancelled() and step.sealed.cancelled()


def test_auxiliary_components_have_one_owner():
    b = Binding("A", 0, auxiliary=("index", "summary"))
    with pytest.raises(ValueError, match="Unbound"):
        TransferPlan.build({"A", "index"}, [b])
    with pytest.raises(ValueError, match="Ambiguous"):
        TransferPlan.build({"A", "index", "summary"}, [b, Binding("summary", 1)])


def test_normalize_layerwise_flags_without_mutating_bulk():
    for key in ("enable_lookup", "load_async", "lookup_async", "save_decode_cache"):
        raw = {key: " false "}
        assert LayerwiseConfig.normalized(raw) is raw
        opted = raw | {"use_layerwise": "True"}
        assert LayerwiseConfig.normalized(opted)[key] is False
        assert opted[key] == raw[key]
        with pytest.raises(ValueError, match=key):
            LayerwiseConfig.normalized(opted | {key: "no"})


@pytest.mark.parametrize("reply", [[True], [None], [1.0], [2], [], None])
def test_invalid_range_reply_is_not_completion(reply):
    row = Ranges(["k"], [[100]], [[1]], [[0]])
    with pytest.raises(worker.lw.SessionStateError):
        row.transfer(lambda *args: reply)


def test_range_measurement_never_changes_completion():
    row = Ranges(["k"], [[100]], [[2]], [[0]])
    log = []

    def record(name, start, keys, **kw):
        log.append((name, keys, kw))

    assert row.transfer(lambda *args: [1], record) == [0]
    assert log == [
        (
            "load_get_range",
            1,
            dict(num_bytes=2, status="partial_failure", num_failed_keys=1),
        )
    ]

    def broken(*a, **kw):
        raise OSError

    assert row.transfer(lambda *args: [2], broken) == []
    with pytest.raises(worker.lw.SessionStateError):
        row.transfer(broken, broken, "save_put_range")


def test_reject_overlapping_destinations_before_get():
    a = plan()
    worker.lw._check_destinations({"L2": [a.ranges["L2"]] * 2})
    for b in (plan("other"), plan("a", 101)):
        with pytest.raises(ValueError, match="Conflicting"):
            worker.lw._check_destinations({"L2": [a.ranges["L2"], b.ranges["L2"]]})


def test_partial_reservation_preserves_codes_and_revokes_owned_keys():
    s = Store()
    s.start = [0, -200]
    w = WriteStep(POINTS)
    p = Plan.split(["k", "m"], [[100], [110]], [[4], [4]], [("L2",)] * 2)
    with pytest.raises(worker.lw.PutStartError) as error:
        list(w.iter_put(s, p, None, lambda: True))
    assert error.value.codes == (0, -200)
    assert s.revoked == [["k"]] and not s.published and not s.calls


def test_flint_outer_attention_guard(monkeypatch):
    from vllm.platforms import current_platform

    family = "is_device_capability_family"
    monkeypatch.setattr(current_platform, family, lambda cc: cc == 100)
    check = worker.lp.check_outer_attention
    with pytest.raises(ValueError, match="Flint SM100 TP1"):
        check("FlintForCausalLM", 1)
    check("FlintForCausalLM", 8)
    check("LlamaForCausalLM", 1)
    monkeypatch.setattr(current_platform, family, lambda cc: cc == 90)
    check("FlintForCausalLM", 1)


def test_reject_wrong_index_cache_owner():
    from types import SimpleNamespace

    from vllm.models.deepseek_v32.attention import (
        DeepseekV32Attention,
        DeepseekV32Indexer,
    )

    key = "model.layers.0.self_attn.attn"
    cache = SimpleNamespace(prefix="model.layers.1.self_attn.indexer.k_cache")
    index = DeepseekV32Indexer.__new__(DeepseekV32Indexer)
    layer = DeepseekV32Attention.__new__(DeepseekV32Attention)
    torch.nn.Module.__init__(layer)
    torch.nn.Module.__init__(index)
    index.k_cache = cache
    index.indexer_op = SimpleNamespace(k_cache=cache)
    layer.indexer, layer.layer_name = index, key
    ctx = {key: layer, cache.prefix: cache}
    with pytest.raises(ValueError, match="Index cache belongs to another source"):
        worker.lp.from_context(set(ctx), ctx, worker._decoder_layer_index, True)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_failed_get_cannot_requeue_finished_tail(monkeypatch, policy):
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
    from vllm.v1.request import RequestStatus

    from .offloading_connector.utils import make_kv_cache_group, mamba_layer
    from .utils import create_model_runner_output, create_scheduler

    cfg = create_vllm_config(
        kv_connector="MooncakeStoreConnector",
        kv_role="kv_both",
        kv_load_failure_policy=policy,
        kv_connector_extra_config={"use_layerwise": True},
    )
    cfg.scheduler_config.async_scheduling = False
    cfg.cache_config.prefix_match_unit = 4
    fa = AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    state = mamba_layer(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        enable_prefix_caching=True,
    )
    cache = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["x"], fa),
            make_kv_cache_group(["y"], state),
        ],
        cache_hit_alignment_tokens=4,
    )
    monkeypatch.setattr(worker, "get_zmq_rpc_path_lookup", lambda _: "inproc://tail")
    engine = create_scheduler(
        cfg,
        num_blocks=128,
        kv_cache_config=cache,
        hash_block_size=4,
        scheduler_block_size=16,
    )
    assert isinstance(engine.connector, MooncakeStoreConnector)
    s = engine.connector.connector_scheduler
    assert s is not None
    try:
        s.client.lookup = lambda *a, **kw: MooncakeLookupResult(32)
        engine.connector.set_xfer_handshake_metadata_pp_aware(
            {(0, 0): Capability((("x", "x"), ("y", "y")), get=True, put=True)}
        )
        r = create_request(num_tokens=45, block_size=4, max_tokens=1)
        engine.add_request(r)
        first = engine.schedule()
        assert first.has_sync_kv_loads and r.num_computed_tokens == 44
        assert isinstance(first.kv_connector_metadata, MooncakeStoreConnectorMetadata)
        tx = first.kv_connector_metadata.verify_id
        assert tx is not None
        result = create_model_runner_output(
            [r],
            token_id=12,
            failed_sync_recving={r.request_id},
            kv_connector_worker_meta=MooncakeStoreWorkerMetadata(
                votes={tx: {0: False}}
            ),
        )
        result.sampled_token_ids = [[]]
        engine.update_from_output(first, result)
        assert not s._finished_partial_tail_metas
        assert not s._finished_lookahead_metas
        if policy == "fail":
            assert r.status == RequestStatus.FINISHED_ERROR
            final = engine.schedule().kv_connector_metadata
            assert isinstance(final, MooncakeStoreConnectorMetadata)
            assert not any(q.can_save for q in final.requests)
        else:
            assert r.status == RequestStatus.PREEMPTED
            assert engine.schedule().num_scheduled_tokens[r.request_id] == 32
    finally:
        s.client.close()
        s.client.ctx.term()


def test_close_does_not_release_late_unknown_put(monkeypatch):
    from types import SimpleNamespace

    from .test_mooncake_store_worker import (
        _make_bare_worker,
        _make_store_req,
        _make_store_sending_thread,
    )

    w = _make_bare_worker()
    w.layerwise = LayerwiseConfig(False, True)
    w._unsafe_io = False
    w._reader = None
    store = w.store
    sender = _make_store_sending_thread(store)
    w.kv_send_thread = sender
    req = _make_store_req("late", [b"a", b"b"])
    req.store_job_id = 1
    sender.add_request(req)

    def fail_during_drain(_):
        assert sender.request_queue.get_nowait() is req
        with sender.done_task_lock:
            sender._session_error = worker.lw.SessionStateError("unknown PUT")
        sender.request_queue.task_done()

    clock = SimpleNamespace(monotonic=worker.time.monotonic, sleep=fail_during_drain)
    monkeypatch.setattr(worker, "time", clock)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Unsafe to release"):
            w.close()
        assert w._unsafe_io and w.store is store
        store.close.assert_not_called()
    with pytest.raises(RuntimeError, match="closing"):
        sender.add_request(req)


def test_missing_vote_cannot_be_approved_after_deadline(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import scheduler

    s = object.__new__(MooncakeStoreScheduler)
    s._num_workers = 2
    s.layerwise_get = True
    s._pinned_saves = {}
    s._pending_votes = MooncakeStoreWorkerMetadata(votes={1: {}, 2: {}})
    s._decisions = {}
    s._partial_votes = {}
    now = 0.0
    monkeypatch.setattr(scheduler, "monotonic", lambda: now)
    first = MooncakeStoreWorkerMetadata(votes={1: {0: True}, 2: {0: True}})
    s._collect_votes(first, False)
    assert not s.has_pending_push_work()
    now += scheduler.TRANSFER_TIMEOUT / 2
    s._collect_votes(first, False)
    s._collect_votes(MooncakeStoreWorkerMetadata(votes={1: {1: True}}), False)
    assert s._decisions == {1: True} and 1 not in s._partial_votes
    now += scheduler.TRANSFER_TIMEOUT / 2
    with pytest.raises(RuntimeError, match="Incomplete Mooncake rank votes"):
        s.has_pending_push_work()
    with pytest.raises(RuntimeError, match="Incomplete Mooncake rank votes"):
        s._collect_votes(MooncakeStoreWorkerMetadata(votes={2: {1: True}}), False)
    assert 2 not in s._decisions
