# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The sharded-RDT consumer on CPU: the real engine pulls from real producer
servers through a loopback for Ray, and must equal a cold start after two
syncs, byte for byte and address for address."""

import threading
import weakref
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm.distributed.weight_transfer.sharded_engine as shared_mod
import vllm.distributed.weight_transfer.sharded_rdt_engine as engine_mod
from tests.distributed.sharded_rdt_utils import make_server, patch_for_cpu
from tests.model_executor.model_loader.test_load_plan import (
    _EXPERT_SHAPES,
    _LINEAR_SHAPES,
    _MODEL_CONFIG,
    _TOY_SHAPES,
    _checkpoint,
    _cold_start,
    _experts_model,
    _linear_model,
    _state,
    _toy_model,
)
from vllm.distributed.weight_transfer.sharded_common import (
    FROM_TRAINER,
    RING,
    TREE,
    TWO_WAVES,
    ShardedRouter,
    build_route,
    gather_units,
)
from vllm.distributed.weight_transfer.sharded_engine import _Bucket, _WorkerServer
from vllm.distributed.weight_transfer.sharded_rdt_engine import (
    RDTConsumerAPI,
    ShardedRDTWeightTransferEngine,
    ShardedRDTWeightTransferInitInfo,
    ShardedRDTWeightTransferUpdateInfo,
)
from vllm.model_executor.model_loader.reload import lifecycle
from vllm.model_executor.model_loader.reload.direct import track_loaded_params
from vllm.model_executor.model_loader.utils import process_weights_after_loading

BF16 = torch.bfloat16


@pytest.fixture(autouse=True)
def _direct_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)
    monkeypatch.setattr(engine_mod, "check_ray_rdt_version", lambda minimum: None)
    patch_for_cpu(monkeypatch)
    _PINNED.clear()
    monkeypatch.setattr(engine_mod, "register_nixl_memory", _PINNED.append)
    monkeypatch.setattr(engine_mod, "deregister_nixl_memory", _PINNED.remove)


# receive arenas registered with NIXL
_PINNED: list[torch.Tensor] = []


# ------------------------------------------------------------ loopback


class _Handle:
    def __init__(self, server, sent, target, key):
        # Ray keeps only a weak reference to a target
        self.server, self.sent, self.key = server, sent, key
        self.target = weakref.ref(target)

    def __del__(self):
        # dropping the last ref frees the object, and with it the block
        self.server.release(*self.key)


class _ServingWorker(_WorkerServer):
    """A real worker server whose releases come from the test, as a handle
    is dropped, not from Ray dropping the served place."""

    backend_label = "Sharded RDT"

    def __init__(self):
        super().__init__()
        self.outstanding: list[tuple[int, ...]] = []

    def bucket(self, consumer_id, seq, sync_idx):
        (flat,) = super().bucket(consumer_id, seq, sync_idx)
        self.outstanding.append((flat.storage_offset(), sync_idx))
        return [flat]


class _Loopback(RDTConsumerAPI):
    """Ray's part of a pull, in process; the startup calls are RDT's own."""

    def __init__(self, servers, consumer_id, serving):
        super().__init__(serving)
        self.servers, self.consumer_id = servers, consumer_id
        self.pulls: list[_Bucket] = []
        self.sources: list[int | None] = []  # whom each pull was to ask
        self.peers: dict[int, _ServingWorker] = {}  # worker servers, by consumer
        self.serving: _ServingWorker = serving  # this worker's own

    def wait(self, handles):
        return list(handles)

    def register(self, per_producer, wire):
        # in process, a worker's address is its stand-in itself
        address = self if wire is not None else None
        answers = [
            server.register_consumer(self.consumer_id, buckets, address)
            for server, buckets in zip(self.servers, per_producer)
        ]
        if wire is None:
            return
        met = {consumer: peer for answer in answers for consumer, peer in answer}
        for consumer, peer in met.items():
            peer.meet(self.consumer_id, wire, self)
            self.peers[consumer] = peer.serving
            self.serving.register_consumer(consumer, wire)

    def meet(self, consumer_id, wire, peer):
        """What a worker does when another deployment's worker registers
        with it: it takes it as a reader, and may pull from it."""
        self.serving.register_consumer(consumer_id, wire)
        self.peers[consumer_id] = peer.serving

    def issue(self, bucket, sync_idx, target, source):
        self.pulls.append(bucket)
        self.sources.append(source)
        if source in self.peers:  # the same worker of another deployment
            server = self.peers[source]
            (sent,) = server.bucket(self.consumer_id, bucket.index, sync_idx)
        else:
            server = self.servers[bucket.producer]
            (sent,) = server.bucket(self.consumer_id, bucket.seq, sync_idx)
        assert any(
            target.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in _PINNED
        ), "the target is not in the pinned arena"
        assert sent.dtype == target.dtype and sent.shape == target.shape
        return _Handle(server, sent, target, server.outstanding.pop())

    def get(self, handles, targets):
        """Ray's get: poison the target, then land the pull in it."""
        for h, target in zip(handles, targets, strict=True):
            assert h.target() is target, "the target died in flight"
            target.fill_(0xA5)
            target.copy_(h.sent)


# ------------------------------------------------------------ fleet


def _metas_info(shapes):
    names = list(shapes)
    return dict(
        names=names,
        dtype_names=[str(dt).removeprefix("torch.") for _, dt in shapes.values()],
        shapes=[list(shape) for shape, _ in shapes.values()],
    )


class _Fleet:
    """Real producers holding `shapes` per `owners`, and one engine on `model`."""

    def __init__(
        self,
        monkeypatch,
        model,
        shapes,
        *,
        owners=None,
        num_producers=2,
        buffer_bytes=64,
        num_buffers=2,
        consumer_id=0,
        num_consumers=1,
        servers=None,
        workers_per_replica=0,
        retransmit=False,
    ):
        owners = owners or {}
        owner_sets: list[list[int]] = []
        classes = []
        for name in shapes:
            own = sorted(owners.get(name, range(num_producers)))
            if own not in owner_sets:
                owner_sets.append(own)
            classes.append(owner_sets.index(own))
        nbytes = [torch.Size(s).numel() * dt.itemsize for s, dt in shapes.values()]
        units = dict(zip(shapes, gather_units(nbytes, buffer_bytes)))
        self.shapes, self.units = shapes, units
        self.servers = servers or [
            make_server(
                served={
                    n: (str(dt).removeprefix("torch."), tuple(s))
                    for i, (n, (s, dt)) in enumerate(shapes.items())
                    if p in owner_sets[classes[i]]
                },
                units=units,
                arena_bytes=1 << 22,
                bucket_bytes=buffer_bytes,
                stall_timeout_s=5,
                workers_per_replica=workers_per_replica,
            )
            for p in range(num_producers)
        ]
        self.owner_sets, self.classes = owner_sets, classes
        monkeypatch.setattr(engine_mod, "_resolve_producers", lambda ii: self.servers)
        self.loopback = _Loopback(self.servers, consumer_id, _ServingWorker())
        per_replica = workers_per_replica or num_consumers
        parallel = SimpleNamespace(
            distributed_executor_backend="ray",
            data_parallel_index=0,
            world_size=per_replica,
            rank=consumer_id % per_replica,
            world_size_across_dp=num_consumers,
        )
        self.engine = ShardedRDTWeightTransferEngine(
            SimpleNamespace(backend="sharded_rdt"),
            SimpleNamespace(parallel_config=parallel, model_config=_MODEL_CONFIG),
            torch.device("cpu"),
            model,
        )
        self.engine._api = self.loopback
        self.engine._server = self.loopback.serving
        self.engine.init_transfer_engine(
            ShardedRDTWeightTransferInitInfo(
                trainer_actor_names=[f"p{p}" for p in range(num_producers)],
                owner_sets=owner_sets,
                name_owner_class=classes,
                num_consumers=num_consumers,
                workers_per_replica=workers_per_replica,
                replica_rank=consumer_id // per_replica,
                retransmit=retransmit,
                buffer_bytes=buffer_bytes,
                num_buffers=num_buffers,
                **_metas_info(shapes),
            )
        )

    def sync(self, weights, sync_idx, route=None):
        self.engine.start_weight_update()
        self.publish(weights, sync_idx)
        update = {"sync_idx": sync_idx}
        if route is not None:
            update["route"] = route
        self.engine.update_weights(update)
        self.end_sync()
        self.engine.finish_weight_update()

    def publish(self, weights, sync_idx):
        """Open the sync on every producer for this worker alone, and publish
        every unit."""
        for p, server in enumerate(self.servers):
            server.begin_sync([self.loopback.consumer_id], sync_idx)
            by_unit: dict[int, dict] = {}
            for i, name in enumerate(self.shapes):
                if p in self.owner_sets[self.classes[i]]:
                    by_unit.setdefault(self.units[name], {})[name] = weights[name]
            for unit, tensors in sorted(by_unit.items()):
                server._publish(unit, tensors)

    def end_sync(self):
        for server in self.servers:
            server.end_sync()
            assert not server._resident, "a unit outlived the sync"
            assert not server._holds


def _check_equals_cold_start(fleet, make, shapes):
    ptrs = {n: s[4] for n, s in _state(fleet.engine.model).items()}
    for sync_idx in (1, 2):
        weights = _checkpoint(shapes, seed=sync_idx)
        fleet.sync(weights, sync_idx)
        actual, expected = (
            _state(fleet.engine.model),
            _state(_cold_start(make, weights)),
        )
        assert actual.keys() == expected.keys()
        for name, (dtype, shape, stride, data, ptr) in actual.items():
            assert (dtype, shape, stride) == expected[name][:3], name
            assert torch.equal(
                data.view(torch.uint8), expected[name][3].view(torch.uint8)
            ), name
            assert ptr == ptrs[name], f"{name} moved"


def _toy_fleet(monkeypatch, **kw):
    model = _toy_model()
    track_loaded_params(model)  # so finish checks each update loaded everything
    model.load_weights(_checkpoint(_TOY_SHAPES, seed=0).items())
    process_weights_after_loading(model, _MODEL_CONFIG, torch.device("cpu"))
    return _Fleet(monkeypatch, model, _TOY_SHAPES, **kw)


def _staged(bucket):
    return {staging.name for _, staging, _ in bucket.staged}


def _tp(monkeypatch, rank, size):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(
            module, "get_tensor_model_parallel_world_size", lambda: size
        )


# ------------------------------------------------------------ byte equality


@pytest.mark.parametrize("buffer_bytes", [24, 64, 1 << 20])
def test_toy_loaders_equal_cold_start(monkeypatch, buffer_bytes):
    """Transpose (strided), tied alias (not pulled), cast (direct), step slice
    (fallback), embedding; `router.bias` only on producer 1. At 24 B pieces
    go in row segments, a fallback's joined in its staging."""
    fleet = _toy_fleet(
        monkeypatch, owners={"router.bias": [1]}, buffer_bytes=buffer_bytes
    )
    _check_equals_cold_start(fleet, _toy_model, _TOY_SHAPES)
    buckets = fleet.engine._buckets
    assert "lm_head.weight" not in {
        n for b in fleet.loopback.pulls for n, _ in b.pieces
    }
    owners = {b.producer for b in buckets for n, _ in b.pieces if n == "router.bias"}
    assert owners == {1}
    (b, i) = next(
        (b, i)
        for b in buckets
        for i, (n, _) in enumerate(b.pieces)
        if n == "proj.weight"
    )
    assert [(j, d.stride()) for j, d in b.typed] == [(i, (1, 4))]
    pieces = [n for b in buckets for n, _ in b.pieces]
    split = {n for n in pieces if pieces.count(n) > 1}
    if buffer_bytes == 24:
        staged = set().union(*map(_staged, buckets))
        assert split - staged and split & staged  # a direct and a fallback split
        assert all(st.tensor is None for b in buckets for _, st, _ in b.staged)
    # segments are cut to the largest regular bucket: the slot does not grow
    regular = [b.nbytes for b in buckets if not split & {n for n, _ in b.pieces}]
    assert fleet.engine._slot_bytes == max(regular) <= buffer_bytes


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("buffer_bytes", [32, 1 << 20])
def test_qkv_and_merged_column_under_tp(
    default_vllm_config, monkeypatch, tp_rank, buffer_bytes
):
    _tp(monkeypatch, tp_rank, 2)
    make = _linear_model()
    model = _cold_start(make, _checkpoint(_LINEAR_SHAPES, seed=0))
    fleet = _Fleet(monkeypatch, model, _LINEAR_SHAPES, buffer_bytes=buffer_bytes)
    _check_equals_cold_start(fleet, make, _LINEAR_SHAPES)
    assert all(not b.typed and not b.staged for b in fleet.engine._buckets)
    if buffer_bytes > 32:  # q, k, v (gate, up) land in a fused weight with one copy
        copies = [d for b in fleet.engine._buckets for d in b.byte_dsts]
        assert len({d.untyped_storage().data_ptr() for d in copies}) == len(copies)

    # a replica whose weights sit in reverse address order cuts the same buckets
    other = _cold_start(make, _checkpoint(_LINEAR_SHAPES, seed=0))
    params = list(other.parameters())
    arena = bytearray(1024 * len(params))  # a storage per weight, placed by hand
    for i, p in enumerate(params):
        at = 1024 * (len(params) - 1 - i)
        raw = torch.frombuffer(memoryview(arena)[at : at + 1024], dtype=torch.uint8)
        p.data = raw[: p.nbytes].view(p.dtype).view(p.shape).copy_(p.data)
    other_fleet = _Fleet(monkeypatch, other, _LINEAR_SHAPES, buffer_bytes=buffer_bytes)
    other_fleet.engine.start_weight_update()
    assert [(b.producer, b.wire()) for b in other_fleet.engine._buckets] == [
        (b.producer, b.wire()) for b in fleet.engine._buckets
    ]


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_experts_under_ep_owned_by_one_producer(monkeypatch, ep_rank):
    make = _experts_model(ep_rank, 2, 0, 1)
    model = _cold_start(make, _checkpoint(_EXPERT_SHAPES, seed=0))
    owners = {n: [1] for n in _EXPERT_SHAPES}
    fleet = _Fleet(monkeypatch, model, _EXPERT_SHAPES, owners=owners)
    _check_equals_cold_start(fleet, make, _EXPERT_SHAPES)
    assert {b.producer for b in fleet.engine._buckets} == {1}
    rows = {box[0] for b in fleet.engine._buckets for _, box in b.pieces}
    assert all(2 * ep_rank <= a < z <= 2 * ep_rank + 2 for a, z in rows)


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.parametrize("buffer_bytes", [16, 1 << 20])
def test_expert_tp_two_boxes_per_name(monkeypatch, tp_rank, buffer_bytes):
    """Gate and up rows are two strided boxes of one name; at 16 B every row
    is its own pull."""
    make = _experts_model(0, 1, tp_rank, 2)
    model = _cold_start(make, _checkpoint(_EXPERT_SHAPES, seed=0))
    fleet = _Fleet(monkeypatch, model, _EXPERT_SHAPES, buffer_bytes=buffer_bytes)
    _check_equals_cold_start(fleet, make, _EXPERT_SHAPES)
    buckets = fleet.engine._buckets
    gate_up = [n for b in buckets for n, _ in b.pieces if n == "experts.gate_up_proj"]
    if buffer_bytes == 16:
        assert len(gate_up) > 2 and all(len(b.pieces) == 1 for b in buckets)
    else:
        assert len(gate_up) == 2


def test_plan_failure_leaves_a_note_and_retries(monkeypatch):
    fleet = _toy_fleet(monkeypatch)
    register = fleet.loopback.register
    pinned: list[int] = []

    def boom(*_):
        pinned.append(len(_PINNED))
        raise RuntimeError("producers unreachable")

    fleet.loopback.register = boom
    with pytest.raises(RuntimeError, match="unreachable") as info:
        fleet.engine.start_weight_update()
    assert "mid-reload" in "".join(info.value.__notes__)
    # a registration may name the receive area: it is pinned before, and
    # let go when the registration fails
    assert pinned == [1] and not _PINNED
    fleet.loopback.register = register
    _check_equals_cold_start(fleet, _toy_model, _TOY_SHAPES)


# ------------------------------------------------------------ plan and transport


def test_a_pull_that_misses_its_slot_fails_the_sync(monkeypatch):
    """Ray silently receives into its own buffer when it cannot use a target."""
    import ray
    import ray.experimental

    fleet = _toy_fleet(monkeypatch)
    target = torch.zeros(16, dtype=torch.uint8)
    monkeypatch.setattr(ray.experimental, "set_target_for_ref", lambda ref, ts: None)
    monkeypatch.setattr(ray, "get", lambda refs: [[target.clone()] for _ in refs])
    with pytest.raises(RuntimeError, match="did not land"):
        RDTConsumerAPI.get(fleet.loopback, ["ref"], [target])


def test_a_row_over_buffer_bytes_is_refused_at_plan_time(monkeypatch):
    with pytest.raises(RuntimeError, match="raise buffer_bytes"):
        _toy_fleet(monkeypatch, buffer_bytes=4).engine.start_weight_update()


def test_rows_round_down_to_whole_rows_within_the_cap():
    t = torch.zeros(10, 3, dtype=BF16)  # rows of 6 B: 6 fit in 40 B, 5 in 32
    piece = ("w", ((0, 10), (0, 3)), BF16, [t])
    segs = shared_mod._rows(piece, 40)
    assert [seg[1][0] for seg in segs] == [(0, 5), (5, 10)]
    assert [seg[3][0].data_ptr() for seg in segs] == [t.data_ptr(), t[5].data_ptr()]
    assert shared_mod._rows(piece, 64) == [piece]


@pytest.mark.parametrize(("is_rocm", "entered"), [(True, [True]), (False, [])])
def test_receive_arena_is_allocated_with_expandable_segments_off_on_rocm(
    monkeypatch, is_rocm, entered
):
    """NIXL cannot register the VMM memory expandable segments hand out on
    ROCm (see #69994), so `_pin_arena` allocates the arena it registers through
    `non_expandable_allocations` there, and leaves the allocator alone
    elsewhere."""
    seen = []

    @contextmanager
    def spy():
        seen.append(True)
        yield

    monkeypatch.setattr(shared_mod, "non_expandable_allocations", spy)
    monkeypatch.setattr(shared_mod.current_platform, "is_rocm", lambda: is_rocm)
    fleet = _toy_fleet(monkeypatch, buffer_bytes=48, num_buffers=3)
    assert not seen
    fleet.sync(_checkpoint(_TOY_SHAPES, seed=1), 1)
    assert seen == entered
    fleet.engine.shutdown()


def test_receive_arena_is_pinned_once_per_plan(monkeypatch):
    fleet = _toy_fleet(monkeypatch, buffer_bytes=48, num_buffers=3)
    for sync_idx in (1, 2):
        fleet.sync(_checkpoint(_TOY_SHAPES, seed=sync_idx), sync_idx)
        (arena,) = _PINNED
        assert arena.numel() == 3 * max(b.nbytes for b in fleet.engine._buckets)
    fleet.engine.shutdown()
    assert not _PINNED


def test_buckets_never_cross_a_unit_and_respect_the_budget(monkeypatch):
    fleet = _toy_fleet(monkeypatch, buffer_bytes=48)
    fleet.engine.start_weight_update()
    seqs: dict[int, list[int]] = {}
    for b in fleet.engine._buckets:
        assert {fleet.units[n] for n, _ in b.pieces} == {b.unit} and b.nbytes <= 48
        seqs.setdefault(b.producer, []).append(b.seq)
    assert all(s == list(range(len(s))) for s in seqs.values())


def test_pipeline_stages_pull_side_by_side(monkeypatch):
    """Stages interleave, each in unit order, instead of draining stage 0."""
    _tp(monkeypatch, 0, 1)
    make = _linear_model()
    model = _cold_start(make, _checkpoint(_LINEAR_SHAPES, seed=0))
    owners = {n: [0] if i < 3 else [1] for i, n in enumerate(_LINEAR_SHAPES)}
    fleet = _Fleet(monkeypatch, model, _LINEAR_SHAPES, owners=owners, buffer_bytes=128)
    fleet.engine.start_weight_update()
    buckets = fleet.engine._buckets
    assert [b.producer for b in buckets][:2] == [0, 1]
    for p in (0, 1):
        units = [b.unit for b in buckets if b.producer == p]
        assert units == sorted(units)


def test_init_and_receive_refusals(monkeypatch):
    fleet = _toy_fleet(monkeypatch)
    with pytest.raises(RuntimeError, match="start_weight_update"):
        fleet.engine.receive_weights(ShardedRDTWeightTransferUpdateInfo(sync_idx=0))
    bad = ShardedRDTWeightTransferInitInfo(
        trainer_actor_names=["p0"], names=["a", "b"], dtype_names=["bf16"], shapes=[[1]]
    )
    with pytest.raises(ValueError, match="2 names, 1 dtypes"):
        fleet.engine.init_transfer_engine(bad)
    # a bad routing is refused before the transport switches producers
    monkeypatch.setattr(fleet.loopback, "connect", None)
    bad = ShardedRDTWeightTransferInitInfo(
        trainer_actor_names=["p0"],
        owner_sets=[[1]],
        name_owner_class=[0] * len(_TOY_SHAPES),
        **_metas_info(_TOY_SHAPES),
    )
    with pytest.raises(ValueError, match="owner set 0 out of range"):
        fleet.engine.init_transfer_engine(bad)
    monkeypatch.setenv("VLLM_RELOAD_MODE", "layerwise")
    with pytest.raises(RuntimeError, match="sharded_rdt.*requires direct reload"):
        _toy_fleet(monkeypatch)


@pytest.mark.parametrize(
    "replica_rank,rank,expected",
    [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 1, 3), (2, 0, None), (0, 2, None)],
)
def test_two_deployments_get_distinct_consumer_ids(
    monkeypatch, replica_rank, rank, expected
):
    """Four workers in two deployments of two: the trainer ships
    `workers_per_replica`, each deployment sets its `replica_rank`."""
    fleet = _toy_fleet(monkeypatch, num_consumers=4)
    fleet.engine.parallel_config.world_size = 2
    fleet.engine.parallel_config.rank = rank
    info = ShardedRDTWeightTransferInitInfo(
        trainer_actor_names=["p0", "p1"],
        num_consumers=4,
        workers_per_replica=2,
        replica_rank=replica_rank,
        **_metas_info(_TOY_SHAPES),
    )
    if expected is None:
        with pytest.raises(ValueError, match="2 per deployment"):
            fleet.engine.init_transfer_engine(info)
    else:
        fleet.engine.init_transfer_engine(info)
        assert fleet.engine._consumer_id == expected


def test_no_route_and_a_trainer_route_ask_the_trainer(monkeypatch):
    """Without a route, and under one that sends this deployment to the
    trainer, every pull asks the trainer."""
    fleet = _toy_fleet(monkeypatch)
    fleet.sync(_checkpoint(_TOY_SHAPES, seed=1), 1)
    fleet.sync(_checkpoint(_TOY_SHAPES, seed=2), 2, route=[FROM_TRAINER])
    assert fleet.loopback.sources and set(fleet.loopback.sources) == {None}


def _second_deployment(monkeypatch, rank):
    """Worker `rank` of deployment 1, of four workers in two deployments."""
    fleet = _toy_fleet(monkeypatch, num_consumers=4)
    fleet.engine.parallel_config.world_size = 2
    fleet.engine.parallel_config.rank = rank
    fleet.engine.init_transfer_engine(
        ShardedRDTWeightTransferInitInfo(
            trainer_actor_names=["p0", "p1"],
            num_consumers=4,
            workers_per_replica=2,
            replica_rank=1,
            buffer_bytes=64,
            **_metas_info(_TOY_SHAPES),
        )
    )
    return fleet


@pytest.mark.parametrize("rank", [0, 1])
def test_a_route_asks_the_same_worker_of_the_source_deployment(monkeypatch, rank):
    """Under a route that sends deployment 1 to deployment 0, worker `rank`
    of deployment 1 asks worker `rank` of deployment 0 for every bucket."""
    fleet = _second_deployment(monkeypatch, rank)
    assert fleet.engine._consumer_id == 2 + rank
    fleet.sync(_checkpoint(_TOY_SHAPES, seed=3), 3, route=[FROM_TRAINER, 0])
    assert fleet.loopback.sources and set(fleet.loopback.sources) == {rank}


@pytest.mark.parametrize(
    "route,match",
    [
        (0, "not a list"),
        ([FROM_TRAINER], "1 entries for 2 deployments"),
        ([FROM_TRAINER, "0"], "route entry"),
        ([FROM_TRAINER, 1], "cannot pull from deployment 1"),
        ([FROM_TRAINER, 2], "cannot pull from deployment 2"),
        ([FROM_TRAINER, -2], "route entry"),
    ],
)
def test_a_bad_route_is_refused_before_any_pull(monkeypatch, route, match):
    fleet = _second_deployment(monkeypatch, 0)
    fleet.engine.start_weight_update()
    with pytest.raises(ValueError, match=match):
        fleet.engine.update_weights({"sync_idx": 1, "route": route})
    assert not fleet.loopback.sources


# ------------------------------------------------------------ re-transmit


def _two_deployments(monkeypatch, **kw):
    """Two deployments of one worker each on the same producers; the run
    allows re-transmit, so the second can pull from the first."""
    kw = dict(num_consumers=2, workers_per_replica=1, retransmit=True, **kw)
    first = _toy_fleet(monkeypatch, **kw)
    second = _toy_fleet(monkeypatch, consumer_id=1, servers=first.servers, **kw)
    for fleet in (first, second):  # a short stall time, for a test that hangs
        fleet.engine._server.stall_timeout_s = 10.0
    return first, second


def _sync_in_two_waves(first, second, weights, sync_idx, reverse=False):
    """One deployment pulls from the trainer and the other pulls from it,
    side by side, as in a real sync. The first registers first; with
    `reverse` it is the one that pulls from the second."""
    source, reader = (second, first) if reverse else (first, second)
    route = [1, FROM_TRAINER] if reverse else [FROM_TRAINER, 0]
    update = {"sync_idx": sync_idx, "route": route}
    first.engine.start_weight_update()
    second.engine.start_weight_update()
    source.publish(weights, sync_idx)
    errors = []

    def first_wave():
        try:
            source.engine.update_weights(update)
        except BaseException as e:  # shown by the assert below
            errors.append(e)

    thread = threading.Thread(target=first_wave)
    thread.start()
    try:
        reader.engine.update_weights(update)
    finally:
        thread.join(30)
    assert not thread.is_alive() and not errors, errors
    source.end_sync()
    first.engine.finish_weight_update()
    second.engine.finish_weight_update()


def _deployments(monkeypatch, count, **kw):
    """`count` deployments of one worker each on the same producers; the run
    allows re-transmit, so any can pull from any other."""
    kw = dict(num_consumers=count, workers_per_replica=1, retransmit=True, **kw)
    fleets = [_toy_fleet(monkeypatch, **kw)]
    for consumer in range(1, count):
        fleets.append(
            _toy_fleet(
                monkeypatch, consumer_id=consumer, servers=fleets[0].servers, **kw
            )
        )
    for fleet in fleets:  # a short stall time, for a test that hangs
        fleet.engine._server.stall_timeout_s = 10.0
    return fleets


def _sync_along(fleets, route, weights, sync_idx):
    """Every deployment runs its update side by side, as in a real sync: the
    one `route` sends to the trainer pulls from it, each other one from the
    deployment `route` names."""
    update = {"sync_idx": sync_idx, "route": route}
    for fleet in fleets:
        fleet.engine.start_weight_update()
    (root,) = [fleet for fleet, src in zip(fleets, route) if src == FROM_TRAINER]
    root.publish(weights, sync_idx)
    errors = []

    def run(fleet):
        try:
            fleet.engine.update_weights(update)
        except BaseException as e:  # shown by the assert below
            errors.append(e)

    threads = [threading.Thread(target=run, args=(fleet,)) for fleet in fleets]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(30)
    assert not any(thread.is_alive() for thread in threads) and not errors, errors
    root.end_sync()
    for fleet in fleets:
        fleet.engine.finish_weight_update()


def _assert_equals_cold_start(model, make, weights):
    actual, expected = _state(model), _state(_cold_start(make, weights))
    assert actual.keys() == expected.keys()
    for name, (dtype, shape, stride, data, _) in actual.items():
        assert (dtype, shape, stride) == expected[name][:3], name
        assert torch.equal(
            data.view(torch.uint8), expected[name][3].view(torch.uint8)
        ), name


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("buffer_bytes", [32, 1 << 20])
def test_a_second_wave_equals_cold_start(monkeypatch, buffer_bytes, reverse):
    """A deployment that pulls every bucket from the same worker of another
    one ends byte-equal to a cold start, and so does the one it pulls from.
    The workers met when they registered, so either deployment can serve the
    other, whichever registered first. The trainer serves one deployment
    only, and no place stays held."""
    first, second = _two_deployments(monkeypatch, buffer_bytes=buffer_bytes)
    source, reader = (second, first) if reverse else (first, second)
    for sync_idx in (1, 2):
        weights = _checkpoint(_TOY_SHAPES, seed=sync_idx)
        _sync_in_two_waves(first, second, weights, sync_idx, reverse)
        for fleet in (first, second):
            _assert_equals_cold_start(fleet.engine.model, _toy_model, weights)
        assert not source.engine._server._holds
    served = source.loopback.consumer_id
    assert set(source.loopback.sources) == {None}
    assert reader.loopback.sources and set(reader.loopback.sources) == {served}
    assert len(reader.loopback.sources) == 2 * len(reader.engine._buckets)
    for server in first.servers:
        assert all(consumer == served for consumer, _ in server._pulled)


def test_a_ring_of_three_equals_cold_start(monkeypatch):
    """The middle deployment pulls every bucket from the first and serves it
    to the third, side by side. All three end byte-equal to a cold start, and
    no place stays held."""
    fleets = _deployments(monkeypatch, 3, buffer_bytes=32)
    route = build_route(RING, [0, 1, 2], 3)
    for sync_idx in (1, 2):
        weights = _checkpoint(_TOY_SHAPES, seed=sync_idx)
        _sync_along(fleets, route, weights, sync_idx)
        for fleet in fleets:
            _assert_equals_cold_start(fleet.engine.model, _toy_model, weights)
            assert not fleet.engine._server._holds
    first, middle, last = (fleet.loopback.sources for fleet in fleets)
    assert set(first) == {None} and set(middle) == {0} and set(last) == {1}


def test_the_trainer_server_introduces_the_same_worker_of_earlier_ones(monkeypatch):
    """Four workers in deployments of two: a worker is told where to reach
    the same worker of the deployments that registered before it, and only
    of those that gave an address."""
    fleet = _toy_fleet(monkeypatch, num_consumers=4, workers_per_replica=2)
    server = fleet.servers[0]
    assert server.register_consumer(0, [], "w0") == []
    assert server.register_consumer(1, [], "w1") == []
    assert server.register_consumer(2, [], "w2") == [(0, "w0")]
    assert server.register_consumer(3, [], None) == [(1, "w1")]
    assert server.register_consumer(1, [], "w1") == []  # worker 3 gave none
    assert server.register_consumer(0, [], "w0") == [(2, "w2")]


def test_workers_do_not_meet_without_retransmit(monkeypatch):
    kw = dict(num_consumers=2, workers_per_replica=1)
    first = _toy_fleet(monkeypatch, **kw)
    second = _toy_fleet(monkeypatch, consumer_id=1, servers=first.servers, **kw)
    first.engine.start_weight_update()
    second.engine.start_weight_update()
    assert not first.loopback.peers and not second.loopback.peers
    assert all(not server._addresses for server in first.servers)


def test_a_worker_it_never_met_cannot_be_pulled_from(monkeypatch):
    """On RDT a route to a worker that this one was not introduced to is
    refused at the pull, not served from somewhere else."""
    fleet = _toy_fleet(monkeypatch)
    fleet.engine.start_weight_update()
    bucket = fleet.engine._buckets[0]
    with pytest.raises(RuntimeError, match="never met"):
        RDTConsumerAPI(_ServingWorker()).issue(bucket, 1, bucket.targets[0], 3)


def test_retransmit_keeps_one_more_receive_place(monkeypatch):
    """Two places for two pulls in flight; a third when the run allows
    re-transmit, since a place then stays held for its readers."""
    plain = _toy_fleet(monkeypatch)
    plain.engine.start_weight_update()
    assert _PINNED[-1].numel() == 2 * plain.engine._slot_bytes
    first, _ = _two_deployments(monkeypatch)
    first.engine.start_weight_update()
    assert _PINNED[-1].numel() == 3 * first.engine._slot_bytes


def test_retransmit_refuses_a_ray_too_old_to_serve(monkeypatch):
    """Ray 2.57 is new enough for a worker that only pulls, and too old for
    one that other workers pull from."""
    import importlib.metadata

    from vllm.distributed.weight_transfer import sharded_rdt_trainer

    installed = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda pkg: "2.57.0" if pkg == "ray" else installed(pkg),
    )
    monkeypatch.setattr(
        engine_mod, "check_ray_rdt_version", sharded_rdt_trainer.check_ray_rdt_version
    )
    _toy_fleet(monkeypatch)
    with pytest.raises(ValueError, match="requires Ray >= 2.58.0"):
        _toy_fleet(monkeypatch, num_consumers=2, workers_per_replica=1, retransmit=True)


def test_a_route_to_a_worker_needs_retransmit(monkeypatch):
    """A route that sends a deployment to pull from this one is refused when
    the run does not allow re-transmit, before any pull."""
    fleet = _toy_fleet(monkeypatch, num_consumers=2, workers_per_replica=1)
    fleet.engine.start_weight_update()
    with pytest.raises(ValueError, match="does not allow re-transmit"):
        fleet.engine.update_weights({"sync_idx": 1, "route": [FROM_TRAINER, 0]})
    assert not fleet.loopback.sources


def _serving(wire, *, readers, slots=2, sync_idx=1):
    """A worker server on `wire`, with reader 7 registered and a sync open."""
    server = _ServingWorker()
    server.plan(wire)
    server.register_consumer(7, wire)
    server.begin_sync(sync_idx, readers, slots)
    return server


_WIRE = [[("w", ((0, 4),))], [("w", ((4, 8),))]]


def test_a_place_is_held_until_its_reader_lets_go():
    server = _serving(_WIRE, readers=1)
    place = torch.arange(16, dtype=torch.uint8)
    slot = server.try_take()
    server.landed(0, slot, place)
    assert server.try_take() is not None and server.try_take() is None
    (sent,) = server.bucket(7, 0, 1)
    assert sent.data_ptr() == place.data_ptr()
    assert server.try_take() is None  # served, not yet let go
    with pytest.raises(ValueError, match="twice"):
        server.bucket(7, 0, 1)
    hold = server.outstanding.pop()
    server.release(*hold)
    assert server.try_take() == slot
    server.release(*hold)  # a second report of the same release changes nothing
    assert server.try_take() is None


def test_a_place_with_two_readers_is_held_until_both_let_go():
    """A tree sends two deployments to pull from one."""
    server = _serving(_WIRE, readers=2)
    server.register_consumer(8, _WIRE)
    place = torch.arange(16, dtype=torch.uint8)
    slot = server.try_take()
    server.landed(0, slot, place)
    assert server.try_take() is not None and server.try_take() is None
    for reader in (7, 8):
        (sent,) = server.bucket(reader, 0, 1)
        assert sent.data_ptr() == place.data_ptr()
    first, second = server.outstanding
    server.release(*first)
    assert server.try_take() is None  # the other reader still holds it
    server.release(*second)
    assert server.try_take() == slot


def test_a_place_without_readers_is_free_at_once():
    server = _serving(_WIRE, readers=0)
    slot = server.try_take()
    server.landed(0, slot, torch.zeros(4, dtype=torch.uint8))
    assert server.try_take() == slot
    with pytest.raises(ValueError, match="not held"):
        server.bucket(7, 0, 1)


def test_a_new_sync_drops_what_the_last_one_left_held():
    server = _serving(_WIRE, readers=1)
    server.landed(0, server.try_take(), torch.zeros(4, dtype=torch.uint8))
    (sent,) = server.bucket(7, 0, 1)
    hold = server.outstanding.pop()
    server.begin_sync(2, 1, 2)
    assert sorted([server.try_take(), server.try_take()]) == [0, 1]
    server.release(*hold)  # of the sync it left
    assert server.try_take() is None
    with pytest.raises(ValueError, match="now 2"):
        server.bucket(7, 1, 1)


def test_a_reader_with_other_buckets_is_refused():
    server = _ServingWorker()
    server.plan(_WIRE)
    with pytest.raises(ValueError, match="deployments must be identical"):
        server.register_consumer(7, _WIRE[:1])
    as_lists: Any = [[["w", [[0, 4]]]], [["w", [[4, 8]]]]]  # as after JSON
    server.register_consumer(7, as_lists)
    with pytest.raises(ValueError, match="never registered"):
        server.bucket(8, 0, 1)


def test_a_failed_source_fails_its_reader():
    server = _serving(_WIRE, readers=1)
    server.fail(RuntimeError("pull failed"))
    with pytest.raises(RuntimeError, match="failed its sync"):
        server.bucket(7, 0, 1)


def test_a_sync_that_failed_before_it_began_fails_its_readers():
    """A worker this one met left sync 2 while this one was still in sync 1:
    sync 1 goes on, and the readers of sync 2 are told when it begins."""
    server = _serving(_WIRE, readers=1)
    server.fail(RuntimeError("boom"), 2)
    assert server.try_take() is not None
    server.begin_sync(2, 1, 2)
    with pytest.raises(RuntimeError, match="failed its sync.*boom"):
        server.bucket(7, 0, 2)


def test_a_worker_does_not_wait_for_a_reader_that_left_the_sync():
    """Its only place is held for a reader whose sync failed. That reader
    lets go of nothing more, so the worker fails at once, not after the
    stall time."""
    server = _serving(_WIRE, readers=1, slots=1)
    server.stall_timeout_s = 5.0
    server.landed(0, server.try_take(), torch.zeros(4, dtype=torch.uint8))
    server.fail(RuntimeError("boom"), 1)
    with pytest.raises(RuntimeError, match="failed on a worker this one met.*boom"):
        server.wait_free()


def test_a_bucket_that_never_lands_fails_its_reader():
    server = _serving(_WIRE, readers=1)
    server.stall_timeout_s = 0.05
    with pytest.raises(RuntimeError, match="did not land"):
        server.bucket(7, 0, 1)
    arena = torch.zeros(8, dtype=torch.uint8)
    slots = [server.try_take(), server.try_take()]
    for index, slot in enumerate(slots):
        server.landed(index, slot, arena[4 * slot : 4 * slot + 4])
    with pytest.raises(RuntimeError, match="none let go"):
        server.wait_free()


def test_the_rdt_worker_server_frees_a_place_when_its_view_is_dropped():
    """On RDT a reader's release is Ray dropping the view it was served."""
    server = engine_mod._RDTWorkerServer()
    server.plan(_WIRE)
    server.register_consumer(7, _WIRE)
    server.begin_sync(1, 1, 1)
    slot = server.try_take()
    server.landed(0, slot, torch.zeros(4, dtype=torch.uint8))
    (sent,) = server.bucket(7, 0, 1)
    assert server.try_take() is None
    del sent
    assert server.try_take() == slot


def _serving_threads(monkeypatch) -> int:
    """How many serving calls a worker runs at once, as `serving_worker`
    declares it to Ray."""
    ray = pytest.importorskip("ray")
    declared: dict = {}

    def remote(**options):
        declared.update(options)
        return lambda cls: cls

    monkeypatch.setattr(ray, "remote", remote)
    engine_mod.serving_worker(type("Proc", (), {}))
    return declared["concurrency_groups"][engine_mod._SERVE_GROUP]


def test_a_reader_that_is_ahead_does_not_block_a_slower_one(monkeypatch):
    """In a tree two deployments pull from one. A serving call waits until
    its bucket lands, so the call of the reader that is ahead must not keep
    the slower reader's call from running: the slower one is what frees the
    place the next bucket needs. With one serving thread neither moves."""
    threads = _serving_threads(monkeypatch)
    wire = [[("w", ((4 * i, 4 * i + 4),))] for i in range(4)]
    fast, slow, places = 7, 9, shared_mod.DEFAULT_NUM_BUFFERS + 1
    server = engine_mod._RDTWorkerServer()
    server.stall_timeout_s = 30.0
    server.plan(wire)
    server.register_consumer(fast, wire)
    server.register_consumer(slow, wire)
    server.begin_sync(1, 2, places)
    arena = torch.zeros(4 * places, dtype=torch.uint8)

    def land(index):  # in a free place, a slice of the arena as in the engine
        slot = server.try_take()
        assert slot is not None
        server.landed(index, slot, arena[4 * slot : 4 * slot + 4])

    for index in range(places):
        land(index)
    serve = ThreadPoolExecutor(threads)  # stands in for Ray's serving threads
    try:
        # the fast reader pulls every bucket that landed and lets go of it
        for index in range(places):
            (sent,) = serve.submit(server.bucket, fast, index, 1).result(timeout=10)
            del sent
        assert server.try_take() is None  # all still held for the slow reader
        # its next bucket has not landed: the call waits
        ahead = serve.submit(server.bucket, fast, places, 1)
        behind = serve.submit(server.bucket, slow, 0, 1)
        (sent,) = behind.result(timeout=10)
        del sent, behind  # the slow reader lets go: a place is free
        land(places)
        (sent,) = ahead.result(timeout=10)
    finally:
        server.fail(RuntimeError("the test is over"))  # ends a call that waits
        serve.shutdown(wait=False)


def test_more_pulls_in_flight_than_a_worker_can_serve_is_refused(monkeypatch):
    """A worker has a serving thread for each pull its readers keep in
    flight, up to a ceiling per reader. A run with re-transmit that asks for
    more is refused at start: with too few threads one reader's waiting call
    holds up another's."""
    most = engine_mod._MAX_READER_BUFFERS
    fleet = dict(num_consumers=2, workers_per_replica=1, retransmit=True)
    _toy_fleet(monkeypatch, num_buffers=most, **fleet)
    with pytest.raises(ValueError, match="pulls in flight per reader"):
        _toy_fleet(monkeypatch, num_buffers=most + 1, **fleet)
    # without re-transmit no worker serves, and the count is free
    _toy_fleet(monkeypatch, num_buffers=most + 1)


def test_a_serving_worker_hands_its_calls_to_the_engines_server(monkeypatch):
    """The two calls another deployment's worker makes on a vLLM worker
    reach the worker server of that worker's engine."""

    class Proc:  # stands in for vLLM's worker process
        pass

    monkeypatch.setattr(engine_mod, "_resolve_actor", lambda name, *_: name)
    first, _ = _two_deployments(monkeypatch)
    first.engine.start_weight_update()
    wire = [b.wire() for b in first.engine._buckets]
    proc = engine_mod._serving_worker_cls(Proc)()
    assert type(proc).__name__ == "Proc"
    # a worker with no weight transfer configured holds no engine
    proc.worker = SimpleNamespace(worker=SimpleNamespace(weight_transfer_engine=None))
    with pytest.raises(RuntimeError, match="no weight transfer engine"):
        proc.register_weight_consumer(1, wire, ("where", None))
    proc.worker.worker.weight_transfer_engine = first.engine
    proc.register_weight_consumer(1, wire, ("where", None))
    serving = first.engine._server
    assert 1 in serving._readers  # it may read here
    assert first.loopback._peers[1] == "where"  # and be pulled from
    serving.begin_sync(1, 1, 3)
    place = first.engine._buckets[0].targets[0]
    serving.landed(0, serving.try_take(), place)
    (sent,) = proc.serve_weight_bucket(1, 0, 1)
    assert sent.data_ptr() == place.data_ptr()


def test_a_failed_sync_leaves_no_partial_fallback(monkeypatch):
    """A sync that fails between a fallback's segments; the next one must
    load that fallback whole again."""
    fleet = _toy_fleet(monkeypatch, buffer_bytes=24)
    get = fleet.loopback.get

    def get_then_fail(handles, targets):
        stagings = [st for b in fleet.engine._buckets for _, st, _ in b.staged]
        if any(st.landed for st in stagings):
            raise RuntimeError("pull failed")
        get(handles, targets)

    fleet.loopback.get = get_then_fail
    with pytest.raises(RuntimeError, match="pull failed"):
        fleet.sync(_checkpoint(_TOY_SHAPES, seed=5), 5)
    with pytest.raises(RuntimeError, match="did not load"):  # a partial update
        fleet.engine.finish_weight_update()
    fleet.loopback.get = get
    _check_equals_cold_start(fleet, _toy_model, _TOY_SHAPES)


# ------------------------------------------------------------ common


@pytest.mark.parametrize(
    "name", ["sharded_common", "sharded_engine", "sharded_trainer"]
)
def test_shared_files_import_no_transport(name):
    """The shared logic serves every transport, one of which runs where Ray
    is not installed: it imports neither Ray nor NIXL nor a transport's file,
    at module level or inside a function."""
    import ast
    import importlib

    module = importlib.import_module(f"vllm.distributed.weight_transfer.{name}")
    with open(module.__file__) as f:
        tree = ast.parse(f.read())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    transport = {
        m
        for m in imported
        if "ray" in m.split(".") or "nixl" in m or "sharded_rdt" in m
    }
    assert not transport


@pytest.mark.parametrize("installed,ok", [("2.56.0", True), ("2.55.1", False)])
def test_ray_version_floor(monkeypatch, installed, ok):
    import importlib.metadata

    from vllm.distributed.weight_transfer import sharded_rdt_trainer

    monkeypatch.setattr(importlib.metadata, "version", lambda pkg: installed)
    if ok:
        sharded_rdt_trainer.check_ray_rdt_version()
    else:
        with pytest.raises(ValueError, match="requires Ray"):
            sharded_rdt_trainer.check_ray_rdt_version()


@pytest.mark.parametrize(
    "alive,replicas,route",
    [
        ([0, 1, 2, 3], 4, [FROM_TRAINER, FROM_TRAINER, 0, 1]),
        ([0, 1, 2], 3, [FROM_TRAINER, FROM_TRAINER, 0]),
        ([0, 1], 2, [FROM_TRAINER, 0]),
        ([0], 1, [FROM_TRAINER]),
        ([0, 2, 3], 4, [FROM_TRAINER, FROM_TRAINER, FROM_TRAINER, 0]),  # 1 is down
        ([], 2, [FROM_TRAINER, FROM_TRAINER]),
    ],
)
def test_two_waves_send_the_second_half_to_the_first(alive, replicas, route):
    """Of the deployments that take part, the first half pull from the
    trainer and the second half from the first, one from each."""
    assert build_route(TWO_WAVES, alive, replicas) == route
    sources = [source for source in route if source != FROM_TRAINER]
    assert len(sources) == len(set(sources))


@pytest.mark.parametrize(
    "alive,replicas,route",
    [
        ([0, 1, 2, 3, 4, 5, 6], 7, [FROM_TRAINER, 0, 0, 1, 1, 2, 2]),
        ([0, 1, 2], 3, [FROM_TRAINER, 0, 0]),
        ([0, 1], 2, [FROM_TRAINER, 0]),
        ([0], 1, [FROM_TRAINER]),
        ([1, 2, 3, 4], 5, [FROM_TRAINER, FROM_TRAINER, 1, 1, 2]),  # 0 is down
        ([], 2, [FROM_TRAINER, FROM_TRAINER]),
    ],
)
def test_a_tree_has_one_source_and_at_most_two_children_each(alive, replicas, route):
    """Of the deployments that take part, the first alone pulls from the
    trainer, and no deployment serves more than two others."""
    assert build_route(TREE, alive, replicas) == route
    children = Counter(source for source in route if source != FROM_TRAINER)
    assert all(count <= 2 for count in children.values())
    assert sum(route[d] == FROM_TRAINER for d in alive) == min(1, len(alive))


@pytest.mark.parametrize(
    "alive,replicas,route",
    [
        ([0, 1, 2, 3], 4, [FROM_TRAINER, 0, 1, 2]),
        ([0, 1], 2, [FROM_TRAINER, 0]),
        ([0], 1, [FROM_TRAINER]),
        ([0, 2, 3], 4, [FROM_TRAINER, FROM_TRAINER, 0, 2]),  # 1 is down
        ([], 2, [FROM_TRAINER, FROM_TRAINER]),
    ],
)
def test_a_ring_sends_each_deployment_to_the_one_before_it(alive, replicas, route):
    """Of the deployments that take part, the first alone pulls from the
    trainer, and each other one from the one before it."""
    assert build_route(RING, alive, replicas) == route
    sources = [source for source in route if source != FROM_TRAINER]
    assert len(sources) == len(set(sources))


def test_gather_units():
    assert gather_units([4, 4, 4, 4], 8) == [0, 0, 1, 1]
    assert gather_units([4, 20, 4], 8) == [0, 1, 2]  # an oversized name alone


@pytest.mark.parametrize(
    "router,expected",
    [
        (ShardedRouter(4, 4), [0, 1, 2, 3]),  # identity
        (ShardedRouter(2, 4), [0, 0, 1, 1]),  # fan-in
        (ShardedRouter(2, 4, workers_per_replica=2), [0, 1, 0, 1]),  # two deployments
    ],
)
def test_router_spreads_consumers(router, expected):
    assert [router.producer_for(c, "w", 0) for c in range(4)] == expected


def test_router_owner_sets_fan_in_and_components():
    assert {ShardedRouter(4, 2).producer_for(0, "w", u) for u in range(4)} == {0, 1}
    r = ShardedRouter(4, 2, [[0, 1], [2, 3], [3]], [0, 1, 2], ["s0", "s1", "e"])
    assert r.producer_for(1, "s0", 0) in (0, 1) and r.producer_for(0, "s1", 0) in (2, 3)
    assert r.producer_for(0, "e", 0) == r.producer_for(1, "e", 5) == 3
    assert r.consumers_of(0) == [0] and r.consumers_of(3) == [0, 1]
    assert r.components() == [0, 0, 2, 2]
    assert len(set(ShardedRouter(3, 1).components())) == 1


@pytest.mark.parametrize(
    "owner_sets,classes,match",
    [([[]], [0], "empty"), ([[0, 5]], [0], "out of range"), ([[0]], [3], "class 3")],
)
def test_router_validate(owner_sets, classes, match):
    with pytest.raises(ValueError, match=match):
        ShardedRouter(2, 1, owner_sets, classes, ["w"])
    with pytest.raises(ValueError, match="uniform"):
        ShardedRouter(2, 3, workers_per_replica=2)
