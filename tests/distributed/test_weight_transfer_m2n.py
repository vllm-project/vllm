# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the NCCL M2N weight transfer backend.

These cover how a transfer is *described* — layout encoding, whole-plan
validation, and the vLLM-owned source contract. The transfer itself needs the
M2N runtime and multiple GPUs, so it is exercised separately.
"""

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import timedelta
from functools import cached_property, partial
from math import prod
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import pybase64 as base64
import pytest
import ray
import torch

from vllm.config import VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.utils import StatelessProcessGroup
from vllm.distributed.weight_transfer import (
    ModuleSource,
    ParamMeta,
    Replicate,
    Shard,
    WeightSource,
    WeightTransferEngineFactory,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.m2n_common import (
    M2N_WIRE_SCHEMA_VERSION,
    REPLICATE,
    REPLICATED,
    M2NAgreementRejected,
    M2NLayout,
    M2NMesh,
    M2NParamMeta,
    M2NWireParam,
    agree_destination_layouts,
    build_m2n_param_routes,
    build_m2n_transfer_routes,
    candidate_layouts,
    check_complete_plan_agreement,
    check_data_plane_agreement,
    check_plan_limits,
    check_runtime_ready_agreement,
    check_source_plan_agreement,
    complete_plan_digest,
    create_m2n_communicator,
    decode_route_unique_ids,
    expected_local_shape,
    m2n_issue_order,
    m2n_param_meta,
    resolve_layout,
    source_plan_digest,
    validate_transfer_plan,
)
from vllm.distributed.weight_transfer.m2n_engine import (
    M2NWeightTransferEngine,
    M2NWeightTransferInitInfo,
    M2NWeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.m2n_layout import (
    M2NDestination,
    accepted_layouts,
    plan_destination,
)
from vllm.distributed.weight_transfer.m2n_trainer import (
    M2NTrainerInitInfo,
    M2NTrainerWeightTransferEngine,
)
from vllm.distributed.weight_transfer.nccl_common import (
    stateless_init_metadata_group,
)
from vllm.model_executor.model_loader.reload import lifecycle
from vllm.model_executor.model_loader.reload.direct import (
    direct_reload_active,
    record_checkpoint_layout,
    track_loaded_params,
)
from vllm.model_executor.model_loader.reload.plan import Entry, LoadPlan
from vllm.model_executor.model_loader.reload.trace import TraceTensor
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port


@pytest.mark.parametrize(
    "engine_type,group_attribute",
    [
        (M2NWeightTransferEngine, "_model_update_groups"),
        (M2NTrainerWeightTransferEngine, "_route_communicators"),
    ],
)
def test_shutdown_releases_resources_once(monkeypatch, engine_type, group_attribute):
    engine = object.__new__(engine_type)
    handle = Mock()
    engine._handle = handle
    group = Mock()
    engine._route_streams = {}
    engine._model_update_groups = {0: group}
    engine._route_communicators = {0: group}
    synchronize = Mock()
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)

    engine._metadata_group = Mock()
    if engine_type is M2NWeightTransferEngine:
        engine._parameter_destinations = [Mock()]
    else:
        engine._dst_layouts = [M2NLayout(M2NMesh((1, 1), 1), REPLICATED)]

    engine.shutdown()
    engine.shutdown()

    synchronize.assert_called_once_with()
    handle.destroy.assert_called_once_with()
    group.abort.assert_called_once_with()
    group.destroy.assert_not_called()
    assert engine._handle is None
    assert getattr(engine, group_attribute) == {}
    assert engine._metadata_group is None
    if engine_type is M2NWeightTransferEngine:
        assert engine._parameter_destinations == []
    else:
        assert engine._dst_layouts is None


@pytest.mark.parametrize(
    "engine_type,group_attribute",
    [
        (M2NWeightTransferEngine, "_model_update_groups"),
        (M2NTrainerWeightTransferEngine, "_route_communicators"),
    ],
)
@pytest.mark.parametrize("failure", ["synchronize", "handle"])
def test_shutdown_attempts_all_cleanup_after_failure(
    monkeypatch, engine_type, group_attribute, failure
):
    engine = object.__new__(engine_type)
    handle = Mock()
    group = Mock()
    engine._handle = handle
    engine._route_streams = {}
    engine._model_update_groups = {0: group}
    engine._route_communicators = {0: group}
    engine._metadata_group = Mock()

    synchronize = Mock()
    if failure == "synchronize":
        synchronize.side_effect = RuntimeError("synchronize failed")
    else:
        handle.destroy.side_effect = RuntimeError("handle destroy failed")
    monkeypatch.setattr(torch.accelerator, "synchronize", synchronize)

    with pytest.raises(RuntimeError, match=failure):
        engine.shutdown()

    synchronize.assert_called_once_with()
    handle.destroy.assert_called_once_with()
    group.abort.assert_called_once_with()
    assert engine._handle is None
    assert getattr(engine, group_attribute) == {}
    assert engine._metadata_group is None

    engine.shutdown()
    synchronize.assert_called_once_with()
    handle.destroy.assert_called_once_with()
    group.abort.assert_called_once_with()


class _Shard(torch.Tensor):
    """A CPU tensor that records the streams it was handed to, since the tests
    run `_send` against a mocked stream."""

    def record_stream(self, stream):
        self.__dict__.setdefault("recorded", []).append(stream)


def _shard(shape=(4,), dtype=torch.float32):
    return torch.zeros(shape, dtype=dtype).as_subclass(_Shard)


class _StaticSource(WeightSource):
    def __init__(self, metadata, values):
        self._metadata = metadata
        self._values = values

    @cached_property
    def metadata(self):
        return list(self._metadata)

    def iter_local(self):
        yield from self._values


def _fake_m2n():
    return SimpleNamespace(
        Mesh=lambda dims, start_rank=0: (tuple(dims), start_rank),
        Replicate=lambda: REPLICATE,
        Shard=lambda dim: dim,
        reshard=Mock(),
    )


class TestLayout:
    def test_replicated_splits_nothing(self):
        """A replicated tensor imposes no divisibility constraint. The shape
        dims are deliberately coprime with the mesh size: a layout that actually
        split the tensor would reject them."""
        mesh = M2NMesh((2, 2), start_rank=1)

        resolved_mesh, placements = resolve_layout(mesh, REPLICATED)
        assert resolved_mesh.dims == (4, 1)
        assert placements == (REPLICATE, 0)

    def test_replicated_keeps_the_same_ranks(self):
        """Replication re-factors the mesh to get a size-1 axis for its no-op
        shard. That is only sound if it still covers exactly the same GPUs."""
        mesh = M2NMesh((2, 3), start_rank=4)
        resolved_mesh, _ = resolve_layout(mesh, REPLICATED)
        assert resolved_mesh.size == mesh.size
        assert resolved_mesh.start_rank == mesh.start_rank

    def test_sharded_keeps_its_own_factorization(self):
        """Rank order decides who owns which shard, so a sharded tensor must
        not be re-factored the way a replicated one is."""
        mesh = M2NMesh((2, 3), start_rank=4)
        resolved_mesh, placements = resolve_layout(mesh, (REPLICATE, 0))
        assert resolved_mesh == mesh
        assert placements == (REPLICATE, 0)

    @pytest.mark.parametrize(
        ("placements", "match"),
        [((REPLICATE, 1), "tensor dim 1"), ((REPLICATE, 0), "divide evenly")],
    )
    def test_layout_validation_always_returns_shape_or_raises(self, placements, match):
        meta = M2NParamMeta(
            "w",
            torch.float32,
            (5,),
            M2NLayout(M2NMesh((1, 2), 0), placements),
        )

        with pytest.raises(ValueError, match=match):
            expected_local_shape(meta)

    def test_cross_sharded_fanout_over_capacity_is_rejected(self):
        src = (M2NMesh((1, 2), 0), (REPLICATE, 0))
        dst = (M2NMesh((1, 65), 2), (REPLICATE, 1))

        with pytest.raises(ValueError, match=r"parameter 'w'.*MAX_TARGETS=64"):
            check_plan_limits(src, dst, "w", (2, 65))


class TestSourceLayout:
    def test_declared_layout_converts_to_an_m2n_layout(self):
        """A base `ParamMeta` layout gains m2n's size-1 second axis; an
        unowned parameter is replicated over every trainer rank."""
        meta = ParamMeta(
            "w", torch.float32, (4, 4), owners=(0, 1), placements=(Shard(1),)
        )
        assert m2n_param_meta(meta, 2).source_layout == M2NLayout(
            M2NMesh((2, 1), 0), (1, REPLICATE)
        )
        plain = ParamMeta("b", torch.float32, (4,))
        assert m2n_param_meta(plain, 2).source_layout == M2NLayout(
            M2NMesh((2, 1), 0), REPLICATED
        )

    def test_partitioned_owners_use_their_own_mesh(self):
        meta = ParamMeta("w", torch.float32, (4,), owners=(1,))
        assert m2n_param_meta(meta, 2).source_layout == M2NLayout(
            M2NMesh((1, 1), 0), REPLICATED
        )
        with pytest.raises(ValueError, match="outside the trainer ranks"):
            m2n_param_meta(meta, 1)

    def test_trainer_boundary_rejects_duplicate_names(self):
        meta = ParamMeta("w", torch.float32, (4,))
        source = _StaticSource([meta, meta], [])
        engine = M2NTrainerWeightTransferEngine(
            client=Mock(), source=source, is_sender=False
        )

        with pytest.raises(ValueError, match="duplicate parameter 'w'"):
            engine._prepare_source_plan(source, num_trainer_ranks=1)

    @pytest.mark.parametrize(
        ("dtype", "shape"),
        [(torch.complex64, (4,)), (torch.float32, (2, 2, 2, 2))],
    )
    def test_transport_capabilities_rejected_during_initialization(self, dtype, shape):
        source = _StaticSource([ParamMeta("w", dtype, shape)], [])
        engine = M2NTrainerWeightTransferEngine(
            client=Mock(), source=source, is_sender=False
        )

        with pytest.raises(ValueError, match=r"parameter 'w'.*(dtype|rank)"):
            engine._prepare_source_plan(source, num_trainer_ranks=1)

    def test_uneven_shards_rejected_during_initialization(self):
        meta = ParamMeta(
            "w", torch.float32, (5,), owners=(0, 1), placements=(Shard(0),)
        )
        source = _StaticSource([meta], [])
        engine = M2NTrainerWeightTransferEngine(
            client=Mock(), source=source, is_sender=False
        )

        with pytest.raises(ValueError, match=r"parameter 'w'.*divide evenly"):
            engine._prepare_source_plan(source, num_trainer_ranks=2)


class TestSourceRoutes:
    @staticmethod
    def _params(owners=((2, 0), (3,), (2, 0))):
        return [
            M2NWireParam(
                f"w{index}",
                "float32",
                (4, 4),
                (1, len(ranks)),
                (REPLICATE, index % 2),
                owners=ranks,
            )
            for index, ranks in enumerate(owners)
        ]

    def test_routes_preserve_owner_order_and_parameter_meshes(self):
        params = self._params()
        params[2] = replace(
            params[2], src_mesh_dims=(2, 1), src_placements=(1, REPLICATE)
        )
        routes = build_m2n_transfer_routes(
            params, num_trainer_ranks=4, world_size=6, dst_mesh_dims=(1, 2)
        )
        assert [route.members for route in routes] == [(2, 0, 4, 5), (3, 4, 5)]
        assert [route.param_indices for route in routes] == [(0, 2), (1,)]
        assert [route.dst_mesh.start_rank for route in routes] == [2, 1]
        assert build_m2n_param_routes(routes, 3) == (0, 1, 0)
        assert M2NWireParam.from_dict(params[0].to_dict()) == params[0]
        assert M2NWireParam.from_dict(params[2].to_dict()) == params[2]
        assert source_plan_digest(params) != source_plan_digest(
            [replace(params[0], owners=(0, 2)), *params[1:]]
        )

    def test_empty_manifest_keeps_one_legacy_communicator(self):
        routes = build_m2n_transfer_routes(
            [], num_trainer_ranks=2, world_size=3, dst_mesh_dims=(1, 1)
        )
        assert len(routes) == 1
        assert routes[0].members == (0, 1, 2)
        assert routes[0].param_indices == ()

    @pytest.mark.parametrize("owners", [((0, 1), (1, 2)), ((0, 1), (1, 0)), ((4,),)])
    def test_overlapping_or_out_of_range_owners_are_rejected(self, owners):
        with pytest.raises(ValueError, match="overlap|outside"):
            build_m2n_transfer_routes(
                self._params(owners),
                num_trainer_ranks=4,
                world_size=6,
                dst_mesh_dims=(1, 2),
            )

    def test_group_mesh_must_cover_its_owners(self):
        params = self._params()
        with pytest.raises(ValueError, match="cover its owners"):
            build_m2n_transfer_routes(
                [replace(params[0], src_mesh_dims=(1, 1))],
                num_trainer_ranks=4,
                world_size=6,
                dst_mesh_dims=(1, 2),
            )

    @pytest.mark.parametrize("owners", [[], [0, 0], [-1], [True]])
    def test_malformed_wire_owners_are_rejected(self, owners):
        record = self._params()[0].to_dict()
        record["owners"] = owners
        with pytest.raises(ValueError, match="source owners"):
            M2NWireParam.from_dict(record)

    def test_issue_order_holds_one_ordered_parameter_per_route(self):
        # Stage 0 = 0..3 with a late fallback 3; stage 1 = 4..7 with 4 and 6.
        routes = build_m2n_transfer_routes(
            self._params(((0,),) * 4 + ((1,),) * 4),
            num_trainer_ranks=2,
            world_size=3,
            dst_mesh_dims=(1, 1),
        )
        order = m2n_issue_order(routes, {3, 4, 6}, range(8))
        # Stage 1 passes its held fallback 4 but waits at 6 until 3 and 4 are
        # consumed in manifest order.
        assert order == [0, 4, 1, 5, 2, 3, 6, 7]
        assert m2n_issue_order(routes, set(), range(2, 6)) == [2, 4, 3, 5]


class TestPreflightAgreement:
    def test_source_error_is_reported_before_data_plane(self):
        group = Mock(world_size=2)
        group.all_gather_obj.return_value = [
            {
                "phase": "source",
                "digest": None,
                "declared_digest": None,
                "error": "ValueError: bad local manifest",
            },
            {
                "phase": "source",
                "digest": None,
                "declared_digest": None,
                "error": "ValueError: bad local manifest",
            },
        ]

        with pytest.raises(RuntimeError, match="bad local manifest"):
            check_source_plan_agreement(
                group, [], local_error="ValueError: bad local manifest"
            )

    def test_data_plane_identity_must_match(self):
        group = Mock(world_size=2)
        routes = build_m2n_transfer_routes(
            [], num_trainer_ranks=1, world_size=2, dst_mesh_dims=(1, 1)
        )

        def gather(envelope):
            peer = dict(envelope)
            peer["routes"] = [{"mode": "uid", "uid_digest": "different"}]
            return [envelope, peer]

        group.all_gather_obj.side_effect = gather
        with pytest.raises(RuntimeError, match="data-plane identity disagrees"):
            check_data_plane_agreement(group, [None], routes=routes)

    def test_mismatched_route_membership_is_rejected_on_all_ranks(self):
        store = torch.distributed.HashStore()
        store.set_timeout(timedelta(seconds=5))
        params = [
            M2NWireParam(name, "float32", (4,), (1, 1), None, owners=(rank,))
            for rank, name in enumerate(("a", "b"))
        ]

        def preflight(rank):
            group = StatelessProcessGroup(rank, 5, store)
            trainers = 3 if rank == 1 else 2
            routes = build_m2n_transfer_routes(
                params,
                num_trainer_ranks=trainers,
                world_size=5,
                dst_mesh_dims=(5 - trainers, 1),
            )
            check_source_plan_agreement(group, params)
            check_data_plane_agreement(group, (None, None), routes=routes)

        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(preflight, rank) for rank in range(5)]
            for future in futures:
                with pytest.raises(RuntimeError, match="route membership disagrees"):
                    future.result(timeout=10)

    def test_runtime_error_is_shared_before_nccl4py(self):
        group = Mock(world_size=2)
        group.all_gather_obj.return_value = [
            {"phase": "runtime_ready", "error": None},
            {"phase": "runtime_ready", "error": "ImportError: no nccl_m2n"},
        ]

        with pytest.raises(RuntimeError, match="no nccl_m2n"):
            check_runtime_ready_agreement(group, None)

    def test_complete_plan_error_is_shared_before_first_reshard(self):
        group = Mock(world_size=2)
        group.all_gather_obj.return_value = [
            {"phase": "complete_plan", "digest": "same", "error": None, "ordered": []},
            {
                "phase": "complete_plan",
                "digest": None,
                "error": "ValueError: bad destination",
                "ordered": [],
            },
        ]

        with pytest.raises(RuntimeError, match="bad destination"):
            check_complete_plan_agreement(
                group,
                "source",
                [M2NLayout(M2NMesh((1, 1), 1), REPLICATED)],
            )

    def test_complete_plan_digest_must_match(self):
        group = Mock(world_size=2)
        layout = M2NLayout(M2NMesh((2, 2), 1), (REPLICATE, 0))
        peer_layout = M2NLayout(M2NMesh((1, 4), 1), layout.placements)

        def gather(envelope):
            peer = dict(envelope, digest=complete_plan_digest("source", [peer_layout]))
            return [envelope, peer]

        group.all_gather_obj.side_effect = gather
        with pytest.raises(RuntimeError, match="complete-plan digest disagrees"):
            check_complete_plan_agreement(group, "source", [layout])


class TestWireTypes:
    @staticmethod
    def _param(
        name="w",
        dtype_name="bfloat16",
        shape=(16, 16),
        src_mesh_dims=(1, 1),
        src_placements=None,
    ):
        return M2NWireParam(
            name=name,
            dtype_name=dtype_name,
            shape=shape,
            src_mesh_dims=src_mesh_dims,
            src_placements=src_placements,
        )

    def _init_info(self, **overrides):
        param = self._param()
        fields: dict[str, Any] = dict(
            schema_version=M2N_WIRE_SCHEMA_VERSION,
            master_address="127.0.0.1",
            master_port=1234,
            rank_offset=1,
            world_size=3,
            dst_mesh_dims=[2, 1],
            source_digest=source_plan_digest([param]),
            params=[param.to_dict()],
        )
        fields.update(overrides)
        if "params" in overrides and "source_digest" not in overrides:
            params = [M2NWireParam.from_dict(value) for value in fields["params"]]
            fields["source_digest"] = source_plan_digest(params)
        return M2NWeightTransferInitInfo(**fields)

    def test_accepts_a_consistent_plan(self):
        assert [param.name for param in self._init_info().parse_wire_params()] == ["w"]

    def test_route_unique_ids_need_one_distinct_id_per_route(self):
        ids = (bytes(128), bytes([1]) * 128)
        encoded = [base64.b64encode(value).decode() for value in ids]
        assert decode_route_unique_ids(encoded, 2) == ids
        assert decode_route_unique_ids(None, 2) == (None, None)
        with pytest.raises(ValueError, match="one per transfer route"):
            decode_route_unique_ids(encoded, 1)
        with pytest.raises(ValueError, match="distinct"):
            decode_route_unique_ids([encoded[0]] * 2, 2)

    def test_m2n_communicator_uses_nccl4py_uid_under_unpinned_env(self, monkeypatch):
        nccl = Mock()
        group = Mock(rank=1, world_size=3)
        unique_id = object()
        communicator = object()
        nccl.UniqueId.from_bytes.return_value = unique_id
        active = False

        @contextmanager
        def unpinned():
            nonlocal active
            active = True
            try:
                yield
            finally:
                active = False

        def init(**kwargs):
            assert active
            assert kwargs == {"nranks": 3, "rank": 1, "unique_id": unique_id}
            return communicator

        nccl.Communicator.init.side_effect = init
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_common.unpinned_nccl_env",
            unpinned,
        )

        result = create_m2n_communicator(nccl, group, b"shared-id", range(3))

        assert result is communicator
        nccl.UniqueId.from_bytes.assert_called_once_with(b"shared-id")
        nccl.Communicator.init.assert_called_once_with(
            nranks=3, rank=1, unique_id=unique_id
        )
        group.broadcast_obj.assert_not_called()

    @pytest.mark.parametrize(
        "mutation",
        [
            lambda value: value.pop("shape"),
            lambda value: value.update(extra="field"),
            lambda value: value.update(src_mesh_dims=[1]),
            lambda value: value.update(src_placements=[0, 1]),
        ],
    )
    def test_malformed_wire_parameter_rejected(self, mutation):
        value = self._param().to_dict()
        mutation(value)
        with pytest.raises((TypeError, ValueError)):
            M2NWireParam.from_dict(value)

    def test_source_digest_authenticates_ordered_plan(self):
        params = [self._param("a"), self._param("b")]
        info = self._init_info(
            params=[param.to_dict() for param in params],
            source_digest=source_plan_digest(list(reversed(params))),
        )
        with pytest.raises(ValueError, match="source digest"):
            info.parse_wire_params()

    @pytest.fixture
    def worker_init_env(self, monkeypatch):
        metadata_group = Mock(rank=1, world_size=3)
        metadata_group.all_gather_obj.side_effect = lambda envelope: [envelope] * 3
        init_metadata = Mock(return_value=metadata_group)
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_engine.worker_init_metadata_group",
            init_metadata,
        )
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_engine.import_m2n", Mock()
        )
        handle = Mock()
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_engine.prepare_m2n_local_runtime",
            Mock(return_value=(Mock(), 0, handle)),
        )
        communicator = Mock()
        make_communicator = Mock(return_value=communicator)
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_engine.create_m2n_communicator",
            make_communicator,
        )
        monkeypatch.setattr(torch.cuda, "Stream", Mock())
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        vllm_config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=2))
        model = _ReceiveModel()
        _record_model(model, [("w", torch.zeros(4))])
        engine = M2NWeightTransferEngine(
            WeightTransferConfig(backend="nccl_m2n"),
            vllm_config,
            torch.device("cpu"),
            model,
        )
        return SimpleNamespace(
            engine=engine,
            metadata_group=metadata_group,
            init_metadata=init_metadata,
            handle=handle,
            communicator=communicator,
            make_communicator=make_communicator,
        )

    def test_trainer_disagreement_is_rejected_before_nccl4py(self, worker_init_env):
        group = worker_init_env.metadata_group

        def gather(envelope):
            peer = dict(envelope)
            peer["digest"] = "different"
            return [envelope, peer, envelope]

        group.all_gather_obj.side_effect = gather
        with pytest.raises(RuntimeError, match="source digest disagrees"):
            worker_init_env.engine.init_transfer_engine(self._init_info())

        worker_init_env.make_communicator.assert_not_called()

    def test_worker_rejects_active_reinit_but_allows_init_after_shutdown(
        self, monkeypatch, worker_init_env
    ):
        engine = worker_init_env.engine
        old_handle = Mock()
        old_group = Mock()
        engine._handle = old_handle
        engine._model_update_groups = {0: old_group}

        with pytest.raises(RuntimeError, match="already initialized"):
            engine.init_transfer_engine(self._init_info(params=[]))
        worker_init_env.init_metadata.assert_not_called()

        monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
        engine.shutdown()

        engine.init_transfer_engine(self._init_info(worker_rank_offset=2))

        assert engine._handle is worker_init_env.handle
        assert engine._model_update_groups == {0: worker_init_env.communicator}
        assert worker_init_env.init_metadata.call_args.args[0].rank_offset == 2
        assert engine._dst_mesh.start_rank == 1

    def test_partial_worker_initialization_releases_transport_resources(
        self, worker_init_env
    ):
        def gather(envelope):
            if envelope["phase"] == "runtime_ready":
                return [dict(envelope, error="late init failure"), envelope, envelope]
            return [envelope] * 3

        worker_init_env.metadata_group.all_gather_obj.side_effect = gather
        with pytest.raises(RuntimeError, match="late init failure"):
            worker_init_env.engine.init_transfer_engine(self._init_info())

        worker_init_env.make_communicator.assert_not_called()
        worker_init_env.handle.destroy.assert_called_once_with()

    @pytest.mark.parametrize("failure", [None, "trainer", "names"])
    def test_first_update_agrees_destinations_once(
        self, monkeypatch, worker_init_env, failure
    ):
        """The first update agrees the plan once; any rejection releases every
        rank's transport."""
        engine = worker_init_env.engine
        phases = []

        def gather(envelope):
            phases.append(envelope["phase"])
            if envelope["phase"] == "destination":
                return [dict(envelope, masks=None), envelope, envelope]
            if envelope["phase"] == "complete_plan" and failure == "trainer":
                trainer = dict(envelope, digest=None, error="trainer rejected")
                return [trainer, envelope, envelope]
            return [envelope] * 3

        worker_init_env.metadata_group.all_gather_obj.side_effect = gather
        param = self._param(dtype_name="float32", shape=(4,))
        engine.init_transfer_engine(self._init_info(params=[param.to_dict()]))
        assert not direct_reload_active(engine.model)

        reshard = Mock()
        monkeypatch.setattr(engine, "_reshard", reshard)
        monkeypatch.setattr(torch.accelerator, "current_stream", Mock())
        monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
        engine.start_weight_update()
        update = M2NWeightTransferUpdateInfo(names=["w"])
        if failure is not None:
            match = "trainer rejected"
            if failure == "names":
                update = M2NWeightTransferUpdateInfo(names=["w", "unknown"])
                match = "'unknown' was not declared"
            with pytest.raises(M2NAgreementRejected, match=match):
                engine.receive_weights(update)
            assert engine._handle is None and engine._plan is None
            worker_init_env.communicator.abort.assert_called_once_with()
            assert direct_reload_active(engine.model)
            return
        engine.receive_weights(update)
        engine.start_weight_update()
        engine.receive_weights(update)
        assert phases.count("complete_plan") == 1
        assert reshard.call_count == 2

    def test_destination_mesh_must_cover_the_workers(self):
        """The trainer declares the inference mesh, so one that does not cover
        the workers is a config error — and it has to fail the init RPC, since
        a mismatched mesh would otherwise surface as a hung collective."""
        with pytest.raises(ValueError, match="dst_mesh_dims"):
            self._init_info(dst_mesh_dims=[3, 1])  # 3 != the 2 workers

    def test_world_must_hold_a_trainer_and_a_worker(self):
        with pytest.raises(ValueError, match="rank_offset"):
            self._init_info(rank_offset=3, world_size=3)

    @pytest.mark.parametrize("dtype_name", ["not_a_dtype", "Tensor"])
    def test_invalid_dtype_name_names_parameter(self, dtype_name):
        engine = object.__new__(M2NWeightTransferEngine)
        param = self._param(dtype_name=dtype_name)

        with pytest.raises(ValueError, match=r"parameter 'w'.*dtype"):
            engine._prepare_source_plan((param,))

    @pytest.mark.parametrize("placement", [(REPLICATE, 1), REPLICATED])
    def test_fan_in_over_capacity_is_rejected(self, placement):
        source = M2NLayout(M2NMesh((1, 32), 0), (REPLICATE, 0))
        meta = M2NParamMeta("w", torch.float32, (32, 8), source)
        with pytest.raises(ValueError, match=r"parameter 'w'.*MAX_SOURCES=16"):
            validate_transfer_plan([meta], [M2NLayout(M2NMesh((1, 4), 32), placement)])

    def test_update_preflights_all_names_before_reshard(self, monkeypatch):
        engine = object.__new__(M2NWeightTransferEngine)
        engine._handle = Mock()
        engine._model_update_groups = {0: object()}
        engine._index = {"valid": 0}
        engine._plan = object()  # later updates reject locally
        engine._metas = [
            M2NParamMeta(
                "valid",
                torch.float32,
                (4,),
                M2NLayout(M2NMesh((1, 1), 0), REPLICATED),
            )
        ]
        reshard = Mock()
        monkeypatch.setattr(engine, "_reshard", reshard)

        with pytest.raises(ValueError, match=r"parameter 'unknown'"):
            engine.receive_weights(
                M2NWeightTransferUpdateInfo(names=["valid", "unknown"])
            )

        reshard.assert_not_called()

    def test_fallback_tensors_share_one_load_weights_invocation(self, monkeypatch):
        class CoupledModel:
            def __init__(self):
                self.calls = 0
                self.loaded = []

            def load_weights(self, weights):
                self.calls += 1
                received = list(weights)
                if [name for name, _ in received] == ["pair.weight", "pair.scale"]:
                    self.loaded = [(name, tensor.clone()) for name, tensor in received]

        model = CoupledModel()
        direct = torch.zeros(1)
        engine = object.__new__(M2NWeightTransferEngine)
        engine._handle = object()
        engine.device = torch.device("cpu")
        engine.model = model
        engine._index = {"pair.weight": 0, "direct": 1, "pair.scale": 2}
        engine._metas = [
            M2NParamMeta(
                name,
                torch.float32,
                (2,) if name == "direct" else (1,),
                M2NLayout(M2NMesh((2, 1), 0), REPLICATED),
            )
            for name in engine._index
        ]
        full = M2NLayout(M2NMesh((4, 1), 3), REPLICATED)
        sharded = M2NLayout(M2NMesh((2, 2), 3), (REPLICATE, 0))
        engine._parameter_destinations = [
            M2NDestination("fallback", full),
            M2NDestination("direct", sharded, tensor=direct),
            M2NDestination("fallback", full),
        ]
        engine._plan = LoadPlan(
            entries={"direct": Entry("direct", (1,), torch.float32, (), ())},
            dests={},
        )
        engine._next_parameter_index = 0
        params = [
            M2NWireParam(meta.name, "float32", meta.shape, (2, 1), None, owners=(1, 2))
            for meta in engine._metas
        ]
        engine._routes = build_m2n_transfer_routes(
            params, num_trainer_ranks=3, world_size=7, dst_mesh_dims=(4, 1)
        )
        engine._param_routes = (0, 0, 0)
        engine._ordered = frozenset({0, 2})
        engine._staging, engine._staging_bytes = {}, {}
        for destination in engine._parameter_destinations:
            destination.shape = (1,)
        receives = []

        def reshard(comm, stream, mesh, meta, placements, buffer):
            receives.append((comm, meta.name, mesh, placements))
            buffer.fill_(len(receives))

        monkeypatch.setattr(engine, "_reshard", reshard)
        stream = Mock()
        monkeypatch.setattr(torch.accelerator, "current_stream", lambda: stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
        event = Mock()
        monkeypatch.setattr(torch.cuda, "Event", lambda: event)
        engine._route_streams = {0: stream}
        comm = object()
        engine._model_update_groups = {0: comm}

        engine.receive_weights(
            M2NWeightTransferUpdateInfo(names=["pair.weight", "direct", "pair.scale"])
        )

        assert model.calls == 1
        assert [name for name, _ in model.loaded] == ["pair.weight", "pair.scale"]
        assert [tensor.item() for _, tensor in model.loaded] == [1, 3]
        assert direct.item() == 2
        assert receives == [
            (comm, "pair.weight", M2NMesh((4, 1), 2), REPLICATED),
            (comm, "direct", M2NMesh((2, 2), 2), (REPLICATE, 0)),
            (comm, "pair.scale", M2NMesh((4, 1), 2), REPLICATED),
        ]
        assert event.synchronize.call_count == 2

    def test_trainer_rank_must_be_a_trainer_rank(self):
        """A trainer rank must fall within the trainer portion of the group."""
        with pytest.raises(ValueError, match="num_trainer_ranks"):
            M2NTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=1234,
                world_size=4,
                num_trainer_ranks=2,
                rank=2,
            )

    def test_trainer_destination_mesh_must_cover_the_workers(self):
        """The destination mesh must include every inference worker."""
        with pytest.raises(ValueError, match="dst_mesh_dims"):
            M2NTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=1234,
                world_size=6,
                num_trainer_ranks=2,
                dst_mesh_dims=(3, 1),  # 3 != the 4 inference workers
                rank=0,
            )

    def test_destination_mesh_defaults_to_flat(self):
        """A replicated destination does not care how the mesh is factored, so
        callers that do not shard it need not supply one."""
        info = M2NTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=1234,
            world_size=6,
            num_trainer_ranks=2,
            rank=0,
        )
        assert info.destination_mesh_dims == (4, 1)

    def test_automatic_destination_mesh_rejects_fixed_dims(self):
        with pytest.raises(ValueError, match="cannot be combined"):
            M2NTrainerInitInfo(
                master_address="127.0.0.1",
                master_port=1234,
                world_size=5,
                rank=0,
                dst_mesh_dims=(2, 2),
                auto_dst_mesh=True,
            )

    def test_sender_is_trainer_rank_zero(self):
        """Trainer rank 0 drives the inference control plane."""
        info = M2NTrainerInitInfo(
            master_address="127.0.0.1", master_port=1234, world_size=4, rank=0
        )
        assert info.is_sender


def test_metadata_group_receives_reserved_socket(monkeypatch):
    reservation = Mock()
    create = Mock(return_value=Mock())
    monkeypatch.setattr("vllm.distributed.utils.StatelessProcessGroup.create", create)

    stateless_init_metadata_group(
        "127.0.0.1",
        1234,
        rank=0,
        world_size=2,
        listen_socket=reservation,
    )

    create.assert_called_once_with(
        host="127.0.0.1",
        port=1234,
        rank=0,
        world_size=2,
        listen_socket=reservation,
    )


class TestTrainerSourceContract:
    @staticmethod
    def _meta(name="weight"):
        return ParamMeta(name, torch.float32, (4,))

    @staticmethod
    def _engine(source, rank=0, trainers=1, workers=1):
        engine = M2NTrainerWeightTransferEngine(
            client=Mock(), source=source, is_sender=False, rank=rank
        )
        engine._m2n = _fake_m2n()
        engine._handle = Mock()
        engine._prepare_source_plan(source, num_trainer_ranks=trainers)
        engine._dst_mesh = M2NMesh((workers, 1), trainers)
        engine._dst_layouts = [M2NLayout(engine._dst_mesh, REPLICATED)] * len(
            engine._metas
        )
        engine._routes = build_m2n_transfer_routes(
            engine._wire_params,
            num_trainer_ranks=trainers,
            world_size=trainers + workers,
            dst_mesh_dims=engine._dst_mesh.dims,
        )
        joined = [
            index
            for index, route in enumerate(engine._routes)
            if rank in route.source_ranks
        ]
        engine._route_communicators = {index: Mock(comm=1) for index in joined}
        engine._route_streams = {index: Mock() for index in joined}
        if not joined:
            engine._handle = None
        return engine

    def test_partial_trainer_initialization_releases_transport_resources(
        self, monkeypatch
    ):
        metadata_group = Mock(rank=0, world_size=2)
        metadata_group.all_gather_obj.side_effect = lambda envelope: [envelope] * 2
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_trainer."
            "stateless_init_metadata_group",
            Mock(return_value=metadata_group),
        )
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_trainer.import_m2n", Mock()
        )
        handle = Mock()
        nccl = Mock()
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_trainer.prepare_m2n_local_runtime",
            Mock(return_value=(nccl, 0, handle)),
        )
        communicator = Mock()
        monkeypatch.setattr(
            "vllm.distributed.weight_transfer.m2n_trainer.create_m2n_communicator",
            Mock(return_value=communicator),
        )
        monkeypatch.setattr(torch.cuda, "Stream", Mock())
        source = _StaticSource([self._meta()], [])
        client = Mock()
        client.init_weight_transfer_engine.side_effect = RuntimeError(
            "worker init failed"
        )
        engine = M2NTrainerWeightTransferEngine(
            client=client, source=source, is_sender=True
        )
        init_info = M2NTrainerInitInfo(
            rank=0,
            master_address="127.0.0.1",
            master_port=1234,
            world_size=2,
        )

        with pytest.raises(RuntimeError, match="worker init failed"):
            engine._initialize(init_info, source)

        communicator.abort.assert_called_once_with()
        communicator.destroy.assert_not_called()
        handle.destroy.assert_called_once_with()
        assert engine._route_communicators == {}
        assert engine._handle is None

    @pytest.mark.parametrize(
        "failure", ["init", "start", "transfer", "peer", "finish", "finish_once"]
    )
    def test_trainers_agree_retry_and_transport_reuse(self, failure):
        source = _StaticSource([replace(self._meta(), owners=(1,))], [])
        store = torch.distributed.HashStore()
        store.set_timeout(timedelta(seconds=5))
        trainers = 3 if failure == "peer" else 2
        engines = [
            self._engine(source, rank=rank, trainers=trainers)
            for rank in range(trainers)
        ]
        for rank, engine in enumerate(engines):
            engine.is_sender = rank == 0
            engine._metadata_group = StatelessProcessGroup(rank, trainers, store)
            engine._num_trainer_ranks = trainers
            engine._send = Mock()
        sender = engines[0]
        if failure == "init":
            init_result: Future[None] = Future()
            init_result.set_exception(RuntimeError("init failed"))
        elif failure == "start":
            sender.client.start_weight_update.side_effect = RuntimeError("start failed")
        elif failure == "transfer":
            sender._send.side_effect = RuntimeError("transfer failed")
        elif failure == "peer":
            released = threading.Event()
            stalled = threading.Event()

            def stall():
                stalled.set()
                assert released.wait(20)

            def fail():
                assert stalled.wait(10)
                raise RuntimeError("peer failed before sending")

            engines[1]._send.side_effect = stall
            engines[2]._send.side_effect = fail
            sender.client.update_weights.side_effect = lambda _: released.wait(20)
        else:
            sender.client.finish_weight_update.side_effect = (
                [RuntimeError("finish failed"), None]
                if failure == "finish_once"
                else RuntimeError("finish failed")
            )
        with ThreadPoolExecutor(max_workers=trainers) as executor:
            futures = [
                executor.submit(
                    engine._sync_trainer_init_outcome,
                    engine._metadata_group,
                    init_result,
                    ExitStack(),
                )
                if failure == "init"
                else executor.submit(engine.send_weights)
                for engine in engines
            ]
            if failure == "peer":
                try:
                    for rank in (0, 2):
                        with pytest.raises(RuntimeError, match="peer failed"):
                            futures[rank].result(timeout=2)
                    assert not futures[1].done()
                finally:
                    released.set()
                with pytest.raises(RuntimeError, match="peer failed"):
                    futures[1].result(timeout=10)
            else:
                for future in futures:
                    if failure == "finish_once":
                        assert future.result(timeout=10) is None
                    else:
                        with pytest.raises(RuntimeError, match=f"{failure} failed"):
                            future.result(timeout=10)
        assert all(
            bool(engine._routes) == (failure not in ("peer", "transfer"))
            for engine in engines
        )
        if failure == "peer":
            sender.client.finish_weight_update.assert_not_called()
        expected_sends = (
            2 if failure.startswith("finish") else int(failure not in ("init", "start"))
        )
        assert all(engine._send.call_count == expected_sends for engine in engines)

    def test_peer_send_error_after_receive_closes_reload(self):
        sender = self._engine(_StaticSource([self._meta()], []), trainers=2)
        store = torch.distributed.HashStore()
        sender._metadata_group = StatelessProcessGroup(0, 2, store)
        sender._num_trainer_ranks = 2
        peer = StatelessProcessGroup(1, 2, store)
        update: Future[None] = Future()
        update.set_result(None)
        sent: Future[None] = Future()
        sent.set_result(None)
        peer.send_obj("unexpected extra weight", 0)

        error = sender._wait_for_transfer(update, sent)

        assert isinstance(error, RuntimeError)
        assert peer.recv_obj(0) == (f"RuntimeError: {error}", True, False)
        sender.client.finish_weight_update.assert_called_once_with()

    @pytest.mark.parametrize(
        ("case", "match"),
        [
            ("missing", "too few parameters.*parameter 'weight'"),
            ("extra", "more parameters"),
            ("reordered", "yielded 'other'.*expected 'weight'"),
        ],
    )
    def test_source_cardinality_and_order(self, monkeypatch, case, match):
        shard = _shard()
        values = {
            "missing": [],
            "extra": [("weight", shard), ("extra", shard)],
            "reordered": [("other", shard)],
        }[case]
        source = _StaticSource([self._meta()], values)
        engine = self._engine(source)
        monkeypatch.setattr(torch.cuda, "current_stream", Mock())
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

        with pytest.raises(RuntimeError, match=match):
            engine._send()

    @pytest.mark.parametrize(
        "shard", [_shard(dtype=torch.float16), _shard(shape=(2,))], ids=str
    )
    def test_shard_must_match_declared_metadata(self, monkeypatch, shard):
        source = _StaticSource([self._meta()], [("weight", shard)])
        engine = self._engine(source)
        m2n = engine._m2n
        monkeypatch.setattr(torch.cuda, "current_stream", Mock())
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

        with pytest.raises(ValueError, match="expected"):
            engine._send()

        m2n.reshard.assert_not_called()

    def test_shard_is_resharded_and_recorded_on_the_send_stream(self, monkeypatch):
        shard = _shard()
        meta = replace(self._meta(), owners=(1,))
        source = _StaticSource([meta], [("weight", shard)])
        engine = self._engine(source, rank=1, trainers=2, workers=4)
        engine._dst_layouts = [M2NLayout(M2NMesh((2, 2), 2), (REPLICATE, 0))]
        stream = Mock()
        monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        engine._route_streams[0] = stream
        monkeypatch.setattr(torch.accelerator, "synchronize", Mock())
        monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)

        engine._send()

        assert engine._m2n.reshard.call_args.args[0] is shard
        assert engine._m2n.reshard.call_args.kwargs["dst_mesh"] == ((2, 2), 1)
        assert shard.recorded == [stream]
        stream.synchronize.assert_called_once_with()


class TestRegistration:
    def test_both_registries_expose_the_backend(self):
        """Both worker and trainer factories register nccl_m2n."""
        assert "nccl_m2n" in WeightTransferEngineFactory._registry
        assert "nccl_m2n" in WeightTransferTrainerFactory._registry

    def test_init_info_dispatches_to_the_backend(self):
        """Trainer init info selects the nccl_m2n factory entry."""
        assert M2NTrainerInitInfo.backend == "nccl_m2n"


# ---------------------------------------------------------------------------
# End-to-end transfer
#
# Transport-only, in the style of the NCCL/sparse tests in
# test_weight_transfer.py: two Ray tasks with one GPU each drive the two engines
# directly, so no HTTP server or LLM instance is involved. The worker is not an
# RPC endpoint here, so the trainer engine gets a no-op control-plane client --
# the NCCL rendezvous and the reshard itself are the real thing.
# ---------------------------------------------------------------------------

SHAPE = [64, 32]
DTYPE = "float32"


def _init_ray() -> None:
    if ray.is_initialized():
        return
    ray.init(
        ignore_reinit_error=True,
        runtime_env={
            "env_vars": {
                "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
                "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
                "NCCL_LAUNCH_ORDER_IMPLICIT": "1",
            }
        },
    )


def _assigned_device() -> "torch.device":
    gpu_ids = ray.get_gpu_ids()
    device = torch.device(f"cuda:{int(gpu_ids[0])}" if gpu_ids else "cuda:0")
    current_platform.set_device(device)
    return device


class _NoopClient:
    def init_weight_transfer_engine(self, init_info):
        pass

    def start_weight_update(self):
        pass

    def update_weights(self, update_info):
        pass

    def finish_weight_update(self, weight_version=None):
        pass

    def pause_generation(self, mode="keep", clear_cache=True):
        pass

    def resume_generation(self):
        pass

    def is_paused(self):
        return False


@ray.remote(num_gpus=1)
def _m2n_trainer_send(
    master_address: str,
    master_port: int,
    world_size: int,
    nccl_unique_id_b64: str | None = None,
    trainer_rank: int = 0,
    mixed_layout: bool = False,
    default_mesh: bool = False,
) -> bool:
    """Send either the basic or mixed-layout manifest through the real engine."""
    device = _assigned_device()

    from functools import cached_property

    from vllm.distributed.weight_transfer import WeightTransferTrainerFactory
    from vllm.distributed.weight_transfer.m2n_trainer import M2NTrainerInitInfo

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.arange(
                    SHAPE[0] * SHAPE[1], dtype=torch.float32, device=device
                ).reshape(SHAPE)
            )

    num_trainer_ranks = 2 if mixed_layout else 1
    if mixed_layout:
        row_full = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
        column_full = row_full + 100
        row_local = row_full.chunk(2, dim=0)[trainer_rank].contiguous()
        column_local = column_full.chunk(2, dim=1)[trainer_rank].contiguous()

        class MixedLayoutSource(WeightSource):
            """Declares each layout on the base `ParamMeta`; both shards come
            from `iter_local`."""

            @cached_property
            def metadata(self):
                return [
                    ParamMeta(
                        "row_sharded",
                        torch.float32,
                        (4, 4),
                        owners=(0, 1),
                        mesh_shape=(1, 2),
                        placements=(Replicate(), Shard(0)),
                    ),
                    ParamMeta(
                        "column_sharded",
                        torch.float32,
                        (4, 4),
                        owners=(0, 1),
                        placements=(Shard(1),),
                    ),
                ]

            def iter_local(self):
                yield "row_sharded", row_local
                yield "column_sharded", column_local

        source = MixedLayoutSource()
        dst_mesh_dims = (2, 1)
    else:
        source = ModuleSource(Tiny())
        dst_mesh_dims = (1, world_size - 1)

    engine = WeightTransferTrainerFactory.trainer_init(
        init_info=M2NTrainerInitInfo(
            master_address=master_address,
            master_port=master_port,
            nccl_unique_ids_b64=nccl_unique_id_b64 and [nccl_unique_id_b64],
            world_size=world_size,
            num_trainer_ranks=num_trainer_ranks,
            dst_mesh_dims=None if default_mesh else dst_mesh_dims,
            rank=trainer_rank,
        ),
        client=_NoopClient(),
        source=source,
    )
    torch.accelerator.synchronize()
    engine.shutdown()
    return True


@ray.remote(num_gpus=1)
def _m2n_worker_receive(
    master_address: str,
    master_port: int,
    world_size: int,
    worker_rank: int = 0,
    nccl_unique_id_b64: str | None = None,
    mixed_layout: bool = False,
    default_mesh: bool = False,
) -> dict:
    """Receive either the basic or mixed-layout manifest through the engine."""
    from vllm.config import ModelConfig, set_current_vllm_config

    device = _assigned_device()
    num_trainer_ranks = 2 if mixed_layout else 1
    num_workers = world_size - num_trainer_ranks
    config = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float16"),
        parallel_config=ParallelConfig(
            tensor_parallel_size=num_workers,
            rank=worker_rank,
        ),
    )
    recorder = _ReceiveModel(num_workers, worker_rank, mixed_layout, device)
    initial = (
        [
            (name, torch.zeros(4, 4, device=device))
            for name in ("row_sharded", "column_sharded")
        ]
        if mixed_layout
        else [("weight", torch.zeros(SHAPE, device=device))]
    )
    _record_model(recorder, initial)
    engine = M2NWeightTransferEngine(
        WeightTransferConfig(backend="nccl_m2n"), config, device, recorder
    )
    if mixed_layout:
        params = [
            M2NWireParam("row_sharded", "float32", (4, 4), (1, 2), (REPLICATE, 0)),
            M2NWireParam("column_sharded", "float32", (4, 4), (2, 1), (1, REPLICATE)),
        ]
        names = [param.name for param in params]
        dst_mesh_dims = [2, 1]
    else:
        params = [M2NWireParam("weight", DTYPE, tuple(SHAPE), (1, 1), REPLICATED)]
        names = ["weight"]
        dst_mesh_dims = [num_workers, 1] if default_mesh else [1, num_workers]
    with set_current_vllm_config(config):
        engine.init_transfer_engine(
            M2NWeightTransferInitInfo(
                schema_version=M2N_WIRE_SCHEMA_VERSION,
                master_address=master_address,
                master_port=master_port,
                nccl_unique_ids_b64=nccl_unique_id_b64 and [nccl_unique_id_b64],
                rank_offset=num_trainer_ranks,
                world_size=world_size,
                dst_mesh_dims=dst_mesh_dims,
                source_digest=source_plan_digest(params),
                params=[param.to_dict() for param in params],
            )
        )
        recorder.received.clear()
        engine.start_weight_update()
        engine.receive_weights(M2NWeightTransferUpdateInfo(names=names))
        engine.finish_weight_update()
        torch.accelerator.synchronize()

    if mixed_layout:
        result: dict[str, Any] = {
            name: tensor.cpu().tolist() for name, tensor in recorder.named_parameters()
        }
        engine.shutdown()
        return result

    full = torch.arange(
        SHAPE[0] * SHAPE[1], dtype=torch.float32, device=device
    ).reshape(SHAPE)
    direct = engine._parameter_destinations[0].kind == "direct"
    got = recorder.weight
    expected = full.chunk(num_workers, dim=0)[worker_rank]
    result = {
        "count": len(recorder.received),
        "shape": list(got.shape) if got is not None else None,
        "exact": bool(torch.equal(got, expected)) if got is not None else False,
        "direct": direct,
    }
    engine.shutdown()
    return result


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2,
    reason="Need at least 2 GPUs: one trainer rank and one inference worker.",
)
@pytest.mark.parametrize("data_plane", ["tcp", "uid"])
def test_m2n_weight_transfer_between_processes(data_plane):
    """A parameter survives a real reshard from a trainer process to a worker.

    This is the only test here that moves bytes: it builds both engines, joins
    one NCCL communicator across two processes, and reshards. Everything else
    in this file checks how a transfer is *described*.
    """
    pytest.importorskip("nccl.m2n", reason="nccl_m2n backend needs the m2n runtime")
    _init_ray()

    master_address = "127.0.0.1"
    master_port = get_open_port()
    world_size = 2  # 1 trainer + 1 inference worker
    nccl_unique_id_b64 = None
    if data_plane == "uid":
        import nccl.core as nccl

        nccl_unique_id_b64 = base64.b64encode(
            bytes(nccl.get_unique_id().as_bytes)
        ).decode()

    worker = cast(Any, _m2n_worker_receive).remote(
        master_address,
        master_port,
        world_size,
        nccl_unique_id_b64=nccl_unique_id_b64,
    )
    trainer = cast(Any, _m2n_trainer_send).remote(
        master_address,
        master_port,
        world_size,
        nccl_unique_id_b64,
    )
    trainer_ok, result = ray.get([trainer, worker], timeout=300)

    assert trainer_ok, "trainer engine did not complete"
    assert result["count"] == 0, "a planned direct write called load_weights"
    assert result["shape"] == SHAPE
    assert result["exact"], "resharded tensor does not match what the trainer sent"


@pytest.mark.skipif(
    torch.accelerator.device_count() < 3,
    reason="Need at least 3 GPUs: one trainer rank and two inference workers.",
)
@pytest.mark.parametrize("default_mesh", [False, True])
def test_m2n_weight_transfer_to_tp2_shards(default_mesh):
    """Declared TP and default flat meshes load the same rank-local weights."""
    pytest.importorskip("nccl.m2n", reason="nccl_m2n backend needs the m2n runtime")
    _init_ray()

    master_address = "127.0.0.1"
    master_port = get_open_port()
    world_size = 3

    workers = [
        cast(Any, _m2n_worker_receive).remote(
            master_address, master_port, world_size, rank, default_mesh=default_mesh
        )
        for rank in range(2)
    ]
    trainer = cast(Any, _m2n_trainer_send).remote(
        master_address, master_port, world_size, default_mesh=default_mesh
    )
    trainer_ok, *results = ray.get([trainer, *workers], timeout=300)

    assert trainer_ok, "trainer engine did not complete"
    for rank, result in enumerate(results):
        assert result["count"] == 0, f"worker {rank} unexpectedly called load_weights"
        assert result["shape"] == [SHAPE[0] // 2, SHAPE[1]]
        assert result["direct"] is (not default_mesh)
        assert result["exact"], f"worker {rank} received the wrong shard"


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4,
    reason="Need 4 GPUs: two trainer ranks and two inference workers.",
)
def test_m2n_transfer_with_per_parameter_source_meshes():
    """One collective sequence accepts heterogeneous source factorizations."""
    pytest.importorskip("nccl.m2n", reason="nccl_m2n backend needs the m2n runtime")
    _init_ray()

    master_address = "127.0.0.1"
    master_port = get_open_port()
    trainers = [
        cast(Any, _m2n_trainer_send).remote(
            master_address,
            master_port,
            4,
            trainer_rank=rank,
            mixed_layout=True,
        )
        for rank in range(2)
    ]
    workers = [
        cast(Any, _m2n_worker_receive).remote(
            master_address,
            master_port,
            4,
            worker_rank=rank,
            mixed_layout=True,
        )
        for rank in range(2)
    ]
    results = ray.get(trainers + workers, timeout=300)
    trainer_results, worker_results = results[:2], results[2:]

    assert trainer_results == [True, True]
    expected_row = torch.arange(16, dtype=torch.float32).reshape(4, 4).tolist()
    expected_column = (
        torch.arange(16, dtype=torch.float32).reshape(4, 4) + 101
    ).tolist()
    for result in worker_results:
        assert result == {
            "row_sharded": expected_row,
            "column_sharded": expected_column,
        }


@pytest.fixture(autouse=True)
def _direct_reload_mode(monkeypatch):
    monkeypatch.setenv("VLLM_RELOAD_MODE", "direct")
    monkeypatch.setattr(lifecycle, "_weight_update_active", False)


def _record_model(model, weights):
    track_loaded_params(model)
    model.load_weights(weights)
    record_checkpoint_layout(model)


class _ReceiveModel(torch.nn.Module):
    """A real loader with direct TP slices and a value-transform fallback."""

    def __init__(self, workers=1, rank=0, mixed=False, device="cpu"):
        super().__init__()
        self.workers, self.rank = workers, rank
        self.received = []
        shapes = (
            {"row_sharded": (4, 4), "column_sharded": (4, 4)}
            if mixed
            else {"weight": (SHAPE[0] // workers, SHAPE[1])}
        )
        if device == "cpu":
            shapes = {"w": (4,)}
        for name, shape in shapes.items():
            self.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.zeros(shape, device=device), requires_grad=False
                ),
            )

    def load_weights(self, weights):
        loaded = set()
        for name, tensor in weights:
            if not isinstance(tensor, TraceTensor):  # `plan_loads` traces once
                self.received.append(name)
            if name == "column_sharded":
                tensor = tensor + 1
            elif name == "weight":
                tensor = tensor.chunk(self.workers, dim=0)[self.rank]
            getattr(self, name).copy_(tensor)
            loaded.add(name)
        return loaded


def _destination_envelope(mesh, masks=None, *, auto_dst_mesh=False):
    return {
        "phase": "destination",
        "mesh": mesh.dims,
        "auto_dst_mesh": auto_dst_mesh,
        "masks": masks,
        "error": None,
    }


class TestPlannedDestinations:
    @pytest.mark.parametrize("auto_dst_mesh", [False, True], ids=["fixed", "auto"])
    def test_destination_layouts_follow_the_configured_mesh_mode(self, auto_dst_mesh):
        meta = M2NParamMeta(
            "w",
            torch.float32,
            (8, 4),
            M2NLayout(M2NMesh((1, 2), 0), (REPLICATE, 0)),
        )
        mesh = M2NMesh((4, 1) if auto_dst_mesh else (2, 2), 2)
        options = candidate_layouts(meta, mesh, auto_dst_mesh=auto_dst_mesh)
        gathered = [
            _destination_envelope(mesh, auto_dst_mesh=auto_dst_mesh) for _ in range(2)
        ]
        for rank in range(4):
            masks = []
            for shards in (2, 4, 1):
                box = (
                    (
                        (rank % shards) * (8 // shards),
                        (rank % shards + 1) * (8 // shards),
                    ),
                    (0, 4),
                )
                masks.append(accepted_layouts((box,), meta, options, rank))
            gathered.append(
                _destination_envelope(mesh, masks, auto_dst_mesh=auto_dst_mesh)
            )
        group = Mock(world_size=6)
        group.all_gather_obj.return_value = gathered
        full = M2NLayout(M2NMesh((4, 1), 2), REPLICATED)
        assert agree_destination_layouts(
            group, [meta] * 3, mesh, [options] * 3, auto_dst_mesh=auto_dst_mesh
        ) == [
            M2NLayout(M2NMesh((2, 2), 2), (REPLICATE, 0)),
            M2NLayout(M2NMesh((1, 4), 2), (REPLICATE, 0)) if auto_dst_mesh else full,
            full,
        ]

    @pytest.mark.parametrize("mutation", ["coordinate", "mesh", "mode", "mask"])
    def test_worker_disagreement_resolves_safely_or_rejects(self, mutation):
        meta = M2NParamMeta(
            "w",
            torch.float32,
            (4,),
            M2NLayout(M2NMesh((1, 1), 0), REPLICATED),
        )
        mesh = M2NMesh((1, 2), 1)
        options = candidate_layouts(meta, mesh)
        masks = [
            accepted_layouts((((rank * 2, rank * 2 + 2),),), meta, options, rank)
            for rank in range(2)
        ]
        envelopes = [
            _destination_envelope(mesh),
            _destination_envelope(mesh, [masks[0]]),
            _destination_envelope(mesh, [masks[1]]),
        ]
        if mutation == "coordinate":
            envelopes[2]["masks"] = [accepted_layouts((((0, 2),),), meta, options, 1)]
        elif mutation == "mesh":
            envelopes[2]["mesh"] = (2, 1)
        elif mutation == "mode":
            envelopes[2]["auto_dst_mesh"] = True
        else:
            envelopes[2]["masks"] = ["bad"]
        group = Mock(world_size=3)
        group.all_gather_obj.return_value = envelopes
        if mutation == "coordinate":
            assert agree_destination_layouts(group, [meta], mesh, [options]) == [
                M2NLayout(M2NMesh((2, 1), 1), REPLICATED)
            ]
        else:
            with pytest.raises(RuntimeError, match="destination"):
                agree_destination_layouts(group, [meta], mesh, [options])

    def test_cast_and_strided_targets_are_staged(self):
        meta = M2NParamMeta(
            "w",
            torch.float32,
            (4, 4),
            M2NLayout(M2NMesh((1, 1), 0), REPLICATED),
        )
        layout = M2NLayout(M2NMesh((1, 1), 1), REPLICATED)
        box = ((0, 4), (0, 4))
        for target in (torch.empty(4, 4, dtype=torch.float16), torch.empty(4, 4).t()):
            dst = plan_destination(layout, [(box, target)], meta, 0)
            assert dst.kind == "staged"


def _plan_weights(version, device, all_direct=False):
    shapes: dict[str, tuple[int, ...]] = {"left": (8, 4), "right": (8, 4)}
    if not all_direct:
        shapes.update(
            {
                "cast": (4, 4),
                "transposed": (4, 8),
                "fallback": (4, 4),
                "mirrored": (4, 4),
                "unused": (4,),
                "column": (4, 8),
            }
        )
    return {
        name: torch.arange(prod(shape), device=device, dtype=torch.float32).reshape(
            shape
        )
        + version * 32
        + index
        for index, (name, shape) in enumerate(shapes.items())
    }


class _PlanModel(torch.nn.Module):
    """Fused writes, casts, a column shard, a non-square transpose, two-target
    copies and a value fallback."""

    def __init__(self, workers, rank, device, all_direct=False, fallbacks=()):
        super().__init__()
        self.workers, self.rank = workers, rank
        self.fallbacks = {"fallback", *fallbacks}
        self.fused = torch.nn.Parameter(
            torch.zeros(16 // workers, 4, device=device), requires_grad=False
        )
        cast(Any, self.fused).fill_on_reload = True
        if not all_direct:
            shapes = {"transposed": (8, 4), "column": (4, 8 // workers)}
            names = ("cast", "transposed", "column", "fallback", "mirror_a", "mirror_b")
            for name in names:
                self.register_parameter(
                    name,
                    torch.nn.Parameter(
                        torch.zeros(
                            shapes.get(name, (4, 4)),
                            device=device,
                            dtype=torch.float16 if name == "cast" else torch.float32,
                        ),
                        requires_grad=False,
                    ),
                )

    def load_weights(self, weights):
        loaded = set()
        width = 8 // self.workers
        for name, tensor in weights:
            if name == "unused":
                continue
            if name in ("left", "right"):
                offset = 0 if name == "left" else width
                self.fused.narrow(0, offset, width).copy_(
                    tensor.narrow(0, self.rank * width, width)
                )
                loaded.add("fused")
            elif name == "column":
                self.column.copy_(tensor.narrow(1, self.rank * width, width))
                loaded.add(name)
            elif name == "mirrored":
                self.get_parameter("mirror_a").copy_(tensor)
                self.get_parameter("mirror_b").copy_(tensor.t())
                loaded.update(("mirror_a", "mirror_b"))
            else:
                value = tensor.t() if name == "transposed" else tensor
                if name in self.fallbacks:
                    value = value + 1
                getattr(self, name).copy_(value)
                loaded.add(name)
        return loaded

    def forward(self, value):
        return sum(
            (param.float().reshape(-1, 4) @ value).sum() for param in self.parameters()
        )


class _PlanSource(WeightSource):
    def __init__(self, trainers, rank, device, all_direct, partitioned=False):
        self.trainers, self.rank, self.device = trainers, rank, device
        self.all_direct = all_direct
        self.partitioned = partitioned
        self.version = 0

    @cached_property
    def metadata(self):
        return [
            ParamMeta(
                name,
                value.dtype,
                tuple(value.shape),
                # Pipeline stages: contiguous halves of the manifest.
                owners=(index * self.trainers // len(weights),)
                if self.partitioned
                else tuple(range(self.trainers)),
                mesh_shape=(1, 1)
                if self.partitioned
                else ((1, self.trainers) if index % 2 else (self.trainers, 1)),
                placements=(Replicate(), Shard(1))
                if index % 2 and value.ndim == 2
                else (Shard(0), Replicate()),
            )
            for weights in [_plan_weights(0, self.device, self.all_direct)]
            for index, (name, value) in enumerate(weights.items())
        ]

    def iter_local(self):
        import torch.distributed as dist

        weights = _plan_weights(self.version, self.device, self.all_direct)
        for meta in self.metadata:
            if self.rank not in meta.owners:
                continue
            value = weights[meta.name]
            if self.trainers > 1 and not self.partitioned:
                # Unused names still participate in the source's collectives.
                dist.all_reduce(value)
                value.div_(self.trainers)
            dim = next(p.dim for p in meta.placements if isinstance(p, Shard))
            yield (
                meta.name,
                value.chunk(len(meta.owners), dim)[
                    meta.owners.index(self.rank)
                ].contiguous(),
            )


@ray.remote(num_gpus=1)
def _plan_trainer(
    master_port,
    source_port,
    trainers,
    workers,
    rank,
    all_direct,
    partitioned,
    auto_dst_mesh,
):
    import torch.distributed as dist

    device = _assigned_device()
    if trainers > 1 and not partitioned:
        dist.init_process_group(
            "nccl",
            init_method=f"tcp://127.0.0.1:{source_port}",
            rank=rank,
            world_size=trainers,
        )
    source = _PlanSource(trainers, rank, device, all_direct, partitioned)
    engine = M2NTrainerWeightTransferEngine.trainer_init(
        M2NTrainerInitInfo(
            master_address="127.0.0.1",
            master_port=master_port,
            world_size=trainers + workers,
            num_trainer_ranks=trainers,
            rank=rank,
            dst_mesh_dims=None if auto_dst_mesh else (1, workers),
            auto_dst_mesh=auto_dst_mesh,
        ),
        client=_NoopClient(),
        source=source,
    )
    for version in range(1, 4):
        source.version = version
        engine.send_weights()
    engine.shutdown()
    if trainers > 1 and not partitioned:
        dist.destroy_process_group()
    return True


@ray.remote(num_gpus=1)
def _plan_worker(
    master_port, trainers, workers, rank, all_direct, partitioned, auto_dst_mesh
):
    from vllm.config import ModelConfig, set_current_vllm_config

    device = _assigned_device()
    config = VllmConfig(
        model_config=ModelConfig(model="facebook/opt-125m", dtype="float16"),
        parallel_config=ParallelConfig(tensor_parallel_size=workers, rank=rank),
    )
    # Workers differ in their fallbacks; worker 1's is stage 0's last parameter.
    fallbacks = ({"cast"} if rank == 0 else {"transposed"}) if partitioned else ()
    model = _PlanModel(workers, rank, device, all_direct, fallbacks)
    _record_model(model, _plan_weights(0, device, all_direct).items())
    value = torch.arange(4, device=device, dtype=torch.float32).view(4, 1)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            model(value)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = model(value)
    addresses = [param.data_ptr() for param in model.parameters()]
    source = _PlanSource(trainers, 0, device, all_direct, partitioned)
    params = [
        M2NWireParam(
            meta.name,
            "float32",
            meta.shape,
            m2n_param_meta(meta, trainers).source_layout.mesh.dims,
            m2n_param_meta(meta, trainers).source_layout.placements,
            owners=meta.owners if partitioned else None,
        )
        for meta in source.metadata
    ]
    engine = M2NWeightTransferEngine(
        WeightTransferConfig(backend="nccl_m2n"), config, device, model
    )
    observed = []
    with set_current_vllm_config(config):
        engine.init_transfer_engine(
            M2NWeightTransferInitInfo(
                schema_version=M2N_WIRE_SCHEMA_VERSION,
                master_address="127.0.0.1",
                master_port=master_port,
                world_size=trainers + workers,
                rank_offset=trainers,
                dst_mesh_dims=[workers, 1] if auto_dst_mesh else [1, workers],
                auto_dst_mesh=auto_dst_mesh,
                source_digest=source_plan_digest(params),
                params=[param.to_dict() for param in params],
            )
        )
        names = [meta.name for meta in source.metadata]
        for version in range(4):
            engine.start_weight_update()
            engine.update_weights({"names": names})
            engine.finish_weight_update()
            reference = _PlanModel(workers, rank, device, all_direct, fallbacks)
            reference.load_weights(_plan_weights(version, device, all_direct).items())
            for got, expected in zip(model.parameters(), reference.parameters()):
                assert torch.equal(got, expected)
            assert addresses == [param.data_ptr() for param in model.parameters()]
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(output, reference(value))
            observed.append(output.item())
            if version == 1:
                engine.start_weight_update()
                with pytest.raises(RuntimeError, match="did not load"):
                    engine.finish_weight_update()
        destinations = dict(zip(names, engine._parameter_destinations))
        kinds = {name: dst.kind for name, dst in destinations.items()}
        if auto_dst_mesh:
            assert destinations["left"].layout.mesh.dims == (1, workers)
            assert destinations["fallback"].layout.mesh.dims == (workers, 1)
        engine.shutdown()
    assert kinds["left"] == kinds["right"] == "direct"
    assert set(kinds.values()) == (
        {"direct"} if all_direct else {"direct", "staged", "fallback"}
    )
    if not all_direct:
        assert kinds["column"] == "direct"
        assert kinds["transposed"] == (
            "fallback" if "transposed" in fallbacks else "staged"
        )
    assert len(set(observed)) == 4
    return observed


@pytest.mark.parametrize(
    "trainers,workers,all_direct,partitioned,auto_dst_mesh",
    [
        (1, 1, True, False, False),
        (1, 1, False, False, False),
        pytest.param(
            2,
            2,
            False,
            False,
            False,
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < 4,
                reason="Needs four transfer GPUs",
            ),
        ),
        pytest.param(
            2,
            2,
            False,
            True,
            False,
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < 4,
                reason="Needs four transfer GPUs",
            ),
        ),
        pytest.param(
            2,
            2,
            False,
            True,
            True,
            id="partitioned-auto-mesh",
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < 4,
                reason="Needs four transfer GPUs",
            ),
        ),
    ],
)
def test_m2n_repeated_updates_replay_the_same_cuda_graph(
    trainers, workers, all_direct, partitioned, auto_dst_mesh, monkeypatch
):
    """Changed weights reach one pre-existing graph, including after a failed finish."""
    pytest.importorskip("nccl.m2n")
    monkeypatch.setenv("NCCL_LAUNCH_ORDER_IMPLICIT", "1")
    _init_ray()
    master_port, source_port = get_open_port(), get_open_port()
    senders = [
        _plan_trainer.remote(
            master_port,
            source_port,
            trainers,
            workers,
            rank,
            all_direct,
            partitioned,
            auto_dst_mesh,
        )
        for rank in range(trainers)
    ]
    receivers = [
        _plan_worker.remote(
            master_port, trainers, workers, rank, all_direct, partitioned, auto_dst_mesh
        )
        for rank in range(workers)
    ]
    results = ray.get(senders + receivers, timeout=300)
    assert results[:trainers] == [True] * trainers
    assert all(len(set(outputs)) == 4 for outputs in results[trainers:])


def _llm_graphs(worker):
    manager = worker.model_runner.cudagraph_manager
    assert manager is not None
    return sorted(id(graph) for graph in manager.graphs.values())


@ray.remote(num_gpus=1)
class _LLMTrainer:
    def __init__(self, receiver, port, failure=None, rank=0, trainers=1):
        from dataclasses import replace
        from functools import cached_property

        from transformers import AutoModelForCausalLM

        from vllm.distributed.weight_transfer import (
            RayVLLMWeightSyncClient,
            m2n_trainer,
        )

        device = _assigned_device()
        self.model = AutoModelForCausalLM.from_pretrained(
            "facebook/opt-125m", torch_dtype=torch.float16
        ).to(device)
        self._set_weights(10)
        module_source = ModuleSource(self.model)

        class PartitionedSource(WeightSource):
            @cached_property
            def metadata(self):
                return [
                    replace(meta, owners=(index % trainers,))
                    for index, meta in enumerate(module_source.metadata)
                ]

            def iter_local(self):
                owned = set(self.owned_names(rank))
                yield from (
                    (name, tensor)
                    for name, tensor in module_source.iter_local()
                    if name in owned
                )

        class Client(RayVLLMWeightSyncClient):
            def init_weight_transfer_engine(self, init_info):
                if failure == "init":
                    # A valid but mismatched UID fails data-plane agreement.
                    init_info = dict(
                        init_info,
                        nccl_unique_ids_b64=[base64.b64encode(bytes(128)).decode()],
                    )
                super().init_weight_transfer_engine(init_info)

        # A "sync" failure rejects the first update's placement agreement,
        # after workers started the update.
        reject = patch.object(
            m2n_trainer,
            "agree_destination_layouts",
            side_effect=partial(
                m2n_trainer.agree_destination_layouts,
                local_error="initial sync rejected",
            ),
        )
        with reject if failure == "sync" else nullcontext():
            self.engine = M2NTrainerWeightTransferEngine.trainer_init(
                M2NTrainerInitInfo(
                    master_address="127.0.0.1",
                    master_port=port,
                    world_size=trainers + 1,
                    num_trainer_ranks=trainers,
                    rank=rank,
                ),
                client=Client(receiver),
                source=PartitionedSource() if trainers > 1 else module_source,
            )

    def ready(self):
        return True

    def _set_weights(self, token):
        # OPT's final norm bias makes the chosen embedding row the unique argmax.
        with torch.no_grad():
            for param in self.model.parameters():
                param.zero_()
            self.model.model.decoder.final_layer_norm.bias.fill_(1)
            self.model.model.decoder.embed_tokens.weight[token].fill_(1)

    def send(self, token):
        self._set_weights(token)
        self.engine.send_weights()

    def close(self):
        self.engine.shutdown()


@pytest.mark.parametrize(
    "trainers",
    [
        1,
        pytest.param(
            2,
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < 3, reason="Needs three transfer GPUs"
            ),
        ),
    ],
)
def test_m2n_llm_repeated_updates_keep_captured_graphs(trainers):
    """The public LLM path generates from changed weights without graph recapture."""
    from vllm import LLM, SamplingParams

    pytest.importorskip("nccl.m2n")
    _init_ray()

    class Receiver(LLM):
        def __init__(self):
            import os

            os.environ["CUDA_VISIBLE_DEVICES"] = str(int(ray.get_gpu_ids()[0]))
            super().__init__(
                model="facebook/opt-125m",
                dtype="float16",
                max_model_len=64,
                max_num_seqs=1,
                max_num_batched_tokens=64,
                enable_prefix_caching=False,
                gpu_memory_utilization=0.15,
                weight_transfer_config=WeightTransferConfig(backend="nccl_m2n"),
                compilation_config={
                    "mode": 0,
                    "cudagraph_mode": "FULL_DECODE_ONLY",
                    "decode_cudagraph_capture_request_sizes": [1],
                },
            )

        def check(self, token=None):
            outputs = self.generate(
                ["Hello"],
                SamplingParams(
                    temperature=0,
                    max_tokens=3,
                    ignore_eos=True,
                ),
                use_tqdm=False,
            )
            token_ids = list(outputs[0].outputs[0].token_ids)
            if token is not None:
                assert token_ids == [token] * 3
            graphs = self.collective_rpc(_llm_graphs)[0]
            assert graphs, "LLM did not capture a CUDA graph"
            return token_ids, graphs

        def incomplete(self):
            return any(self.collective_rpc("has_incomplete_weight_update"))

    receiver = cast(Any, ray.remote(num_gpus=1)(Receiver)).remote()
    senders = []

    def start_trainers(failure=None):
        port = get_open_port()
        return [
            cast(Any, _LLMTrainer).remote(receiver, port, failure, rank, trainers)
            for rank in range(trainers)
        ]

    try:
        original = ray.get(receiver.check.remote(), timeout=300)
        _, graphs = original
        for failure in ("init", "sync"):
            senders = start_trainers(failure)
            match = "data-plane" if failure == "init" else "initial sync rejected"
            with pytest.raises(ray.exceptions.RayActorError, match=match):
                ray.get([sender.ready.remote() for sender in senders], timeout=300)
            # A failed init leaves the model untouched; a failed sync does not.
            incomplete = ray.get(receiver.incomplete.remote(), timeout=60)
            assert incomplete == (failure == "sync")
            if failure == "init":
                assert ray.get(receiver.check.remote(), timeout=300) == original
            for sender in senders:
                ray.kill(sender)
            senders = []
            ray.get(receiver.shutdown_weight_transfer_engine.remote(), timeout=60)
        senders = start_trainers()
        ray.get([sender.ready.remote() for sender in senders], timeout=300)
        assert not ray.get(receiver.incomplete.remote(), timeout=60)
        assert ray.get(receiver.check.remote(10), timeout=300)[1] == graphs
        for token in (11, 12):
            ray.get([sender.send.remote(token) for sender in senders], timeout=300)
            assert ray.get(receiver.check.remote(token), timeout=300)[1] == graphs
        ray.get(
            [sender.close.remote() for sender in senders]
            + [receiver.shutdown_weight_transfer_engine.remote()],
            timeout=60,
        )
    finally:
        for sender in senders:
            ray.kill(sender)
        ray.kill(receiver)
