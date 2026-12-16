# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Elastic EP arbitrary rank scale-down and sparse-slot scale-up."""

import asyncio
import socket
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import msgspec
import msgspec.msgpack
import pytest
import torch
import zmq
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vllm.config.parallel import ParallelConfig
from vllm.config.utils import hash_config
from vllm.distributed.elastic_ep.external_elastic_ep import (
    ExternalElasticEPScaleCoordinator,
    ExternalElasticEPScaleUpHandshakeMetadata,
    ExternalElasticEPScaleUpHandshakeServer,
)
from vllm.distributed.elastic_ep.membership import (
    build_active_global_ranks,
    build_scale_down_ep_rank_mapping,
    check_sparse_backend_support,
    is_contiguous_prefix,
    pair_scale_up_weight_transfers,
    resolve_elastic_ep_membership,
    validate_removed_dp_ranks_input,
)
from vllm.distributed.eplb.rebalance_execute import (
    _map_new_expert_indices_with_rank_mapping,
)
from vllm.entrypoints.serve.elastic_ep.api_router import attach_router
from vllm.forward_context import DPMetadata
from vllm.v1.engine import (
    ReconfigureDistributedRequest,
    ReconfigureRankType,
)
from vllm.v1.engine.utils import EngineZmqAddresses

if TYPE_CHECKING:
    from vllm.v1.engine.core_client import DPAsyncMPClient


class DictStore:
    def __init__(self, values: dict[str, bytes] | None = None):
        self.values: dict[str, bytes] = {} if values is None else values

    def check(self, keys: list[str]) -> bool:
        return all(key in self.values for key in keys)

    def get(self, key: str) -> bytes:
        return self.values[key]

    def set(self, key: str, value: bytes) -> None:
        self.values[key] = value


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------------------
# Membership math & validation
# ---------------------------------------------------------------------------


def test_membership_roundtrip_arbitrary_rank_and_lowest_free_slot():
    # Start DP4: [0, 1, 2, 3] -> remove rank 1 -> [0, 2, 3]
    active, added, removed = resolve_elastic_ep_membership(
        [0, 1, 2, 3], new_dp_size=3, max_dp_size=4, removed_dp_ranks=[1]
    )
    assert active == [0, 2, 3]
    assert added == []
    assert removed == [1]
    assert not is_contiguous_prefix(active)

    # Scale back up to DP4 -> lowest free slot is 1 -> [0, 1, 2, 3]
    active, added, removed = resolve_elastic_ep_membership(
        active, new_dp_size=4, max_dp_size=4
    )
    assert active == [0, 1, 2, 3]
    assert added == [1]
    assert removed == []
    assert is_contiguous_prefix(active)


def test_membership_multi_hole_partial_scale_up_and_default_scale_down():
    # Remove [1, 2] from [0, 1, 2, 3] -> [0, 3]
    active, added, removed = resolve_elastic_ep_membership(
        [0, 1, 2, 3], new_dp_size=2, max_dp_size=4, removed_dp_ranks=[2, 1]
    )
    assert active == [0, 3]
    assert added == []
    assert removed == [1, 2]

    # Scale up by 1 -> lowest free slot is 1 -> [0, 1, 3]
    active, added, removed = resolve_elastic_ep_membership(
        active, new_dp_size=3, max_dp_size=4
    )
    assert active == [0, 1, 3]
    assert added == [1]
    assert removed == []

    # Default scale-down (removed_dp_ranks=None) removes highest active rank (3)
    active, added, removed = resolve_elastic_ep_membership(
        active, new_dp_size=2, max_dp_size=4
    )
    assert active == [0, 1]
    assert added == []
    assert removed == [3]


def test_membership_validation_errors_and_leader_rejection():
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_removed_dp_ranks_input([True])
    with pytest.raises(ValueError, match="non-negative integers"):
        validate_removed_dp_ranks_input([-1])
    with pytest.raises(ValueError, match="duplicate rank"):
        validate_removed_dp_ranks_input([1, 1])
    with pytest.raises(ValueError, match="list of non-negative integers"):
        validate_removed_dp_ranks_input("1")

    # Wrong count on scale-down
    with pytest.raises(ValueError, match="Expected 1 rank"):
        resolve_elastic_ep_membership(
            [0, 1, 2, 3], new_dp_size=3, max_dp_size=4, removed_dp_ranks=[1, 2]
        )

    # Inactive rank on scale-down
    with pytest.raises(ValueError, match="not in active DP ranks"):
        resolve_elastic_ep_membership(
            [0, 2, 3], new_dp_size=2, max_dp_size=4, removed_dp_ranks=[1]
        )

    # removed_dp_ranks on scale-up
    with pytest.raises(ValueError, match="only valid when scaling down"):
        resolve_elastic_ep_membership(
            [0, 2, 3], new_dp_size=4, max_dp_size=4, removed_dp_ranks=[2]
        )

    # Exceeds max_dp_size
    with pytest.raises(ValueError, match="--elastic-ep-max-dp-size"):
        resolve_elastic_ep_membership([0, 1, 2, 3], new_dp_size=5, max_dp_size=4)

    # Leader rank removal is explicitly rejected until Milestone 1B
    with pytest.raises(NotImplementedError, match="leader rank"):
        resolve_elastic_ep_membership(
            [0, 1, 2, 3], new_dp_size=3, max_dp_size=4, removed_dp_ranks=[0]
        )


def test_sparse_backend_support_guard():
    # Contiguous tail scale-down remains allowed for all backends.
    check_sparse_backend_support("nixl_ep", [0, 1, 2])
    check_sparse_backend_support("mooncake_ep", [0, 1, 2])
    check_sparse_backend_support("allgather_reducescatter", [0, 2, 3])
    check_sparse_backend_support(None, [0, 2, 3])

    # Non-contiguous sparse topologies fail closed on nixl_ep / mooncake_ep.
    with pytest.raises(NotImplementedError, match="nixl_ep"):
        check_sparse_backend_support("nixl_ep", [0, 2, 3])
    with pytest.raises(NotImplementedError, match="mooncake_ep"):
        check_sparse_backend_support("mooncake_ep", [0, 2, 3])


# ---------------------------------------------------------------------------
# EPLB rank mapping, global rank expansion, and weight transfer pairing
# ---------------------------------------------------------------------------


def test_scale_down_ep_rank_mapping_and_eplb_redistribution():
    # TP=1: [0, 1, 2, 3] -> [0, 2, 3]
    mapping_tp1 = build_scale_down_ep_rank_mapping([0, 1, 2, 3], [0, 2, 3], 1)
    assert mapping_tp1 == {0: 0, 1: -1, 2: 1, 3: 2}

    # TP=2: [0, 1, 2, 3] -> [0, 2, 3]
    mapping_tp2 = build_scale_down_ep_rank_mapping([0, 1, 2, 3], [0, 2, 3], 2)
    assert mapping_tp2 == {0: 0, 1: 1, 2: -1, 3: -1, 4: 2, 5: 3, 6: 4, 7: 5}

    # Verify real EPLB _map_new_expert_indices_with_rank_mapping places new
    # experts onto surviving ranks 0, 2, 3 and marks removed rank 1 slots as -1.
    # 2 layers, 3 surviving EP ranks * 2 local experts = 6 physical experts
    new_indices = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1, 0],
        ],
        dtype=torch.int64,
    )
    mapped = _map_new_expert_indices_with_rank_mapping(new_indices, mapping_tp1)
    assert mapped.shape == (2, 8)
    # Old rank 0 -> new rank 0 slots [0:2]
    assert mapped[0, 0:2].tolist() == [0, 1]
    # Old rank 1 (removed) -> -1
    assert mapped[0, 2:4].tolist() == [-1, -1]
    assert mapped[1, 2:4].tolist() == [-1, -1]
    # Old rank 2 -> new rank 1 slots [2:4] of new_indices
    assert mapped[0, 4:6].tolist() == [2, 3]
    # Old rank 3 -> new rank 2 slots [4:6] of new_indices
    assert mapped[0, 6:8].tolist() == [4, 5]
    # All 6 logical experts preserved across surviving ranks for both layers.
    for layer in range(2):
        surviving = [x for x in mapped[layer].tolist() if x >= 0]
        assert sorted(surviving) == [0, 1, 2, 3, 4, 5]


def test_build_active_global_ranks_and_group_layout():
    global_ranks = build_active_global_ranks([0, 2, 3], inner_world_size=2)
    assert global_ranks == [0, 1, 4, 5, 6, 7]

    # Reshape as standby_state.py does: (-1, new_dp_size=3, pp=1, pcp=1, tp=2)
    all_ranks = torch.tensor(global_ranks, dtype=torch.int64).reshape(-1, 3, 1, 1, 2)
    dp_groups = [x.tolist() for x in all_ranks.transpose(1, 4).reshape(-1, 3).unbind(0)]
    ep_groups = [x.tolist() for x in all_ranks.transpose(1, 2).reshape(-1, 6).unbind(0)]
    assert dp_groups == [[0, 4, 6], [1, 5, 7]]
    assert ep_groups == [[0, 1, 4, 5, 6, 7]]


@pytest.mark.parametrize(
    ("old_active", "new_active", "expected_senders"),
    [
        ([0, 2, 3], [0, 1, 2, 3], {0: [1], 2: [], 3: []}),
        ([0, 3], [0, 1, 2, 3], {0: [1], 3: [2]}),
        ([0, 3], [0, 1, 3], {0: [1], 2: []}),
        ([0, 1], [0, 1, 2, 3], {0: [2], 1: [3]}),
    ],
)
def test_pair_scale_up_weight_transfers(old_active, new_active, expected_senders):
    sender_to_receivers, receiver_to_sender = pair_scale_up_weight_transfers(
        old_active, new_active
    )
    assert sender_to_receivers == expected_senders
    for sender, receivers in sender_to_receivers.items():
        for recv in receivers:
            assert receiver_to_sender[recv] == sender


# ---------------------------------------------------------------------------
# FastAPI /scale_elastic_ep router
# ---------------------------------------------------------------------------


def test_scale_elastic_ep_api_router_validation_and_forwarding():
    calls: list[tuple[int, int, list[int] | None]] = []

    class FakeClient:
        async def scale_elastic_ep(
            self,
            new_data_parallel_size: int,
            drain_timeout: int = 300,
            removed_dp_ranks: list[int] | None = None,
        ) -> None:
            calls.append((new_data_parallel_size, drain_timeout, removed_dp_ranks))
            if removed_dp_ranks == [0]:
                raise NotImplementedError("Removing DP leader rank 0 is not supported")

    app = FastAPI()
    app.state.engine_client = FakeClient()
    attach_router(app)
    client = TestClient(app)

    # Valid explicit removed_dp_ranks (normalized/sorted)
    resp = client.post(
        "/scale_elastic_ep",
        json={"new_data_parallel_size": 2, "removed_dp_ranks": [3, 1]},
    )
    assert resp.status_code == 200
    assert calls[-1] == (2, 120, [1, 3])

    # Omitted removed_dp_ranks remains backward compatible
    resp = client.post("/scale_elastic_ep", json={"new_data_parallel_size": 3})
    assert resp.status_code == 200
    assert calls[-1] == (3, 120, None)

    # Invalid inputs -> 400
    for bad_body in (
        {"new_data_parallel_size": True},
        {"new_data_parallel_size": 3, "drain_timeout": False},
        {"new_data_parallel_size": 3, "removed_dp_ranks": [1, 1]},
        {"new_data_parallel_size": 3, "removed_dp_ranks": [True]},
        {"new_data_parallel_size": 3, "removed_dp_ranks": [-1]},
        {"new_data_parallel_size": 3, "removed_dp_ranks": "1"},
    ):
        resp = client.post("/scale_elastic_ep", json=bad_body)
        assert resp.status_code == 400

    # Leader removal -> 501
    resp = client.post(
        "/scale_elastic_ep",
        json={"new_data_parallel_size": 3, "removed_dp_ranks": [0]},
    )
    assert resp.status_code == 501
    assert "leader rank" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Handshake server: concurrent lowest-free-slot assignment & retry idempotency
# ---------------------------------------------------------------------------


def test_external_handshake_server_concurrent_slots_and_retry_idempotency():
    port = _get_free_port()
    addr = f"tcp://127.0.0.1:{port}"
    bootstrap = ReconfigureDistributedRequest(
        new_data_parallel_size=4,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29500,
        new_data_parallel_master_port_list=[29501, 29502],
        coord_store_port=29600,
        active_dp_ranks=[0, 1, 2, 3],
    )
    server = ExternalElasticEPScaleUpHandshakeServer(
        handshake_address=addr,
        expected_new_ranks=[2, 1],  # Intentionally unsorted; must assign lowest first
        addresses=EngineZmqAddresses(inputs=["ipc://in"], outputs=["ipc://out"]),
        bootstrap=bootstrap,
        num_redundant_experts=0,
        elastic_ep_max_dp_size=4,
    )
    server.start()
    try:
        with zmq.Context() as ctx:
            sock_a = ctx.socket(zmq.DEALER)
            sock_a.setsockopt(zmq.IDENTITY, b"join-a")
            sock_a.connect(addr)

            sock_b = ctx.socket(zmq.DEALER)
            sock_b.setsockopt(zmq.IDENTITY, b"join-b")
            sock_b.connect(addr)

            # Worker A connects first -> gets lowest free slot (1)
            sock_a.send(
                msgspec.msgpack.encode({"status": "HELLO", "join_id": "worker-a"})
            )
            meta_a = msgspec.msgpack.decode(
                sock_a.recv(), type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            assert meta_a.engine_metadata.parallel_config["data_parallel_rank"] == 1
            assert meta_a.engine_metadata.parallel_config["_active_dp_ranks"] == [
                0,
                1,
                2,
                3,
            ]

            # Worker B connects concurrently -> gets next lowest free slot (2)
            sock_b.send(
                msgspec.msgpack.encode({"status": "HELLO", "join_id": "worker-b"})
            )
            meta_b = msgspec.msgpack.decode(
                sock_b.recv(), type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            assert meta_b.engine_metadata.parallel_config["data_parallel_rank"] == 2

            # Worker A retries HELLO -> keeps slot 1 idempotently
            sock_a.send(
                msgspec.msgpack.encode({"status": "HELLO", "join_id": "worker-a"})
            )
            meta_a_retry = msgspec.msgpack.decode(
                sock_a.recv(), type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            assert (
                meta_a_retry.engine_metadata.parallel_config["data_parallel_rank"] == 1
            )

            # Both send READY -> server finishes cleanly
            sock_a.send(
                msgspec.msgpack.encode({"status": "READY", "join_id": "worker-a"})
            )
            sock_b.send(
                msgspec.msgpack.encode({"status": "READY", "join_id": "worker-b"})
            )
            sock_a.close(linger=0)
            sock_b.close(linger=0)
    finally:
        server.stop()


def test_external_handshake_server_explicit_slot_and_retry():
    port = _get_free_port()
    addr = f"tcp://127.0.0.1:{port}"
    bootstrap = ReconfigureDistributedRequest(
        new_data_parallel_size=3,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29500,
        new_data_parallel_master_port_list=[29501],
        coord_store_port=29600,
        active_dp_ranks=[0, 1, 3],
    )
    server = ExternalElasticEPScaleUpHandshakeServer(
        handshake_address=addr,
        expected_new_ranks=[1],
        addresses=EngineZmqAddresses(inputs=["ipc://in"], outputs=["ipc://out"]),
        bootstrap=bootstrap,
        num_redundant_experts=0,
        elastic_ep_max_dp_size=4,
    )
    server.start()
    try:
        with zmq.Context() as ctx:
            sock = ctx.socket(zmq.DEALER)
            sock.setsockopt(zmq.IDENTITY, (1).to_bytes(2, "little"))
            sock.connect(addr)

            sock.send(msgspec.msgpack.encode({"status": "HELLO"}))
            meta = msgspec.msgpack.decode(
                sock.recv(), type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            assert meta.engine_metadata.parallel_config["data_parallel_rank"] == 1
            assert meta.engine_metadata.parallel_config["_active_dp_ranks"] == [0, 1, 3]

            # Retried HELLO with same identity succeeds idempotently
            sock.send(msgspec.msgpack.encode({"status": "HELLO"}))
            meta_retry = msgspec.msgpack.decode(
                sock.recv(), type=ExternalElasticEPScaleUpHandshakeMetadata
            )
            assert meta_retry.engine_metadata.parallel_config["data_parallel_rank"] == 1

            sock.send(msgspec.msgpack.encode({"status": "READY"}))
            sock.close(linger=0)
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# Full 4-rank ExternalElasticEPScaleCoordinator round-trip
# ---------------------------------------------------------------------------


class _FakeScaleSendSocket:
    def __init__(self) -> None:
        self.sent: list[Any] = []

    async def send(self, payload: bytes) -> None:
        self.sent.append(msgspec.msgpack.decode(payload))


def _make_fake_external_client(
    dp_rank: int,
    dp_size: int,
    max_dp_size: int,
    coord_store_port: int,
    stores_by_port: dict[int, DictStore],
) -> SimpleNamespace:
    utility_calls: list[tuple[str, tuple[Any, ...]]] = []
    pause_calls: list[tuple[str, bool]] = []
    resume_count = [0]
    scale_send_socket = _FakeScaleSendSocket()
    parallel_config = SimpleNamespace(
        enable_elastic_ep=True,
        data_parallel_external_lb=True,
        data_parallel_rank=dp_rank,
        data_parallel_size=dp_size,
        elastic_ep_max_dp_size=max_dp_size,
        data_parallel_master_ip="127.0.0.1",
        data_parallel_master_port=29500,
        _data_parallel_master_port_list=[29501, 29502],
        _coord_store_port=coord_store_port,
        _active_dp_ranks=None,
        data_parallel_rpc_port=29700,
        all2all_backend="allgather_reducescatter",
        eplb_config=SimpleNamespace(num_redundant_experts=4),
    )

    async def call_utility_async(method: str, *args: Any) -> None:
        utility_calls.append((method, args))
        if method == "reinitialize_distributed":
            req: ReconfigureDistributedRequest = args[0]
            reconfig_store = stores_by_port[req.coord_store_port]
            if req.new_data_parallel_rank == ReconfigureRankType.SHUTDOWN_CURRENT_RANK:
                epoch = reconfig_store.get(
                    ExternalElasticEPScaleCoordinator.key("current_epoch")
                ).decode()
                reconfig_store.set(
                    ExternalElasticEPScaleCoordinator.key(
                        epoch,
                        "shutdown_complete",
                        dp_rank,
                    ),
                    b"1",
                )
            else:
                reconfig_store.set(f"eep_ready/{dp_rank}", b"1")
        elif method == "commit_prepared_elastic_ep":
            # Simulate EngineCore sending RECONFIGURE_FINISHED
            store_port = coordinator_holder[0].active_reconfig_store[1]
            active_store = stores_by_port[store_port]
            epoch = coordinator_holder[0].active_epoch
            active_store.set(
                ExternalElasticEPScaleCoordinator.key(
                    epoch, "old_rank_finished", dp_rank
                ),
                b"1",
            )

    async def pause_scheduler_async(mode: str = "abort", clear_cache: bool = False):
        pause_calls.append((mode, clear_cache))

    async def resume_scheduler_async():
        resume_count[0] += 1

    coordinator_holder: list[Any] = [None]
    client = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(get_num_experts=lambda: 8),
            parallel_config=parallel_config,
        ),
        call_utility_async=call_utility_async,
        pause_scheduler_async=pause_scheduler_async,
        resume_scheduler_async=resume_scheduler_async,
        _eep_commit_pause_mode=lambda: "keep",
        _ensure_stats_update_task=lambda: None,
        scale_send_socket=scale_send_socket,
        _coord_store=stores_by_port[coord_store_port],
        input_address="ipc://in",
        output_address="ipc://out",
        coordinator_input_address="ipc://coord_in",
        coordinator_output_address="ipc://coord_out",
        stats_update_address="ipc://stats",
        utility_calls=utility_calls,
        pause_calls=pause_calls,
        resume_count=resume_count,
        coordinator_holder=coordinator_holder,
    )
    return client


@pytest.mark.asyncio
async def test_external_coordinator_4rank_scaledown_rank1_and_scaleup_slot1(
    monkeypatch,
):
    stores_by_port: dict[int, DictStore] = {10000: DictStore()}
    next_port = [10001]

    monkeypatch.setattr(
        "vllm.distributed.utils.get_cached_tcp_store_client",
        lambda ip, port: stores_by_port[port],
    )

    clients = {
        r: _make_fake_external_client(r, 4, 4, 10000, stores_by_port) for r in range(4)
    }
    coordinators = {
        r: ExternalElasticEPScaleCoordinator(cast("DPAsyncMPClient", clients[r]))
        for r in range(4)
    }
    for r in range(4):
        clients[r].coordinator_holder[0] = coordinators[r]

    def fake_setup_reconfig_bootstrap(coord: ExternalElasticEPScaleCoordinator):
        port = next_port[0]
        next_port[0] += 1
        store = DictStore()
        stores_by_port[port] = store
        coord.reconfig_store_ref = store
        return "127.0.0.1", port

    monkeypatch.setattr(
        coordinators[0],
        "_setup_reconfig_bootstrap",
        lambda: fake_setup_reconfig_bootstrap(coordinators[0]),
    )

    # --- Phase 1: Scale down DP4 [0, 1, 2, 3] -> DP3 removing rank [1] ---
    await asyncio.gather(
        *(coordinators[r].prepare(4, 3, removed_dp_ranks=[1]) for r in range(4))
    )

    # Surviving ranks 0, 2, 3 prepared reinitialize_distributed; removed rank 1 did not.
    for r in (0, 2, 3):
        assert len(clients[r].utility_calls) == 1
        method, (req,) = clients[r].utility_calls[0]
        assert method == "reinitialize_distributed"
        assert req.active_dp_ranks == [0, 2, 3]
    assert clients[1].utility_calls == []

    await asyncio.gather(*(coordinators[r].commit() for r in range(4)))

    # Surviving ranks keep their original slot IDs (0, 2, 3), update dp_size=3
    # and _active_dp_ranks=[0, 2, 3], and resume serving.
    for r in (0, 2, 3):
        pc = clients[r].vllm_config.parallel_config
        assert pc.data_parallel_rank == r
        assert pc.data_parallel_size == 3
        assert pc._active_dp_ranks == [0, 2, 3]
        assert clients[r].pause_calls == [("keep", False)]
        assert clients[r].resume_count == [1]

    # Removed rank 1 got abort pause + SHUTDOWN_CURRENT_RANK and did not resume.
    assert clients[1].pause_calls == [("abort", False)]
    assert clients[1].resume_count == [0]
    assert len(clients[1].utility_calls) == 1
    assert (
        clients[1].utility_calls[0][1][0].new_data_parallel_rank
        == ReconfigureRankType.SHUTDOWN_CURRENT_RANK
    )
    # Coordinator received exact sparse active ranks notification.
    assert clients[0].scale_send_socket.sent == [["SCALE_ELASTIC_EP", 3, [0, 2, 3]]]

    # --- Phase 2: Scale back up DP3 [0, 2, 3] -> DP4 (assigns lowest free slot 1) ---
    started_expected_ranks: list[list[int]] = []

    class DummyHandshakeServer:
        def raise_if_failed(self) -> None:
            pass

        def stop(self) -> None:
            pass

    def fake_start_handshake(
        bootstrap: ReconfigureDistributedRequest,
        expected_new_ranks: list[int],
        num_redundant_experts: int,
        elastic_ep_max_dp_size: int,
    ) -> Any:
        started_expected_ranks.append(list(expected_new_ranks))
        # Simulate newly joined worker in slot 1 becoming ready in reconfig_store
        reconfig_store = stores_by_port[bootstrap.coord_store_port]
        for rank in expected_new_ranks:
            reconfig_store.set(f"eep_ready/{rank}", b"1")
        return DummyHandshakeServer()

    monkeypatch.setattr(
        coordinators[0], "_start_scale_up_handshake_server", fake_start_handshake
    )

    await asyncio.gather(*(coordinators[r].prepare(3, 4) for r in (0, 2, 3)))
    assert started_expected_ranks == [[1]]

    await asyncio.gather(*(coordinators[r].commit() for r in (0, 2, 3)))

    for r in (0, 2, 3):
        pc = clients[r].vllm_config.parallel_config
        assert pc.data_parallel_rank == r
        assert pc.data_parallel_size == 4
        assert pc._active_dp_ranks is None  # Normalized back to contiguous [0,1,2,3]
    assert clients[0].scale_send_socket.sent[-1] == [
        "SCALE_ELASTIC_EP",
        4,
        [0, 1, 2, 3],
    ]


@pytest.mark.asyncio
async def test_external_coordinator_rejects_mismatched_removed_dp_ranks():
    coordinator = ExternalElasticEPScaleCoordinator(
        cast("DPAsyncMPClient", SimpleNamespace())
    )
    epoch = "epoch-1"
    bootstrap = ReconfigureDistributedRequest(
        new_data_parallel_size=3,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29500,
        new_data_parallel_master_port_list=[29501],
        coord_store_port=29600,
        active_dp_ranks=[0, 2, 3],
    )
    store = DictStore(
        {
            coordinator.key("current_epoch"): epoch.encode(),
            coordinator.key(epoch, "bootstrap"): msgspec.msgpack.encode(bootstrap),
            coordinator.key(epoch, "prepared"): b"1",
        }
    )

    # Peer requesting [0, 1, 2] while rank 0 prepared [0, 2, 3] must fail fast.
    with pytest.raises(RuntimeError, match="already in progress"):
        await coordinator._wait_for_bootstrap(
            store,
            requested_new_dp_size=3,
            requested_active_dp_ranks=[0, 1, 2],
        )


# ---------------------------------------------------------------------------
# ParallelConfig.dp_group_rank & DPMetadata.make under sparse slots
# ---------------------------------------------------------------------------


def test_parallel_config_dp_group_rank_and_dp_metadata_sparse_slots():
    pc_contig = ParallelConfig(
        data_parallel_size=3,
        data_parallel_rank=2,
    )
    assert pc_contig.get_active_dp_ranks() == [0, 1, 2]
    assert pc_contig.dp_group_rank == 2

    pc_sparse = ParallelConfig(
        data_parallel_size=3,
        data_parallel_rank=3,
        _active_dp_ranks=[0, 2, 3],
    )
    assert pc_sparse.get_active_dp_ranks() == [0, 2, 3]
    assert pc_sparse.dp_group_rank == 2

    with pytest.raises(ValueError, match="must be in active DP ranks"):
        ParallelConfig(
            data_parallel_size=3,
            data_parallel_rank=1,
            _active_dp_ranks=[0, 2, 3],
        )

    # Hash must ignore _active_dp_ranks so DP config validation stays identical.
    assert hash_config(pc_sparse) == hash_config(pc_contig)

    # DPMetadata.make indexes num_tokens_across_dp_cpu by dp_group_rank (2),
    # not raw slot ID (3), avoiding IndexError on a 3-element tensor.
    tokens = torch.tensor([4, 6, 8], dtype=torch.int32)
    meta = DPMetadata.make(pc_sparse, num_tokens=8, num_tokens_across_dp_cpu=tokens)
    assert meta.num_tokens_across_dp_cpu.tolist() == [4, 6, 8]


def test_elastic_scaling_state_preserves_stable_dp_rank_on_commit(monkeypatch):
    from vllm.distributed.elastic_ep import elastic_state as es_mod

    class FakeGroup:
        def __init__(self, dense_rank: int):
            self._rank = dense_rank

        def rank(self) -> int:
            return self._rank

    class FakeEngineCore:
        def __init__(self, dp_group: Any, dp_rank: int):
            self.dp_group = dp_group
            self.dp_rank = dp_rank
            self.dp_store = object()
            self.engines_running = True
            self.current_wave = 2
            self.step_counter = 10

    class FakeExecutor:
        pass

    monkeypatch.setattr(
        es_mod, "stateless_destroy_torch_distributed_process_group", lambda grp: None
    )
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda tensor, op=None, group=None: None,
    )

    engine_core = FakeEngineCore(dp_group=FakeGroup(3), dp_rank=3)
    executor = FakeExecutor()
    new_pc = SimpleNamespace(data_parallel_size=3, data_parallel_rank=3)
    vllm_config = SimpleNamespace(parallel_config=new_pc)
    reconfig_request = ReconfigureDistributedRequest(
        new_data_parallel_size=3,
        new_data_parallel_rank=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_rank_local=ReconfigureRankType.KEEP_CURRENT_RANK,
        new_data_parallel_master_ip="127.0.0.1",
        new_data_parallel_master_port=29500,
        new_data_parallel_master_port_list=[29501],
        coord_store_port=29600,
        active_dp_ranks=[0, 2, 3],
    )
    state = es_mod.ElasticEPScalingState(
        model_executor=cast(Any, executor),
        engine_core=cast(Any, engine_core),
        vllm_config=cast(Any, vllm_config),
        new_parallel_config=cast(Any, new_pc),
        worker_type="existing",
        scale_type="scale_down",
        reconfig_request=reconfig_request,
    )
    # New dense Gloo rank for slot 3 inside [0, 2, 3] is 2, but engine_core.dp_rank
    # must stay at its stable slot ID (3).
    state.new_dp_group = FakeGroup(2)
    state.new_dp_store = object()
    state._commit_new_dp_group()
    assert engine_core.dp_rank == 3
    assert engine_core.dp_group is state.new_dp_group


def test_dplb_client_sparse_explicit_rank_routing():
    from collections import Counter

    from vllm.v1.engine.core_client import DPLBAsyncMPClient

    client = object.__new__(DPLBAsyncMPClient)
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.engine_ranks_managed = [0, 2, 3]
    client.core_engines = [r.to_bytes(2, "little") for r in [0, 2, 3]]
    client.lb_engines = [[0, 0, 0.0], [0, 0, 0.0], [0, 0, 0.0]]
    client.client_count = 1
    client.eng_start_index = 0

    req = SimpleNamespace(
        request_id="req-sparse-3",
        resumable=False,
        data_parallel_rank=3,
        pooling_params=None,
    )
    chosen = client.get_core_engine_for_request(cast(Any, req))
    assert chosen == (3).to_bytes(2, "little")

    # Requesting removed rank 1 raises ValueError rather than silently routing wrong.
    bad_req = SimpleNamespace(
        request_id="req-removed-1",
        resumable=False,
        data_parallel_rank=1,
        pooling_params=None,
    )
    with pytest.raises(ValueError):
        client.get_core_engine_for_request(cast(Any, bad_req))
