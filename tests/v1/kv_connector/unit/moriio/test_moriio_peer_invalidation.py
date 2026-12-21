# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stale peer session invalidation on MoRIIO transfer failures and timeouts."""

import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    LayerTransferPlan,
    MoRIIOAgentMetadata,
    MoRIIOConnectorMetadata,
    MoRIIOMode,
    RemoteAllocInfo,
    ReqMeta,
    TransferError,
    WriteTask,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_connector import (
    MoRIIOConnectorScheduler,
    MoRIIOConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
    MoRIIOWriter,
)
from vllm.v1.outputs import KVConnectorOutput

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

_STALE_PEER = "10.0.0.1:6301"
_OTHER_PEER = "10.0.0.1:63010"


def _agent_meta(engine_id: str, tag: bytes) -> MoRIIOAgentMetadata:
    return MoRIIOAgentMetadata(
        engine_id=engine_id,
        agent_metadata=tag,
        kv_caches_base_addr=[0],
        num_blocks=8,
        block_len=64,
        attn_backend_name="FLASH_ATTN",
    )


def _populate_peer_caches(
    worker: MoRIIOConnectorWorker,
    peer_id: str,
    *,
    tag: bytes,
    include_tp_key: bool = False,
) -> None:
    keys = [f"{peer_id}_dp0"]
    if include_tp_key:
        keys.append(f"{peer_id}_dp0_tp1")
    worker._eager_handshaked_engines.add(peer_id)
    worker.load_ready_flag[peer_id] = True
    worker.write_ready_flags[peer_id] = True
    for key in keys:
        worker._remote_agents[key] = {f"agent-{key}"}
        worker.layer_name_to_remote_kv_cache_metadata[key] = {"layer0": [tag]}
        worker.remote_moriio_metadata[key] = _agent_meta(key, tag)
        worker.built_write_session[key] = [f"session-{key}-{tag.decode()}"]


def _make_read_worker(world_size: int = 1) -> MoRIIOConnectorWorker:
    wrapper = MoRIIOWrapper()
    wrapper.local_memory_registered = True
    wrapper.moriio_engine = SimpleNamespace(allocate_transfer_uid=lambda: 1)
    vars(wrapper).update(
        send_notify=lambda *a, **kw: None,
        waiting_for_transfer_complete=lambda *a, **kw: None,
        get_unpack_memory_metadata=lambda x: x,
        build_session=lambda local_m, remote_m: ("fresh-session", local_m, remote_m),
    )

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    vars(worker).update(
        is_producer=False,
        mode=MoRIIOMode.READ,
        world_size=world_size,
        tp_rank=0,
        dp_rank=0,
        use_mla=False,
        _single_kv_cache_group=True,
        _has_mamba=False,
        moriio_config=SimpleNamespace(
            recv_abort_timeout=10.0,
            transfer_timeout=10.0,
            backend="rdma",
            qp_per_transfer=1,
        ),
        moriio_wrapper=wrapper,
        tp_group=SimpleNamespace(cpu_group=None),
        _handshake_lock=threading.RLock(),
        _handshake_initiation_executor=ThreadPoolExecutor(max_workers=1),
        _handshake_futures={},
        _handshake_cooldowns={},
        _eager_handshaked_engines=set(),
        _remote_agents={},
        layer_name_to_local_kv_cache_metadata={"layer0": [b"local"]},
        layer_name_to_remote_kv_cache_metadata={},
        remote_moriio_metadata={},
        built_write_session=defaultdict(list),
        load_ready_flag={},
        write_ready_flags={},
        _ready_requests=queue.Queue(),
        _recving_transfers=defaultdict(dict),
        _recving_transfers_callback_addr={},
        _recving_transfers_start={},
        _recving_transfers_engine_id={},
        _recving_local_blocks={},
        _invalid_block_ids=set(),
        _failed_sync_recving=set(),
        _unzeroed_read_block_ids=set(),
        _failed_read_block_ids_to_zero=set(),
        _peers_to_invalidate=set(),
        _reads_issued_this_step=[],
        transfer_id_to_request_id={},
    )
    return worker


class _FakeStatus:
    def __init__(self, *, succeeded: bool = False, failed: bool = False):
        self._succeeded = succeeded
        self._failed = failed

    def Succeeded(self) -> bool:
        return self._succeeded

    def Failed(self) -> bool:
        return self._failed

    def Message(self) -> str:
        return "transport retry counter exceeded" if self._failed else ""

    def Code(self) -> str:
        return "ERR_RDMA_OP" if self._failed else "IN_PROGRESS"


@pytest.mark.parametrize("failure_kind", ["failed", "timeout"])
def test_read_failure_and_timeout_invalidate_stale_peer_and_rehandshake(
    monkeypatch: pytest.MonkeyPatch, failure_kind: str
) -> None:
    worker = _make_read_worker(world_size=1)
    try:
        _populate_peer_caches(worker, _STALE_PEER, tag=b"boot1", include_tp_key=True)
        _populate_peer_caches(worker, _OTHER_PEER, tag=b"other")

        status = (
            _FakeStatus(failed=True)
            if failure_kind == "failed"
            else _FakeStatus(succeeded=False, failed=False)
        )
        worker._recving_transfers["req-1"]["layer0"] = [status]
        worker._recving_transfers_callback_addr["req-1"] = (
            "10.0.0.1",
            ("61005",),
            "tx-1",
        )
        worker._recving_transfers_start["req-1"] = (
            time.monotonic() - 20.0 if failure_kind == "timeout" else time.monotonic()
        )
        worker._recving_transfers_engine_id["req-1"] = _STALE_PEER
        worker._recving_local_blocks["req-1"] = [0]

        assert worker._pop_done_transfers() == set()
        assert worker._invalid_block_ids == {0}

        # All five peer caches + ready flags for _STALE_PEER must be evicted.
        assert _STALE_PEER not in worker._eager_handshaked_engines
        assert _STALE_PEER not in worker.load_ready_flag
        assert _STALE_PEER not in worker.write_ready_flags
        for cache in (
            worker._remote_agents,
            worker.layer_name_to_remote_kv_cache_metadata,
            worker.remote_moriio_metadata,
            worker.built_write_session,
        ):
            assert f"{_STALE_PEER}_dp0" not in cache
            assert f"{_STALE_PEER}_dp0_tp1" not in cache
            # Unrelated peer sharing a numeric prefix must stay cached.
            assert f"{_OTHER_PEER}_dp0" in cache
        assert _OTHER_PEER in worker._eager_handshaked_engines

        # Next step against the restarted peer on the same host:port re-handshakes
        # and builds a fresh session from the new metadata.
        handshakes: list[str] = []

        def fake_handshake(host, port, tp_size, expected_eid, dp_rank, tp_rank):
            handshakes.append(expected_eid)
            worker.layer_name_to_remote_kv_cache_metadata[expected_eid] = {
                "layer0": [b"boot2"]
            }
            worker.remote_moriio_metadata[expected_eid] = _agent_meta(
                expected_eid, b"boot2"
            )
            return {f"agent-{expected_eid}-boot2"}

        monkeypatch.setattr(worker, "_moriio_handshake", fake_handshake)
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
        read_calls: list[str] = []
        monkeypatch.setattr(
            worker,
            "_read_blocks_for_req",
            lambda req_id, meta: read_calls.append(req_id),
        )

        meta = MoRIIOConnectorMetadata()
        meta.reqs_to_recv["req-2"] = ReqMeta(
            transfer_id="tx-2",
            local_block_ids=[[1]],
            remote_block_ids=[[1]],
            remote_host="10.0.0.1",
            remote_port=6301,
            remote_handshake_port=6301,
            remote_notify_port=61005,
            remote_engine_id=_STALE_PEER,
            tp_size=1,
            remote_dp_size=1,
        )
        worker.start_load_kv(meta)

        assert handshakes == [f"{_STALE_PEER}_dp0"]
        assert read_calls == ["req-2"]
        assert _STALE_PEER in worker._eager_handshaked_engines
        sessions, peer_meta = worker._get_built_session(f"{_STALE_PEER}_dp0")
        assert sessions == [("fresh-session", b"local", b"boot2")]
        assert peer_meta.agent_metadata == b"boot2"
    finally:
        worker.shutdown()


def test_multi_tp_read_failure_invalidates_peer_in_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With TP > 1, a single rank's read failure must propagate via scheduler
    metadata so every TP rank evicts the peer together before all_reduce."""
    rank0 = _make_read_worker(world_size=2)
    rank1 = _make_read_worker(world_size=2)
    rank1.tp_rank = 1
    try:
        for w in (rank0, rank1):
            _populate_peer_caches(w, _STALE_PEER, tag=b"boot1")

        # Only rank 0 sees a read failure; rank 1's read succeeds.
        rank0._recving_transfers["req-1"]["layer0"] = [_FakeStatus(failed=True)]
        rank0._recving_transfers_callback_addr["req-1"] = (
            "10.0.0.1",
            ("61005",),
            "tx-1",
        )
        rank0._recving_transfers_start["req-1"] = time.monotonic()
        rank0._recving_transfers_engine_id["req-1"] = _STALE_PEER
        rank0._recving_local_blocks["req-1"] = [0]

        rank1._recving_transfers["req-1"]["layer0"] = [_FakeStatus(succeeded=True)]
        rank1._recving_transfers_callback_addr["req-1"] = (
            "10.0.0.1",
            ("61006",),
            "tx-1",
        )
        rank1._recving_transfers_start["req-1"] = time.monotonic()
        rank1._recving_transfers_engine_id["req-1"] = _STALE_PEER
        rank1._recving_local_blocks["req-1"] = [0]

        assert rank0._pop_done_transfers() == set()
        assert rank1._pop_done_transfers() == {"tx-1"}

        # Rank 0 must not unilaterally drop _eager_handshaked_engines before
        # scheduler fan-out, or rank 0 and rank 1 would diverge at all_reduce.
        assert _STALE_PEER in rank0._eager_handshaked_engines
        assert _STALE_PEER in rank1._eager_handshaked_engines

        wm0 = rank0.build_connector_worker_meta()
        wm1 = rank1.build_connector_worker_meta()
        assert wm0 is not None
        assert wm0.invalidated_peers == {_STALE_PEER}
        assert wm1 is None
        assert rank0.build_connector_worker_meta() is None

        # Scheduler ingests aggregated worker metadata and broadcasts to all ranks.
        scheduler = MoRIIOConnectorScheduler.__new__(MoRIIOConnectorScheduler)
        vars(scheduler).update(
            is_producer=False,
            mode=MoRIIOMode.READ,
            _write_recvs_in_flight={},
            _failed_read_block_ids_to_zero=set(),
            _invalidated_peers=set(),
            _reqs_need_recv={},
            _reqs_need_save={},
            _reqs_need_send={},
            _reqs_need_abort={},
            _req_kv_params={},
            _attn_group_ids=[0],
            transfer_id_to_request_id={},
        )
        scheduler.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=wm0)
        )
        sched_out = SimpleNamespace(
            new_block_ids_to_zero=[],
            has_sync_kv_loads=False,
            kv_cache_block_copies=[],
        )
        next_meta = scheduler.build_connector_meta(sched_out)
        assert isinstance(next_meta, MoRIIOConnectorMetadata)
        assert next_meta.invalidated_peers == {_STALE_PEER}

        # Both ranks apply the broadcast before eager handshake and re-handshake
        # together.
        handshaked_ranks: list[int] = []
        monkeypatch.setattr(torch.distributed, "all_reduce", lambda *a, **kw: None)
        for rank_idx, w in enumerate((rank0, rank1)):

            def _hs(
                host,
                port,
                tp_size,
                expected_eid,
                dp_rank,
                tp_rank,
                *,
                worker_ref=w,
                r=rank_idx,
            ):
                handshaked_ranks.append(r)
                worker_ref.layer_name_to_remote_kv_cache_metadata[expected_eid] = {
                    "layer0": [b"boot2"]
                }
                worker_ref.remote_moriio_metadata[expected_eid] = _agent_meta(
                    expected_eid, b"boot2"
                )
                return {f"agent-{expected_eid}-boot2"}

            monkeypatch.setattr(w, "_moriio_handshake", _hs)
            monkeypatch.setattr(w, "_read_blocks_for_req", lambda *a, **kw: None)

            step_meta = MoRIIOConnectorMetadata()
            step_meta.invalidated_peers = set(next_meta.invalidated_peers)
            step_meta.reqs_to_recv["req-2"] = ReqMeta(
                transfer_id="tx-2",
                local_block_ids=[[1]],
                remote_block_ids=[[1]],
                remote_host="10.0.0.1",
                remote_port=6301,
                remote_handshake_port=6301,
                remote_notify_port=61005,
                remote_engine_id=_STALE_PEER,
                tp_size=2,
                remote_dp_size=1,
            )
            w.start_load_kv(step_meta)

        assert handshaked_ranks == [0, 1]
        for w in (rank0, rank1):
            assert w.remote_moriio_metadata[f"{_STALE_PEER}_dp0"].agent_metadata == (
                b"boot2"
            )
    finally:
        rank0.shutdown()
        rank1.shutdown()


@pytest.mark.parametrize("failure_path", ["execute_error", "finalize_transfer_error"])
def test_write_failure_invalidates_stale_peer_for_rehandshake(
    failure_path: str,
) -> None:
    wrapper = MoRIIOWrapper()
    wrapper.local_memory_registered = True
    wrapper.moriio_engine = SimpleNamespace(allocate_transfer_uid=lambda: 1)
    vars(wrapper).update(send_notify=lambda *a, **kw: None)

    worker = MoRIIOConnectorWorker.__new__(MoRIIOConnectorWorker)
    vars(worker).update(
        is_producer=True,
        mode=MoRIIOMode.WRITE,
        world_size=1,
        tp_rank=0,
        pp_rank=0,
        pp_size=1,
        moriio_wrapper=wrapper,
        moriio_config=SimpleNamespace(defer_timeout=60.0),
        _handshake_lock=threading.RLock(),
        _eager_handshaked_engines=set(),
        _remote_agents={},
        layer_name_to_local_kv_cache_metadata={"layer0": [b"local"]},
        layer_name_to_remote_kv_cache_metadata={},
        remote_moriio_metadata={},
        built_write_session=defaultdict(list),
        load_ready_flag={},
        write_ready_flags={},
        _is_mamba_layer=lambda layer: False,
    )
    _populate_peer_caches(worker, _STALE_PEER, tag=b"boot1", include_tp_key=True)
    _populate_peer_caches(worker, _OTHER_PEER, tag=b"other")

    def _submit(*args):
        if failure_path == "execute_error":
            raise TransferError("RDMA write failed against dead peer")
        return _FakeStatus(failed=True)

    worker.built_write_session[f"{_STALE_PEER}_dp0"] = [
        SimpleNamespace(batch_write=_submit)
    ]

    writer = MoRIIOWriter(worker)
    vars(writer).update(
        ensure_worker_started=lambda: None,
        _prepare_transfer_plan=lambda task, *a, **kw: LayerTransferPlan(
            task.request_id, task.transfer_id, task.layer_name, 0, [0], [0], [8]
        ),
    )
    allocation = RemoteAllocInfo([[2]])
    wrapper.done_remote_allocate_req_dict["tx-w1"] = allocation

    task = WriteTask(
        request_id="req-w1",
        transfer_id="tx-w1",
        dst_engine_id=_STALE_PEER,
        local_block_ids=[[1]],
        remote_block_ids_hint=None,
        layer_name="layer0",
        event=SimpleNamespace(synchronize=lambda: None),
        remote_notify_port=61005,
        remote_ip="10.0.0.1",
        remote_tp_size=1,
    )
    assert writer.schedule_write(task)
    queued = writer._write_task_q.get_nowait()

    if failure_path == "execute_error":
        writer._deferred_tasks.append(queued)
        writer._process_deferred_tasks()
    else:
        writer._execute_write_task(queued)
        with pytest.raises(TransferError, match="transport retry counter exceeded"):
            writer.seal_pending_transfers()

    assert _STALE_PEER not in worker.write_ready_flags
    assert _STALE_PEER not in worker.load_ready_flag
    assert _STALE_PEER not in worker._eager_handshaked_engines
    for cache in (
        worker._remote_agents,
        worker.layer_name_to_remote_kv_cache_metadata,
        worker.remote_moriio_metadata,
        worker.built_write_session,
    ):
        assert f"{_STALE_PEER}_dp0" not in cache
        assert f"{_STALE_PEER}_dp0_tp1" not in cache
        assert f"{_OTHER_PEER}_dp0" in cache
