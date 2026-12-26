# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for bi-directional KV cache transfer between P and D nodes.

Tests cover the new behaviors added by the bi-directional KV transfer PR:
1. P-node scheduler lifecycle: P pulls KV from D using remote_block_ids,
   eliminating redundant prefill computation in multi-turn conversations.
2. P-node metadata: NixlConnectorMetadata correctly populates recv metadata
   when P pulls KV from D (do_remote_decode=True + remote_block_ids).
3. P-node worker: start_load_kv processes reqs_to_recv for KV pull from D.
4. D-node request_finished: returns kv_transfer_params with remote_block_ids
   and remote_num_tokens so P can pull KV in future turns.
5. Edge cases:
   - No double read after reschedule (_remote_blocks_processed flag)
   - remote_num_tokens bounded by block capacity (num_computed_tokens)
   - kv_recompute_threshold skips small transfers
   - P-node holds blocks for D after finishing
   - Cache MISS first turn falls back to local prefill
   - Partial remote coverage: P pulls partial, computes the rest
   - _remote_blocks_processed flag persists across reschedules

P-node flags: do_remote_prefill=False (prefill locally),
do_remote_decode=True (don't decode locally, send KV to D).
P pulls KV from D when remote_block_ids is not None and
external tokens > 0.
"""

import copy
import time
from unittest.mock import patch

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlConnector,
    NixlConnectorMetadata,
    NixlPushConnector,
)
from vllm.forward_context import ForwardContext
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
)
from vllm.v1.request import RequestStatus

from .test_nixl_connector import FakeNixlConnectorWorker, FakeNixlWrapper
from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    maybe_update_block_size,
)

pytestmark = pytest.mark.cpu_test

# Common extra config for all bi-directional KV transfer tests.
BIDIR_KV_EXTRA_CONFIG = {"bidirectional_kv_xfer": True, "kv_recompute_threshold": 0}


@pytest.mark.parametrize("connector_cls", [NixlConnector, NixlPushConnector])
@pytest.mark.parametrize("connector_role", list(KVConnectorRole))
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_pp_producer_rejects_bidirectional_reads(
    default_vllm_config, dist_init, connector_cls, connector_role
):
    """A PP producer cannot become a receiver on the second turn either."""
    block_size = maybe_update_block_size(16)
    config = create_vllm_config(
        kv_role="kv_producer",
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
        block_size=block_size,
    )
    config.parallel_config.pipeline_parallel_size = 2

    with pytest.raises(NotImplementedError, match="NIXL connectors.*bidirectional"):
        connector_cls(
            config,
            connector_role,
            make_kv_cache_config(block_size=block_size),
        )


# Helpers


def _make_p_node_turn2_request(
    request_id, block_size, num_tokens, num_remote_blocks=3, remote_num_tokens=None
):
    """Create a P-node Turn 2 request with remote_block_ids from D."""
    request = create_request(
        request_id=request_id,
        block_size=block_size,
        num_tokens=num_tokens,
        do_remote_decode=True,
    )
    if remote_num_tokens is None:
        remote_num_tokens = num_remote_blocks * block_size
    assert request.kv_transfer_params is not None
    request.kv_transfer_params["remote_block_ids"] = [list(range(num_remote_blocks))]
    request.kv_transfer_params["remote_num_tokens"] = remote_num_tokens
    request.kv_transfer_params["remote_engine_id"] = "decode-engine"
    request.kv_transfer_params["remote_request_id"] = f"decode-{request_id}"
    request.kv_transfer_params["remote_host"] = "decode-host"
    request.kv_transfer_params["remote_port"] = 5678
    return request


def _make_connector_with_fake_worker(
    hand_shake_latency=0, cycles_before_done=0, do_handshake=True
):
    """Create a NixlConnector with FakeNixlConnectorWorker."""
    block_size = maybe_update_block_size(32)
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG, block_size=block_size
    )
    kv_cache_config = make_kv_cache_config(block_size=block_size, num_blocks=2)
    connector = NixlConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)
    connector.connector_worker = FakeNixlConnectorWorker(
        vllm_config,
        connector.engine_id,
        hand_shake_latency=hand_shake_latency,
        kv_cache_config=kv_cache_config,
    )
    worker = connector.connector_worker
    assert isinstance(worker.nixl_wrapper, FakeNixlWrapper)
    worker.kv_cache_layout = "LBHNC"
    if do_handshake:
        remote_agents, _ = worker._nixl_handshake(
            host="localhost",
            port=1234,
            remote_tp_size=1,
            expected_engine_id=FakeNixlConnectorWorker.REMOTE_ENGINE_ID,
        )
        worker._remote_agents[FakeNixlConnectorWorker.REMOTE_ENGINE_ID] = remote_agents
    return connector, worker


def _make_p_node_recv_metadata(request_id, local_blocks, remote_blocks):
    """Build NixlConnectorMetadata for P-node pulling KV from D."""
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id=request_id,
        local_block_ids=(local_blocks,),
        kv_transfer_params={
            "do_remote_prefill": False,
            "do_remote_decode": True,
            "remote_block_ids": (remote_blocks,),
            "remote_engine_id": FakeNixlConnectorWorker.REMOTE_ENGINE_ID,
            "remote_request_id": f"decode-{request_id}",
            "remote_host": "localhost",
            "remote_port": 1234,
            "remote_tp_size": 1,
        },
    )
    return meta


def _do_load_kv(connector, metadata):
    """Bind metadata and call start_load_kv."""
    connector.bind_connector_metadata(metadata)
    ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
    connector.start_load_kv(ctx)


# 1. P-node scheduler lifecycle tests


def test_multiturn_lifecycle():
    """Full two-turn lifecycle on the P node:
    Turn 1: P prefills locally (do_remote_prefill=False), sends KV to D
    (do_remote_decode=True). Finishes LENGTH_CAPPED with remote_block_ids.
    Turn 2: P receives remote_block_ids from D. P pulls KV from D because
    remote_block_ids is not None and external tokens > 0. Computes only
    new tokens, finishes LENGTH_CAPPED."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size

    t1 = create_request(
        request_id=100, block_size=BS, num_tokens=int(BS * 2.5), do_remote_decode=True
    )
    scheduler.add_request(t1)
    t1_id = t1.request_id
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[t1])
    eco = scheduler.update_from_output(so, mro)
    assert t1.status == RequestStatus.FINISHED_LENGTH_CAPPED
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv and sum(len(g) for g in kv["remote_block_ids"]) > 0
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)

    t2 = _make_p_node_turn2_request(200, BS, int(BS * 2.5))
    scheduler.add_request(t2)
    t2_id = t2.request_id
    so = scheduler.schedule()
    assert t2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={t2_id})
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[t2])
    scheduler.update_from_output(so, mro)
    assert t2.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={t1_id, t2_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_first_turn_no_remote_blocks():
    """First turn: P has no remote_block_ids from D yet.
    Standard local prefill, returns kv_transfer_params for future turns."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=3, block_size=BS, num_tokens=int(BS * 2.5), do_remote_decode=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    assert req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
    mro = create_model_runner_output(reqs=[req])
    eco = scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert eco[0].outputs[0].kv_transfer_params is not None
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_abort_p_side_during_send():
    """P-side do_remote_decode=True: blocks held until finished_sending."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=42, block_size=BS, num_tokens=int(BS * 2.5), do_remote_decode=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req_id in scheduler.requests
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    assert req_id in scheduler.requests
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_abort_p_side_non_length_capped():
    """P-side abort with non-LENGTH_CAPPED → immediate block free."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=44, block_size=BS, num_tokens=int(BS * 2.5), do_remote_decode=True
    )
    assert req.sampling_params is not None
    req.sampling_params.max_tokens = 100
    req.max_tokens = 100
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    scheduler.finish_requests([req_id], RequestStatus.FINISHED_ABORTED)
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None
    assert req_id in conn._reqs_not_processed
    assert req_id not in scheduler.requests
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    assert_scheduler_empty(scheduler)


def test_remote_blocks_exceed_prompt_tokens():
    """D provides more remote tokens than P's prompt needs.
    P caps external tokens to prompt length."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    NUM_TOKENS = int(BS * 2.5)
    req = _make_p_node_turn2_request(
        300, BS, NUM_TOKENS, num_remote_blocks=5, remote_num_tokens=5 * BS
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.num_computed_tokens == NUM_TOKENS
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={req_id})
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_p_node_pulls_partial_last_block_from_d():
    """D sends remote_block_ids with partially filled last block.
    remote_num_tokens < len(remote_block_ids) * block_size.
    P pulls only remote_num_tokens worth of external tokens."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    num_remote_blocks = 3
    remote_num_tokens = int(BS * 2.5)
    assert remote_num_tokens < num_remote_blocks * BS
    NUM_TOKENS = int(BS * 3.5)
    req = _make_p_node_turn2_request(
        400,
        BS,
        NUM_TOKENS,
        num_remote_blocks=num_remote_blocks,
        remote_num_tokens=remote_num_tokens,
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={req_id})
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    assert len(scheduler.running) == 1
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


# 2. P-node metadata tests


def test_add_new_req_to_recv_populates_remote_meta():
    """add_new_req_to_recv correctly populates RemoteMeta for P-node
    bi-directional KV pull from D."""
    meta = NixlConnectorMetadata()
    kv_params = {
        "remote_block_ids": [[0, 1, 2]],
        "remote_engine_id": "decode-engine",
        "remote_request_id": "decode-req-123",
        "remote_host": "decode-host",
        "remote_port": 5678,
    }
    local_block_ids = ([10, 11, 12],)
    meta.add_new_req_to_recv(
        request_id="test-req",
        local_block_ids=local_block_ids,
        kv_transfer_params=kv_params,
    )
    assert "test-req" in meta.reqs_to_recv
    rm = meta.reqs_to_recv["test-req"]
    assert rm.remote is not None
    assert rm.remote.block_ids == kv_params["remote_block_ids"]
    assert rm.remote.engine_id == "decode-engine"
    assert rm.remote.request_id == "decode-req-123"
    assert rm.remote.host == "decode-host"
    assert rm.remote.port == 5678
    assert rm.local_block_ids == local_block_ids


def test_build_connector_meta_recv_entries():
    """P-node scheduler: do_remote_decode=True + remote_block_ids →
    _reqs_need_recv populated, build_connector_meta produces reqs_to_recv."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = _make_p_node_turn2_request(1, BS, int(BS * 2.5))
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert req_id in meta.reqs_to_recv
    rm = meta.reqs_to_recv[req_id]
    assert rm.remote is not None
    assert rm.remote.engine_id == "decode-engine"


def test_build_connector_meta_clears_reqs_need_recv():
    """After build_connector_meta, _reqs_need_recv is cleared."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = _make_p_node_turn2_request(2, BS, int(BS * 2.5))
    scheduler.add_request(req)
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None
    scheduler.schedule()
    assert len(conn._reqs_need_recv) == 0


def test_build_connector_meta_multiple_requests():
    """Multiple P-node requests all included in reqs_to_recv."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    reqs = [_make_p_node_turn2_request(10 + i, BS, int(BS * 2.5)) for i in range(3)]
    for r in reqs:
        scheduler.add_request(r)
    so = scheduler.schedule()
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert len(meta.reqs_to_recv) == 3
    for r in reqs:
        assert r.request_id in meta.reqs_to_recv


# 3. P-node worker tests (FakeNixlWrapper)


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_p_node_pull_kv_from_d(dist_init):
    """P node pulls KV from D via start_load_kv with reqs_to_recv."""
    connector, worker = _make_connector_with_fake_worker()
    meta = _make_p_node_recv_metadata("req-p1", [10, 11, 12], [20, 21, 22])
    _do_load_kv(connector, meta)
    assert "req-p1" in worker._recving_metadata
    _, done_recving = connector.get_finished(finished_req_ids=set())
    assert "req-p1" in done_recving


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_p_node_pull_then_send_kv(dist_init):
    """Full P-node bi-directional: pull KV from D → prefill →
    send KV back to D via notification."""
    connector, worker = _make_connector_with_fake_worker()
    meta = _make_p_node_recv_metadata("req-p2", [10, 11], [20, 21])
    _do_load_kv(connector, meta)
    _, done_recving = connector.get_finished(finished_req_ids=set())
    assert "req-p2" in done_recving
    worker._reqs_to_send["req-p2"] = time.perf_counter() + 60
    worker._reqs_to_process.add("req-p2")
    notif = f"req-p2:{worker.world_size}".encode()
    orig = worker.nixl_wrapper.get_new_notifs
    worker.nixl_wrapper.get_new_notifs = lambda: {"agent": [notif]}
    done_sending, _ = connector.get_finished(finished_req_ids=set())
    assert "req-p2" in done_sending
    worker.nixl_wrapper.get_new_notifs = orig


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_p_node_deferred_pull_on_no_handshake(dist_init):
    """P defers KV pull when no prior handshake exists."""
    connector, worker = _make_connector_with_fake_worker(
        hand_shake_latency=0, do_handshake=False
    )
    meta = _make_p_node_recv_metadata("req-p3", [10, 11], [20, 21])
    _do_load_kv(connector, meta)
    assert "req-p3" in worker._recving_metadata
    timeout = 3.0
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        connector.bind_connector_metadata(NixlConnectorMetadata())
        ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})
        connector.start_load_kv(ctx)
        _, done = connector.get_finished(finished_req_ids=set())
        if "req-p3" in done:
            return
        time.sleep(0.2)
    raise AssertionError("Transfer did not complete after async handshake")


# 4. D-node request_finished returns kv_transfer_params (new behavior)


def test_d_node_request_finished_returns_kv_params():
    """D-node request_finished returns kv_transfer_params with
    do_remote_decode=True, remote_block_ids, remote_num_tokens
    for P to pull. These params go directly to P node."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=1, block_size=BS, num_tokens=int(BS * 2.5), do_remote_prefill=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    eco = scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    assert req.status == RequestStatus.FINISHED_STOPPED
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    assert kv["do_remote_decode"] is True
    assert kv["do_remote_prefill"] is False
    assert "remote_block_ids" in kv
    assert "remote_num_tokens" in kv
    assert kv["remote_num_tokens"] > 0


def test_d_node_request_finished_delays_block_free():
    """D-node holds blocks (delay_free=True) until P reads them."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=2, block_size=BS, num_tokens=int(BS * 2.5), do_remote_prefill=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    assert req_id in scheduler.requests
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None
    assert req_id in conn._reqs_need_send


def test_d_node_request_finished_remote_num_tokens():
    """D-node kv_transfer_params includes correct remote_num_tokens."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=3, block_size=BS, num_tokens=int(BS * 2.5), do_remote_prefill=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    eco = scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    assert kv["remote_num_tokens"] > 0
    assert sum(len(g) for g in kv["remote_block_ids"]) > 0


def test_d_node_partial_last_block_remote_num_tokens():
    """D-node: remote_num_tokens < len(remote_block_ids) * block_size
    when last block is partially filled."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=5, block_size=BS, num_tokens=int(BS * 2.5), do_remote_prefill=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    eco = scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    total_blocks = sum(len(g) for g in kv["remote_block_ids"])
    assert total_blocks == 3
    assert kv["remote_num_tokens"] < total_blocks * BS
    assert kv["remote_num_tokens"] > 0


# 5. Edge case tests


def test_no_double_read_blocks_after_reschedule():
    """Edge case 1: update_state_after_alloc called twice for the same
    bidirectional request (once on initial schedule, once after
    WAITING_FOR_REMOTE_KVS → reschedule). The _remote_blocks_processed
    flag must prevent the request from being added to _reqs_need_recv
    twice, which would cause P to read D's blocks twice."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = _make_p_node_turn2_request(500, BS, int(BS * 2.5))
    scheduler.add_request(req)
    req_id = req.request_id
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None

    # First schedule: request enters WAITING_FOR_REMOTE_KVS,
    # _reqs_need_recv populated then cleared by build_connector_meta.
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert req_id in meta.reqs_to_recv
    # _reqs_need_recv should be cleared after build_connector_meta
    assert len(conn._reqs_need_recv) == 0

    # Simulate recv completion
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={req_id})
    scheduler.update_from_output(so, mro)

    # Second schedule after recv: update_state_after_alloc called again.
    # The _remote_blocks_processed flag should prevent re-entry.
    so = scheduler.schedule()
    meta2 = so.kv_connector_metadata
    assert isinstance(meta2, NixlConnectorMetadata)
    # Must NOT be in reqs_to_recv again
    assert req_id not in meta2.reqs_to_recv

    # Clean up
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_remote_num_tokens_bounded_by_blocks():
    """Edge case 2: D-node request_finished must return
    remote_num_tokens <= len(remote_block_ids) * block_size.
    request.num_tokens includes the last sampled token which has no KV
    in the cache, so remote_num_tokens must use num_computed_tokens."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=501,
        block_size=BS,
        num_tokens=int(BS * 2.5),
        do_remote_prefill=True,
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    eco = scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    total_blocks = sum(len(g) for g in kv["remote_block_ids"])
    max_tokens_in_blocks = total_blocks * BS
    assert kv["remote_num_tokens"] <= max_tokens_in_blocks, (
        f"remote_num_tokens ({kv['remote_num_tokens']}) exceeds "
        f"block capacity ({max_tokens_in_blocks})"
    )
    assert kv["remote_num_tokens"] > 0


def test_kv_recompute_threshold_skips_small_transfer():
    """Edge case 3: When remote tokens are below kv_recompute_threshold,
    P should skip the remote pull and compute locally instead of
    entering WAITING_FOR_REMOTE_KVS."""
    threshold = 256
    vllm_config = create_vllm_config(
        kv_connector_extra_config={
            "bidirectional_kv_xfer": True,
            "kv_recompute_threshold": threshold,
        },
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size

    # Create request where remote tokens (48) < threshold (256)
    req = _make_p_node_turn2_request(
        502,
        BS,
        int(BS * 2.5),
        num_remote_blocks=3,
        remote_num_tokens=3 * BS,
    )
    scheduler.add_request(req)
    so = scheduler.schedule()
    # Should NOT enter WAITING_FOR_REMOTE_KVS — threshold not met
    assert req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.status == RequestStatus.RUNNING

    # Clean up
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req.request_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_p_node_finished_holds_blocks_for_d():
    """Edge case 4: P-node finishes with FINISHED_LENGTH_CAPPED and
    do_remote_decode=True. P must hold blocks (delay_free=True) and
    return kv_transfer_params with do_remote_prefill=True so D can
    read P's blocks."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=503,
        block_size=BS,
        num_tokens=int(BS * 2.5),
        do_remote_decode=True,
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[req])
    eco = scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    # P-node finished: should tell D to pull (do_remote_prefill=True)
    assert kv["do_remote_prefill"] is True
    assert kv["do_remote_decode"] is False
    assert "remote_block_ids" in kv
    assert sum(len(g) for g in kv["remote_block_ids"]) > 0
    # Blocks should be held (request still tracked)
    assert req_id in scheduler.requests

    # Clean up: simulate D reading and notifying
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_cache_miss_first_turn_no_remote_pull():
    """Edge case 5: First turn with do_remote_decode=True but no
    remote_block_ids (cache MISS). P should prefill locally with
    num_external_tokens=0 and not enter WAITING_FOR_REMOTE_KVS."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=504,
        block_size=BS,
        num_tokens=int(BS * 2.5),
        do_remote_decode=True,
    )
    # No remote_block_ids set — this is a cache MISS
    assert req.kv_transfer_params is not None
    assert req.kv_transfer_params.get("remote_block_ids") is None
    scheduler.add_request(req)
    so = scheduler.schedule()
    # Should NOT wait for remote KVs
    assert req.status != RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req.status == RequestStatus.RUNNING

    # Clean up
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req.request_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_partial_remote_tokens_less_than_prompt():
    """Edge case 6: D's remote_num_tokens covers only part of P's
    prompt. P should pull remote_num_tokens worth of external tokens
    and compute the rest locally."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    NUM_TOKENS = int(BS * 4.5)  # 72 tokens
    # D provides only 2 blocks (32 tokens) out of 72
    req = _make_p_node_turn2_request(
        505,
        BS,
        NUM_TOKENS,
        num_remote_blocks=2,
        remote_num_tokens=2 * BS,
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    # num_computed_tokens should reflect the external tokens pulled
    # (capped to remote_num_tokens, not full prompt)
    assert req.num_computed_tokens < NUM_TOKENS

    # Complete the transfer and finish
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={req_id})
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


def test_remote_blocks_processed_flag_persists():
    """Edge case 7: After recv completes and request is rescheduled,
    the _remote_blocks_processed flag in kv_transfer_params prevents
    the bidirectional path from re-entering _reqs_need_recv."""
    vllm_config = create_vllm_config(
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = _make_p_node_turn2_request(506, BS, int(BS * 2.5))
    scheduler.add_request(req)
    req_id = req.request_id
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None

    # First schedule → WAITING_FOR_REMOTE_KVS
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)

    # Recv completes
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_recving={req_id})
    scheduler.update_from_output(so, mro)

    # Verify the flag is set
    assert req.kv_transfer_params.get("_remote_blocks_processed") is True

    # Next schedule: update_state_after_alloc is called again.
    # _reqs_need_recv must NOT contain this request.
    so = scheduler.schedule()
    assert req_id not in conn._reqs_need_recv
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert req_id not in meta.reqs_to_recv

    # Clean up
    mro = create_model_runner_output(reqs=[req])
    scheduler.update_from_output(so, mro)
    so = scheduler.schedule()
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    so = scheduler.schedule()
    mro = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    mro.kv_connector_output = KVConnectorOutput(finished_sending={req_id})
    scheduler.update_from_output(so, mro)
    assert_scheduler_empty(scheduler)


# 6. Turn-2 deadline expiry check (P declines reading expired D blocks)

_REMOTE = FakeNixlConnectorWorker.REMOTE_ENGINE_ID


@pytest.mark.parametrize(
    ("offset", "expiry_delta", "expect_declined"),
    [
        # offset known + deadline expired/near-expiry -> decline & recompute.
        pytest.param(0.0, -10.0, True, id="expired"),
        # offset applied before comparison: +50s in D's clock is expired locally
        # when D is 100s ahead.
        pytest.param(100.0, 50.0, True, id="offset_makes_expired"),
        # within the default 5s safety margin -> treated as expired.
        pytest.param(0.0, 2.0, True, id="near_expiry_within_margin"),
        # far-future deadline -> read proceeds.
        pytest.param(0.0, 1000.0, False, id="valid_far_deadline"),
        # no deadline field (older peer / router did not forward) -> skipped.
        pytest.param(0.0, None, False, id="missing_expiry_field"),
    ],
)
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_turn2_deadline_gate(dist_init, offset, expiry_delta, expect_declined):
    """P declines on the turn-2 readback if the deadline is known,
    near-expiry and a handshake clock offset is known"""
    connector, worker = _make_connector_with_fake_worker()
    worker._engine_clock_offset[_REMOTE] = offset
    expiry_time = None if expiry_delta is None else time.perf_counter() + expiry_delta
    meta = NixlConnectorMetadata()
    params = {
        "do_remote_prefill": False,
        "do_remote_decode": True,
        "remote_block_ids": ([20, 21],),
        "remote_engine_id": FakeNixlConnectorWorker.REMOTE_ENGINE_ID,
        "remote_request_id": "decode-req",
        "remote_host": "localhost",
        "remote_port": 1234,
        "remote_tp_size": 1,
    }
    if expiry_time is not None:
        params["remote_blocks_expiry_time"] = expiry_time
    meta.add_new_req_to_recv(
        request_id="req",
        local_block_ids=([10, 11],),
        kv_transfer_params=params,
    )
    _do_load_kv(connector, meta)
    assert worker.xfer_stats.data["num_declined_expired_reads"] == (
        [1] if expect_declined else []
    )
    # A declined read is neither a transport failure nor a P-side expiry.
    assert worker.xfer_stats.data["num_kv_expired_reqs"] == []
    assert worker.xfer_stats.data["num_failed_transfers"] == []
    assert worker.xfer_stats.data["num_failed_handshakes"] == []
    _, done_recving = connector.get_finished(finished_req_ids=set())
    assert "req" in done_recving


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_turn2_full_prefix_hit_with_expired_deadline_skips_gate(dist_init):
    """A full local prefix hit issues no READ. The expiry gate must be skipped
    even when D's deadline is expired."""
    connector, worker = _make_connector_with_fake_worker()
    worker._engine_clock_offset[_REMOTE] = 0.0

    meta = NixlConnectorMetadata()
    meta.add_new_req_to_recv(
        request_id="req",
        local_block_ids=(),  # full prefix hit -> zero local block groups
        kv_transfer_params={
            "do_remote_prefill": False,
            "do_remote_decode": True,
            "remote_block_ids": ([20, 21],),
            "remote_engine_id": _REMOTE,
            "remote_request_id": "decode-req",
            "remote_host": "localhost",
            "remote_port": 1234,
            "remote_tp_size": 1,
            # Expired on D's clock; with offset 0 it is expired locally too.
            "remote_blocks_expiry_time": time.perf_counter() - 10.0,
        },
    )
    # Must not raise, and the gate must not fire for a no-read prefix hit.
    _do_load_kv(connector, meta)
    assert worker.xfer_stats.data["num_declined_expired_reads"] == []
    assert worker.xfer_stats.data["num_failed_transfers"] == []


def test_d_node_request_finished_exports_blocks_expiry_time():
    """D-node (do_remote_prefill request) exports a future float expiry time."""
    vllm_config = create_vllm_config(kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG)
    scheduler = create_scheduler(vllm_config)
    BS = vllm_config.cache_config.block_size
    req = create_request(
        request_id=600, block_size=BS, num_tokens=int(BS * 2.5), do_remote_prefill=True
    )
    scheduler.add_request(req)
    req_id = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={req_id})
    )
    so = scheduler.schedule()
    eco = scheduler.update_from_output(
        so, create_model_runner_output(reqs=[req], use_eos=True)
    )
    kv = eco[0].outputs[0].kv_transfer_params
    assert kv is not None
    assert kv["do_remote_decode"] is True
    assert isinstance(kv["remote_blocks_expiry_time"], float)
    assert kv["remote_blocks_expiry_time"] > time.perf_counter()
    # Fixed TTL on D: heartbeats do not renew it, so no extension is exported.
    assert kv["remote_lease_extension"] is None


def test_handshake_listener_appends_perf_counter_frame():
    """The handshake reply carries a 2nd frame with the listener's live
    perf_counter."""
    import threading

    import msgspec
    import zmq

    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        NixlBaseConnectorScheduler,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import GET_META_MSG
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import zmq_ctx
    from vllm.utils.network_utils import get_open_port, make_zmq_path

    encoded_data = {(0, 0): b"payload-rank-0"}
    ready_event = threading.Event()
    stop_event = threading.Event()
    host = "127.0.0.1"
    port = get_open_port()
    listener = threading.Thread(
        target=NixlBaseConnectorScheduler._nixl_handshake_listener,
        args=(encoded_data, ready_event, stop_event, host, port),
        daemon=True,
    )
    listener.start()
    try:
        assert ready_event.wait(timeout=5)
        path = make_zmq_path("tcp", host, port)
        with zmq_ctx(zmq.REQ, path) as sock:
            sock.setsockopt(zmq.RCVTIMEO, 5000)
            t0 = time.perf_counter()
            sock.send(msgspec.msgpack.encode((GET_META_MSG, 0, 0)))
            parts = sock.recv_multipart()
            t1 = time.perf_counter()
        assert len(parts) == 2
        assert parts[0] == b"payload-rank-0"
        remote_perf = msgspec.msgpack.decode(parts[1])
        assert isinstance(remote_perf, float)
        # same-clock => offset is near zero.
        offset = remote_perf - (t0 + t1) / 2
        assert abs(offset) < 1.0
    finally:
        stop_event.set()
        listener.join(timeout=5)


def _host_pull_scheduler(
    bidirectional=True,
    *,
    num_blocks=10000,
    producer=False,
    cuda=True,
    async_schedule=False,
    chunk_blocks=None,
    failure_policy="fail",
):
    config = create_vllm_config(
        kv_role="kv_producer" if producer else "kv_consumer",
        kv_load_failure_policy=failure_policy,
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG if bidirectional else {},
    )
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cpu"
    config.scheduler_config.async_scheduling = async_schedule
    if chunk_blocks is not None:
        config.scheduler_config.max_num_batched_tokens = int(
            chunk_blocks * config.cache_config.block_size
        )
    # Only override device detection in the connector. Native CPU workers
    # have no separate staging buffer.
    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler.current_platform",
            device_type="cuda",
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler.current_platform",
            create=True,
        ) as platform,
    ):
        platform.is_cuda.return_value = cuda
        scheduler = create_scheduler(config, num_blocks=num_blocks)
    return scheduler, config.cache_config.block_size


@pytest.mark.parametrize("speculative", [False, True])
def test_host_pull_rejects_unsupported_layouts(speculative):
    from vllm.config import SpeculativeConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
        NixlPullConnectorScheduler,
    )

    config = create_vllm_config(kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG)
    config.scheduler_config.async_scheduling = False
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cpu"
    cache = make_kv_cache_config(
        config.cache_config.block_size, swa_enabled=not speculative
    )
    if speculative:
        # This exercises the connector's GPU guard without constructing a
        # speculative CPU model runner (which requires Triton).
        config.speculative_config = SpeculativeConfig(
            model="ngram", num_speculative_tokens=2
        )
    with (
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler.current_platform",
            device_type="cuda",
        ),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler.current_platform",
            create=True,
        ) as platform,
        pytest.raises(NotImplementedError, match="Bidirectional NIXL host staging"),
    ):
        platform.is_cuda.return_value = True
        NixlPullConnectorScheduler(config, "host", cache)


def test_host_pull_receives_before_saving_prefill():
    scheduler, bs = _host_pull_scheduler(producer=True)
    req = _make_p_node_turn2_request(1, bs, 4 * bs)
    scheduler.add_request(req)
    rid = req.request_id
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid in meta.reqs_to_recv
    assert rid not in meta.reqs_to_save
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={rid})
    )
    so = scheduler.schedule()
    assert so.num_scheduled_tokens[rid] == bs
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid not in meta.reqs_to_recv
    # The three rows written by READ already reside in this host buffer.
    table = so.scheduled_new_reqs[0].block_ids[0]
    assert list(meta.reqs_to_save[rid].local_block_ids[0]) == table[3:]
    eco = scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    assert eco[0].outputs[0].kv_transfer_params["remote_num_tokens"] == 4 * bs


@pytest.mark.parametrize("bidirectional", [False, True])
def test_host_pull_refreshes_decode_tail(bidirectional):
    scheduler, bs = _host_pull_scheduler(bidirectional)
    req = create_request(
        request_id=2,
        block_size=bs,
        num_tokens=3 * bs,
        max_tokens=4,
        do_remote_prefill=True,
    )
    scheduler.add_request(req)
    rid = req.request_id
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={rid})
    )
    saved = []
    for _ in range(4):
        so = scheduler.schedule()
        meta = so.kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        if bidirectional:
            assert rid in meta.reqs_to_save
            saved.append(list(meta.reqs_to_save[rid].local_block_ids[0]))
        else:
            assert rid not in meta.reqs_to_save
        eco = scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    if bidirectional:
        kv = eco[0].outputs[0].kv_transfer_params
        blocks = kv["remote_block_ids"][0]
        assert len(blocks) == 4
        assert kv["remote_num_tokens"] == 3 * bs + 3
        # The final partial block was allocated once and written three times.
        assert saved[1:] == [[blocks[-1]]] * 3
        assert blocks[-2] in saved[0]

        assert isinstance(scheduler.connector, NixlConnector)
        conn = scheduler.connector.connector_scheduler
        assert conn is not None
        assert rid not in conn._host_staging
        assert rid in scheduler.requests
        so = scheduler.schedule()
        scheduler.update_from_output(
            so, create_model_runner_output(reqs=[], finished_sending={rid})
        )
        assert_scheduler_empty(scheduler)


def test_host_pull_abort_stops_decode_staging():
    scheduler, bs = _host_pull_scheduler()
    req = create_request(
        request_id=3, block_size=bs, num_tokens=3 * bs, do_remote_prefill=True
    )
    rid = req.request_id
    scheduler.add_request(req)
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={rid})
    )
    so = scheduler.schedule()
    scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    scheduler.finish_requests([rid], RequestStatus.FINISHED_ABORTED)
    assert isinstance(scheduler.connector, NixlConnector)
    conn = scheduler.connector.connector_scheduler
    assert conn is not None
    assert rid not in conn._host_staging
    so = scheduler.schedule()
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid not in meta.reqs_to_save
    assert rid not in meta.reqs_to_send
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize(
    "source,intervening,reuse",
    [
        ("local", 0, False),
        ("reset", 0, False),
        ("reset", 1, False),
        ("remote", 0, True),
        ("remote", 9, True),
    ],
)
def test_host_pull_reuses_only_previously_staged_prefix(source, intervening, reuse):
    """An APC hit needs the row to be unchanged since its last export."""
    scheduler, bs = _host_pull_scheduler(num_blocks=4 + 2 * intervening)

    def run_turn(request_id, common_prefix_len, *, remote=True):
        req = create_request(
            request_id=request_id,
            block_size=bs,
            common_prefix_len=common_prefix_len,
            num_tokens=2 * bs,
            num_remote_blocks=2,
            max_tokens=1,
            do_remote_prefill=remote,
        )
        scheduler.add_request(req)
        so = scheduler.schedule()
        if remote:
            scheduler.update_from_output(
                so, create_model_runner_output([], finished_recving={req.request_id})
            )
            so = scheduler.schedule()
        else:
            assert so.num_scheduled_tokens[req.request_id] == 2 * bs
        rows = list(so.scheduled_new_reqs[0].block_ids[0])
        scheduler.update_from_output(so, create_model_runner_output([req]))
        if remote:
            so = scheduler.schedule()
            assert req.request_id in so.kv_connector_metadata.reqs_to_send
            scheduler.update_from_output(
                so, create_model_runner_output([], finished_sending={req.request_id})
            )
        return rows

    first = run_turn(4, 2 * bs, remote=source != "local")
    for i in range(intervening):
        run_turn(7 + i, 0)

    if source == "reset":
        pool = scheduler.kv_cache_manager.block_pool
        old_id = first[1]
        old_hash = pool.blocks[old_id].block_hash
        assert old_hash is not None
        assert scheduler.reset_prefix_cache()
        assert pool.blocks[old_id].block_hash is None
        # Refill the same physical rows regardless of the pool's eviction order.
        free = pool.get_new_blocks(pool.get_num_free_blocks())
        pool.free_blocks(
            [pool.blocks[i] for i in first]
            + [b for b in free if b.block_id not in first]
        )
        first = run_turn(6, 2 * bs, remote=False)
        assert first[1] == old_id
        new_hash = pool.blocks[first[1]].block_hash
        assert new_hash == old_hash and new_hash is not old_hash

    curr = create_request(
        request_id=5,
        block_size=bs,
        common_prefix_len=2 * bs,
        num_tokens=3 * bs,
        num_remote_blocks=3,
        max_tokens=1,
        do_remote_prefill=True,
    )
    scheduler.add_request(curr)
    so = scheduler.schedule()
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert len(meta.reqs_to_recv[curr.request_id].local_block_ids[0]) == 1
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={curr.request_id})
    )
    so = scheduler.schedule()
    table = list(so.scheduled_new_reqs[0].block_ids[0])
    assert first == table[:2]
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    saved = meta.reqs_to_save[curr.request_id].local_block_ids[0]
    assert list(saved) == (table[2:] if reuse else table)
    scheduler.update_from_output(so, create_model_runner_output(reqs=[curr]))
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_sending={curr.request_id})
    )
    assert_scheduler_empty(scheduler)


def test_host_pull_restages_decode_after_reset():
    """A resumed D exports the recomputed table, including its new tail."""
    scheduler, bs = _host_pull_scheduler()
    req = create_request(
        request_id=6,
        block_size=bs,
        num_tokens=2 * bs,
        num_remote_blocks=2,
        do_remote_prefill=True,
        max_tokens=3,
    )
    rid = req.request_id
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={rid})
    )
    so = scheduler.schedule()
    old = list(so.scheduled_new_reqs[0].block_ids[0])
    scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    assert req.status == RequestStatus.RUNNING
    assert req.num_output_tokens == 1

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert req.status == RequestStatus.PREEMPTED
    assert req.num_preemptions == 1
    so = scheduler.schedule()
    assert so.preempted_req_ids == {rid}
    assert so.num_scheduled_tokens[rid] == 2 * bs + 1
    table = list(so.scheduled_new_reqs[0].block_ids[0])
    assert len(table) == 3 and table[:2] != old
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid not in meta.reqs_to_recv
    assert list(meta.reqs_to_save[rid].local_block_ids[0]) == table
    scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))

    so = scheduler.schedule()
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid not in meta.reqs_to_recv
    assert list(meta.reqs_to_save[rid].local_block_ids[0]) == [table[-1]]
    result = scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    exported = result[0].outputs[0].kv_transfer_params
    assert exported is not None
    assert exported["remote_num_tokens"] == 2 * bs + 2
    assert list(exported["remote_block_ids"][0]) == table
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_sending={rid})
    )
    assert_scheduler_empty(scheduler)


def test_host_pull_rejects_async_scheduling():
    with pytest.raises(ValueError, match="async scheduling"):
        _host_pull_scheduler(async_schedule=True)


def test_host_pull_rejects_non_cuda():
    with pytest.raises(NotImplementedError, match="requires CUDA"):
        _host_pull_scheduler(cuda=False)


def test_host_pull_resumes_prefill_after_eviction():
    """A preempted P must recompute after its one-shot D lease is consumed."""
    scheduler, bs = _host_pull_scheduler(producer=True, chunk_blocks=2)
    req = _make_p_node_turn2_request(7, bs, 6 * bs)
    rid = req.request_id
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_recving={rid})
    )
    so = scheduler.schedule()
    assert so.num_scheduled_tokens[rid] == 2 * bs
    output = create_model_runner_output(reqs=[req])
    output.sampled_token_ids = [[]]
    scheduler.update_from_output(so, output)
    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    assert req.status == RequestStatus.PREEMPTED
    saved = []
    for step in range(3):
        so = scheduler.schedule()
        assert req.status == RequestStatus.RUNNING
        meta = so.kv_connector_metadata
        assert isinstance(meta, NixlConnectorMetadata)
        assert rid not in meta.reqs_to_recv
        saved.extend(meta.reqs_to_save[rid].local_block_ids[0])
        output = create_model_runner_output(reqs=[req])
        if step < 2:
            output.sampled_token_ids = [[]]
        result = scheduler.update_from_output(so, output)
    exported = result[0].outputs[0].kv_transfer_params
    assert exported["remote_num_tokens"] == 6 * bs
    assert list(exported["remote_block_ids"][0]) == saved
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output(reqs=[], finished_sending={rid})
    )
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("start", ["first_turn", "full_rows", "partial_row"])
def test_host_pull_updates_partial_prefill(start):
    """Both the optional READ boundary and the next prefill may split rows."""
    partial = start == "partial_row"
    scheduler, bs = _host_pull_scheduler(
        producer=True, chunk_blocks=1.25 if partial else 1.5
    )
    remote = 0 if start == "first_turn" else 3 * bs - (bs // 2 if partial else 0)
    length = remote + 2 * bs + (0 if partial else bs // 2)
    if remote:
        req = _make_p_node_turn2_request(8, bs, length, remote_num_tokens=remote)
    else:
        req = create_request(
            request_id=8, block_size=bs, num_tokens=length, do_remote_decode=True
        )
    rid = req.request_id
    scheduler.add_request(req)
    so = scheduler.schedule()
    if remote:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        scheduler.update_from_output(
            so, create_model_runner_output([], finished_recving={rid})
        )
        so = scheduler.schedule()
    assert rid not in so.kv_connector_metadata.reqs_to_recv
    first = so.scheduled_new_reqs[0].block_ids[0]
    saved = so.kv_connector_metadata.reqs_to_save[rid].local_block_ids[0]
    assert list(saved) == list(first[remote // bs :])
    assert len(saved) == 2
    output = create_model_runner_output([req])
    output.sampled_token_ids = [[]]
    scheduler.update_from_output(so, output)
    so = scheduler.schedule()
    saved = so.kv_connector_metadata.reqs_to_save[rid].local_block_ids[0]
    assert saved[0] == first[-1]
    result = scheduler.update_from_output(so, create_model_runner_output([req]))
    exported = result[0].outputs[0].kv_transfer_params
    assert exported["remote_num_tokens"] == length
    assert list(saved) == list(exported["remote_block_ids"][0][-2:])
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output([], finished_sending={rid})
    )
    assert_scheduler_empty(scheduler)


def test_host_pull_local_only_does_not_publish():
    """Explicitly local requests have no staged rows or remote reader."""
    scheduler, bs = _host_pull_scheduler()
    req = create_request(request_id=9, block_size=bs, num_tokens=bs, max_tokens=1)
    req.kv_transfer_params = dict(do_remote_prefill=False, do_remote_decode=False)
    scheduler.add_request(req)
    so = scheduler.schedule()
    result = scheduler.update_from_output(so, create_model_runner_output(reqs=[req]))
    assert result[0].outputs[0].kv_transfer_params is None
    so = scheduler.schedule()
    assert not so.kv_connector_metadata.reqs_to_send
    scheduler.update_from_output(so, EMPTY_MODEL_RUNNER_OUTPUT)
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize(
    "policy,partial", [("fail", False), ("recompute", False), ("recompute", True)]
)
def test_host_pull_failed_read(policy, partial):
    """A declined READ or invalid suffix must not authorize a stale export."""
    scheduler, bs = _host_pull_scheduler(producer=True, failure_policy=policy)
    req = _make_p_node_turn2_request(10, bs, 4 * bs)
    rid = req.request_id
    scheduler.add_request(req)
    so = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (rows,) = scheduler.kv_cache_manager.get_block_ids(rid)
    if partial:
        # Also exercise the scheduler's generic invalid-suffix handling.
        scheduler.update_from_output(
            so, create_model_runner_output([], invalid_block_ids={rows[1]})
        )
        so = scheduler.schedule()
    scheduler.update_from_output(
        so,
        create_model_runner_output(
            [],
            finished_recving={rid},
            failed_recving=None if partial else {rid},
            # A failed NIXL READ reports all its destination rows as invalid.
            invalid_block_ids=None if partial else set(rows),
        ),
    )
    so = scheduler.schedule()
    meta = so.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    assert rid not in meta.reqs_to_recv
    if policy == "fail":
        assert req.status == RequestStatus.FINISHED_ERROR
        assert rid not in meta.reqs_to_save
        assert rid not in meta.reqs_to_send
        assert rid not in scheduler.requests
        return
    assert req.has_failed_kv_load
    assert so.num_scheduled_tokens[rid] == (3 if partial else 4) * bs
    table = so.scheduled_new_reqs[0].block_ids[0]
    assert list(meta.reqs_to_save[rid].local_block_ids[0]) == table
    result = scheduler.update_from_output(so, create_model_runner_output([req]))
    assert result[0].outputs[0].kv_transfer_params["remote_num_tokens"] == 4 * bs
    so = scheduler.schedule()
    scheduler.update_from_output(
        so, create_model_runner_output([], finished_sending={rid})
    )
    assert_scheduler_empty(scheduler)


def test_host_pull_pressure_reuses_a_preempted_decode_row():
    # Four usable rows: after both READs, only preemption can free a tail.
    scheduler, bs = _host_pull_scheduler(num_blocks=5)
    reqs = [
        create_request(
            request_id=i,
            block_size=bs,
            num_tokens=2 * bs,
            num_remote_blocks=2,
            do_remote_prefill=True,
            max_tokens=2,
        )
        for i in (11, 12)
    ]
    for r in reqs:
        scheduler.add_request(r)
    step = scheduler.schedule()
    ids = {r.request_id for r in reqs}
    assert set(step.kv_connector_metadata.reqs_to_recv) == ids
    scheduler.update_from_output(
        step, create_model_runner_output([], finished_recving=ids)
    )
    step = scheduler.schedule()
    first, second = scheduler.running
    a, b = first.request_id, second.request_id
    old = list(scheduler.kv_cache_manager.get_block_ids(b)[0])
    scheduler.update_from_output(step, create_model_runner_output([first, second]))
    step = scheduler.schedule()
    assert step.preempted_req_ids == {b}
    assert second.status == RequestStatus.PREEMPTED
    meta = step.kv_connector_metadata
    assert set(meta.reqs_to_save) == {a}
    assert not meta.reqs_to_recv
    out = scheduler.update_from_output(step, create_model_runner_output([first]))
    assert out[0].outputs[0].kv_transfer_params["remote_block_ids"][0][-1] == old[-1]
    # A's export is still leased, so B's retry must wait without another READ.
    step = scheduler.schedule()
    assert second.status == RequestStatus.PREEMPTED
    assert set(step.kv_connector_metadata.reqs_to_send) == {a}
    assert not step.kv_connector_metadata.reqs_to_recv
    assert not step.kv_connector_metadata.reqs_to_save
    scheduler.update_from_output(
        step, create_model_runner_output([], finished_sending={a})
    )
    step = scheduler.schedule()
    assert second.status == RequestStatus.RUNNING
    assert second.num_preemptions == 1
    assert step.num_scheduled_tokens[b] == bs + 1
    table = list(step.scheduled_new_reqs[0].block_ids[0])
    assert len(table) == 3 and table[0] == old[0]
    meta = step.kv_connector_metadata
    assert not meta.reqs_to_recv
    assert list(meta.reqs_to_save[b].local_block_ids[0]) == table
    out = scheduler.update_from_output(step, create_model_runner_output([second]))
    exported = out[0].outputs[0].kv_transfer_params
    assert exported["remote_num_tokens"] == 2 * bs + 1
    assert list(exported["remote_block_ids"][0]) == table
    step = scheduler.schedule()
    scheduler.update_from_output(
        step, create_model_runner_output([], finished_sending={b})
    )
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("producer", [False, True])
def test_host_pull_abort_while_reading(producer):
    scheduler, bs = _host_pull_scheduler(producer=producer)
    req = (
        _make_p_node_turn2_request(13, bs, 4 * bs)
        if producer
        else create_request(
            request_id=13, block_size=bs, num_tokens=3 * bs, do_remote_prefill=True
        )
    )
    rid = req.request_id
    scheduler.add_request(req)
    step = scheduler.schedule()
    assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(rid)
    assert len(blocks) == 3
    scheduler.update_from_output(step, EMPTY_MODEL_RUNNER_OUTPUT)
    scheduler.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
    assert rid in scheduler.requests
    assert scheduler.kv_cache_manager.get_block_ids(rid)[0] == blocks
    step = scheduler.schedule()
    meta = step.kv_connector_metadata
    assert rid in meta.reqs_not_processed
    assert not (meta.reqs_to_recv or meta.reqs_to_save or meta.reqs_to_send)
    scheduler.update_from_output(
        step, create_model_runner_output([], finished_recving={rid})
    )
    assert_scheduler_empty(scheduler)


def test_host_pull_shorter_followup_recomputes_and_releases():
    # A retry with a shorter prompt must not load the tail of D's longer table.
    scheduler, bs = _host_pull_scheduler(producer=True)
    req = _make_p_node_turn2_request(16, bs, 3 * bs, num_remote_blocks=5)
    rid = req.request_id
    scheduler.add_request(req)
    step = scheduler.schedule()
    assert req.status == RequestStatus.RUNNING
    assert step.num_scheduled_tokens[rid] == 3 * bs
    meta = step.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    notice = meta.reqs_to_recv[rid]
    assert not notice.local_block_ids and not notice.awaiting_kvs
    table = step.scheduled_new_reqs[0].block_ids[0]
    assert list(meta.reqs_to_save[rid].local_block_ids[0]) == table
    output = scheduler.update_from_output(step, create_model_runner_output([req]))
    assert output[0].outputs[0].kv_transfer_params["remote_num_tokens"] == 3 * bs
    scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([], finished_sending={rid})
    )
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize(
    "status", [RequestStatus.FINISHED_ABORTED, RequestStatus.FINISHED_ERROR]
)
@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
    FakeNixlWrapper,
)
def test_host_pull_cancel_before_reverse_read(dist_init, status):
    # The multi-turn proxy consumes D's single-use lease when it routes P2.
    scheduler, bs = _host_pull_scheduler(producer=True)
    req = _make_p_node_turn2_request(14, bs, 4 * bs)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params["remote_engine_id"] = _REMOTE
    scheduler.add_request(req)
    scheduler.finish_requests(req.request_id, status)
    step = scheduler.schedule()
    meta = step.kv_connector_metadata
    assert not meta.reqs_to_save and not meta.reqs_to_send
    notice = meta.reqs_to_recv[req.request_id]
    assert not notice.local_block_ids and not notice.awaiting_kvs
    assert notice.remote.request_id == "decode-14"

    # With a connected peer, the real pull worker sends one release and
    # issues no transfer. A cold handshake can defer the notification.
    connector, worker = _make_connector_with_fake_worker()
    with (
        patch.object(worker.nixl_wrapper, "send_notif") as notify,
        patch.object(worker.nixl_wrapper, "make_prepped_xfer") as read,
    ):
        _do_load_kv(connector, meta)
        _, received = connector.get_finished(finished_req_ids=set())
        assert not received
        read.assert_not_called()
        notify.assert_called_once()
        assert notify.call_args.kwargs["notif_msg"] == b"decode-14:1"
    scheduler.update_from_output(step, EMPTY_MODEL_RUNNER_OUTPUT)
    assert not scheduler.schedule().kv_connector_metadata.reqs_to_recv
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("missing", ["remote_block_ids", "remote_host"])
def test_host_pull_cancel_without_valid_export(missing):
    scheduler, bs = _host_pull_scheduler(producer=True)
    req = _make_p_node_turn2_request(15, bs, 4 * bs)
    del req.kv_transfer_params[missing]
    scheduler.add_request(req)
    scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    step = scheduler.schedule()
    meta = step.kv_connector_metadata
    assert not (meta.reqs_to_recv or meta.reqs_to_send or meta.reqs_to_save)
    scheduler.update_from_output(step, EMPTY_MODEL_RUNNER_OUTPUT)
    assert_scheduler_empty(scheduler)


@pytest.fixture
def host_save_step(dist_init, request):
    import torch

    from vllm.config import set_current_vllm_config
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker
    from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
    from vllm.v1.kv_cache_interface import AttentionSpec
    from vllm.v1.worker.utils import allocate_kv_cache

    from .utils import KVCacheGroupSpec, as_single_stage

    config = create_vllm_config(
        block_size=32,
        max_num_batched_tokens=64,
        kv_connector_extra_config=BIDIR_KV_EXTRA_CONFIG,
    )
    assert config.kv_transfer_config is not None
    config.kv_transfer_config.kv_buffer_device = "cpu"
    layout, kernel_size = getattr(request, "param", ("LBHNC", 16))
    config.cache_config.kv_cache_layout = layout
    config.scheduler_config.async_scheduling = False
    spec = AttentionSpec(
        block_size=32, num_kv_heads=4, head_size=16, dtype=torch.float16
    )
    cache = get_kv_cache_config_from_groups(
        config, [KVCacheGroupSpec(["layer0", "layer1"], spec)], 4
    )
    views = allocate_kv_cache(
        cache,
        torch.device("cpu"),
        config.cache_config.get_resolved_kv_cache_layout(),
        kernel_block_sizes=[kernel_size],
    )
    with (
        set_current_vllm_config(config),
        patch.object(base_worker, "current_platform", device_type="cuda") as platform,
        patch.object(base_worker, "NixlWrapper", FakeNixlWrapper),
    ):
        platform.get_nixl_memory_type.return_value = "DRAM"
        connector = NixlConnector(
            config, KVConnectorRole.WORKER, as_single_stage(cache)
        )
        connector.register_kv_caches(views)
    try:
        assert connector.connector_worker is not None
        host = connector.connector_worker.host_xfer_buffers
        for i, (name, src) in enumerate(views.items()):
            values = torch.arange(src.numel()).reshape(src.shape) % 101
            src.copy_(values + i * 101)
            host[name].fill_(-1)
        yield connector, views, host
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "host_save_step, first, second, expected",
    [
        (("LBHNC", 16), [1, 3], [1, 2], list(range(2, 8))),
        (("BLHNC", 32), [1], [2], [1, 2]),
    ],
    indirect=["host_save_step"],
)
def test_host_pull_batches_shared_rows(host_save_step, first, second, expected):
    connector, views, host = host_save_step
    writes = []

    def copy_blocks(src, dst, src_ids, dst_ids, direction):
        assert direction == "d2h" and src_ids == dst_ids
        writes.append(src_ids)
        for name in src:
            dst[name][dst_ids] = src[name][src_ids]

    connector.set_host_xfer_buffer_ops(copy_blocks)
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_save("a", (first,), {})
    meta.add_new_req_to_save("b", (second,), {})
    connector.bind_connector_metadata(meta)
    connector.wait_for_save()
    assert sorted(i for batch in writes for i in batch) == expected
    if len(expected) == 2:
        assert writes == [expected]
    else:
        assert all(len(batch) <= 4 for batch in writes)
    for name, src in views.items():
        untouched = sorted(set(range(len(src))) - set(expected))
        assert (host[name][untouched] == -1).all()
        assert host[name][expected].equal(src[expected])


@pytest.mark.parametrize(
    "host_save_step", [("LBHNC", 16), ("BLHNC", 32), ("LBNHC", 16)], indirect=True
)
@pytest.mark.parametrize(
    "blocks,runs", [([2, 1], [(1, 2)]), ([3, 1], [(1, 1), (3, 1)])]
)
def test_host_pull_copies_only_requested_ranges(host_save_step, blocks, runs):
    import torch

    from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks

    connector, views, host = host_save_step
    connector.set_host_xfer_buffer_ops(copy_kv_blocks)
    copies = []
    copy_ = torch.Tensor.copy_

    def record_copy(dst, src, *args, **kwargs):
        copies.append((dst.data_ptr(), len(dst)))
        return copy_(dst, src, *args, **kwargs)

    def swap(*args):
        pytest.fail("Host staging should copy runs without gather or scatter")

    meta = NixlConnectorMetadata()
    for i, block in enumerate(blocks):
        meta.add_new_req_to_save(str(i), ([block],), {})
    connector.bind_connector_metadata(meta)
    with (
        patch.object(torch.Tensor, "copy_", new=record_copy),
        patch(
            "vllm.distributed.kv_transfer.kv_connector.utils.current_platform",
            swap_out_blocks_to_host=swap,
        ),
    ):
        connector.wait_for_save()
    rows = len(next(iter(host.values()))) // 4
    # With one kernel row per block, both blocks fit in one copy batch.
    if rows == 1:
        assert sorted(copies) == sorted(
            (dst[start].data_ptr(), count)
            for dst in host.values()
            for start, count in runs
        )
    for name, src in views.items():
        for i in range(4):
            span = slice(i * rows, (i + 1) * rows)
            if i in blocks:
                assert host[name][span].equal(src[span])
            else:
                assert (host[name][span] == -1).all()


def test_host_pull_propagates_copy_error(host_save_step):
    connector, _, _ = host_save_step

    def fail(*args):
        raise RuntimeError("copy failed")

    connector.set_host_xfer_buffer_ops(fail)
    meta = NixlConnectorMetadata()
    meta.add_new_req_to_save("a", ([2],), {})
    connector.bind_connector_metadata(meta)
    with pytest.raises(RuntimeError, match="copy failed"):
        connector.wait_for_save()
    assert "a" in meta.reqs_to_save
