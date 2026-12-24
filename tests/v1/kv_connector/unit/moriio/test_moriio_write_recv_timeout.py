# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A WRITE decode whose prefill never reports the end of its write
(`write_recv_timeout`): the request ends with an error, and its blocks stay
allocated until every rank's late `write_done`."""

import time

import pytest

from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.v1.request import RequestStatus

from ..utils import create_model_runner_output, create_request, create_scheduler
from .test_moriio_connector import _setup_kv_transfer_request
from .test_moriio_connector import create_vllm_config as create_moriio_config

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

TIMEOUT_S = 60.0
TP_SIZE = 2
BLOCK_SIZE = 16


class _Clock:
    def __init__(self):
        self.now = time.monotonic()

    def monotonic(self) -> float:
        return self.now


class _Decode:
    """The real scheduler and scheduler-side connector of a decode instance,
    fed the aggregated outputs of TP_SIZE simulated workers."""

    def __init__(self, monkeypatch, *, multi: bool = False, policy: str = "fail"):
        self.clock = _Clock()
        monkeypatch.setattr(moriio_connector, "time", self.clock)
        config = create_moriio_config(role="kv_consumer", block_size=BLOCK_SIZE)
        assert config.kv_transfer_config is not None
        extra_config = config.kv_transfer_config.kv_connector_extra_config
        extra_config["write_recv_timeout"] = TIMEOUT_S
        if multi:
            child = {
                "kv_connector": "MoRIIOConnector",
                "kv_role": "kv_consumer",
                "kv_connector_extra_config": extra_config,
            }
            config.kv_transfer_config = KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_consumer",
                kv_connector_extra_config={"connectors": [child]},
            )
        config.kv_transfer_config.kv_load_failure_policy = policy
        self.scheduler = create_scheduler(config)
        connector = self.scheduler.connector
        if multi:
            assert isinstance(connector, MultiConnector)
            connector = connector._connectors[0]
        assert isinstance(connector, moriio_connector.MoRIIOConnector)
        assert connector.connector_scheduler is not None
        # The prefill is not there to be notified.
        monkeypatch.setattr(
            connector.connector_scheduler, "send_notify_block", lambda **kwargs: None
        )
        self.aggregator = KVOutputAggregator(TP_SIZE)
        self.pool = self.scheduler.kv_cache_manager.block_pool

    def step(self, write_done=frozenset(), ranks=range(TP_SIZE), saved=None):
        """One engine step, in which `write_done` reaches the TP `ranks` and
        another connector reports the end of its saves for `saved`."""
        out = self.scheduler.schedule()
        scheduled = [self.scheduler.requests[i] for i in out.num_scheduled_tokens]
        outputs = [
            create_model_runner_output(
                scheduled,
                finished_sending=saved,
                finished_recving=set(write_done) if rank in ranks else None,
            )
            for rank in range(TP_SIZE)
        ]
        return self.scheduler.update_from_output(
            out, self.aggregator.aggregate(outputs)
        )

    def add_waiting_request(self):
        request = create_request(num_tokens=4 * BLOCK_SIZE, do_remote_prefill=True)
        _setup_kv_transfer_request(request)
        self.scheduler.add_request(request)
        self.step()
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        return request


@pytest.fixture(autouse=True)
def consumer_role():
    role = moriio_common.get_role()
    moriio_common.set_role(moriio_common.ROLE.CONSUMER)
    yield
    moriio_common.set_role(role)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("multi", [False, True])
def test_dead_prefill_fails_its_request(monkeypatch, multi, policy):
    """One rank's write lands before the timeout and the other's after it, so
    the blocks must be held."""
    decode = _Decode(monkeypatch, multi=multi, policy=policy)
    free_before = decode.pool.get_num_free_blocks()
    request = decode.add_waiting_request()
    held = decode.pool.get_num_free_blocks()
    write_done = {request.request_id}

    decode.clock.now += TIMEOUT_S - 1
    decode.step(write_done, ranks=[0])
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    decode.clock.now += 1
    outputs = decode.step()
    assert request.status == RequestStatus.FINISHED_ERROR
    assert [o.request_id for o in outputs[0].outputs] == [request.request_id]
    decode.step()
    assert decode.pool.get_num_free_blocks() == held

    decode.step(write_done, ranks=[1])
    assert request.request_id not in decode.scheduler.requests
    assert decode.pool.get_num_free_blocks() == free_before


@pytest.mark.parametrize("order", ["save_first", "receive_first", "same_step"])
def test_blocks_wait_for_both_the_receive_and_a_save(monkeypatch, order):
    """Another MultiConnector child can delay the free of a timed-out request
    until its own `finished_sending`."""
    decode = _Decode(monkeypatch)
    monkeypatch.setattr(
        decode.scheduler, "_connector_finished", lambda request: (True, None)
    )
    free_before = decode.pool.get_num_free_blocks()
    request = decode.add_waiting_request()
    held = decode.pool.get_num_free_blocks()
    req_ids = {request.request_id}
    decode.clock.now += TIMEOUT_S
    decode.step()

    if order == "save_first":
        decode.step(saved=req_ids)
    elif order == "receive_first":
        decode.step(req_ids)
    assert decode.pool.get_num_free_blocks() == held
    decode.step(
        req_ids if order != "receive_first" else (),
        saved=req_ids if order != "save_first" else None,
    )
    assert request.request_id not in decode.scheduler.requests
    assert decode.pool.get_num_free_blocks() == free_before


def test_write_done_in_the_step_of_the_timeout_wins(monkeypatch):
    decode = _Decode(monkeypatch)
    request = decode.add_waiting_request()
    decode.clock.now += TIMEOUT_S
    decode.step({request.request_id})
    decode.step()
    assert request.status == RequestStatus.RUNNING
