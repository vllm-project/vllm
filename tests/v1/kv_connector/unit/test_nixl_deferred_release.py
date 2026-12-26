# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL with a host-pinned KV cache: DeferredBlockRelease reports requests only
after the GPU work queued when they were handed in has completed (used for
receives with post-processing kernels); finished requests keep the upstream
release path, fenced by the scheduler."""

import copy

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    DeferredBlockRelease,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlBaseConnector,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)


class _FakeEvent:
    recorded: list["_FakeEvent"] = []

    def __init__(self):
        self.done = False

    def record(self):
        _FakeEvent.recorded.append(self)

    def query(self):
        return self.done


@pytest.fixture
def fake_events(monkeypatch):
    _FakeEvent.recorded = []
    monkeypatch.setattr("torch.cuda.Event", _FakeEvent)
    return _FakeEvent


def test_report_waits_for_guard_event(fake_events):
    dbr = DeferredBlockRelease()
    dbr.on_step(["a", "b"])  # handed in: one guard, recorded now
    assert len(fake_events.recorded) == 1
    assert dbr.ready() == set()  # guard not complete yet
    dbr.on_step(["c"])  # a later hand-in gets its own guard
    assert len(fake_events.recorded) == 2
    fake_events.recorded[0].done = True
    assert dbr.ready() == {"a", "b"}
    assert dbr.ready() == set()  # reported once
    fake_events.recorded[1].done = True
    assert dbr.ready() == {"c"}


def test_no_event_recorded_without_pending(fake_events):
    dbr = DeferredBlockRelease()
    for _ in range(3):
        dbr.on_step([])
    assert fake_events.recorded == [] and dbr.ready() == set()


def _with_kv_output(**kwargs):
    output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    output.kv_connector_output = KVConnectorOutput(**kwargs)
    return output


def test_finished_request_keeps_the_upstream_release_path():
    """On a host-pinned decode node a finished request is freed by the scheduler
    itself, without waiting for any report from the worker."""
    vllm_config = create_vllm_config(kv_role="kv_consumer")
    vllm_config.cache_config.kv_cache_host_pinned = True
    scheduler = create_scheduler(vllm_config)
    assert isinstance(scheduler.connector, NixlBaseConnector)
    request = create_request(
        request_id=1, num_tokens=40, max_tokens=1, do_remote_prefill=True
    )
    scheduler.add_request(request)
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    output = _with_kv_output(finished_recving={request.request_id})
    scheduler.update_from_output(scheduler.schedule(), output)

    scheduler_output = scheduler.schedule()  # the decode step that finishes it
    scheduler.update_from_output(
        scheduler_output, create_model_runner_output([request], use_eos=True)
    )
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.request_id not in scheduler.requests
    scheduler.schedule()  # hands the finished id to the workers
    assert_scheduler_empty(scheduler)


def test_bidirectional_kv_xfer_is_fenced():
    """D->P pulls land in a producer's blocks: bidirectional transfers turn on
    has_unordered_loads, so the scheduler fence covers the producer too."""
    vllm_config = create_vllm_config(
        kv_role="kv_producer",
        kv_connector_extra_config={"bidirectional_kv_xfer": True},
    )
    vllm_config.cache_config.kv_cache_host_pinned = True
    scheduler = create_scheduler(vllm_config)
    assert scheduler.connector is not None
    assert scheduler.connector.has_unordered_loads
