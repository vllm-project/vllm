# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the DP-synchronized prefill token budget."""

from types import SimpleNamespace

import pytest

from vllm.v1.core.sched.dp_token_balance import (
    balance_mode,
    compute_budget,
    estimate_schedulable_tokens,
    observe_new_request_tokens,
)
from vllm.v1.request import RequestStatus


def test_compute_budget_caps_the_fullest_rank():
    # mean of min(demand, max) = (100 + 100 + 100 + 8000) / 4 = 2075,
    # x1.0 rounded up to 256 -> 2304, but never below the floor.
    demands = [100, 100, 100, 8000]
    assert compute_budget(demands, 8192, 1.0, 1, 256) == 2304
    assert compute_budget(demands, 8192, 1.0, 4096, 256) == 4096
    # Never above max_tokens, and demands are clipped to it.
    assert compute_budget([10**9, 10**9], 8192, 1.05, 1, 256) == 8192


def test_compute_budget_is_identical_on_every_rank():
    demands = [3000, 10, 500, 4000]
    assert compute_budget(demands, 8192, 1.05, 512, 256) == compute_budget(
        list(demands), 8192, 1.05, 512, 256
    )


@pytest.mark.parametrize(
    "value,expected",
    [("0", None), ("", None), ("1", "cap"), ("cap", "cap"), ("log", "log")],
)
def test_balance_mode(monkeypatch, value, expected):
    monkeypatch.setenv("VLLM_PREFILL_DP_TOKEN_BALANCE", value)
    assert balance_mode() == expected


def _req(status, num_tokens, computed=0, rid="r"):
    return SimpleNamespace(
        status=status,
        num_tokens=num_tokens,
        num_computed_tokens=computed,
        num_tokens_with_spec=num_tokens,
        num_output_placeholders=0,
        request_id=rid,
    )


def _sched(running, waiting, slots=8):
    return SimpleNamespace(
        running=running,
        waiting=waiting,
        kv_holding_waiting=[],
        finished_recving_kv_req_ids=set(),
        max_num_running_reqs=slots,
        _dp_new_req_tokens_ema=None,
    )


def test_estimate_counts_running_and_new_requests():
    sched = _sched(
        [_req(RequestStatus.RUNNING, 1000, 400)],
        [_req(RequestStatus.WAITING, 700, rid="w")],
    )
    assert estimate_schedulable_tokens(sched, 10_000) == 600 + 700
    assert estimate_schedulable_tokens(sched, 1000) == 1000


def test_estimate_skips_remote_kv_in_flight():
    sched = _sched([], [_req(RequestStatus.WAITING_FOR_REMOTE_KVS, 700, rid="w")])
    assert estimate_schedulable_tokens(sched, 10_000) == 0
    sched.finished_recving_kv_req_ids = {"w"}
    assert estimate_schedulable_tokens(sched, 10_000) == 700


def test_new_request_mean_bounds_unlooked_up_requests():
    sched = _sched([], [_req(RequestStatus.WAITING, 5000, rid="w")])
    observe_new_request_tokens(sched, 300)
    assert estimate_schedulable_tokens(sched, 10_000) == 300
