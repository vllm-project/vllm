# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP prefill balancing, engine side (SchedulerConfig.dp_prefill_balance):
every running iteration of a DP engine core takes part in exactly one exchange
over the engine DP group (gloo, CPU only), whether or not it schedules
anything, and with "off" it runs no exchange at all."""

from types import SimpleNamespace

import pytest
import torch.multiprocessing as mp

from vllm.distributed.utils import stateless_init_torch_distributed_process_group
from vllm.utils.network_utils import get_open_port
from vllm.v1.core.sched.dp_prefill_balance import (
    DPPrefillBalance,
    DPPrefillReport,
    dp_step_token_cap,
    pack_dp_prefill_report,
    unpack_dp_prefill_counts,
)
from vllm.v1.engine.core import DPEngineCoreProc

pytestmark = pytest.mark.cpu_test


class _Sched:
    """Calls the armed exchange from schedule() when it has requests, like
    Scheduler.schedule(); records what came back."""

    def __init__(self, counts, demand=0):
        self.counts = list(counts)
        self.demand = demand
        self.exchange = None
        self.got = []
        self.balances = []

    def set_dp_prefill_exchange(self, exchange):
        self.exchange = exchange

    def dp_prefill_report(self, num_scheduled_tokens):
        return DPPrefillReport(sum(num_scheduled_tokens.values()), self.demand)

    def set_dp_prefill_balance(self, balance):
        self.balances.append(balance)


def _fake_core(pg, sched, engines_running=True, mode="step_cap"):
    core = SimpleNamespace(
        dp_group=pg,
        scheduler=sched,
        engines_running=engines_running,
        dp_prefill_balance=mode,
        _dp_prefill_exchanged=False,
        _dp_max_step_tokens=16384,
        _dp_step_token_floor=2048,
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(cpu_distributed_timeout=None)
        ),
    )
    core._exchange_dp_prefill = (
        lambda report: DPEngineCoreProc._exchange_dp_prefill(core, report)
    )

    def step():
        # A step either schedules (count >= 0: schedule() calls the exchange
        # once) or, with no local requests (count None), does not.
        count = sched.counts.pop(0)
        if count is not None and sched.exchange is not None:
            ex, sched.exchange = sched.exchange, None
            sched.got.append(ex(DPPrefillReport(count, sched.demand)))
        return bool(count)

    core._process_engine_step = step
    return core


def _worker(rank, world_size, port, steps, out):
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    sched = _Sched(s[rank] for s in steps)
    core = _fake_core(pg, sched)
    for _ in steps:
        DPEngineCoreProc._process_engine_step_dp(core)
        assert sched.exchange is None
    # An idle rank's exchange (no schedule) returns the max too; collect via a
    # direct call so every rank can check it.
    last = DPEngineCoreProc._exchange_dp_prefill(core, DPPrefillReport(rank, 0))
    out[rank] = (sched.got, last, len(sched.balances))


@pytest.mark.parametrize("world_size", [2, 3, 4])
def test_one_exchange_per_step_on_every_rank(world_size):
    # Per step, per rank: tokens scheduled, or None = no schedule() (idle rank).
    steps = [
        [24576, 8192, None, 16384, 0][:world_size],
        [None] * world_size,
        [32768] + [None] * (world_size - 1),
        [5000 + 100 * r for r in range(world_size)],
    ]
    port = get_open_port()
    with mp.Manager() as m:
        out = m.dict()
        procs = [
            mp.get_context("spawn").Process(
                target=_worker, args=(r, world_size, port, steps, out)
            )
            for r in range(world_size)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=120)
            assert p.exitcode == 0
        for r in range(world_size):
            got, last, num_balances = out[r]
            expected = [max(c or 0 for c in s) for s in steps if s[r] is not None]
            assert got == expected
            assert last == world_size - 1
            # One step-cap update per exchange (steps + the direct call).
            assert num_balances == len(steps) + 1


@pytest.mark.parametrize(
    "running,mode", [(False, "step_cap"), (True, "off"), (False, "off")]
)
def test_no_exchange_when_engines_idle_or_off(running, mode):
    sched = _Sched([7])
    core = _fake_core(None, sched, engines_running=running, mode=mode)
    assert DPEngineCoreProc._process_engine_step_dp(core) is True
    assert sched.got == [] and sched.exchange is None and sched.balances == []


def test_dp_step_token_cap_policy():
    # Idle or light group: the floor (largest CUDA-graph batch).
    assert dp_step_token_cap(0, 16, 16384, 2048) == 2048
    assert dp_step_token_cap(16 * 1000, 16, 16384, 2048) == 2048
    # Mean outstanding prompt tokens per rank, rounded up to 128.
    assert dp_step_token_cap(16 * 6000, 16, 16384, 2048) == 6016
    assert dp_step_token_cap(100_000, 16, 16384, 2048) == 6272
    # Saturated group: no cap (the configured budget).
    assert dp_step_token_cap(16 * 16384, 16, 16384, 2048) is None
    assert dp_step_token_cap(10**7, 16, 16384, 2048) is None
    # Floor never above the budget.
    assert dp_step_token_cap(0, 4, 1024, 2048) == 1024


def test_pack_unpack_roundtrip():
    size, max_tokens = 4, 16384
    reports = [
        DPPrefillReport(100 * r, 4096 * r, 10 * r, 1000 * r) for r in range(size)
    ]
    # A long cold prompt counts as one full step, not all of its tokens.
    reports[0] = DPPrefillReport(0, 10**6, 0, 0)
    vecs = [
        pack_dp_prefill_report(rep, r, size, max_tokens)
        for r, rep in enumerate(reports)
    ]
    counts = [sum(col) for col in zip(*vecs)]
    busiest, balance = unpack_dp_prefill_counts(
        counts, size, "time_cap", max_tokens, 2048
    )
    assert busiest == 300
    # demand 16384 + 4096 + 8192 + 12288 = 40960 -> 10240 per rank
    assert balance == DPPrefillBalance(10240, 60, 6000)
    assert unpack_dp_prefill_counts(counts, size, "pullup", max_tokens, 2048) == (
        300,
        None,
    )
    # A rank missing from the exchange is an error, not a wrong count.
    counts[size + 1] -= 1
    with pytest.raises(RuntimeError):
        unpack_dp_prefill_counts(counts, size, "step_cap", max_tokens, 2048)


def _cap_worker(rank, world_size, port, out):
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    sched = _Sched([])
    core = _fake_core(pg, sched)
    # Every rank sets the same cap from the group's total demand.
    got = DPEngineCoreProc._exchange_dp_prefill(
        core, DPPrefillReport(100 * rank, 4096 * rank)
    )
    # A long cold prompt on one rank counts as one full step (the budget):
    # 16384 (clipped from 10**6) + 0 + 0 + 0 -> 4096 per rank.
    DPEngineCoreProc._exchange_dp_prefill(
        core, DPPrefillReport(0, 10**6 if rank == 0 else 0)
    )
    out[rank] = (got, [b.step_token_cap for b in sched.balances])


def test_exchange_sets_the_same_cap_on_every_rank():
    world_size = 4
    port = get_open_port()
    with mp.Manager() as m:
        out = m.dict()
        ps = [
            mp.get_context("spawn").Process(
                target=_cap_worker, args=(r, world_size, port, out)
            )
            for r in range(world_size)
        ]
        for p in ps:
            p.start()
        for p in ps:
            p.join(timeout=120)
            assert p.exitcode == 0
        # demand 0 + 4096 + 8192 + 12288 = 24576 -> 6144 per rank
        for rank in range(world_size):
            assert out[rank] == (300, [6144, 4096])
