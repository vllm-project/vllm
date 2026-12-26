# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31 DPLB3 / D-GATE in the Python DP client (vllm/v1/engine/k31_dp_lb.py).

Mirrors the Rust frontend's k31_dlb.rs / state.rs unit tests where they apply.
CPU only.
"""

import asyncio
from types import SimpleNamespace

import pytest

from vllm.v1.engine.k31_dp_lb import (
    K31DpLb,
    MixPolicy,
    admission_blocks,
    gate_room,
    mix_score_sized,
    parse_policy,
    row_limit,
)

BS = 64


def stats(running=0, waiting=0, usage=0.0, acks=None):
    return SimpleNamespace(
        num_running_reqs=running,
        num_waiting_reqs=waiting,
        kv_cache_usage=usage,
        k31_alloc_ids=acks,
    )


def lb(n=4, blocks=1001, mix=MixPolicy(), gate=None, seed=0):
    return K31DpLb([(blocks, BS)] * n, mix, hold_s=0.5, gate=gate, seed=seed)


def test_parse_policy():
    assert parse_policy(None) is None
    assert parse_policy("count") is None
    assert parse_policy("lr") is None
    assert parse_policy("0") is None
    assert parse_policy("mix") == MixPolicy()
    assert parse_policy(" mix:4:3") == MixPolicy(4, 3)
    assert parse_policy("mix:96:8:0:17:0") == MixPolicy(96, 8, 0, 17, 0)
    for bad in ("mix:1", "mix:1:2:3:4:5:6", "mix:a:b", "1:2", "mixx"):
        with pytest.raises(ValueError):
            parse_policy(bad)


def test_scores_and_room():
    assert admission_blocks(8, 0, 64, 0) == 8
    assert admission_blocks(8, 0, 64, 65) == 10
    assert admission_blocks(8, 32, 64, 65) == 11
    assert mix_score_sized(8, 0, 5, 100, 3) == 124
    assert mix_score_sized(96, 17, 5, 100, 3) == 5 * 100 + 96 * 17 * 3
    assert row_limit(None, [1, 2]) is None
    assert row_limit(0, [1, 2]) == 2
    assert gate_room(0, None, 0, 10**9, 14)
    assert gate_room(100, 50, 20, 16, 14)
    assert not gate_room(100, 50, 20, 17, 14)
    # Too large for an empty engine with the reserve: checked without it.
    assert gate_room(100, 0, 0, 95, 14)


def test_env_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_K31_DP_LB", raising=False)
    monkeypatch.delenv("VLLM_K31_DP_LB_GATE", raising=False)
    assert K31DpLb.from_env([(10, 4)] * 2) is None
    monkeypatch.setenv("VLLM_K31_DP_LB", "mix:96:8:0:17:0")
    monkeypatch.setenv("VLLM_K31_DP_LB_GATE", "14")
    got = K31DpLb.from_env([(10, 4)] * 2)
    assert got is not None and got.mix == MixPolicy(96, 8, 0, 17, 0)
    assert got.gate == 14 and got.track


def test_mix_follows_kv_and_pending():
    d = lb(n=2)
    d.apply_stats(0, stats(usage=0.5), now=0.0)
    d.apply_stats(1, stats(usage=0.1), now=0.0)
    assert d.admit("a", 640, now=0.0) == 1
    # Pending blocks (10 + 8) count until a snapshot >= hold after admission.
    assert d.engines[1].pending_blocks == 18
    d.apply_stats(1, stats(running=1, usage=0.1), now=0.2)
    assert d.engines[1].pending_blocks == 18
    d.apply_stats(1, stats(running=1, usage=0.12), now=0.6)
    assert d.engines[1].pending_blocks == 0


def test_count_policy_lowest_index_on_ties():
    d = lb(n=3, mix=None, gate=8)
    assert d.admit("a", 10) == 0
    assert d.admit("b", 10) == 1
    d.remove("a")
    assert d.admit("c", 10) == 0


def test_row_cap_restricts_pick():
    d = lb(n=2, mix=MixPolicy(1, 0, 0, 0, 0))
    # Engine 1 has far less KV used but many more rows: without the cap it
    # wins (10 < 900); the cap (rows <= ceil(mean) = 5) keeps rows balanced.
    d.apply_stats(0, stats(running=0, usage=0.9), now=0.0)
    d.apply_stats(1, stats(running=10, usage=0.0), now=0.0)
    assert d.admit("a", 0, now=0.0) == 0
    f1 = lb(n=2, mix=MixPolicy(1, 0))
    f1.apply_stats(0, stats(running=0, usage=0.9), now=0.0)
    f1.apply_stats(1, stats(running=10, usage=0.0), now=0.0)
    assert f1.admit("a", 0, now=0.0) == 1


def test_gate_promise_released_by_ack_output_and_finish():
    d = lb(n=1, blocks=101, gate=14)
    d.apply_stats(0, stats(usage=0.0), now=0.0)
    d.admit("a", 64 * 10, now=0.0)  # 10 + 8 blocks
    assert d.engines[0].promised == 18
    d.apply_stats(0, stats(usage=0.18, acks=["a"]), now=0.1)
    assert d.engines[0].promised == 0 and d.engines[0].acks
    d.admit("b", 0, now=0.1)
    assert d.wants_outputs(0)
    d.on_output(0, "b")
    assert d.engines[0].promised == 8
    d.apply_stats(0, stats(usage=0.26), now=0.2)
    assert d.engines[0].promised == 0 and not d.wants_outputs(0)
    d.admit("c", 0, now=0.2)
    d.remove("c")
    assert d.engines[0].promised == 0 and d.engines[0].inflight == 2
    assert d.engines[0].awaiting_out == 0


def test_gate_fifo_waits_for_room_and_cancel():
    async def run():
        d = lb(n=1, blocks=101, gate=14)
        d.apply_stats(0, stats(usage=0.7), now=0.0)  # 70 used of 100
        assert await d.wait_gate("a", 64 * 8)  # 16 blocks: 70+16+14 = 100
        d.admit("a", 64 * 8)
        waiter = asyncio.create_task(d.wait_gate("b", 0))
        await asyncio.sleep(0.12)
        assert not waiter.done()
        cancelled = asyncio.create_task(d.wait_gate("c", 0))
        await asyncio.sleep(0)
        assert d.cancel("c")
        assert await cancelled is False
        d.apply_stats(0, stats(usage=0.7, acks=["a"]), now=1.0)
        d.wake()
        assert await asyncio.wait_for(waiter, 1.0) is True
        assert d.gate_admitted == {"b": False}

    asyncio.run(run())


def test_gate_max_wait_forces_admission():
    async def run():
        d = lb(n=1, blocks=101, gate=14)
        d.gate_max_wait_s = 0.1
        d.apply_stats(0, stats(usage=1.0), now=0.0)
        assert await asyncio.wait_for(d.wait_gate("a", 0), 2.0) is True
        assert d.gate_admitted == {"a": True}
        assert d.admit("a", 0) == 0

    asyncio.run(run())


def test_gate_wakes_only_the_head():
    async def run():
        d = lb(n=1, blocks=101, gate=14)
        d.apply_stats(0, stats(usage=0.9), now=0.0)  # no room for anyone
        tasks = [asyncio.create_task(d.wait_gate(f"r{i}", 0)) for i in range(5)]
        await asyncio.sleep(0)
        assert [w.request_id for w in d._queue] == [f"r{i}" for i in range(5)]
        # Only the head has a max-wait timer; no other waiter has woken.
        assert d._timer_for is d._queue[0]
        for _ in range(100):
            d.wake()
        await asyncio.sleep(0.01)
        assert not any(t.done() for t in tasks)
        # Room for exactly one admission (8 blocks + 14 reserve).
        d.apply_stats(0, stats(usage=0.78), now=1.0)
        d.wake()
        assert await asyncio.wait_for(tasks[0], 1.0) is True
        # r0 is released but not routed yet: the FIFO is blocked on it.
        assert d._released == "r0" and not tasks[1].done()
        d.admit("r0", 0)  # promises 8 blocks: no room left for r1
        assert d._released is None
        await asyncio.sleep(0.01)
        assert not tasks[1].done()
        # Cancel a non-head waiter: it leaves; the head is unaffected.
        assert d.cancel("r3")
        assert await tasks[3] is False
        assert [w.request_id for w in d._queue] == ["r1", "r2", "r4"]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert not d._queue and d._timer is None and not d._waiting

    asyncio.run(run())


def test_gate_cancel_after_release_before_admit():
    async def run():
        d = lb(n=1, blocks=101, gate=14)
        d.apply_stats(0, stats(usage=0.9), now=0.0)
        a = asyncio.create_task(d.wait_gate("a", 0))
        b = asyncio.create_task(d.wait_gate("b", 0))
        await asyncio.sleep(0)
        d.apply_stats(0, stats(usage=0.0), now=1.0)
        d.wake()  # releases a (not yet resumed)
        assert d._released == "a"
        assert d.cancel("a")  # abort lands before a is routed
        assert await a is False
        assert "a" not in d.gate_admitted
        # The FIFO moved on to b.
        assert await asyncio.wait_for(b, 1.0) is True

    asyncio.run(run())


def test_gated_cancel_releases_remote_prefill():
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.core_client import _k31_remote_prefill_release

    def req(kv):
        return EngineCoreRequest(
            request_id="x-0123abcd",
            prompt_token_ids=list(range(10)),
            mm_features=None,
            sampling_params=SamplingParams(
                max_tokens=5, extra_args={"kv_transfer_params": kv} if kv else None
            ),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    assert _k31_remote_prefill_release(req(None)) is None
    assert _k31_remote_prefill_release(req({"do_remote_prefill": False})) is None
    kv = {"do_remote_prefill": True, "remote_engine_id": "p0"}
    out = _k31_remote_prefill_release(req(kv))
    assert out is not None and out.abort_immediately
    assert out.request_id == "x-0123abcd"
    assert out.sampling_params.extra_args["kv_transfer_params"] == kv
    assert out.data_parallel_rank is None
