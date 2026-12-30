# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU coverage of scheduler-to-proxy dispatch, without a NIXL agent."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import zmq

from examples.disaggregated.disaggregated_serving import (
    disagg_proxy_pushconnector_demo as demo,
)
from vllm.v1.core.sched.output import SchedulerOutput

from .utils import make_nixl_push_scheduler


def scheduled(transfer_id):
    output = SchedulerOutput.make_empty()
    params = {"do_remote_decode": True, "transfer_id": transfer_id}
    output.scheduled_new_reqs = [
        SimpleNamespace(
            req_id="p-only-id",
            sampling_params=SimpleNamespace(extra_args={"kv_transfer_params": params}),
            prefill_token_ids=list(range(96)),
            num_computed_tokens=32,
        )
    ]
    output.num_scheduled_tokens = {"p-only-id": 16}
    return output


def test_prefill_hint_is_optional():
    sched = make_nixl_push_scheduler()
    sched.build_connector_meta(scheduled("x"))
    sched._start_socket = MagicMock()
    sched.build_connector_meta(scheduled(None))
    skipped = scheduled("x")
    skipped.num_scheduled_tokens.clear()
    sched.build_connector_meta(skipped)
    sched._start_socket.send.assert_not_called()
    sched._start_socket.send.side_effect = zmq.Again()
    sched.build_connector_meta(scheduled("x"))
    assert sched._start_socket.send.call_args.kwargs["flags"] == zmq.DONTWAIT


@pytest.mark.asyncio
async def test_prefill_start(tmp_path):
    starts = demo.PrefillStarts(f"ipc://{tmp_path}/hints")
    sched = make_nixl_push_scheduler()
    sched._start_endpoint = starts.endpoint
    async with starts.lifespan(None):
        sched._connect_start_socket()
        try:
            loop = asyncio.get_running_loop()
            start = starts.pending["x"] = loop.create_future()
            other = starts.pending["y"] = loop.create_future()
            sched._start_socket.send(b"malformed")
            sched.build_connector_meta(scheduled("old"))
            sched.build_connector_meta(scheduled("x"))
            assert await asyncio.wait_for(start, timeout=5) == 64
            assert not other.done()
        finally:
            sched._start_socket.close(linger=0)


@pytest.mark.asyncio
@pytest.mark.parametrize("release", ["early", "start", "finish", "error", "cancel"])
async def test_dispatch(release):
    starts = demo.PrefillStarts("unused")
    proxy = demo.PushProxy(
        ["p"],
        ["d"],
        "model",
        demo.RoundRobinSchedulingPolicy(),
        "engine",
        "host",
        5600,
        1,
        1,
        prefill_starts=None if release == "early" else starts,
    )
    entered = asyncio.Event()
    finish = asyncio.Event()
    decoded = asyncio.Event()

    prefill_id = None

    async def forward(url, data, headers, **kwargs):
        nonlocal prefill_id
        transfer = data["kv_transfer_params"]["transfer_id"]
        if url == "http://p/v1/completions":
            prefill_id = transfer
            entered.set()
            await finish.wait()
            if release == "error":
                raise ValueError("prefill failed")
        else:
            await entered.wait()
            assert transfer == prefill_id
            decoded.set()
            yield b"output"

    proxy.forward_request = forward
    request = AsyncMock()
    request.json.return_value = {"model": "model", "prompt": "hello"}

    async def serve():
        response = await proxy.create_completion(request)
        return [chunk async for chunk in response.body_iterator]

    async with asyncio.timeout(5):
        task = asyncio.create_task(serve())
        await entered.wait()
        if release == "early":
            await decoded.wait()
        else:
            assert not decoded.is_set()
            if release == "start":
                starts.pending[prefill_id].set_result(64)
                await decoded.wait()
            elif release == "cancel":
                task.cancel()
        finish.set()
        if release == "error":
            with pytest.raises(ValueError, match="prefill failed"):
                await task
        elif release == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await task == [b"output"]
        assert not starts.pending


def test_estimate_uses_observed_registration_and_batch_size():
    starts = demo.PrefillStarts("unused", just_in_time=True)
    state = demo.Progress("p", "d")
    chunk = demo.Hint("x", 96, 32, 64)
    assert starts.delay(state, chunk) == 0
    for i, duration in enumerate([20, 1, 2, 100]):
        key = str(i)
        starts.sent[key] = ("d", 0)
        starts.observe(demo.Hint(key, None), duration)
        starts.observe(demo.Hint(key, None), 100)
    starts.steps["p", (64).bit_length()].extend([3, 4, 20])
    assert starts.delay(state, chunk) == 3 * 4 - 2
    assert starts.delay(state, demo.Hint("x", 64, 32, 64)) == 2 * 4 - 2
    assert starts.delay(state, demo.Hint("x", 64, 32, 128)) == 0
    assert starts.delay(demo.Progress("p", "other"), chunk) == 0


@pytest.mark.asyncio
async def test_progress_revises_dispatch_and_releases_on_finish():
    starts = demo.PrefillStarts("unused", just_in_time=True)
    for remaining in (64, 32):
        finish = asyncio.Event()
        prefill = asyncio.create_task(finish.wait())
        dispatch = asyncio.create_task(starts.wait("x", prefill, "p", "d"))
        await asyncio.sleep(0)
        starts.steps["p", 6].extend([10, 10, 10])
        starts.handshakes["d"] = demo.deque([12])
        starts.observe(demo.Hint("x", 96, 32, 32), 1)
        assert not starts.pending["x"].done()
        starts.observe(demo.Hint("x", remaining, 32, 32), 11)
        if remaining == 32:
            await asyncio.wait_for(dispatch, timeout=1)
            assert not prefill.done()
        else:
            assert not starts.pending["x"].done()
        finish.set()
        await prefill
        await asyncio.wait_for(dispatch, timeout=1)
        assert not starts.pending and not starts.active
