# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the swap supervisor.

The supervisor and its HTTP app are real; each `vllm serve` child is replaced
by `fake_vllm_server.py`, which records what the supervisor asks of it, so the
suite runs without GPUs.
"""

import asyncio
import contextlib
import sys
import tempfile
from collections.abc import AsyncGenerator, Callable
from pathlib import Path

import httpx
import psutil
import pytest

import vllm.entrypoints.launchers.swap_supervisor as swap
from vllm.entrypoints.launchers.swap_supervisor import (
    ModelServer,
    ModelState,
    SwapManager,
    SwapModelConfig,
    build_swap_app,
)

pytestmark = pytest.mark.asyncio

CHAT = "/v1/chat/completions"
MODEL_A = {"serve": {"model": "model-a"}}
MODEL_B = {"serve": {"model": "model-b"}}


@pytest.fixture(autouse=True)
def fake_children(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_server = Path(__file__).with_name("fake_vllm_server.py")
    monkeypatch.setattr(swap, "SERVE_COMMAND", [sys.executable, str(fake_server)])
    monkeypatch.setattr(swap, "IDLE_CHECK_INTERVAL_S", 0.05)
    monkeypatch.setattr(swap, "free_memory", lambda devices: {swap.HOST: (0, 0)})


@contextlib.asynccontextmanager
async def swap_app(
    *models: dict, api_keys: tuple[str, ...] = ()
) -> AsyncGenerator[tuple[SwapManager, httpx.AsyncClient]]:
    with tempfile.TemporaryDirectory() as runtime_dir:
        manager = SwapManager(
            [
                ModelServer(SwapModelConfig.model_validate(m), Path(runtime_dir), i)
                for i, m in enumerate(models)
            ]
        )
        idle_task = asyncio.create_task(manager.sleep_idle_models())
        app = build_swap_app(manager, list(api_keys))
        transport = httpx.ASGITransport(app=app)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://swap", timeout=30
            ) as client:
                yield manager, client
        finally:
            idle_task.cancel()
            await manager.close()


def events(server: ModelServer) -> list[str]:
    return Path(server.uds + ".log").read_text().splitlines()


class FakeMemory:
    """Stands in for NVML and psutil, with 100 bytes of host memory and of
    device 0. A model takes its share of the device while awake and `asleep`
    bytes of it while asleep. `other` bytes are in use by other processes."""

    def __init__(self, manager: SwapManager, asleep: int = 0):
        self.manager, self.asleep = manager, asleep
        self.other = {swap.HOST: 0, "0": 0}

    def __call__(self, devices: frozenset[str] | None) -> dict[str, tuple[int, int]]:
        used = dict(self.other)
        for server in self.manager.servers:
            pid_file = Path(server.uds + ".pid")
            if pid_file.exists() and psutil.pid_exists(int(pid_file.read_text())):
                sleeps = [e.startswith("POST /sleep") for e in events(server)]
                asleep = any(sleeps) and sleeps[::-1].index(True) == 0
                awake = round((server.utilization or 1) * 100)
                used["0"] += self.asleep if asleep else awake
        return {key: (100 - bytes_used, 100) for key, bytes_used in used.items()}


async def wait_until(condition: Callable[[], bool], timeout: float = 10) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.01)


async def test_requested_model_replaces_awake_model():
    """Models that do not fit together swap: the awake one sleeps, and a
    sleeping one is woken up rather than loaded again."""
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        for name in ("model-a", "model-b", "model-a"):
            response = await client.post(CHAT, json={"model": name})
            assert response.json() == {"served_by": name, "model": name}

        a, b = manager.servers
        assert events(a) == [
            "start",
            f"POST {CHAT}",
            "POST /sleep?level=1",
            "POST /wake_up",
            f"POST {CHAT}",
        ]
        assert events(b) == ["start", f"POST {CHAT}", "POST /sleep?level=1"]
        assert (a.state, b.state) == (ModelState.AWAKE, ModelState.SLEEPING)


async def test_concurrent_requests_load_the_model_once():
    async with swap_app(MODEL_A) as (manager, client):
        responses = await asyncio.gather(
            *(client.post(CHAT, json={"model": "model-a"}) for _ in range(8))
        )

        assert [r.status_code for r in responses] == [200] * 8
        assert events(manager.servers[0]).count("start") == 1


async def test_swap_waits_for_in_flight_requests():
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        a, b = manager.servers
        held = asyncio.create_task(
            client.post(CHAT, json={"model": "model-a", "hold": True})
        )
        await wait_until(lambda: a.in_flight == 1)
        waiting = asyncio.create_task(client.post(CHAT, json={"model": "model-b"}))
        await wait_until(lambda: len(b.queue) == 1)
        assert b.state is ModelState.UNLOADED

        await a.session.post("/release")
        assert (await held).status_code == 200
        assert (await waiting).json()["served_by"] == "model-b"
        assert events(a) == ["start", f"POST {CHAT}", "released", "POST /sleep?level=1"]


async def test_requests_for_awake_model_queue_behind_waiting_model():
    """An awake model cannot starve a waiting one with a stream of requests."""
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        a, b = manager.servers
        held = asyncio.create_task(
            client.post(CHAT, json={"model": "model-a", "hold": True})
        )
        await wait_until(lambda: a.in_flight == 1)
        waiting = asyncio.create_task(client.post(CHAT, json={"model": "model-b"}))
        await wait_until(lambda: len(b.queue) == 1)
        late = asyncio.create_task(client.post(CHAT, json={"model": "model-a"}))
        await wait_until(lambda: len(a.queue) == 1)

        await a.session.post("/release")
        await asyncio.gather(held, waiting, late)
        assert events(b)[:2] == ["start", f"POST {CHAT}"]
        assert events(a)[-3:] == [
            "POST /sleep?level=1",
            "POST /wake_up",
            f"POST {CHAT}",
        ]


@pytest.mark.parametrize(
    "serve_args",
    [
        ({"gpu-memory-utilization": 0.4}, {"gpu-memory-utilization": 0.6}),
        ({"device-ids": "0,1"}, {"device-ids": "2"}),
    ],
    ids=["shared_device_within_budget", "separate_devices"],
)
async def test_models_that_fit_together_stay_awake(serve_args):
    models = [
        {"serve": model["serve"] | args}
        for model, args in zip((MODEL_A, MODEL_B), serve_args)
    ]
    async with swap_app(*models) as (manager, client):
        for name in ("model-a", "model-b", "model-a"):
            await client.post(CHAT, json={"model": name})

        assert [s.state for s in manager.servers] == [ModelState.AWAKE] * 2
        assert [events(s).count("start") for s in manager.servers] == [1, 1]


async def test_least_recently_used_model_is_evicted():
    models = [
        {"serve": {"model": name, "gpu-memory-utilization": 0.5}}
        for name in ("model-a", "model-b", "model-c")
    ]
    async with swap_app(*models) as (manager, client):
        for name in ("model-a", "model-b", "model-a", "model-c"):
            await client.post(CHAT, json={"model": name})

        assert [s.state for s in manager.servers] == [
            ModelState.AWAKE,
            ModelState.SLEEPING,
            ModelState.AWAKE,
        ]


async def test_level_2_wake_up_reloads_weights():
    model_a = MODEL_A | {"sleep-level": 2}
    async with swap_app(model_a, MODEL_B) as (manager, client):
        for name in ("model-a", "model-b", "model-a"):
            await client.post(CHAT, json={"model": name})

        assert events(manager.servers[0])[2:-1] == [
            "POST /sleep?level=2",
            "POST /wake_up?tags=weights",
            'POST /collective_rpc {"method": "reload_weights"}',
            "POST /wake_up?tags=kv_cache",
        ]


async def test_model_without_sleep_level_is_stopped_and_loaded_again():
    model_a = MODEL_A | {"sleep-level": None}
    async with swap_app(model_a, MODEL_B) as (manager, client):
        a = manager.servers[0]
        await client.post(CHAT, json={"model": "model-a"})
        await client.post(CHAT, json={"model": "model-b"})
        assert a.state is ModelState.UNLOADED

        await client.post(CHAT, json={"model": "model-a"})
        assert events(a) == ["start", f"POST {CHAT}", "stop", "start", f"POST {CHAT}"]


async def test_idle_model_is_put_to_sleep():
    async with swap_app(MODEL_A | {"idle-timeout": 0.1}) as (manager, client):
        a = manager.servers[0]
        await client.post(CHAT, json={"model": "model-a"})

        await wait_until(lambda: events(a)[-1] == "POST /sleep?level=1")
        assert a.state is ModelState.SLEEPING


async def test_failed_load_fails_waiting_requests_and_can_be_retried():
    async with swap_app({"serve": {"model": "fail-a"}}, MODEL_B) as (manager, client):
        failed = await asyncio.gather(
            *(client.post(CHAT, json={"model": "fail-a"}) for _ in range(2))
        )
        assert [r.status_code for r in failed] == [503] * 2
        assert manager.servers[0].state is ModelState.UNLOADED

        assert (await client.post(CHAT, json={"model": "fail-a"})).status_code == 503
        assert (await client.post(CHAT, json={"model": "model-b"})).status_code == 200


async def test_models_are_listed_and_routed_by_every_served_name():
    model_a = {
        "serve": {
            "model": "model-a",
            "served-model-name": ["a", "alias"],
            "lora-modules": ["adapter=/path/to/adapter"],
        }
    }
    async with swap_app(model_a, MODEL_B) as (manager, client):
        listed = (await client.get("/v1/models")).json()["data"]
        assert [card["id"] for card in listed] == ["a", "alias", "adapter", "model-b"]

        response = await client.post(CHAT, json={"model": "adapter"})
        assert response.json() == {"served_by": "model-a", "model": "adapter"}
        unknown = await client.post(CHAT, json={"model": "model-a"})
        assert unknown.status_code == 404
        assert (
            unknown.json()["error"]["message"] == "The model `model-a` does not exist."
        )


async def test_multipart_request_is_routed_by_its_model_field():
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        response = await client.post(
            "/v1/audio/transcriptions",
            data={"model": "model-b"},
            files={"file": ("audio.wav", b"sound")},
        )

        assert response.json() == {
            "served_by": "model-b",
            "model": "model-b",
            "upload": "sound",
        }


async def test_dev_endpoints_of_children_are_not_reachable():
    async with swap_app(MODEL_A) as (manager, client):
        for path in (b"/collective_rpc", b"//collective_rpc", b"/v1/../sleep"):
            url = httpx.URL(scheme="http", host="swap", raw_path=path)
            response = await client.post(url, json={"model": "model-a"})
            assert response.status_code == 404

        assert manager.servers[0].state is ModelState.UNLOADED


async def test_streaming_response_is_passed_through():
    async with swap_app(MODEL_A) as (manager, client):
        response = await client.post(CHAT, json={"model": "model-a", "stream": True})

        assert response.headers["content-type"] == "text/event-stream"
        assert response.text == "data: model-a\n\ndata: [DONE]\n\n"
        assert manager.servers[0].in_flight == 0


async def test_models_requested_together_each_serve_their_queue():
    """A model woken for its queued requests serves them before it can be
    put to sleep for another model that has been waiting."""
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        async with asyncio.timeout(20):
            responses = await asyncio.gather(
                *(
                    client.post(CHAT, json={"model": name})
                    for name in ("model-a", "model-b") * 3
                )
            )

        assert [r.status_code for r in responses] == [200] * 6
        assert [events(s).count(f"POST {CHAT}") for s in manager.servers] == [3, 3]
        assert [events(s).count("start") for s in manager.servers] == [1, 1]


async def test_model_whose_server_crashed_is_loaded_again():
    async with swap_app(MODEL_A) as (manager, client):
        crashed = await client.post(CHAT, json={"model": "model-a", "crash": True})
        assert crashed.status_code == 503

        async with asyncio.timeout(10):
            while (
                await client.post(CHAT, json={"model": "model-a"})
            ).status_code != 200:
                await asyncio.sleep(0.01)
        assert events(manager.servers[0]).count("start") == 2


@pytest.mark.parametrize(
    ("asleep", "state"), [(10, ModelState.UNLOADED), (0, ModelState.SLEEPING)]
)
async def test_sleeping_model_is_stopped_if_requested_model_does_not_fit(
    monkeypatch: pytest.MonkeyPatch, asleep: int, state: ModelState
):
    """What a sleeping model keeps on the device is freed, by stopping it,
    before a model is loaded that would not fit next to it."""
    models = [
        {"serve": {"model": name, "gpu-memory-utilization": 0.5}}
        for name in ("model-a", "model-b", "model-c")
    ]
    async with swap_app(*models) as (manager, client):
        monkeypatch.setattr(swap, "free_memory", FakeMemory(manager, asleep=asleep))
        for name in ("model-a", "model-b", "model-c"):
            assert (await client.post(CHAT, json={"model": name})).status_code == 200

        assert [s.state for s in manager.servers] == [state] + [ModelState.AWAKE] * 2


async def test_sleeping_model_is_kept_while_model_without_a_share_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
):
    """A model that sets no share of the device takes what is free, so there
    is no amount to free for it by stopping sleeping models."""
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        monkeypatch.setattr(swap, "free_memory", FakeMemory(manager, asleep=10))
        await client.post(CHAT, json={"model": "model-a"})
        await client.post(CHAT, json={"model": "model-b"})

        assert manager.servers[0].state is ModelState.SLEEPING


async def test_model_is_loaded_again_if_it_cannot_get_back_its_memory(
    monkeypatch: pytest.MonkeyPatch,
):
    """A sleeping model whose memory was taken meanwhile cannot wake up. It
    is loaded again, which succeeds or fails by what is free, rather than
    left asleep until that exact amount is free again."""
    models = [
        {"serve": {"model": name, "gpu-memory-utilization": 0.9}}
        for name in ("model-a", "model-b")
    ]
    async with swap_app(*models) as (manager, client):
        memory = FakeMemory(manager, asleep=10)
        monkeypatch.setattr(swap, "free_memory", memory)
        a = manager.servers[0]
        await client.post(CHAT, json={"model": "model-a"})
        await client.post(CHAT, json={"model": "model-b"})

        memory.other["0"] = 50
        assert (await client.post(CHAT, json={"model": "model-a"})).status_code == 200
        assert [e for e in events(a) if e in ("start", "POST /wake_up")] == [
            "start"
        ] * 2


async def test_api_key_cannot_be_skipped_with_an_unnormalized_path():
    async with swap_app(MODEL_A, api_keys=("secret",)) as (manager, client):
        url = httpx.URL(scheme="http", host="swap", raw_path=b"//v1/chat/completions")
        response = await client.post(url, json={"model": "model-a"})

        assert response.status_code in (401, 404)
        assert manager.servers[0].state is ModelState.UNLOADED


async def test_requests_beyond_100_reach_an_awake_model_at_once():
    async with swap_app(MODEL_A) as (manager, client):
        a = manager.servers[0]
        await client.post(CHAT, json={"model": "model-a"})
        held = [
            asyncio.create_task(
                client.post(CHAT, json={"model": "model-a", "hold": True})
            )
            for _ in range(101)
        ]
        await wait_until(lambda: events(a).count(f"POST {CHAT}") == 102)

        await a.session.post("/release")
        assert {r.status_code for r in await asyncio.gather(*held)} == {200}


@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_model_is_released_if_client_is_gone_before_the_response(
    spec_version: str,
):
    """A client that gave up while its model was loading must not leave the
    model busy, or no other model could ever replace it."""
    async with swap_app(MODEL_A, MODEL_B) as (manager, client):
        messages = [
            {"type": "http.request", "body": b'{"model": "model-a"}'},
            {"type": "http.disconnect"},
        ]

        async def receive() -> dict:
            return messages.pop(0) if len(messages) > 1 else messages[0]

        async def send(message: dict) -> None:
            raise OSError("client disconnected")

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": spec_version},
            "method": "POST",
            "path": CHAT,
            "raw_path": CHAT.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
        }
        with contextlib.suppress(Exception):
            await build_swap_app(manager, [])(scope, receive, send)

        assert manager.servers[0].in_flight == 0
        async with asyncio.timeout(10):
            response = await client.post(CHAT, json={"model": "model-b"})
        assert response.status_code == 200
