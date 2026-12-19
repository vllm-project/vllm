# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shutdown deadline with endpoint plugin drains: plugin drains and engine
shutdown share one `--shutdown-timeout`, so a streaming request still running
when it expires ends with `finish_reason` `abort` and `[DONE]`.

Needs `tests/plugins/vllm_add_dummy_endpoint_plugin` installed, as the Plugin
Integration CI step does.
"""

import asyncio
import json
import signal
import time
from importlib.metadata import entry_points

import httpx
import pytest

from tests.entrypoints.e2e.launchers.test_shutdown import (
    MODEL_NAME,
    _assert_children_cleaned_up,
    _get_child_pids,
    _wait_for_running_request,
)
from tests.utils import RemoteOpenAIServer

_PLUGIN = "dummy_admin_endpoint_plugin"
_SHUTDOWN_TIMEOUT = 12
# More than the 5 s engine teardown time, so a deadline that restarts when
# engine shutdown begins would leave the request running when it is killed.
_DRAIN_TIMEOUT = 8

pytestmark = [
    pytest.mark.skipif(
        not entry_points(group="vllm.endpoint_plugins", name=_PLUGIN),
        reason="needs tests/plugins/vllm_add_dummy_endpoint_plugin installed",
    ),
    pytest.mark.skip_rust_frontend("the Rust frontend does not load endpoint plugins"),
]


async def _stream(
    client: httpx.AsyncClient, path: str, body: dict
) -> list[tuple[float, str]]:
    """Return each SSE `data:` payload of a streaming request with the time it
    arrived."""
    events = []
    async with client.stream("POST", path, json={**body, "stream": True}) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith("data: "):
                events.append((time.monotonic(), line.removeprefix("data: ")))
    return events


def _generated_text(chunk: dict) -> str:
    """Return a streamed chunk's generated text: `text` for completions, delta
    `content` for chat completions."""
    choice = chunk["choices"][0]
    if "delta" in choice:
        return choice["delta"].get("content") or ""
    return choice.get("text") or ""


@pytest.mark.asyncio
async def test_plugin_drain_and_engine_shutdown_share_the_shutdown_timeout():
    """A plugin drain holds shutdown until its own timeout, while streaming
    requests keep generating. They are aborted when `--shutdown-timeout`
    expires, counted from the signal, not from the start of engine shutdown,
    and the server exits within its documented margin."""
    long_request = {
        "model": MODEL_NAME,
        "max_tokens": 8000,
        "ignore_eos": True,
        "temperature": 0,
    }
    server_args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--enforce-eager",
        "--gpu-memory-utilization",
        "0.05",
        "--max-num-seqs",
        "4",
        "--shutdown-timeout",
        str(_SHUTDOWN_TIMEOUT),
        "--endpoint-plugin-drain-timeout",
        str(_DRAIN_TIMEOUT),
    ]
    with RemoteOpenAIServer(
        MODEL_NAME, server_args, env_dict={"VLLM_PLUGINS": _PLUGIN}
    ) as server:
        proc = server.proc
        child_pids = _get_child_pids(proc.pid)
        async with httpx.AsyncClient(base_url=server.url_for(""), timeout=60) as client:
            # An accepted plugin session that never finishes holds the drain.
            session = await client.post("/plugins/dummy/session")
            assert session.status_code == 200
            streams = [
                asyncio.create_task(
                    _stream(
                        client,
                        "/v1/completions",
                        {**long_request, "prompt": "Write a story: "},
                    )
                ),
                asyncio.create_task(
                    _stream(
                        client,
                        "/v1/chat/completions",
                        {
                            **long_request,
                            "messages": [{"role": "user", "content": "Write a story"}],
                        },
                    )
                ),
            ]
            await _wait_for_running_request(server.url_for("metrics"))
            start = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            results = await asyncio.wait_for(
                asyncio.gather(*streams), timeout=_SHUTDOWN_TIMEOUT + 15
            )

        for events in results:
            assert events[-1][1] == "[DONE]"
            chunks = [(t - start, json.loads(data)) for t, data in events[:-1]]
            assert not [chunk for _, chunk in chunks if "error" in chunk]
            finished_at, final = chunks[-1]
            assert final["choices"][0]["finish_reason"] == "abort"
            assert _SHUTDOWN_TIMEOUT - 0.5 <= finished_at <= _SHUTDOWN_TIMEOUT + 3
            # The engine keeps generating while the plugin drains: a chunk
            # before the terminal abort chunk carries generated text after the
            # drain deadline.
            assert any(
                t > _DRAIN_TIMEOUT
                and chunk["choices"][0]["finish_reason"] is None
                and _generated_text(chunk)
                for t, chunk in chunks[:-1]
            )

        # Engine teardown, plugin stop and process exit fit in the documented
        # 10 s margin, with room for slow CI.
        exit_timeout = start + _SHUTDOWN_TIMEOUT + 15 - time.monotonic()
        return_code = await asyncio.to_thread(proc.wait, timeout=exit_timeout)
        assert return_code in (0, -15, None), f"Unexpected: {return_code}"
        await _assert_children_cleaned_up(child_pids)
