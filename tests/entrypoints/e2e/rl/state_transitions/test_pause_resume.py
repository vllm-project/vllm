# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tests for the vLLM RL pause/resume lifecycle."""

import json
import threading
from typing import Any

import pytest
import requests

from tests.entrypoints.e2e.rl.conftest import (
    cached_tokens,
    completion_with_cache_details,
    gen,
    golden_output,
    is_paused,
    ok,
    pause,
    resume,
    server,
    start_stream,
)


@pytest.fixture(scope="module")
def server_url():
    with server(
        extra_args=[
            "--enable-prefix-caching",
            "--enable-prompt-tokens-details",
        ]
    ) as url:
        yield url


@pytest.fixture(autouse=True)
def restore_unpaused_state(server_url):
    assert resume(server_url) == 200
    yield
    assert resume(server_url) == 200


class TestPauseResume:
    def test_state_and_idempotency_across_cycles(self, server_url):
        assert not is_paused(server_url)

        assert resume(server_url) == 200
        assert resume(server_url) == 200
        assert not is_paused(server_url)

        for _ in range(2):
            for mode in ("abort", "wait", "keep"):
                assert pause(server_url, mode=mode) == 200
                assert pause(server_url, mode=mode) == 200
                assert is_paused(server_url)

                assert resume(server_url) == 200
                assert resume(server_url) == 200
                assert not is_paused(server_url)

    def test_invalid_mode_preserves_state(self, server_url):
        for paused in (False, True):
            if paused:
                assert pause(server_url) == 200
            assert is_paused(server_url) is paused

            response = requests.post(
                f"{server_url}/pause",
                params={"mode": "invalid"},
                timeout=10,
            )
            assert response.status_code == 400
            assert response.json()["error"]["param"] == "query.mode"
            assert is_paused(server_url) is paused

            assert resume(server_url) == 200

    @pytest.mark.parametrize(
        ("mode", "max_tokens", "inflight_finish_reason"),
        [
            pytest.param("abort", 256, "abort", id="abort"),
            pytest.param("wait", 256, "length", id="wait"),
            pytest.param("keep", 256, "length", id="keep"),
        ],
    )
    def test_mode_request_lifecycle(
        self,
        server_url,
        mode,
        max_tokens,
        inflight_finish_reason,
    ):
        inflight, inflight_thread = start_stream(server_url, max_tokens)
        new_result: dict[str, Any] = {}
        new_done = threading.Event()

        def _new_request():
            new_result["response"] = gen(server_url, max_tokens=4, timeout=60)
            new_done.set()

        new_thread = threading.Thread(target=_new_request)
        try:
            assert pause(server_url, mode=mode) == 200
            assert is_paused(server_url)

            if mode in ("abort", "wait"):
                # The engine finishes the request before it answers the pause,
                # but its last frames travel on the stream's own connection and
                # are read by another thread, so they can arrive after the
                # pause response.
                assert inflight.done.wait(timeout=30)
            else:
                chunks_after_pause = len(inflight.chunks)
                assert not inflight.done.wait(timeout=5)
                assert len(inflight.chunks) == chunks_after_pause, (
                    "in-flight request continued generating in keep mode"
                )

            new_thread.start()
            if mode == "keep":
                assert not new_done.wait(timeout=0.3), (
                    "new request completed while generation was paused"
                )
            else:
                assert new_done.wait(timeout=30), (
                    "new request was not rejected while generation was paused"
                )
                error = new_result["response"]["error"]
                assert error["code"] == 503
                assert error["type"] == "ServiceUnavailableError"
        finally:
            assert resume(server_url) == 200
            inflight_thread.join(timeout=30)
            if new_thread.ident is not None:
                new_thread.join(timeout=30)

        assert not inflight_thread.is_alive()
        assert inflight.error is None
        assert inflight.finish_reason == inflight_finish_reason
        assert not new_thread.is_alive()
        if mode == "keep":
            assert ok(new_result.get("response"))
        else:
            # Rejected while paused; a retry after resume succeeds.
            assert ok(gen(server_url, max_tokens=4, timeout=60))

    @pytest.mark.parametrize("mode", ["abort", "keep"])
    def test_clear_cache_preserves_output_and_controls_prefix_cache(
        self, server_url, mode
    ):
        prompt = (
            "Paris is the capital of France. Berlin is the capital of Germany. "
        ) * 20

        assert pause(server_url, mode=mode, clear_cache=True) == 200
        assert resume(server_url) == 200
        baseline = completion_with_cache_details(server_url, prompt)
        warmed = completion_with_cache_details(server_url, prompt)

        assert cached_tokens(baseline) == 0
        assert cached_tokens(warmed) > 0

        assert pause(server_url, mode=mode, clear_cache=False) == 200
        assert resume(server_url) == 200
        preserved = completion_with_cache_details(server_url, prompt)
        assert golden_output(preserved) == golden_output(baseline)
        assert cached_tokens(preserved) > 0

        assert pause(server_url, mode=mode, clear_cache=True) == 200
        assert resume(server_url) == 200
        cleared = completion_with_cache_details(server_url, prompt)
        assert golden_output(cleared) == golden_output(baseline)
        assert cached_tokens(cleared) == 0

    def test_chat_stream_rejected_while_paused(self, server_url):
        """The error event of a chat stream keeps the type of a retryable error."""
        assert pause(server_url, mode="abort") == 200
        response = requests.post(
            f"{server_url}/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "Count to three."}],
                "max_tokens": 4,
                "stream": True,
            },
            timeout=30,
        )
        response.raise_for_status()
        events = [
            line.removeprefix("data: ")
            for line in response.text.splitlines()
            if line.startswith("data: ")
        ]
        assert events[-1] == "[DONE]"
        error = json.loads(events[-2])["error"]
        assert error["code"] == 503
        assert error["type"] == "ServiceUnavailableError"
