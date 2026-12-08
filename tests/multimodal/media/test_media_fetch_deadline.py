# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Both media fetch paths must give up at the same total deadline."""

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from vllm.connections import MediaFetchDeadlineExceededError
from vllm.exceptions import VLLMUnprocessableEntityError
from vllm.multimodal.media import MediaConnector

pytestmark = pytest.mark.cpu_test


# The fetch timeout is 1s, so the deadline is 2s. Without a deadline the
# async path retries at 1s, 4s and 16s (plus backoff) before giving up.
DEADLINE_S = 2.0
MAX_EXPECTED_S = 6.0


@pytest.fixture
def stalled_server():
    """Serve one URL that never responds within the test."""

    class Stalled(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(30)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stalled)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/slow.png"
    server.shutdown()


@pytest.mark.parametrize("is_async", [False, True])
def test_media_fetch_gives_up_at_the_total_deadline(
    monkeypatch, stalled_server, is_async
):
    monkeypatch.setenv("VLLM_IMAGE_FETCH_TIMEOUT", "1")
    monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
    connector = MediaConnector(media_io_kwargs={})

    async def fetch_async():
        return await connector.fetch_image_async(stalled_server)

    start = time.monotonic()
    with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
        if is_async:
            import asyncio

            asyncio.run(fetch_async())
        else:
            connector.fetch_image(stalled_server)
    elapsed = time.monotonic() - start

    assert isinstance(exc_info.value.__cause__, MediaFetchDeadlineExceededError)
    assert elapsed < MAX_EXPECTED_S, (
        f"{'async' if is_async else 'sync'} fetch took {elapsed:.1f}s, "
        f"deadline is {DEADLINE_S:.1f}s"
    )
