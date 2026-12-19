# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sending a request again when the connection it was sent on is closed.

`vllm bench serve` drops a pooled connection that has been idle for
`KEEPALIVE_TIMEOUT` seconds so that it is never given to a request after the
server's keep-alive (`VLLM_HTTP_TIMEOUT_KEEP_ALIVE`, 5 by default) has closed
it.  Should a request still land on a connection that is closed before any
part of a response arrives, it is sent once more.  The request functions are
run against a local server that answers the first request on a connection and
closes the connection when it is reused.  Only that failure is sent again.
"""

import asyncio
import socket
import struct
from collections.abc import Awaitable, Callable

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from vllm.benchmarks.lib.endpoint_request_func import (
    RequestFuncInput,
    RequestFuncOutput,
    async_request_openai_audio,
    async_request_openai_chat_completions,
    async_request_openai_completions,
    async_request_openai_embeddings,
    async_request_openai_responses,
    async_request_profile,
)

pytestmark = pytest.mark.skip_global_cleanup

_REQUEST_FUNCS: dict[str, Callable[..., Awaitable[RequestFuncOutput]]] = {
    "completions": async_request_openai_completions,
    "chat": async_request_openai_chat_completions,
    "responses": async_request_openai_responses,
    "embeddings": async_request_openai_embeddings,
    "audio": async_request_openai_audio,
}

# Endpoint id -> (path, reply).  A reply is a content type and the writes the
# response consists of.
_REPLIES = {
    "completions": (
        "/v1/completions",
        "text/event-stream",
        (
            b'data: {"choices":[{"text":"Hello"}]}\n\n',
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n',
            b"data: [DONE]\n\n",
        ),
    ),
    "chat": (
        "/v1/chat/completions",
        "text/event-stream",
        (
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n',
            b"data: [DONE]\n\n",
        ),
    ),
    "responses": (
        "/v1/responses",
        "text/event-stream",
        (
            (
                b"event: response.output_text.delta\n"
                b'data: {"type":"response.output_text.delta","delta":"Hello"}\n\n'
            ),
            (
                b"event: response.completed\n"
                b'data: {"type":"response.completed","response":{"status":"completed",'
                b'"usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
            ),
        ),
    ),
    "audio": (
        "/v1/audio/transcriptions",
        "text/event-stream",
        (
            b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n',
            b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n',
            b"data: [DONE]\n\n",
        ),
    ),
    "embeddings": (
        "/v1/embeddings",
        "application/json",
        (b'{"data":[{"embedding":[0.0]}],"usage":{"prompt_tokens":5}}',),
    ),
    "profile": ("/start_profile", "application/json", (b"{}",)),
}

_STREAM_ENDPOINTS = ["completions", "chat", "responses"]

# What the closed connection costs the request before it fails.  Long enough
# to tell whether the re-send restarted the latency clocks.
CLOSE_DELAY = 0.15
# The server reads the request and stays silent for longer than this.
NO_RESPONSE_TIMEOUT = aiohttp.ClientTimeout(total=30, sock_read=0.3)


class _Server:
    """Stands in for the API server.

    `first` and `reused` say what happens to a request that arrives on a new
    and on a reused connection: `respond`, `close` (closed without a response)
    or `reset` (likewise, with an RST).  Any action with the suffix `_unread`
    closes the connection before the request body is read.
    """

    def __init__(
        self,
        first: str = "respond",
        *,
        reused: str = "close",
        status: int = 200,
        close_delay: float = 0.0,
        hang: bool = False,
        truncate: bool = False,
    ) -> None:
        self.first = first
        self.reused = reused
        self.status = status
        self.close_delay = close_delay
        self.hang = hang
        self.truncate = truncate
        self.requests: list[bytes] = []
        # The transports themselves: keeping them alive keeps their identities.
        self.connections: set[asyncio.Transport] = set()
        app = web.Application()
        for path, _, _ in _REPLIES.values():
            app.router.add_post(path, self.handle)
        self._server = TestServer(app)

    async def handle(self, request: web.Request) -> web.StreamResponse:
        transport = request.transport
        assert transport is not None
        action = self.reused if transport in self.connections else self.first
        self.connections.add(transport)
        unread = action.endswith("_unread")
        if not unread:
            self.requests.append(await request.read())
        else:
            # Something is still waiting in the socket, so closing sends an RST.
            action = action.removesuffix("_unread")

        if self.hang:
            while not transport.is_closing():
                await asyncio.sleep(0.01)
            return web.Response(status=503)
        if action != "respond":
            if self.close_delay:
                await asyncio.sleep(self.close_delay)
            if action == "reset":
                sock = transport.get_extra_info("socket")
                sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            transport.close()
            # The connection is gone, so this is never written.
            return web.Response(status=503)
        if self.status != 200:
            return web.Response(status=self.status, reason="Conflict")

        _, content_type, chunks = _REPLIES[endpoint_of(request.path)]
        if len(chunks) == 1:
            return web.Response(body=chunks[0], content_type=content_type)
        response = web.StreamResponse(headers={"Content-Type": content_type})
        await response.prepare(request)
        for chunk in chunks[:1] if self.truncate else chunks:
            await response.write(chunk)
        if self.truncate:
            transport.close()
        else:
            await response.write_eof()
        return response


def endpoint_of(path: str) -> str:
    return next(key for key, (p, _, _) in _REPLIES.items() if p == path)


async def _run(
    server: _Server,
    endpoint: str,
    *,
    warm: bool = False,
    **request_kwargs,
) -> tuple[RequestFuncOutput, dict[str, int]]:
    """Send a request to `server` from a client that pools connections like
    `vllm bench serve` does.  With `warm`, a request is sent first, so that the
    measured one reuses its connection.  Returns the output and the client's
    count of connections created and reused."""
    counts = {"created": 0, "reused": 0}

    async def on_create(session, ctx, params) -> None:
        counts["created"] += 1

    async def on_reuse(session, ctx, params) -> None:
        counts["reused"] += 1

    trace = aiohttp.TraceConfig()
    trace.on_connection_create_end.append(on_create)
    trace.on_connection_reuseconn.append(on_reuse)
    await server._server.start_server()
    try:
        request_input = RequestFuncInput(
            prompt="Hello",
            api_url=str(server._server.make_url(_REPLIES[endpoint][0])),
            prompt_len=5,
            output_len=1,
            model="m",
            **request_kwargs,
        )
        async with aiohttp.ClientSession(
            trace_configs=[trace], timeout=NO_RESPONSE_TIMEOUT
        ) as session:

            async def send() -> RequestFuncOutput:
                if endpoint == "profile":
                    return await async_request_profile(request_input.api_url, session)
                return await _REQUEST_FUNCS[endpoint](request_input, session)

            if warm:
                warmup = await send()
                assert warmup.success, warmup.error
            output = await send()
    finally:
        await server._server.close()
    return output, counts


def run(server: _Server, endpoint: str, **request_kwargs):
    return asyncio.run(_run(server, endpoint, **request_kwargs))


@pytest.mark.parametrize("endpoint", [key for key in _REPLIES if key != "audio"])
@pytest.mark.parametrize("failure", ["close", "reset"])
def test_request_on_a_closed_connection_is_sent_again(endpoint: str, failure: str):
    server = _Server(reused=failure, close_delay=CLOSE_DELAY)
    output, counts = run(server, endpoint, warm=True)

    assert output.success, output.error
    assert output.resent_after_disconnect
    # The warm-up, then the failed attempt and its re-sent copy.  The server
    # read both: a disconnect does not show that the request never arrived,
    # which is why the client drops idle connections first (KEEPALIVE_TIMEOUT).
    assert len(server.requests) == 3
    assert server.requests[1] == server.requests[2]
    # The re-send did not use the closed connection again.
    assert len(server.connections) == 2
    assert counts == {"created": 2, "reused": 1}

    # Both clocks start at the first attempt, which spent CLOSE_DELAY on the
    # connection that was closed under it.
    if endpoint != "profile":
        assert output.ttft >= CLOSE_DELAY
        assert output.latency >= output.ttft
    if endpoint in _STREAM_ENDPOINTS:
        assert output.generated_text == "Hello"


def test_request_the_server_never_read_is_sent_again():
    # The case the re-send is for: the server had already closed the connection,
    # so the request never arrived and only its re-sent copy was read.
    server = _Server(reused="close_unread", close_delay=CLOSE_DELAY)
    output, counts = run(server, "completions", warm=True)

    assert output.success, output.error
    assert output.resent_after_disconnect
    # The warm-up and the re-sent request; the first attempt was not read.
    assert len(server.requests) == 2
    assert server.requests[0] == server.requests[1]
    assert counts == {"created": 2, "reused": 1}


@pytest.mark.parametrize("failure", ["close", "reset"])
def test_second_failure_is_reported(failure: str):
    server = _Server(first=failure, reused=failure)
    output, _ = run(server, "completions")

    assert len(server.requests) == 2
    assert not output.success
    assert output.resent_after_disconnect


def test_http_error_is_not_sent_again():
    server = _Server(status=409)
    output, _ = run(server, "completions")

    assert len(server.requests) == 1
    assert not output.success
    assert output.status_code == 409
    assert not output.resent_after_disconnect


def test_unreachable_server_is_not_sent_again():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/v1/completions"

    async def send() -> RequestFuncOutput:
        async with aiohttp.ClientSession() as session:
            return await async_request_openai_completions(
                RequestFuncInput(
                    prompt="Hello", api_url=url, prompt_len=5, output_len=1, model="m"
                ),
                session,
            )

    output = asyncio.run(send())

    assert not output.success
    assert "ClientConnectorError" in output.error
    assert not output.resent_after_disconnect


def test_server_that_stays_silent_is_not_sent_again():
    # The server may still be working on the request, so sending it again
    # would double the load.  The client gives up with a real aiohttp timeout.
    server = _Server(hang=True)
    output, _ = run(server, "completions")

    assert len(server.requests) == 1
    assert not output.success
    assert "TimeoutError" in output.error
    assert not output.resent_after_disconnect


def test_interrupted_stream_is_not_sent_again():
    # The failure arrives after the first token, outside the re-send.
    server = _Server(truncate=True)
    output, _ = run(server, "completions")

    assert len(server.requests) == 1
    assert not output.success
    assert output.ttft > 0
    assert not output.resent_after_disconnect


def test_audio_file_is_sent_again_in_full(tmp_path):
    soundfile = pytest.importorskip("soundfile")
    audio_path = tmp_path / "audio.wav"
    soundfile.write(audio_path, [0.0] * 160, 16000)
    wav = audio_path.read_bytes()

    server = _Server(reused="close")
    output, _ = run(
        server, "audio", warm=True, multi_modal_content={"audio_path": str(audio_path)}
    )

    assert output.success, output.error
    assert output.resent_after_disconnect
    # aiohttp closes a file whose upload failed, so the re-send uploads a fresh
    # handle: the three bodies have to be identical.
    assert [_file_field(body) for body in server.requests] == [wav, wav, wav]


def _file_field(multipart: bytes) -> bytes:
    """The bytes of the field named "file" in a multipart body."""
    _, _, rest = multipart.partition(b'name="file"')
    _, _, payload = rest.partition(b"\r\n\r\n")
    return payload[: payload.index(b"\r\n--")]
