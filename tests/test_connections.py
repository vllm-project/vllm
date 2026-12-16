# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import errno
import gzip
import socket
import threading
import time
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import requests
import urllib3

import vllm.envs as envs
from vllm.connections import (
    HTTPConnection,
    HTTPResponseSizeExceededError,
    MediaFetchDeadlineExceededError,
    MediaRequestDownloadBudget,
    _is_dns_error,
    _is_permanent_dns_error,
    _is_retryable,
)
from vllm.exceptions import VLLMUnprocessableEntityError
from vllm.multimodal.media.connector import MediaConnector

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

_ONE_MIB = 1024 * 1024
_SMALL_BODY = b"a" * (_ONE_MIB // 2)
_LARGE_BODY = b"b" * (2 * _ONE_MIB)
_GZIP_BODY = gzip.compress(_SMALL_BODY)
_CHUNK_SIZE = 64 * 1024


class _MediaHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/drip":
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b"a")
                    self.wfile.flush()
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return
        gzip_response = self.path == "/gzip"
        if gzip_response:
            body = _GZIP_BODY
        else:
            body = _LARGE_BODY if "large" in self.path else _SMALL_BODY
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        if gzip_response:
            self.send_header("Content-Encoding", "gzip")
        if self.path != "/chunked-large":
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()

        try:
            for offset in range(0, len(body), _CHUNK_SIZE):
                self.wfile.write(body[offset : offset + _CHUNK_SIZE])
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def log_message(self, fmt: str, *args: object) -> None:
        return


@pytest.fixture
def local_media_server() -> Generator[str, None, None]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


class _SyncResponse:
    def __init__(self, chunks: list[bytes | Exception]) -> None:
        self.headers: dict[str, str] = {}
        self._chunks = chunks
        self.content_accessed = False
        self.iterated = 0

    @property
    def content(self) -> bytes:
        self.content_accessed = True
        raise AssertionError("bounded reads must not access response.content")

    def iter_content(self, chunk_size: int):
        del chunk_size
        for chunk in self._chunks:
            self.iterated += 1
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def raise_for_status(self) -> None:
        return

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class _AsyncContent:
    def __init__(self, chunks: list[bytes | Exception]) -> None:
        self._chunks = chunks
        self.iterated = 0

    async def iter_chunked(self, chunk_size: int):
        del chunk_size
        for chunk in self._chunks:
            self.iterated += 1
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk


class _AsyncResponse:
    def __init__(self, chunks: list[bytes | Exception]) -> None:
        self.content = _AsyncContent(chunks)
        self.content_length = None
        self.read = AsyncMock(
            side_effect=AssertionError("bounded reads must not call response.read()")
        )

    def raise_for_status(self) -> None:
        return

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        return False


def test_get_bytes_with_limit_streams_instead_of_materializing() -> None:
    response = _SyncResponse([b"abcd", b"efgh", b"ijkl"])
    connection = HTTPConnection()

    with (
        patch.object(
            connection,
            "get_response",
            return_value=response,
        ) as get_response,
        pytest.raises(HTTPResponseSizeExceededError, match="maximum size") as exc_info,
    ):
        connection.get_bytes("http://example.com/media", max_bytes=4)

    assert exc_info.value.parameter == "max_filesize_mb"

    get_response.assert_called_once_with(
        "http://example.com/media",
        stream=True,
        timeout=None,
        allow_redirects=True,
        deadline=None,
    )
    assert response.content_accessed is False
    assert response.iterated == 2


def test_get_bytes_decodes_gzip_with_deadline(local_media_server: str) -> None:
    connection = HTTPConnection(reuse_client=False)
    body = connection.get_bytes(
        f"{local_media_server}/gzip", timeout=2, deadline=time.monotonic() + 5
    )
    assert body == _SMALL_BODY


def test_get_bytes_interrupts_blocked_gzip_body_read_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
    local_media_server: str,
) -> None:
    connection = HTTPConnection(reuse_client=False)
    headers_sent = threading.Event()
    release_body = threading.Event()
    end_headers = _MediaHandler.end_headers
    deadline = time.monotonic() + 1

    def delay_response(handler: _MediaHandler) -> None:
        # Spend part of the initial attempt timeout before the body read begins.
        release_body.wait(timeout=max(0, deadline - 0.4 - time.monotonic()))
        end_headers(handler)
        headers_sent.set()
        release_body.wait(timeout=5)

    monkeypatch.setattr(_MediaHandler, "end_headers", delay_response)
    with ThreadPoolExecutor(max_workers=1) as executor:
        download = executor.submit(
            connection.get_bytes,
            f"{local_media_server}/gzip",
            timeout=5,
            deadline=deadline,
        )
        try:
            assert headers_sent.wait(timeout=2)
            with pytest.raises(MediaFetchDeadlineExceededError):
                download.result(timeout=max(0, deadline + 0.35 - time.monotonic()))
        finally:
            release_body.set()


def test_media_connector_deadline_interrupts_slow_stream(
    monkeypatch: pytest.MonkeyPatch,
    local_media_server: str,
) -> None:
    monkeypatch.setattr(envs, "VLLM_IMAGE_FETCH_TIMEOUT", 0.2)
    connector = MediaConnector(connection=HTTPConnection(reuse_client=False))
    start = time.monotonic()

    with pytest.raises(
        VLLMUnprocessableEntityError, match="Media fetch exceeded its time limit"
    ):
        connector.fetch_image(f"{local_media_server}/drip")

    assert time.monotonic() - start < 2


@pytest.mark.asyncio
async def test_async_get_bytes_with_limit_streams_instead_of_materializing() -> None:
    response = _AsyncResponse([b"abcd", b"efgh", b"ijkl"])
    connection = HTTPConnection()

    with (
        patch.object(
            connection,
            "get_async_response",
            new=AsyncMock(return_value=response),
        ),
        pytest.raises(HTTPResponseSizeExceededError, match="maximum size"),
    ):
        await connection.async_get_bytes("http://example.com/media", max_bytes=4)

    response.read.assert_not_awaited()
    assert response.content.iterated == 2


def test_request_download_budget_counts_across_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 1)
    budget = MediaRequestDownloadBudget()
    connection = HTTPConnection()
    first = _SyncResponse([b"a" * (3 * _ONE_MIB // 4)])
    second = _SyncResponse([b"b" * (_ONE_MIB // 2)])

    with patch.object(connection, "get_response", side_effect=[first, second]):
        connection.get_bytes("http://example.com/one", request_budget=budget)
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB"):
            connection.get_bytes("http://example.com/two", request_budget=budget)

    assert budget.used == 3 * _ONE_MIB // 4
    assert second.iterated == 1


@pytest.mark.asyncio
async def test_async_request_download_budget_counts_across_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 1)
    budget = MediaRequestDownloadBudget()
    connection = HTTPConnection()
    first = _AsyncResponse([b"a" * (3 * _ONE_MIB // 4)])
    second = _AsyncResponse([b"b" * (_ONE_MIB // 2)])

    with patch.object(
        connection, "get_async_response", new=AsyncMock(side_effect=[first, second])
    ):
        await connection.async_get_bytes(
            "http://example.com/one", request_budget=budget
        )
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB"):
            await connection.async_get_bytes(
                "http://example.com/two", request_budget=budget
            )

    assert budget.used == 3 * _ONE_MIB // 4
    assert second.content.iterated == 1


def test_request_download_budget_counts_retried_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 1)
    monkeypatch.setattr("vllm.connections.time.sleep", lambda _: None)
    budget = MediaRequestDownloadBudget()
    connection = HTTPConnection()
    body = b"a" * (3 * _ONE_MIB // 4)
    interrupted = _SyncResponse([body[: _ONE_MIB // 2], requests.ConnectionError()])

    with (
        patch.object(
            connection,
            "get_response",
            side_effect=[interrupted, _SyncResponse([body])],
        ),
        pytest.raises(ValueError, match="including retried attempts"),
    ):
        connection.get_bytes("http://example.com/media", request_budget=budget)


@pytest.mark.asyncio
async def test_async_request_download_budget_counts_retried_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", 1)
    monkeypatch.setattr("vllm.connections.asyncio.sleep", AsyncMock())
    budget = MediaRequestDownloadBudget()
    connection = HTTPConnection()
    body = b"a" * (3 * _ONE_MIB // 4)
    interrupted = _AsyncResponse(
        [body[: _ONE_MIB // 2], aiohttp.ClientConnectionError()]
    )

    with (
        patch.object(
            connection,
            "get_async_response",
            new=AsyncMock(side_effect=[interrupted, _AsyncResponse([body])]),
        ),
        pytest.raises(ValueError, match="including retried attempts"),
    ):
        await connection.async_get_bytes(
            "http://example.com/media", request_budget=budget
        )


def test_get_bytes_rejects_content_length_over_limit(
    monkeypatch: pytest.MonkeyPatch, local_media_server: str
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 1, raising=False)
    connection = HTTPConnection(reuse_client=False)

    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"):
        connection.get_bytes(f"{local_media_server}/large")


@pytest.mark.asyncio
async def test_async_get_bytes_rejects_stream_over_limit_without_content_length(
    monkeypatch: pytest.MonkeyPatch, local_media_server: str
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 1, raising=False)
    connection = HTTPConnection(reuse_client=False)

    try:
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB"):
            await connection.async_get_bytes(f"{local_media_server}/chunked-large")
    finally:
        if connection._async_client is not None:
            await connection._async_client.close()


@pytest.mark.asyncio
async def test_get_bytes_allows_body_within_limit(
    monkeypatch: pytest.MonkeyPatch, local_media_server: str
) -> None:
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", 1, raising=False)
    connection = HTTPConnection(reuse_client=False)

    assert connection.get_bytes(f"{local_media_server}/small") == _SMALL_BODY

    try:
        actual = await connection.async_get_bytes(f"{local_media_server}/small")
        assert actual == _SMALL_BODY
    finally:
        if connection._async_client is not None:
            await connection._async_client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("always_incomplete", [False, True], ids=["recover", "exhaust"])
async def test_get_bytes_retries_incomplete_response(
    monkeypatch: pytest.MonkeyPatch,
    local_media_server: str,
    use_async: bool,
    always_incomplete: bool,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 2)
    monkeypatch.setattr("vllm.connections.time.sleep", lambda _: None)
    monkeypatch.setattr("vllm.connections.asyncio.sleep", AsyncMock())
    attempts = 0
    serve_complete_response = _MediaHandler.do_GET

    def serve_response(handler: _MediaHandler) -> None:
        nonlocal attempts
        attempts += 1
        if attempts == 1 or always_incomplete:
            handler.send_response(200)
            handler.send_header("Content-Length", str(len(_SMALL_BODY)))
            handler.end_headers()
            handler.wfile.write(_SMALL_BODY[:_CHUNK_SIZE])
            handler.close_connection = True
        else:
            serve_complete_response(handler)

    monkeypatch.setattr(_MediaHandler, "do_GET", serve_response)
    connection = HTTPConnection()
    url = f"{local_media_server}/small"

    async def download() -> bytes:
        if use_async:
            return await connection.async_get_bytes(url, timeout=2)
        return connection.get_bytes(url, timeout=2, deadline=time.monotonic() + 10)

    try:
        if always_incomplete:
            error_type = (
                aiohttp.ClientPayloadError
                if use_async
                else requests.exceptions.ChunkedEncodingError
            )
            with pytest.raises(error_type):
                await download()
        else:
            assert await download() == _SMALL_BODY
        assert attempts == 2
    finally:
        if connection._async_client is not None:
            await connection._async_client.close()
        if connection._sync_client is not None:
            connection._sync_client.close()


_PERMANENT_DNS_MESSAGE = "Name or service not known"
_TEMPORARY_DNS_MESSAGE = "Temporary failure in name resolution"


def _dns_gaierror(*, temporary: bool = False) -> socket.gaierror:
    """Build the resolver error `socket.getaddrinfo` raises for a bad host."""
    if temporary:
        return socket.gaierror(socket.EAI_AGAIN, _TEMPORARY_DNS_MESSAGE)
    return socket.gaierror(socket.EAI_NONAME, _PERMANENT_DNS_MESSAGE)


def _aiohttp_dns_error(*, temporary: bool = False) -> aiohttp.ClientConnectorDNSError:
    """Build the error `aiohttp` raises when the host cannot be resolved."""
    return aiohttp.ClientConnectorDNSError(
        connection_key=MagicMock(),
        os_error=_dns_gaierror(temporary=temporary),
    )


def _name_resolution_error(
    *, temporary: bool = False
) -> urllib3.exceptions.NameResolutionError:
    """Build the DNS failure chain that `urllib3` raises for a bad host."""
    dns_error = _dns_gaierror(temporary=temporary)
    exc = urllib3.exceptions.NameResolutionError(
        host="nonexistent.invalid",
        conn=MagicMock(),
        reason=dns_error,
    )
    exc.__cause__ = dns_error
    return exc


def _max_retry_error(*, temporary: bool = False) -> urllib3.exceptions.MaxRetryError:
    """Wrap the DNS failure the way `urllib3` reports exhausted retries."""
    exc = urllib3.exceptions.MaxRetryError(
        pool=MagicMock(),
        url="/image.png",
        reason=_name_resolution_error(temporary=temporary),
    )
    exc.__cause__ = exc.reason
    return exc


def _requests_dns_error(
    *, temporary: bool = False
) -> requests.exceptions.ConnectionError:
    """Build the chain that `requests` raises for a host that does not resolve."""
    retry_error = _max_retry_error(temporary=temporary)
    exc = requests.exceptions.ConnectionError(retry_error)
    # `requests` raises inside the `except` block, so the `urllib3` wrapper is
    # reachable through `__context__` as well as through the arguments.
    exc.__context__ = retry_error
    return exc


_DNS_ERROR_BUILDERS = [
    pytest.param(_requests_dns_error, id="requests"),
    pytest.param(_aiohttp_dns_error, id="aiohttp"),
]


@pytest.mark.parametrize("build_error", _DNS_ERROR_BUILDERS)
def test_permanent_dns_error_is_not_retryable(
    build_error: Callable[..., BaseException],
) -> None:
    exc = build_error()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


@pytest.mark.parametrize("build_error", _DNS_ERROR_BUILDERS)
def test_temporary_dns_error_is_retryable(
    build_error: Callable[..., BaseException],
) -> None:
    """`EAI_AGAIN` only means the resolver is busy, so the fetch is retried."""
    exc = build_error(temporary=True)

    assert _is_dns_error(exc)
    assert not _is_permanent_dns_error(exc)
    assert _is_retryable(exc)


def test_is_permanent_dns_error_for_aiodns_without_errno() -> None:
    """`aiodns` failures surface as a DNS error that carries no errno."""
    exc = aiohttp.ClientConnectorDNSError(
        connection_key=MagicMock(),
        os_error=OSError(None, "DNS lookup failed"),
    )

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_for_gaierror() -> None:
    exc = _dns_gaierror()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_temporary_gaierror_without_wrapper_is_not_retryable() -> None:
    """A bare `gaierror` is not a connection error, so nothing retries it."""
    exc = _dns_gaierror(temporary=True)

    assert _is_dns_error(exc)
    assert not _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_follows_cause() -> None:
    exc = requests.exceptions.ConnectionError("Failed to resolve host")
    exc.__cause__ = _dns_gaierror()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_follows_context_over_unrelated_cause() -> None:
    exc = requests.exceptions.ConnectionError("Max retries exceeded")
    exc.__cause__ = TimeoutError("unrelated")
    exc.__context__ = _dns_gaierror()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_follows_reason() -> None:
    exc = urllib3.exceptions.MaxRetryError(
        pool=MagicMock(),
        url="/image.png",
        reason=_dns_gaierror(),
    )

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_follows_urllib3_name_resolution_error() -> None:
    exc = _max_retry_error()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_follows_requests_wrapper_of_urllib3_error() -> None:
    """`requests` keeps the `urllib3` wrapper in its arguments and context."""
    exc = _requests_dns_error()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_dns_error_handles_cyclic_chains() -> None:
    exc = requests.exceptions.ConnectionError("first")
    other = requests.exceptions.ConnectionError("second")
    exc.__context__ = other
    other.__context__ = exc
    other.__cause__ = _dns_gaierror()

    assert _is_dns_error(exc)
    assert _is_permanent_dns_error(exc)
    assert not _is_retryable(exc)


def test_is_not_dns_error_for_connection_refused() -> None:
    refused = ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
    aiohttp_error = aiohttp.ClientConnectorError(
        connection_key=MagicMock(), os_error=refused
    )
    requests_error = requests.exceptions.ConnectionError(refused)

    for exc in (aiohttp_error, requests_error):
        assert not _is_dns_error(exc)
        assert not _is_permanent_dns_error(exc)
        assert _is_retryable(exc)


def test_get_bytes_does_not_retry_permanent_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = MagicMock()
    monkeypatch.setattr("vllm.connections.time.sleep", sleep)
    connection = HTTPConnection()

    with (
        patch.object(
            connection, "get_response", side_effect=_requests_dns_error()
        ) as get_response,
        pytest.raises(requests.exceptions.ConnectionError),
    ):
        connection.get_bytes("http://nonexistent.invalid/image.png")

    assert get_response.call_count == 1
    sleep.assert_not_called()


def test_get_bytes_retries_temporary_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = MagicMock()
    monkeypatch.setattr("vllm.connections.time.sleep", sleep)
    connection = HTTPConnection()

    with (
        patch.object(
            connection, "get_response", side_effect=_requests_dns_error(temporary=True)
        ) as get_response,
        pytest.raises(requests.exceptions.ConnectionError),
    ):
        connection.get_bytes("http://nonexistent.invalid/image.png")

    assert get_response.call_count == 3
    assert sleep.call_count == 2


def test_get_bytes_retries_non_dns_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = MagicMock()
    monkeypatch.setattr("vllm.connections.time.sleep", sleep)
    connection = HTTPConnection()
    refused = requests.exceptions.ConnectionError(
        ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
    )

    with (
        patch.object(connection, "get_response", side_effect=refused) as get_response,
        pytest.raises(requests.exceptions.ConnectionError),
    ):
        connection.get_bytes("http://127.0.0.1/image.png")

    assert get_response.call_count == 3
    assert sleep.call_count == 2


@pytest.mark.asyncio
async def test_async_get_bytes_does_not_retry_permanent_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = AsyncMock()
    monkeypatch.setattr("vllm.connections.asyncio.sleep", sleep)
    connection = HTTPConnection()

    with (
        patch.object(
            connection,
            "get_async_response",
            new=AsyncMock(side_effect=_aiohttp_dns_error()),
        ) as get_async_response,
        pytest.raises(aiohttp.ClientConnectorDNSError),
    ):
        await connection.async_get_bytes("http://nonexistent.invalid/image.png")

    assert get_async_response.await_count == 1
    sleep.assert_not_awaited()


@pytest.mark.asyncio
async def test_async_get_bytes_retries_temporary_dns_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = AsyncMock()
    monkeypatch.setattr("vllm.connections.asyncio.sleep", sleep)
    connection = HTTPConnection()

    with (
        patch.object(
            connection,
            "get_async_response",
            new=AsyncMock(side_effect=_aiohttp_dns_error(temporary=True)),
        ) as get_async_response,
        pytest.raises(aiohttp.ClientConnectorDNSError),
    ):
        await connection.async_get_bytes("http://nonexistent.invalid/image.png")

    assert get_async_response.await_count == 3
    assert sleep.await_count == 2


@pytest.mark.asyncio
async def test_async_get_bytes_retries_non_dns_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
    sleep = AsyncMock()
    monkeypatch.setattr("vllm.connections.asyncio.sleep", sleep)
    connection = HTTPConnection()
    refused = aiohttp.ClientConnectorError(
        connection_key=MagicMock(),
        os_error=ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused"),
    )

    with (
        patch.object(
            connection,
            "get_async_response",
            new=AsyncMock(side_effect=refused),
        ) as get_async_response,
        pytest.raises(aiohttp.ClientConnectorError),
    ):
        await connection.async_get_bytes("http://127.0.0.1/image.png")

    assert get_async_response.await_count == 3
    assert sleep.await_count == 2
