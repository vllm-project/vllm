# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import functools
import inspect
import socket
import threading
import time
from collections.abc import (
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Mapping,
    MutableMapping,
)
from pathlib import Path
from typing import Any, ParamSpec, TypeVar
from urllib.parse import urljoin

import aiohttp
import requests
from urllib3.util import parse_url
from urllib3.util.ssltransport import SSLTransport

import vllm.envs as envs
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.utils.media_address_pinning import (
    pin_addresses,
    pinned_async_session,
    pinned_sync_session,
    proxy_applies,
)
from vllm.utils.mem_constants import KiB_bytes, MiB_bytes
from vllm.version import __version__ as VLLM_VERSION

logger = init_logger(__name__)

_P = ParamSpec("_P")
_T = TypeVar("_T")

# Multiplier applied to timeout and sleep on each retry attempt.
# Attempt N uses: base_timeout * (_RETRY_BACKOFF_FACTOR ** N) for the
# per-attempt timeout and sleeps _RETRY_BACKOFF_FACTOR ** N seconds.
_RETRY_BACKOFF_FACTOR = 4
_RESPONSE_READ_CHUNK_SIZE = 64 * KiB_bytes

# Cap on hops followed by the guarded (validate_url) fetch path below.
_MEDIA_MAX_REDIRECTS = 5
_MEDIA_REDIRECT_STATUSES = (301, 302, 303, 307, 308)


def _next_redirect_url(current_url: str, location: str | None) -> str:
    """Resolve a redirect Location against the URL that produced it."""
    if not location:
        raise ValueError(f"Redirect from {current_url} has no Location header")
    return urljoin(current_url, location)


def _dial_url(url: str) -> str:
    """Re-serialize a URL from its urllib3 parse before dialing it.

    Callers validate the urllib3 parse of a URL, but the HTTP clients may
    parse the same text differently (aiohttp uses yarl; e.g. backslash-@
    attacks dial a different host than urllib3 reports). Dialing the
    re-serialized URL guarantees the dialed host is the validated one.
    Same defense as run_batch's URL normalization.
    """
    return parse_url(url).url or url


class HTTPResponseSizeExceededError(VLLMValidationError):
    """Raised when an HTTP response exceeds a caller-supplied byte ceiling."""

    def __init__(self, max_bytes: int, received_bytes: int) -> None:
        self.max_bytes = max_bytes
        self.received_bytes = received_bytes
        super().__init__(
            "Maximum file size exceeded: HTTP response exceeded maximum size "
            f"of {max_bytes} bytes (received at least {received_bytes} bytes)",
            parameter="max_filesize_mb",
            value=received_bytes / MiB_bytes,
        )


class MediaDownloadSizeExceededError(ValueError):
    """Raised when a remote media download exceeds the configured byte limit."""

    def __init__(self, max_bytes: int, received_bytes: int | None = None) -> None:
        self.max_bytes = max_bytes
        self.received_bytes = received_bytes
        max_size_mb = max_bytes / MiB_bytes
        message = (
            "Remote media download exceeds "
            f"VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB={max_size_mb:g}"
        )
        if received_bytes is not None:
            message += f" (received at least {received_bytes} bytes)"
        super().__init__(message)


class MediaFetchDeadlineExceededError(ValueError):
    """Raised when a synchronous media download exceeds its total time limit."""


class MediaRequestDownloadSizeExceededError(ValueError):
    """Raised when all HTTP media downloads in one request exceed the limit."""


class MediaRequestDownloadBudget:
    """Thread-safe total of HTTP media bytes received for one request."""

    def __init__(self) -> None:
        self.used = 0
        self._lock = threading.Lock()

    def charge(self, size: int) -> None:
        limit_mb = envs.VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB
        if limit_mb <= 0:
            return
        limit = limit_mb * MiB_bytes
        with self._lock:
            received = self.used + size
            if received > limit:
                raise MediaRequestDownloadSizeExceededError(
                    "Request media downloads exceed "
                    f"VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB={limit_mb:g} "
                    f"({received} bytes received, including retried attempts)."
                )
            self.used = received


def _get_media_download_limit_bytes() -> int | None:
    max_size_mb = envs.VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB
    if max_size_mb <= 0:
        return None
    return max_size_mb * MiB_bytes


def _get_response_size_limit(max_bytes: int | None) -> tuple[int | None, bool]:
    media_max_bytes = _get_media_download_limit_bytes()
    if media_max_bytes is not None and (
        max_bytes is None or media_max_bytes <= max_bytes
    ):
        return media_max_bytes, True
    return max_bytes, False


def _raise_size_exceeded(
    max_bytes: int, received_bytes: int, media_download_limit: bool
) -> None:
    if media_download_limit:
        raise MediaDownloadSizeExceededError(max_bytes, received_bytes)
    raise HTTPResponseSizeExceededError(max_bytes, received_bytes)


def _check_content_length(
    content_length: str | int | None,
    max_bytes: int | None,
    media_download_limit: bool,
) -> None:
    if content_length is None or max_bytes is None:
        return
    try:
        parsed_length = int(content_length)
    except (TypeError, ValueError):
        return
    if parsed_length > max_bytes:
        _raise_size_exceeded(max_bytes, parsed_length, media_download_limit)


def _append_chunk(
    chunks: list[bytes],
    chunk: bytes,
    received_bytes: int,
    max_bytes: int | None,
    media_download_limit: bool,
    request_budget: MediaRequestDownloadBudget | None = None,
) -> int:
    if not chunk:
        return received_bytes
    received_bytes += len(chunk)
    if max_bytes is not None and received_bytes > max_bytes:
        _raise_size_exceeded(max_bytes, received_bytes, media_download_limit)
    if request_budget is not None:
        request_budget.charge(len(chunk))
    chunks.append(chunk)
    return received_bytes


def _remaining_media_timeout(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise MediaFetchDeadlineExceededError("Media fetch exceeded its time limit")
    return remaining


class _BodyReadSocket:
    """Apply the deadline to I/O below HTTP buffering and content decoding."""

    def __init__(self, sock: socket.socket | SSLTransport, deadline: float) -> None:
        self._sock = sock
        self._deadline = deadline

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sock, name)

    def _call(self, operation: Callable[..., _T], *args: Any) -> _T:
        remaining = _remaining_media_timeout(self._deadline)
        timeout = self._sock.gettimeout()
        if timeout is not None and timeout <= remaining:
            return operation(*args)
        self._sock.settimeout(remaining)
        try:
            return operation(*args)
        finally:
            self._sock.settimeout(timeout)

    def recv_into(self, buffer: memoryview) -> int | bytes | None:
        sock = self._sock
        if isinstance(sock, SSLTransport):
            # HTTPS proxies can do several socket reads within one TLS read.
            transport = sock.socket
            sock.socket = _BodyReadSocket(transport, self._deadline)  # type: ignore[assignment]
            try:
                return sock.recv_into(buffer)
            finally:
                sock.socket = transport
        return self._call(sock.recv_into, buffer)

    def recv(self, size: int) -> int | bytes:
        return self._call(self._sock.recv, size)

    def sendall(self, data: bytes) -> None:
        self._call(self._sock.sendall, data)


def _set_body_read_deadline(
    response: requests.Response, *, deadline: float, **_: Any
) -> None:
    try:
        _remaining_media_timeout(deadline)
        # urllib3 1.x can otherwise return partial data after a premature EOF.
        response.raw.enforce_content_length = True
        # The stock Requests adapter uses http.client for urllib3 1.x and
        # 2.x. Each response owns its SocketIO, even on a reused connection.
        original = response.raw._original_response
        if original is not None and original.fp is not None:
            raw: Any = original.fp.raw
            raw._sock = _BodyReadSocket(raw._sock, deadline)
    except Exception:
        response.close()
        raise


def _read_response_bytes(
    response: requests.Response,
    max_bytes: int | None,
    request_budget: MediaRequestDownloadBudget | None = None,
    deadline: float | None = None,
) -> bytes:
    max_bytes, media_download_limit = _get_response_size_limit(max_bytes)
    if max_bytes is None and request_budget is None and deadline is None:
        return response.content

    _check_content_length(
        response.headers.get("Content-Length"),
        max_bytes,
        media_download_limit,
    )
    chunks: list[bytes] = []
    received_bytes = 0
    if deadline is not None:
        _remaining_media_timeout(deadline)
    for chunk in response.iter_content(_RESPONSE_READ_CHUNK_SIZE):
        if deadline is not None:
            _remaining_media_timeout(deadline)
        received_bytes = _append_chunk(
            chunks,
            chunk,
            received_bytes,
            max_bytes,
            media_download_limit,
            request_budget,
        )
    if deadline is not None:
        _remaining_media_timeout(deadline)
    return b"".join(chunks)


async def _async_read_response_bytes(
    response: aiohttp.ClientResponse,
    max_bytes: int | None,
    request_budget: MediaRequestDownloadBudget | None = None,
) -> bytes:
    max_bytes, media_download_limit = _get_response_size_limit(max_bytes)
    if max_bytes is None and request_budget is None:
        return await response.read()

    _check_content_length(response.content_length, max_bytes, media_download_limit)
    chunks: list[bytes] = []
    received_bytes = 0
    async for chunk in response.content.iter_chunked(_RESPONSE_READ_CHUNK_SIZE):
        received_bytes = _append_chunk(
            chunks,
            chunk,
            received_bytes,
            max_bytes,
            media_download_limit,
            request_budget,
        )
    return b"".join(chunks)


def _is_retryable(exc: Exception) -> bool:
    """Return True for transient errors that are worth retrying.

    Retryable:
      - Timeouts (aiohttp, requests, stdlib)
      - Connection-level failures (refused, reset, DNS)
      - Response-body transfer failures (incomplete or malformed payloads)
      - Server errors (5xx) -- includes S3 503 SlowDown
    Not retryable:
      - Client errors (4xx) -- bad URL, auth, not-found
      - Programming errors (ValueError, TypeError, ...)
    """
    # Timeouts
    if isinstance(
        exc,
        (
            TimeoutError,
            asyncio.TimeoutError,
            requests.exceptions.Timeout,
            aiohttp.ServerTimeoutError,
        ),
    ):
        return True
    # Connection-level failures
    if isinstance(
        exc,
        (
            ConnectionError,
            aiohttp.ClientConnectionError,
            requests.exceptions.ConnectionError,
        ),
    ):
        return True
    # A connection closed during a body read can raise a payload error.
    if isinstance(
        exc,
        (aiohttp.ClientPayloadError, requests.exceptions.ChunkedEncodingError),
    ):
        return True
    # aiohttp server-side disconnects
    if isinstance(exc, aiohttp.ServerDisconnectedError):
        return True
    # requests 5xx -- raise_for_status() throws HTTPError
    if (
        isinstance(exc, requests.exceptions.HTTPError)
        and exc.response is not None
        and exc.response.status_code >= 500
    ):
        return True
    # aiohttp 5xx -- raise_for_status() throws ClientResponseError
    return isinstance(exc, aiohttp.ClientResponseError) and exc.status >= 500


def _log_retry(
    args: tuple,
    kwargs: dict,
    attempt: int,
    max_retries: int,
    attempt_timeout: float | None,
    exc: Exception,
    backoff: float,
    base_timeout: float | None,
) -> None:
    # args[0] is `self` (bound method), args[1] is the URL
    url = args[1] if len(args) > 1 else kwargs.get("url")
    timeout_info = (
        f"timeout={attempt_timeout:.3f}s" if base_timeout is not None else "no timeout"
    )
    next_timeout = (
        f" with timeout={base_timeout * (_RETRY_BACKOFF_FACTOR ** (attempt + 1)):.3f}s"
        if base_timeout is not None
        else ""
    )
    logger.warning(
        "HTTP fetch failed for %s (attempt %d/%d, %s): %s -- retrying in %.3fs%s",
        url,
        attempt + 1,
        max_retries,
        timeout_info,
        exc,
        backoff,
        next_timeout,
    )


def _sync_retry(
    fn: Callable[_P, _T],
) -> Callable[_P, _T]:
    """Add retry logic with exponential backoff to a sync method.

    The decorated method must accept `timeout` as a keyword argument.
    The decorator replaces it with a per-attempt timeout that grows by
    `_RETRY_BACKOFF_FACTOR` on each retry so transient slowness on busy
    hosts is absorbed.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> _T:
        base_timeout: float | None = kwargs.get("timeout")
        deadline: float | None = kwargs.get("deadline")
        max_retries = max(envs.VLLM_MEDIA_FETCH_MAX_RETRIES, 1)

        for attempt in range(max_retries):
            attempt_timeout = (
                base_timeout * (_RETRY_BACKOFF_FACTOR**attempt)
                if base_timeout is not None
                else None
            )
            if deadline is not None:
                remaining = _remaining_media_timeout(deadline)
                attempt_timeout = min(attempt_timeout or remaining, remaining)
            kwargs["timeout"] = attempt_timeout
            try:
                return fn(*args, **kwargs)
            except Exception as e:
                if deadline is not None and time.monotonic() >= deadline:
                    raise MediaFetchDeadlineExceededError(
                        "Media fetch exceeded its time limit"
                    ) from e
                if not _is_retryable(e) or attempt + 1 >= max_retries:
                    raise
                backoff = _RETRY_BACKOFF_FACTOR**attempt
                _log_retry(
                    args,
                    kwargs,
                    attempt,
                    max_retries,
                    attempt_timeout,
                    e,
                    backoff,
                    base_timeout,
                )
                time.sleep(
                    max(0, min(backoff, deadline - time.monotonic()))
                    if deadline is not None
                    else backoff
                )

        raise AssertionError("unreachable")

    return wrapper  # type: ignore[return-value]


def _async_retry(
    fn: Callable[_P, Coroutine[Any, Any, _T]],
) -> Callable[_P, Coroutine[Any, Any, _T]]:
    """Add retry logic with exponential backoff to an async method.

    The decorated method must accept `timeout` as a keyword argument.
    The decorator replaces it with a per-attempt timeout that grows by
    `_RETRY_BACKOFF_FACTOR` on each retry so transient slowness on busy
    hosts is absorbed.
    """

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any) -> _T:
        base_timeout: float | None = kwargs.get("timeout")
        deadline: float | None = kwargs.get("deadline")
        max_retries = max(envs.VLLM_MEDIA_FETCH_MAX_RETRIES, 1)

        for attempt in range(max_retries):
            attempt_timeout = (
                base_timeout * (_RETRY_BACKOFF_FACTOR**attempt)
                if base_timeout is not None
                else None
            )
            if deadline is not None:
                remaining = _remaining_media_timeout(deadline)
                attempt_timeout = min(attempt_timeout or remaining, remaining)
            kwargs["timeout"] = attempt_timeout
            try:
                return await fn(*args, **kwargs)
            except Exception as e:
                if deadline is not None and time.monotonic() >= deadline:
                    raise MediaFetchDeadlineExceededError(
                        "Media fetch exceeded its time limit"
                    ) from e
                if not _is_retryable(e) or attempt + 1 >= max_retries:
                    raise
                backoff = _RETRY_BACKOFF_FACTOR**attempt
                _log_retry(
                    args,
                    kwargs,
                    attempt,
                    max_retries,
                    attempt_timeout,
                    e,
                    backoff,
                    base_timeout,
                )
                if deadline is not None:
                    backoff = max(0.0, min(backoff, deadline - time.monotonic()))
                await asyncio.sleep(backoff)

        raise AssertionError("unreachable")

    return wrapper  # type: ignore[return-value]


class HTTPConnection:
    """Helper class to send HTTP requests."""

    def __init__(self, *, reuse_client: bool = True) -> None:
        super().__init__()

        self.reuse_client = reuse_client

        self._sync_client: requests.Session | None = None
        self._async_client: aiohttp.ClientSession | None = None
        self._pinned_sync_client: requests.Session | None = None
        self._pinned_async_client: aiohttp.ClientSession | None = None

    def get_sync_client(self) -> requests.Session:
        if self._sync_client is None or not self.reuse_client:
            self._sync_client = requests.Session()

        return self._sync_client

    # NOTE: We intentionally use an async function even though it is not
    # required, so that the client is only accessible inside async event loop
    async def get_async_client(self) -> aiohttp.ClientSession:
        if self._async_client is None or not self.reuse_client:
            self._async_client = aiohttp.ClientSession(trust_env=True)

        return self._async_client

    def get_pinned_sync_client(self) -> requests.Session:
        if self._pinned_sync_client is None or not self.reuse_client:
            self._pinned_sync_client = pinned_sync_session()

        return self._pinned_sync_client

    async def get_pinned_async_client(self) -> aiohttp.ClientSession:
        if self._pinned_async_client is None or not self.reuse_client:
            self._pinned_async_client = pinned_async_session()

        return self._pinned_async_client

    def _validate_http_url(self, url: str):
        parsed_url = parse_url(url)

        if parsed_url.scheme not in ("http", "https"):
            raise ValueError(
                "Invalid HTTP URL: A valid HTTP URL must have scheme 'http' or 'https'."
            )

    def _headers(self, **extras: str) -> MutableMapping[str, str]:
        return {"User-Agent": f"vLLM/{VLLM_VERSION}", **extras}

    def get_response(
        self,
        url: str,
        *,
        stream: bool = False,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        allow_redirects: bool = True,
        deadline: float | None = None,
        pinned: bool = False,
    ):
        self._validate_http_url(url)

        client = self.get_pinned_sync_client() if pinned else self.get_sync_client()
        extra_headers = extra_headers or {}
        # Requests can consume redirect bodies before returning the response.
        hooks = None
        if deadline is not None:
            hooks = {
                "response": [
                    functools.partial(_set_body_read_deadline, deadline=deadline),
                    *client.hooks.get("response", ()),
                ]
            }

        return client.get(
            url,
            headers=self._headers(**extra_headers),
            stream=stream,
            timeout=timeout,
            allow_redirects=allow_redirects,
            hooks=hooks,
        )

    async def get_async_response(
        self,
        url: str,
        *,
        timeout: float | None = None,
        extra_headers: Mapping[str, str] | None = None,
        allow_redirects: bool = True,
        pinned: bool = False,
    ):
        self._validate_http_url(url)

        client = (
            await self.get_pinned_async_client()
            if pinned
            else await self.get_async_client()
        )
        extra_headers = extra_headers or {}

        return client.get(
            url,
            headers=self._headers(**extra_headers),
            timeout=timeout,
            allow_redirects=allow_redirects,
        )

    @_sync_retry
    def get_bytes(
        self,
        url: str,
        *,
        timeout: float | None = None,
        allow_redirects: bool = True,
        max_bytes: int | None = None,
        request_budget: MediaRequestDownloadBudget | None = None,
        deadline: float | None = None,
        validate_url: Callable[[str], Iterable[str] | None] | None = None,
    ) -> bytes:
        if validate_url is None:
            with self.get_response(
                url,
                stream=True,
                timeout=timeout,
                allow_redirects=allow_redirects,
                deadline=deadline,
            ) as r:
                r.raise_for_status()

                return _read_response_bytes(r, max_bytes, request_budget, deadline)

        # Guarded fetch: redirects are followed manually so `validate_url`
        # can check (e.g. DNS-resolve and filter) every hop *before* it is
        # requested. A 3xx reached with redirects disabled is returned as
        # the body, matching the unguarded path.
        current_url = url
        for _ in range(_MEDIA_MAX_REDIRECTS + 1):
            approved = validate_url(current_url)
            # Dial the validated, re-serialized URL (see _dial_url), and
            # resolve the next Location against what we actually dialed.
            request_url = _dial_url(current_url)
            # Pin the addresses the validator approved so the connection is
            # dialed to one of them and not to a rebound answer.
            pinned = not proxy_applies(request_url) and pin_addresses(
                parse_url(request_url).host, approved
            )
            with self.get_response(
                request_url,
                stream=True,
                timeout=timeout,
                allow_redirects=False,
                deadline=deadline,
                pinned=pinned,
            ) as r:
                if allow_redirects and r.status_code in _MEDIA_REDIRECT_STATUSES:
                    current_url = _next_redirect_url(
                        request_url, r.headers.get("Location")
                    )
                    continue
                r.raise_for_status()
                return _read_response_bytes(r, max_bytes, request_budget, deadline)
        raise ValueError(
            f"Too many redirects (more than {_MEDIA_MAX_REDIRECTS}) "
            f"while fetching {url}"
        )

    @_async_retry
    async def async_get_bytes(
        self,
        url: str,
        *,
        timeout: float | None = None,
        allow_redirects: bool = True,
        max_bytes: int | None = None,
        request_budget: MediaRequestDownloadBudget | None = None,
        deadline: float | None = None,
        validate_url: (
            Callable[[str], Awaitable[Iterable[str] | None] | Iterable[str] | None]
            | None
        ) = None,
    ) -> bytes:
        if validate_url is None:
            async with await self.get_async_response(
                url,
                timeout=timeout,
                allow_redirects=allow_redirects,
            ) as r:
                r.raise_for_status()

                return await _async_read_response_bytes(r, max_bytes, request_budget)

        # Guarded fetch: see get_bytes. The validator may be a sync callable
        # or a coroutine function; DNS work must run off the event loop.
        current_url = url
        for _ in range(_MEDIA_MAX_REDIRECTS + 1):
            approved = validate_url(current_url)
            if inspect.isawaitable(approved):
                approved = await approved
            # Dial the validated, re-serialized URL (see _dial_url), and
            # resolve the next Location against what we actually dialed.
            # This closes the urllib3/yarl backslash-@ parser differential.
            request_url = _dial_url(current_url)
            pinned = not proxy_applies(request_url) and pin_addresses(
                parse_url(request_url).host, approved
            )
            async with await self.get_async_response(
                request_url,
                timeout=timeout,
                allow_redirects=False,
                pinned=pinned,
            ) as r:
                if allow_redirects and r.status in _MEDIA_REDIRECT_STATUSES:
                    current_url = _next_redirect_url(
                        request_url, r.headers.get("Location")
                    )
                    continue
                r.raise_for_status()
                return await _async_read_response_bytes(r, max_bytes, request_budget)
        raise ValueError(
            f"Too many redirects (more than {_MEDIA_MAX_REDIRECTS}) "
            f"while fetching {url}"
        )

    def get_text(self, url: str, *, timeout: float | None = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.text

    async def async_get_text(
        self,
        url: str,
        *,
        timeout: float | None = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.text()

    def get_json(self, url: str, *, timeout: float | None = None) -> str:
        with self.get_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return r.json()

    async def async_get_json(
        self,
        url: str,
        *,
        timeout: float | None = None,
    ) -> str:
        async with await self.get_async_response(url, timeout=timeout) as r:
            r.raise_for_status()

            return await r.json()

    @_sync_retry
    def download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: float | None = None,
        chunk_size: int = 128,
    ) -> Path:
        try:
            with self.get_response(url, timeout=timeout) as r:
                r.raise_for_status()

                with save_path.open("wb") as f:
                    for chunk in r.iter_content(chunk_size):
                        f.write(chunk)

            return save_path
        except Exception:
            # Clean up partial downloads before retrying or propagating
            if save_path.exists():
                save_path.unlink()
            raise

    @_async_retry
    async def async_download_file(
        self,
        url: str,
        save_path: Path,
        *,
        timeout: float | None = None,
        chunk_size: int = 128,
    ) -> Path:
        try:
            async with await self.get_async_response(
                url,
                timeout=timeout,
            ) as r:
                r.raise_for_status()

                with save_path.open("wb") as f:
                    async for chunk in r.content.iter_chunked(chunk_size):
                        f.write(chunk)

            return save_path
        except Exception:
            # Clean up partial downloads before retrying or propagating
            if save_path.exists():
                save_path.unlink()
            raise


global_http_connection = HTTPConnection()
"""
The global [`HTTPConnection`][vllm.connections.HTTPConnection] instance used
by vLLM.
"""
