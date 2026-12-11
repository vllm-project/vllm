# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for VLLMUnprocessableEntityError and media fetch error handling.

Verifies that unprocessable image URLs (404, 403, DNS failures, etc.) return
HTTP 422 instead of 500.
"""

import errno
import threading
from collections.abc import Generator
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import requests

from vllm.connections import (
    HTTPConnection,
    MediaDownloadSizeExceededError,
    MediaFetchDeadlineExceededError,
    MediaRequestDownloadSizeExceededError,
)
from vllm.entrypoints.serve import create_error_response
from vllm.exceptions import VLLMClientError, VLLMUnprocessableEntityError
from vllm.multimodal.media import MediaConnector

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


@pytest.fixture
def status_server() -> Generator[tuple[str, list[str]], None, None]:
    """Local HTTP server returning the status code from `/status/<code>`."""
    requests_seen: list[str] = []

    class _StatusHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests_seen.append(self.path)
            code = int(self.path.rsplit("/", 1)[-1])
            self.send_response(code)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _StatusHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests_seen
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def _http_error(status_code: int) -> requests.exceptions.HTTPError:
    response = requests.Response()
    response.status_code = status_code
    return requests.exceptions.HTTPError(response=response)


FETCH_ERRORS = {
    "aiohttp-404": lambda: aiohttp.ClientResponseError(
        request_info=MagicMock(), history=(), status=404
    ),
    "requests-404": lambda: _http_error(404),
    "invalid-url": lambda: requests.exceptions.InvalidURL("Invalid URL"),
    "too-large": lambda: MediaDownloadSizeExceededError(1),
    "deadline": lambda: MediaFetchDeadlineExceededError("Time limit exceeded"),
    "unreachable": lambda: requests.exceptions.ConnectionError("Refused"),
    "value-error": lambda: ValueError("Invalid URL"),
}


class TestVLLMUnprocessableEntityError:
    """Tests for VLLMUnprocessableEntityError exception."""

    def test_creation(self):
        exc = VLLMUnprocessableEntityError("Test error")
        assert str(exc) == "Test error"
        assert exc.parameter is None

    def test_creation_with_parameter_and_value(self):
        exc = VLLMUnprocessableEntityError(
            "Test error",
            parameter="image_url",
            value="https://example.com/image.jpg",
        )
        assert "parameter=image_url" in str(exc)
        assert "value=https://example.com/image.jpg" in str(exc)

    def test_is_client_error_subclass(self):
        exc = VLLMUnprocessableEntityError("Test")
        assert isinstance(exc, VLLMClientError)


class TestMediaConnectorErrorHandling:
    """Tests for MediaConnector error handling."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])
    @pytest.mark.parametrize(
        ("status", "expected_attempts"),
        [(404, 1), (408, 1), (429, 1), (503, 3)],
    )
    async def test_fetch_image_http_error_status_returns_422(
        self,
        monkeypatch: pytest.MonkeyPatch,
        status_server: tuple[str, list[str]],
        use_async: bool,
        status: int,
        expected_attempts: int,
    ):
        """HTTP error responses from a media host return 422 (5xx after retries)."""
        monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
        monkeypatch.setattr("vllm.connections.time.sleep", lambda _: None)
        monkeypatch.setattr("vllm.connections.asyncio.sleep", AsyncMock())
        base_url, requests_seen = status_server
        connection = HTTPConnection()
        connector = MediaConnector(connection=connection)
        url = f"{base_url}/status/{status}"

        try:
            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                if use_async:
                    await connector.fetch_image_async(url)
                else:
                    connector.fetch_image(url)
        finally:
            if connection._async_client is not None:
                await connection._async_client.close()
            if connection._sync_client is not None:
                connection._sync_client.close()

        expected_cause = (
            aiohttp.ClientResponseError if use_async else requests.exceptions.HTTPError
        )
        assert exc_info.value.parameter == "image_url"
        assert f"HTTP {status} error" in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, expected_cause)
        assert len(requests_seen) == expected_attempts

    @pytest.mark.asyncio
    async def test_fetch_image_async_dns_error(self):
        """DNS errors that survive the fetch retries are reported as 422."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientConnectorDNSError(
                connection_key=MagicMock(),
                os_error=OSError(-2, "Name or service not known"),
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async(
                    "https://nonexistent.example/image.jpg"
                )

            assert exc_info.value.parameter == "image_url"
            assert "Could not connect to host" in str(exc_info.value)
            assert isinstance(exc_info.value.__cause__, aiohttp.ClientConnectorDNSError)

    @pytest.mark.asyncio
    async def test_fetch_image_async_timeout(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ServerTimeoutError("Timeout on reading")

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async("https://example.com/image.jpg")

            assert "Request timed out" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_fetch_image_async_local_fd_exhaustion_preserved(self):
        """EMFILE on this server is a server fault, not a bad URL."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientConnectorError(
                connection_key=MagicMock(),
                os_error=OSError(errno.EMFILE, "Too many open files"),
            )

            with pytest.raises(aiohttp.ClientConnectorError):
                await connector.fetch_image_async("https://example.com/image.jpg")

    def test_fetch_image_connection_error(self):
        """Connection errors that survive the fetch retries are reported as 422."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = requests.exceptions.ConnectionError(
                "HTTPConnectionPool(host='10.0.0.5', port=80): Max retries exceeded"
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/image.jpg")

            # The message must not echo the internal host or address.
            assert "10.0.0.5" not in str(exc_info.value)
            assert "Could not connect to host" in str(exc_info.value)

    def test_fetch_image_dns_error_retried_then_422(self, monkeypatch):
        """The retry loop in HTTPConnection runs before the error is wrapped."""
        monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "3")
        monkeypatch.setattr("vllm.connections.time.sleep", lambda _: None)
        connector = MediaConnector(connection=HTTPConnection())

        dns_error = requests.exceptions.ConnectionError("Name or service not known")
        with (
            patch.object(requests.Session, "get", side_effect=dns_error) as mock_get,
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            connector.fetch_image("https://nonexistent.example/image.jpg")

        assert mock_get.call_count == 3
        assert exc_info.value.__cause__ is dns_error

    def test_fetch_image_download_size_limit_error(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = MediaDownloadSizeExceededError(256 * 1024 * 1024)

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/image.jpg")

            assert "VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB=256" in str(exc_info.value)

    def test_fetch_image_request_download_size_limit_error(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = MediaRequestDownloadSizeExceededError(
                "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=256"
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/image.jpg")

            assert "VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB=256" in str(exc_info.value)

    @pytest.mark.parametrize("modality", ["audio", "video"])
    @pytest.mark.parametrize("make_error", FETCH_ERRORS.values(), ids=FETCH_ERRORS)
    def test_fetch_error_names_request_field(self, modality, make_error):
        """The 422 names the URL field the request sent, whatever the modality."""
        connector = MediaConnector()

        with (
            patch.object(connector.connection, "get_bytes", side_effect=make_error()),
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            getattr(connector, f"fetch_{modality}")("https://example.com/media")

        assert exc_info.value.parameter == f"{modality}_url"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("modality", ["audio", "video"])
    @pytest.mark.parametrize("make_error", FETCH_ERRORS.values(), ids=FETCH_ERRORS)
    async def test_fetch_error_async_names_request_field(self, modality, make_error):
        connector = MediaConnector()

        with (
            patch.object(
                connector.connection, "async_get_bytes", side_effect=make_error()
            ),
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            await getattr(connector, f"fetch_{modality}_async")(
                "https://example.com/media"
            )

        assert exc_info.value.parameter == f"{modality}_url"


class TestErrorResponse:
    """Tests for error response creation."""

    def test_unprocessable_entity_returns_422(self):
        exc = VLLMUnprocessableEntityError(
            "Failed to fetch media from URL: Cannot connect",
            parameter="image_url",
            value="https://example.com/image.jpg",
        )

        response = create_error_response(exc)

        assert response.error.code == HTTPStatus.UNPROCESSABLE_ENTITY.value
        assert response.error.type == "UnprocessableEntityError"
        assert response.error.param == "image_url"

    def test_unprocessable_entity_message(self):
        exc = VLLMUnprocessableEntityError("Test error message")
        response = create_error_response(exc)

        assert response.error.message == "Test error message"
        assert response.error.code == 422
