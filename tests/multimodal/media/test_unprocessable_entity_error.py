# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for VLLMUnprocessableEntityError and media fetch error handling.

Verifies that unprocessable image URLs (404, 403, DNS failures, etc.) return
HTTP 422 instead of 500.
"""

import errno
import socket
from http import HTTPStatus
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest
import requests
import urllib3

import vllm.envs as envs
from vllm.connections import (
    HTTPConnection,
    MediaDownloadSizeExceededError,
    MediaRequestDownloadSizeExceededError,
)
from vllm.entrypoints.serve import create_error_response
from vllm.exceptions import VLLMClientError, VLLMUnprocessableEntityError
from vllm.multimodal.media import MediaConnector

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _dns_gaierror(*, temporary: bool = False) -> socket.gaierror:
    """Build the resolver error `socket.getaddrinfo` raises for a bad host."""
    if temporary:
        return socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
    return socket.gaierror(socket.EAI_NONAME, "Name or service not known")


def _aiohttp_dns_error(*, temporary: bool = False) -> aiohttp.ClientConnectorDNSError:
    """Build the error `aiohttp` raises when the host cannot be resolved."""
    return aiohttp.ClientConnectorDNSError(
        connection_key=MagicMock(),
        os_error=_dns_gaierror(temporary=temporary),
    )


def _requests_dns_error(
    *, temporary: bool = False
) -> requests.exceptions.ConnectionError:
    """Build the chain that `requests` raises for a host that does not resolve."""
    dns_error = _dns_gaierror(temporary=temporary)
    name_resolution_error = urllib3.exceptions.NameResolutionError(
        host="nonexistent.example",
        conn=MagicMock(),
        reason=dns_error,
    )
    name_resolution_error.__cause__ = dns_error
    retry_error = urllib3.exceptions.MaxRetryError(
        pool=MagicMock(),
        url="/image.jpg",
        reason=name_resolution_error,
    )
    retry_error.__cause__ = name_resolution_error
    exc = requests.exceptions.ConnectionError(retry_error)
    # `requests` raises inside the `except` block, so the `urllib3` wrapper is
    # reachable through `__context__` as well as through the arguments.
    exc.__context__ = retry_error
    return exc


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
    async def test_fetch_image_async_404(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=404,
                message="Not Found",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async("https://example.com/missing.jpg")

            assert exc_info.value.parameter == "image_url"

    @pytest.mark.asyncio
    async def test_fetch_image_async_dns_error(self):
        """DNS errors are reported as 422 after a single attempt."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = _aiohttp_dns_error()

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async(
                    "https://nonexistent.example/image.jpg"
                )

            assert exc_info.value.parameter == "image_url"
            assert "Could not connect to host" in str(exc_info.value)
            assert isinstance(exc_info.value.__cause__, aiohttp.ClientConnectorDNSError)
            mock_get.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fetch_image_async_500_after_retries(self):
        """5xx from the media host, after retries, is reported as 422."""
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=503,
                message="Service Unavailable",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                await connector.fetch_image_async("https://example.com/image.jpg")

            assert "HTTP 503 error" in str(exc_info.value)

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

    @pytest.mark.asyncio
    async def test_fetch_image_async_429_preserved(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "async_get_bytes", new_callable=AsyncMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=429,
                message="Too Many Requests",
            )

            with pytest.raises(aiohttp.ClientResponseError) as exc_info:
                await connector.fetch_image_async("https://example.com/image.jpg")

            assert exc_info.value.status == 429

    def test_fetch_image_404(self):
        connector = MediaConnector()

        with patch.object(
            connector.connection, "get_bytes", new_callable=MagicMock
        ) as mock_get:
            mock_get.side_effect = aiohttp.ClientResponseError(
                request_info=MagicMock(),
                history=(),
                status=404,
                message="Not Found",
            )

            with pytest.raises(VLLMUnprocessableEntityError) as exc_info:
                connector.fetch_image("https://example.com/missing.jpg")

            assert exc_info.value.parameter == "image_url"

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

    def test_fetch_image_dns_error_not_retried(self, monkeypatch):
        """An unresolvable host fails on the first attempt and is wrapped as 422."""
        monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
        sleep = MagicMock()
        monkeypatch.setattr("vllm.connections.time.sleep", sleep)
        connector = MediaConnector(connection=HTTPConnection())

        dns_error = _requests_dns_error()
        with (
            patch.object(
                connector.connection, "get_response", side_effect=dns_error
            ) as mock_get,
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            connector.fetch_image("https://nonexistent.example/image.jpg")

        assert mock_get.call_count == 1
        sleep.assert_not_called()
        assert "Could not connect to host" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_fetch_image_async_dns_error_not_retried(self, monkeypatch):
        """An unresolvable host fails on the first async attempt and is 422."""
        monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
        sleep = AsyncMock()
        monkeypatch.setattr("vllm.connections.asyncio.sleep", sleep)
        connector = MediaConnector(connection=HTTPConnection())

        dns_error = _aiohttp_dns_error()
        with (
            patch.object(
                connector.connection,
                "get_async_response",
                new=AsyncMock(side_effect=dns_error),
            ) as mock_get,
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            await connector.fetch_image_async("https://nonexistent.example/image.jpg")

        assert mock_get.await_count == 1
        sleep.assert_not_awaited()
        assert "Could not connect to host" in str(exc_info.value)

    def test_fetch_image_temporary_dns_error_retried_then_422(self, monkeypatch):
        """A temporary resolver failure keeps retrying and is still a 422."""
        monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
        sleep = MagicMock()
        monkeypatch.setattr("vllm.connections.time.sleep", sleep)
        connector = MediaConnector(connection=HTTPConnection())

        with (
            patch.object(
                connector.connection,
                "get_response",
                side_effect=_requests_dns_error(temporary=True),
            ) as mock_get,
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            connector.fetch_image("https://nonexistent.example/image.jpg")

        assert mock_get.call_count == 3
        assert sleep.call_count == 2
        assert "Could not connect to host" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_fetch_image_async_temporary_dns_error_retried_then_422(
        self, monkeypatch
    ):
        """A temporary resolver failure keeps retrying on the async path too."""
        monkeypatch.setattr(envs, "VLLM_MEDIA_FETCH_MAX_RETRIES", 3)
        sleep = AsyncMock()
        monkeypatch.setattr("vllm.connections.asyncio.sleep", sleep)
        connector = MediaConnector(connection=HTTPConnection())

        with (
            patch.object(
                connector.connection,
                "get_async_response",
                new=AsyncMock(side_effect=_aiohttp_dns_error(temporary=True)),
            ) as mock_get,
            pytest.raises(VLLMUnprocessableEntityError) as exc_info,
        ):
            await connector.fetch_image_async("https://nonexistent.example/image.jpg")

        assert mock_get.await_count == 3
        assert sleep.await_count == 2
        assert "Could not connect to host" in str(exc_info.value)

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
