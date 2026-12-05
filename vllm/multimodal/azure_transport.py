# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend transport for multimodal tensors in Azure Blob Storage."""

from collections.abc import Callable
from typing import Any, cast

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import vllm.envs as envs
from vllm.config.mm_tensor_refs import MMTensorRefsConfig
from vllm.exceptions import RetryableRequestError
from vllm.multimodal.tensor_transport import (
    MMTensorTransportError,
    ObjectStorageMMReader,
    ObjectStorageMMReference,
)
from vllm.utils.import_utils import PlaceholderModule

try:
    import azure.core.exceptions as azure_exceptions
    from azure.core.pipeline.transport import RequestsTransport
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient
except ImportError:
    azure_exceptions = PlaceholderModule("azure.core.exceptions")  # type: ignore[assignment]
    BlobServiceClient = PlaceholderModule("azure.storage.blob").placeholder_attr(
        "BlobServiceClient"
    )
    DefaultAzureCredential = PlaceholderModule("azure.identity").placeholder_attr(
        "DefaultAzureCredential"
    )
    RequestsTransport = PlaceholderModule(
        "azure.core.pipeline.transport"
    ).placeholder_attr("RequestsTransport")


class AzureBlobMMReference(ObjectStorageMMReference):
    """Reference to one processed multimodal tensor bundle in Azure Blob Storage."""


class _PooledHTTPAdapter(HTTPAdapter):
    """HTTPAdapter with a sized connection pool and Azure's 32 KiB read block."""

    def get_connection(  # unref: ignore[unused-method]
        self, url: str | bytes, proxies: Any = None
    ) -> Any:
        conn = cast(Any, super().get_connection(url, proxies))
        if not conn.conn_kw:
            conn.conn_kw = {}
        conn.conn_kw["blocksize"] = 32768
        return conn


def _create_transport(config: MMTensorRefsConfig) -> Any:
    """Build a pooled HTTP transport for the Azure SDK.

    azure-core 1.38 silently drops `connection_pool_maxsize`: its
    `ConnectionConfiguration` accepts and ignores unknown keywords, so the
    pool would stay at requests' default of ten connections. Size it through a
    mounted adapter instead, keeping the retry settings and read block that
    azure-core applies to its own session.
    """
    pool_size = max(10, config.max_concurrent_reads)
    retry = Retry(total=False, redirect=False, raise_on_status=False)
    adapter = _PooledHTTPAdapter(
        max_retries=retry,
        pool_connections=pool_size,
        pool_maxsize=pool_size,
    )
    session = requests.Session()
    for scheme in ("http://", "https://"):
        session.mount(scheme, adapter)
    return RequestsTransport(session=session)


def _create_blob_service_client(config: MMTensorRefsConfig) -> Any:
    """Create a BlobServiceClient from environment credentials.

    Priority matches runai-model-streamer-azure: connection string, then
    account name with SAS token, account key, or DefaultAzureCredential.
    """
    transport = _create_transport(config)
    if connection_string := envs.AZURE_STORAGE_CONNECTION_STRING:
        return BlobServiceClient.from_connection_string(
            connection_string, transport=transport
        )

    account_name = envs.AZURE_STORAGE_ACCOUNT_NAME
    if not account_name:
        raise ValueError(
            "Azure Blob credentials required: set AZURE_STORAGE_CONNECTION_STRING "
            "or AZURE_STORAGE_ACCOUNT_NAME"
        )

    suffix = envs.AZURE_STORAGE_ENDPOINT_SUFFIX
    credential: Any = (
        (envs.AZURE_STORAGE_SAS_TOKEN or "").lstrip("?")
        or envs.AZURE_STORAGE_ACCOUNT_KEY
        or DefaultAzureCredential()
    )
    return BlobServiceClient(
        account_url=f"https://{account_name}.{suffix}",
        credential=credential,
        transport=transport,
    )


class AzureBlobMMReader(ObjectStorageMMReader):
    """Load client-provided multimodal tensors from Azure Blob Storage."""

    _scheme = "az"
    _store_name = "Azure Blob"
    _uri_example = "az://container/blob"

    def __init__(
        self,
        config: MMTensorRefsConfig,
        blob_service_client: Any | None = None,
    ):
        assert config.azure_allowed_uri_prefix is not None
        super().__init__(config.azure_allowed_uri_prefix, config.max_object_bytes)
        self._blob_service_client = (
            _create_blob_service_client(config)
            if blob_service_client is None
            else blob_service_client
        )

    def _fetch_bytes(
        self,
        container: str,
        key: str,
        reference: ObjectStorageMMReference,
        unavailable: Callable[[str], MMTensorTransportError],
    ) -> bytes:
        stream = None
        try:
            blob_client = self._blob_service_client.get_blob_client(
                container=container, blob=key
            )
            # Bound the HTTP Range request to nbytes + 1 so the Azure SDK never
            # prefetches its 32 MiB default window for smaller payloads while
            # still detecting larger-than-declared blobs.
            stream = blob_client.download_blob(
                offset=0, length=reference.nbytes + 1, max_concurrency=1
            )
            if stream is None:
                raise unavailable("response has no stream")

            content_length = getattr(getattr(stream, "properties", None), "size", None)
            if content_length != reference.nbytes:
                raise unavailable(
                    f"object has {content_length} bytes, "
                    f"reference declares {reference.nbytes}"
                )
            buf = bytearray()
            for chunk in stream.chunks():
                buf.extend(chunk)
                if len(buf) > reference.nbytes:
                    raise unavailable(
                        f"read more than {reference.nbytes} bytes, "
                        f"reference declares {reference.nbytes}"
                    )
            payload = bytes(buf)
            del buf
            return payload
        except azure_exceptions.HttpResponseError as e:
            status = getattr(e, "status_code", None)
            if status is not None and status < 500 and status not in (408, 429):
                raise unavailable(f"HTTP {status}") from e
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e
        except (azure_exceptions.AzureError, OSError) as e:
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()
