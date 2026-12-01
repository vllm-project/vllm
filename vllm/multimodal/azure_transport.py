# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend transport for multimodal tensors in Azure Blob Storage."""

import os
from typing import Any
from urllib.parse import urlsplit

import torch

from vllm.config.mm_tensor_refs import MMTensorRefsConfig
from vllm.exceptions import RetryableRequestError
from vllm.logger import init_logger
from vllm.multimodal.tensor_transport import (
    MMTensorTransportError,
    ObjectStorageMMReference,
    decode_mm_tensor_bundle,
    verify_mm_tensor_digest,
)
from vllm.utils.import_utils import PlaceholderModule

try:
    import azure.core.exceptions as azure_exceptions
    from azure.core.pipeline.transport import RequestsTransport
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient
except ImportError:
    azure_exceptions = PlaceholderModule("azure.core.exceptions")  # type: ignore[assignment]
    azure_storage_blob = PlaceholderModule("azure.storage.blob")  # type: ignore[assignment]
    BlobServiceClient = azure_storage_blob.placeholder_attr("BlobServiceClient")
    azure_identity = PlaceholderModule("azure.identity")  # type: ignore[assignment]
    DefaultAzureCredential = azure_identity.placeholder_attr("DefaultAzureCredential")
    azure_transport = PlaceholderModule("azure.core.pipeline.transport")  # type: ignore[assignment]
    RequestsTransport = azure_transport.placeholder_attr("RequestsTransport")

logger = init_logger(__name__)


class AzureBlobMMReference(ObjectStorageMMReference):
    """Reference to one processed multimodal tensor bundle in Azure Blob Storage."""


def _parse_azure_uri(uri: str, *, allow_empty_key: bool = False) -> tuple[str, str]:
    parsed = urlsplit(uri)
    blob_name = parsed.path.removeprefix("/")
    if (
        parsed.scheme.lower() != "az"
        or not parsed.netloc
        or (not blob_name and not allow_empty_key)
        or parsed.query
        or parsed.fragment
        or any(part in (".", "..") for part in blob_name.split("/"))
    ):
        raise ValueError(
            f"Invalid Azure Blob URI {uri!r}; expected az://container/blob"
        )
    return parsed.netloc, blob_name


def _create_blob_service_client(config: MMTensorRefsConfig) -> Any:
    """Create a BlobServiceClient from environment credentials.

    Priority matches runai-model-streamer-azure:
    1. AZURE_STORAGE_CONNECTION_STRING
    2. AZURE_STORAGE_ACCOUNT_NAME + AZURE_STORAGE_SAS_TOKEN
    3. AZURE_STORAGE_ACCOUNT_NAME + AZURE_STORAGE_ACCOUNT_KEY
    4. AZURE_STORAGE_ACCOUNT_NAME + DefaultAzureCredential
    """
    transport = RequestsTransport(
        connection_pool_maxsize=max(10, config.max_concurrent_reads)
    )
    connection_string = os.environ.get("AZURE_STORAGE_CONNECTION_STRING")
    if connection_string:
        return BlobServiceClient.from_connection_string(
            connection_string, transport=transport
        )

    account_name = os.environ.get("AZURE_STORAGE_ACCOUNT_NAME")
    if not account_name:
        raise ValueError(
            "Azure Blob credentials required: set AZURE_STORAGE_CONNECTION_STRING "
            "or AZURE_STORAGE_ACCOUNT_NAME"
        )

    endpoint_suffix = os.environ.get(
        "AZURE_STORAGE_ENDPOINT_SUFFIX", "blob.core.windows.net"
    )
    account_url = f"https://{account_name}.{endpoint_suffix}"

    sas_token = os.environ.get("AZURE_STORAGE_SAS_TOKEN")
    if sas_token:
        return BlobServiceClient(
            account_url=account_url,
            credential=sas_token.lstrip("?"),
            transport=transport,
        )

    account_key = os.environ.get("AZURE_STORAGE_ACCOUNT_KEY")
    if account_key:
        return BlobServiceClient(
            account_url=account_url,
            credential=account_key,
            transport=transport,
        )

    return BlobServiceClient(
        account_url=account_url,
        credential=DefaultAzureCredential(),
        transport=transport,
    )


class AzureBlobMMReader:
    """Load client-provided multimodal tensors from Azure Blob Storage.

    Account and credentials come from the server environment:
    `AZURE_STORAGE_CONNECTION_STRING`, or `AZURE_STORAGE_ACCOUNT_NAME` with
    `AZURE_STORAGE_SAS_TOKEN`, `AZURE_STORAGE_ACCOUNT_KEY`, or
    `DefaultAzureCredential`. Every caller of the endpoint can reference every
    blob the server can read under `config.azure_allowed_uri_prefix`.
    """

    def __init__(
        self,
        config: MMTensorRefsConfig,
        blob_service_client: Any | None = None,
    ):
        container, prefix = _parse_azure_uri(
            config.azure_allowed_uri_prefix, allow_empty_key=True
        )
        self._allowed_container, self._allowed_prefix = container, prefix.rstrip("/")
        self._max_object_bytes = config.max_object_bytes
        if blob_service_client is None:
            blob_service_client = _create_blob_service_client(config)
        self._blob_service_client = blob_service_client

    def validate(self, reference: ObjectStorageMMReference) -> tuple[str, str]:
        """Validate a reference and return its server-approved container and blob."""
        container, blob_name = _parse_azure_uri(reference.uri)
        if container != self._allowed_container or (
            self._allowed_prefix
            and not blob_name.startswith(f"{self._allowed_prefix}/")
        ):
            raise ValueError("Azure Blob URI must be under the configured prefix")
        if reference.nbytes > self._max_object_bytes:
            raise ValueError(
                f"Multimodal tensor object declares {reference.nbytes} bytes, "
                f"exceeding the configured limit of {self._max_object_bytes} bytes"
            )
        return container, blob_name

    def read(self, reference: ObjectStorageMMReference) -> dict[str, torch.Tensor]:
        """Fetch, bound, verify, and decode one referenced tensor bundle.

        A missing, inaccessible or mismatched blob raises the same error, so
        a caller can't learn about blobs it doesn't already know.

        Raises:
            ValueError: If the reference is not allowed.
            MMTensorTransportError: If the blob can't be loaded or decoded.
            RetryableRequestError: If the store failed or was unreachable.

        """
        container, blob_name = self.validate(reference)

        def unavailable(detail: str) -> MMTensorTransportError:
            logger.info("Could not load %r: %s", reference.uri, detail)
            return MMTensorTransportError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            )

        try:
            blob_client = self._blob_service_client.get_blob_client(
                container=container, blob=blob_name
            )
            # Bound the HTTP Range request to nbytes + 1 bytes so the Azure SDK
            # never prefetches its 32 MiB default single-GET window for smaller
            # declared objects, while still detecting larger-than-declared blobs.
            stream = blob_client.download_blob(
                offset=0,
                length=reference.nbytes + 1,
                max_concurrency=1,
            )
        except azure_exceptions.HttpResponseError as e:
            status = getattr(e, "status_code", None)
            if status is not None and status < 500 and status not in (408, 429):
                raise unavailable(f"HTTP {status}") from e
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e
        except azure_exceptions.AzureError as e:
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e

        if stream is None:
            raise unavailable("response has no stream")

        try:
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
        except (azure_exceptions.AzureError, OSError) as e:
            raise RetryableRequestError(
                f"Could not read multimodal tensor object {reference.uri!r}"
            ) from e
        finally:
            close_fn = getattr(stream, "close", None)
            if callable(close_fn):
                close_fn()
            del stream

        if len(payload) != reference.nbytes:
            raise unavailable(
                f"read {len(payload)} bytes, reference declares {reference.nbytes}"
            )
        if not verify_mm_tensor_digest(payload, reference.digest):
            raise unavailable("SHA-256 digest mismatch")
        return decode_mm_tensor_bundle(payload, location=repr(reference.uri))
