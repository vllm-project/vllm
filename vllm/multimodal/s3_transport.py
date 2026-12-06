# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frontend transport for multimodal tensors in S3-compatible object stores."""

import contextlib
from collections.abc import Callable
from typing import Any

import vllm.envs as envs
from vllm.config.mm_tensor_refs import MMTensorRefsConfig
from vllm.exceptions import RetryableRequestError
from vllm.logger import init_logger
from vllm.multimodal.tensor_transport import (
    MMTensorTransportError,
    ObjectStorageMMReader,
    ObjectStorageMMReference,
)
from vllm.utils.import_utils import PlaceholderModule

logger = init_logger(__name__)

try:
    import boto3
    import botocore.config
    import botocore.exceptions
except Exception as exc:
    if not isinstance(exc, ImportError):
        logger.warning("boto3 failed to import", exc_info=True)
    boto3 = PlaceholderModule("boto3")  # type: ignore[assignment]
    botocore = PlaceholderModule("botocore")  # type: ignore[assignment]


class S3MMReference(ObjectStorageMMReference):
    """Reference to one processed multimodal tensor bundle in S3."""


class S3MMReader(ObjectStorageMMReader):
    """Load client-provided multimodal tensors from an S3-compatible store.

    Endpoint and credentials come from the server environment: `S3_ENDPOINT_URL`
    if set, otherwise the standard boto3 configuration. Every caller of the
    endpoint can reference every object the server can read under
    `config.s3_allowed_uri_prefix`.
    """

    _scheme = "s3"
    _store_name = "S3"
    _uri_example = "s3://bucket/key"

    def __init__(self, config: MMTensorRefsConfig, s3_client: Any | None = None):
        assert config.s3_allowed_uri_prefix is not None
        super().__init__(config.s3_allowed_uri_prefix, config.max_object_bytes)
        if s3_client is None:
            s3_client = boto3.session.Session().client(
                "s3",
                endpoint_url=envs.S3_ENDPOINT_URL,
                config=botocore.config.Config(
                    max_pool_connections=max(10, config.max_concurrent_reads)
                ),
            )
        self._s3_client = s3_client

    def _fetch_bytes(
        self,
        container: str,
        key: str,
        reference: ObjectStorageMMReference,
        unavailable: Callable[[str], MMTensorTransportError],
    ) -> bytes:
        try:
            response = self._s3_client.get_object(Bucket=container, Key=key)
        except botocore.exceptions.ClientError as e:
            status = e.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status is not None and status < 500 and status not in (408, 429):
                raise unavailable(f"HTTP {status}") from e
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e
        except botocore.exceptions.BotoCoreError as e:
            raise RetryableRequestError(
                f"Could not load multimodal tensor object {reference.uri!r}"
            ) from e

        body = response.get("Body")
        if body is None:
            raise unavailable("response has no body")

        try:
            with contextlib.closing(body):
                content_length = response.get("ContentLength")
                if content_length != reference.nbytes:
                    raise unavailable(
                        f"object has {content_length} bytes, "
                        f"reference declares {reference.nbytes}"
                    )
                return body.read(reference.nbytes + 1)
        except (botocore.exceptions.BotoCoreError, OSError) as e:
            raise RetryableRequestError(
                f"Could not read multimodal tensor object {reference.uri!r}"
            ) from e
