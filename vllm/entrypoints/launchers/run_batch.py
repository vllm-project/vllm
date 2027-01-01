# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import contextlib
import os
import shutil
import stat
import sys
import tempfile
from argparse import Namespace
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    Awaitable,
    Callable,
)
from http import HTTPStatus
from io import BytesIO, StringIO
from pathlib import Path
from typing import IO, Any, NoReturn, TypeAlias, TypedDict
from urllib.parse import urlparse

import aiohttp
import meteorjson
import pybase64 as base64
import pydantic
import torch
from fastapi import UploadFile
from prometheus_client import start_http_server
from pydantic import Field, PrivateAttr, TypeAdapter, field_validator, model_validator
from pydantic_core.core_schema import ValidationInfo
from starlette.datastructures import State
from starlette.responses import Response, StreamingResponse
from tqdm import tqdm
from urllib3.util import parse_url

import vllm.envs as envs
from vllm.config import config
from vllm.connections import HTTPResponseSizeExceededError, global_http_connection
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.common.cli_args import BaseFrontendArgs
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponse,
)
from vllm.entrypoints.pooling.embed.protocol import (
    EmbeddingRequest,
    EmbeddingResponse,
)
from vllm.entrypoints.pooling.scoring.protocol import (
    RerankRequest,
    RerankResponse,
    ScoreRequest,
    ScoreResponse,
)
from vllm.entrypoints.serve import create_error_response
from vllm.entrypoints.serve.engine.protocol import (
    ErrorInfo,
    ErrorResponse,
    OpenAIBaseModel,
)
from vllm.entrypoints.speech_to_text.transcription.protocol import (
    TranscriptionRequest,
    TranscriptionResponseVariant,
)
from vllm.entrypoints.speech_to_text.translation.protocol import (
    TranslationRequest,
    TranslationResponse,
    TranslationResponseVerbose,
)
from vllm.exceptions import VLLMValidationError
from vllm.logger import configure_logging_from_args, init_logger
from vllm.reasoning import ReasoningParserManager
from vllm.utils import random_uuid
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.mem_constants import MiB_bytes
from vllm.version import __version__ as VLLM_VERSION

from .api_server.entry import init_app_state

logger = init_logger(__name__)


def _get_audio_download_limit_bytes() -> int:
    return int(envs.VLLM_MAX_AUDIO_CLIP_FILESIZE_MB * MiB_bytes)


def _raise_audio_filesize_limit(size_bytes: int) -> NoReturn:
    raise VLLMValidationError(
        "Maximum file size exceeded",
        parameter="audio_filesize_mb",
        value=size_bytes / MiB_bytes,
    )


class BatchTranscriptionRequest(TranscriptionRequest):
    """Batch transcription request that uses file_url instead of file.

    This class extends TranscriptionRequest but replaces the file field
    with file_url to support batch processing from audio files written in JSON format.
    """

    file_url: str = Field(
        ...,
        description=(
            "Either a URL of the audio or a data URL with base64 encoded audio data. "
        ),
    )

    # Override file to be optional and unused for batch processing
    file: UploadFile | None = Field(default=None, exclude=True)  # type: ignore[assignment]

    @model_validator(mode="before")
    @classmethod
    def validate_no_file(cls, data: Any):
        """Ensure file field is not provided in batch requests."""
        if isinstance(data, dict) and "file" in data:
            raise VLLMValidationError(
                "The 'file' field is not supported in batch requests. "
                "Use 'file_url' instead.",
                parameter="file",
            )
        return data


class BatchTranslationRequest(TranslationRequest):
    """Batch translation request that uses file_url instead of file.

    This class extends TranslationRequest but replaces the file field
    with file_url to support batch processing from audio files written in JSON format.
    """

    file_url: str = Field(
        ...,
        description=(
            "Either a URL of the audio or a data URL with base64 encoded audio data. "
        ),
    )

    # Override file to be optional and unused for batch processing
    file: UploadFile | None = Field(default=None, exclude=True)  # type: ignore[assignment]

    @model_validator(mode="before")
    @classmethod
    def validate_no_file(cls, data: Any):
        """Ensure file field is not provided in batch requests."""
        if isinstance(data, dict) and "file" in data:
            raise VLLMValidationError(
                "The 'file' field is not supported in batch requests. "
                "Use 'file_url' instead.",
                parameter="file",
            )
        return data


BatchRequestInputBody: TypeAlias = (
    ChatCompletionRequest
    | EmbeddingRequest
    | ScoreRequest
    | RerankRequest
    | BatchTranscriptionRequest
    | BatchTranslationRequest
)

# Build once: constructing a TypeAdapter rebuilds its core schema (~0.5 ms).
_EMBEDDING_REQUEST_ADAPTER: TypeAdapter[EmbeddingRequest] = TypeAdapter(
    EmbeddingRequest
)
_SCORE_REQUEST_ADAPTER: TypeAdapter[ScoreRequest] = TypeAdapter(ScoreRequest)
_BATCH_REQUEST_INPUT_BODY_ADAPTER: TypeAdapter[BatchRequestInputBody] = TypeAdapter(
    BatchRequestInputBody
)


class BatchRequestInput(OpenAIBaseModel):
    """The per-line object of the batch input file.

    `url` selects the request type that `body` is parsed as.
    """

    # A developer-provided per-request id that will be used to match outputs to
    # inputs. Must be unique for each request in a batch.
    custom_id: str

    # The HTTP method to be used for the request. Currently only POST is
    # supported.
    method: str

    # The OpenAI API relative URL to be used for the request, such as
    # /v1/chat/completions or /v1/completions.
    url: str

    # The parameters of the request. CompletionRequest is kept out of
    # BatchRequestInputBody, which an unknown URL is parsed against: its
    # validator raises VLLMValidationError, which pydantic does not catch.
    body: BatchRequestInputBody | CompletionRequest

    @field_validator("body", mode="plain")
    @classmethod
    def check_type_for_url(cls, value: Any, info: ValidationInfo):
        # Use url to disambiguate models
        url: str = info.data["url"]
        if url == "/v1/chat/completions":
            return ChatCompletionRequest.model_validate(value)
        if url == "/v1/completions":
            return CompletionRequest.model_validate(value)
        if url == "/v1/embeddings":
            return _EMBEDDING_REQUEST_ADAPTER.validate_python(value)
        if url.endswith("/score"):
            return _SCORE_REQUEST_ADAPTER.validate_python(value)
        if url.endswith("/rerank"):
            return RerankRequest.model_validate(value)
        if url == "/v1/audio/transcriptions":
            return BatchTranscriptionRequest.model_validate(value)
        if url == "/v1/audio/translations":
            return BatchTranslationRequest.model_validate(value)
        return _BATCH_REQUEST_INPUT_BODY_ADAPTER.validate_python(value)


AllResponse: TypeAlias = (
    ChatCompletionResponse
    | CompletionResponse
    | EmbeddingResponse
    | ScoreResponse
    | RerankResponse
    | TranscriptionResponseVariant
    | TranslationResponse
    | TranslationResponseVerbose
)


class BatchResponseData(OpenAIBaseModel):
    # HTTP status code of the response.
    status_code: int = 200

    # An unique identifier for the API request.
    request_id: str

    # The body of the response.
    body: AllResponse | None = None


class BatchRequestOutput(OpenAIBaseModel):
    """The per-line object of the batch output and error files"""

    id: str

    # A developer-provided per-request id that will be used to match outputs to
    # inputs.
    custom_id: str

    response: BatchResponseData | None

    # For requests that failed with a non-HTTP error, this will contain more
    # information on the cause of the failure.
    error: Any | None

    # The handler's JSON body, written as is in place of response.body.
    _raw_body: bytes | None = PrivateAttr(default=None)

    def to_json_line(self) -> str:
        if self._raw_body is None:
            return self.model_dump_json()
        line = self.model_dump(mode="json")
        line["response"]["body"] = meteorjson.Fragment(self._raw_body)
        return meteorjson.dumps(line).decode()


@config
class BatchFrontendArgs(BaseFrontendArgs):
    """Arguments for the batch runner frontend."""

    input_file: str | None = None
    """The path or url to a single input file. Currently supports local file
    paths, or the http protocol (http or https). If a URL is specified,
    the file should be available via HTTP GET."""
    output_file: str | None = None
    """The path or url to a single output file. Currently supports
    local file paths, or web (http or https) urls. If a URL is specified,
    the file should be available via HTTP PUT."""
    resume: bool = False
    """Resume a batch using an existing local output file. Skip custom_ids with
    successful (HTTP 200) responses and append new attempts for other requests.
    An incomplete final JSON line is discarded. Reuse the same input and model
    configuration; custom_ids in the input must be unique. Disabled by default."""
    output_tmp_dir: str | None = None
    """Directory for staging a URL input, a piped input, or the output before
    it is uploaded to a URL. When unset, piped input and output are held in
    memory and URL input is downloaded to the system temporary directory."""
    max_inflight: int | None = None
    """Maximum number of requests queued at the engine at once. Responses are
    written in input order, so up to 16 times this many finished responses may
    be held behind a slow request. Defaults to twice max_num_seqs across all
    data-parallel engines, at least 1024. --max-num-queued-reqs and
    --max-num-queued-tokens are ignored."""
    enable_metrics: bool = False
    """Enable Prometheus metrics"""
    host: str | None = None
    """Host name for the Prometheus metrics server
    (only needed if enable-metrics is set)."""
    port: int = 8000
    """Port number for the Prometheus metrics server
    (only needed if enable-metrics is set)."""
    url: str = "0.0.0.0"
    """[DEPRECATED] Host name for the Prometheus metrics server
    (only needed if enable-metrics is set). Use --host instead."""

    @classmethod
    def _customize_cli_kwargs(
        cls,
        frontend_kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        frontend_kwargs = super()._customize_cli_kwargs(frontend_kwargs)

        frontend_kwargs["input_file"]["flags"] = ["-i"]
        frontend_kwargs["input_file"]["required"] = True
        frontend_kwargs["output_file"]["flags"] = ["-o"]
        frontend_kwargs["output_file"]["required"] = True

        frontend_kwargs["enable_metrics"]["action"] = "store_true"

        frontend_kwargs["url"]["deprecated"] = True
        return frontend_kwargs


def make_arg_parser(parser: FlexibleArgumentParser):
    parser = BatchFrontendArgs.add_cli_args(parser)
    parser = AsyncEngineArgs.add_cli_args(parser)
    return parser


def parse_args():
    parser = FlexibleArgumentParser(description="vLLM OpenAI-Compatible batch runner.")
    args = make_arg_parser(parser).parse_args()
    configure_logging_from_args(args)

    # Backward compatibility: If --url is set, use it for host
    url_explicit = any(arg == "--url" or arg.startswith("--url=") for arg in sys.argv)
    host_explicit = any(
        arg == "--host" or arg.startswith("--host=") for arg in sys.argv
    )
    if url_explicit and hasattr(args, "url") and not host_explicit:
        args.host = args.url
        logger.warning_once(
            "Using --url for metrics is deprecated. Please use --host instead."
        )

    return args


# explicitly use pure text format, with a newline at the end
# this makes it impossible to see the animation in the progress bar
# but will avoid messing up with ray or multiprocessing, which wraps
# each line of output with some prefix.
_BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"  # noqa: E501

_STAGING_CHUNK_SIZE = 1 << 20
# aiohttp's default total timeout. The download retries on timeout, with a
# longer timeout on each attempt.
_INPUT_DOWNLOAD_TIMEOUT_S = 300

# Responses are written in input order, so a slow request holds back those
# behind it. Letting up to this many times --max-inflight requests finish ahead
# of the oldest unwritten one keeps the engine busy behind long requests.
_REORDER_WINDOW_FACTOR = 16


class BatchProgressTracker:
    def __init__(self):
        self._pbar: tqdm | None = None

    def completed(self):
        if self._pbar:
            self._pbar.update()

    def pbar(self, total: int) -> tqdm:
        enable_tqdm = (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )
        self._pbar = tqdm(
            total=total,
            unit="req",
            desc="Running batch",
            mininterval=5,
            disable=not enable_tqdm,
            bar_format=_BAR_FORMAT,
        )
        return self._pbar


def is_url(path_or_url: str) -> bool:
    return urlparse(path_or_url).scheme in ("http", "https")


def staging_file(tmp_dir: str | None, prefix: str) -> IO[str]:
    """In-memory buffer, or a temporary file when a directory is given."""
    if tmp_dir is None:
        return StringIO()
    return tempfile.NamedTemporaryFile(
        mode="w+",
        encoding="utf-8",
        newline="\n",
        dir=tmp_dir,
        prefix=prefix,
        suffix=".jsonl",
    )


@contextlib.asynccontextmanager
async def open_batch_input(
    path_or_url: str, tmp_dir: str | None
) -> AsyncGenerator[IO[str]]:
    """Yield the batch as a seekable text file, so it can be read twice.

    A non-seekable source is staged via `staging_file`. A URL is downloaded to
    a file, since the in-memory fetch is capped at the media download limit.
    """
    with contextlib.ExitStack() as stack:
        if is_url(path_or_url):
            download_dir = stack.enter_context(
                tempfile.TemporaryDirectory(dir=tmp_dir, prefix="tmp_batch_input_")
            )
            download_path = Path(download_dir, "input.jsonl")
            logger.info("Downloading %s to %s", path_or_url, download_path)
            await global_http_connection.async_download_file(
                path_or_url,
                download_path,
                timeout=_INPUT_DOWNLOAD_TIMEOUT_S,
                chunk_size=_STAGING_CHUNK_SIZE,
            )
            yield stack.enter_context(
                download_path.open(encoding="utf-8", newline="\n")
            )
            return

        # JSON allows a bare "\r" as whitespace, so split lines on "\n" only.
        source = stack.enter_context(open(path_or_url, encoding="utf-8", newline="\n"))
        if source.seekable():
            yield source
            return

        logger.info("Staging %s so it can be read twice", path_or_url)
        staged = stack.enter_context(staging_file(tmp_dir, "tmp_batch_input_"))
        shutil.copyfileobj(source, staged, _STAGING_CHUNK_SIZE)
        staged.seek(0)
        yield staged


def validate_batch(input_file: IO[str], completed_ids: set[str] | None = None) -> int:
    """Validate the input and count requests that still need to run."""
    num_requests = 0
    seen_ids: set[str] = set()
    for line_number, request_json in enumerate(input_file, start=1):
        if not request_json.strip():
            continue
        try:
            request = BatchRequestInput.model_validate_json(request_json)
        except (pydantic.ValidationError, VLLMValidationError) as e:
            raise ValueError(f"Invalid request on line {line_number}: {e}") from e
        if completed_ids is not None:
            if request.custom_id in seen_ids:
                raise ValueError(
                    f"Duplicate custom_id {request.custom_id!r} on line {line_number}."
                )
            seen_ids.add(request.custom_id)
        if not completed_ids or request.custom_id not in completed_ids:
            num_requests += 1
    if completed_ids and not completed_ids.issubset(seen_ids):
        raise ValueError(
            "The output contains successful custom_ids absent from the input."
        )
    return num_requests


def read_completed_batch_requests(path: str) -> tuple[set[str], int]:
    """Read successful IDs and the byte offset of the last complete output line."""
    completed_ids: set[str] = set()
    valid_end = 0
    if not os.path.exists(path):
        return completed_ids, valid_end
    with open(path, "rb") as output_file:
        line_number = 0
        while line := output_file.readline():
            line_number += 1
            if line.strip():
                try:
                    data = meteorjson.loads(line)
                except meteorjson.JSONDecodeError as exc:
                    if not line.endswith(b"\n"):
                        logger.warning(
                            "Discarding incomplete final output line %d when resuming.",
                            line_number,
                        )
                        break
                    raise ValueError(
                        f"Invalid JSON in output on line {line_number}."
                    ) from exc
                if isinstance(data, dict) and isinstance(data.get("response"), dict):
                    # to_json_line can embed raw JSON that AllResponse cannot
                    # round-trip, e.g. a null entry in a float embedding.
                    data["response"].pop("body", None)
                    if "status_code" not in data["response"]:
                        raise ValueError(
                            f"Missing status_code in output on line {line_number}."
                        )
                try:
                    output = BatchRequestOutput.model_validate(data, strict=True)
                except pydantic.ValidationError as exc:
                    raise ValueError(
                        f"Invalid batch output on line {line_number}: {exc}"
                    ) from exc
                if (
                    output.error is None
                    and output.response is not None
                    and output.response.status_code == HTTPStatus.OK
                ):
                    completed_ids.add(output.custom_id)
            valid_end = output_file.tell()
    return completed_ids, valid_end


async def upload_data(
    output_url: str, data_or_file: str | bytes, from_file: bool
) -> None:
    """Upload a local file to a URL.
    output_url: The URL to upload the file to.
    data_or_file: Either the data to upload or the path to the file to upload.
    from_file: If True, data_or_file is the path to the file to upload.
    """
    # Timeout is a common issue when uploading large files.
    # We retry max_retries times before giving up.
    max_retries = 5
    # Number of seconds to wait before retrying.
    delay = 5

    for attempt in range(1, max_retries + 1):
        try:
            # We increase the timeout to 1000 seconds to allow
            # for large files (default is 300).
            async with aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=1000)
            ) as session:
                if from_file:
                    with open(data_or_file, "rb") as file:
                        async with session.put(output_url, data=file) as response:
                            if not 200 <= response.status < 300:
                                error_text = await response.text()
                                raise Exception(
                                    f"Failed to upload file.\n"
                                    f"Status: {response.status}\n"
                                    f"Response: {error_text}"
                                )
                else:
                    async with session.put(output_url, data=data_or_file) as response:
                        if not 200 <= response.status < 300:
                            error_text = await response.text()
                            raise Exception(
                                f"Failed to upload data.\n"
                                f"Status: {response.status}\n"
                                f"Response: {error_text}"
                            )
            # Upload succeeded; do not retry.
            return
        except Exception as e:
            if attempt < max_retries:
                logger.error(
                    "Failed to upload data (attempt %d). Error message: %s.\nRetrying in %d seconds...",  # noqa: E501
                    attempt,
                    e,
                    delay,
                )
                await asyncio.sleep(delay)
            else:
                raise Exception(
                    f"Failed to upload data (attempt {attempt}). Error message: {str(e)}."  # noqa: E501
                ) from e


@contextlib.asynccontextmanager
async def batch_output_writer(
    path_or_url: str, output_tmp_dir: str | None, resume_offset: int | None = None
) -> AsyncGenerator[IO[str]]:
    """Write new responses in input order, appending when resuming.

    A local file holds the responses for a prefix of the input if the run
    fails. A URL destination is staged and uploaded only once the batch
    completes.
    """
    if not is_url(path_or_url):
        logger.info("Writing outputs to local file %s", path_or_url)
        mode = "w" if resume_offset is None else "a+"
        with open(path_or_url, mode, encoding="utf-8", newline="\n") as f:
            if resume_offset is not None:
                f.truncate(resume_offset)
                if resume_offset:
                    f.seek(resume_offset - 1)
                    if f.read(1) != "\n":
                        f.write("\n")
            yield f
        return

    with staging_file(output_tmp_dir, "tmp_batch_output_") as f:
        yield f
        f.flush()
        logger.info("Uploading outputs to %s", path_or_url)
        if isinstance(f, StringIO):
            data = f.getvalue().strip().encode("utf-8")
            await upload_data(path_or_url, data, from_file=False)
        else:
            await upload_data(path_or_url, f.name, from_file=True)


async def download_bytes_from_url(
    url: str,
    allowed_media_domains: list[str] | None = None,
) -> bytes:
    """Download data from a URL or decode from a data URL.

    Args:
        url: Either an HTTP/HTTPS URL or a data URL (data:...;base64,...)
        allowed_media_domains: If set, only HTTP/HTTPS URLs whose hostname
            is in this list are permitted. data: URLs are not subject to
            this restriction.

    Returns:
        Data as bytes

    """
    parsed = urlparse(url)

    # Handle data URLs (base64 encoded) - not subject to domain restrictions
    if parsed.scheme == "data":
        # Format: data:...;base64,<base64_data>
        if "," in url:
            header, data = url.split(",", 1)
            if "base64" in header:
                decoded_size_bytes = len(data.rstrip("=")) * 3 // 4
                if decoded_size_bytes > _get_audio_download_limit_bytes():
                    _raise_audio_filesize_limit(decoded_size_bytes)
                return base64.b64decode(data)
            else:
                raise VLLMValidationError(
                    f"Unsupported data URL encoding: {header}",
                    parameter="url",
                )
        else:
            raise VLLMValidationError(
                f"Invalid data URL format: {url}",
                parameter="url",
            )

    # Handle HTTP/HTTPS URLs
    elif parsed.scheme in ("http", "https"):
        if allowed_media_domains is not None:
            url_spec = parse_url(url)
            allowed_hosts = {domain.strip().lower() for domain in allowed_media_domains}
            if url_spec.hostname not in allowed_hosts:
                raise VLLMValidationError(
                    f"The URL must be from one of the allowed domains: "
                    f"{allowed_media_domains}. Input URL domain: "
                    f"{url_spec.hostname}",
                    parameter="url",
                    value=url_spec.hostname,
                )
            # Use the normalized URL to prevent parsing discrepancies
            # between urllib3 and aiohttp (e.g. backslash-@ attacks).
            url = url_spec.url

        try:
            return await global_http_connection.async_get_bytes(
                url,
                allow_redirects=envs.VLLM_MEDIA_URL_ALLOW_REDIRECTS,
                max_bytes=_get_audio_download_limit_bytes(),
            )
        except HTTPResponseSizeExceededError as exc:
            _raise_audio_filesize_limit(exc.received_bytes)

    else:
        raise VLLMValidationError(
            f"Unsupported URL scheme: {parsed.scheme}. "
            "Supported schemes: http, https, data",
            parameter="url",
            value=parsed.scheme,
        )


def make_error_request_output(
    request: BatchRequestInput, error_msg: str
) -> BatchRequestOutput:
    batch_output = BatchRequestOutput(
        id=f"vllm-{random_uuid()}",
        custom_id=request.custom_id,
        response=BatchResponseData(
            status_code=HTTPStatus.BAD_REQUEST,
            request_id=f"vllm-batch-{random_uuid()}",
        ),
        error=error_msg,
    )
    return batch_output


async def make_async_error_request_output(
    request: BatchRequestInput, error_msg: str
) -> BatchRequestOutput:
    return make_error_request_output(request, error_msg)


async def run_request(
    serving_engine_func: Callable,
    request: BatchRequestInput,
) -> BatchRequestOutput:
    try:
        response = await serving_engine_func(request.body)
    except Exception as e:
        response = create_error_response(e)

    if isinstance(response, (StreamingResponse, AsyncIterable)):
        return make_error_request_output(
            request, error_msg="Request must not be sent in stream mode"
        )

    if isinstance(response, ErrorResponse):
        return BatchRequestOutput(
            id=f"vllm-{random_uuid()}",
            custom_id=request.custom_id,
            response=BatchResponseData(
                status_code=response.error.code,
                request_id=f"vllm-batch-{random_uuid()}",
            ),
            error=response,
        )

    if isinstance(response, AllResponse):
        return BatchRequestOutput(
            id=f"vllm-{random_uuid()}",
            custom_id=request.custom_id,
            response=BatchResponseData(
                body=response, request_id=f"vllm-batch-{random_uuid()}"
            ),
            error=None,
        )

    if isinstance(response, Response):
        if response.status_code != HTTPStatus.OK:
            return make_error_request_output(
                request,
                error_msg=f"Unexpected response status code: {response.status_code}",
            )
        if response.media_type != "application/json":
            return make_error_request_output(
                request,
                error_msg=f"Unsupported response media type: {response.media_type}",
            )

        output = BatchRequestOutput(
            id=f"vllm-{random_uuid()}",
            custom_id=request.custom_id,
            response=BatchResponseData(request_id=f"vllm-batch-{random_uuid()}"),
            error=None,
        )
        output._raw_body = bytes(response.body)
        return output

    return make_error_request_output(request, error_msg="Unsupported response type")


WrapperFn: TypeAlias = Callable[[Callable], Callable]


class EndpointConfig(TypedDict):
    """How a batch request URL is matched to the handler that serves it."""

    url: str
    handler_getter: Callable[[], Callable | None]
    wrapper_fn: WrapperFn | None


def url_matches(endpoint_url: str, url: str) -> bool:
    """Unversioned endpoints (/score, /rerank) match by suffix; others exactly."""
    if endpoint_url.startswith("/v1/"):
        return url == endpoint_url
    return url.endswith(endpoint_url)


def handle_endpoint_request(
    request: BatchRequestInput,
    config: EndpointConfig,
) -> Awaitable[BatchRequestOutput] | None:
    """Generic handler for endpoint requests.

    Args:
        request: The batch request input
        config: The endpoint's URL matching rule and handler

    Returns:
        Awaitable[BatchRequestOutput] if the request was handled,
        None if URL didn't match

    """
    if not url_matches(config["url"], request.url):
        return None

    handler_fn = config["handler_getter"]()
    if handler_fn is None:
        error_msg = f"Model does not support endpoint: {request.url}"
        return make_async_error_request_output(request, error_msg=error_msg)

    # Apply wrapper if provided (e.g., for transcriptions/translations)
    wrapper_fn = config["wrapper_fn"]
    if wrapper_fn is not None:
        handler_fn = wrapper_fn(handler_fn)

    return run_request(handler_fn, request)


def make_transcription_wrapper(
    is_translation: bool,
    allowed_media_domains: list[str] | None = None,
) -> WrapperFn:
    """Factory function to create a wrapper for transcription/translation handlers.
    The wrapper converts BatchTranscriptionRequest or BatchTranslationRequest
    to TranscriptionRequest or TranslationRequest and calls the appropriate handler.

    Args:
        is_translation: If True, process as translation; otherwise process
            as transcription
        allowed_media_domains: If set, only URLs from these domains are
            permitted for HTTP/HTTPS fetches.

    Returns:
        A function that takes a handler and returns a wrapped handler

    """

    def wrapper(handler_fn: Callable):
        async def transcription_wrapper(
            batch_request_body: (BatchTranscriptionRequest | BatchTranslationRequest),
        ) -> (
            TranscriptionResponseVariant
            | TranslationResponse
            | TranslationResponseVerbose
            | ErrorResponse
        ):
            try:
                # Download data from URL
                audio_data = await download_bytes_from_url(
                    batch_request_body.file_url,
                    allowed_media_domains=allowed_media_domains,
                )

                # Create a mock file from the downloaded audio data
                mock_file = UploadFile(
                    file=BytesIO(audio_data),
                    filename="audio.bin",
                )

                # Convert batch request to regular request
                # by copying all fields except file_url and setting file to mock_file
                request_dict = batch_request_body.model_dump(exclude={"file_url"})
                request_dict["file"] = mock_file

                request: TranslationRequest | TranscriptionRequest
                if is_translation:
                    request = TranslationRequest.model_validate(request_dict)
                else:
                    request = TranscriptionRequest.model_validate(request_dict)
            except Exception as e:
                operation = "translation" if is_translation else "transcription"
                return ErrorResponse(
                    error=ErrorInfo(
                        message=f"Failed to process {operation}: {str(e)}",
                        type="BadRequestError",
                        code=HTTPStatus.BAD_REQUEST.value,
                    )
                )

            return await handler_fn(audio_data, request)

        return transcription_wrapper

    return wrapper


async def build_endpoint_registry(
    engine_client: EngineClient,
    args: Namespace,
) -> dict[str, EndpointConfig]:
    """Build the endpoint registry with all serving objects and handler configurations.

    Args:
        engine_client: The engine client
        args: Command line arguments

    Returns:
        Dictionary mapping endpoint keys to their configurations

    """
    supported_tasks = await engine_client.get_supported_tasks()
    logger.info("Supported tasks: %s", supported_tasks)

    # Create a state object to hold serving objects
    state = State()

    # Initialize all serving objects using init_app_state
    # This provides full functionality including chat template processing,
    # LoRA support, tool servers, etc.
    await init_app_state(engine_client, state, args, supported_tasks)

    # Get serving objects from state (defaulting to None if not set)
    openai_serving_chat = getattr(state, "openai_serving_chat", None)
    openai_serving_completion = getattr(state, "openai_serving_completion", None)
    openai_serving_transcription = getattr(state, "openai_serving_transcription", None)
    openai_serving_translation = getattr(state, "openai_serving_translation", None)
    serving_embedding = getattr(state, "serving_embedding", None)
    serving_scores = getattr(state, "serving_scores", None)

    allowed_media_domains = getattr(args, "allowed_media_domains", None)

    # Registry of endpoint configurations
    endpoint_registry: dict[str, EndpointConfig] = {
        "chat_completions": {
            "url": "/v1/chat/completions",
            "handler_getter": lambda: (
                openai_serving_chat.create_chat_completion
                if openai_serving_chat is not None
                else None
            ),
            "wrapper_fn": None,
        },
        "completions": {
            "url": "/v1/completions",
            "handler_getter": lambda: (
                openai_serving_completion.create_completion
                if openai_serving_completion is not None
                else None
            ),
            "wrapper_fn": None,
        },
        "embeddings": {
            "url": "/v1/embeddings",
            "handler_getter": lambda: (
                serving_embedding if serving_embedding is not None else None
            ),
            "wrapper_fn": None,
        },
        "score": {
            "url": "/score",
            "handler_getter": lambda: (
                serving_scores if serving_scores is not None else None
            ),
            "wrapper_fn": None,
        },
        "rerank": {
            "url": "/rerank",
            "handler_getter": lambda: (
                serving_scores if serving_scores is not None else None
            ),
            "wrapper_fn": None,
        },
        "transcriptions": {
            "url": "/v1/audio/transcriptions",
            "handler_getter": lambda: (
                openai_serving_transcription.create_transcription
                if openai_serving_transcription is not None
                else None
            ),
            "wrapper_fn": make_transcription_wrapper(
                is_translation=False,
                allowed_media_domains=allowed_media_domains,
            ),
        },
        "translations": {
            "url": "/v1/audio/translations",
            "handler_getter": lambda: (
                openai_serving_translation.create_translation
                if openai_serving_translation is not None
                else None
            ),
            "wrapper_fn": make_transcription_wrapper(
                is_translation=True,
                allowed_media_domains=allowed_media_domains,
            ),
        },
    }

    return endpoint_registry


def is_same_local_file(input_file: str, output_file: str) -> bool:
    """Whether both paths name the same regular file; only those can be truncated."""
    if is_url(input_file) or is_url(output_file):
        return False
    try:
        input_stat = os.stat(input_file)
        output_stat = os.stat(output_file)
    except OSError:
        return False
    if not (stat.S_ISREG(input_stat.st_mode) and stat.S_ISREG(output_stat.st_mode)):
        return False
    return os.path.samestat(input_stat, output_stat)


def validate_run_batch_args(args):
    if args.max_inflight is not None and args.max_inflight < 1:
        raise ValueError(f"--max-inflight must be at least 1, got {args.max_inflight}.")

    if is_same_local_file(args.input_file, args.output_file):
        raise ValueError(
            f"--input-file and --output-file are the same file ({args.output_file}). "
            "Responses are written while the batch runs, so the input would be "
            "truncated before it has been read."
        )

    output_file = args.output_file
    if args.resume:
        if is_url(output_file):
            raise ValueError("--resume requires a local output file, not a URL.")
        if os.path.exists(output_file) and not stat.S_ISREG(
            os.stat(output_file).st_mode
        ):
            raise ValueError("--resume requires a regular output file.")
    if not is_url(output_file):
        parent = os.path.dirname(os.path.abspath(output_file))
        if os.path.isdir(output_file):
            raise ValueError(f"--output-file {output_file} is a directory.")
        if not os.path.exists(output_file) and not os.path.isdir(parent):
            raise ValueError(f"--output-file directory {parent} does not exist.")
        target = output_file if os.path.exists(output_file) else parent
        if not os.access(target, os.W_OK):
            raise ValueError(f"--output-file {output_file} is not writable.")

    valid_reasoning_parsers = ReasoningParserManager.list_registered()
    if (
        reasoning_parser := args.structured_outputs_config.reasoning_parser
    ) and reasoning_parser not in valid_reasoning_parsers:
        raise KeyError(
            f"invalid reasoning parser: {reasoning_parser} "
            f"(chose from {{ {','.join(valid_reasoning_parsers)} }})"
        )


def ignore_admission_limits(args: Namespace) -> None:
    """Clear the engine limits that reject requests with a 503.

    They let an online client retry on another instance or meet a TTFT target;
    run-batch could only write each rejected request out as an error.
    """
    flags = [
        flag
        for flag, value in (
            ("--max-num-queued-reqs", args.max_num_queued_reqs),
            ("--max-num-queued-tokens", args.max_num_queued_tokens),
        )
        if value is not None
    ]
    if flags:
        logger.warning(
            "Ignoring %s: run-batch does not reject requests. "
            "Use --max-inflight to bound how many run at once.",
            " and ".join(flags),
        )
    args.max_num_queued_reqs = args.max_num_queued_tokens = None


async def run_one_request(
    request_json: str,
    endpoint_registry: dict[str, EndpointConfig],
) -> BatchRequestOutput:
    """Route a single line of the batch to its endpoint handler."""
    request = BatchRequestInput.model_validate_json(request_json)

    # Match on the whole URL: /v1/chat/completions and /v1/completions share
    # their last segment.
    result = None
    for endpoint in endpoint_registry.values():
        result = handle_endpoint_request(request, endpoint)
        if result is not None:
            break

    if result is None:
        result = make_async_error_request_output(
            request,
            error_msg=f"URL {request.url} is not a supported endpoint. "
            "Supported endpoints: "
            + ", ".join(config["url"] for config in endpoint_registry.values())
            + ".",
        )

    return await result


async def dispatch_batch(
    input_file: IO[str],
    output_file: IO[str],
    endpoint_registry: dict[str, EndpointConfig],
    tracker: BatchProgressTracker,
    max_inflight: int,
    window: int | None = None,
    engine_client: EngineClient | None = None,
    completed_ids: set[str] | None = None,
) -> None:
    """Run every request with at most `max_inflight` alive at once.

    Responses are written in input order, with at most `window` requests,
    `max_inflight` by default, dispatched but not yet written. The first
    request to raise, rather than return an error response, cancels the rest,
    as does an error response once `engine_client` is dead.
    """
    window = max(window or max_inflight, max_inflight)
    running = asyncio.Semaphore(max_inflight)
    unwritten = asyncio.Semaphore(window)
    inflight: set[asyncio.Task[None]] = set()
    finished: dict[int, str] = {}
    next_index = 0
    failure: BaseException | None = None
    stopping = False

    async def run_and_write(index: int, request_json: str) -> None:
        nonlocal failure, next_index
        try:
            try:
                response = await run_one_request(request_json, endpoint_registry)
            finally:
                running.release()
            # Handlers answer a cancellation with an error response; drop it.
            if stopping:
                return
            # A dead engine answers every request with an error; keep a prefix.
            if (
                response.error is not None
                and engine_client is not None
                and engine_client.errored
            ):
                raise engine_client.dead_error
            finished[index] = response.to_json_line()
            while next_index in finished:
                print(finished.pop(next_index), file=output_file)
                next_index += 1
                tracker.completed()
                unwritten.release()
            output_file.flush()
        except BaseException as exc:
            if failure is None:
                failure = exc
            # The dispatch loop may be waiting for a slot this request holds.
            unwritten.release()
            if isinstance(exc, asyncio.CancelledError):
                raise

    try:
        index = 0
        for request_json in input_file:
            if not request_json.strip():
                continue
            if (
                completed_ids
                and meteorjson.loads(request_json)["custom_id"] in completed_ids
            ):
                continue
            await unwritten.acquire()
            await running.acquire()
            if failure is not None:
                break
            task = asyncio.create_task(run_and_write(index, request_json))
            index += 1
            inflight.add(task)
            task.add_done_callback(inflight.discard)
        else:
            # Reacquiring every slot waits for the last response to be written.
            for _ in range(window):
                await unwritten.acquire()
                if failure is not None:
                    break

        if isinstance(failure, asyncio.CancelledError):
            raise RuntimeError(
                "A batch request was cancelled before it completed"
            ) from failure
        if failure is not None:
            raise failure
    finally:
        stopping = True
        for task in inflight:
            task.cancel()
        if inflight:
            await asyncio.gather(*inflight, return_exceptions=True)


async def run_batch(
    engine_client: EngineClient,
    args: Namespace,
    input_file: IO[str],
    num_requests: int,
    completed_ids: set[str] | None = None,
    resume_offset: int | None = None,
) -> None:
    endpoint_registry = await build_endpoint_registry(
        engine_client=engine_client,
        args=args,
    )
    config = engine_client.vllm_config
    max_inflight = args.max_inflight or max(
        1024,
        2
        * config.scheduler_config.max_num_seqs
        * config.parallel_config.data_parallel_size,
    )
    # The final drain reacquires every window slot, and the window is at least
    # max_inflight, so neither may exceed the batch.
    max_inflight = min(max_inflight, max(num_requests, 1))
    window = min(max_inflight * _REORDER_WINDOW_FACTOR, max(num_requests, 1))
    tracker = BatchProgressTracker()

    async with batch_output_writer(
        args.output_file, args.output_tmp_dir, resume_offset
    ) as output_file:
        with tracker.pbar(total=num_requests):
            await dispatch_batch(
                input_file,
                output_file,
                endpoint_registry,
                tracker,
                max_inflight,
                window,
                engine_client,
                completed_ids,
            )


async def main(args: Namespace):
    from vllm.entrypoints.launchers.api_server.entry import build_async_engine_client
    from vllm.usage.usage_lib import UsageContext

    validate_run_batch_args(args)
    ignore_admission_limits(args)

    # Validate the batch before loading the model, so bad input fails fast.
    logger.info("Reading batch from %s...", args.input_file)
    async with open_batch_input(args.input_file, args.output_tmp_dir) as input_file:
        completed_ids: set[str] | None = None
        resume_offset = None
        if args.resume:
            completed_ids, resume_offset = read_completed_batch_requests(
                args.output_file
            )
        num_requests = validate_batch(input_file, completed_ids)
        input_file.seek(0)
        if completed_ids is not None:
            logger.info(
                "Resuming batch: skipping %d successful requests, running %d requests.",
                len(completed_ids),
                num_requests,
            )

        if resume_offset is not None and num_requests == 0:
            # Repair a partial tail without adding a separator to a complete file.
            with open(args.output_file, "ab") as output_file:
                if output_file.tell() > resume_offset:
                    output_file.truncate(resume_offset)
            logger.info(
                "All batch requests already completed; no model will be loaded."
            )
            return

        async with build_async_engine_client(
            args,
            usage_context=UsageContext.OPENAI_BATCH_RUNNER,
        ) as engine_client:
            await run_batch(
                engine_client,
                args,
                input_file,
                num_requests,
                completed_ids,
                resume_offset,
            )


if __name__ == "__main__":
    args = parse_args()

    logger.info("vLLM batch processing API version %s", VLLM_VERSION)
    logger.info("args: %s", args)

    # Start the Prometheus metrics server. LLMEngine uses the Prometheus client
    # to publish metrics at the /metrics endpoint.
    if args.enable_metrics:
        logger.info("Prometheus metrics enabled")
        start_http_server(port=args.port, addr=args.host)
    else:
        logger.info("Prometheus metrics disabled")

    asyncio.run(main(args))
