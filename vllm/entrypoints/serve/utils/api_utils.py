# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import functools
import itertools
import secrets
from collections.abc import AsyncIterator, Mapping, Sequence
from http import HTTPStatus
from typing import Any
from weakref import WeakKeyDictionary

import meteorjson
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, TypeAdapter
from starlette.background import BackgroundTask, BackgroundTasks

from vllm.entrypoints.generate.base.protocol import StreamOptions
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.logprobs import Logprob
from vllm.platforms import current_platform

_CHUNKED_PROMPT_LOGPROBS_MIN_ENTRIES = 16_384
_CHUNKED_PROMPT_LOGPROBS_CHUNK_ENTRIES = 2_048
_PROMPT_LOGPROBS_ADAPTER = TypeAdapter(list[dict[int, Logprob] | None])
_PROMPT_LOGPROBS_ROW_ADAPTER = TypeAdapter(dict[int, Logprob])
_SHELL_DICT_ADAPTER = TypeAdapter(dict[str, Any])
_RENDER_LOCKS: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    WeakKeyDictionary()
)


def _get_render_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _RENDER_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _RENDER_LOCKS[loop] = lock
    return lock


def _estimate_prompt_logprobs_width(plp: list[Any]) -> int:
    last = plp[-1]
    if isinstance(last, Mapping) and last:
        return len(last)
    return next((len(row) for row in plp if isinstance(row, Mapping) and row), 1)


def _get_model_prompt_logprobs(obj: Any) -> tuple[list[Any], int] | None:
    if (
        not isinstance(obj, BaseModel)
        or "prompt_logprobs" not in type(obj).model_fields
    ):
        return None
    plp = obj.prompt_logprobs  # type: ignore[attr-defined]
    if not isinstance(plp, list) or not plp:
        return None
    return plp, _estimate_prompt_logprobs_width(plp)


async def _serialize_prompt_logprobs_chunked(plp: list[Any], width: int) -> list[bytes]:
    chunk_entries = max(1, _CHUNKED_PROMPT_LOGPROBS_CHUNK_ENTRIES)
    total_rows = len(plp)
    if width <= chunk_entries:
        chunk_rows = max(1, chunk_entries // max(width, 1))
        if total_rows <= chunk_rows:
            return [_PROMPT_LOGPROBS_ADAPTER.dump_json(plp)]
        chunks: list[bytes] = []
        for start in range(0, total_rows, chunk_rows):
            if start > 0:
                await asyncio.sleep(0)
            end = start + chunk_rows
            raw = _PROMPT_LOGPROBS_ADAPTER.dump_json(plp[start:end])
            chunks.append(
                raw[:-1]
                if start == 0
                else b"," + (raw[1:-1] if end < total_rows else raw[1:])
            )
        return chunks

    chunks = []
    pending_prefix: list[bytes] = [b"["]
    yielded = False

    def _emit(payload: bytes) -> None:
        if pending_prefix:
            pending_prefix.append(payload)
            chunks.append(b"".join(pending_prefix))
            pending_prefix.clear()
        else:
            chunks.append(payload)

    for idx, row in enumerate(plp):
        if idx > 0:
            pending_prefix.append(b",")
        if row is None:
            pending_prefix.append(b"null")
            continue
        if not row:
            pending_prefix.append(b"{}")
            continue
        n_items = len(row)
        if n_items <= chunk_entries:
            if yielded:
                await asyncio.sleep(0)
            yielded = True
            _emit(_PROMPT_LOGPROBS_ROW_ADAPTER.dump_json(row))
        else:
            it = iter(row.items())
            remaining = n_items
            first_slice = True
            while remaining > 0:
                if yielded:
                    await asyncio.sleep(0)
                yielded = True
                take = min(chunk_entries, remaining)
                sub_dict = dict(itertools.islice(it, take))
                remaining -= take
                raw = _PROMPT_LOGPROBS_ROW_ADAPTER.dump_json(sub_dict)
                if first_slice:
                    first_slice = False
                    _emit(raw[:-1])
                elif remaining > 0:
                    _emit(b"," + raw[1:-1])
                else:
                    _emit(b"," + raw[1:])

    pending_prefix.append(b"]")
    if chunks:
        chunks[-1] += b"".join(pending_prefix)
    else:
        chunks.append(b"".join(pending_prefix))
    return chunks


async def _send_parts(parts: list[bytes]) -> AsyncIterator[bytes]:
    """Yields `parts`, dropping each so sent slices can be freed."""
    parts.reverse()
    while parts:
        yield parts.pop()


async def create_model_json_response(
    model: BaseModel,
    *,
    headers: Mapping[str, str] | None = None,
) -> Response:
    """Serialize a Pydantic response model with `model_dump_json()`.

    For responses whose aggregate `prompt_logprobs` entries reach
    `_CHUNKED_PROMPT_LOGPROBS_MIN_ENTRIES`, serializes each unique
    `prompt_logprobs` list cooperatively in chunks (yielding with
    `await asyncio.sleep(0)` between chunks and within ultra-wide rows) and
    streams the byte slices with an exact `content-length` header.
    """
    top_slot = _get_model_prompt_logprobs(model)
    total_entries = len(top_slot[0]) * top_slot[1] if top_slot is not None else 0

    choice_slots: list[tuple[int, list[Any], int]] = []
    choices = getattr(model, "choices", None)
    if isinstance(choices, (list, tuple)):
        for idx, choice in enumerate(choices):
            if (slot := _get_model_prompt_logprobs(choice)) is not None:
                plp, width = slot
                choice_slots.append((idx, plp, width))
                total_entries += len(plp) * width

    if total_entries < _CHUNKED_PROMPT_LOGPROBS_MIN_ENTRIES or (
        top_slot is None and not choice_slots
    ):
        return Response(
            content=model.model_dump_json(),
            media_type="application/json",
            headers=headers,
        )

    updates: dict[str, Any] = {}
    if top_slot is not None:
        updates["prompt_logprobs"] = None
    if choice_slots:
        assert isinstance(choices, (list, tuple))
        slot_indices = {idx for idx, _, _ in choice_slots}
        updates["choices"] = [
            choice.model_copy(update={"prompt_logprobs": None})
            if idx in slot_indices
            else choice
            for idx, choice in enumerate(choices)
        ]

    shell_dict = model.model_copy(update=updates).model_dump(mode="json")
    replacements: list[tuple[bytes, list[Any], int]] = []

    def _add_top_slot() -> None:
        if top_slot is not None:
            token = f"__vllm_plp_{secrets.token_hex(16)}__"
            shell_dict["prompt_logprobs"] = token
            replacements.append((f'"{token}"'.encode(), top_slot[0], top_slot[1]))

    def _add_choice_slots() -> None:
        for idx, plp, width in choice_slots:
            token = f"__vllm_plp_{secrets.token_hex(16)}__"
            shell_dict["choices"][idx]["prompt_logprobs"] = token
            replacements.append((f'"{token}"'.encode(), plp, width))

    fields = list(type(model).model_fields)
    if (
        top_slot is not None
        and choice_slots
        and "choices" in fields
        and fields.index("choices") < fields.index("prompt_logprobs")
    ):
        _add_choice_slots()
        _add_top_slot()
    else:
        _add_top_slot()
        _add_choice_slots()

    remaining = _SHELL_DICT_ADAPTER.dump_json(shell_dict)
    parts: list[bytes] = []
    async with _get_render_lock():
        serialized_by_id: dict[int, list[bytes]] = {}
        for marker, plp, width in replacements:
            if (plp_parts := serialized_by_id.get(id(plp))) is None:
                plp_parts = await _serialize_prompt_logprobs_chunked(plp, width)
                serialized_by_id[id(plp)] = plp_parts
            prefix, sep, remaining = remaining.partition(marker)
            if not sep:
                raise RuntimeError(
                    "prompt_logprobs placeholder missing from serialized model"
                )
            if prefix:
                parts.append(prefix)
            parts.extend(plp_parts)
    if remaining:
        if parts and len(remaining) < 64:
            parts[-1] = parts[-1] + remaining
        else:
            parts.append(remaining)

    response_headers = dict(headers) if headers else {}
    response_headers["content-length"] = str(sum(len(p) for p in parts))
    return StreamingResponse(
        _send_parts(parts), media_type="application/json", headers=response_headers
    )


def create_json_response(
    result: BaseModel | Sequence[BaseModel] | dict[str, Any],
    *,
    status_code: int = HTTPStatus.OK,
) -> Response:
    """Encode models or JSON dictionaries, including native NumPy values."""
    if isinstance(result, ErrorResponse):
        return JSONResponse(content=result.model_dump(), status_code=result.error.code)

    if isinstance(result, BaseModel):
        content: Any = result.model_dump()
    elif isinstance(result, dict):
        content = result
    else:
        content = [item.model_dump() for item in result]
    try:
        body = meteorjson.dumps(
            content, option=meteorjson.OPT_NON_STR_KEYS | meteorjson.OPT_SERIALIZE_NUMPY
        )
    except TypeError:
        # Preserve JSONResponse support for integers outside the 64-bit range.
        return JSONResponse(content=content, status_code=status_code)
    return Response(
        content=body, status_code=status_code, media_type="application/json"
    )


async def listen_for_disconnect(request: Request) -> None:
    """Returns if a disconnect message is received."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            # If load tracking is enabled *and* the counter exists, decrement
            # it. Combines the previous nested checks into a single condition
            # to satisfy the linter rule.
            if getattr(
                request.app.state, "enable_server_load_tracking", False
            ) and hasattr(request.app.state, "server_load_metrics"):
                request.app.state.server_load_metrics -= 1
            break


def with_cancellation(handler_func):
    """Decorator that allows a route handler to be cancelled by client
    disconnections.

    This does _not_ use request.is_disconnected, which does not work with
    middleware. Instead this follows the pattern from
    starlette.StreamingResponse, which simultaneously awaits on two tasks- one
    to wait for an http disconnect message, and the other to do the work that we
    want done. When the first task finishes, the other is cancelled.

    A core assumption of this method is that the body of the request has already
    been read. This is a safe assumption to make for fastapi handlers that have
    already parsed the body of the request into a pydantic model for us.
    This decorator is unsafe to use elsewhere, as it will consume and throw away
    all incoming messages for the request while it looks for a disconnect
    message.

    In the case where a `StreamingResponse` is returned by the handler, this
    wrapper will stop listening for disconnects and instead the response object
    will start listening for disconnects.
    """

    # Functools.wraps is required for this wrapper to appear to fastapi as a
    # normal route handler, with the correct request type hinting.
    @functools.wraps(handler_func)
    async def wrapper(*args, **kwargs):
        # The request is either the second positional arg or `raw_request`
        request = args[1] if len(args) > 1 else kwargs["raw_request"]

        handler_task = asyncio.create_task(handler_func(*args, **kwargs))
        cancellation_task = asyncio.create_task(listen_for_disconnect(request))

        done, pending = await asyncio.wait(
            [handler_task, cancellation_task], return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()

        if handler_task in done:
            return handler_task.result()
        # The client is gone; an empty response skips response_model validation.
        return Response()

    return wrapper


_ERROR_REF = {"$ref": "#/components/schemas/ErrorResponse"}


def _sse_event_schema(chunk_ref: dict[str, str]) -> dict[str, Any]:
    # One SSE event: `data` is a JSON chunk, a JSON error, or "[DONE]". This is
    # the envelope FastAPI emits for EventSourceResponse routes, but published
    # under `schema` because OpenAPI 3.1 has no `itemSchema`.
    return {
        "type": "object",
        "required": ["data"],
        "properties": {
            "data": {
                "type": "string",
                "anyOf": [
                    {"const": "[DONE]"},
                    {
                        "contentMediaType": "application/json",
                        "contentSchema": chunk_ref,
                    },
                    {
                        "contentMediaType": "application/json",
                        "contentSchema": _ERROR_REF,
                    },
                ],
            },
            "event": {"type": "string"},
            "id": {"type": "string"},
            "retry": {"type": "integer", "minimum": 0},
        },
    }


def json_or_sse_responses(
    unary_model: type[BaseModel],
    chunk_model: type[BaseModel],
    error_responses: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Route kwargs for an endpoint answering with `unary_model` as JSON, or
    with SSE `data` events carrying `chunk_model` when `stream=true`.

    FastAPI only registers models reachable from `response_model` or an
    additional response's `model`. The chunk model rides on the 200 entry,
    which also overwrites the JSON schema, so `openapi_extra` restores it.
    """
    unary_ref = {"$ref": f"#/components/schemas/{unary_model.__name__}"}
    chunk_ref = {"$ref": f"#/components/schemas/{chunk_model.__name__}"}
    return {
        "response_model": unary_model,
        "responses": {
            HTTPStatus.OK.value: {
                "model": chunk_model,
                "description": (
                    "JSON body when stream=false; SSE events when stream=true."
                ),
                "content": {
                    "text/event-stream": {"schema": _sse_event_schema(chunk_ref)}
                },
            },
            **error_responses,
        },
        "openapi_extra": {
            "responses": {
                "200": {"content": {"application/json": {"schema": unary_ref}}}
            }
        },
    }


def decrement_server_load(request: Request):
    request.app.state.server_load_metrics -= 1


def load_aware_call(func):
    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        raw_request = kwargs.get("raw_request", args[1] if len(args) > 1 else None)

        if raw_request is None:
            raise ValueError(
                "raw_request required when server load tracking is enabled"
            )

        if not getattr(raw_request.app.state, "enable_server_load_tracking", False):
            return await func(*args, **kwargs)

        # ensure the counter exists
        if not hasattr(raw_request.app.state, "server_load_metrics"):
            raw_request.app.state.server_load_metrics = 0

        raw_request.app.state.server_load_metrics += 1
        try:
            response = await func(*args, **kwargs)
        except Exception:
            raw_request.app.state.server_load_metrics -= 1
            raise

        if isinstance(response, Response):
            if response.background is None:
                response.background = BackgroundTask(decrement_server_load, raw_request)
            elif isinstance(response.background, BackgroundTasks):
                response.background.add_task(decrement_server_load, raw_request)
            elif isinstance(response.background, BackgroundTask):
                # Convert the single BackgroundTask to BackgroundTasks
                # and chain the decrement_server_load task to it
                tasks = BackgroundTasks()
                tasks.add_task(
                    response.background.func,
                    *response.background.args,
                    **response.background.kwargs,
                )
                tasks.add_task(decrement_server_load, raw_request)
                response.background = tasks
        else:
            raw_request.app.state.server_load_metrics -= 1

        return response

    return wrapper


def get_max_tokens(
    max_model_len: int,
    max_tokens: int | None,
    input_length: int,
    default_sampling_params: dict,
    override_max_tokens: int | None = None,
    truncate_prompt_tokens: int | None = None,
) -> int:
    if truncate_prompt_tokens is not None:
        limit = truncate_prompt_tokens
        input_length = min(
            input_length,
            max_model_len if limit == -1 else limit,
        )
    if max_model_len < input_length:
        raise ValueError(
            f"Input length ({input_length}) exceeds model's maximum "
            f"context length ({max_model_len})."
        )
    model_max_tokens = max_model_len - input_length
    platform_max_tokens = current_platform.get_max_output_tokens(input_length)
    fallback_max_tokens = (
        max_tokens
        if max_tokens is not None
        else default_sampling_params.get("max_tokens")
    )

    return min(
        val
        for val in (
            model_max_tokens,
            fallback_max_tokens,
            override_max_tokens,
            platform_max_tokens,
        )
        if val is not None
    )


def should_include_usage(
    stream_options: StreamOptions | None, enable_force_include_usage: bool
) -> tuple[bool, bool]:
    if enable_force_include_usage:
        return True, True
    if stream_options:
        include_usage = bool(stream_options.include_usage)
        include_continuous_usage = include_usage and bool(
            stream_options.continuous_usage_stats
        )
    else:
        include_usage, include_continuous_usage = False, False
    return include_usage, include_continuous_usage


def process_lora_modules(
    args_lora_modules: list[LoRAModulePath], default_mm_loras: dict[str, str] | None
) -> list[LoRAModulePath]:
    from vllm.entrypoints.openai.models.serving import LoRAModulePath

    lora_modules = args_lora_modules
    if default_mm_loras:
        default_mm_lora_paths = [
            LoRAModulePath(
                name=modality,
                path=lora_path,
            )
            for modality, lora_path in default_mm_loras.items()
        ]
        if args_lora_modules is None:
            lora_modules = default_mm_lora_paths
        else:
            lora_modules += default_mm_lora_paths
    return lora_modules


async def validate_json_request(raw_request: Request):
    content_type = raw_request.headers.get("content-type", "").lower()
    media_type = content_type.split(";", maxsplit=1)[0]
    if media_type != "application/json":
        raise RequestValidationError(
            errors=["Unsupported Media Type: Only 'application/json' is allowed"]
        )
