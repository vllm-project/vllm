# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from http import HTTPStatus

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.responses import Response

from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
    MultiConnector,
)
from vllm.engine.protocol import EngineClient

router = APIRouter()

OCTET_STREAM = "application/octet-stream"


def engine_client(request: Request) -> EngineClient | None:
    return getattr(request.app.state, "engine_client", None)


def _too_large(max_bytes: int) -> HTTPException:
    return HTTPException(
        status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE.value,
        detail=(
            f"Request body exceeds VLLM_HTTP_MAX_REQUEST_BODY_SIZE ({max_bytes} bytes)."
        ),
    )


async def _read_payload(request: Request) -> bytes:
    """Read the request body, bounding it by `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`.

    The Rust frontend caps this route the same way, so both answer `413`
    instead of handing an unbounded payload to the connector.
    """
    max_bytes = envs.VLLM_HTTP_MAX_REQUEST_BODY_SIZE
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise _too_large(max_bytes)
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > max_bytes:
            raise _too_large(max_bytes)
    return bytes(payload)


@router.post("/v1/kv_connector/rpc")
async def kv_connector_rpc(
    raw_request: Request,
    dp_rank: int | None = Query(default=None, ge=0),
    connector: str | None = Query(default=None),
):
    """Deliver a generic control RPC to the scheduler-side KV connector.

    The request body is the connector-defined request payload (raw bytes);
    vLLM never parses it. The bytes are routed unchanged to the connector's
    `on_rpc` hook running in the EngineCore scheduler process, and its
    response bytes are returned verbatim.

    The RPC runs on exactly one engine. With data parallelism, pass
    `?dp_rank=N` to choose it; omitting `dp_rank` targets the single engine
    this server fronts and is rejected if it fronts more than one.

    With `MultiConnector`, `?connector=<name>` is required and selects the
    child whose `kv_connector` is `name` (unique among the children), or
    `?connector=*` sends the RPC to every child and returns a msgpack list of
    per-child results (see `MultiConnector.decode_fanout_reply`). `connector`
    must not be set for any other KV connector.

    The route is registered only when `VLLM_SERVER_DEV_MODE` is set.

    Limitations: a `MultiConnector` nested inside another cannot be targeted,
    and a `MultiConnector` subclass or a connector loaded through
    `kv_connector_module_path` is not recognized by the API-side `connector`
    name check, which rejects a target with 400. Children that share a
    `kv_connector` name are ambiguous and reachable only together through
    `?connector=*`.

    !!! warning "Experimental"
        This endpoint and the `KVConnectorBase_V1.on_rpc` hook are
        experimental. Their path, parameters, status codes, and semantics may
        change or be removed in any release without a deprecation period.

    Status codes:
        200: The connector handled the RPC. The body is the response bytes
            (an empty body is a valid success/ack).
        400: `dp_rank` is missing while this server fronts several engines,
            names an engine this server does not front, or is not a
            non-negative integer; or `connector` is missing, unknown, or
            ambiguous for this KV connector.
        404: No KV connector is configured.
        413: The body exceeds `VLLM_HTTP_MAX_REQUEST_BODY_SIZE`.
        501: The connector does not implement the RPC hook.
        500: The connector's handler raised.
    """
    client = engine_client(raw_request)

    if client is None or client.vllm_config.kv_transfer_config is None:
        raise HTTPException(
            status_code=HTTPStatus.NOT_FOUND.value,
            detail="No KV connector is configured.",
        )

    payload = await _read_payload(raw_request)
    try:
        MultiConnector.check_rpc_target(
            client.vllm_config.kv_transfer_config, connector
        )
        result = await client.kv_connector_rpc(
            payload, dp_rank=dp_rank, connector=connector
        )
    except ValueError as e:
        # Only target validation raises ValueError locally; connector
        # handler errors arrive from the engine as a plain Exception (500).
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value, detail=str(e)
        ) from e

    if result is None:
        raise HTTPException(
            status_code=HTTPStatus.NOT_IMPLEMENTED.value,
            detail="The configured KV connector does not implement on_rpc().",
        )

    return Response(content=bytes(result), media_type=OCTET_STREAM)


def attach_router(app: FastAPI):
    app.include_router(router)
