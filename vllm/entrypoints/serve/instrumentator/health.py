# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


from typing import Annotated

from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse, Response

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.launchers.launcher import terminate_if_errored
from vllm.v1.engine.exceptions import EngineDeadError, EngineUnhealthyError

router = APIRouter()


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


@router.get("/health", response_class=Response)
async def health(raw_request: Request) -> Response:
    """Health check."""
    client = engine_client(raw_request)
    if client is None:
        # Render-only servers have no engine; they are always healthy.
        return Response(status_code=200)
    try:
        await client.check_health()
        return Response(status_code=200)
    except EngineDeadError as error:
        # Health can observe engine death before the output handler stops.
        terminate_if_errored(
            raw_request.app.state.server,
            client,
            keep_alive_on_engine_death=raw_request.app.state.keep_alive_on_engine_death,
            error=error,
        )
        return Response(status_code=503)


@router.get(
    "/health_generate",
    response_class=Response,
    responses={
        503: {
            "description": "Engine is not ready to serve generation requests.",
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
    },
)
async def health_generate(
    raw_request: Request, timeout_s: Annotated[float, Query(gt=0)] = 20.0
) -> Response:
    """Generation readiness check: 503 when an engine rank cannot run the model.

    `timeout_s` is how long to wait for each engine rank before reporting
    `probe_timeout`.
    """
    client = engine_client(raw_request)
    if client is None:
        return Response(status_code=200)
    try:
        await client.check_health_generate(timeout_s)
        return Response(status_code=200)
    except EngineDeadError:
        content = {"status": "not_ready", "reason": "engine_dead"}
    except EngineUnhealthyError as e:
        content = {
            "status": "not_ready",
            "reason": e.reason,
            "message": str(e),
            **e.details,
        }
    return JSONResponse(status_code=503, content=content)


@router.get("/ready", response_class=Response)
async def health_ready(raw_request: Request) -> Response:
    """Return 503 when the engine cannot serve generation requests."""
    client = engine_client(raw_request)
    if client is None:
        return Response(status_code=200)
    try:
        ready = await client.check_health_gpu()
    except NotImplementedError:
        return await health(raw_request)
    except EngineDeadError:
        ready = False
    return Response(status_code=200 if ready else 503)
