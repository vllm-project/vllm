# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import json
from http import HTTPStatus

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from vllm.distributed.elastic_ep.external_elastic_ep import ExternalElasticEPScalePhase
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.serve.elastic_ep.middleware import get_scaling_elastic_ep
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.utils.api_utils import validate_json_request
from vllm.logger import init_logger

logger = init_logger(__name__)


def _require_positive_int(name: str, value: object) -> None:
    """Reject non-integers and non-positive values.

    Note: bool is a subclass of int, so True/False must be rejected
    explicitly; otherwise True is silently accepted as 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise HTTPException(
            status_code=400, detail=f"{name} must be a positive integer"
        )


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


router = APIRouter()


@router.post(
    "/scale_elastic_ep",
    dependencies=[Depends(validate_json_request)],
    responses={
        HTTPStatus.OK.value: {"model": dict},
        HTTPStatus.BAD_REQUEST.value: {"model": ErrorResponse},
        HTTPStatus.REQUEST_TIMEOUT.value: {"model": ErrorResponse},
        HTTPStatus.INTERNAL_SERVER_ERROR.value: {"model": ErrorResponse},
    },
)
async def scale_elastic_ep(raw_request: Request):
    try:
        body = await raw_request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail="Invalid JSON format") from e

    new_data_parallel_size = body.get("new_data_parallel_size")
    drain_timeout = body.get("drain_timeout", 120)  # Default 2 minutes

    if new_data_parallel_size is None:
        raise HTTPException(
            status_code=400, detail="new_data_parallel_size is required"
        )

    _require_positive_int("new_data_parallel_size", new_data_parallel_size)
    _require_positive_int("drain_timeout", drain_timeout)

    vllm_config = raw_request.app.state.vllm_config
    if not vllm_config.parallel_config.enable_elastic_ep:
        raise HTTPException(
            status_code=400,
            detail=(
                "Elastic EP scaling is not enabled on this server. "
                "Restart the server with --enable-elastic-ep to use "
                "/scale_elastic_ep."
            ),
        )

    # Reject over-limit requests here, before the engine client touches
    # any state (e.g. stat loggers) that a later failure would leave
    # behind. elastic_ep_max_dp_size is normalized during config
    # validation and always falls back to the initial
    # data_parallel_size when --elastic-ep-max-dp-size is not set.
    max_dp_size = vllm_config.parallel_config.elastic_ep_max_dp_size
    if new_data_parallel_size > max_dp_size:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot scale to data_parallel_size {new_data_parallel_size}; "
                f"--elastic-ep-max-dp-size is {max_dp_size}."
            ),
        )

    client = engine_client(raw_request)
    try:
        await client.scale_elastic_ep(new_data_parallel_size, drain_timeout)
        return JSONResponse(
            {
                "message": f"Scaled to {new_data_parallel_size} data parallel engines",
            }
        )
    except TimeoutError as e:
        raise HTTPException(
            status_code=408,
            detail="Scale failed due to request drain timeout "
            f"after {drain_timeout} seconds",
        ) from e
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        logger.exception("Scale failed")
        raise HTTPException(status_code=500, detail="Scale failed") from e


@router.post("/is_scaling_elastic_ep")
async def is_scaling_elastic_ep(raw_request: Request):
    # External operation status comes from the shared store. Middleware gating
    # remains process-local, so scaling requests must reach every old-rank API.
    try:
        status = await engine_client(raw_request).get_external_elastic_ep_status()
    except Exception as e:
        logger.warning("Failed to query external Elastic EP status: %s", e)
        raise HTTPException(
            status_code=503,
            detail="External Elastic EP status is temporarily unavailable",
        ) from e
    if status is None:
        # Non-external EEP modes retain the process-local middleware state.
        is_scaling = get_scaling_elastic_ep()
        status = {
            "phase": (
                ExternalElasticEPScalePhase.COMMITTING.value
                if is_scaling
                else ExternalElasticEPScalePhase.IDLE.value
            ),
            "epoch": None,
            "error": None,
            "requested_data_parallel_size": None,
        }
    else:
        is_scaling = status["phase"] in (
            ExternalElasticEPScalePhase.PREPARING.value,
            ExternalElasticEPScalePhase.COMMITTING.value,
        )
    return JSONResponse({"is_scaling_elastic_ep": is_scaling, **status})


def attach_router(app: FastAPI):
    app.include_router(router)
