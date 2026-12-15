# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from http import HTTPStatus
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from vllm.distributed.weight_transfer.base import (
    WeightTransferInitRequest,
    WeightTransferUpdatePayload,
    WeightTransferUpdateRequest,
)
from vllm.engine.protocol import EngineClient
from vllm.entrypoints.rl.online.metrics import weight_operation_metrics
from vllm.logger import init_logger
from vllm.v1.engine import PauseMode

logger = init_logger(__name__)


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


router = APIRouter()


@router.post("/pause")
async def pause_generation(
    raw_request: Request,
    mode: Annotated[PauseMode, Query()] = "abort",
    clear_cache: Annotated[bool, Query()] = True,
) -> JSONResponse:
    """Pause generation requests to allow weight updates.

    In `abort` and `wait` modes new requests are rejected with HTTP 503
    until /resume; `keep` continues to accept and queue them.

    Args:
        raw_request: The incoming FastAPI request, used to reach the engine
            client on the app state.
        mode: How to handle in-flight requests:
            - `"abort"`: Abort all in-flight requests immediately (default).
            - `"wait"`: Wait for in-flight requests to complete.
            - `"keep"`: Freeze requests in queue; they resume on /resume.
        clear_cache: DEPRECATED. Whether to clear KV/prefix caches after
            draining. With `mode="keep"`, `clear_cache=True` preempts the
            running requests, which are recomputed on resume, and
            `clear_cache=False` leaves them in place.

    """
    engine = engine_client(raw_request)

    try:
        await engine.pause_generation(
            mode=mode,
            clear_cache=clear_cache,
        )
        return JSONResponse(
            content={"status": "paused"},
            status_code=HTTPStatus.OK.value,
        )

    except ValueError as err:
        return JSONResponse(
            content={"error": str(err)},
            status_code=HTTPStatus.BAD_REQUEST.value,
        )
    except Exception as err:  # pragma: no cover - defensive
        logger.exception("Failed to pause generation")
        return JSONResponse(
            content={"error": f"Failed to pause generation: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
        )


@router.post("/resume")
async def resume_generation(raw_request: Request) -> JSONResponse:
    """Resume generation after a pause."""
    engine = engine_client(raw_request)

    try:
        await engine.resume_generation()
        return JSONResponse(
            content={"status": "resumed"},
            status_code=HTTPStatus.OK.value,
        )
    except Exception as err:  # pragma: no cover - defensive
        logger.exception("Failed to resume generation")
        return JSONResponse(
            content={"error": f"Failed to resume generation: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
        )


@router.post("/abort_requests")
async def abort_requests(raw_request: Request) -> JSONResponse:
    """Abort in-flight requests without pausing the scheduler.

    Empty/missing `request_ids` aborts all in-flight requests.
    """
    engine = engine_client(raw_request)

    try:
        body = await raw_request.json()
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail="Invalid JSON format") from e  # noqa: B904
    if not isinstance(body, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )

    request_ids = body.get("request_ids")

    try:
        if request_ids:
            # Body ids are external (user-supplied) request ids.
            await engine.abort(request_ids)
        else:
            # The dev RL server runs AsyncLLM; abort everything it is tracking.
            # request_states is keyed by internal ids; parent_requests holds
            # parallel-sampling parents. Abort both as internal ids.
            from vllm.v1.engine.async_llm import AsyncLLM

            assert isinstance(engine, AsyncLLM)
            op = engine.output_processor
            request_ids = [
                *op.request_states.keys(),
                *op.parent_requests.keys(),
            ]
            await engine.abort(request_ids, internal=True)
        return JSONResponse(
            content={"status": "aborted", "aborted": len(request_ids)},
            status_code=HTTPStatus.OK.value,
        )
    except Exception as err:  # pragma: no cover - defensive
        logger.exception("Failed to abort requests")
        return JSONResponse(
            content={"error": f"Failed to abort requests: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
        )


@router.get("/is_paused")
async def is_paused(raw_request: Request) -> JSONResponse:
    """Return the current pause status."""
    engine = engine_client(raw_request)

    try:
        paused = await engine.is_paused()
    except Exception as err:  # pragma: no cover - defensive
        logger.exception("Failed to fetch pause status")
        return JSONResponse(
            content={"error": f"Failed to fetch pause status: {err}"},
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
        )

    return JSONResponse(content={"is_paused": paused})


@router.post("/init_weight_transfer_engine")
async def init_weight_transfer_engine(
    raw_request: Request,
    init_info: Annotated[dict[str, Any], Body(embed=True)],
):
    with weight_operation_metrics().record("init"):
        await engine_client(raw_request).init_weight_transfer_engine(
            WeightTransferInitRequest(init_info=init_info)
        )
    return JSONResponse(content={"message": "Weight transfer initialized"})


@router.post("/shutdown_weight_transfer_engine")
async def shutdown_weight_transfer_engine(raw_request: Request):
    with weight_operation_metrics().record("shutdown"):
        await engine_client(raw_request).shutdown_weight_transfer_engine()
    return JSONResponse(content={"message": "Weight transfer shut down"})


@router.post("/start_weight_update")
async def start_weight_update(raw_request: Request):
    with weight_operation_metrics().record("start"):
        await engine_client(raw_request).start_weight_update()
    return JSONResponse(content={"message": "Weight update started"})


@router.post("/start_draft_weight_update")
async def start_draft_weight_update(raw_request: Request):
    with weight_operation_metrics().record("start_draft"):
        await engine_client(raw_request).start_draft_weight_update()
    return JSONResponse(content={"message": "Draft weight update started"})


@router.post("/update_weights")
async def update_weights(
    raw_request: Request,
    update_info: Annotated[WeightTransferUpdatePayload, Body(embed=True)],
):
    with weight_operation_metrics().record("update"):
        await engine_client(raw_request).update_weights(
            request=WeightTransferUpdateRequest(update_info=update_info)
        )
    return JSONResponse(content={"message": "Weights updated"})


@router.post("/finish_weight_update")
async def finish_weight_update(
    raw_request: Request,
    weight_version: Annotated[str | None, Body(embed=True)] = None,
    baseline: Annotated[dict[str, str] | None, Body(embed=True)] = None,
):
    """Finish the weight update; with a baseline, also compare the weights."""
    client = engine_client(raw_request)
    with weight_operation_metrics().record("finish"):
        await client.finish_weight_update(weight_version)
    content: dict[str, Any] = {"message": "Weight update finished"}
    if baseline is not None:
        content |= _compare(await _weight_checksums(client), baseline)
    return JSONResponse(content=content)


@router.post("/update_weight_version")
async def update_weight_version(
    raw_request: Request,
    new_version: Annotated[str, Body(embed=True)],
):
    await engine_client(raw_request).update_weight_version(new_version)
    return JSONResponse(content={"success": True, "new_version": new_version})


@router.get("/weight_info")
async def weight_info(raw_request: Request):
    weight_version = await engine_client(raw_request).get_weight_version()
    return JSONResponse(content={"weight_version": weight_version})


@router.post("/weight_checker")
async def weight_checker(
    raw_request: Request,
    action: Annotated[
        Literal["checksum", "reset", "compare", "snapshot", "compare_snapshot"],
        Body(embed=True),
    ],
    baseline: Annotated[dict[str, str] | None, Body(embed=True)] = None,
    canonical: Annotated[bool, Body(embed=True)] = False,
    allow_quant_error: Annotated[bool, Body(embed=True)] = False,
) -> JSONResponse:
    """Checksum, reset, snapshot, or compare model weights."""
    if canonical and action not in ("checksum", "compare"):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="canonical=true is only supported for 'checksum' and 'compare'",
        )
    if allow_quant_error and action != "compare_snapshot":
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="allow_quant_error=true requires action='compare_snapshot'",
        )
    if baseline is not None and action != "compare":
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="baseline is only supported for action='compare'",
        )
    if action == "compare" and baseline is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="action='compare' requires a 'baseline' object",
        )

    client = engine_client(raw_request)
    if action == "reset":
        await client.collective_rpc("reset_weights")
        return JSONResponse(content={"status": "reset"})
    if action == "snapshot":
        await client.snapshot_weights()
        return JSONResponse(content={"status": "snapshot"})
    if action == "compare_snapshot":
        details = await _compare_weight_snapshot(
            client, allow_quant_error=allow_quant_error
        )
        return JSONResponse(
            content={
                "match": not details,
                "mismatches": sorted(details),
                "details": details,
                "comparison_mode": "snapshot",
                "allow_quant_error": allow_quant_error,
            }
        )

    checksums = await _weight_checksums(client, canonical=canonical)
    if action == "checksum":
        content: dict[str, Any] = {"checksums": checksums}
        if canonical:
            content["canonical"] = True
        return JSONResponse(content=content)
    assert baseline is not None
    result = _compare(checksums, baseline)
    if canonical:
        result["canonical"] = True
    return JSONResponse(content=result)


async def _weight_checksums(
    client: EngineClient, *, canonical: bool = False
) -> dict[str, str]:
    workers = (
        await client.compute_weight_checksums(canonical=True)
        if canonical
        else await client.compute_weight_checksums()
    )
    checksums: dict[str, str] = {}
    for worker_checksums in workers:
        if duplicates := checksums.keys() & worker_checksums.keys():
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail=f"Duplicate weight checksum keys: {sorted(duplicates)}",
            )
        checksums.update(worker_checksums)
    return checksums


async def _compare_weight_snapshot(
    client: EngineClient, *, allow_quant_error: bool = False
) -> dict[str, dict[str, float | int | None]]:
    workers = await client.compare_weight_snapshot(allow_quant_error=allow_quant_error)
    details: dict[str, dict[str, float | int | None]] = {}
    for worker_details in workers:
        if duplicates := details.keys() & worker_details.keys():
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail=f"Duplicate weight snapshot keys: {sorted(duplicates)}",
            )
        details.update(worker_details)
    return details


def _compare(checksums: dict[str, str], baseline: dict[str, str]) -> dict[str, Any]:
    mismatches = sorted(
        key
        for key in checksums.keys() | baseline.keys()
        if checksums.get(key) != baseline.get(key)
    )
    return {"match": not mismatches, "mismatches": mismatches}


@router.get("/get_world_size")
async def get_world_size(
    raw_request: Request,
    include_dp: bool = Query(True),
):
    """Get the world size from the parallel config.

    Args:
        raw_request: The incoming FastAPI request, used to reach the engine
            client on the app state.
        include_dp: If True (default), returns the world size including
            data parallelism (TP * PP * DP). If False, returns the world
            size without data parallelism (TP * PP).

    """
    parallel_config = engine_client(raw_request).vllm_config.parallel_config
    if include_dp:
        world_size = parallel_config.world_size_across_dp
    else:
        world_size = parallel_config.world_size
    return JSONResponse(content={"world_size": world_size})
