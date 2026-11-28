# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from http import HTTPStatus
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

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


class LoRAAdapterUpdateRequest(BaseModel):
    """Specification for one LoRA adapter in `/start_weight_update`."""

    lora_name: str
    lora_int_id: int | None = None
    lora_path: str | None = None
    peft_config: dict[str, Any] | None = None
    base_model_name: str | None = None
    is_3d_lora_weight: bool = False


def engine_client(request: Request) -> EngineClient:
    return request.app.state.engine_client


def _lora_summary(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "lora_name": spec["lora_name"],
            "lora_int_id": spec["lora_int_id"],
            "lora_path": spec["lora_path"],
        }
        for spec in specs
    ]


def _prepare_lora_specs_fallback(
    raw_request: Request,
    adapters: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Fallback spec resolution when `openai_serving_models` is absent."""
    if not adapters:
        raise ValueError("'lora_adapters' must not be empty.")
    registry: dict[str, dict[str, Any]] = getattr(
        raw_request.app.state, "_rl_lora_registry", {}
    )
    raw_request.app.state._rl_lora_registry = registry
    next_id: int = getattr(raw_request.app.state, "_rl_lora_next_id", 0)
    next_rev: int = getattr(raw_request.app.state, "_rl_lora_next_rev", 0)

    seen_names: set[str] = set()
    resolved: list[dict[str, Any]] = []
    for raw in adapters:
        lora_name = str(raw.get("lora_name", "")).strip()
        if not lora_name:
            raise ValueError("'lora_name' must be a non-empty string.")
        if lora_name in seen_names:
            raise ValueError(f"Duplicate lora_name '{lora_name}' in 'lora_adapters'.")
        seen_names.add(lora_name)

        peft_config = raw.get("peft_config")
        lora_path = raw.get("lora_path")
        if peft_config is None and not (
            isinstance(lora_path, str) and lora_path.strip()
        ):
            raise ValueError(
                f"LoRA adapter '{lora_name}' must provide either "
                "'peft_config' (for tensor updates) or 'lora_path' (for disk)."
            )

        raw_int_id = raw.get("lora_int_id")
        if raw_int_id is not None:
            lora_int_id = int(raw_int_id)
            if lora_int_id < 1:
                raise ValueError(f"'lora_int_id' must be >= 1, got {lora_int_id}.")
        elif lora_name in registry:
            lora_int_id = registry[lora_name]["lora_int_id"]
        else:
            next_id += 1
            lora_int_id = next_id

        if isinstance(lora_path, str) and lora_path.strip():
            effective_path = lora_path.strip()
        else:
            next_rev += 1
            effective_path = f"memory://{lora_name}@{next_rev}"

        resolved.append(
            {
                "lora_name": lora_name,
                "lora_int_id": lora_int_id,
                "lora_path": effective_path,
                "peft_config": peft_config,
                "base_model_name": raw.get("base_model_name"),
                "is_3d_lora_weight": bool(raw.get("is_3d_lora_weight", False)),
            }
        )

    raw_request.app.state._rl_lora_next_id = next_id
    raw_request.app.state._rl_lora_next_rev = next_rev
    return resolved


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
async def start_weight_update(
    raw_request: Request,
    lora_adapters: Annotated[
        list[LoRAAdapterUpdateRequest] | None, Body(embed=True)
    ] = None,
):
    client = engine_client(raw_request)
    if lora_adapters is None:
        with weight_operation_metrics().record("start"):
            await client.start_weight_update()
        raw_request.app.state._pending_lora_weight_update = None
        return JSONResponse(content={"message": "Weight update started"})

    vllm_config = getattr(client, "vllm_config", None)
    if vllm_config is not None and getattr(vllm_config, "lora_config", None) is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="LoRA is not enabled on this server. Start vLLM with --enable-lora.",
        )

    raw_specs = [adapter.model_dump() for adapter in lora_adapters]
    models = getattr(raw_request.app.state, "openai_serving_models", None)
    try:
        if models is not None:
            resolved_specs = models.prepare_lora_weight_update(raw_specs)
        else:
            resolved_specs = _prepare_lora_specs_fallback(raw_request, raw_specs)
    except ValueError as err:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail=str(err),
        ) from err

    with weight_operation_metrics().record("start"):
        await client.start_weight_update(lora_adapters=resolved_specs)
    raw_request.app.state._pending_lora_weight_update = resolved_specs
    return JSONResponse(
        content={
            "message": "Weight update started",
            "lora_adapters": _lora_summary(resolved_specs),
        }
    )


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
        try:
            await engine_client(raw_request).update_weights(
                request=WeightTransferUpdateRequest(update_info=update_info)
            )
        except BaseException:
            raw_request.app.state._pending_lora_weight_update = None
            raise
    return JSONResponse(content={"message": "Weights updated"})


@router.post("/finish_weight_update")
async def finish_weight_update(
    raw_request: Request,
    weight_version: Annotated[str | None, Body(embed=True)] = None,
    baseline: Annotated[dict[str, str] | None, Body(embed=True)] = None,
    abort: Annotated[bool, Body(embed=True)] = False,
    reset_prefix_cache: Annotated[bool | None, Body(embed=True)] = None,
):
    """Finish the weight update; with a baseline, also compare the weights."""
    client = engine_client(raw_request)
    pending_loras: list[dict[str, Any]] | None = getattr(
        raw_request.app.state, "_pending_lora_weight_update", None
    )
    raw_request.app.state._pending_lora_weight_update = None

    with weight_operation_metrics().record("finish"):
        await client.finish_weight_update(weight_version, abort=abort)

    if abort:
        return JSONResponse(
            content={"message": "Weight update aborted", "aborted": True}
        )

    content: dict[str, Any] = {"message": "Weight update finished"}
    if pending_loras is not None:
        models = getattr(raw_request.app.state, "openai_serving_models", None)
        if models is not None:
            reused_same_path = models.commit_lora_weight_update(pending_loras)
        else:
            registry: dict[str, dict[str, Any]] = getattr(
                raw_request.app.state, "_rl_lora_registry", {}
            )
            reused_same_path = any(
                (prev := registry.get(spec["lora_name"])) is not None
                and prev["lora_path"] == spec["lora_path"]
                for spec in pending_loras
            )
            for spec in pending_loras:
                registry[spec["lora_name"]] = spec

        should_reset = (
            reset_prefix_cache if reset_prefix_cache is not None else reused_same_path
        )
        if should_reset:
            await client.reset_prefix_cache()
        content["lora_adapters"] = _lora_summary(pending_loras)
    elif reset_prefix_cache is True:
        await client.reset_prefix_cache()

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
    action: Annotated[Literal["checksum", "reset", "compare"], Body(embed=True)],
    baseline: Annotated[dict[str, str] | None, Body(embed=True)] = None,
) -> JSONResponse:
    """Checksum, reset, or compare model weights against a baseline."""
    client = engine_client(raw_request)
    if action == "reset":
        await client.collective_rpc("reset_weights")
        return JSONResponse(content={"status": "reset"})
    if action == "compare" and baseline is None:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST.value,
            detail="action='compare' requires a 'baseline' object",
        )

    checksums = await _weight_checksums(client)
    if action == "checksum":
        return JSONResponse(content={"checksums": checksums})
    assert baseline is not None
    return JSONResponse(content=_compare(checksums, baseline))


async def _weight_checksums(client: EngineClient) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for worker_checksums in await client.compute_weight_checksums():
        if duplicates := checksums.keys() & worker_checksums.keys():
            raise HTTPException(
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR.value,
                detail=f"Duplicate weight checksum keys: {sorted(duplicates)}",
            )
        checksums.update(worker_checksums)
    return checksums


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
