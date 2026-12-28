# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse

router = APIRouter()


def _core(request: Request):
    return request.app.state.engine_client.engine_core


@router.post("/trimtab/set_knobs")
async def set_knobs(raw_request: Request, knobs: dict[str, Any]) -> JSONResponse:
    """Change live engine settings; see `vllm.v1.engine.live_knobs`."""
    result = await _core(raw_request).call_utility_async("trimtab_set_knobs", knobs)
    return JSONResponse(content=result, status_code=200 if result["ok"] else 400)


@router.get("/trimtab/knobs")
async def get_knobs(raw_request: Request) -> JSONResponse:
    return JSONResponse(
        content=await _core(raw_request).call_utility_async("trimtab_get_knobs")
    )


def attach_router(app: FastAPI):
    app.include_router(router)
