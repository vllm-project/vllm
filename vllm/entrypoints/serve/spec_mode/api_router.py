# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""POST /v1/spec_mode: the runtime spec-mode switch (vllm/v1/spec_decode/spec_mode.py).
Registered only on a server armed with VLLM_SPEC_MODE_SWITCH=1 (or VLLM_SPEC_MODE_FILE)."""

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from vllm.logger import init_logger

logger = init_logger(__name__)

router = APIRouter()


class SpecModeRequest(BaseModel):
    mode: str
    acceptance_length: float | None = None


@router.post("/v1/spec_mode")
async def set_spec_mode(body: SpecModeRequest, raw_request: Request):
    """Switch every engine (all DP ranks) and every worker between synthetic and
    standard rejection sampling at a step boundary. Returns after every rank acked:
    {"mode", "acceptance_length", "acks": ["SPEC-MODE switched to ... rank=<r>", ...]}."""
    client = raw_request.app.state.engine_client
    try:
        acks = await client.set_spec_mode(body.mode, body.acceptance_length)
    except Exception as e:
        logger.exception("SPEC-MODE switch failed")
        return JSONResponse(status_code=400, content={"error": repr(e)})
    return JSONResponse(
        content={
            "mode": body.mode,
            "acceptance_length": body.acceptance_length,
            "acks": acks,
        }
    )


def attach_router(app: FastAPI):
    app.include_router(router)
