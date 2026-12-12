# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.responses import JSONResponse, Response

from vllm import envs
from vllm.entrypoints.openai.models.api_router import models
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.lora.protocol import (
    LoadLoRAAdapterRequest,
    UnloadLoRAAdapterRequest,
)
from vllm.entrypoints.serve.utils.api_utils import validate_json_request
from vllm.logger import init_logger

logger = init_logger(__name__)
router = APIRouter()


@router.post("/v1/load_lora_adapter", dependencies=[Depends(validate_json_request)])
async def load_lora_adapter(request: LoadLoRAAdapterRequest, raw_request: Request):
    """Handle POST /v1/load_lora_adapter: load a LoRA adapter into the
    serving engine."""
    handler: OpenAIServingModels = models(raw_request)
    response = await handler.load_lora_adapter(request)
    if isinstance(response, ErrorResponse):
        return JSONResponse(
            content=response.model_dump(), status_code=response.error.code
        )

    return Response(status_code=200, content=response)


@router.post("/v1/unload_lora_adapter", dependencies=[Depends(validate_json_request)])
async def unload_lora_adapter(request: UnloadLoRAAdapterRequest, raw_request: Request):
    """Handle POST /v1/unload_lora_adapter: unload a LoRA adapter from
    the serving engine."""
    handler: OpenAIServingModels = models(raw_request)
    response = await handler.unload_lora_adapter(request)
    if isinstance(response, ErrorResponse):
        return JSONResponse(
            content=response.model_dump(), status_code=response.error.code
        )

    return Response(status_code=200, content=response)


def attach_router(app: FastAPI):
    """Attach the LoRA adapter load/unload endpoints to the API server.

    Does nothing when dynamic LoRA updating is disabled.
    """
    if not envs.VLLM_ALLOW_RUNTIME_LORA_UPDATING:
        return
    logger.warning(
        "LoRA dynamic loading & unloading is enabled in the API server. "
        "This should ONLY be used for local development!"
    )
    app.include_router(router)
