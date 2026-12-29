# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import Request
from starlette.responses import JSONResponse

from vllm.logger import init_logger

from ..error_response import create_error_response

logger = init_logger(__name__)


async def exception_handler(req: Request, exc: Exception):
    if req.app.state.args.log_error_stack:
        logger.error(
            "Exception caught. Request id: %s",
            req.state.request_metadata.request_id
            if hasattr(req.state, "request_metadata")
            else None,
        )

    err = create_error_response(exc)
    return JSONResponse(err.model_dump(), status_code=err.error.code)


async def unhandled_exception_handler(req: Request, exc: Exception):
    """Starlette re-raises an unhandled exception after sending the response, so
    Uvicorn closes the connection. Announce it, or a client that pools connections
    can lose its next request."""
    response = await exception_handler(req, exc)
    response.headers["Connection"] = "close"
    return response
