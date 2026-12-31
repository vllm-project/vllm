# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.entrypoints.serve.exception_handling.handlers.http import (
    http_exception_handler,
)
from vllm.exceptions import GracefulHTTPError


@pytest.mark.parametrize("status_code", [400, 429, 499, 599])
def test_http_exception_handler_tolerates_nonstandard_status(status_code: int):
    req = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(args=SimpleNamespace(log_error_stack=False))
        )
    )
    response = asyncio.run(
        http_exception_handler(req, HTTPException(status_code=status_code, detail="no"))
    )
    assert response.status_code == status_code
    assert response.body


@pytest.mark.parametrize("status_code", [400, 429, 499, 599])
def test_graceful_http_error_tolerates_nonstandard_status(status_code: int):
    error = create_error_response(GracefulHTTPError("nope", status_code))
    assert error.error.code == status_code
    assert error.error.type
