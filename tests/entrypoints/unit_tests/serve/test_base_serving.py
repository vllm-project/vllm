# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from starlette.requests import Request

from vllm.entrypoints.serve.engine.serving import BaseServing


def _make_request(headers: list[tuple[bytes, bytes]]) -> Request:
    return Request({"type": "http", "headers": headers})


def test_base_request_id_uses_non_empty_header():
    req = _make_request([(b"x-request-id", b"req-123")])
    assert BaseServing._base_request_id(req) == "req-123"


@pytest.mark.parametrize("header_value", [b"", b"   ", b"\t\n"])
def test_base_request_id_ignores_empty_or_whitespace_header(header_value: bytes):
    req = _make_request([(b"x-request-id", header_value)])

    req_id_1 = BaseServing._base_request_id(req)
    req_id_2 = BaseServing._base_request_id(req)

    assert req_id_1
    assert req_id_2
    assert req_id_1 != req_id_2
    assert BaseServing._base_request_id(req, default="fallback-id") == "fallback-id"


def test_base_request_id_missing_header_or_none_request():
    req = _make_request([])
    assert BaseServing._base_request_id(req, default="default-1") == "default-1"
    assert BaseServing._base_request_id(None, default="default-2") == "default-2"
    assert BaseServing._base_request_id(None)
