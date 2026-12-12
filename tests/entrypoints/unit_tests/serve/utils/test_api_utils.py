# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import json
from typing import Any

import numpy as np
import pytest
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel

from vllm.entrypoints.generate.base.protocol import StreamOptions
from vllm.entrypoints.serve.engine.protocol import ErrorInfo, ErrorResponse
from vllm.entrypoints.serve.utils import api_utils
from vllm.entrypoints.serve.utils.api_utils import (
    get_max_tokens,
    should_include_usage,
)

pytestmark = pytest.mark.skip_global_cleanup


class JsonPayload(BaseModel):
    text: str
    values: dict[int, int]


class NumpyPayload(BaseModel):
    values: Any


@pytest.mark.parametrize("as_model", [False, True])
def test_create_json_response_serializes_numpy(as_model):
    values = np.array([[1.25, -2.5], [0.0, 3.0]], dtype=np.float32)
    result = NumpyPayload(values=values) if as_model else {"values": values}

    response = api_utils.create_json_response(result)

    assert response.status_code == 200
    assert json.loads(response.body) == {"values": values.tolist()}


@pytest.mark.asyncio
async def test_load_aware_call_tracks_json_response_until_completion():
    app = FastAPI()
    app.state.enable_server_load_tracking = True
    app.state.server_load_metrics = 0
    request = Request({"type": "http", "app": app})

    @api_utils.load_aware_call
    async def handler(raw_request: Request):
        return api_utils.create_json_response(JsonPayload(text="ok", values={1: 2}))

    response = await handler(raw_request=request)

    assert app.state.server_load_metrics == 1
    assert response.background is not None
    await response.background()
    assert app.state.server_load_metrics == 0


@pytest.mark.parametrize("container", [None, list, tuple])
def test_create_json_response_serializes_models(container):
    model = JsonPayload(text="测试模型", values={1: 2})
    result = container([model, model]) if container else model
    content = (
        [model.model_dump(), model.model_dump()] if container else model.model_dump()
    )

    response = api_utils.create_json_response(result)

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert int(response.headers["content-length"]) == len(response.body)
    assert json.loads(response.body) == json.loads(JSONResponse(content=content).body)


def test_create_json_response_serializes_empty_list():
    response = api_utils.create_json_response([])

    assert response.status_code == 200
    assert response.body == b"[]"


@pytest.mark.parametrize("multiple", [False, True])
def test_create_json_response_preserves_large_integers(multiple):
    model = JsonPayload(text="opaque identifier", values={1: 2**80})

    response = api_utils.create_json_response([model] if multiple else model)

    data = json.loads(response.body)
    item = data[0] if multiple else data
    assert response.status_code == 200
    assert item["values"]["1"] == 2**80


@pytest.mark.parametrize("value", [1, 2**80])
def test_create_json_response_preserves_custom_status(value):
    model = JsonPayload(text="created", values={1: value})

    response = api_utils.create_json_response(model, status_code=201)

    assert response.status_code == 201
    assert json.loads(response.body)["values"]["1"] == value


def test_create_json_response_preserves_error_status():
    error = ErrorResponse(
        error=ErrorInfo(message="invalid prompt", type="BadRequestError", code=400)
    )

    response = api_utils.create_json_response(error)

    assert response.status_code == 400
    assert json.loads(response.body) == error.model_dump()


@pytest.mark.asyncio
async def test_with_cancellation_disconnect_skips_response_validation():
    """A disconnect must cancel the handler without a response_model 500."""
    app = FastAPI()
    started = asyncio.Event()
    cancelled = asyncio.Event()

    @app.post("/", response_model=str)
    @api_utils.with_cancellation
    async def handler(body: dict, raw_request: Request):
        started.set()
        try:
            await asyncio.Future()
        finally:
            cancelled.set()

    messages = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": b"{}", "more_body": False}
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=5)
    assert messages[0]["status"] == 200
    assert messages[1]["body"] == b""
    await asyncio.wait_for(cancelled.wait(), timeout=5)


@pytest.mark.parametrize(
    ("stream_options", "expected"),
    [
        (None, (True, True)),
        (StreamOptions(include_usage=False), (True, True)),
        (
            StreamOptions(include_usage=False, continuous_usage_stats=False),
            (True, True),
        ),
        (
            StreamOptions(include_usage=True, continuous_usage_stats=False),
            (True, True),
        ),
    ],
)
def test_should_include_usage_force_enables_continuous_usage(stream_options, expected):
    assert should_include_usage(stream_options, True) == expected


class TestGetMaxTokens:
    """Tests for get_max_tokens() to ensure generation_config's max_tokens
    acts as a default when from model author, and as a ceiling when
    explicitly set by the user."""

    def test_default_sampling_params_used_when_no_request_max_tokens(self):
        """When user doesn't specify max_tokens, generation_config default
        should apply."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=None,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 2048

    def test_request_max_tokens_not_capped_by_default_sampling_params(self):
        """When user specifies max_tokens in request, model author's
        generation_config max_tokens must NOT cap it (fixes #34005)."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 5000

    def test_override_max_tokens_caps_request(self):
        """When user explicitly sets max_tokens, it acts as a ceiling."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
            override_max_tokens=2048,
        )
        assert result == 2048

    def test_override_max_tokens_used_as_default(self):
        """When no request max_tokens, override still applies as default."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=None,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
            override_max_tokens=2048,
        )
        assert result == 2048

    def test_max_model_len_still_caps_output(self):
        """max_model_len - input_length is always the hard ceiling."""
        result = get_max_tokens(
            max_model_len=3000,
            max_tokens=5000,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 2900  # 3000 - 100

    def test_request_max_tokens_smaller_than_default(self):
        """When user explicitly requests fewer tokens than gen_config default,
        that should be respected."""
        result = get_max_tokens(
            max_model_len=24000,
            max_tokens=512,
            input_length=100,
            default_sampling_params={"max_tokens": 2048},
        )
        assert result == 512

    def test_input_length_exceeds_max_model_len(self):
        with pytest.raises(
            ValueError,
            match="Input length .* exceeds model's maximum context length .*",
        ):
            get_max_tokens(
                max_model_len=100,
                max_tokens=50,
                input_length=150,
                default_sampling_params={"max_tokens": 2048},
            )


async def _run_asgi_post(app: FastAPI, path: str, body: bytes) -> tuple[int, bytes]:
    sent: list[dict[str, Any]] = []
    body_sent = False

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    await app(scope, receive, send)
    status = sent[0]["status"]
    resp_body = b"".join(m.get("body", b"") for m in sent[1:])
    return status, resp_body


@pytest.mark.asyncio
async def test_fast_json_api_route_uses_pydantic_core_and_preserves_semantics(
    monkeypatch,
):
    """FastJsonAPIRoute decodes JSON via pydantic_core.from_json across
    included routers, preserving >64-bit ints, NaN, and malformed-JSON errors."""
    app = FastAPI()
    router = APIRouter(route_class=api_utils.FastJsonAPIRoute)

    @router.post("/echo")
    async def echo(payload: dict[str, Any], raw_request: Request):
        assert isinstance(raw_request, api_utils.FastJsonRequest)
        return {
            "big_is_int": type(payload["big"]) is int,
            "big_str": str(payload["big"]),
            "len_prompt": len(payload["prompt"]),
            "is_nan": payload["nan"] != payload["nan"],
            "is_pos_inf": payload.get("pos_inf") == float("inf"),
            "is_neg_inf": payload.get("neg_inf") == float("-inf"),
            "surrogate_code": ord(payload["s"]) if "s" in payload else None,
        }

    app.include_router(router)

    calls = 0
    orig_from_json = api_utils.pydantic_core.from_json

    def spy_from_json(raw):
        nonlocal calls
        calls += 1
        return orig_from_json(raw)

    monkeypatch.setattr(api_utils.pydantic_core, "from_json", spy_from_json)

    # Large integer (2**80), large token list, NaN, and +/-Infinity parity.
    raw = (
        f'{{"big": {2**80}, "prompt": {list(range(256))}, '
        '"nan": NaN, "pos_inf": Infinity, "neg_inf": -Infinity}'
    ).encode()
    status, resp_body = await _run_asgi_post(app, "/echo", raw)
    assert status == 200
    assert calls == 1
    assert json.loads(resp_body) == {
        "big_is_int": True,
        "big_str": str(2**80),
        "len_prompt": 256,
        "is_nan": True,
        "is_pos_inf": True,
        "is_neg_inf": True,
        "surrogate_code": None,
    }

    # Malformed JSON falls back to stdlib json.loads for exact FastAPI 422 error.
    bad_status, bad_body = await _run_asgi_post(app, "/echo", b'{"broken":')
    assert bad_status == 422
    assert json.loads(bad_body)["detail"][0]["type"] == "json_invalid"

    # UTF-8 BOM falls back cleanly to stdlib json.loads.
    utf8_bom_body = (
        b"\xef\xbb\xbf" + f'{{"big": {2**80}, "prompt": [1, 2], "nan": NaN}}'.encode()
    )
    utf8_status, utf8_resp = await _run_asgi_post(app, "/echo", utf8_bom_body)
    assert utf8_status == 200
    assert json.loads(utf8_resp)["big_is_int"] is True

    # Non-UTF-8 UTF-16 BOM falls back to stdlib json.loads cleanly.
    utf16_body = f'{{"big": {2**80}, "prompt": [1, 2], "nan": NaN}}'.encode("utf-16")
    utf16_status, utf16_resp = await _run_asgi_post(app, "/echo", utf16_body)
    assert utf16_status == 200
    assert json.loads(utf16_resp)["big_is_int"] is True

    # Lone surrogate (\ud800) falls back to stdlib json.loads without error.
    surr_body = b'{"big": 1, "prompt": [1], "nan": NaN, "s": "\\ud800"}'
    surr_status, surr_resp = await _run_asgi_post(app, "/echo", surr_body)
    assert surr_status == 200
    assert json.loads(surr_resp)["surrogate_code"] == 0xD800


@pytest.mark.asyncio
async def test_fast_json_api_route_preserves_middleware_cached_body():
    """Middleware that pre-reads request.body() must not break FastJsonRequest."""
    app = FastAPI()

    @app.middleware("http")
    async def read_body_first(request: Request, call_next):
        await request.body()
        return await call_next(request)

    router = APIRouter(route_class=api_utils.FastJsonAPIRoute)

    @router.post("/mw")
    async def mw_endpoint(payload: dict[str, Any]):
        return {"ok": payload["x"]}

    app.include_router(router)
    status, resp_body = await _run_asgi_post(app, "/mw", b'{"x": 42}')
    assert status == 200
    assert json.loads(resp_body) == {"ok": 42}


def test_high_payload_routers_use_fast_json_route():
    from vllm.entrypoints.anthropic.api_router import router as anthropic_router
    from vllm.entrypoints.openai.chat_completion.api_router import (
        router as chat_router,
    )
    from vllm.entrypoints.openai.completion.api_router import (
        router as completion_router,
    )
    from vllm.entrypoints.openai.responses.api_router import (
        router as responses_router,
    )
    from vllm.entrypoints.pooling.classify.api_router import (
        router as classify_router,
    )
    from vllm.entrypoints.pooling.embed.api_router import router as embed_router
    from vllm.entrypoints.pooling.pooling.api_router import (
        router as pooling_router,
    )
    from vllm.entrypoints.pooling.scoring.api_router import (
        router as scoring_router,
    )
    from vllm.entrypoints.pooling.token_embed.api_router import (
        router as token_embed_router,
    )
    from vllm.entrypoints.scale_out.render.api_router import (
        router as render_router,
    )
    from vllm.entrypoints.scale_out.token_in_token_out.api_router import abort_router
    from vllm.entrypoints.scale_out.token_in_token_out.api_router import (
        router as generate_router,
    )
    from vllm.entrypoints.serve.tokenize.api_router import (
        router as tokenize_router,
    )

    for router in (
        anthropic_router,
        chat_router,
        completion_router,
        responses_router,
        render_router,
        generate_router,
        tokenize_router,
        embed_router,
        pooling_router,
        scoring_router,
        classify_router,
        token_embed_router,
    ):
        assert router.route_class is api_utils.FastJsonAPIRoute
    assert abort_router.route_class is APIRoute


def test_generate_route_uses_fast_json_for_long_token_ids(monkeypatch):
    from vllm.entrypoints.scale_out.token_in_token_out.api_router import router
    from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
        GenerateRequest,
        GenerateResponseBase,
    )

    parsed_token_ids = []
    from_json = api_utils.pydantic_core.from_json

    def record_token_ids(body):
        parsed = from_json(body)
        parsed_token_ids.append(parsed["token_ids"])
        return parsed

    monkeypatch.setattr(api_utils.pydantic_core, "from_json", record_token_ids)

    class EchoTokens:
        async def serve_tokens(self, request: GenerateRequest, raw_request: Request):
            return GenerateResponseBase(prompt_token_ids=request.token_ids)

    app = FastAPI()
    app.state.serving_tokens = EchoTokens()
    app.include_router(router)

    token_ids = list(range(32 * 1024))
    response = TestClient(app).post(
        "/inference/v1/generate",
        json={"token_ids": token_ids, "sampling_params": {"max_tokens": 1}},
    )

    assert response.status_code == 200
    assert response.json()["prompt_token_ids"] == token_ids
    assert parsed_token_ids == [token_ids]
