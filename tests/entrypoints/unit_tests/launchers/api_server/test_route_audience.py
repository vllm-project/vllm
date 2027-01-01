# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from argparse import Namespace
from typing import get_args

import pytest
from fastapi import FastAPI
from starlette.routing import Mount, Route, WebSocketRoute
from transformers import BertConfig

from tests.config_utils import create_test_model_config
from tests.utils import create_new_process_for_each_test
from vllm.config import ModelConfig, ProfilerConfig
from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.launchers.api_server.route_audience import (
    RouteAudience,
    get_route_audience,
    validate_route_audiences,
)
from vllm.entrypoints.launchers.app import build_app
from vllm.tasks import POOLING_TASKS, SupportedTask


def _inventory(app: FastAPI) -> dict[tuple[str, str], RouteAudience]:
    validate_route_audiences(app)
    routes = {}
    for route in app.routes:
        if isinstance(route, Mount):
            method = "MOUNT"
        elif isinstance(route, WebSocketRoute):
            method = "WS"
        else:
            assert isinstance(route, Route) and route.methods
            method = " ".join(sorted(route.methods))
        key = method, route.path
        assert key not in routes
        routes[key] = get_route_audience(route)
    return routes


def test_docs_preserve_generate_schema_and_disabled_routes():
    args = Namespace(**vars(FrontendArgs()))
    app = build_app(args, ("generate",))
    routes = _inventory(app)
    schema = app.openapi()
    docs = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    for path in docs:
        assert routes.pop(("GET HEAD", path)) == RouteAudience.PUBLIC
    assert routes["POST", "/inference/v1/generate"] == RouteAudience.SERVICE
    assert "/inference/v1/generate" not in schema["paths"]

    args.disable_fastapi_docs = True
    disabled = build_app(args, ("generate",))
    assert _inventory(disabled) == routes
    assert disabled.openapi() == schema

    args.disable_fastapi_docs = False
    args.enable_offline_docs = True
    offline = build_app(args, ("generate",))
    assert _inventory(offline) == routes | {
        ("GET HEAD", "/openapi.json"): RouteAudience.PUBLIC,
        ("MOUNT", "/static"): RouteAudience.PUBLIC,
        ("GET", "/docs"): RouteAudience.PUBLIC,
        ("GET", "/docs/oauth2-redirect"): RouteAudience.PUBLIC,
    }
    assert offline.openapi() == schema


def _pooling_config_with_sleep_mode() -> ModelConfig:
    config = create_test_model_config(
        BertConfig(architectures=["BertModel"]), runner="pooling"
    )
    config.enable_sleep_mode = True
    return config


@pytest.mark.parametrize("task", get_args(SupportedTask))
def test_task_routes(task):
    args = Namespace(**vars(FrontendArgs()))
    model_config = _pooling_config_with_sleep_mode() if task in POOLING_TASKS else None
    args.tokens_only = task == "generate"
    routes = _inventory(build_app(args, (task,), model_config))
    if args.tokens_only:
        assert routes["POST", "/abort_requests"] == RouteAudience.SERVICE
    elif task == "render":
        assert routes["POST", "/v1/chat/completions/render"] == RouteAudience.SERVICE
        assert ("POST", "/inference/v1/generate") not in routes
    elif task == "realtime":
        assert routes["WS", "/v1/realtime"] == RouteAudience.PUBLIC
    elif task == "transcription":
        assert routes["POST", "/v1/audio/transcriptions"] == RouteAudience.PUBLIC
    else:
        assert routes["POST", "/pooling"] == RouteAudience.PUBLIC
        assert routes["GET", "/checkpoint/status"] == RouteAudience.OPERATOR


# LoRA registration modifies a process-global router.
@create_new_process_for_each_test()
def test_enabled_route_inventory():
    os.environ.update(
        VLLM_SERVER_DEV_MODE="1",
        VLLM_ALLOW_RUNTIME_LORA_UPDATING="1",
        VLLM_ENABLE_COHERE_API="1",
    )
    args = Namespace(
        **vars(FrontendArgs(tokens_only=True, enable_tokenizer_info_endpoint=True))
    )
    args.enable_fault_tolerance = True
    args.profiler_config = ProfilerConfig(profiler="cuda")
    tasks = ("generate", "transcription", "realtime", "embed", "classify")
    app = build_app(args, tasks, _pooling_config_with_sleep_mode())

    groups = {
        (RouteAudience.PUBLIC, "GET HEAD"): """
            /openapi.json /docs /docs/oauth2-redirect /redoc
        """,
        (RouteAudience.PUBLIC, "GET"): "/v1/models /v1/responses/{response_id}",
        (RouteAudience.PUBLIC, "WS"): "/v1/realtime",
        (RouteAudience.PUBLIC, "POST"): """
            /tokenize /detokenize /v1/systemone /v1/decisions /invocations
            /v1/chat/completions /v1/chat/completions/batch /v1/completions
            /v1/responses /v1/responses/{response_id}/cancel /v1/messages
            /v1/messages/count_tokens /generative_scoring /cohere/v2/chat
            /v1/audio/transcriptions /v1/audio/translations /pooling /classify
            /v1/embeddings /v2/embed /score /v1/score /rerank /v1/rerank /v2/rerank
        """,
        (RouteAudience.HEALTH, "GET"): "/version /health /health_generate /ping",
        (RouteAudience.HEALTH, "POST"): "/ping",
        (RouteAudience.SERVICE, "MOUNT"): "/metrics",
        (RouteAudience.SERVICE, "GET"): """
            /load /metrics /kv_event_sources /tokenizer_info
            /inference/v1/render_fingerprint
        """,
        (RouteAudience.SERVICE, "POST"): """
            /v1/chat/completions/render /v1/messages/render /v1/completions/render
            /v1/responses/render /v1/chat/completions/derender
            /v1/completions/derender /cohere/v2/chat/render /inference/v1/generate
            /inference/v1/abort_requests
        """,
        (RouteAudience.OPERATOR, "GET"): """
            /checkpoint/status /v1/fault_tolerance/status /is_paused /weight_info
            /get_world_size
        """,
        (RouteAudience.OPERATOR, "DELETE"): "/adapters/{adapter_name}",
        (RouteAudience.OPERATOR, "POST"): """
            /adapters /v1/load_lora_adapter /v1/unload_lora_adapter /start_profile
            /stop_profile /scale_elastic_ep /is_scaling_elastic_ep /checkpoint/prepare
            /checkpoint/restore /v1/fault_tolerance/apply /pause /resume
            /abort_requests /init_weight_transfer_engine
            /shutdown_weight_transfer_engine /stage_weights /start_weight_update
            /start_draft_weight_update /update_weights /finish_weight_update
            /update_weight_version /weight_checker
        """,
        (RouteAudience.DEV, "GET"): "/server_info /is_sleeping",
        (RouteAudience.DEV, "POST"): """
            /reset_prefix_cache /reset_mm_cache /reset_encoder_cache /collective_rpc
            /sleep /release_kv_cache_memory /wake_up
        """,
    }
    expected = {
        (method, path): audience
        for (audience, method), paths in groups.items()
        for path in paths.split()
    }
    assert _inventory(app) == expected
    assert {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    } == {key for key in expected if key[0] in {"GET", "POST", "DELETE"}}


def test_undeclared_route_is_rejected():
    app = build_app(Namespace(**vars(FrontendArgs())), ())

    @app.get("/undeclared", include_in_schema=False)
    async def undeclared():
        return {}

    with pytest.raises(ValueError, match="/undeclared"):
        validate_route_audiences(app)
