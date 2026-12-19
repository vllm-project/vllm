# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import warnings
from argparse import Namespace

from fastapi import FastAPI

from vllm.config import ModelConfig
from vllm.entrypoints.serve.exception_handling.register import init_exception_handler
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware
from vllm.plugins.endpoint_plugins.interface import (
    attach_endpoint_plugins,
    configure_endpoint_plugins_app,
)
from vllm.tasks import FALLBACK_SUPPORTED_TASKS, SupportedTask

from .api_server.routers import register_api_routers
from .utils.server_utils import lifespan


def build_app(
    args: Namespace,
    supported_tasks: tuple["SupportedTask", ...] | None = None,
    model_config: ModelConfig | None = None,
) -> FastAPI:
    if supported_tasks is None:
        warnings.warn(
            "The 'supported_tasks' parameter was not provided to "
            "build_app and will be required in a future version. "
            "Defaulting to ('generate',).",
            DeprecationWarning,
            stacklevel=2,
        )
        supported_tasks = FALLBACK_SUPPORTED_TASKS

    if args.disable_fastapi_docs:
        app = FastAPI(
            openapi_url=None, docs_url=None, redoc_url=None, lifespan=lifespan
        )
    elif args.enable_offline_docs:
        app = FastAPI(docs_url=None, redoc_url=None, lifespan=lifespan)
    else:
        app = FastAPI(lifespan=lifespan)
    app.state.args = args
    app.state.supported_tasks = supported_tasks
    app.state.model_config = model_config
    app.root_path = args.root_path

    register_api_routers(args, app, supported_tasks, model_config)

    # Endpoint plugin route registration runs after core routers so plugins can
    # inspect and override them via unified route reconciliation. This runs
    # even for the CPU only render server. A plugin eligible for the `render`
    # task still gets its routes registered and receives `engine_client=None`
    # at Phase B (see `init_endpoint_plugins_state`).
    attach_endpoint_plugins(app, supported_tasks, include_builtins=True)

    init_exception_handler(app)
    init_entrypoints_middleware(args, app, supported_tasks)
    # Post-middleware app configuration (middleware/app hooks only; routes are
    # immutable after attach_endpoint_plugins).
    configure_endpoint_plugins_app(app)
    return app
