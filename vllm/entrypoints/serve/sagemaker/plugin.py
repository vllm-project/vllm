# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Built-in EndpointPlugin wrapping the AWS SageMaker HTTP integration."""

from argparse import Namespace

from fastapi import FastAPI
from starlette.datastructures import State

from vllm.engine.protocol import EngineClient
from vllm.entrypoints.serve.sagemaker.api_router import (
    attach_router as attach_sagemaker_router,
)
from vllm.entrypoints.serve.sagemaker.api_router import (
    configure_sagemaker_middlewares,
)


class SageMakerEndpointPlugin:  # unref: ignore[unused-class]
    """Built-in endpoint plugin for AWS SageMaker hosting contracts."""

    name = "sagemaker"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:
        attach_sagemaker_router(
            app,
            getattr(app.state, "supported_tasks", ()),
            getattr(app.state, "model_config", None),
        )

    def configure_app(self, app: FastAPI) -> None:
        configure_sagemaker_middlewares(app)

    async def init_state(
        self, engine_client: EngineClient | None, state: State, args: Namespace
    ) -> None:
        return None
