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
    sagemaker_standards_bootstrap,
)


class SageMakerEndpointPlugin:
    """Built-in endpoint plugin for AWS SageMaker hosting contracts.

    Registers `/ping`, `/invocations`, and runtime LoRA `/adapters` aliases in
    `attach_router`, and runs `sagemaker_standards_bootstrap` in
    `configure_app` after core middleware has been installed.
    """

    name = "sagemaker"
    required_tasks = None

    def attach_router(self, app: FastAPI) -> None:
        supported_tasks = getattr(app.state, "supported_tasks", ())
        model_config = getattr(app.state, "model_config", None)
        attach_sagemaker_router(app, supported_tasks, model_config)

    def configure_app(self, app: FastAPI) -> None:
        bootstrapped = sagemaker_standards_bootstrap(app)
        if bootstrapped is not app:
            raise TypeError(
                "sagemaker_standards_bootstrap() must configure the FastAPI app "
                "in place rather than returning a different instance."
            )

    async def init_state(
        self, engine_client: EngineClient | None, state: State, args: Namespace
    ) -> None:
        return None
