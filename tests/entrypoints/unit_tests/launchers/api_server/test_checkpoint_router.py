# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

import pytest
from fastapi import FastAPI

from vllm.entrypoints.launchers.api_server.routers import register_api_routers
from vllm.tasks import POOLING_TASKS

CHECKPOINT_ROUTES = {
    ("/checkpoint/prepare", "POST"),
    ("/checkpoint/restore", "POST"),
    ("/checkpoint/status", "GET"),
}


class _ModelConfig:
    def __init__(self, enable_sleep_mode: bool) -> None:
        self.enable_sleep_mode = enable_sleep_mode
        self.hf_config = Namespace(num_labels=1)

    def get_pooling_task(self, supported_tasks):
        return next((t for t in supported_tasks if t in POOLING_TASKS), None)


def _routes(
    supported_tasks: tuple[str, ...], enable_sleep_mode: bool = True
) -> set[tuple[str, str]]:
    app = FastAPI()
    args = Namespace()
    app.state.args = args
    register_api_routers(
        args,
        app,
        supported_tasks=supported_tasks,
        model_config=_ModelConfig(enable_sleep_mode),
    )
    return {
        (path, method.upper())
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }


@pytest.mark.parametrize("task", sorted(POOLING_TASKS))
def test_checkpoint_routes_mounted_for_pooling_tasks(task):
    assert CHECKPOINT_ROUTES <= _routes((task,))


@pytest.mark.parametrize("task", sorted(POOLING_TASKS))
def test_checkpoint_routes_require_sleep_mode(task):
    assert not CHECKPOINT_ROUTES & _routes((task,), enable_sleep_mode=False)
