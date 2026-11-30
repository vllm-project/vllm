# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The minimal example API server's app state satisfies serve_http's contract."""

import importlib.util
from argparse import Namespace
from pathlib import Path

import pytest

_EXAMPLE = (
    Path(__file__).parents[3] / "examples" / "applications" / "api_server" / "server.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("example_api_server", _EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_example_app():
    module = _load_example()
    return module.init_app(Namespace(root_path=None), llm_engine=object())


@pytest.mark.asyncio
async def test_example_state_satisfies_serve_http():
    app = await _init_example_app()

    assert app.state.keep_alive_on_engine_death is False


@pytest.mark.asyncio
async def test_example_preserves_deprecated_keep_alive_env(monkeypatch):
    monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "1")

    app = await _init_example_app()

    assert app.state.keep_alive_on_engine_death is True
