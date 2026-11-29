# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from fastapi.testclient import TestClient

from vllm.entrypoints.common.cli_args import FrontendArgs
from vllm.entrypoints.launchers.app import build_app

CACHE_PATHS = ("/reset_prefix_cache", "/reset_mm_cache", "/reset_encoder_cache")


@pytest.mark.parametrize("root_path", ["", "/proxy"])
@pytest.mark.parametrize(
    "task,enabled,dev_mode",
    [
        ("generate", False, "0"),
        ("embed", False, "0"),
        ("render", True, "0"),
        ("render", False, "1"),
    ],
)
def test_absent_cache_reset_routes_return_404(
    root_path, task, enabled, dev_mode, monkeypatch
):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", dev_mode)
    app = build_app(
        FrontendArgs(
            enable_cache_reset=enabled, api_key=["secret"], root_path=root_path
        ),
        supported_tasks=(task,),
    )
    client = TestClient(app, root_path=root_path)
    for path in CACHE_PATHS:
        for headers in (
            {},
            {"Authorization": "Bearer wrong"},
            {"Authorization": "Bearer secret"},
        ):
            response = client.post(root_path + path, headers=headers)
            assert response.status_code == 404


@pytest.mark.parametrize(
    "enabled,dev_mode", [(False, "0"), (True, "0"), (True, "1"), (False, "1")]
)
@pytest.mark.parametrize("task", ["generate", "embed", "render"])
def test_cache_reset_routes_are_independently_enabled(
    enabled, dev_mode, task, monkeypatch
):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", dev_mode)
    app = build_app(FrontendArgs(enable_cache_reset=enabled), supported_tasks=(task,))
    paths = [route.path for route in app.routes]
    cache_reset_enabled = task != "render" and (enabled or dev_mode == "1")
    for path in CACHE_PATHS:
        assert paths.count(path) == int(cache_reset_enabled)
    assert ("/collective_rpc" in paths) == (dev_mode == "1")
    assert ("/sleep" in paths) == (dev_mode == "1")
    assert ("/server_info" in paths) == (dev_mode == "1")


@pytest.mark.parametrize("root_path", ["", "/proxy"])
@pytest.mark.parametrize("enabled,dev_mode", [(True, "0"), (False, "1"), (True, "1")])
def test_cache_reset_requires_api_key_before_calling_engine(
    root_path, enabled, dev_mode, monkeypatch
):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", dev_mode)
    app = build_app(
        FrontendArgs(
            enable_cache_reset=enabled, api_key=["secret"], root_path=root_path
        ),
        supported_tasks=("generate",),
    )
    client = TestClient(app, root_path=root_path)
    for path in CACHE_PATHS:
        for headers in ({}, {"Authorization": "Bearer wrong"}):
            assert client.post(root_path + path, headers=headers).status_code == 401
