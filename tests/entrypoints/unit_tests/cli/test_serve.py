# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm serve` CLI subcommand."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from vllm.entrypoints.cli.serve import (
    ServeSubcommand,
    run_headless,
    run_multi_api_server,
)


def _make_serve_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        headless=False,
        grpc=False,
        api_server_count=None,
        data_parallel_size=1,
        data_parallel_size_local=None,
        data_parallel_rank=None,
        data_parallel_start_rank=None,
        data_parallel_external_lb=False,
        data_parallel_hybrid_lb=False,
        data_parallel_multi_port_external_lb=False,
        enable_elastic_ep=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class _StopAfterEngineConfig(Exception):
    pass


def test_headless_imports_reasoning_parser_plugin_before_engine_config():
    plugin_path = "/tmp/custom_reasoning_parser.py"
    args = argparse.Namespace(
        api_server_count=0,
        reasoning_parser_plugin=plugin_path,
    )
    engine_args = MagicMock()

    with (
        patch(
            "vllm.entrypoints.cli.serve.vllm.AsyncEngineArgs.from_cli_args",
            return_value=engine_args,
        ),
        patch(
            "vllm.reasoning.ReasoningParserManager.import_reasoning_parser"
        ) as import_plugin,
    ):

        def create_engine_config(**kwargs):
            import_plugin.assert_called_once_with(plugin_path)
            raise _StopAfterEngineConfig

        engine_args.create_engine_config.side_effect = create_engine_config

        with pytest.raises(_StopAfterEngineConfig):
            run_headless(args)


def test_multi_api_server_rejects_responses_api_store(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    args = _make_serve_args(api_server_count=2)

    with pytest.raises(ValueError, match="VLLM_ENABLE_RESPONSES_API_STORE"):
        run_multi_api_server(args)


def test_serve_dp_default_api_server_count_rejects_responses_api_store(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    args = _make_serve_args(data_parallel_size=2, api_server_count=None)

    with pytest.raises(ValueError, match="VLLM_ENABLE_RESPONSES_API_STORE"):
        ServeSubcommand.cmd(args)


def test_serve_dp_single_api_server_allows_responses_api_store(monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    args = _make_serve_args(data_parallel_size=2, api_server_count=1)

    with (
        patch(
            "vllm.entrypoints.cli.serve.run_server", return_value="coro"
        ) as mock_run_server,
        patch("vllm.entrypoints.cli.serve.uvloop.run") as mock_uvloop_run,
    ):
        ServeSubcommand.cmd(args)

    mock_run_server.assert_called_once_with(args)
    mock_uvloop_run.assert_called_once_with("coro")
