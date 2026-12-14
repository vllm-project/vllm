# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm serve` CLI subcommand."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from vllm.entrypoints.cli.serve import ServeSubcommand, run_headless
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser


class _StopAfterEngineConfig(Exception):
    pass


class _ReachedTarget(Exception):
    pass


def _parse_serve_args(*argv: str) -> argparse.Namespace:
    return make_arg_parser(FlexibleArgumentParser()).parse_args(list(argv))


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


@pytest.mark.parametrize(
    "argv",
    [
        ("--api-server-count", "2"),
        ("--data-parallel-size", "2"),
        (
            "--data-parallel-size",
            "4",
            "--data-parallel-size-local",
            "2",
            "--data-parallel-hybrid-lb",
        ),
    ],
)
def test_responses_api_store_rejected_with_multiple_api_servers(
    monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
):
    """Responses API store is process-local and must fail fast when >1 API server."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", "1")
    args = _parse_serve_args(*argv)

    with (
        patch(
            "vllm.entrypoints.cli.serve.setup_multiprocess_prometheus",
            side_effect=AssertionError("should fail before prometheus setup"),
        ),
        patch(
            "vllm.entrypoints.cli.serve.setup_server",
            side_effect=AssertionError("should fail before binding sockets"),
        ),
        pytest.raises(
            ValueError,
            match=(
                r"VLLM_ENABLE_RESPONSES_API_STORE.*api_server_count > 1"
                r".*--api-server-count 1"
            ),
        ),
    ):
        ServeSubcommand.cmd(args)


@pytest.mark.parametrize(
    ("argv", "store_env", "target"),
    [
        (("--data-parallel-size", "2", "--api-server-count", "1"), "1", "run_server"),
        (("--data-parallel-size", "2", "--headless"), "1", "run_headless"),
        (("--data-parallel-size", "2"), "0", "setup_multiprocess_prometheus"),
    ],
)
def test_responses_api_store_allowed_without_multiple_api_servers(
    monkeypatch: pytest.MonkeyPatch,
    argv: tuple[str, ...],
    store_env: str,
    target: str,
):
    """Single API server, headless mode, or disabled store is not rejected."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "0")
    monkeypatch.setenv("VLLM_ENABLE_RESPONSES_API_STORE", store_env)
    args = _parse_serve_args(*argv)

    with (
        patch(
            f"vllm.entrypoints.cli.serve.{target}",
            side_effect=_ReachedTarget,
        ),
        pytest.raises(_ReachedTarget),
    ):
        ServeSubcommand.cmd(args)
