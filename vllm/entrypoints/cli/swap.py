# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import typing

from vllm.entrypoints.cli.types import CLISubcommand

if typing.TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser

DESCRIPTION = """Serve several models from one OpenAI-compatible endpoint,
loading each on first use and putting models to sleep to make room for the
requested one. See https://docs.vllm.ai/en/latest/features/model_swap/."""


class SwapSubcommand(CLISubcommand):
    """The `swap` subcommand for the vLLM CLI."""

    name = "swap"

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        import uvloop

        from vllm.entrypoints.launchers.swap_supervisor import run_swap_supervisor

        uvloop.run(run_swap_supervisor(args))

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        parser = subparsers.add_parser(
            self.name,
            help="Serve several models from one endpoint, swapping them on demand.",
            description=DESCRIPTION,
            usage="vllm swap <config.yaml> [options]",
        )
        parser.add_argument("config", help="YAML file listing the models to serve.")
        parser.add_argument("--host", default=None, help="Host name.")
        parser.add_argument("--port", type=int, default=8000, help="Port number.")
        parser.add_argument(
            "--api-key",
            nargs="*",
            default=None,
            help="If provided, the server will require one of these keys to be "
            "presented in the header.",
        )
        parser.add_argument(
            "--uvicorn-log-level",
            default="info",
            choices=["critical", "debug", "error", "info", "trace", "warning"],
            help="Log level for uvicorn.",
        )
        return parser


def cmd_init() -> list[CLISubcommand]:
    return [SwapSubcommand()]
