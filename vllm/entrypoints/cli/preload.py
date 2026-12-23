# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `preload` subcommand for the vLLM CLI.

Starts a lightweight zero-CUDA `WeightVault` process that holds VMM/memfd file
descriptors across engine restarts so engines using `--enable-weight-vault`
map post-processed weights zero-copy without reloading from disk.
"""

import argparse
import signal
import sys
import threading
import typing

from vllm.entrypoints.cli.types import CLISubcommand
from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG
from vllm.logger import init_logger

if typing.TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser

logger = init_logger(__name__)


class PreloadSubcommand(CLISubcommand):
    """The `preload` subcommand for the vLLM CLI."""

    name = "preload"

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser) -> None:
        parser.add_argument(
            "--weight-cache-socket-dir",
            type=str,
            default=None,
            help="Directory for the WeightVault Unix socket (default: tempdir).",
        )

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        from vllm.preload.daemon import WeightVault

        shutdown_event = threading.Event()
        exit_code = 0

        def _on_signal(signum, frame):
            nonlocal exit_code
            exit_code = 128 + signum
            shutdown_event.set()

        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)

        with WeightVault(socket_dir=args.weight_cache_socket_dir) as vault:
            logger.info_once(
                "===== Weight Vault READY: serving on %s =====",
                vault.socket_path,
            )
            shutdown_event.wait()
        sys.exit(exit_code)

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        preload_parser = subparsers.add_parser(
            self.name,
            help="Run the zero-CUDA WeightVault keepalive server for fast restarts.",
            description="Run a zero-CUDA WeightVault that retains VMM weight "
            "allocations across engine restarts.",
            usage="vllm preload [options]",
        )
        self.add_cli_args(preload_parser)
        preload_parser.epilog = VLLM_SUBCMD_PARSER_EPILOG.format(subcmd=self.name)
        return preload_parser


def cmd_init() -> list[CLISubcommand]:
    return [PreloadSubcommand()]
