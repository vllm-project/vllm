# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `preload` subcommand for the vLLM CLI.

Starts a lightweight zero-CUDA `WeightVault` process that holds VMM POSIX file
descriptors deposited by engines running with `--load-format ipc_cache`, so
restarting engines can map post-processed weights zero-copy without reloading
from disk.
"""

import argparse
import signal
import sys
import threading
import typing

from fastapi import FastAPI
from fastapi.responses import Response

from vllm.entrypoints.cli.types import CLISubcommand
from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG
from vllm.logger import init_logger

if typing.TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser

logger = init_logger(__name__)


def _start_health_server(
    host: str, port: int, ready: threading.Event
) -> tuple[typing.Any, threading.Thread]:
    import uvicorn

    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @app.get("/health", include_in_schema=False)
    @app.get("/ready", include_in_schema=False)
    async def health() -> Response:
        return Response(status_code=200 if ready.is_set() else 503)

    server = uvicorn.Server(
        uvicorn.Config(app, host=host, port=port, log_level="error", access_log=False)
    )
    thread = threading.Thread(
        target=server.run, name="vllm-weight-vault-health", daemon=True
    )
    thread.start()
    return server, thread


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
        parser.add_argument(
            "--weight-cache-health-host",
            type=str,
            default="127.0.0.1",
            help="Host for the /health and /ready endpoints (default: 127.0.0.1).",
        )
        parser.add_argument(
            "--weight-cache-health-port",
            type=int,
            default=None,
            help="Port for the /health and /ready endpoints; disabled by default.",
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

        ready = threading.Event()
        health_server = None
        health_thread = None
        try:
            with WeightVault(socket_dir=args.weight_cache_socket_dir) as vault:
                ready.set()
                if args.weight_cache_health_port is not None:
                    health_server, health_thread = _start_health_server(
                        args.weight_cache_health_host,
                        args.weight_cache_health_port,
                        ready,
                    )
                logger.info_once(
                    "===== Weight Vault READY: serving on %s =====",
                    vault.socket_path,
                )
                shutdown_event.wait()
        finally:
            ready.clear()
            if health_server is not None:
                health_server.should_exit = True
            if health_thread is not None:
                health_thread.join()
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
