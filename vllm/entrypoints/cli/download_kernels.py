# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `download-kernels` subcommand for the vLLM CLI.

Installs the precompiled kernels that vLLM's dependencies would otherwise
download or compile at startup. Run it after installing or upgrading vLLM:

    vllm download-kernels
"""

import argparse
import subprocess
import sys
import typing
from importlib.util import find_spec

import torch

from vllm.entrypoints.cli.types import CLISubcommand
from vllm.logger import init_logger

if typing.TYPE_CHECKING:
    from vllm.utils.argparse_utils import FlexibleArgumentParser
else:
    FlexibleArgumentParser = argparse.ArgumentParser

logger = init_logger(__name__)


def _download_flashinfer_kernels(dry_run: bool) -> int:
    if torch.version.cuda is None:
        logger.warning(
            "No kernels to install: PyTorch %s is not a CUDA build. To set up for "
            "NVIDIA GPUs, recreate the virtual environment and install vLLM with an "
            "explicit CUDA `--torch-backend`; `auto` needs the NVIDIA driver.",
            torch.__version__,
        )
        return 0
    if find_spec("flashinfer") is None:
        logger.info("FlashInfer is not installed; skipping its kernels.")
        return 0
    from vllm.utils.flashinfer import has_flashinfer_jit_cache_wheels

    cmd = [sys.executable, "-m", "flashinfer"]
    if has_flashinfer_jit_cache_wheels():
        cmd.append("download-kernels")
    else:
        logger.info(
            "FlashInfer does not publish flashinfer-jit-cache for this CUDA "
            "version; installing flashinfer-cubin only."
        )
        cmd.append("install-cubin-wheel")
    if dry_run:
        cmd.append("--dry-run")
    return subprocess.run(cmd, check=False).returncode


class DownloadKernelsSubcommand(CLISubcommand):
    """The `download-kernels` subcommand for the vLLM CLI."""

    name = "download-kernels"

    @staticmethod
    def add_cli_args(parser: FlexibleArgumentParser) -> FlexibleArgumentParser:
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the install commands without running them.",
        )
        return parser

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        sys.exit(_download_flashinfer_kernels(args.dry_run))

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        parser = subparsers.add_parser(
            self.name,
            help="Install precompiled kernels for faster startup.",
            description=(
                "Install the precompiled kernels that vLLM's dependencies would "
                "otherwise download or compile at startup. Run it after "
                "installing or upgrading vLLM."
            ),
            usage="vllm download-kernels [--dry-run]",
        )
        return DownloadKernelsSubcommand.add_cli_args(parser)


def cmd_init() -> list[CLISubcommand]:
    return [DownloadKernelsSubcommand()]
