# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse

from vllm.benchmarks.draft_coverage import add_cli_args, main
from vllm.entrypoints.cli.benchmark.base import BenchmarkSubcommandBase
from vllm.utils.argparse_utils import FlexibleArgumentParser


class BenchmarkDraftCoverageSubcommand(BenchmarkSubcommandBase):
    """The `draft-coverage` subcommand for `vllm bench`."""

    name = "draft-coverage"
    help = "Check whether an EAGLE-3 draft vocabulary can draft your languages."

    @classmethod
    def add_cli_args(cls, parser: FlexibleArgumentParser) -> None:
        add_cli_args(parser)

    @staticmethod
    def cmd(args: argparse.Namespace) -> None:
        main(args)
