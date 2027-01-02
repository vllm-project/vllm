# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CLI entrypoints of vLLM.

Note that all future modules must be lazily loaded within main
to avoid certain eager import breakage."""

import argparse
import importlib.metadata
import sys
from functools import partial
from importlib import import_module
from importlib.util import find_spec

from vllm.entrypoints.cli.registry import CLI_COMMANDS
from vllm.logger import configure_logging_from_args, init_logger

logger = init_logger(__name__)


def maybe_run_omni() -> bool:
    # If `--omni` arg is passed to the CLI, delegate to vLLM Omni's entrypoint handling
    if "--omni" not in sys.argv:
        return False

    # NOTE: Check the spec instead of importing directly here, since things could
    # fail with ImportError due to mismatched versions if things are moved around.
    spec = find_spec("vllm_omni")
    if spec is None:
        logger.error(
            "--omni flag requires a valid instance of vllm-omni to be installed."
        )
        sys.exit(1)

    from vllm_omni.entrypoints.cli.main import main as omni_main

    logger.info("Delegating entrypoint handling to vllm-omni")
    omni_main()

    return True


class _LazyCommandParser(argparse.ArgumentParser):
    """Build a full command parser only when argparse dispatches to it."""

    def __init__(self, *args, factory, **kwargs):
        super().__init__(*args, **kwargs)
        self._factory = factory

    def parse_known_args(self, args=None, namespace=None):
        return self._factory().parse_known_args(args, namespace)


def main():
    if maybe_run_omni():
        return

    from vllm.entrypoints.common.startup import VLLM_SUBCMD_PARSER_EPILOG, cli_env_setup
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    if sys.argv[1:2] != ["snapshot"]:
        cli_env_setup()

    if sys.argv[1:2] == ["bench"]:
        from vllm.entrypoints.cli.benchmark.main import maybe_exec_rust_bench

        maybe_exec_rust_bench()

    # These commands do not need a device: use CPU instead of UnspecifiedPlatform
    if sys.argv[1:2] in (["bench"], ["collect-env"], ["download-kernels"]):
        logger.debug(
            "Deviceless command detected, must ensure current platform is not "
            "UnspecifiedPlatform to avoid device type inference error"
        )
        from vllm import platforms

        if platforms.current_platform.is_unspecified():
            from vllm.platforms.cpu import CpuPlatform

            platforms.current_platform = CpuPlatform()
            logger.info(
                "Unspecified platform detected, switching to CPU Platform instead."
            )

    parser = FlexibleArgumentParser(
        description="vLLM CLI",
        epilog=VLLM_SUBCMD_PARSER_EPILOG.format(subcmd="[subcommand]"),
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=importlib.metadata.version("vllm"),
    )
    cmds = {}

    def build_command_parser(name: str):
        cmd_module = import_module(
            f".{CLI_COMMANDS[name].module}", "vllm.entrypoints.cli"
        )
        snapshot_create = name == "snapshot" and sys.argv[1:3] == ["snapshot", "create"]
        if name in ("launch", "bench", "run-batch") or snapshot_create:
            # These parsers read extension registries (nested commands or tool
            # parsers) before their own engine argument setup. Constructing the
            # serve parser first used to populate those registries.
            from vllm.plugins import load_general_plugins

            load_general_plugins()
            from vllm.platforms import current_platform

            current_platform.pre_register_and_update()
        if name == "snapshot":
            new_cmds = cmd_module.cmd_init(create_requested=snapshot_create)
        else:
            new_cmds = cmd_module.cmd_init()
        cmd = next(cmd for cmd in new_cmds if cmd.name == name)

        # Use the same command parser factory without modifying the root's
        # lightweight choices (or preprocessing the command line again).
        command_subparsers = argparse.ArgumentParser(
            prog=parser.prog, add_help=False
        ).add_subparsers(parser_class=FlexibleArgumentParser)
        command_parser = cmd.subparser_init(command_subparsers)
        command_parser.set_defaults(dispatch_function=cmd.cmd)
        cmds[name] = cmd
        return command_parser

    subparsers = parser.add_subparsers(
        required=False, dest="subparser", parser_class=_LazyCommandParser
    )
    for name, spec in CLI_COMMANDS.items():
        subparsers.add_parser(
            name, help=spec.help, factory=partial(build_command_parser, name)
        )
    args = parser.parse_args()
    if args.subparser in cmds:
        cmd = cmds[args.subparser]
        configure_logging_from_args(args)
        cmd.validate(args)

    if hasattr(args, "dispatch_function"):
        args.dispatch_function(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
