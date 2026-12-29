# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import importlib.metadata
import os
import pkgutil
import subprocess
import sys
from textwrap import dedent

import pytest

import vllm.entrypoints.cli as cli


@pytest.mark.parametrize(
    ("args", "output", "module", "command"),
    [
        ([], "vLLM CLI", None, None),
        (["--help"], "vLLM CLI", None, None),
        (["-h"], "vLLM CLI", None, None),
        (["--version"], None, None, None),
        (["-v"], None, None, None),
        (
            ["collect-env", "--help"],
            "Start collecting environment",
            "collect_env",
            "collect-env",
        ),
        (
            ["download-kernels", "--help"],
            "Install the precompiled kernels",
            "download_kernels",
            "download-kernels",
        ),
        (["chat", "--help"], "chat", "openai", "chat"),
        (["complete", "--help"], "complete", "openai", "complete"),
        (["serve", "--help"], "serve", "serve", "serve"),
        (
            ["preload", "--help=all"],
            "Run a zero-CUDA WeightVault",
            "preload",
            "preload",
        ),
    ],
)
def test_cli_loads_and_builds_only_requested_command(args, output, module, command):
    # A fresh process is necessary: test collection may import other commands.
    script = dedent("""
        import sys
        from vllm.entrypoints.cli.main import main
        from vllm.entrypoints.cli.types import CLISubcommand

        built = []

        def trace(frame, event, arg):
            if event == "call" and frame.f_code.co_name == "subparser_init":
                command = frame.f_locals.get("self")
                if isinstance(command, CLISubcommand):
                    built.append(command.name)

        sys.setprofile(trace)
        try:
            main()
        except SystemExit as exc:
            assert exc.code == 0
        else:
            assert not sys.argv[1:]
        finally:
            sys.setprofile(None)

        prefix = "vllm.entrypoints.cli."
        command_modules = {
            "openai", "serve", "launch", "benchmark.main", "collect_env",
            "download_kernels", "preload", "run_batch", "snapshot",
        }
        loaded = {name for name in command_modules if prefix + name in sys.modules}
        """)
    script += f"assert loaded == { ({module} if module else set())!r}, loaded\n"
    script += f"assert built == {([command] if command else [])!r}, built\n"

    result = subprocess.run(
        [sys.executable, "-c", script, *args],
        env={**os.environ, "VLLM_PLUGINS": "", "VLLM_LOGGING_LEVEL": "CRITICAL"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    if output:
        assert output in result.stdout
    else:
        assert result.stdout == importlib.metadata.version("vllm") + "\n"
    if output == "vLLM CLI":
        assert "zero-CUDA WeightVault" in result.stdout
        assert "weight cache daemons" not in result.stdout
    if command == "preload":
        assert "--weight-cache-socket-dir" in result.stdout
        assert "--weight-cache-backend" not in result.stdout


def test_cli_registry_matches_command_factories():
    from vllm.entrypoints.cli.registry import CLI_COMMANDS

    commands = {}
    for info in pkgutil.walk_packages(cli.__path__, cli.__name__ + "."):
        module = importlib.import_module(info.name)
        if hasattr(module, "cmd_init"):
            for command in module.cmd_init():
                commands[command.name] = info.name.removeprefix(cli.__name__ + ".")
    assert commands == {name: spec.module for name, spec in CLI_COMMANDS.items()}


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["collect-env", "--invalid"], "unrecognized arguments: --invalid"),
        (["unknown-command"], "invalid choice: 'unknown-command'"),
    ],
)
def test_cli_errors_show_all_commands(args, message):
    from vllm.entrypoints.cli.registry import CLI_COMMANDS

    result = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", *args],
        env={**os.environ, "VLLM_PLUGINS": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 2, result.stderr
    assert message in result.stderr
    assert ",".join(CLI_COMMANDS) in result.stderr


@pytest.mark.parametrize("prefix", ["unknown-option", "config"])
def test_cli_selects_commands_after_argument_preprocessing(tmp_path, prefix):
    if prefix == "config":
        config = tmp_path / "config.yaml"
        config.write_text("{}")
        args = ["--config", str(config)]
    else:
        args = ["--unknown"]
    args += ["collect-env", "--help"]
    result = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", *args],
        env={**os.environ, "VLLM_PLUGINS": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "Start collecting environment information." in result.stdout


def test_cli_version_keeps_argument_preprocessing(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "--version",
            "--config",
            str(tmp_path / "missing.yaml"),
        ],
        env={**os.environ, "VLLM_PLUGINS": ""},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode != 0
    assert "missing.yaml" in result.stderr


@pytest.mark.parametrize(
    ("args", "output"),
    [
        (["launch", "probe", "--probe-value", "7"], "probe_value=7"),
        (["bench", "probe", "--probe-value", "7"], "probe_value=7"),
        (["run-batch", "--help=tool-call-parser"], "cli_probe_tool"),
        (["snapshot", "create", "--help=tool-call-parser"], "cli_probe_tool"),
    ],
)
def test_general_plugin_registrations_are_visible(tmp_path, args, output):
    # This is a real entry point discovered by importlib.metadata, not a mock.
    metadata = tmp_path / "cli_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: cli-probe\nVersion: 1.0\n"
    )
    (metadata / "entry_points.txt").write_text(
        "[vllm.general_plugins]\ncli_probe=cli_probe:register\n"
    )
    (tmp_path / "cli_probe.py").write_text(
        dedent("""
        def register():
            from vllm.entrypoints.cli.benchmark.base import BenchmarkSubcommandBase
            from vllm.entrypoints.cli.launch import LaunchSubcommandBase
            from vllm.tool_parsers import ToolParserManager

            ToolParserManager.register_lazy_module(
                "cli_probe_tool",
                "vllm.tool_parsers.hermes_tool_parser",
                "Hermes2ProToolParser",
            )

            def probe_args(cls, parser):
                parser.add_argument("--probe-value", type=int, default=19)

            def run_probe(args):
                print(f"probe_value={args.probe_value}")

            global BenchProbe, LaunchProbe
            class BenchProbe(BenchmarkSubcommandBase):
                name = "probe"
                help = "Extension benchmark."
                add_cli_args = classmethod(probe_args)
                cmd = staticmethod(run_probe)

            class LaunchProbe(LaunchSubcommandBase):
                name = "probe"
                help = "Extension launcher."

                @classmethod
                def add_cli_args(cls, parser):
                    super().add_cli_args(parser)
                    probe_args(cls, parser)

                cmd = staticmethod(run_probe)
        """)
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            *args,
        ],
        env={
            **os.environ,
            "VLLM_PLUGINS": "cli_probe",
            "PYTHONPATH": os.pathsep.join(
                [str(tmp_path), os.environ.get("PYTHONPATH", "")]
            ),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert output in result.stdout


def test_renamed_subcommand_keeps_its_help():
    import argparse

    from vllm.entrypoints.cli.snapshot import SnapshotSubcommand

    class RenamedSnapshot(SnapshotSubcommand):
        name = "custom-snapshot"

    root = argparse.ArgumentParser()
    subparsers = root.add_subparsers()
    RenamedSnapshot().subparser_init(subparsers)
    assert "custom-snapshot" in root.format_help()
    assert "Create, inspect, or restore" in root.format_help()


@pytest.mark.parametrize(
    ("args", "output"),
    [
        (
            ["bench", "platform-probe", "--probe-value", "7"],
            "platform_probe=7",
        ),
        (
            ["launch", "platform-launch", "--probe-value", "7"],
            "platform_launch=7",
        ),
        (
            ["launch", "render", "--help=tool-call-parser"],
            "cli_platform_tool",
        ),
        (["run-batch", "--help=tool-call-parser"], "cli_platform_tool"),
        (["snapshot", "create", "--help=tool-call-parser"], "cli_platform_tool"),
        (
            ["serve", "--help=probe-platform-int"],
            "probe-platform-int",
        ),
        (
            ["preload", "--help=probe-platform-int"],
            "No group or arguments matching 'probe-platform-int'.",
        ),
    ],
)
def test_platform_plugin_registrations_are_visible(tmp_path, args, output):
    # Register a real out-of-tree platform using an entry point. Its global
    # registrations must be visible before the selected parser is constructed.
    metadata = tmp_path / "cli_platform_probe-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: cli-platform-probe\nVersion: 1.0\n"
    )
    (metadata / "entry_points.txt").write_text(
        "[vllm.platform_plugins]\ncli_platform_probe=cli_platform_probe:platform\n"
    )
    (tmp_path / "cli_platform_probe.py").write_text(
        dedent("""
        from vllm.platforms.cpu import CpuPlatform

        def platform():
            return "cli_platform_probe.ProbePlatform"

        class ProbePlatform(CpuPlatform):
            @classmethod
            def pre_register_and_update(cls, parser=None):
                from vllm.entrypoints.cli.benchmark.base import BenchmarkSubcommandBase
                from vllm.entrypoints.cli.launch import LaunchSubcommandBase
                from vllm.tool_parsers import ToolParserManager

                ToolParserManager.register_lazy_module(
                    "cli_platform_tool",
                    "vllm.tool_parsers.hermes_tool_parser",
                    "Hermes2ProToolParser",
                )

                global PlatformProbe, PlatformLaunch
                if "PlatformProbe" not in globals():
                    class PlatformProbe(BenchmarkSubcommandBase):
                        name = "platform-probe"
                        help = "Platform extension benchmark."

                        @classmethod
                        def add_cli_args(cls, parser):
                            parser.add_argument("--probe-value", type=int)

                        @staticmethod
                        def cmd(args):
                            print(f"platform_probe={args.probe_value}")

                if "PlatformLaunch" not in globals():
                    class PlatformLaunch(LaunchSubcommandBase):
                        name = "platform-launch"
                        help = "Platform extension launcher."

                        @classmethod
                        def add_cli_args(cls, parser):
                            super().add_cli_args(parser)
                            parser.add_argument("--probe-value", type=int)

                        @staticmethod
                        def cmd(args):
                            print(f"platform_launch={args.probe_value}")

                if parser is not None:
                    parser.add_argument("--probe-platform-int", type=int, default=13)
        """)
    )
    result = subprocess.run(
        [sys.executable, "-m", "vllm.entrypoints.cli.main", *args],
        env={
            **os.environ,
            "VLLM_PLUGINS": "cli_platform_probe",
            "PYTHONPATH": os.pathsep.join(
                [str(tmp_path), os.environ.get("PYTHONPATH", "")]
            ),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert output in result.stdout
    if args[0] == "preload":
        assert "--probe-platform-int" not in result.stdout
