# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `VLLM_USE_RUST_FRONTEND` decision for `vllm serve`, with the model
lookup and the Rust dry run stubbed where the case does not need them."""

import dataclasses
import json
import os
from types import SimpleNamespace

import pytest

import vllm.envs as envs
from vllm.entrypoints.cli.serve import starts_headless
from vllm.entrypoints.common.cli_args import make_arg_parser
from vllm.entrypoints.launchers import frontend_selection
from vllm.entrypoints.launchers.frontend_selection import (
    DryRunError,
    FrontendDecision,
    FrontendUnsupported,
    ModelFacts,
    lookup_model_facts,
    resolve_frontend,
    rust_dry_run,
    select_frontend,
)
from vllm.platforms import Platform
from vllm.plugins import (
    DEFAULT_PLUGINS_GROUP,
    ENDPOINT_PLUGINS_GROUP,
    STAT_LOGGER_PLUGINS_GROUP,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.v1.utils import rust_frontend_args

TEXT = ModelFacts(
    runner_type="generate",
    supports_transcription=False,
    supports_multimodal_inputs=False,
    requires_rust_frontend=False,
)
POOLING = dataclasses.replace(TEXT, runner_type="pooling")
TRANSCRIPTION = dataclasses.replace(TEXT, supports_transcription=True)
MULTIMODAL = dataclasses.replace(TEXT, supports_multimodal_inputs=True)
RUST_ONLY = dataclasses.replace(MULTIMODAL, requires_rust_frontend=True)
DEVICE_NORMALIZE = dataclasses.replace(MULTIMODAL, supports_mm_device_do_normalize=True)
MISTRAL = dataclasses.replace(TEXT, mistral_tokenizer=True)

SUPPORTED = None
UNSUPPORTED = "--middleware: argument is not implemented in Rust frontend yet"
BROKEN = DryRunError("exit status 101")
BROKEN_DECISION = FrontendDecision(
    "python", "auto", "dry-run-error: exit status 101", warn=True
)


def serve_args(*argv: str):
    return make_arg_parser(FlexibleArgumentParser()).parse_args(list(argv))


@pytest.fixture
def stub(monkeypatch):
    """Stub the model lookup and the dry run, point at a `vllm-rs` binary, and
    install no plugins. Facts of `None` and a dry run of `"unreached"` fail the
    test if the decision reaches them."""
    monkeypatch.setenv("VLLM_RUST_FRONTEND_PATH", "/opt/vllm-rs")

    def install(env: str, facts: ModelFacts | None, dry_run):
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", env)
        for name in list(os.environ):
            if name.startswith("SAGEMAKER_"):
                monkeypatch.delenv(name)
        monkeypatch.delenv("VLLM_PLUGINS", raising=False)
        monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])

        def lookup(args):
            assert facts is not None, "the decision should not look the model up"
            return facts

        def run(args, facts):
            assert dry_run != "unreached", "the decision should not run the dry run"
            if isinstance(dry_run, DryRunError):
                raise dry_run
            return dry_run

        monkeypatch.setattr(frontend_selection, "lookup_model_facts", lookup)
        monkeypatch.setattr(frontend_selection, "rust_dry_run", run)

    return install


@pytest.mark.parametrize(
    ("env", "argv", "facts", "dry_run", "expected"),
    [
        # Forced Python looks nothing up.
        ("0", [], None, "unreached", FrontendDecision("python", "forced")),
        # Forced Rust skips rule 3 and the dry run, whose checks the real start
        # repeats.
        ("1", [], TEXT, "unreached", FrontendDecision("rust", "forced")),
        ("1", [], MULTIMODAL, "unreached", FrontendDecision("rust", "forced")),
        # Forced Rust states no reason, even for an input that requires it.
        (
            "1",
            ["--grpc-port", "50051"],
            TEXT,
            "unreached",
            FrontendDecision("rust", "forced"),
        ),
        # `auto` follows the dry run.
        ("auto", [], TEXT, SUPPORTED, FrontendDecision("rust", "auto")),
        (
            "auto",
            [],
            TEXT,
            UNSUPPORTED,
            FrontendDecision("python", "auto", UNSUPPORTED),
        ),
        ("auto", [], TEXT, BROKEN, BROKEN_DECISION),
        # Rule 2: what Rust never reads.
        (
            "auto",
            ["--grpc"],
            TEXT,
            "unreached",
            FrontendDecision("python", "auto", "grpc"),
        ),
        (
            "auto",
            [],
            POOLING,
            "unreached",
            FrontendDecision("python", "auto", "runner-pooling"),
        ),
        (
            "auto",
            [],
            TRANSCRIPTION,
            "unreached",
            FrontendDecision("python", "auto", "transcription-model"),
        ),
        # Rule 3: the rollout scope.
        (
            "auto",
            [],
            MULTIMODAL,
            "unreached",
            FrontendDecision("python", "auto", "multimodal"),
        ),
        (
            "auto",
            [],
            MISTRAL,
            "unreached",
            FrontendDecision("python", "auto", "mistral-tokenizer"),
        ),
        ("1", [], MISTRAL, "unreached", FrontendDecision("rust", "forced")),
        (
            "auto",
            ["--api-server-count", "2"],
            TEXT,
            "unreached",
            FrontendDecision("python", "auto", "api-server-count"),
        ),
        (
            "auto",
            ["--api-server-count", "1"],
            TEXT,
            SUPPORTED,
            FrontendDecision("rust", "auto"),
        ),
        # An input only Rust implements requires Rust, and rule 3 does not
        # apply.
        (
            "auto",
            ["--grpc-port", "50051"],
            MULTIMODAL,
            "unreached",
            FrontendDecision("rust", "required", "grpc-port"),
        ),
        (
            "auto",
            [],
            RUST_ONLY,
            "unreached",
            FrontendDecision("rust", "required", "rust-only-model"),
        ),
    ],
)
def test_resolve_frontend(stub, env, argv, facts, dry_run, expected):
    stub(env, facts, dry_run)
    assert resolve_frontend(serve_args(*argv)) == expected


@pytest.mark.parametrize(
    ("env", "argv", "facts"),
    [
        ("1", [], POOLING),
        ("1", [], TRANSCRIPTION),
        ("1", ["--grpc"], TEXT),
        ("auto", ["--grpc-port", "50051"], POOLING),
        ("auto", ["--grpc"], RUST_ONLY),
        ("auto", [], dataclasses.replace(RUST_ONLY, supports_transcription=True)),
    ],
)
def test_forced_or_required_rust_refuses_python_only_feature(stub, env, argv, facts):
    """Rule 2 raises instead of falling back when Rust is forced or required,
    or forced Rust would ignore the feature."""
    stub(env, facts, "unreached")
    with pytest.raises(FrontendUnsupported):
        resolve_frontend(serve_args(*argv))


@pytest.fixture
def no_binary(stub, monkeypatch, tmp_path):
    """Leave discovery to find no `vllm-rs` next to the package."""
    monkeypatch.delenv("VLLM_RUST_FRONTEND_PATH", raising=False)
    monkeypatch.setattr(envs, "__file__", str(tmp_path / "envs.py"))


@pytest.mark.parametrize(
    ("env", "argv", "facts"),
    [
        ("1", [], TEXT),
        ("auto", ["--grpc-port", "50051"], TEXT),
        ("auto", [], RUST_ONLY),
    ],
)
def test_forced_or_required_rust_refuses_without_binary(
    stub, no_binary, env, argv, facts
):
    stub(env, facts, "unreached")
    with pytest.raises(FrontendUnsupported, match="vllm-rs binary was not found"):
        resolve_frontend(serve_args(*argv))


def test_auto_without_binary_chooses_python(stub, no_binary, monkeypatch):
    stub("auto", TEXT, "unreached")
    monkeypatch.setattr(frontend_selection, "rust_dry_run", rust_dry_run)
    assert resolve_frontend(serve_args()) == FrontendDecision(
        "python",
        "auto",
        "dry-run-error: the vllm-rs binary was not found",
        warn=True,
    )


def test_sagemaker_environment_is_python_only(stub, monkeypatch):
    stub("auto", TEXT, "unreached")
    monkeypatch.setenv("SAGEMAKER_ENABLE_STATEFUL_SESSIONS", "true")
    assert resolve_frontend(serve_args()) == FrontendDecision(
        "python", "auto", "sagemaker"
    )
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    with pytest.raises(FrontendUnsupported):
        resolve_frontend(serve_args())


def entry_point(name: str, dist: str = "my-plugins") -> SimpleNamespace:
    return SimpleNamespace(name=name, dist=SimpleNamespace(name=dist))


@pytest.mark.parametrize(
    ("group", "dist", "allowed", "expected"),
    [
        # Endpoint plugins load only when `VLLM_PLUGINS` names them.
        (ENDPOINT_PLUGINS_GROUP, "my-plugins", None, None),
        (ENDPOINT_PLUGINS_GROUP, "my-plugins", "mine", "endpoint-plugin: mine"),
        (STAT_LOGGER_PLUGINS_GROUP, "my-plugins", None, "stat-logger-plugin: mine"),
        (STAT_LOGGER_PLUGINS_GROUP, "my-plugins", "other", None),
        (DEFAULT_PLUGINS_GROUP, "my-plugins", None, "general-plugin: mine"),
        # vLLM's own entry points are not third-party plugins.
        (STAT_LOGGER_PLUGINS_GROUP, "vllm", None, None),
        (DEFAULT_PLUGINS_GROUP, "vllm", None, None),
    ],
)
def test_plugins_choose_python(stub, monkeypatch, group, dist, allowed, expected):
    stub("auto", TEXT, SUPPORTED)
    if allowed is not None:
        monkeypatch.setenv("VLLM_PLUGINS", allowed)
    plugins = {group: [entry_point("mine", dist)]}
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group: plugins.get(group, [])
    )
    decision = resolve_frontend(serve_args())
    if expected is None:
        assert decision == FrontendDecision("rust", "auto")
    else:
        assert decision == FrontendDecision("python", "auto", expected)


@pytest.mark.parametrize(
    ("group", "dist", "expected"),
    [
        (DEFAULT_PLUGINS_GROUP, "amd-quark", None),
        # Distribution names compare in their canonical form.
        (DEFAULT_PLUGINS_GROUP, "AMD_Quark", None),
        (DEFAULT_PLUGINS_GROUP, "my-plugins", "general-plugin: quark_online_quant"),
        # Exempt only from the general-plugin scope check.
        (
            STAT_LOGGER_PLUGINS_GROUP,
            "amd-quark",
            "stat-logger-plugin: quark_online_quant",
        ),
    ],
)
def test_frontend_neutral_general_plugin(stub, monkeypatch, group, dist, expected):
    stub("auto", TEXT, SUPPORTED)
    plugins = {group: [entry_point("quark_online_quant", dist)]}
    monkeypatch.setattr(
        "importlib.metadata.entry_points", lambda group: plugins.get(group, [])
    )
    decision = resolve_frontend(serve_args())
    if expected is None:
        assert decision == FrontendDecision("rust", "auto")
    else:
        assert decision == FrontendDecision("python", "auto", expected)


class ValidatingPlatform(Platform):
    @classmethod
    def validate_request(cls, processed_inputs, params) -> None:
        raise ValueError


class LimitingPlatform(Platform):
    def get_max_output_tokens(self, prompt_len: int) -> int:
        return 1


@pytest.mark.parametrize(
    ("platform", "expected"),
    [
        (Platform, FrontendDecision("rust", "auto")),
        (
            ValidatingPlatform,
            FrontendDecision("python", "auto", "platform-hook: validate_request"),
        ),
        (
            LimitingPlatform,
            FrontendDecision("python", "auto", "platform-hook: get_max_output_tokens"),
        ),
    ],
)
def test_platform_hooks_choose_python(stub, monkeypatch, platform, expected):
    stub("auto", TEXT, SUPPORTED)
    monkeypatch.setattr("vllm.platforms.current_platform", platform())
    assert resolve_frontend(serve_args()) == expected


@pytest.mark.parametrize("headless", [False, True])
@pytest.mark.parametrize(
    ("env", "argv", "facts", "dry_run", "expected"),
    [
        # By default, on when both the model and the Rust frontend support it.
        ("1", [], DEVICE_NORMALIZE, SUPPORTED, True),
        ("1", [], DEVICE_NORMALIZE, UNSUPPORTED, False),
        ("1", [], DEVICE_NORMALIZE, BROKEN, False),
        # An explicit value needs no dry run: the start refuses what it cannot
        # serve.
        ("1", ["--mm-device-do-normalize"], DEVICE_NORMALIZE, "unreached", True),
        ("1", ["--no-mm-device-do-normalize"], DEVICE_NORMALIZE, "unreached", False),
        # Left to the model config for other models and the Python frontend.
        ("1", [], TEXT, "unreached", None),
        ("0", [], None, "unreached", None),
        ("0", ["--mm-device-do-normalize"], None, "unreached", True),
        ("auto", [], DEVICE_NORMALIZE, "unreached", None),
    ],
)
def test_mm_device_do_normalize(stub, headless, env, argv, facts, dry_run, expected):
    """A node with only engines resolves the same value as the node that runs the
    Rust frontend, which cannot tell afterwards that pixels were normalized twice
    or never."""
    stub(env, facts, dry_run)
    args = serve_args(*argv)
    select_frontend(args, headless=headless)
    assert args.mm_device_do_normalize is expected


@pytest.mark.parametrize(
    ("argv", "headless"),
    [
        ([], False),
        (["--api-server-count", "2"], False),
        (["--headless"], True),
        (["--api-server-count", "0"], True),
        # `ServeSubcommand.cmd` routes these before a headless start.
        (["--grpc", "--headless"], False),
        (["--data-parallel-multi-port-external-lb", "--headless"], False),
    ],
)
def test_starts_headless(argv, headless):
    assert starts_headless(serve_args(*argv)) is headless


@pytest.mark.parametrize(
    ("env", "facts", "resolved"),
    [("0", None, "0"), ("1", TEXT, "1"), ("auto", TEXT, "0"), ("auto", RUST_ONLY, "1")],
)
def test_headless_start_chooses_no_frontend(stub, monkeypatch, env, facts, resolved):
    """A headless start launches no frontend: a forced value stays, and `auto`
    is `1` only for an engine processor that needs it, with no dry run and no
    log."""
    stub(env, facts, "unreached")
    monkeypatch.setattr(frontend_selection, "logger", None)
    select_frontend(serve_args(), headless=True)
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == resolved


@pytest.mark.parametrize(
    ("argv", "requires"),
    [
        ([], True),
        (["--language-model-only"], False),
        (["--limit-mm-per-prompt", '{"image": 0, "video": 0}'], False),
    ],
)
def test_rust_only_model_requires_rust_with_media_on(monkeypatch, argv, requires):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    facts = lookup_model_facts(serve_args("zai-org/GLM-5.3-Flash", *argv))
    assert facts.requires_rust_frontend is requires


@pytest.mark.parametrize(
    "argv", [[], ["--limit-mm-per-prompt", '{"image": 0, "video": 0}']]
)
def test_lookup_reports_device_normalization_with_media_off(argv):
    """The engine's own default ignores the limits too, so leaving the value to it
    would disagree with the Rust frontend's."""
    facts = lookup_model_facts(serve_args("Qwen/Qwen2.5-VL-3B-Instruct", *argv))
    assert facts.supports_mm_device_do_normalize


@pytest.mark.parametrize(
    ("argv", "mistral"),
    [
        (["mistralai/Mistral-7B-Instruct-v0.3"], True),
        (["mistralai/Mistral-7B-Instruct-v0.3", "--tokenizer-mode", "hf"], False),
        (["Qwen/Qwen3-0.6B"], False),
    ],
)
def test_lookup_detects_mistral_tokenizer(argv, mistral):
    assert lookup_model_facts(serve_args(*argv)).mistral_tokenizer is mistral


@pytest.mark.parametrize(("dry_run", "resolved"), [(SUPPORTED, "1"), (BROKEN, "0")])
def test_select_frontend_writes_back_the_decision(stub, dry_run, resolved):
    """Every later reader and child process sees a forced value."""
    stub("auto", TEXT, dry_run)
    select_frontend(serve_args(), headless=False)
    assert os.environ["VLLM_USE_RUST_FRONTEND"] == resolved
    assert envs.VLLM_USE_RUST_FRONTEND is (resolved == "1")


@pytest.fixture
def fake_rust(monkeypatch, tmp_path):
    """Point the dry run at a script standing in for `vllm-rs`, which records
    its arguments in `argv` and then runs `body`."""

    def install(body: str):
        script = tmp_path / "vllm-rs"
        script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > {tmp_path}/argv\n{body}\n')
        script.chmod(0o755)
        monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
        monkeypatch.setenv("VLLM_RUST_FRONTEND_PATH", str(script))
        return tmp_path / "argv"

    return install


def test_rust_dry_run_reads_the_verdict(fake_rust):
    argv = fake_rust("""echo '{"supported":false,"reason":"no middleware"}'""")
    args = serve_args("my/model", "--middleware", "my.middleware")
    assert rust_dry_run(args, TEXT) == "no middleware"
    command, flag, args_flag, args_json = argv.read_text().splitlines()
    assert (command, flag, args_flag) == ("frontend", "--dry-run", "--args-json")
    # The arguments `RustFrontendProcessManager` passes once `cmd` has applied
    # the positional model.
    args.model = args.model_tag
    assert json.loads(args_json) == rust_frontend_args(args, None)

    fake_rust("""echo '{"supported":true}'""")
    assert rust_dry_run(args, TEXT) is None


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("echo 'thread main panicked' >&2; exit 101", "exit status 101: thread main"),
        ("exit 3", "^exit status 3$"),
        ("echo 'not json'", "unreadable verdict"),
        ("echo '{}'", "unreadable verdict"),
    ],
)
def test_rust_dry_run_raises_when_the_check_breaks(fake_rust, body, error):
    fake_rust(body)
    with pytest.raises(DryRunError, match=error):
        rust_dry_run(serve_args(), TEXT)


def test_rust_dry_run_timeout_hides_the_arguments(fake_rust, monkeypatch):
    fake_rust("exec sleep 10")
    monkeypatch.setattr(frontend_selection, "DRY_RUN_TIMEOUT_S", 0.5)
    with pytest.raises(DryRunError) as error:
        rust_dry_run(serve_args("--api-key", "sk-secret"), TEXT)
    assert str(error.value) == "timed out after 0.5 s"
    assert "sk-secret" not in str(error.value)


def test_rust_dry_run_raises_without_binary(monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    monkeypatch.setenv("VLLM_RUST_FRONTEND_PATH", str(tmp_path / "missing"))
    with pytest.raises(DryRunError):
        rust_dry_run(serve_args(), TEXT)
