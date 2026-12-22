# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest

import vllm.entrypoints.common.cli_args as cli_args_module
from tests.utils import VLLM_PATH
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.entrypoints.common.cli_args import (
    make_arg_parser,
    resolve_keep_alive_on_engine_death,
    resolve_skip_model_name_validation,
    validate_parsed_serve_args,
)
from vllm.entrypoints.openai.models.protocol import LoRAModulePath
from vllm.exceptions import VLLMValidationError
from vllm.utils.argparse_utils import FlexibleArgumentParser

LORA_MODULE = {
    "name": "module2",
    "path": "/path/to/module2",
    "base_model_name": "llama",
}
CHATML_JINJA_PATH = VLLM_PATH / "examples/template_chatml.jinja"
assert CHATML_JINJA_PATH.exists()


def _build_vllm_parsers():
    vllm_parser = FlexibleArgumentParser()
    subparsers = vllm_parser.add_subparsers(dest="subparser")
    serve_parser = subparsers.add_parser("serve")
    make_arg_parser(serve_parser)
    return {"vllm": vllm_parser, "vllm serve": serve_parser}


@pytest.fixture
def vllm_parser():
    return _build_vllm_parsers()["vllm"]


@pytest.fixture
def serve_parser():
    return _build_vllm_parsers()["vllm serve"]


def test_cors_origins_require_explicit_opt_in(serve_parser):
    assert serve_parser.parse_args([]).allowed_origins == []
    assert serve_parser.parse_args(
        ["--allowed-origins", '["http://trusted.example"]']
    ).allowed_origins == ["http://trusted.example"]


def test_disable_endpoint_plugins_cli(serve_parser):
    assert serve_parser.parse_args([]).disable_endpoint_plugins == []
    args = serve_parser.parse_args(
        [
            "--disable-endpoint-plugins",
            "sagemaker",
            "--disable-endpoint-plugins",
            "all",
            "Qwen/Qwen3-0.6B",
        ]
    )
    assert args.disable_endpoint_plugins == ["sagemaker", "all"]
    assert args.model_tag == "Qwen/Qwen3-0.6B"
    validate_parsed_serve_args(args)

    comma_args = serve_parser.parse_args(
        ["--disable-endpoint-plugins", "sagemaker,all", "Qwen/Qwen3-0.6B"]
    )
    assert comma_args.disable_endpoint_plugins == ["sagemaker,all"]
    assert comma_args.model_tag == "Qwen/Qwen3-0.6B"
    validate_parsed_serve_args(comma_args)

    invalid_args = serve_parser.parse_args(
        ["--disable-endpoint-plugins", "sagemker", "Qwen/Qwen3-0.6B"]
    )
    with pytest.raises(ValueError, match="unknown built-in endpoint plugin"):
        validate_parsed_serve_args(invalid_args)

    for blank in ("", " ", ",,", "sagemaker,"):
        blank_args = serve_parser.parse_args(
            ["--disable-endpoint-plugins", blank, "Qwen/Qwen3-0.6B"]
        )
        with pytest.raises(ValueError, match="must not contain empty plugin names"):
            validate_parsed_serve_args(blank_args)


@pytest.mark.parametrize(
    "yaml_key", ["disable-endpoint-plugins", "disable_endpoint_plugins"]
)
def test_disable_endpoint_plugins_yaml_list(
    vllm_parser, serve_parser, tmp_path, yaml_key
):
    cfg = tmp_path / "serve.yaml"
    cfg.write_text(
        f"model: demo-model\n{yaml_key}:\n  - sagemaker\n  - all\n",
        encoding="utf-8",
    )

    # Without a CLI positional model_tag, YAML model is preserved and not
    # overwritten by the second list item.
    args = vllm_parser.parse_args(["serve", "--config", str(cfg)])
    assert args.model == "demo-model"
    assert args.model_tag is None
    assert args.disable_endpoint_plugins == ["sagemaker", "all"]
    validate_parsed_serve_args(args)

    # With a CLI positional model_tag, the positional model stays intact and
    # no extra YAML list element is treated as an unrecognized argument.
    cli_model_args = vllm_parser.parse_args(
        ["serve", "cli-model", "--config", str(cfg)]
    )
    assert cli_model_args.model_tag == "cli-model"
    assert cli_model_args.disable_endpoint_plugins == ["sagemaker", "all"]
    validate_parsed_serve_args(cli_model_args)

    # Also works when invoked directly on the serve subparser.
    sub_args = serve_parser.parse_args(["--config", str(cfg)])
    assert sub_args.model == "demo-model"
    assert sub_args.model_tag is None
    assert sub_args.disable_endpoint_plugins == ["sagemaker", "all"]
    validate_parsed_serve_args(sub_args)


### Test config parsing
def test_config_arg_parsing(serve_parser, cli_config_file):
    args = serve_parser.parse_args([])
    assert args.port == 8000
    args = serve_parser.parse_args(["--config", cli_config_file])
    assert args.port == 12312
    args = serve_parser.parse_args(
        [
            "--config",
            cli_config_file,
            "--port",
            "9000",
        ]
    )
    assert args.port == 9000
    args = serve_parser.parse_args(
        [
            "--port",
            "9000",
            "--config",
            cli_config_file,
        ]
    )
    assert args.port == 9000


def test_logging_config_cli_args(serve_parser):
    args = serve_parser.parse_args(
        [
            "--logging-config",
            (
                '{"log_level":"WARNING","formatter":"json",'
                '"pylogging_config_file":"/tmp/json.json"}'
            ),
            "--log-level",
            "DEBUG",
        ]
    )

    config = AsyncEngineArgs.from_cli_args(args).create_logging_config()
    assert config.log_level == "DEBUG"
    assert config.formatter == "json"
    assert config.pylogging_config_file == "/tmp/json.json"


### Tests for LoRA module parsing
def test_valid_key_value_format(serve_parser):
    # Test old format: name=path
    args = serve_parser.parse_args(
        [
            "--lora-modules",
            "module1=/path/to/module1",
        ]
    )
    expected = [LoRAModulePath(name="module1", path="/path/to/module1")]
    assert args.lora_modules == expected


def test_valid_json_format(serve_parser):
    # Test valid JSON format input
    args = serve_parser.parse_args(
        [
            "--lora-modules",
            json.dumps(LORA_MODULE),
        ]
    )
    expected = [
        LoRAModulePath(name="module2", path="/path/to/module2", base_model_name="llama")
    ]
    assert args.lora_modules == expected


def test_invalid_json_format(serve_parser):
    # Test invalid JSON format input, missing closing brace
    with pytest.raises(SystemExit):
        serve_parser.parse_args(
            ["--lora-modules", '{"name": "module3", "path": "/path/to/module3"']
        )


def test_invalid_type_error(serve_parser):
    # Test type error when values are not JSON or key=value
    with pytest.raises(SystemExit):
        serve_parser.parse_args(
            [
                "--lora-modules",
                "invalid_format",  # This is not JSON or key=value format
            ]
        )


def test_invalid_json_field(serve_parser):
    # Test valid JSON format but missing required fields
    with pytest.raises(SystemExit):
        serve_parser.parse_args(
            [
                "--lora-modules",
                '{"name": "module4"}',  # Missing required 'path' field
            ]
        )


def test_empty_values(serve_parser):
    # Test when no LoRA modules are provided
    args = serve_parser.parse_args(["--lora-modules", ""])
    assert args.lora_modules == []


def test_multiple_valid_inputs(serve_parser):
    # Test multiple valid inputs (both old and JSON format)
    args = serve_parser.parse_args(
        [
            "--lora-modules",
            "module1=/path/to/module1",
            json.dumps(LORA_MODULE),
        ]
    )
    expected = [
        LoRAModulePath(name="module1", path="/path/to/module1"),
        LoRAModulePath(
            name="module2", path="/path/to/module2", base_model_name="llama"
        ),
    ]
    assert args.lora_modules == expected


### Tests for serve argument validation that run prior to loading
@pytest.mark.parametrize(
    "port, extra_args",
    [
        (50051, []),
        (0, ["--port", "0"]),
        (50051, ["--port", "50051", "--uds", "/tmp/vllm.sock"]),
    ],
)
def test_rust_grpc_port_accepts_frontend_launch(
    vllm_parser, monkeypatch, port, extra_args
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    args = vllm_parser.parse_args(
        [
            "serve",
            "--grpc-port",
            str(port),
            "--data-parallel-size",
            "8",
            "--data-parallel-size-local",
            "4",
            "--data-parallel-start-rank",
            "4",
            "--data-parallel-hybrid-lb",
            *extra_args,
        ]
    )
    validate_parsed_serve_args(args)
    assert args.grpc_port == port


def test_rust_grpc_port_accepts_auto(vllm_parser, monkeypatch):
    """`auto` is resolved after these checks, to Rust for `--grpc-port`."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "auto")
    args = vllm_parser.parse_args(["serve", "--grpc-port", "50051"])
    validate_parsed_serve_args(args)


@pytest.mark.parametrize(
    "rust_enabled, extra_args, port",
    [
        (False, [], 50051),
        (False, ["--grpc"], 50051),
        (True, ["--grpc"], 50051),
        (True, ["--headless"], 50051),
        (True, ["--api-server-count", "0"], 50051),
        (True, ["--api-server-count", "-1"], 50051),
        (True, ["--data-parallel-multi-port-external-lb"], 50051),
        (True, ["--port", "50051"], 50051),
        (True, [], -1),
        (True, [], 65536),
    ],
)
def test_rust_grpc_port_rejects_incompatible_launch(
    vllm_parser, monkeypatch, rust_enabled, extra_args, port
):
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1" if rust_enabled else "0")
    args = vllm_parser.parse_args(["serve", "--grpc-port", str(port), *extra_args])
    error = (
        "--grpc and --grpc-port are mutually exclusive"
        if "--grpc" in extra_args
        else "--grpc-port"
    )
    with pytest.raises(ValueError, match=error):
        validate_parsed_serve_args(args)


def test_rust_grpc_port_requires_serve_subcommand(monkeypatch):
    """Direct Python render/API entrypoints must reject a Rust-only listener."""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    parser = make_arg_parser(FlexibleArgumentParser())
    args = parser.parse_args(["--grpc-port", "50051"])
    with pytest.raises(ValueError, match="--grpc-port requires"):
        validate_parsed_serve_args(args)


@pytest.mark.parametrize(
    ("extra_args", "ok"),
    [
        (["--no-enable-scale-out"], False),
        (["--enable-scale-out"], True),
        (["--no-enable-scale-out", "--tokens-only"], True),
    ],
)
def test_mm_tensor_refs_config_requires_generate_endpoint(serve_parser, extra_args, ok):
    """The config only does anything where /inference/v1/generate is served."""
    args = serve_parser.parse_args(
        [
            "--mm-tensor-refs-config",
            '{"s3_allowed_uri_prefix": "s3://bucket/prefix"}',
            *extra_args,
        ]
    )
    if ok:
        validate_parsed_serve_args(args)
    else:
        with pytest.raises(ValueError, match="--mm-tensor-refs-config requires"):
            validate_parsed_serve_args(args)


def test_enable_auto_choice_fails_without_tool_call_parser(serve_parser):
    """Ensure validation fails if tool choice is enabled with no call parser."""
    # If we enable-auto-tool-choice, explode with no tool-call-parser
    args = serve_parser.parse_args(args=["--enable-auto-tool-choice"])
    with pytest.raises(TypeError):
        validate_parsed_serve_args(args)


def test_enable_auto_choice_passes_with_tool_call_parser(serve_parser):
    """Ensure validation passes with tool choice enabled with a call parser."""
    args = serve_parser.parse_args(
        args=[
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "mistral",
        ]
    )
    validate_parsed_serve_args(args)


def test_auto_tool_choice_with_reasoning_parser_passes(serve_parser):
    """Auto tool choice combined with a reasoning parser is supported.

    See docs/features/tool_calling.md, which documents using
    `--tool-call-parser` together with `--reasoning-parser`. This
    combination must pass validation as long as a tool call parser is set.
    """
    args = serve_parser.parse_args(
        args=[
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "mistral",
            "--reasoning-parser",
            "deepseek_r1",
        ]
    )
    validate_parsed_serve_args(args)


def test_passes_with_reasoning_parser(serve_parser):
    """Ensure validation passes if reasoning is enabled
    with a reasoning parser"""
    args = serve_parser.parse_args(
        args=[
            "--reasoning-parser",
            "deepseek_r1",
        ]
    )
    validate_parsed_serve_args(args)


@pytest.mark.parametrize(
    ("value", "expected"),
    [("none", ""), ("None", ""), ("NONE", ""), ("deepseek_r1", "deepseek_r1")],
)
def test_reasoning_parser_none_disables_parser(serve_parser, value, expected):
    """`--reasoning-parser none` disables parsing, as in `vllm-rs serve`."""
    args = serve_parser.parse_args(args=["--reasoning-parser", value])
    assert args.reasoning_parser == expected


def test_chat_template_validation_for_happy_paths(serve_parser):
    """Ensure validation passes if the chat template exists."""
    args = serve_parser.parse_args(
        args=["--chat-template", CHATML_JINJA_PATH.absolute().as_posix()]
    )
    validate_parsed_serve_args(args)


def test_chat_template_validation_for_sad_paths(serve_parser):
    """Ensure validation fails if the chat template doesn't exist."""
    args = serve_parser.parse_args(args=["--chat-template", "does/not/exist"])
    with pytest.raises(VLLMValidationError):
        validate_parsed_serve_args(args)


def test_per_request_metrics_requires_log_stats(serve_parser):
    args = serve_parser.parse_args(
        args=["--enable-per-request-metrics", "--disable-log-stats"]
    )
    with pytest.raises(ValueError):
        validate_parsed_serve_args(args)


def _build_launch_render_parser():
    """Mirror `vllm launch render`.

    `vllm/entrypoints/cli/main.py` parses subcommands with `dest="subparser"`,
    and `LaunchSubcommandBase.add_cli_args` builds the component parser with
    `make_arg_parser`, so a launch component carries serve args under
    `args.subparser == "launch"`.
    """
    vllm_parser = FlexibleArgumentParser()
    subparsers = vllm_parser.add_subparsers(required=False, dest="subparser")
    launch_parser = subparsers.add_parser("launch")
    launch_subparsers = launch_parser.add_subparsers(
        required=True, dest="launch_component"
    )
    render_parser = launch_subparsers.add_parser("render")
    make_arg_parser(render_parser)
    return vllm_parser


@pytest.fixture
def launch_render_parser():
    return _build_launch_render_parser()


@pytest.mark.parametrize(
    "cli_args, error",
    [
        (["--enable-auto-tool-choice"], TypeError),
        (["--grpc-port", "50051"], ValueError),
    ],
)
def test_launch_render_validates_serve_args(
    launch_render_parser, monkeypatch, cli_args, error
):
    """`vllm launch render` reuses the serve parser, so it gets the serve checks"""
    monkeypatch.setenv("VLLM_USE_RUST_FRONTEND", "1")
    args = launch_render_parser.parse_args(args=["launch", "render", *cli_args])
    assert args.subparser == "launch"
    with pytest.raises(error):
        validate_parsed_serve_args(args)


def test_subcommand_without_serve_args_skips_validation():
    """A subcommand that does not use the serve parser is still skipped"""
    vllm_parser = FlexibleArgumentParser()
    subparsers = vllm_parser.add_subparsers(required=False, dest="subparser")
    subparsers.add_parser("chat")
    args = vllm_parser.parse_args(args=["chat"])

    validate_parsed_serve_args(args)


@pytest.mark.parametrize(
    "cli_args, expected",
    [
        ([], 0),
        (["--sse-keep-alive-interval", "0"], 0),
        (["--sse-keep-alive-interval", "15"], 15),
    ],
)
def test_sse_keep_alive_interval_valid(serve_parser, cli_args, expected):
    """The default is 0 and zero or positive integers parse exactly."""
    args = serve_parser.parse_args(args=cli_args)
    assert args.sse_keep_alive_interval == expected
    validate_parsed_serve_args(args)


@pytest.mark.parametrize("value", ["-1", "-5"])
def test_sse_keep_alive_interval_negative(serve_parser, value):
    """Negative intervals are rejected by validation."""
    args = serve_parser.parse_args(args=["--sse-keep-alive-interval", value])
    with pytest.raises(ValueError):
        validate_parsed_serve_args(args)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "0.5", "abc"])
def test_sse_keep_alive_interval_non_integer(serve_parser, value):
    """Non-integer values fail argparse's int parsing with SystemExit."""
    with pytest.raises(SystemExit):
        serve_parser.parse_args(args=["--sse-keep-alive-interval", value])


@pytest.mark.parametrize(
    "cli_args, expected_middleware",
    [
        (
            ["--middleware", "middleware1", "--middleware", "middleware2"],
            ["middleware1", "middleware2"],
        ),
        ([], []),
    ],
)
def test_middleware(serve_parser, cli_args, expected_middleware):
    """Ensure multiple middleware args are parsed properly."""
    args = serve_parser.parse_args(args=cli_args)
    assert args.middleware == expected_middleware


def test_reasoning_effort_map_parsing(serve_parser):
    args = serve_parser.parse_args(
        args=["--reasoning-effort-map", '{"medium": "low", "xhigh": "max"}']
    )
    validate_parsed_serve_args(args)
    assert args.reasoning_effort_map == {"medium": "low", "xhigh": "max"}


@pytest.mark.parametrize("value", ['{"ultra": "max"}', '{"medium": 1}', '["medium"]'])
def test_reasoning_effort_map_rejects_invalid(serve_parser, value):
    """Typos in the efforts being mapped fail at startup, not silently."""
    args = serve_parser.parse_args(args=["--reasoning-effort-map", value])
    with pytest.raises(ValueError, match="--reasoning-effort-map"):
        validate_parsed_serve_args(args)


def test_default_chat_template_kwargs_parsing(serve_parser):
    """Ensure default_chat_template_kwargs JSON is parsed correctly."""
    args = serve_parser.parse_args(
        args=["--default-chat-template-kwargs", '{"enable_thinking": false}']
    )
    assert args.default_chat_template_kwargs == {"enable_thinking": False}


def test_default_chat_template_kwargs_complex(serve_parser):
    """Ensure complex default_chat_template_kwargs JSON is parsed correctly."""
    kwargs_json = '{"enable_thinking": false, "custom_param": "value", "num": 42}'
    args = serve_parser.parse_args(args=["--default-chat-template-kwargs", kwargs_json])
    assert args.default_chat_template_kwargs == {
        "enable_thinking": False,
        "custom_param": "value",
        "num": 42,
    }


def test_default_chat_template_kwargs_default_none(serve_parser):
    """Ensure default_chat_template_kwargs defaults to None."""
    args = serve_parser.parse_args(args=[])
    assert args.default_chat_template_kwargs is None


@pytest.mark.parametrize(
    "default_kwargs,cohere_format,tokenizer_mode,expected",
    [
        (None, "cmd3", "cohere", {"cohere_format": "cmd3"}),
        (None, "cmd4", "cohere", {"cohere_format": "cmd4"}),
        (None, "cmd4", "mistral", {}),
        (None, "cmd4", "hf", {}),
        (None, "cmd4", "auto", {}),
        (None, "cmd4", None, {}),
        (
            {"cohere_format": "cmd4", "custom": True},
            "cmd3",
            "cohere",
            {"cohere_format": "cmd4", "custom": True},
        ),
        ({"custom": True}, "cmd3", "mistral", {"custom": True}),
    ],
)
def test_resolve_default_chat_template_kwargs(
    default_kwargs, cohere_format, tokenizer_mode, expected
):
    args = SimpleNamespace(
        default_chat_template_kwargs=default_kwargs,
        cohere_format=cohere_format,
    )

    assert (
        cli_args_module.resolve_default_chat_template_kwargs(
            args, tokenizer_mode=tokenizer_mode
        )
        == expected
    )


def test_default_chat_template_kwargs_invalid_json(serve_parser):
    """Ensure invalid JSON raises an error."""
    with pytest.raises(SystemExit):
        serve_parser.parse_args(
            args=["--default-chat-template-kwargs", "not valid json"]
        )


@pytest.mark.parametrize(
    "args, raises",
    [
        (["user/model"], None),
        (["user/model", "--served-model-name", "model"], None),
        (["--served-model-name", "model", "user/model"], ValueError),
        (["--served-model-name", "model", "--config", "config.yaml"], None),
        (["--served-model-name", "model", "--config", "config.yaml"], ValueError),
    ],
    ids=[
        "model_tag_only",
        "model_tag_with_served_model_name",
        "served_model_name_before_model_tag",
        "served_model_name_with_model_in_config",
        "served_model_name_with_no_model_in_config",
    ],
)
def test_served_model_name_parsing(tmp_path, vllm_parser, args, raises):
    """Ensure that users don't misuse --served-model-name and end up with the default
    model tag instead of the one they intended to serve."""
    # Call the serve subparser
    args.insert(0, "serve")
    # Create a dummy config file if the test case includes it
    if "config.yaml" in args:
        # Create a dummy config file if the test case includes it
        config_path = tmp_path / "config.yaml"
        config_path.write_text("model: user/model" if raises is None else "port: 8000")
        args[args.index("config.yaml")] = config_path.as_posix()
    # Do the parsing and check for expected exceptions or values
    if raises is None:
        parsed_args = vllm_parser.parse_args(args=args)
        expected = "user/model"
        assert parsed_args.model_tag == expected or parsed_args.model == expected
    else:
        with pytest.raises(raises):
            vllm_parser.parse_args(args=args)


### Tests for LoRA target modules parsing
def test_lora_target_modules_single(serve_parser):
    """Test parsing single lora-target-modules argument."""
    args = serve_parser.parse_args(
        args=["--enable-lora", "--lora-target-modules", "o_proj"]
    )
    assert args.lora_target_modules == ["o_proj"]


def test_lora_target_modules_multiple(serve_parser):
    """Test parsing multiple lora-target-modules arguments."""
    args = serve_parser.parse_args(
        args=[
            "--enable-lora",
            "--lora-target-modules",
            "o_proj",
            "qkv_proj",
            "down_proj",
        ]
    )
    assert args.lora_target_modules == ["o_proj", "qkv_proj", "down_proj"]


def test_lora_target_modules_default_none(serve_parser):
    """Test that lora-target-modules defaults to None."""
    args = serve_parser.parse_args(args=[])
    assert args.lora_target_modules is None


def test_skip_model_name_validation_env_fallback(monkeypatch, caplog_vllm):
    monkeypatch.setenv("VLLM_SKIP_MODEL_NAME_VALIDATION", "1")

    assert resolve_skip_model_name_validation(False) is True
    assert any(
        "VLLM_SKIP_MODEL_NAME_VALIDATION" in message for message in caplog_vllm.messages
    )


def test_skip_model_name_validation_flag_wins_over_deprecated_env(monkeypatch):
    monkeypatch.setenv("VLLM_SKIP_MODEL_NAME_VALIDATION", "0")

    assert resolve_skip_model_name_validation(True) is True
    assert resolve_skip_model_name_validation(False) is False


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [([], False), (["--keep-alive-on-engine-death"], True)],
)
def test_keep_alive_on_engine_death(serve_parser, cli_args, expected):
    args = serve_parser.parse_args(args=cli_args)
    assert args.keep_alive_on_engine_death is expected


def test_keep_alive_on_engine_death_env_fallback(
    monkeypatch, caplog_vllm, disable_log_dedup
):
    monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "1")

    assert resolve_keep_alive_on_engine_death(False) is True
    assert any(
        "VLLM_KEEP_ALIVE_ON_ENGINE_DEATH" in message for message in caplog_vllm.messages
    )


def test_keep_alive_on_engine_death_flag_wins_over_deprecated_env(monkeypatch):
    monkeypatch.setenv("VLLM_KEEP_ALIVE_ON_ENGINE_DEATH", "0")

    assert resolve_keep_alive_on_engine_death(True) is True
