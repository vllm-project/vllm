# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from argparse import ArgumentError
from contextlib import AbstractContextManager, nullcontext
from dataclasses import replace
from typing import Annotated, Literal
from unittest.mock import patch

import pytest
from pydantic import Field

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    CompilationConfig,
    LoggingConfig,
    ModelConfig,
    config,
)
from vllm.config.utils import is_runtime_default
from vllm.engine.arg_utils import (
    EngineArgs,
    _expand_json_human_readable_numbers,
    contains_type,
    get_kwargs,
    get_type,
    get_type_hints,
    is_not_builtin,
    is_type,
    literal_to_kwargs,
    optional_type,
    parse_type,
)
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize(
    ("type", "value", "expected"),
    [
        (int, "42", 42),
        (float, "3.14", 3.14),
        (str, "Hello World!", "Hello World!"),
        (json.loads, '{"foo":1,"bar":2}', {"foo": 1, "bar": 2}),
    ],
)
def test_parse_type(type, value, expected):
    parse_type_func = parse_type(type)
    assert parse_type_func(value) == expected


def test_optional_type():
    optional_type_func = optional_type(int)
    assert optional_type_func("None") is None
    assert optional_type_func("42") == 42


def test_watermark_config_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "dummy",
            "--watermark-config",
            (
                '{"algorithm":"dual_key_gumbel","key":42,"prf":"philox","alpha":0.25,'
                '"allow_target_only_watermarking":true}'
            ),
        ]
    )

    config = EngineArgs.from_cli_args(args).create_watermark_config()

    assert config is not None
    assert config.algorithm == "dual_key_gumbel"
    assert config.key == 42
    assert config.alpha == 0.25
    assert config.context_width == 4
    assert config.deduplicate_contexts == "single_turn"
    assert config.deduplicate_contexts_max_history == 8192
    assert config.prf == "philox"
    assert config.allow_target_only_watermarking

    args = parser.parse_args(
        [
            "--model",
            "dummy",
            "--watermark-config",
            (
                '{"key":42,"deduplicate_contexts":"none",'
                '"deduplicate_contexts_max_history":32}'
            ),
        ]
    )
    config = EngineArgs.from_cli_args(args).create_watermark_config()

    assert config is not None
    assert config.deduplicate_contexts == "none"
    assert config.deduplicate_contexts_max_history == 32

    args = parser.parse_args(
        ["--model", "dummy", "--watermark-config", '{"key":42,"enforce":true}']
    )
    config = EngineArgs.from_cli_args(args).create_watermark_config()
    assert config is not None
    assert config.enforce is True


def test_watermark_config_cli_reads_key_file(tmp_path):
    """A mounted secret keeps the key off the command line."""
    key_file = tmp_path / "watermark_key"
    key_file.write_text("1234567890\n")
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "dummy",
            "--watermark-config",
            json.dumps({"key_file": str(key_file)}),
        ]
    )

    config = EngineArgs.from_cli_args(args).create_watermark_config()

    assert config is not None
    assert config.key == 1234567890


@pytest.mark.parametrize(
    "option",
    ["--gpu-memory-utilization", "--device-memory-utilization"],
)
def test_memory_utilization_cli_aliases(option):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = EngineArgs.from_cli_args(parser.parse_args([option, "0.8"]))

    assert args.gpu_memory_utilization == 0.8


def test_device_memory_utilization_property():
    config = CacheConfig(gpu_memory_utilization=0.8)

    assert config.device_memory_utilization == 0.8

    config.device_memory_utilization = 0.7
    assert config.gpu_memory_utilization == 0.7


@pytest.mark.parametrize(
    "options",
    [
        [
            "--engram-config",
            '{"cpu_offload": false, "embedding_across_dp": true}',
        ],
        [
            "--engram-config.cpu_offload",
            "false",
            "--engram-config.embedding_across_dp",
            "true",
        ],
    ],
)
def test_engram_config_cli(options):
    """JSON and dotted CLI options independently control Engram settings."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = EngineArgs.from_cli_args(parser.parse_args(options))
    assert args.engram_config is not None
    assert args.engram_config.cpu_offload is False
    assert args.engram_config.embedding_across_dp is True


@pytest.mark.parametrize(
    "options,provided,dp_shared_memory",
    [
        ([], False, False),
        (["--engram-config", "{}"], True, None),
        (
            ["--engram-config", '{"dp_shared_memory": true}'],
            True,
            True,
        ),
        (["--engram-config.dp_shared_memory", "true"], True, True),
    ],
)
def test_engram_config_cli_optional(options, provided, dp_shared_memory):
    """Explicit configs honor defaults and the JSON/dotted DP shared-memory flag."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = EngineArgs.from_cli_args(parser.parse_args(options))
    assert (args.engram_config is not None) == provided
    if provided:
        assert args.engram_config.cpu_offload is True
        assert args.engram_config.dp_shared_memory is dp_shared_memory


@pytest.mark.parametrize(
    ("type_hint", "type", "expected"),
    [
        (int, int, True),
        (int, float, False),
        (list[int], list, True),
        (list[int], tuple, False),
        (Literal[0, 1], Literal, True),
    ],
)
def test_is_type(type_hint, type, expected):
    assert is_type(type_hint, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "type", "expected"),
    [
        ({float, int}, int, True),
        ({int, tuple}, int, True),
        ({int, tuple[int]}, int, True),
        ({int, tuple[int, ...]}, int, True),
        ({int, tuple[int]}, float, False),
        ({int, tuple[int, ...]}, float, False),
        ({str, Literal["x", "y"]}, Literal, True),
    ],
)
def test_contains_type(type_hints, type, expected):
    assert contains_type(type_hints, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "type", "expected"),
    [
        ({int, float}, int, int),
        ({int, float}, str, None),
        ({str, Literal["x", "y"]}, Literal, Literal["x", "y"]),
    ],
)
def test_get_type(type_hints, type, expected):
    assert get_type(type_hints, type) == expected


@pytest.mark.parametrize(
    ("type_hints", "expected"),
    [
        ({Literal[1, 2]}, {"type": int, "choices": [1, 2]}),
        ({str, Literal["x", "y"]}, {"type": str, "metavar": ["x", "y"]}),
        ({Literal[1, "a"]}, Exception),
    ],
)
def test_literal_to_kwargs(type_hints, expected):
    context: AbstractContextManager[object] = nullcontext()
    if expected is Exception:
        context = pytest.raises(expected)
    with context:
        assert literal_to_kwargs(type_hints) == expected


@config
class NestedConfig:
    field: int = 1
    """field"""


@config
class DummyConfig:
    regular_bool: bool = True
    """Regular bool with default True"""
    optional_bool: bool | None = None
    """Optional bool with default None"""

    optional_bool_or_str: bool | str | None = None
    """Optional bool-or-str with default None"""

    optional_literal: Literal["x", "y"] | None = None
    """Optional literal with default None"""
    tuple_n: tuple[int, ...] = Field(default_factory=lambda: (1, 2, 3))
    """Tuple with variable length"""
    tuple_2: tuple[int, int] = Field(default_factory=lambda: (1, 2))
    """Tuple with fixed length"""
    list_n: list[int] = Field(default_factory=lambda: [1, 2, 3])
    """List with variable length"""
    list_literal: list[Literal[1, 2]] = Field(default_factory=list)
    """List with literal choices"""
    list_union: list[str | type[object]] = Field(default_factory=list)
    """List with union type"""
    set_n: set[int] = Field(default_factory=lambda: {1, 2, 3})
    """Set with variable length"""
    literal_literal: Literal[Literal[1], Literal[2]] = 1
    """Literal of literals with default 1"""
    json_tip: dict = Field(default_factory=dict)
    """Dict which will be JSON in CLI"""
    nested_config: NestedConfig = Field(default_factory=NestedConfig)
    """Nested config"""


@pytest.mark.parametrize(
    ("type_hint", "expected"),
    [
        (int, False),
        (DummyConfig, True),
    ],
)
def test_is_not_builtin(type_hint, expected):
    assert is_not_builtin(type_hint) == expected


@pytest.mark.parametrize(
    ("type_hint", "expected"),
    [
        (Annotated[int, "annotation"], {int}),
        (int | None, {int, type(None)}),
        (Annotated[int | None, "annotation"], {int, type(None)}),
        (Annotated[int, "annotation"] | None, {int, type(None)}),
    ],
    ids=["Annotated", "or_None", "Annotated_or_None", "or_None_Annotated"],
)
def test_get_type_hints(type_hint, expected):
    assert get_type_hints(type_hint) == expected


@pytest.fixture
def dummy_config_kwargs():
    return get_kwargs(DummyConfig)


def test_get_kwargs(dummy_config_kwargs):
    kwargs = dummy_config_kwargs
    # bools should not have their type set
    assert kwargs["regular_bool"].get("type") is None
    assert kwargs["optional_bool"].get("type") is None
    # optional bool-or-str should accept an optional string value
    assert kwargs["optional_bool_or_str"]["type"] is str
    assert kwargs["optional_bool_or_str"]["nargs"] == "?"
    assert kwargs["optional_bool_or_str"]["const"] is True
    assert "action" not in kwargs["optional_bool_or_str"]
    # optional literals should have None as a choice
    assert kwargs["optional_literal"]["choices"] == ["x", "y", None]
    # tuples should have the correct nargs
    assert kwargs["tuple_n"]["nargs"] == "+"
    assert kwargs["tuple_2"]["nargs"] == 2
    # lists should work
    assert kwargs["list_n"]["type"] is int
    assert kwargs["list_n"]["nargs"] == "+"
    # lists with literals should have the correct choices
    assert kwargs["list_literal"]["type"] is int
    assert kwargs["list_literal"]["nargs"] == "+"
    assert kwargs["list_literal"]["choices"] == [1, 2]
    # lists with unions should become str type.
    # If not, we cannot know which type to use for parsing
    assert kwargs["list_union"]["type"] is str
    # sets should work like lists
    assert kwargs["set_n"]["type"] is int
    assert kwargs["set_n"]["nargs"] == "+"
    # literals of literals should have merged choices
    assert kwargs["literal_literal"]["choices"] == [1, 2]
    # dict should have json tip in help
    json_tip = "Should either be a valid JSON string or JSON keys"
    assert json_tip in kwargs["json_tip"]["help"]
    # nested config should construct the nested config
    assert kwargs["nested_config"]["type"]('{"field": 2}') == NestedConfig(2)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["--optional-literal", "None"], None),
        (["--optional-literal", ""], None),
        (["--optional-literal", "x"], "x"),
    ],
)
def test_optional_handling(args, expected, dummy_config_kwargs):
    parser = FlexibleArgumentParser()
    parser.add_argument("--optional-literal", **dummy_config_kwargs["optional_literal"])

    assert parser.parse_args(args).optional_literal is expected
    assert "None" in parser.format_help()


def test_jit_monitor_verbose_arg():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--jit-monitor-verbose"])

    assert args.jit_monitor_verbose
    assert EngineArgs(model="test", jit_monitor_verbose=True).jit_monitor_verbose


@pytest.mark.parametrize("mode", ["warn", "error"])
def test_jit_monitor_mode_arg(mode):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--jit-monitor-mode", mode])

    assert args.jit_monitor_mode == mode
    engine_args = EngineArgs(model="test", jit_monitor_mode=mode)
    assert engine_args.jit_monitor_mode == mode
    assert engine_args.create_observability_config().jit_monitor_mode == mode


def test_sleep_mode_backend_arg():
    """A plugin-registered sleep-mode backend can be selected from the CLI."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    engine_args = EngineArgs.from_cli_args(
        parser.parse_args(["--model", "facebook/opt-125m"])
    )
    assert engine_args.sleep_mode_backend == "cumem"

    args = parser.parse_args(
        ["--model", "facebook/opt-125m", "--sleep-mode-backend", "my_backend"]
    )
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.sleep_mode_backend == "my_backend"
    assert engine_args.create_model_config().sleep_mode_backend == "my_backend"


def test_hf_token_get_kwargs():
    kwargs = get_kwargs(ModelConfig)["hf_token"]

    assert kwargs["type"] is str
    assert kwargs["nargs"] == "?"
    assert kwargs["const"] is True
    assert "action" not in kwargs


@pytest.mark.parametrize(
    ("cli_args", "expected"),
    [
        ([], None),
        (["--hf-token"], True),
        (["--hf-token", "hf_secret"], "hf_secret"),
        (["--hf-token", "None"], "None"),
    ],
)
def test_hf_token_cli_arg(cli_args, expected):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    args = parser.parse_args(cli_args)

    assert args.hf_token == expected


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        (None, dict()),
        ('{"video": {"num_frames": 123} }', {"video": {"num_frames": 123}}),
        (
            '{"video": {"num_frames": 123, "fps": 1.0, "foo": "bar"}, "image": {"foo": "bar"} }',  # noqa
            {
                "video": {"num_frames": 123, "fps": 1.0, "foo": "bar"},
                "image": {"foo": "bar"},
            },
        ),
    ],
)
def test_media_io_kwargs_parser(arg, expected):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    if arg is None:
        args = parser.parse_args([])
    else:
        args = parser.parse_args(["--media-io-kwargs", arg])

    assert args.media_io_kwargs == expected


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-O", "1"], "1"),
        (["-O", "2"], "2"),
        (["-O", "3"], "3"),
        (["-O0"], "0"),
        (["-O1"], "1"),
        (["-O2"], "2"),
        (["-O3"], "3"),
    ],
)
def test_optimization_level(args, expected):
    """Test space-separated optimization levels (-O 1, -O 2, -O 3) map to
    optimization_level.
    """
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed_args = parser.parse_args(args)
    assert parsed_args.optimization_level == expected
    assert is_runtime_default(parsed_args.compilation_config.mode)


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["-cc.mode=0"], 0),
        (["-cc.mode=1"], 1),
        (["-cc.mode=2"], 2),
        (["-cc.mode=3"], 3),
    ],
)
def test_mode_parser(args, expected):
    """Test compilation config modes (-cc.mode=int) map to compilation_config."""
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    parsed_args = parser.parse_args(args)
    assert parsed_args.compilation_config.mode == expected


def test_logging_config_dict():
    """`EngineArgs(logging_config={...})` builds a `LoggingConfig`, like the
    other config dicts, instead of failing later when logging is configured."""
    args = EngineArgs(model="test", logging_config={"log_level": "DEBUG"})
    assert args.logging_config == LoggingConfig(log_level="DEBUG")
    assert args.create_logging_config().log_level == "DEBUG"


def test_compilation_config():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    # default value
    args = parser.parse_args([])
    assert args.compilation_config == CompilationConfig()

    # set to string form of a dict
    args = parser.parse_args(
        [
            "-cc",
            '{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8], "backend": "eager"}',
        ]
    )
    assert (
        args.compilation_config.mode == 3
        and args.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
        and args.compilation_config.backend == "eager"
    )

    # set to string form of a dict
    args = parser.parse_args(
        [
            (
                "--compilation-config="
                '{"mode": 3, "cudagraph_capture_sizes": [1, 2, 4, 8], '
                '"backend": "inductor"}'
            ),
        ]
    )
    assert (
        args.compilation_config.mode == 3
        and args.compilation_config.cudagraph_capture_sizes == [1, 2, 4, 8]
        and args.compilation_config.backend == "inductor"
    )


def test_enable_triton_autotune():
    from vllm.config.kernel import KernelConfig

    assert is_runtime_default(KernelConfig().enable_triton_autotune)
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    # Dotted form
    args = parser.parse_args(["--kernel-config.enable_triton_autotune", "true"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.kernel_config.enable_triton_autotune is True

    # Shorthand form
    args = parser.parse_args(["--enable-triton-autotune"])
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.enable_triton_autotune is True
    assert engine_args.create_engine_config().kernel_config.enable_triton_autotune

    # Setting both the shorthand and the config field is an error.
    with pytest.raises(ValueError, match="mutually exclusive"):
        EngineArgs(
            enable_triton_autotune=True,
            kernel_config=KernelConfig(enable_triton_autotune=True),
        ).create_engine_config()


def test_trust_request_mm_kwargs_cli():
    from vllm.entrypoints.common.cli_args import FrontendArgs

    parser = FrontendArgs.add_cli_args(FlexibleArgumentParser())

    args = parser.parse_args([])
    assert not args.trust_request_mm_kwargs

    args = parser.parse_args(["--trust-request-mm-kwargs"])
    assert args.trust_request_mm_kwargs


def test_attention_config():
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())

    # default value
    args = parser.parse_args([])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config == AttentionConfig()

    args = parser.parse_args(
        ["--attention-config", '{"tokenspeed_mla_min_split_kv": 8}']
    )
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.tokenspeed_mla_min_split_kv == 8

    # set backend via dot notation
    args = parser.parse_args(["--attention-config.backend", "FLASH_ATTN"])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASH_ATTN"

    # set backend via --attention-backend shorthand
    args = parser.parse_args(["--attention-backend", "FLASHINFER"])
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_backend is not None
    assert engine_args.attention_backend == "FLASHINFER"

    # set all fields via dot notation
    args = parser.parse_args(
        [
            "--attention-config.backend",
            "FLASH_ATTN",
            "--attention-config.flash_attn_version",
            "3",
            "--attention-config.flash_attn_max_num_splits_for_cuda_graph",
            "16",
            "--attention-config.use_trtllm_attention",
            "true",
            "--attention-config.disable_flashinfer_q_quantization",
            "true",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASH_ATTN"
    assert engine_args.attention_config.flash_attn_version == 3
    assert engine_args.attention_config.flash_attn_max_num_splits_for_cuda_graph == 16
    assert engine_args.attention_config.use_trtllm_attention is True
    assert engine_args.attention_config.disable_flashinfer_q_quantization is True

    # set to string form of a dict with all fields
    args = parser.parse_args(
        [
            (
                "--attention-config="
                '{"backend": "FLASHINFER", "flash_attn_version": 2, '
                '"flash_attn_max_num_splits_for_cuda_graph": 8, '
                '"use_trtllm_attention": false, '
                '"disable_flashinfer_q_quantization": false}'
            ),
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    assert engine_args.attention_config.backend is not None
    assert engine_args.attention_config.backend.name == "FLASHINFER"
    assert engine_args.attention_config.flash_attn_version == 2
    assert engine_args.attention_config.flash_attn_max_num_splits_for_cuda_graph == 8
    assert engine_args.attention_config.use_trtllm_attention is False
    assert engine_args.attention_config.disable_flashinfer_q_quantization is False

    # test --attention-backend flows into VllmConfig.attention_config
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-backend",
            "FLASH_ATTN",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.attention_config.backend == AttentionBackendEnum.FLASH_ATTN

    # test --attention-backend auto keeps automatic selection
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-backend",
            "auto",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.attention_config.backend is None

    # test --attention-config.backend flows into VllmConfig.attention_config
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-config.backend",
            "FLASHINFER",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.attention_config.backend == AttentionBackendEnum.FLASHINFER

    # test --attention-backend and --attention-config.backend are mutually exclusive
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--attention-backend",
            "FLASH_ATTN",
            "--attention-config.backend",
            "FLASHINFER",
        ]
    )
    assert args is not None
    engine_args = EngineArgs.from_cli_args(args)
    with pytest.raises(ValueError, match="mutually exclusive"):
        engine_args.create_engine_config()


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("from_cli", [False, True], ids=["python", "cli"])
def test_attention_backend_rejects_torch_sdpa(from_cli):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    if from_cli:
        parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
        args = parser.parse_args(
            [
                "--model",
                "facebook/opt-125m",
                "--attention-backend",
                "TORCH_SDPA",
            ]
        )
        engine_args = EngineArgs.from_cli_args(args)
    else:
        engine_args = EngineArgs(
            model="facebook/opt-125m",
            attention_backend=AttentionBackendEnum.TORCH_SDPA,
        )

    with pytest.raises(
        ValueError,
        match="only supported for multi-modal encoder attention",
    ):
        engine_args.create_engine_config()


def test_multi_node_world_size_includes_pcp():
    """PCP expands the process world size, so the --nnodes divisibility check
    must include it. Without this, TP=1/PCP=2 over 2 nodes computes a world
    size of 1 and the launch is rejected before the engine starts."""
    engine_args = EngineArgs(
        model="facebook/opt-125m",
        tensor_parallel_size=1,
        prefill_context_parallel_size=2,
        nnodes=2,
    )
    vllm_config = engine_args.create_engine_config()
    assert vllm_config.parallel_config.world_size == 2


def test_parallel_group_sizes_cli():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        ["-tp", "4", "-tp.q_proj", "2", "-dcp.indexer", "2", "-dcp", "2"]
    )
    assert args.tensor_parallel_size == 4
    assert args.tensor_parallel_group_sizes == {"q_proj": 2}
    assert args.decode_context_parallel_size == 2
    assert args.decode_context_parallel_group_sizes == {"indexer": 2}


def test_data_parallel_coordinator_startup_timeout_flows_into_parallel_config():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--model",
            "facebook/opt-125m",
            "--data-parallel-coordinator-startup-timeout-seconds",
            "300",
        ]
    )

    config = EngineArgs.from_cli_args(args).create_engine_config()

    assert (
        config.parallel_config.data_parallel_coordinator_startup_timeout_seconds == 300
    )


def test_prefix_cache_default():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args([])

    # should be None by default (depends on model).
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.enable_prefix_caching is None
    assert engine_args.prefix_cache_retention_interval == 0

    # with flag to turn it on.
    args = parser.parse_args(["--enable-prefix-caching"])
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.enable_prefix_caching

    # with disable flag to turn it off.
    args = parser.parse_args(["--no-enable-prefix-caching"])
    engine_args = EngineArgs.from_cli_args(args=args)
    assert not engine_args.enable_prefix_caching

    args = parser.parse_args(["--prefix-cache-retention-interval", "64"])
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.prefix_cache_retention_interval == 64


@pytest.mark.parametrize(
    ("arg", "expected", "option"),
    [
        (None, None, "mm-processor-kwargs"),
        ("{}", {}, "mm-processor-kwargs"),
        ('{"num_crops": 4}', {"num_crops": 4}, "mm-processor-kwargs"),
        ('{"foo": {"bar": "baz"}}', {"foo": {"bar": "baz"}}, "mm-processor-kwargs"),
    ],
)
def test_composite_arg_parser(arg, expected, option):
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    if arg is None:
        args = parser.parse_args([])
    else:
        args = parser.parse_args([f"--{option}", arg])
    assert getattr(args, option.replace("-", "_")) == expected


def test_human_readable_model_len():
    # `exit_on_error` disabled to test invalid values below
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(exit_on_error=False))

    args = parser.parse_args([])
    assert args.max_model_len is None

    args = parser.parse_args(["--max-model-len", "1024"])
    assert args.max_model_len == 1024

    # Lower
    args = parser.parse_args(["--max-model-len", "1m"])
    assert args.max_model_len == 1_000_000
    args = parser.parse_args(["--max-model-len", "10k"])
    assert args.max_model_len == 10_000
    args = parser.parse_args(["--max-model-len", "2g"])
    assert args.max_model_len == 2_000_000_000
    args = parser.parse_args(["--max-model-len", "2t"])
    assert args.max_model_len == 2_000_000_000_000

    # Capital
    args = parser.parse_args(["--max-model-len", "3K"])
    assert args.max_model_len == 2**10 * 3
    args = parser.parse_args(["--max-model-len", "10M"])
    assert args.max_model_len == 2**20 * 10
    args = parser.parse_args(["--max-model-len", "4G"])
    assert args.max_model_len == 2**30 * 4
    args = parser.parse_args(["--max-model-len", "4T"])
    assert args.max_model_len == 2**40 * 4

    # Decimal values
    args = parser.parse_args(["--max-model-len", "10.2k"])
    assert args.max_model_len == 10200
    # ..truncated to the nearest int
    args = parser.parse_args(["--max-model-len", "10.2123451234567k"])
    assert args.max_model_len == 10212
    args = parser.parse_args(["--max-model-len", "10.2123451234567m"])
    assert args.max_model_len == 10212345
    args = parser.parse_args(["--max-model-len", "10.2123451234567g"])
    assert args.max_model_len == 10212345123
    args = parser.parse_args(["--max-model-len", "10.2123451234567t"])
    assert args.max_model_len == 10212345123456

    # Special value -1 for auto-fit to GPU memory
    args = parser.parse_args(["--max-model-len", "-1"])
    assert args.max_model_len == -1

    # 'auto' is an alias for -1
    args = parser.parse_args(["--max-model-len", "auto"])
    assert args.max_model_len == -1
    args = parser.parse_args(["--max-model-len", "AUTO"])
    assert args.max_model_len == -1

    # Invalid (do not allow decimals with binary multipliers)
    for invalid in ["1a", "pwd", "10.24", "1.23M", "1.22T"]:
        with pytest.raises(ArgumentError):
            parser.parse_args(["--max-model-len", invalid])


def test_human_readable_other_args():
    # Test human-readable parsing for other integer args
    # that were added to use human_readable_int parser
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser(exit_on_error=False))

    # Test max_num_scheduled_tokens
    args = parser.parse_args(["--max-num-scheduled-tokens", "1024"])
    assert args.max_num_scheduled_tokens == 1024
    args = parser.parse_args(["--max-num-scheduled-tokens", "2k"])
    assert args.max_num_scheduled_tokens == 2_000
    args = parser.parse_args(["--max-num-scheduled-tokens", "4K"])
    assert args.max_num_scheduled_tokens == 2**10 * 4
    args = parser.parse_args(["--max-num-scheduled-tokens", "10.5k"])
    assert args.max_num_scheduled_tokens == 10500

    # Test kv_cache_memory_bytes (existing human-readable arg)
    args = parser.parse_args(["--kv-cache-memory-bytes", "100000"])
    assert args.kv_cache_memory_bytes == 100000
    args = parser.parse_args(["--kv-cache-memory-bytes", "100k"])
    assert args.kv_cache_memory_bytes == 100_000
    args = parser.parse_args(["--kv-cache-memory-bytes", "1M"])
    assert args.kv_cache_memory_bytes == 2**20
    args = parser.parse_args(["--kv-cache-memory-bytes", "1m"])
    assert args.kv_cache_memory_bytes == 1_000_000

    # Test max_num_batched_tokens (existing human-readable arg)
    args = parser.parse_args(["--max-num-batched-tokens", "1024"])
    assert args.max_num_batched_tokens == 1024
    args = parser.parse_args(["--max-num-batched-tokens", "2k"])
    assert args.max_num_batched_tokens == 2_000
    args = parser.parse_args(["--max-num-batched-tokens", "4K"])
    assert args.max_num_batched_tokens == 2**10 * 4


def test_numa_bind_args():
    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(
        [
            "--numa-bind",
            "--numa-bind-nodes",
            "0",
            "0",
            "1",
            "1",
            "--numa-bind-cpus",
            "0-3",
            "4-7",
            "8-11",
            "12-15",
        ]
    )
    engine_args = EngineArgs.from_cli_args(args=args)
    assert engine_args.numa_bind is True
    assert engine_args.numa_bind_nodes == [0, 0, 1, 1]
    assert engine_args.numa_bind_cpus == ["0-3", "4-7", "8-11", "12-15"]

    # Unset means auto; --no-numa-bind disables explicitly.
    assert EngineArgs.from_cli_args(args=parser.parse_args([])).numa_bind is None
    args = parser.parse_args(["--no-numa-bind"])
    assert EngineArgs.from_cli_args(args=args).numa_bind is False


def test_ir_op_priority():
    from vllm.config.kernel import IrOpPriorityConfig, KernelConfig

    ir_op_priority = IrOpPriorityConfig(rms_norm=["vllm_c"])
    cfg1 = EngineArgs(ir_op_priority=ir_op_priority).create_engine_config()
    cfg2 = EngineArgs(
        kernel_config=KernelConfig(ir_op_priority=ir_op_priority)
    ).create_engine_config()
    assert cfg1.kernel_config.ir_op_priority == cfg2.kernel_config.ir_op_priority

    with pytest.raises(ValueError, match="rms_norm"):
        _ = EngineArgs(
            ir_op_priority=ir_op_priority,
            kernel_config=KernelConfig(ir_op_priority=ir_op_priority),
        ).create_engine_config()


def test_ir_op_priority_deprecation_warning(caplog_vllm, disable_log_dedup):
    """Setting ir_op_priority warns users because vLLM IR is being removed."""
    from vllm.config.kernel import IrOpPriorityConfig, KernelConfig

    msg = "ir_op_priority (--ir-op-priority) is deprecated"

    # Platform defaults fill ir_op_priority; copying the config must not warn.
    cfg = EngineArgs().create_engine_config()
    replace(cfg.kernel_config, moe_backend="triton")
    assert msg not in caplog_vllm.text

    ir_op_priority = IrOpPriorityConfig(rms_norm=["vllm_c"])
    EngineArgs(ir_op_priority=ir_op_priority).create_engine_config()
    assert msg in caplog_vllm.text

    caplog_vllm.clear()
    kernel_config = KernelConfig(ir_op_priority=ir_op_priority)
    EngineArgs(kernel_config=kernel_config).create_engine_config()
    assert msg in caplog_vllm.text


@pytest.mark.parametrize(
    ("input_json", "expected_json"),
    [
        # Decimal suffixes (lowercase)
        ('{"x": 80g}', '{"x": 80000000000}'),
        ('{"x": 1k}', '{"x": 1000}'),
        ('{"x": 5m}', '{"x": 5000000}'),
        ('{"x": 2t}', '{"x": 2000000000000}'),
        # Binary suffixes (uppercase)
        ('{"x": 1K}', f'{{"x": {2**10}}}'),
        ('{"x": 1G}', f'{{"x": {2**30}}}'),
        # Decimal values
        ('{"x": 1.5g}', '{"x": 1500000000}'),
        # Quoted strings must NOT be modified
        ('{"my_key": 80g}', '{"my_key": 80000000000}'),
        ('{"name": "80g"}', '{"name": "80g"}'),
        ('{"model_name": "foo_bar"}', '{"model_name": "foo_bar"}'),
        # Multiple values
        ('{"a": 1k, "b": 2m}', '{"a": 1000, "b": 2000000}'),
        # Plain numbers are untouched
        ('{"x": 42}', '{"x": 42}'),
        # Nested JSON
        ('{"outer": {"inner": 10g}}', '{"outer": {"inner": 10000000000}}'),
    ],
)
def test_expand_json_human_readable_numbers(input_json, expected_json):
    assert _expand_json_human_readable_numbers(input_json) == expected_json


@pytest.mark.parametrize(
    "uri",
    ["s3://bucket/model", "gs://bucket/model", "az://container/model"],
)
def test_cloud_storage_uri_skips_get_model_path(uri, monkeypatch):
    """Cloud storage URIs should not be passed to get_model_path()
    when HF_HUB_OFFLINE=1, as they are not valid HF repo IDs."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    args = EngineArgs(model=uri)
    # model should remain the original cloud URI, not raise
    assert args.model == uri


def test_cloud_storage_tokenizer_skips_get_model_path(monkeypatch):
    """Cloud storage tokenizer URI should not be passed to
    get_model_path() when HF_HUB_OFFLINE=1."""
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)

    args = EngineArgs(model="s3://bucket/model", tokenizer="s3://bucket/tokenizer")
    assert args.model == "s3://bucket/model"
    assert args.tokenizer == "s3://bucket/tokenizer"


class TestDeviceIds:
    @pytest.mark.parametrize("device_ids", [[0, 2], [-1]])
    def test_device_ids_with_cvd_out_of_range(self, monkeypatch, device_ids):
        """--device-ids index beyond the CVD set raises ValueError."""
        from vllm.platforms import current_platform

        key = current_platform.device_control_env_var
        monkeypatch.setenv(key, "4,5")
        args = EngineArgs(model="m", device_ids=device_ids)
        with pytest.raises(ValueError, match="out of range"):
            args._resolve_device_ids()

    def test_device_ids_with_cvd_resolve_to_physical_ids(self, monkeypatch):
        """--device-ids are CVD-local indices resolved to physical ids."""
        from vllm.platforms import current_platform

        key = current_platform.device_control_env_var
        monkeypatch.setenv(key, "4,5")
        args = EngineArgs(model="m", device_ids=[0, 1])
        assert args._resolve_device_ids() == [4, 5]

    def test_device_ids_with_uuid_cvd_resolve_to_physical_ids(self, monkeypatch):
        """--device-ids support UUID CVD values resolved by the platform."""
        from vllm.platforms import current_platform

        key = current_platform.device_control_env_var
        monkeypatch.setenv(key, "GPU-abcd1234,GPU-ef567890")
        monkeypatch.setattr(
            type(current_platform),
            "device_control_id_to_physical_device_id",
            classmethod(
                lambda cls, device_id: {"GPU-abcd1234": 4, "GPU-ef567890": 5}[device_id]
            ),
        )

        args = EngineArgs(model="m", device_ids=[0, 1])
        assert args._resolve_device_ids() == [4, 5]

    def test_device_ids_with_uuid_args_resolve_to_physical_ids(self, monkeypatch):
        """UUID --device-ids are resolved to physical IDs immediately."""
        from vllm.platforms import current_platform

        monkeypatch.setattr(
            type(current_platform),
            "device_control_id_to_physical_device_id",
            classmethod(lambda cls, device_id: {"GPU-abcd1234": 4}[device_id]),
        )

        args = EngineArgs(model="m", device_ids=["GPU-abcd1234"])
        assert args._resolve_device_ids() == [4]

    def test_device_ids_reject_mixed_integer_and_uuid_args(self):
        """--device-ids must not mix CVD indices and UUIDs."""
        args = EngineArgs(model="m", device_ids=[0, "GPU-abcd1234"])
        with pytest.raises(ValueError, match="must not mix"):
            args._resolve_device_ids()

    def test_no_device_ids(self):
        """No --device-ids returns None."""
        args = EngineArgs(model="m")
        assert args._resolve_device_ids() is None

    def test_cli_parsing(self):
        """--device-ids parses comma-separated string from CLI."""
        parser = FlexibleArgumentParser()
        EngineArgs.add_cli_args(parser)
        parsed = parser.parse_args(["--model", "m", "--device-ids", "0,2,4"])
        assert parsed.device_ids == [0, 2, 4]

    def test_cli_parsing_uuid(self):
        """--device-ids parses comma-separated UUID strings from CLI."""
        parser = FlexibleArgumentParser()
        EngineArgs.add_cli_args(parser)
        parsed = parser.parse_args(
            ["--model", "m", "--device-ids", "GPU-abcd1234,GPU-ef567890"]
        )
        assert parsed.device_ids == ["GPU-abcd1234", "GPU-ef567890"]

    def test_assigned_physical_gpu_ids_are_physical_with_cvd(self, monkeypatch):
        """assigned_physical_gpu_ids are already physical and not composed with CVD."""
        import vllm.platforms.interface as platform_interface
        from vllm.platforms import current_platform

        monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", [4, 5])
        monkeypatch.setenv(current_platform.device_control_env_var, "4,5")

        assert current_platform.device_id_to_physical_device_id(0) == 4
        assert current_platform.device_id_to_physical_device_id(1) == 5
        assert current_platform.logical_device_id_to_visible_device_id(0) == 0
        assert current_platform.logical_device_id_to_visible_device_id(1) == 1

    def test_assigned_physical_gpu_ids_map_to_visible_uuid_cvd(self, monkeypatch):
        """Physical IDs map back to visible ordinals when CVD uses UUIDs."""
        import vllm.platforms.interface as platform_interface
        from vllm.platforms import current_platform

        monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", [5])
        monkeypatch.setenv(
            current_platform.device_control_env_var,
            "GPU-abcd1234,GPU-ef567890",
        )
        monkeypatch.setattr(
            type(current_platform),
            "device_control_id_to_physical_device_id",
            classmethod(
                lambda cls, device_id: {"GPU-abcd1234": 4, "GPU-ef567890": 5}[device_id]
            ),
        )

        assert current_platform.logical_device_id_to_visible_device_id(0) == 1

    def test_device_ids_reject_duplicates(self):
        """--device-ids must not contain duplicate entries."""
        args = EngineArgs(model="m", device_ids=[2, 2])
        with pytest.raises(ValueError, match="duplicates"):
            args._resolve_device_ids()

    def test_cli_parsing_strips_whitespace(self):
        """--device-ids tolerates whitespace around commas."""
        parser = FlexibleArgumentParser()
        EngineArgs.add_cli_args(parser)
        parsed = parser.parse_args(["--model", "m", "--device-ids", "0, 2, 4"])
        assert parsed.device_ids == [0, 2, 4]

    def test_visible_ordinal_to_physical_ignores_assigned_ids(self, monkeypatch):
        """visible_device_id_to_physical_device_id maps torch device ordinals,
        independent of the logical-to-physical mapping.

        Regression test: CustomAllreduce passes device.index (a visible
        ordinal) and must not index into assigned_physical_gpu_ids, which
        raised IndexError for non-identity --device-ids like [2, 3].
        """
        import vllm.platforms.interface as platform_interface
        from vllm.platforms import current_platform

        monkeypatch.setattr(platform_interface, "_assigned_physical_gpu_ids", [2, 3])
        monkeypatch.delenv(current_platform.device_control_env_var, raising=False)

        # CVD unset: visible ordinal == physical ID, even beyond the
        # assigned list's length.
        assert current_platform.visible_device_id_to_physical_device_id(2) == 2
        assert current_platform.visible_device_id_to_physical_device_id(3) == 3

        monkeypatch.setenv(current_platform.device_control_env_var, "4,5")
        assert current_platform.visible_device_id_to_physical_device_id(1) == 5
        with pytest.raises(IndexError, match="out of range"):
            current_platform.visible_device_id_to_physical_device_id(2)


class TestDpDeviceIdSharding:
    def test_dp_supervisor_device_ids_stay_env_relative(self):
        """Regression test: the DP supervisor must pass env-relative indices,
        not physical IDs, because each child re-resolves --device-ids
        against its inherited device-control env var."""
        import argparse

        from vllm.entrypoints.launchers.dp_supervisor import _build_device_ids

        args = argparse.Namespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            device_ids=None,
        )
        assert _build_device_ids(args, local_rank=0) == [0, 1]
        assert _build_device_ids(args, local_rank=1) == [2, 3]

    def test_dp_supervisor_shards_user_device_ids(self):
        """User-provided --device-ids are sharded across DP children."""
        import argparse

        from vllm.entrypoints.launchers.dp_supervisor import _build_device_ids

        args = argparse.Namespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            device_ids=[4, 5, 6, 7],
        )
        assert _build_device_ids(args, local_rank=0) == [4, 5]
        assert _build_device_ids(args, local_rank=1) == [6, 7]
        with pytest.raises(ValueError, match="needs devices"):
            _build_device_ids(args, local_rank=2)

    def test_dp_supervisor_device_ids_accounts_for_pcp(self):
        """Each DP child needs TP * PP * PCP devices."""
        import argparse

        from vllm.entrypoints.launchers.dp_supervisor import _build_device_ids

        args = argparse.Namespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            device_ids=None,
        )
        assert _build_device_ids(args, local_rank=0) == [0, 1, 2, 3]
        assert _build_device_ids(args, local_rank=1) == [4, 5, 6, 7]

        args_with_ids = argparse.Namespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=2,
            device_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        )
        assert _build_device_ids(args_with_ids, local_rank=0) == [0, 1, 2, 3]
        assert _build_device_ids(args_with_ids, local_rank=1) == [4, 5, 6, 7]
        with pytest.raises(ValueError, match="needs devices"):
            _build_device_ids(args_with_ids, local_rank=2)

    def test_dp_rank_shards_user_assigned_gpu_ids(self):
        """get_physical_gpu_ids_for_local_dp_rank slices the user-provided
        --device-ids list instead of recomputing from the env var."""
        from vllm.platforms import current_platform
        from vllm.v1.engine.utils import get_physical_gpu_ids_for_local_dp_rank

        evar = current_platform.device_control_env_var
        assert get_physical_gpu_ids_for_local_dp_rank(
            evar, local_dp_rank=1, world_size=2, user_assigned_gpu_ids=[4, 5, 6, 7]
        ) == [6, 7]
        with pytest.raises(ValueError, match="needs devices"):
            get_physical_gpu_ids_for_local_dp_rank(
                evar, local_dp_rank=2, world_size=2, user_assigned_gpu_ids=[4, 5, 6, 7]
            )


def _warning_text(mock_warning) -> str:
    parts: list[str] = []
    for args, _kwargs in mock_warning.call_args_list:
        if not args:
            continue
        try:
            parts.append(args[0] % args[1:])
        except TypeError:
            parts.append(" ".join(str(arg) for arg in args))
    return "\n".join(parts)


class TestGetBatchDefaults:
    """EngineArgs.get_batch_defaults() memory-probe fallbacks."""

    def _force_gpu_ladder(self, monkeypatch):
        from vllm.platforms import current_platform

        monkeypatch.setattr(current_platform, "is_cpu", lambda: False)
        monkeypatch.setattr(current_platform, "is_tpu", lambda: False)

    def _raise_platform_query(self, monkeypatch):
        from vllm.platforms import current_platform

        def _raise(*_args, **_kwargs):
            raise RuntimeError("Insufficient Permissions")

        monkeypatch.setattr(current_platform, "get_device_total_memory", _raise)
        monkeypatch.setattr(current_platform, "get_device_name", _raise)

    def test_platform_query_failure_uses_torch_memory(self, monkeypatch):
        """NVML/platform failure should use torch visible memory."""
        import torch

        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        self._raise_platform_query(monkeypatch)

        class _FakeProps:
            total_memory = 80 * GiB_bytes
            name = "NVIDIA H200"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device=0: _FakeProps()
        )

        with patch("vllm.engine.arg_utils.logger.warning") as mock_warning:
            batched, seqs = EngineArgs.get_batch_defaults(1)

        text = _warning_text(mock_warning)
        assert "Failed to query device memory/name" in text
        assert "Insufficient Permissions" in text
        assert "conservative" in text
        assert batched[UsageContext.OPENAI_API_SERVER] == 8192
        assert seqs[UsageContext.OPENAI_API_SERVER] == 1024
        assert batched[UsageContext.LLM_CLASS] == 16384
        assert seqs[UsageContext.LLM_CLASS] == 1024

    def test_h200_mig_35gb_uses_high_bw_defaults(self, monkeypatch):
        """H200 2g.35gb is below 70 GiB but still a Hopper slice."""
        import torch

        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        self._raise_platform_query(monkeypatch)

        class _FakeProps:
            total_memory = 35 * GiB_bytes
            name = "NVIDIA H200 MIG 2g.35gb"

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device=0: _FakeProps()
        )

        with patch("vllm.engine.arg_utils.logger.warning") as mock_warning:
            batched, seqs = EngineArgs.get_batch_defaults(1)

        text = _warning_text(mock_warning)
        assert "Failed to query device memory/name" in text
        assert batched[UsageContext.OPENAI_API_SERVER] == 8192
        assert seqs[UsageContext.OPENAI_API_SERVER] == 1024
        assert batched[UsageContext.LLM_CLASS] == 16384
        assert seqs[UsageContext.LLM_CLASS] == 1024

    def test_h200_mig_35gb_high_bw_when_nvml_reports_slice(self, monkeypatch):
        """Correct 35 GiB NVML reading must not keep the small-GPU ladder."""
        from vllm.platforms import current_platform
        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        monkeypatch.setattr(
            current_platform,
            "get_device_total_memory",
            lambda *_args, **_kwargs: 35 * GiB_bytes,
        )
        monkeypatch.setattr(
            current_platform,
            "get_device_name",
            lambda *_args, **_kwargs: "NVIDIA H200 MIG 2g.35gb",
        )

        with patch("vllm.engine.arg_utils.logger.warning") as mock_warning:
            batched, seqs = EngineArgs.get_batch_defaults(1)

        mock_warning.assert_not_called()
        assert batched[UsageContext.OPENAI_API_SERVER] == 8192
        assert seqs[UsageContext.OPENAI_API_SERVER] == 1024

    def test_small_mig_profile_stays_on_small_ladder(self, monkeypatch):
        """1g.18gb is too small for the Hopper/Blackwell token budget."""
        from vllm.platforms import current_platform
        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        monkeypatch.setattr(
            current_platform,
            "get_device_total_memory",
            lambda *_args, **_kwargs: 18 * GiB_bytes,
        )
        monkeypatch.setattr(
            current_platform,
            "get_device_name",
            lambda *_args, **_kwargs: "NVIDIA H200 MIG 1g.18gb",
        )

        batched, seqs = EngineArgs.get_batch_defaults(1)
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256

    def test_a100_mig_stays_on_small_ladder(self, monkeypatch):
        """A100 large-batch regression (#17885) still applies to MIG slices."""
        from vllm.platforms import current_platform
        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        monkeypatch.setattr(
            current_platform,
            "get_device_total_memory",
            lambda *_args, **_kwargs: 40 * GiB_bytes,
        )
        monkeypatch.setattr(
            current_platform,
            "get_device_name",
            lambda *_args, **_kwargs: "NVIDIA A100-SXM4-80GB MIG 3g.40gb",
        )

        batched, seqs = EngineArgs.get_batch_defaults(1)
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256

    def test_non_mig_35gb_stays_on_small_ladder(self, monkeypatch):
        """A 35 GiB consumer GPU is not a Hopper/Blackwell MIG slice."""
        from vllm.platforms import current_platform
        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        monkeypatch.setattr(
            current_platform,
            "get_device_total_memory",
            lambda *_args, **_kwargs: 35 * GiB_bytes,
        )
        monkeypatch.setattr(
            current_platform,
            "get_device_name",
            lambda *_args, **_kwargs: "NVIDIA GeForce RTX 5090",
        )

        batched, seqs = EngineArgs.get_batch_defaults(1)
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256

    def test_platform_and_torch_query_failure_uses_small_defaults(self, monkeypatch):
        """Both probes failing must keep the smallest-GPU defaults."""
        import torch

        from vllm.usage.usage_lib import UsageContext

        self._force_gpu_ladder(monkeypatch)
        self._raise_platform_query(monkeypatch)

        def _raise_torch(*_args, **_kwargs):
            raise RuntimeError("CUDA is not available")

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_properties", _raise_torch)

        with patch("vllm.engine.arg_utils.logger.warning") as mock_warning:
            batched, seqs = EngineArgs.get_batch_defaults(1)

        text = _warning_text(mock_warning)
        assert "Failed to query device memory/name" in text
        assert "Failed to fall back to torch.cuda" in text
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256
        assert batched[UsageContext.LLM_CLASS] == 8192
        assert seqs[UsageContext.LLM_CLASS] == 256

    def test_platform_failure_without_cuda_uses_small_defaults(self, monkeypatch):
        """Ray import-without-GPU must still resolve small-GPU defaults."""
        import torch

        from vllm.usage.usage_lib import UsageContext

        self._force_gpu_ladder(monkeypatch)
        self._raise_platform_query(monkeypatch)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        with patch("vllm.engine.arg_utils.logger.warning") as mock_warning:
            batched, seqs = EngineArgs.get_batch_defaults(1)

        text = _warning_text(mock_warning)
        assert "Failed to query device memory/name" in text
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256

    def test_gb10_torch_fallback_stays_on_small_ladder(self, monkeypatch):
        """GB10 (cc 12.1) stays small when only torch can report memory."""
        import torch

        from vllm.usage.usage_lib import UsageContext
        from vllm.utils.mem_constants import GiB_bytes

        self._force_gpu_ladder(monkeypatch)
        self._raise_platform_query(monkeypatch)

        class _FakeProps:
            total_memory = 121 * GiB_bytes
            name = "NVIDIA GB10"
            major = 12
            minor = 1

        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda device=0: _FakeProps()
        )

        batched, seqs = EngineArgs.get_batch_defaults(1)
        assert batched[UsageContext.OPENAI_API_SERVER] == 2048
        assert seqs[UsageContext.OPENAI_API_SERVER] == 256


@pytest.mark.parametrize(
    ("name", "mem_gib", "capability", "expected_api_tokens", "expected_api_seqs"),
    [
        ("nvidia gb10", 121, (12, 1), 2048, 256),
        ("nvidia h100", 80, (9, 0), 8192, 1024),
        ("nvidia rtx pro 6000 blackwell", 96, (12, 0), 8192, 1024),
    ],
)
def test_get_batch_defaults_gb10_stays_on_small_tier(
    monkeypatch, name, mem_gib, capability, expected_api_tokens, expected_api_seqs
):
    """GB10 reports >= 70 GiB (unified memory) but not the compute of a
    large discrete GPU, so it keeps the small-tier defaults."""
    from types import SimpleNamespace

    from vllm.usage.usage_lib import UsageContext
    from vllm.utils.mem_constants import GiB_bytes

    stub = SimpleNamespace(
        get_device_total_memory=lambda: mem_gib * GiB_bytes,
        get_device_name=lambda: name,
        is_device_capability=lambda cap: cap == capability,
        is_tpu=lambda: False,
        is_cpu=lambda: False,
    )
    monkeypatch.setattr("vllm.engine.arg_utils.current_platform", stub)
    tokens, seqs = EngineArgs.get_batch_defaults(1)
    assert tokens[UsageContext.OPENAI_API_SERVER] == expected_api_tokens
    assert seqs[UsageContext.OPENAI_API_SERVER] == expected_api_seqs
