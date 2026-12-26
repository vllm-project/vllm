# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import enum
import io
import json
import logging
import multiprocessing
import os
import sys
import tempfile
from array import array
from dataclasses import dataclass
from json.decoder import JSONDecodeError
from tempfile import NamedTemporaryFile
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
import torch

import vllm.logger as vllm_logger
from vllm.config import LoggingConfig, ModelConfig, VllmConfig
from vllm.logger import (
    _DATE_FORMAT,
    _FORMAT,
    _JSON_FORMAT,
    _configure_vllm_root_logger,
    _use_color,
    configure_logging,
    enable_trace_function_call,
    init_logger,
)
from vllm.logging_utils import NewLineFormatter, tensors_str_no_data
from vllm.logging_utils.dump_input import (
    dump_engine_exception,
    prepare_object_to_dump,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.system_utils import decorate_logs
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)


def f1(x):
    return f2(x)


def f2(x):
    return x


def test_trace_function_call():
    fd, path = tempfile.mkstemp()
    cur_dir = os.path.dirname(__file__)
    enable_trace_function_call(path, cur_dir)
    f1(1)
    with open(path) as f:
        content = f.read()

    assert "f1" in content
    assert "f2" in content
    sys.settrace(None)
    os.remove(path)


def test_caplog_vllm_captures_info_before_runtime_logging_is_configured(caplog_vllm):
    message = "Capture this unconfigured INFO record"
    logger = init_logger(f"vllm.test_logger.{uuid4()}")

    logger.info(message)

    assert message in caplog_vllm.text


def test_default_vllm_root_logger_configuration(monkeypatch):
    """This test presumes that VLLM_CONFIGURE_LOGGING (default: True) and
    VLLM_LOGGING_CONFIG_PATH (default: None) are not configured and default
    behavior is activated."""
    monkeypatch.setenv("VLLM_LOGGING_COLOR", "0")
    early_logger = init_logger(f"vllm.test_logger.{uuid4()}")
    configure_logging(LoggingConfig())

    logger = logging.getLogger("vllm")
    assert logger.level == logging.INFO
    assert not logger.propagate
    assert early_logger.isEnabledFor(logging.INFO)

    handler = logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream == sys.stdout
    # we use DEBUG level for testing by default
    # assert handler.level == logging.INFO

    formatter = handler.formatter
    assert formatter is not None
    assert isinstance(formatter, NewLineFormatter)
    assert formatter._fmt == _FORMAT
    assert formatter.datefmt == _DATE_FORMAT


def test_offline_llm_configures_logging_before_logging_args(monkeypatch):
    import vllm.entrypoints.llm as llm_module

    class StopInitialization(Exception):
        pass

    configured = False

    def configure_logging(_):
        nonlocal configured
        configured = True

    def log_args(_):
        assert configured
        raise StopInitialization

    monkeypatch.setattr(llm_module, "configure_logging_if_needed", configure_logging)
    monkeypatch.setattr(llm_module, "log_non_default_args", log_args)

    with pytest.raises(StopInitialization):
        llm_module.LLM(model="facebook/opt-125m")


def test_json_logging(monkeypatch, tmp_path):
    output = io.StringIO()
    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "class": "pythonjsonlogger.jsonlogger.JsonFormatter",
                "format": (
                    "%(asctime)s %(levelname)s %(name)s %(vllm_process_name)s "
                    "%(process)d %(message)s"
                ),
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "json",
                "stream": "ext://sys.stdout",
            },
        },
        "loggers": {
            "vllm": {
                "handlers": ["console"],
                "level": "INFO",
                "propagate": False,
            },
        },
    }

    logging_config_path = tmp_path / "logging_config.json"
    logging_config_path.write_text(json.dumps(logging_config))

    try:
        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", output)
            # Restore this module-global state when the context exits.
            context.setattr(vllm_logger, "_vllm_process_info", None)
            _configure_vllm_root_logger(
                LoggingConfig(pylogging_config_file=str(logging_config_path))
            )
            decorate_logs("Worker_DP0")
            init_logger("vllm.structured_log_probe").info("structured log probe")

            log = json.loads(output.getvalue())
    finally:
        _configure_vllm_root_logger(LoggingConfig())

    assert log["message"] == "structured log probe"
    assert log["vllm_process_name"] == "Worker_DP0"
    assert log["process"] == os.getpid()


@pytest.mark.parametrize("factory_order", ["before", "after", "replacement"])
def test_configure_logging_preserves_application_record_factory(
    monkeypatch, factory_order
):
    """Application fields survive initial configuration and reconfiguration."""
    original_factory = logging.getLogRecordFactory()
    monkeypatch.setattr(vllm_logger, "dictConfig", lambda _: None)
    monkeypatch.setattr(vllm_logger, "_last_configured_logging_config", None)
    monkeypatch.setattr(vllm_logger, "_vllm_process_info", None)
    config = LoggingConfig()
    formatter = logging.Formatter("%(request_id)s %(vllm_process_name)s %(message)s")

    try:
        logging.setLogRecordFactory(logging.LogRecord)
        if factory_order != "before":
            configure_logging(config)
        base_factory = (
            logging.LogRecord
            if factory_order == "replacement"
            else logging.getLogRecordFactory()
        )

        def application_factory(*args, **kwargs):
            record = base_factory(*args, **kwargs)
            record.request_id = "request-123"
            return record

        logging.setLogRecordFactory(application_factory)
        decorate_logs("Worker_DP0")
        for _ in range(2):
            configure_logging(config)
            record = logging.getLogger("application").makeRecord(
                "application", logging.INFO, __file__, 1, "probe", (), None
            )
            assert formatter.format(record) == "request-123 Worker_DP0 probe"
    finally:
        logging.setLogRecordFactory(original_factory)


def test_builtin_json_formatter(monkeypatch):
    output = io.StringIO()

    try:
        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", output)
            context.setattr(vllm_logger, "_vllm_process_info", None)
            _configure_vllm_root_logger(LoggingConfig(formatter="json"))
            decorate_logs("Worker_DP0")
            init_logger("vllm.structured_log_probe").info("structured log probe")

            log = json.loads(output.getvalue())
            formatter = logging.getLogger("vllm").handlers[0].formatter
    finally:
        _configure_vllm_root_logger(LoggingConfig())

    assert log == {
        "asctime": log["asctime"],
        "levelname": "INFO",
        "name": "vllm.structured_log_probe",
        "processName": multiprocessing.current_process().name,
        "process": os.getpid(),
        "message": "structured log probe",
        "vllm_process_name": "Worker_DP0",
    }
    assert formatter is not None
    assert formatter._fmt == _JSON_FORMAT


def test_use_color_force_color(monkeypatch):
    """FORCE_COLOR forces colored logs without a TTY, while NO_COLOR and an
    explicit VLLM_LOGGING_COLOR=0 take precedence over it."""
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    monkeypatch.setattr(sys, "stderr", io.StringIO())
    for var in ("NO_COLOR", "FORCE_COLOR", "VLLM_LOGGING_COLOR"):
        monkeypatch.delenv(var, raising=False)

    assert not _use_color()

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert _use_color()

    monkeypatch.setenv("VLLM_LOGGING_COLOR", "0")
    assert not _use_color()
    monkeypatch.delenv("VLLM_LOGGING_COLOR")

    monkeypatch.setenv("NO_COLOR", "1")
    assert not _use_color()


def test_descendent_loggers_depend_on_and_propagate_logs_to_root_logger(monkeypatch):
    """This test presumes that VLLM_CONFIGURE_LOGGING (default: True) and
    VLLM_LOGGING_CONFIG_PATH (default: None) are not configured and default
    behavior is activated."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")
    monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)

    root_logger = logging.getLogger("vllm")
    root_handler = root_logger.handlers[0]

    unique_name = f"vllm.{uuid4()}"
    logger = init_logger(unique_name)
    assert logger.name == unique_name
    assert logger.level == logging.NOTSET
    assert not logger.handlers
    assert logger.propagate

    message = "Hello, world!"
    with patch.object(root_handler, "emit") as root_handle_mock:
        logger.info(message)

    root_handle_mock.assert_called_once()
    _, call_args, _ = root_handle_mock.mock_calls[0]
    log_record = call_args[0]
    assert unique_name == log_record.name
    assert message == log_record.msg
    assert message == log_record.msg
    assert log_record.levelno == logging.INFO


def test_logger_configuring_can_be_disabled(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")
    monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)

    original_factory = logging.getLogRecordFactory()
    with patch("vllm.logger.dictConfig") as dict_config_mock:
        configure_logging(LoggingConfig(configure_logging=False))
    dict_config_mock.assert_not_called()
    assert logging.getLogRecordFactory() is original_factory


def test_an_error_is_raised_when_custom_logging_config_file_does_not_exist(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")
    monkeypatch.setenv(
        "VLLM_LOGGING_CONFIG_PATH",
        "/if/there/is/a/file/here/then/you/did/this/to/yourself.json",
    )

    with pytest.raises(RuntimeError) as ex_info:
        _configure_vllm_root_logger()
    assert ex_info.type == RuntimeError  # noqa: E721
    assert "File does not exist" in str(ex_info)


def test_an_error_is_raised_when_custom_logging_config_is_invalid_json(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write("---\nloggers: []\nversion: 1")
        logging_config_file.flush()
        monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", logging_config_file.name)
        with pytest.raises(JSONDecodeError) as ex_info:
            _configure_vllm_root_logger()
        assert ex_info.type == JSONDecodeError
        assert "Expecting value" in str(ex_info)


@pytest.mark.parametrize(
    "unexpected_config",
    (
        "Invalid string",
        [{"version": 1, "loggers": []}],
        0,
    ),
)
def test_an_error_is_raised_when_custom_logging_config_is_unexpected_json(
    monkeypatch,
    unexpected_config: Any,
):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however it fails before any change in behavior or
    configuration occurs."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(unexpected_config))
        logging_config_file.flush()
        monkeypatch.setenv("VLLM_LOGGING_CONFIG_PATH", logging_config_file.name)
        with pytest.raises(ValueError) as ex_info:
            _configure_vllm_root_logger()
        assert ex_info.type == ValueError  # noqa: E721
        assert "Invalid logging config. Expected dict, got" in str(ex_info)


def test_custom_logging_config_is_parsed_and_used_when_provided(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "1")

    valid_logging_config = {
        "loggers": {
            "vllm.test_logger.logger": {
                "handlers": [],
                "propagate": False,
            }
        },
        "version": 1,
    }
    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(valid_logging_config))
        logging_config_file.flush()
        monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)
        with patch("vllm.logger.dictConfig") as dict_config_mock:
            configure_logging(
                LoggingConfig(pylogging_config_file=logging_config_file.name)
            )
            dict_config_mock.assert_called_with(valid_logging_config)


def test_custom_logging_config_causes_an_error_if_configure_logging_is_off(monkeypatch):
    """This test calls _configure_vllm_root_logger again to test custom logging
    config behavior, however mocks are used to ensure no changes in behavior or
    configuration occur."""
    monkeypatch.setenv("VLLM_CONFIGURE_LOGGING", "0")

    valid_logging_config = {
        "loggers": {
            "vllm.test_logger.logger": {
                "handlers": [],
            }
        },
        "version": 1,
    }
    with NamedTemporaryFile(encoding="utf-8", mode="w") as logging_config_file:
        logging_config_file.write(json.dumps(valid_logging_config))
        logging_config_file.flush()
        monkeypatch.delenv("VLLM_LOGGING_CONFIG_PATH", raising=False)
        with pytest.raises(RuntimeError) as ex_info:
            configure_logging(
                LoggingConfig(
                    configure_logging=False,
                    pylogging_config_file=logging_config_file.name,
                )
            )
        assert ex_info.type is RuntimeError
        expected_message_snippet = (
            "Logging configuration is disabled, but a Python logging config "
            "file was given."
        )
        assert expected_message_snippet in str(ex_info)

        # Remember! The root logger is assumed to have been configured as
        # though VLLM_CONFIGURE_LOGGING=1 and VLLM_LOGGING_CONFIG_PATH=None.
        root_logger = logging.getLogger("vllm")
        other_logger_name = f"vllm.test_logger.{uuid4()}"
        other_logger = init_logger(other_logger_name)
        assert other_logger.handlers != root_logger.handlers
        assert other_logger.level != root_logger.level
        assert other_logger.propagate


def test_prepare_object_to_dump():
    str_obj = "str"
    assert prepare_object_to_dump(str_obj) == "'str'"

    list_obj = [1, 2, 3]
    assert prepare_object_to_dump(list_obj) == "[1, 2, 3]"

    dict_obj = {"a": 1, "b": "b"}
    assert prepare_object_to_dump(dict_obj) in [
        "{a: 1, b: 'b'}",
        "{b: 'b', a: 1}",
    ]

    set_obj = {1, 2, 3}
    assert prepare_object_to_dump(set_obj) == "[1, 2, 3]"

    tuple_obj = ("a", "b", "c")
    assert prepare_object_to_dump(tuple_obj) == "['a', 'b', 'c']"

    class CustomEnum(enum.Enum):
        A = enum.auto()
        B = enum.auto()
        C = enum.auto()

    assert prepare_object_to_dump(CustomEnum.A) == repr(CustomEnum.A)

    @dataclass
    class CustomClass:
        a: int
        b: str

    assert prepare_object_to_dump(CustomClass(1, "b")) == "CustomClass(a=1, b='b')"

    @dataclass(slots=True)
    class SlottedClass:
        a: int
        b: tuple[str, ...]

    # Must recurse into the fields rather than falling through to repr(), which
    # would dump values that the recursive path anonymizes.
    assert prepare_object_to_dump(SlottedClass(1, ("x",))) == (
        "SlottedClass(a=1, b=['x'])"
    )


@pytest.mark.parametrize(
    "so_kwargs, secret",
    [
        (
            {
                "json": {
                    "type": "object",
                    "properties": {"secretBuyerAddress": {"type": "string"}},
                }
            },
            "secretBuyerAddress",
        ),
        (
            {"json": '{"properties": {"secretInvoiceKey": {"type": "string"}}}'},
            "secretInvoiceKey",
        ),
        ({"regex": r"SECRET-TOKEN-[0-9]{4}"}, "SECRET-TOKEN"),
        ({"choice": ["secret_alpha_option", "secret_beta_option"]}, "secret_alpha"),
        ({"grammar": 'start: "secret_grammar_rule"'}, "secret_grammar_rule"),
        (
            {"json_object": True, "whitespace_pattern": r"[ \t]+SECRET_WS"},
            "SECRET_WS",
        ),
        (
            {"structural_tag": '{"type": "structural_tag", "secret_tag": 1}'},
            "secret_tag",
        ),
    ],
)
def test_prepare_object_to_dump_redacts_structured_outputs(
    so_kwargs: dict[str, Any], secret: str
) -> None:
    structured_outputs = StructuredOutputsParams(**so_kwargs)
    structured_outputs._backend = "xgrammar"
    sampling_params = SamplingParams(
        temperature=0.5, structured_outputs=structured_outputs
    )
    new_req = NewRequestData(
        req_id="req-secret",
        prompt_token_ids=[1, 2, 3],
        mm_features=[],
        sampling_params=sampling_params,
        pooling_params=None,
        packed_block_ids=(array("i", [0]),),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[1, 2, 3],
    )
    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={"req-secret": 3},
        total_num_scheduled_tokens=3,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    for dumped in (
        prepare_object_to_dump(structured_outputs),
        prepare_object_to_dump(sampling_params),
        prepare_object_to_dump(scheduler_output),
    ):
        assert secret not in dumped
        assert "<redacted " in dumped
        assert "_backend='xgrammar'" in dumped

    assert "temperature=0.5" in prepare_object_to_dump(scheduler_output)


def test_dump_engine_exception_redacts_structured_outputs(
    caplog_vllm, monkeypatch, tmp_path
) -> None:
    # Avoid platform kernel/Triton checks when constructing VllmConfig on CPU.
    monkeypatch.setattr(
        type(current_platform), "check_and_update_config", classmethod(lambda *_: None)
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": 32,
                "num_attention_heads": 2,
                "num_hidden_layers": 1,
                "vocab_size": 128,
            }
        )
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
    )
    structured_outputs = StructuredOutputsParams(
        json={"properties": {"buyerCompanyName": {"type": "string"}}},
        whitespace_pattern=r"[ \t]+INTERNAL_WS",
    )
    structured_outputs._backend = "guidance"
    sampling_params = SamplingParams(
        temperature=0.2, structured_outputs=structured_outputs
    )
    new_req = NewRequestData(
        req_id="req-crash",
        prompt_token_ids=[10, 20],
        mm_features=[],
        sampling_params=sampling_params,
        pooling_params=None,
        packed_block_ids=(array("i", [1]),),
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=[10, 20],
    )
    scheduler_output = SchedulerOutput(
        scheduled_new_reqs=[new_req],
        scheduled_cached_reqs=CachedRequestData.make_empty(),
        num_scheduled_tokens={"req-crash": 2},
        total_num_scheduled_tokens=2,
        scheduled_spec_decode_tokens={},
        scheduled_encoder_inputs={},
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
    )

    with caplog_vllm.at_level(logging.ERROR, logger="vllm.logging_utils.dump_input"):
        dump_engine_exception(vllm_config, scheduler_output, None)

    assert "Dumping scheduler output for model execution:" in caplog_vllm.text
    assert "buyerCompanyName" not in caplog_vllm.text
    assert "INTERNAL_WS" not in caplog_vllm.text
    assert "<redacted " in caplog_vllm.text
    assert "_backend='guidance'" in caplog_vllm.text


# Add vllm prefix to make sure logs go through the vllm logger
test_logger = init_logger("vllm.test_logger")


def mp_function(**kwargs):
    # This function runs in a subprocess
    if logging_config := kwargs.pop("logging_config", None):
        configure_logging(logging_config)

    test_logger.warning("This is a subprocess: %s", kwargs.get("a"))
    test_logger.error("This is a subprocess error.")
    test_logger.debug("This is a subprocess debug message: %s.", kwargs.get("b"))


def test_caplog_mp_fork(caplog_vllm, caplog_mp_fork):
    with caplog_vllm.at_level(logging.DEBUG, logger="vllm"), caplog_mp_fork():
        import multiprocessing

        ctx = multiprocessing.get_context("fork")
        p = ctx.Process(
            target=mp_function,
            name=f"SubProcess{1}",
            kwargs={"a": "AAAA", "b": "BBBBB"},
        )
        p.start()
        p.join()

    assert "AAAA" in caplog_vllm.text
    assert "BBBBB" in caplog_vllm.text


def test_caplog_mp_spawn(caplog_mp_spawn):
    with caplog_mp_spawn(logging.DEBUG) as log_holder:
        import multiprocessing

        ctx = multiprocessing.get_context("spawn")
        p = ctx.Process(
            target=mp_function,
            name=f"SubProcess{1}",
            kwargs={
                "a": "AAAA",
                "b": "BBBBB",
                "logging_config": LoggingConfig(
                    pylogging_config_file=os.environ["VLLM_LOGGING_CONFIG_PATH"]
                ),
            },
        )
        p.start()
        p.join()

    assert "AAAA" in log_holder.text
    assert "BBBBB" in log_holder.text


def test_tensors_str_no_data_omits_values():
    args = (
        torch.tensor(1234.5),
        torch.tensor([1234]),
        torch.full((3,), 1234, dtype=torch.int32),
        [torch.full((2, 3), 1234.5)],
        {"eps": 1e-6},
    )
    out = tensors_str_no_data(args)
    assert "1234" not in out
    assert out == (
        "(Tensor(shape=(), dtype=torch.float32, device=cpu), "
        "Tensor(shape=(1,), dtype=torch.int64, device=cpu), "
        "Tensor(shape=(3,), dtype=torch.int32, device=cpu), "
        "[Tensor(shape=(2, 3), dtype=torch.float32, device=cpu)], "
        "{'eps': 1e-06})"
    )
