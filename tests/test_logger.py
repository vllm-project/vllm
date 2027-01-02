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
import traceback
from dataclasses import dataclass
from json.decoder import JSONDecodeError
from tempfile import NamedTemporaryFile
from typing import Any
from unittest.mock import patch
from uuid import uuid4

import pytest
import torch

import vllm.logger as vllm_logger
from vllm.config import LoggingConfig
from vllm.logger import (
    _DATE_FORMAT,
    _FORMAT,
    _JSON_FORMAT,
    _configure_vllm_root_logger,
    _use_color,
    _VllmLogRecordFactory,
    configure_logging,
    enable_trace_function_call,
    init_logger,
)
from vllm.logging_utils import NewLineFormatter, tensors_str_no_data
from vllm.logging_utils.dump_input import prepare_object_to_dump
from vllm.utils.system_utils import decorate_logs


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


class _ContentError(Exception):
    def __init__(self, content):
        self.content = content

    def __str__(self):
        return self.content


def _record_for_current_exception(args=(), msg="parser failed"):
    return _VllmLogRecordFactory(logging.LogRecord)(
        "vllm.test",
        logging.ERROR,
        __file__,
        1,
        msg,
        args,
        sys.exc_info(),
    )


def test_exception_redaction_preserves_types_and_stack_frames(monkeypatch, capfd):
    marker = "private-request-content-in-traceback"
    monkeypatch.setenv("VLLM_REDACT_EXCEPTION_MESSAGES", "1")
    _configure_vllm_root_logger(LoggingConfig())
    logger = init_logger(f"vllm.test.{uuid4()}")
    try:
        try:
            raise ValueError(marker)
        except ValueError as exc:
            raise _ContentError(marker) from exc
    except _ContentError as exc:
        original = exc
        logger.exception("parser failed")

    captured = capfd.readouterr()
    formatted = captured.out + captured.err
    assert marker not in formatted
    assert "ValueError: <redacted>" in formatted
    assert "_ContentError: <redacted>" in formatted
    assert 'File "' in formatted
    assert str(original) == marker
    assert str(original.__cause__) == marker


def test_exception_redaction_handles_groups_and_notes(monkeypatch):
    marker = "private-request-content-in-group"
    monkeypatch.setenv("VLLM_REDACT_EXCEPTION_MESSAGES", "1")
    try:
        try:
            raise ValueError(marker)
        except ValueError as exc:
            exc.add_note(marker)
            raise ExceptionGroup(marker, [exc, TypeError(marker)]) from exc
    except ExceptionGroup:
        record = _record_for_current_exception()

    redacted = record
    formatted = "".join(traceback.format_exception(*redacted.exc_info))

    assert marker not in formatted
    assert "ExceptionGroup: <redacted>" in formatted
    assert "ValueError: <redacted>" in formatted
    assert "TypeError: <redacted>" in formatted
    assert "private-request-content" not in formatted


@pytest.mark.parametrize("as_mapping", [False, True])
def test_exception_redaction_covers_log_arguments(monkeypatch, as_mapping):
    marker = "private-request-content-in-argument"
    monkeypatch.setenv("VLLM_REDACT_EXCEPTION_MESSAGES", "1")
    factory = _VllmLogRecordFactory(logging.LogRecord)
    try:
        raise _ContentError(marker)
    except _ContentError:
        if as_mapping:
            record = factory(
                "vllm.test",
                logging.ERROR,
                __file__,
                1,
                "parser failed: %(error)s",
                ({"error": sys.exc_info()[1]},),
                None,
            )
        else:
            record = factory(
                "vllm.test",
                logging.ERROR,
                __file__,
                1,
                "parser failed: %s",
                (sys.exc_info()[1],),
                None,
            )

    assert marker not in record.getMessage()
    assert "_ContentError(<redacted>)" in record.getMessage()


def test_exception_redaction_is_disabled_by_default(monkeypatch):
    marker = "exception-message-left-unchanged"
    monkeypatch.delenv("VLLM_REDACT_EXCEPTION_MESSAGES", raising=False)
    factory = _VllmLogRecordFactory(logging.LogRecord)
    try:
        raise _ContentError(marker)
    except _ContentError:
        record = factory(
            "vllm.test",
            logging.ERROR,
            __file__,
            1,
            "parser failed: %s",
            (sys.exc_info()[1],),
            sys.exc_info(),
        )

    assert marker in record.getMessage()
    assert record.exc_info is not None
    formatted = "".join(traceback.format_exception(*record.exc_info))
    assert f"_ContentError: {marker}" in formatted


def test_exception_redaction_installs_with_logging_config_disabled(monkeypatch):
    original_factory = logging.getLogRecordFactory()
    monkeypatch.setenv("VLLM_REDACT_EXCEPTION_MESSAGES", "1")
    try:
        logging.setLogRecordFactory(logging.LogRecord)
        _configure_vllm_root_logger(LoggingConfig(configure_logging=False))
        assert isinstance(logging.getLogRecordFactory(), _VllmLogRecordFactory)
    finally:
        logging.setLogRecordFactory(original_factory)
