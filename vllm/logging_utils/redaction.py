# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from typing import Any

_REDACTED = "<redacted>"
_REDACTED_EXCEPTION_TYPES: dict[type[BaseException], type[BaseException]] = {}


def _redacted_exception_type(
    exc_type: type[BaseException],
) -> type[BaseException]:
    if exc_type not in _REDACTED_EXCEPTION_TYPES:
        _REDACTED_EXCEPTION_TYPES[exc_type] = type(
            exc_type.__name__,
            (exc_type,),
            {
                "__module__": exc_type.__module__,
                "__str__": lambda self: _REDACTED,
            },
        )
    return _REDACTED_EXCEPTION_TYPES[exc_type]


def _redact_exception(
    exc: BaseException, seen: dict[int, BaseException]
) -> BaseException:
    if id(exc) in seen:
        return seen[id(exc)]

    try:
        exc_type = _redacted_exception_type(type(exc))
        if isinstance(exc, BaseExceptionGroup):
            redacted = exc_type(
                _REDACTED,
                [_redact_exception(child, seen) for child in exc.exceptions],
            )
        else:
            redacted = BaseException.__new__(exc_type)
            BaseException.__init__(redacted, _REDACTED)
    except Exception:
        redacted = RuntimeError(_REDACTED)

    seen[id(exc)] = redacted
    redacted.__traceback__ = exc.__traceback__
    if exc.__cause__ is not None:
        redacted.__cause__ = _redact_exception(exc.__cause__, seen)
    if exc.__context__ is not None:
        redacted.__context__ = _redact_exception(exc.__context__, seen)
    redacted.__suppress_context__ = exc.__suppress_context__
    return redacted


def _redact_exception_arg(value: Any) -> Any:
    if isinstance(value, BaseException):
        return f"{type(value).__name__}({_REDACTED})"
    if isinstance(value, tuple):
        return tuple(_redact_exception_arg(item) for item in value)
    if isinstance(value, list):
        return [_redact_exception_arg(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_exception_arg(item) for key, item in value.items()}
    return value


def redact_log_record(record: logging.LogRecord) -> logging.LogRecord:
    """Redact exception messages while retaining types and stack frames."""
    if record.exc_info and record.exc_info[1] is not None:
        exc = record.exc_info[1]
        redacted = _redact_exception(exc, {})
        record.exc_info = (type(redacted), redacted, record.exc_info[2])
        record.exc_text = None
    if record.args:
        record.args = _redact_exception_arg(record.args)
    if isinstance(record.msg, BaseException):
        record.msg = _redact_exception_arg(record.msg)
    return record
