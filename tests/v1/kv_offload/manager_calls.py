# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runs a suite with manager calls that share objects, and with ones that do not."""

import functools
import inspect
import sys
import threading
from collections.abc import Callable, Generator, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import replace
from types import GenericAlias
from typing import Any, get_type_hints

import pytest
from typing_extensions import override

from vllm.v1.kv_offload.base import LoadStoreSpec, OffloadingManager, PrepareStoreOutput
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


class _Encoder(MsgpackEncoder):
    @override
    def enc_hook(self, obj: Any) -> Any:
        # A Collection argument (a lazy Sequence or dict_keys view) may be valid
        # only during the call.
        if isinstance(obj, Sequence | AbstractSet):
            return list(obj)
        return super().enc_hook(obj)


def _round_trip(value: Any, value_type: Any) -> Any:
    # The threshold keeps arrays inline, so that a message is one buffer.
    data = _Encoder(size_threshold=sys.maxsize).encode(value)[0]
    return MsgpackDecoder(value_type).decode(data)


def _is_plain_spec(value: Any) -> bool:
    return (
        isinstance(value, LoadStoreSpec)
        and "__dataclass_fields__" not in type(value).__dict__
    )


def _copy_attribute(value: Any) -> Any:
    if _is_plain_spec(value):
        return _copy_plain_spec(value)
    cls = type(value)
    if cls is dict:
        return {_copy_attribute(k): _copy_attribute(v) for k, v in value.items()}
    if cls in (list, tuple, set, frozenset):
        return cls(_copy_attribute(item) for item in value)
    # Round-trip each leaf through msgpack to check serializability too.
    return _round_trip(value, cls)


def _copy_plain_spec(spec: LoadStoreSpec) -> LoadStoreSpec:
    # The default state includes inherited slots with their mangled names.
    state = object.__getstate__(spec)
    if isinstance(state, tuple):
        attrs, slots = state
        state = (attrs or {}) | (slots or {})
    spec_type = type(spec)
    copied = spec_type.__new__(spec_type)
    for name, value in _copy_attribute(state or {}).items():
        object.__setattr__(copied, name, value)
    return copied


def _store_output_type(spec_type: Any) -> Any:
    # Subscript via Generic.__class_getitem__ so msgspec gets a
    # typing._GenericAlias rather than a types.GenericAlias.
    store_output: Any = PrepareStoreOutput
    return store_output[spec_type]


def _copy_result(result: Any, result_type: Any) -> Any:
    store = isinstance(result, PrepareStoreOutput)
    if not store and result_type is not LoadStoreSpec:
        return _round_trip(result, result_type)

    # The interface leaves the spec class open, so use its concrete type.
    spec = result.store_spec if store else result
    if not _is_plain_spec(spec):
        result_type = type(spec)
        if store:
            result_type = _store_output_type(result_type)
        return _round_trip(result, result_type)

    copied = _copy_plain_spec(spec)
    if not store:
        return copied
    output = _round_trip(
        replace(result, store_spec=None), _store_output_type(type(None))
    )
    output.store_spec = copied
    return output


_INTERFACE = {
    name: (inspect.signature(method), get_type_hints(method))
    for name, method in inspect.getmembers(OffloadingManager, inspect.isfunction)
    if not name.startswith("_") and name != "shutdown"
}
_thread = threading.local()


@contextmanager
def _in_manager() -> Generator[None]:
    _thread.in_manager = True
    try:
        yield
    finally:
        _thread.in_manager = False


def _copied(name: str, method: Callable[..., Any]) -> Callable[..., Any]:
    """Copy the arguments and the result of a manager method through msgpack."""
    signature, hints = _INTERFACE[name]

    @functools.wraps(method)
    def call(manager: OffloadingManager, *args: Any, **kwargs: Any) -> Any:
        if getattr(_thread, "in_manager", False):
            return method(manager, *args, **kwargs)
        if kwargs.keys() - signature.parameters.keys():
            # Only manager-side callers can pass implementation-specific arguments.
            with _in_manager():
                return method(manager, *args, **kwargs)
        bound = signature.bind(manager, *args, **kwargs)
        _, *names = bound.arguments
        types = GenericAlias(tuple, tuple(hints[name] for name in names))
        values = _round_trip([bound.arguments[name] for name in names], types)
        bound.arguments.update(zip(names, values, strict=True))
        with _in_manager():
            result = method(*bound.args, **bound.kwargs)
        return _copy_result(result, hints["return"])

    return call


@pytest.fixture(params=["shared", "copied"])
def manager_calls(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Run a test with shared objects, as in process, and then with the arguments
    and result of each outermost manager call copied through msgpack. Only the
    first can show a change to an object that the other side still uses, and only
    the second a manager that relies on one."""
    if request.param == "shared":
        return
    seen: set[type[Any]] = set()

    def wrap(manager: type[Any]) -> None:
        if manager in seen:
            return
        seen.add(manager)
        for name in _INTERFACE.keys() & manager.__dict__.keys():
            monkeypatch.setattr(manager, name, _copied(name, manager.__dict__[name]))
        for sub in manager.__subclasses__():
            wrap(sub)

    wrap(OffloadingManager)

    def init_subclass(cls: type[OffloadingManager], **kwargs: Any) -> None:
        super(OffloadingManager, cls).__init_subclass__(**kwargs)
        wrap(cls)

    monkeypatch.setattr(
        OffloadingManager, "__init_subclass__", classmethod(init_subclass)
    )
