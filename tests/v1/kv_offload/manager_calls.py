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
from types import GenericAlias
from typing import Any, get_type_hints

import pytest
from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadingManager, PrepareStoreOutput
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.fs.manager import FSOffloadingManager
from vllm.v1.kv_offload.tiering.manager import TieringOffloadingManager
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
        if "exclude_tier_idx" in kwargs:
            # A tier calls the manager through its parent, on its own side of the
            # boundary.
            with _in_manager():
                return method(manager, *args, **kwargs)
        bound = signature.bind(manager, *args, **kwargs)
        _, *names = bound.arguments
        types = GenericAlias(tuple, tuple(hints[name] for name in names))
        values = _round_trip([bound.arguments[name] for name in names], types)
        bound.arguments.update(zip(names, values, strict=True))
        with _in_manager():
            result = method(*bound.args, **bound.kwargs)
        # The interface leaves the spec class open; a decoder has to know it.
        result_type = hints["return"]
        if name == "prepare_load":
            result_type = type(result)
        elif isinstance(result, PrepareStoreOutput):
            result_type = GenericAlias(PrepareStoreOutput, type(result.store_spec))
        return _round_trip(result, result_type)

    return call


@pytest.fixture(params=["shared", "copied"])
def manager_calls(request, monkeypatch) -> None:
    """Run a test with shared objects, as in process, and then with the arguments
    and result of each outermost manager call copied through msgpack. Only the
    first can show a change to an object that the other side still uses, and only
    the second a manager that relies on one."""
    if request.param == "shared":
        return
    for manager in (
        CPUOffloadingManager,
        FSOffloadingManager,
        TieringOffloadingManager,
    ):
        for name in _INTERFACE:
            method = getattr(manager, name)
            monkeypatch.setattr(manager, name, _copied(name, method))
