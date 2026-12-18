# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""StructuredOutputManager calls grammar_ready_callback when an asynchronous
grammar compilation ends, so an idle engine core can sleep until then."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.v1.structured_output import StructuredOutputManager


def make_manager(compile_fn, callback):
    manager = object.__new__(StructuredOutputManager)
    manager.backends = {"xgrammar": mock.Mock()}
    manager._use_async_grammar_compilation = True
    manager.executor = ThreadPoolExecutor(max_workers=1)
    manager._create_grammar = compile_fn  # type: ignore[method-assign]
    manager.grammar_ready_callback = callback
    return manager


def make_request():
    return SimpleNamespace(
        structured_output_request=SimpleNamespace(grammar=None),
        sampling_params=SimpleNamespace(
            structured_outputs=SimpleNamespace(_backend="xgrammar")
        ),
    )


@pytest.mark.parametrize("fails", [False, True])
def test_callback_runs_once_compilation_ends(fails):
    release = threading.Event()
    ready = threading.Event()

    def compile_grammar(request, backend):
        release.wait(5)
        if fails:
            raise ValueError("bad schema")
        return "grammar"

    manager = make_manager(compile_grammar, ready.set)
    request = make_request()
    manager.grammar_init(request)
    assert not ready.wait(0.05)
    release.set()
    assert ready.wait(5)
    future = request.structured_output_request.grammar
    if fails:
        assert isinstance(future.exception(), ValueError)
    else:
        assert future.result() == "grammar"
    manager.executor.shutdown()


def test_no_callback_keeps_compilation_unchanged():
    manager = make_manager(lambda request, backend: "grammar", None)
    request = make_request()
    manager.grammar_init(request)
    assert request.structured_output_request.grammar.result(5) == "grammar"
    manager.executor.shutdown()
