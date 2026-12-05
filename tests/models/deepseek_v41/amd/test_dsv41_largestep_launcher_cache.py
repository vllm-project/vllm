# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The large-step MoE must compile its launchers once, not once per call.

A `flyc.jit` launcher carries no cache of its own: calling it compiles every
time. `_run_compiled` is the wrapper that caches the compiled callable on the
launcher, and the mono decode path uses it. The gfx942 large-step block did not,
so it recompiled six kernels per layer per step. On MI325X one block call took
178 ms, flat from 42 to 256 rows, and 653 us once the launchers were cached.

Two tests, both on CPU:
 1. `_run_compiled` caches: two calls, one compile, two launches.
 2. the block routes every one of its six launchers through it, so the
    regression cannot come back by someone restoring a direct call.
"""

from vllm.models.deepseek_v41.amd.largestep import moe as ls_moe
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

LAUNCHERS = ("sort", "qx", "ug", "qh", "down", "combine")


def test_run_compiled_compiles_once_for_repeated_calls(monkeypatch):
    """Two calls, one compile, two launches. This is the contract the block needs.

    Checked on both sides: a fresh launcher must compile, and the same launcher
    must not compile again. A test that only ever made one call would pass
    whether or not the cache existed.

    `_run_compiled` imports flydsl inside the function, so the stub has to be
    installed on the module objects themselves rather than on the caller's
    namespace.
    """
    import sys
    import types
    from typing import Any, cast

    class _Compiled:
        def __init__(self):
            self.calls = 0

        def __call__(self, *args):
            self.calls += 1

    compiled = _Compiled()
    compiles = [0]

    def _compile(launcher, *args):
        compiles[0] += 1
        return compiled

    # Typed as Any so mypy accepts attributes on a module stub. Assigning to a
    # bare ModuleType is an attr-defined error, and ruff rewrites setattr into
    # exactly that assignment, so the cast is the only form both accept.
    compiler = cast(Any, types.ModuleType("flydsl.compiler"))
    compiler.compile = _compile
    utils = cast(Any, types.ModuleType("flydsl.utils"))
    utils.env = types.SimpleNamespace(compile=types.SimpleNamespace(compile_only=False))
    flydsl = cast(Any, types.ModuleType("flydsl"))
    flydsl.compiler = compiler
    flydsl.utils = utils
    for name, mod in (
        ("flydsl", flydsl),
        ("flydsl.compiler", compiler),
        ("flydsl.utils", utils),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    class _Launcher:
        """A flyc.jit launcher as the block holds it: no cache of its own."""

        _cf = None

    launcher = _Launcher()
    _run_compiled(launcher, 1, 2, 3)
    assert compiles[0] == 1, "the first call must compile"
    _run_compiled(launcher, 1, 2, 3)
    assert compiles[0] == 1, "the second call must reuse the cache"
    assert compiled.calls == 1, (
        "flyc.compile executes once, so only the second call launches"
    )

    other = _Launcher()
    _run_compiled(other, 1, 2, 3)
    assert compiles[0] == 2, "a second launcher compiles on its own"


def test_the_block_routes_every_launcher_through_run_compiled():
    """If someone restores a direct call, this fails before a GPU is spent.

    Matched on a normalised body, because ruff formats the longer calls as
    `_run_compiled(`\n`self.name,` and a plain substring test would miss them.
    """
    import inspect

    import regex as re

    body = inspect.getsource(ls_moe.LargeStepMoE.__call__)
    flat = re.sub(r"\s+", " ", body).replace("_run_compiled( ", "_run_compiled(")
    for name in LAUNCHERS:
        assert f"_run_compiled(self.{name}" in flat, (
            f"LargeStepMoE.__call__ must call _run_compiled(self.{name}, ...): "
            f"a bare self.{name}(...) recompiles on every call"
        )
        assert f"self.{name}(" not in flat, (
            f"LargeStepMoE.__call__ still calls self.{name}(...) directly, "
            "which recompiles on every call"
        )
