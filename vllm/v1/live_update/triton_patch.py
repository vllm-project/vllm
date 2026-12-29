# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reversible changes to one Triton definition and its inlining callers."""

import ast
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any

from vllm.triton_utils import HAS_TRITON, triton

_MISSING = object()
_TUNER_FIELDS = ("cache", "best_config", "configs_timings", "bench_time")


def _unwrap(value: Any) -> Any:
    while isinstance(
        value, (triton.runtime.autotuner.Autotuner, triton.runtime.autotuner.Heuristics)
    ):
        value = value.fn
    return value


def jit_function(value: Any) -> Any:
    kernel = _unwrap(value) if HAS_TRITON else None
    if kernel is None or type(kernel) is not triton.runtime.jit.JITFunction:
        raise ValueError("Expected a loaded Triton JIT function")
    run = getattr(kernel.run, "__code__", None)
    if (
        not hasattr(kernel, "_unsafe_update_src")
        or not hasattr(kernel, "get_capture_scope")
        or not hasattr(kernel, "def_file_line_number")
        or not hasattr(triton.compiler, "CompiledKernel")
        or run is None
        or not {"self", "args", "kwargs", "warmup"}.issubset(run.co_varnames)
    ):
        raise ValueError("Unsupported Triton JIT runtime")
    return kernel


def _name(kernel: Any) -> str:
    return f"{kernel.fn.__module__}:{kernel.fn.__qualname__}"


def _references(kernel: Any):
    scope = kernel.get_capture_scope()
    local = kernel.fn.__code__.co_varnames

    def resolve(node):
        if isinstance(node, ast.Name) and node.id not in local:
            return scope.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = resolve(node.value)
            if isinstance(parent, (ModuleType, type)):
                return vars(parent).get(node.attr)
        return None

    yield from kernel.fn.__defaults__ or ()
    yield from (kernel.fn.__kwdefaults__ or {}).values()
    # A helper can also be passed as a constexpr argument at launch.
    for cache, *_ in kernel.device_caches.values():
        for compiled in cache.values():
            if type(compiled) is triton.compiler.CompiledKernel:
                yield from getattr(compiled.src, "constants", {}).values()
    for node in ast.walk(ast.parse(kernel.src)):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(
            node.ctx, ast.Load
        ):
            yield resolve(node)


@dataclass
class Scope:
    kernels: dict[int, Any]
    tuners: list[Any]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(_name(k) for k in self.kernels.values()))

    @classmethod
    def discover(cls, target: Any) -> "Scope":
        # JITFunction.__hash__ computes a mutable compilation key. Use identity.
        jit = triton.runtime.jit
        autotuner = triton.runtime.autotuner
        kernels = {id(target): target}
        tuners = {}
        for kernel in tuple(getattr(jit, "_triton_jit_function_registry", {}).values()):
            kernels[id(kernel)] = kernel
        for module in tuple(sys.modules.values()):
            if type(module) is not ModuleType:
                continue
            for value in tuple(vars(module).values()):
                while (
                    type(value) is autotuner.Heuristics
                    or type(value) is autotuner.Autotuner
                ):
                    if type(value) is autotuner.Autotuner:
                        tuners[id(value)] = value
                    value = value.fn
                if type(value) is jit.JITFunction:
                    kernels[id(value)] = value

        callers = defaultdict(set)
        todo = list(kernels.values())
        while todo:
            caller = todo.pop()
            if not isinstance(getattr(caller, "device_caches", None), defaultdict):
                raise ValueError("Unsupported Triton device cache")
            for value in _references(caller):
                if type(value) is not jit.JITFunction:
                    continue
                callers[id(value)].add(id(caller))
                if id(value) not in kernels:
                    kernels[id(value)] = value
                    todo.append(value)

        affected = {id(target): target}
        pending = [id(target)]
        while pending:
            for owner in callers[pending.pop()]:
                if owner not in affected:
                    affected[owner] = kernels[owner]
                    pending.append(owner)
        return cls(affected, [t for t in tuners.values() if id(_unwrap(t)) in affected])


@dataclass
class Source:
    text: str
    lines: list[str]
    start: int
    definition: int

    @classmethod
    def read(cls, kernel: Any) -> "Source":
        return cls(
            kernel.src,
            kernel.raw_src,
            kernel.starting_line_number,
            kernel.def_file_line_number,
        )

    @classmethod
    def from_node(cls, candidate: str, node: ast.FunctionDef) -> "Source":
        lines = candidate.splitlines(keepends=True)
        first = node.decorator_list[0].lineno
        return cls(
            "".join(lines[node.lineno - 1 : node.end_lineno]),
            lines[first - 1 : node.end_lineno],
            first,
            node.lineno,
        )

    def install(self, kernel: Any) -> None:
        kernel._unsafe_update_src(self.text)
        kernel.raw_src = self.lines
        kernel.starting_line_number = self.start
        kernel.def_file_line_number = self.definition


def _detach(scope: Scope) -> list[tuple[Any, dict]]:
    fields = ("hash", "device_caches", "used_global_vals")
    saved = [
        (kernel, {key: getattr(kernel, key) for key in fields})
        for kernel in scope.kernels.values()
    ]
    for tuner in scope.tuners:
        saved.append((tuner, {k: vars(tuner).get(k, _MISSING) for k in _TUNER_FIELDS}))
    for kernel in scope.kernels.values():
        kernel.hash = None
        kernel.device_caches = defaultdict(kernel.device_caches.default_factory)
        kernel.used_global_vals = {}
    for tuner in scope.tuners:
        for name in _TUNER_FIELDS:
            vars(tuner).pop(name, None)
        tuner.cache = {}
    return saved


def _restore(saved: list[tuple[Any, dict]]) -> None:
    for owner, values in saved:
        for name, value in values.items():
            if value is _MISSING:
                vars(owner).pop(name, None)
            else:
                setattr(owner, name, value)


@dataclass
class TritonPatch:
    module: ModuleType
    target: str
    base_hash: str
    candidate_hash: str
    kernel: Any
    original: Source
    candidate: Source
    scope: Scope
    saved: list[tuple[Any, dict]] = field(default_factory=list)
    launches: dict[tuple[int, str], int] = field(default_factory=dict)
    baseline: set[tuple[int, str]] = field(default_factory=set)
    warmups: dict = field(default_factory=dict)
    preparing: bool = False

    def check(self, applied: bool) -> None:
        source = self.candidate if applied else self.original
        name = self.target.split(":")[1]
        if (
            sys.modules.get(self.module.__name__) is not self.module
            or jit_function(vars(self.module).get(name)) is not self.kernel
            or Source.read(self.kernel) != source
        ):
            raise ValueError("Triton binding changed during the transaction")

    def switch(self, applied: bool) -> None:
        # Include callers first imported while the candidate was active.
        self.scope = Scope.discover(self.kernel)
        previous = Source.read(self.kernel)
        state = _detach(self.scope)
        try:
            (self.candidate if applied else self.original).install(self.kernel)
            if self.saved:
                _restore(self.saved)
            else:
                for (key, digest), (args, kwargs) in self.warmups.items():
                    owner = self.scope.kernels[key]
                    compiled = owner.warmup(*args, grid=(1,), **kwargs)
                    if compiled is None or compiled.hash == digest:
                        raise ValueError("Triton specialization did not change")
            self.check(applied)
        except Exception:
            previous.install(self.kernel)
            _restore(state)
            raise
        finally:
            self.warmups.clear()
        self.saved = state

    def observe(self, frame, event, result):
        if (
            event != "return"
            or frame.f_code is not triton.runtime.jit.JITFunction.run.__code__
            or type(result) is not triton.compiler.CompiledKernel
        ):
            return
        call = frame.f_locals
        owner = id(call["self"])
        if owner not in self.scope.kernels or call["warmup"]:
            return
        site = owner, result.hash
        self.launches[site] = id(result)
        if self.preparing:
            self.warmups[site] = call["args"], call["kwargs"]

    def verify(self, phase: str) -> list[dict]:
        if not self.launches:
            raise ValueError("Probe did not launch an affected Triton kernel")
        proof = []
        for (owner, digest), binary in self.launches.items():
            kernel = self.scope.kernels[owner]
            if not any(
                id(compiled) == binary
                for cache, *_ in kernel.device_caches.values()
                for compiled in cache.values()
            ):
                raise ValueError("Cannot verify Triton specialization")
            proof.append({"kernel": _name(kernel), "hash": digest})
        if phase == "prepare":
            self.baseline = set(self.launches)
        elif {k for k, _ in self.baseline} != {k for k, _ in self.launches}:
            raise ValueError("Probe launched different Triton kernels")
        elif phase == "commit" and not self.baseline.isdisjoint(self.launches):
            raise ValueError("Probe launched a stale Triton specialization")
        elif phase == "rollback" and not self.baseline.issuperset(self.launches):
            raise ValueError("Probe did not restore Triton specializations")
        return proof
