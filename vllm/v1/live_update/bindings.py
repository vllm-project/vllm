# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-local bindings and their reversible writes."""

import __future__

import ast
import builtins
import inspect
import sys
from dataclasses import dataclass, field
from types import CellType, FunctionType, ModuleType
from typing import Any

from vllm.v1.live_update.structure import Edits, function_code

_MISSING = object()


def _owner(module: ModuleType, name: str) -> tuple[ModuleType | type, str]:
    cls, _, attr = name.rpartition(".")
    if not cls:
        return module, attr
    owner = vars(module).get(cls)
    if (
        type(owner) is not type
        or owner.__module__ != module.__name__
        or owner.__qualname__ != cls
    ):
        raise ValueError("Expected a class defined in the worker module")
    return owner, attr


def binding(module: ModuleType, name: str) -> Any:
    owner, attr = _owner(module, name)
    return vars(owner).get(attr, _MISSING)


def _loaded_import(node: ast.ImportFrom | ast.Import) -> object:
    alias = node.names[0]
    origin = node.module if isinstance(node, ast.ImportFrom) else alias.name
    module = sys.modules.get(origin) if origin else None
    if module is None:
        raise ValueError("Import must already be loaded")
    if isinstance(node, ast.Import):
        return module
    if alias.name not in vars(module):
        raise ValueError("Import must already be bound")
    return vars(module)[alias.name]


def check_additions(module: ModuleType, edits: Edits) -> None:
    for name, node in edits.added.items():
        owner, attr = _owner(module, name)
        if inspect.getattr_static(owner, attr, _MISSING) is not _MISSING or (
            owner is module and attr in vars(builtins)
        ):
            raise ValueError("Cannot shadow an existing binding")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _loaded_import(node)


def _metadata(fn: FunctionType, name: str) -> object:
    if name == "__annotations__" and (annotate := getattr(fn, "__annotate__", None)):
        # Python 3.14 defers annotation evaluation. Preserve the original thunk.
        return annotate
    return getattr(fn, name)


@dataclass(frozen=True)
class _Write:
    owner: FunctionType | ModuleType | type
    name: str
    before: object
    after: object

    def check(self, applied: bool) -> None:
        expected = self.after if applied else self.before
        if isinstance(self.owner, FunctionType):
            value = _metadata(self.owner, self.name)
        else:
            value = vars(self.owner).get(self.name, _MISSING)
        if value is not expected:
            raise ValueError("Binding changed during the transaction")

    def set(self, applied: bool) -> None:
        value = self.after if applied else self.before
        if value is _MISSING:
            delattr(self.owner, self.name)
        else:
            attr = self.name
            if attr == "__annotations__" and callable(value):
                attr = "__annotate__"
            setattr(self.owner, attr, value)


@dataclass
class Patch:
    """One module, including all functions that the probe must witness."""

    module: ModuleType
    target: str
    base_hash: str
    candidate_hash: str
    edits: Edits
    functions: dict[str, FunctionType]
    writes: list[_Write] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name, fn in self.functions.items():
            code = function_code(self.edits.code, name)
            self.writes.append(_Write(fn, "__code__", fn.__code__, code))

    def check(self, applied: bool) -> None:
        if sys.modules.get(self.module.__name__) is not self.module or any(
            binding(self.module, name) is not fn for name, fn in self.functions.items()
        ):
            raise ValueError("Function binding changed during the transaction")
        if not applied:
            check_additions(self.module, self.edits)
        for write in self.writes:
            write.check(applied)

    def stage(self) -> None:
        """Materialize only validated declarations after the baseline probe."""
        edits = self.edits
        namespace = vars(self.module)
        additions: dict[str, Any] = {}

        def define(name: str, node: ast.stmt) -> Any:
            owner, attr = _owner(self.module, name)
            local = additions.copy()
            if owner is not self.module:
                local.update(vars(owner))
            flags = edits.code.co_flags & __future__.annotations.compiler_flag
            declaration = ast.Module(body=[node], type_ignores=[])
            code = compile(
                declaration, "<live-update>", "exec", flags, dont_inherit=True
            )
            exec(code, namespace, local)
            return local[attr]

        for name, node in edits.added.items():
            owner, attr = _owner(self.module, name)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                value = _loaded_import(node)
            else:
                value = define(name, node)
                if isinstance(node, ast.FunctionDef):
                    code = function_code(edits.code, name)
                    if code.co_freevars == ("__class__",):
                        method = FunctionType(
                            code,
                            namespace,
                            attr,
                            value.__defaults__,
                            (CellType(owner),),
                        )
                        method.__kwdefaults__ = value.__kwdefaults__
                        method.__annotations__ = value.__annotations__
                        value = method
                    value.__qualname__ = name
                    value.__code__ = code
            if owner is self.module:
                additions[name] = value
            self.writes.append(_Write(owner, attr, _MISSING, value))
        for name, node in edits.changed.items():
            fn = self.functions[name]
            doc = ast.get_docstring(node, clean=False)
            if doc != fn.__doc__:
                self.writes.append(_Write(fn, "__doc__", fn.__doc__, doc))
            if name not in edits.signatures:
                continue
            updated = define(name, node)
            for attr in ("__defaults__", "__kwdefaults__", "__annotations__"):
                self.writes.append(
                    _Write(fn, attr, _metadata(fn, attr), _metadata(updated, attr))
                )


def publish(patches: tuple[Patch, ...], applied: bool) -> None:
    writes = [write for patch in patches for write in patch.writes]
    if not applied:
        writes.reverse()
    done = []
    try:
        for write in writes:
            write.check(not applied)
            write.set(applied)
            done.append(write)
    except Exception:
        for write in reversed(done):
            write.set(not applied)
        raise
