# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Discover compatible edits without executing candidate module statements."""

import ast
import inspect
from dataclasses import dataclass, field
from types import CodeType


def function_code(code: CodeType, name: str) -> CodeType:
    for part in name.split("."):
        matches = [
            c for c in code.co_consts if isinstance(c, CodeType) and c.co_name == part
        ]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous function binding")
        code = matches[0]
    return code


def _compatible(old: ast.arguments, new: ast.arguments) -> bool:
    def names(args):
        return [arg.arg for arg in args]

    def required(args):
        return {
            arg.arg
            for arg, default in zip(args.kwonlyargs, args.kw_defaults)
            if default is None
        }

    return (
        names(old.posonlyargs) == names(new.posonlyargs)
        and names(old.args) == names(new.args[: len(old.args)])
        and len(new.args) - len(new.defaults) <= len(old.args) - len(old.defaults)
        and set(names(old.kwonlyargs)) <= set(names(new.kwonlyargs))
        and required(new) <= required(old)
        and (not old.vararg or len(old.args) == len(new.args))
        and all(
            a is None or (b is not None and a.arg == b.arg)
            for a, b in ((old.vararg, new.vararg), (old.kwarg, new.kwarg))
        )
    )


def _check_default(node: ast.expr) -> None:
    if isinstance(node, ast.Name):
        return
    if isinstance(node, ast.Tuple):
        for part in node.elts:
            _check_default(part)
        return
    if not isinstance(node, (ast.Constant, ast.UnaryOp)):
        raise ValueError("Expected a literal or named default")
    ast.literal_eval(node)


def _check_definition(node: ast.FunctionDef) -> None:
    if node.decorator_list or getattr(node, "type_params", None):
        raise ValueError("Expected an undecorated Python function")
    for default in (*node.args.defaults, *node.args.kw_defaults):
        if default is not None:
            _check_default(default)
    for expr in (node.args, node.returns):
        if expr and any(
            isinstance(n, (ast.Call, ast.NamedExpr, ast.Lambda, ast.comprehension))
            for n in ast.walk(expr)
        ):
            raise ValueError("Unsupported expression in declaration")


def _check_class(node: ast.ClassDef) -> None:
    if (
        node.bases
        or node.keywords
        or node.decorator_list
        or getattr(node, "type_params", None)
    ):
        raise ValueError("Only plain helper classes are supported")
    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef):
            _check_definition(stmt)
        elif (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and not stmt.targets[0].id.startswith("__")
        ):
            _check_default(stmt.value)
        elif not (
            isinstance(stmt, ast.Pass)
            or (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
        ):
            raise ValueError("Expected methods or constants in a helper class")


@dataclass
class Edits:
    code: CodeType
    changed: dict[str, ast.FunctionDef] = field(default_factory=dict)
    added: dict[str, ast.stmt] = field(default_factory=dict)
    signatures: set[str] = field(default_factory=set)

    def _add(self, stmt: ast.stmt, prefix: str) -> None:
        if isinstance(stmt, ast.FunctionDef):
            _check_definition(stmt)
            name = stmt.name
        elif not prefix and isinstance(stmt, ast.ClassDef):
            _check_class(stmt)
            name = stmt.name
        elif not prefix and isinstance(stmt, (ast.Import, ast.ImportFrom)):
            if len(stmt.names) != 1 or (
                isinstance(stmt, ast.ImportFrom)
                and (stmt.level or stmt.module == "__future__")
            ):
                raise ValueError("Use one absolute import per statement")
            alias = stmt.names[0]
            name = alias.asname or alias.name
        else:
            raise ValueError("Unsupported structural change")
        if (
            not name.isidentifier()
            or name.startswith("__")
            or prefix + name in self.added
        ):
            raise ValueError("Invalid or duplicate addition")
        self.added[prefix + name] = stmt

    def discover(
        self, before: list[ast.stmt], after: list[ast.stmt], prefix: str = ""
    ) -> None:
        """Keep the original statement order, allowing only marked insertions."""
        index = 0
        for node in after:
            old = before[index] if index < len(before) else None
            if old is not None and ast.dump(old) == ast.dump(node):
                index += 1
                continue
            if (
                isinstance(old, ast.FunctionDef)
                and isinstance(node, ast.FunctionDef)
                and old.name == node.name
            ):
                name = prefix + node.name
                if (
                    old.name.startswith("__")
                    or old.decorator_list
                    or not _compatible(old.args, node.args)
                ):
                    raise ValueError("Incompatible function or method")
                if (
                    node.decorator_list
                    or getattr(node, "type_params", None)
                    or getattr(old, "type_params", None)
                ):
                    raise ValueError("Unsupported decorators or type parameters")
                if ast.dump(old.args) != ast.dump(node.args) or (
                    old.returns and ast.dump(old.returns)
                ) != (node.returns and ast.dump(node.returns)):
                    _check_definition(node)
                    self.signatures.add(name)
                self.changed[name] = node
            elif (
                not prefix
                and isinstance(old, ast.ClassDef)
                and isinstance(node, ast.ClassDef)
                and old.name == node.name
            ):
                self.discover(old.body, node.body, node.name + ".")
                node.body = old.body
                if ast.dump(old) != ast.dump(node):
                    raise ValueError("Existing class headers must stay unchanged")
            else:
                self._add(node, prefix)
                continue
            index += 1
        if index != len(before):
            raise ValueError("Cannot delete or reorder existing declarations")

    def validate(self, before: CodeType, target: str) -> None:
        if target not in self.changed:
            raise ValueError("The verification target must be updated")
        if len(self.changed) + len(self.added) > 32:
            raise ValueError("Too many bindings in one module")
        if any(len(name) > 256 for name in (*self.changed, *self.added)):
            raise ValueError("Binding name too long")
        for name in self.changed:
            old = function_code(before, name)
            new = function_code(self.code, name)
            if (
                old.co_flags | new.co_flags
            ) & inspect.CO_GENERATOR or old.co_freevars != new.co_freevars:
                raise ValueError("Unsupported generator or closure change")
        for name, node in self.added.items():
            if name in self.changed:
                raise ValueError("Duplicate change")
            if isinstance(node, ast.FunctionDef):
                code = function_code(self.code, name)
                if code.co_flags & inspect.CO_GENERATOR or code.co_freevars not in (
                    (),
                    ("__class__",),
                ):
                    raise ValueError("Unsupported helper generator or closure")
