# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Model hook overrides must name their parameters: forwarding *args/**kwargs
hides a stale signature from the hook-signature test in test_registry.py."""

import ast
import sys
from pathlib import Path

MODEL_PY = Path(__file__).resolve().parents[2] / "vllm" / "models" / "model.py"


def hook_names() -> frozenset[str]:
    """`HOOKS` and `LIFECYCLE` of vllm/models/model.py, read by AST."""
    names: set[str] = set()
    for node in ast.parse(MODEL_PY.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) in ("HOOKS", "LIFECYCLE") for t in node.targets
        ):
            names |= set(ast.literal_eval(node.value))
    return frozenset(names)


def hook_forwarding(tree: ast.Module, hooks: frozenset[str]) -> list[str]:
    """Hook-named methods taking *args or **kwargs, as `line: Class.name`."""
    return [
        f"{f.lineno}: {cls.name}.{f.name}"
        for cls in ast.walk(tree)
        if isinstance(cls, ast.ClassDef)
        for f in cls.body
        if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))
        and f.name in hooks
        and (f.args.vararg or f.args.kwarg)
    ]


def main(paths: list[str]) -> int:
    hooks = hook_names()
    errors = [
        f"{path}:{x}"
        for path in paths
        for x in hook_forwarding(ast.parse(Path(path).read_text(), path), hooks)
    ]
    for e in errors:
        print(f"Model hook forwards *args/**kwargs (name its parameters): {e}")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
