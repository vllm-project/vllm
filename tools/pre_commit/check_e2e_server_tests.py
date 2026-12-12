# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lint: keep API server tests under `tests/entrypoints/e2e/`.

CI runs `tests/entrypoints/e2e/` against both the Python and the Rust
frontend. A server test placed elsewhere in `tests/entrypoints/`, such as in
`unit_tests/`, still passes, but only ever on the Python frontend. Pre-commit
passes this check the files outside `e2e/`; any reference to a server launcher
from `tests/utils.py` there is reported:

    from tests.utils import RemoteOpenAIServer          # move the test to e2e/

Being AST-based, the check ignores docstrings and comments.
"""

import ast
import sys

# Files that reference a launcher without starting a server.
ALLOWLIST = {
    # Tests the launcher class itself.
    "tests/entrypoints/unit_tests/misc/test_remote_vllm_server.py",
}


def is_launcher(name: str) -> bool:
    # `RemoteVLLMServer` and its subclasses, such as `RemoteOpenAIServer`.
    return name.startswith("Remote") and "Server" in name


def check_source(source: str, filepath: str = "<string>") -> list[str]:
    try:
        tree = ast.parse(source, filename=filepath)
    except SyntaxError:
        return []

    violations = []
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.Name):
            names = [node.id]
        elif isinstance(node, ast.Attribute):
            names = [node.attr]
        else:
            continue
        for name in names:
            if is_launcher(name) and name not in seen:
                seen.add(name)
                violations.append(
                    f"{filepath}:{node.lineno}: `{name}` starts an API server; "
                    "move this test to the matching directory under "
                    "tests/entrypoints/e2e/ (see tests/AGENTS.md)"
                )
    return violations


def check_file(filepath: str) -> list[str]:
    if filepath in ALLOWLIST:
        return []
    try:
        with open(filepath, encoding="utf-8") as f:
            source = f.read()
    except (OSError, UnicodeDecodeError):
        return []
    return check_source(source, filepath)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: check_e2e_server_tests.py <file> ...", file=sys.stderr)
        return 1

    violations = [v for filepath in sys.argv[1:] for v in check_file(filepath)]
    for v in violations:
        print(v)
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
