# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment-switch lint for specialized backend packages.

A specialized backend selects its paths in code (shape-based dispatch tables,
config fields), not through environment switches. `scan_env_reads` finds every
environment read in a package's sources (`envs.X`, `getattr(envs, "X")`,
`os.environ[...]` / `os.environ.get(...)` / `os.getenv(...)`, C `getenv(...)`);
`env_switches` returns the reads that are neither stock vLLM settings (declared in
`vllm/envs.py`, honoured with their stock meaning) nor infrastructure variables
nor on the package's own allowlist.

Pure text scanning: imports nothing from vllm, so it runs on any CPU host.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

READ = re.compile(
    r"os\.environ\.get\(\s*['\"]([A-Za-z0-9_]+)"
    r"|os\.environ\[\s*['\"]([A-Za-z0-9_]+)['\"]\s*\](?!\s*=[^=])"
    r"|getenv\(\s*['\"]([A-Za-z0-9_]+)"
    r"|\benvs\.([A-Z][A-Z0-9_]+)"
    r"|getattr\(\s*envs\s*,\s*['\"]([A-Za-z0-9_]+)"
)

SOURCE_SUFFIXES = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc")

# Infrastructure variables: where toolchains and builds live. They select no
# compute path.
INFRA_ALLOWED = frozenset(
    {
        "CUDA_HOME",
        # The CuTe DSL's own target-architecture variable (read by the DSL).
        "CUTE_DSL_ARCH",
    }
)

_ENVS_KEY = re.compile(r"^\s+['\"]([A-Z][A-Z0-9_]+)['\"]\s*:", re.MULTILINE)


def stock_env_names(repo_root: Path = REPO_ROOT) -> frozenset[str]:
    """Names declared in `vllm/envs.py` (the `environment_variables` table)."""
    text = (repo_root / "vllm" / "envs.py").read_text(encoding="utf-8")
    return frozenset(_ENVS_KEY.findall(text))


def scan_env_reads(
    root: Path, exclude: Iterable[Path] = ()
) -> tuple[dict[str, set[str]], int]:
    """`({env name: {relative files}}, number of files scanned)` under `root`."""
    exclude = tuple(exclude)
    reads: dict[str, set[str]] = {}
    scanned = 0
    for path in sorted(root.rglob("*")):
        if path.suffix not in SOURCE_SUFFIXES or not path.is_file():
            continue
        # macOS AppleDouble metadata ("._x.py") is not source.
        if path.name.startswith("._"):
            continue
        if any(path.is_relative_to(e) for e in exclude):
            continue
        scanned += 1
        # Any file is scanned even when not valid UTF-8 (the patterns are ASCII),
        # so one stray byte cannot turn the lint off.
        text = path.read_bytes().decode("utf-8", errors="replace")
        for match in READ.finditer(text):
            name = next(g for g in match.groups() if g)
            reads.setdefault(name, set()).add(str(path.relative_to(root)))
    return reads, scanned


def env_switches(
    root: Path,
    allowed: Iterable[str] = (),
    exclude: Iterable[Path] = (),
    repo_root: Path = REPO_ROOT,
) -> tuple[dict[str, list[str]], int]:
    """Environment reads under `root` that are not stock, infrastructure or
    `allowed`: `({name: [files]}, number of files scanned)`."""
    reads, scanned = scan_env_reads(root, exclude)
    ok = stock_env_names(repo_root) | INFRA_ALLOWED | frozenset(allowed)
    return {k: sorted(v) for k, v in reads.items() if k not in ok}, scanned
