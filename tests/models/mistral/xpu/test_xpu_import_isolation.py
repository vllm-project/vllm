# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU copies of the Mistral packages never import the NVIDIA ones."""

import ast
from pathlib import Path

import pytest

import vllm
from vllm.platforms import current_platform

if not current_platform.is_xpu():
    pytest.skip("XPU-only model packages", allow_module_level=True)

ROOT = Path(vllm.__file__).parent / "models" / "mistral"
XPU_DIRS = [ROOT / "xpu", ROOT / "mistral_large4" / "xpu"]


def _imports(path: Path) -> list[str]:
    """Imported module paths; relative imports keep their dots."""
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            names.extend(f"{module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
    return names


@pytest.mark.parametrize(
    "path",
    [p for d in XPU_DIRS for p in sorted(d.rglob("*.py"))],
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_no_nvidia_imports(path: Path):
    bad = [
        m
        for m in _imports(path)
        if {"nvidia", "amd"} & set(m.replace(".", " ").split())
    ]
    assert not bad, f"{path} imports {bad}"
