# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Specialized backend packages select their paths in code, not through
environment switches (generalized from the Kimi K3 `test_k31_no_env_switches`).

Each package below may read stock vLLM settings (declared in `vllm/envs.py`),
infrastructure variables (`env_lint.INFRA_ALLOWED`) and the entries of its own
allowlist, each with the reason it is there. A backend feature that adds a
package adds a row; a new switch fails here until it becomes a config field or a
shape-based dispatch table.
"""

from pathlib import Path

import pytest

from .env_lint import REPO_ROOT, env_switches

pytestmark = pytest.mark.cpu_test

PACKAGES: dict[str, dict[str, str]] = {
    # The hook layer itself reads nothing.
    "vllm/v1/specialized_backend": {},
    "vllm/models/kimi_k3/nvidia": {
        # Upstream reads already on main, not declared in vllm/envs.py; to be
        # folded into the specialized decode's config by the decode backend port.
        "VLLM_KIMI_K3_DSA_LL64": "upstream (specialized_decode/cutedsl/dsa)",
        "VLLM_K3_SHARDED_MARKOV": "upstream (specialized_decode/drafter)",
    },
}


@pytest.mark.parametrize("package", sorted(PACKAGES))
def test_no_env_switches(package: str):
    root = REPO_ROOT / package
    assert root.is_dir(), root
    switches, scanned = env_switches(root, allowed=PACKAGES[package])
    assert scanned > 0, f"no sources scanned under {root}"
    assert not switches, switches


def test_lint_catches_new_switch(tmp_path: Path):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "a.py").write_text(
        "import os\nimport vllm.envs as envs\n"
        "X = os.environ.get('K31_NEW_SWITCH', '0')\n"
        "Y = envs.VLLM_CACHE_ROOT\n"
        "os.environ['WRITE_ONLY'] = '1'\n"
    )
    (pkg / "b.cu").write_text('const char* v = getenv("K31_CUDA_SWITCH");\n')
    switches, scanned = env_switches(pkg)
    assert scanned == 2
    assert set(switches) == {"K31_NEW_SWITCH", "K31_CUDA_SWITCH"}
    # An allowlisted name passes.
    switches, _ = env_switches(pkg, allowed={"K31_NEW_SWITCH", "K31_CUDA_SWITCH"})
    assert not switches
