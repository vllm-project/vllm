# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys
from pathlib import Path


def test_empty_lora_path_is_rejected_in_optimized_mode():
    code = """
from vllm.lora.request import LoRARequest

for args in (("adapter", 1), ("adapter", 1, "")):
    try:
        LoRARequest(*args)
    except ValueError as exc:
        if str(exc) != "lora_path cannot be empty":
            raise
    else:
        raise AssertionError("LoRARequest accepted an empty path")

LoRARequest("adapter", 1, "local-adapter")
"""
    result = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
