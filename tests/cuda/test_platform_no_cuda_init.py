# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test that platform imports do not prematurely initialize CUDA.

This is critical for Ray-based multi-GPU setups where workers need to
set CUDA_VISIBLE_DEVICES after importing vLLM but before CUDA is initialized.
If CUDA is initialized during import, device_count() gets locked and ignores
subsequent env var changes.
"""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).parent / "scripts"


def run_script(script_name: str) -> subprocess.CompletedProcess:
    """Run a test script in a subprocess with clean CUDA state."""
    script_path = SCRIPTS_DIR / script_name
    return subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
    )


def test_platform_import_does_not_init_cuda():
    """Test that importing vllm.platforms does not initialize CUDA."""
    result = run_script("check_platform_no_cuda_init.py")
    if result.returncode != 0:
        pytest.fail(f"Platform import initialized CUDA:\n{result.stderr}")


def test_device_count_respects_env_after_platform_import():
    """Test that device_count respects CUDA_VISIBLE_DEVICES after import."""
    result = run_script("check_device_count_respects_env.py")
    if result.returncode != 0:
        pytest.fail(
            f"device_count does not respect env var after import:\n{result.stderr}"
        )


def test_non_nvml_fallback_does_not_init_cuda_and_respects_env():
    """Fallback to NonNvmlCudaPlatform must not initialize CUDA before fork."""
    code = """
import ctypes
import os
import sys

for key in ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]:
    os.environ.pop(key, None)

has_cuda_driver = False
for name in ("libcuda.so.1", "libcuda.so"):
    try:
        lib = ctypes.CDLL(name)
        count = ctypes.c_int(0)
        if (
            lib.cuInit(0) == 0
            and lib.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
        ):
            has_cuda_driver = True
        break
    except OSError:
        continue

if not has_cuda_driver:
    print("NO_CUDA_DRIVER")
    sys.exit(0)

# Launch a clean child after probing so even a separate-process driver check
# mirrors the real pre-import state of the test interpreter.
"""
    probe_result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
    )
    assert probe_result.returncode == 0, probe_result.stderr
    if "NO_CUDA_DRIVER" in probe_result.stdout:
        pytest.skip("CUDA driver API not available")

    verify_code = """
import os

for key in ["CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"]:
    os.environ.pop(key, None)

import torch
from vllm.utils.import_utils import import_pynvml

assert not torch.cuda.is_initialized(), "CUDA initialized before import"

pynvml = import_pynvml()


class _FakeNVMLError(Exception):
    pass


def _fail_nvml_init():
    raise _FakeNVMLError("simulated NVML failure")


pynvml.nvmlInit = _fail_nvml_init

from vllm.platforms import current_platform

assert type(current_platform).__name__ == "NonNvmlCudaPlatform", (
    f"Expected NonNvmlCudaPlatform, got {type(current_platform).__name__}"
)
assert current_platform.is_cuda()
assert not torch.cuda.is_initialized(), (
    f"CUDA was initialized during fallback detection on {current_platform}"
)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
count = torch.accelerator.device_count()
assert count == 1, f"device_count()={count}, expected 1"
print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", verify_code],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        pytest.fail(
            f"Non-NVML fallback initialized CUDA or failed:\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
