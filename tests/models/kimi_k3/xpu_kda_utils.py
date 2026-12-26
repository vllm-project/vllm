# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate for tests that need the vllm-xpu-kernels KDA ops on XPU.

The pinned vllm-xpu-kernels release predates the KDA ops, so by default those
tests skip. With a vllm-xpu-kernels build that has them, set
VLLM_XPU_KDA_REQUIRE_OPS=1 to turn every such skip into a failure, so a green
run proves the SYCL path ran.
"""

import importlib
import os

import pytest
import torch

from vllm.platforms import current_platform

REQUIRE_OPS = os.environ.get("VLLM_XPU_KDA_REQUIRE_OPS", "").lower() in (
    "1",
    "true",
)
KDA_INTERFACE = "vllm_xpu_kernels.kda_interface"
KDA_OPS = ("kda_prefill", "kda_recurrent")


def skip_unless(available: bool, reason: str) -> None:
    """Skip if not `available`, or fail under VLLM_XPU_KDA_REQUIRE_OPS=1."""
    if available:
        return
    if REQUIRE_OPS:
        pytest.fail(f"{reason} (VLLM_XPU_KDA_REQUIRE_OPS=1)", pytrace=False)
    pytest.skip(reason)


def missing_kda_ops() -> list[str]:
    """Why the SYCL KDA path cannot run here; empty if it can."""
    if not current_platform.is_xpu():
        return ["not running on XPU"]
    try:
        importlib.import_module(KDA_INTERFACE)
    except ModuleNotFoundError as e:
        if e.name not in ("vllm_xpu_kernels", KDA_INTERFACE):
            raise
        return [f"{KDA_INTERFACE} is not installed"]
    missing = [
        f"torch.ops._xpu_C.{op} is not registered"
        for op in KDA_OPS
        if not hasattr(torch.ops._xpu_C, op)
    ]
    from vllm.models.kimi_k3.xpu.ops import kda

    for stage in ("prefill", "recurrent"):
        reason = kda._sycl(stage)[1]
        if reason is not None:
            missing.append(f"{stage}: {reason}")
    return list(dict.fromkeys(missing))


def require_kda_ops() -> None:
    missing = missing_kda_ops()
    skip_unless(not missing, "XPU KDA ops unavailable: " + "; ".join(missing))
