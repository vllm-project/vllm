# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""NVIDIA CUDA discovery and single-node recipe preflight."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from core.tuning import Policy, TuningResult, WorkloadHints
from core.validation import RecipeSkipError

from .gpu import GPUDeviceInfo, GPUHardwareInfo, GPULayoutPolicy

CUDA_LAYOUT_POLICY = GPULayoutPolicy(
    supported_tp=(1, 2, 4, 8),
    allow_dense_dp=False,
    device_label="CUDA GPU",
    title="NVIDIA CUDA",
)


def detect_hardware() -> GPUHardwareInfo:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "NVIDIA GPU detection requires CUDA-enabled PyTorch"
        ) from exc

    if not torch.version.cuda or torch.version.hip:
        raise RuntimeError("NVIDIA GPU detection requires CUDA-enabled PyTorch")
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable in this process; check the NVIDIA driver "
            "and GPU visibility"
        )

    # Count CUDA devices explicitly in the NVIDIA backend.
    device_count = torch.cuda.device_count()  # noqa: TID251
    if device_count == 0:
        raise RuntimeError("No CUDA devices visible to this process")

    devices = []
    for index in range(device_count):
        name = torch.cuda.get_device_name(index)
        free, total = torch.cuda.mem_get_info(index)  # noqa: TID251
        if total <= 0 or not 0 <= free <= total:
            raise RuntimeError(
                f"CUDA device {index} reported invalid memory: "
                f"free={free}, total={total}"
            )
        devices.append(GPUDeviceInfo(index, name, total, free))
    return GPUHardwareInfo(devices=tuple(devices))


def _validate_device_count(
    config: dict[str, Any],
    hardware: GPUHardwareInfo | None,
    workload: WorkloadHints,
    result: TuningResult,
) -> None:
    if hardware is None:
        return

    tp = config.get("tensor-parallel-size", 1)
    pp = config.get("pipeline-parallel-size", 1)
    dp = config.get("data-parallel-size", 1)
    for name, value in (("TP", tp), ("PP", pp), ("DP", dp)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Invalid {name} value in recipe: {value!r}")

    required_devices = tp * pp * dp
    if required_devices > hardware.gpu_count:
        raise RecipeSkipError(
            "INSUFFICIENT_CUDA_DEVICES",
            f"Recipe requires {required_devices} visible GPUs "
            f"(TP={tp}, PP={pp}, DP={dp}); detected {hardware.gpu_count}",
            required_devices=required_devices,
            available_devices=hardware.gpu_count,
            parallelism={"tp": tp, "pp": pp, "dp": dp},
        )

    result.notes.append(
        f"CUDA devices={hardware.gpu_count}; retained recipe TP={tp}, PP={pp}, DP={dp}"
    )


DEFAULT_POLICIES: tuple[Policy, ...] = (_validate_device_count,)


def sweep_kwargs(hardware: GPUHardwareInfo) -> dict[str, Any]:
    return {
        "gpu_count": hardware.gpu_count,
        "gpu_layout_policy": replace(CUDA_LAYOUT_POLICY, devices=hardware.devices),
    }
