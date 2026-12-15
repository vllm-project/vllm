# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
from collections.abc import Sequence
from concurrent.futures.process import ProcessPoolExecutor
from functools import cache
from typing import Any

import regex as re
import torch


def cuda_is_initialized() -> bool:
    """Check if CUDA is initialized."""
    if not torch.cuda._is_compiled():
        return False
    return torch.cuda.is_initialized()


def cuda_is_in_bad_fork() -> bool:
    """Check if this process was forked from one that had initialized CUDA.

    torch reports CUDA as uninitialized in such a child, yet CUDA cannot be
    initialized there, nor in any process forked from it.
    """
    if not torch.cuda._is_compiled():
        return False
    return torch.cuda._is_in_bad_fork()


def xpu_is_initialized() -> bool:
    """Check if XPU is initialized."""
    if not torch.xpu._is_compiled():
        return False
    return torch.xpu.is_initialized()


def cuda_get_device_properties(
    device, names: Sequence[str], init_cuda=False
) -> tuple[Any, ...]:
    """Get specified CUDA device property values without initializing CUDA in
    the current process."""
    if init_cuda or cuda_is_initialized():
        props = torch.cuda.get_device_properties(device)
        return tuple(getattr(props, name) for name in names)

    # Run in subprocess to avoid initializing CUDA as a side effect.
    mp_ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx) as executor:
        return executor.submit(cuda_get_device_properties, device, names, True).result()


def cuda_mps_enabled(device: int = 0, init_cuda: bool = False) -> bool | None:
    """Whether CUDA contexts this process creates on `device` are shared through
    CUDA MPS, without initializing CUDA in the current process.

    Returns `None` when the CUDA driver cannot be queried.
    """
    if init_cuda or cuda_is_initialized():
        try:
            from cuda.bindings import driver as cu
        except ImportError:
            return None
        ok = cu.CUresult.CUDA_SUCCESS
        if cu.cuInit(0)[0] != ok:
            return None
        err, dev = cu.cuDeviceGet(device)
        if err != ok:
            return None
        attr = cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_MPS_ENABLED
        err, enabled = cu.cuDeviceGetAttribute(attr, dev)
        return bool(enabled) if err == ok else None

    # Run in subprocess to avoid initializing CUDA as a side effect.
    mp_ctx = multiprocessing.get_context("fork")
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp_ctx) as executor:
            return executor.submit(cuda_mps_enabled, device, True).result()
    except Exception:
        return None


@cache
def is_pin_memory_available() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_pin_memory_available()


@cache
def is_uva_available() -> bool:
    """Check if Unified Virtual Addressing (UVA) is available."""
    from vllm.platforms import current_platform

    if current_platform.is_cpu():
        return True
    # UVA requires pinned memory. Under NVIDIA Confidential Computing the
    # device-side view of pinned host memory is not coherent (the GPU reads a
    # stale snapshot), so treat UVA as unavailable and fall back to explicit
    # copies (see vllm.v1.conf_compute_utils).
    return is_pin_memory_available() and not current_platform.is_confidential_compute()


@cache
def num_compute_units(device_id: int = 0) -> int:
    """Get the number of compute units of the current device."""
    from vllm.platforms import current_platform

    return current_platform.num_compute_units(device_id)


@cache
def get_device_name_as_file_name(device_id: int = 0) -> str:
    from vllm.platforms import current_platform

    name = current_platform.get_device_name(device_id)
    name = re.sub(r"[\s/]+", "_", name)
    return name
