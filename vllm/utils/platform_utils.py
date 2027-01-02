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


def get_device_identity() -> str:
    """Platform and architecture of the active worker device."""
    from vllm.platforms import current_platform

    device_id = 0
    if torch.cuda.is_initialized() or xpu_is_initialized():
        device_id = torch.accelerator.current_device_index()
        if current_platform.is_rocm():
            # ROCm's cached capability may describe a different visible device.
            props = torch.cuda.get_device_properties(device_id)
            return f"rocm:{props.gcnArchName.split(':')[0]}"
    cap = current_platform.get_device_capability(device_id)
    arch = (
        cap.as_version_str()
        if cap is not None
        else current_platform.get_device_name(device_id)
    )
    return f"{current_platform.device_name}:{arch}"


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


@cache
def is_pin_memory_available() -> bool:
    from vllm.platforms import current_platform

    return current_platform.is_pin_memory_available()


@cache
def is_uva_available() -> bool:
    """Check if Unified Virtual Addressing (UVA) is available."""
    from vllm.platforms import current_platform

    return current_platform.is_uva_available()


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
