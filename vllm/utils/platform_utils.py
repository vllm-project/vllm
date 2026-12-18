# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing
import os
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


# ROCm reports some SKUs under a different name than the one bundled tuned configs
# are keyed on (e.g. "AMD_Instinct_MI350X" vs "AMD_Instinct_MI350_OAM"). The
# aliased SKUs share the same GPU architecture, so their configs are reusable.
_ROCM_CONFIG_DEVICE_ALIASES: dict[str, tuple[str, ...]] = {
    "AMD_Instinct_MI350X": ("AMD_Instinct_MI350_OAM",),
    "AMD_Instinct_MI355X": ("AMD_Instinct_MI355_OAM",),
}


def resolve_rocm_device_config_file_path(config_file_path: str) -> str:
    """Return `config_file_path`, or the same file under an aliased device name.

    An exact match always wins; the alias is used only if the exact file is missing.
    """
    if os.path.exists(config_file_path):
        return config_file_path
    for name, aliases in _ROCM_CONFIG_DEVICE_ALIASES.items():
        marker = f"device_name={name},"
        if marker not in config_file_path:
            continue
        for alias in aliases:
            candidate = config_file_path.replace(marker, f"device_name={alias},")
            if os.path.exists(candidate):
                return candidate
    return config_file_path
