# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch
from packaging.version import Version

from vllm.platforms import current_platform


def is_rdna3_device() -> bool:
    if not current_platform.is_rocm():
        return False
    if torch.cuda.is_initialized():
        arch = torch.cuda.get_device_properties("cuda").gcnArchName
        return arch.startswith(("gfx110", "gfx115"))
    return current_platform.get_device_capability() in ((11, 0), (11, 5))


@cache
def _has_flydsl() -> bool:
    try:
        return Version(version("flydsl")) >= Version("0.4.1")
    except PackageNotFoundError:
        return False


def rdna3_nvfp4_support() -> tuple[bool, str | None]:
    if not is_rdna3_device():
        return False, "FlyDSL NVFP4 requires ROCm on RDNA 3 or 3.5"
    if not _has_flydsl():
        return False, "FlyDSL NVFP4 requires flydsl >= 0.4.1"
    return True, None
