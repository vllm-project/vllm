# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hipcc builds of the gfx950 HIP kernels in this directory at first use.

Each `<name>_api.hip` is a C launch API over its `<name>.hip` kernels."""

import ctypes
import functools
from pathlib import Path

from vllm.utils.hip_library import build_library, check, ptr, stream

__all__ = ["check", "load_library", "ptr", "stream"]

SOURCES = Path(__file__).resolve().parent
FLAGS = (
    "-O3",
    "-std=c++17",
    "--offload-arch=gfx950",
    # ROCm 7.15's LLVM keeps MFMA accumulators in VGPRs by default, which
    # spills sf_attention's inner loop to scratch; the AGPR form needs no
    # scratch
    "-mllvm",
    "-amdgpu-mfma-vgpr-form=0",
)


@functools.cache
def load_library(name: str) -> ctypes.CDLL:
    """The library built from `<name>_api.hip`."""
    return build_library(
        SOURCES / f"{name}_api.hip", FLAGS, "zaya_gfx950", SOURCES.glob("*.hip")
    )
