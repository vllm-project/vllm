# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""JIT build of this package's CUDA extensions."""

import os
from typing import Any

import torch


def load_cuda_extension(
    name: str,
    source: str,
    include_dirs: tuple[str, ...] = (),
    defines: tuple[str, ...] = (),
) -> Any:
    """Build (once, cached on disk) and import a CUDA extension of this
    package for the current device, without a compiler cache wrapper (one can
    be killed mid-build under a job scheduler)."""
    from torch.utils.cpp_extension import load

    major, minor = torch.cuda.get_device_capability()
    suffix = "a" if major >= 9 else ""
    saved = os.environ.get("TORCH_NO_COMPILER_WRAPPER")
    os.environ["TORCH_NO_COMPILER_WRAPPER"] = "1"
    try:
        return load(
            name=name,
            sources=[source],
            extra_include_paths=list(include_dirs),
            extra_cuda_cflags=[
                "-O3",
                (
                    f"-gencode=arch=compute_{major}{minor}{suffix},"
                    f"code=sm_{major}{minor}{suffix}"
                ),
                *(f"-D{d}" for d in defines),
            ],
            verbose=False,
        )
    finally:
        if saved is None:
            os.environ.pop("TORCH_NO_COMPILER_WRAPPER", None)
        else:
            os.environ["TORCH_NO_COMPILER_WRAPPER"] = saved
