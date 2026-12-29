# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's NVFP4 linears at decode row counts, as one HIP launch
(decode_gemm.hip) for the target's five weight shapes on gfx950.

The kernel streams the weight in the operand order of the matrix unit. `pack`
moves the 4-bit values of 16 rows within the 8 K bytes the rows take, so the
packed weight replaces the checkpoint's and nvfp4.py's Triton kernels read it
too. The scales, an eighth of the values' bytes, are kept in both orders.

Each wave scales its slice of a row (256 to 512 values) by a power of two to
fit FP16. A value keeps every bit down to 2^-28 of the slice's norm.
"""

import ctypes
import functools
import subprocess
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.utils import hip_library as hip

logger = init_logger(__name__)

ROWS = 16  # of a launch; more rows take a second one

# (n, k): tiles of 128 values of k that each of a workgroup's 16 waves holds,
# the workgroups that share k, and the most rows. 17 to 32 rows go to the shapes
# where two launches beat one of the Triton kernel's.
_WAVES_43, _WAVES_2 = [4] * 4 + [3] * 12, [2] * 16
SHAPES = {
    (39936, 6656): (_WAVES_43, 1, 32),
    (6656, 19968): (_WAVES_43, 3, 16),
    (8704, 6656): (_WAVES_43, 1, 16),
    (6656, 4096): (_WAVES_2, 1, 32),
    (202048, 6656): (_WAVES_43, 1, 32),
}


@dataclass(frozen=True)
class Workspace:
    """Partial sums of the workgroups that share k. Launches that can overlap
    on the GPU need one each; those of one stream can share it."""

    parts: torch.Tensor  # FP32 [parts, n / 16, 64, 4]
    arrived: torch.Tensor  # int32 [n / 16], 0 between calls


@functools.cache
def _library() -> ctypes.CDLL:
    lib = hip.build_library(
        Path(__file__).with_name("decode_gemm.hip"),
        (
            "-O3",
            "-std=c++20",
            "--offload-arch=gfx950",
            "-mllvm",
            "-amdgpu-early-inline-all=true",
            "-mllvm",
            "-amdgpu-function-calls=false",
        ),
        "muse_glimmer_gfx950",
    )
    p, i32 = ctypes.c_void_p, ctypes.c_int
    lib.muse_glimmer_decode_gemm.argtypes = [p] * 7 + [i32] * 3 + [p]
    lib.muse_glimmer_decode_gemm.restype = i32
    return lib


@functools.cache
def available() -> bool:
    """Whether the kernel builds here. The Triton kernels need no hipcc."""
    try:
        _library()
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        logger.warning("Muse Glimmer decodes on slower Triton kernels: %s", e)
        return False
    return True


@functools.cache
def _workspace(n: int, k: int, device: torch.device) -> Workspace | None:
    parts = SHAPES[n, k][1]
    if parts == 1:
        return None
    return Workspace(
        torch.zeros((parts, n // 16, 64, 4), dtype=torch.float32, device=device),
        torch.zeros(n // 16, dtype=torch.int32, device=device),
    )


def pack(w: torch.Tensor) -> torch.Tensor:
    """[n, k / 2] bytes in the kernel's order: for each 16 rows and 128 values
    of k, 4 runs of 32 values, each run the 16 rows' 16 bytes."""
    n, b = w.shape
    w = w.reshape(n // 16, 16, b // 64, 4, 16)
    return w.permute(0, 2, 3, 1, 4).reshape(n, b).contiguous()


def pack_scales(s: torch.Tensor) -> torch.Tensor:
    """The scales [n, k / 16] grouped by the slice of k that a wave holds."""
    n, blocks = s.shape
    waves, parts, _ = SHAPES[n, 16 * blocks]
    s = s.reshape(n // 16, 16, blocks // 8, 4, 2)
    slices = s.split(waves * parts, dim=2)
    s = torch.cat(
        [a.permute(0, 3, 1, 2, 4).reshape(n // 16, -1) for a in slices], dim=1
    ).flatten()
    # The last lane of a slice of 3 tiles reads 2 bytes past its 6.
    return torch.cat([s, s.new_zeros(16)])


def supports(m: int, n: int, k: int) -> bool:
    return (n, k) in SHAPES and 1 <= m <= SHAPES[n, k][2]


def decode_gemm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """`g * x @ weight.T` in BF16 for contiguous BF16 rows `x` [m, k], the
    `pack`ed weight, its `pack_scales` and the FP32 global scale."""
    m, k = x.shape
    n = w.shape[0]
    assert supports(m, n, k) and w.shape[1] == k // 2
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    assert g.dtype == torch.float32 and g.numel() == 1
    y = x.new_empty((m, n))
    space = _workspace(n, k, x.device)
    for r in range(0, m, ROWS):
        hip.check(
            _library().muse_glimmer_decode_gemm(
                hip.ptr(x[r:]),
                hip.ptr(w),
                hip.ptr(scales),
                hip.ptr(g),
                hip.ptr(y[r:]),
                hip.ptr(space.parts if space else None),
                hip.ptr(space.arrived if space else None),
                min(ROWS, m - r),
                n,
                k,
                hip.stream(),
            ),
            "Muse Glimmer's decode GEMM",
        )
    return y


@functools.cache
def warm(n: int, k: int, device: torch.device) -> None:
    """Launches the kernel of a shape once: HIP loads a kernel at its first
    launch, and a layer's first call can be inside a graph capture."""
    x = torch.zeros((1, k), dtype=torch.bfloat16, device=device)
    w = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    s = torch.zeros((n, k // 16), dtype=torch.uint8, device=device)
    g = torch.ones((), dtype=torch.float32, device=device)
    decode_gemm(x, w, pack_scales(s), g)
