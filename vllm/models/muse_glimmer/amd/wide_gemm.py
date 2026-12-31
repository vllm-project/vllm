# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Muse Glimmer's NVFP4 linears at 17 to 128 rows, as one HIP launch
(wide_gemm.hip) for the target's five weight shapes on gfx950: decode steps of
many requests, or of drafts, which decode_gemm.py's kernel does not cover.

It reads the weight and the scales that decode_gemm.py packs. The MLP's
activations are rounded to NVFP4, so the kernel takes them in F16, which holds
them exactly and needs fewer instructions for the weights than BF16. The
assistant's MLP does not round them, and keeps the other kernels.
"""

import ctypes
import functools
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm.logger import init_logger
from vllm.models.muse_glimmer.amd import decode_gemm
from vllm.utils import hip_library as hip

logger = init_logger(__name__)

MIN_ROWS = decode_gemm.ROWS + 1
MAX_ROWS = 128


@dataclass(frozen=True)
class Shape:
    index: int  # SHAPE in wide_gemm.hip
    rounded: bool  # the activations are rounded to NVFP4, and passed in F16
    parts: int = 1  # workgroups that share k, at the most


SHAPES = {
    (39936, 6656): Shape(0, True),
    (6656, 19968): Shape(1, True, 6),
    (8704, 6656): Shape(2, False, 2),
    (6656, 4096): Shape(3, False),
    (202048, 6656): Shape(4, False),
}


def _build(shape: Shape) -> ctypes.CDLL:
    lib = hip.build_library(
        Path(__file__).with_name("wide_gemm.hip"),
        (
            "-O3",
            "-std=c++20",
            "--offload-arch=gfx950",
            "-mllvm",
            "-amdgpu-early-inline-all=true",
            "-mllvm",
            "-amdgpu-function-calls=false",
            # clang 24 of ROCm 10.1 compiles again at link time by default, which
            # can spill registers.
            "-fno-offload-lto",
            f"-DSHAPE={shape.index}",
        ),
        "muse_glimmer_gfx950",
    )
    p, i32 = ctypes.c_void_p, ctypes.c_int
    lib.muse_glimmer_wide_gemm.argtypes = [p] * 8 + [i32] * 3 + [p]
    lib.muse_glimmer_wide_gemm.restype = i32
    return lib


@functools.cache
def _libraries() -> dict[Shape, ctypes.CDLL]:
    """A library per shape. One takes up to 20 s to build, so all build at once."""
    with ThreadPoolExecutor(len(SHAPES)) as pool:
        return dict(zip(SHAPES.values(), pool.map(_build, SHAPES.values())))


@functools.cache
def available() -> bool:
    """Whether the kernels build here."""
    try:
        _libraries()
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        logger.warning("Muse Glimmer decodes on slower kernels above 16 rows: %s", e)
        return False
    return True


@functools.cache
def _workspace(
    n: int, k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor] | tuple[None, None]:
    """Partial sums of the workgroups that share k, and their counters, which are
    0 between calls. Launches of one stream can share them."""
    parts = SHAPES[n, k].parts
    if parts == 1:
        return None, None
    return (
        torch.zeros((parts, n // 16, 8, 64, 4), dtype=torch.float32, device=device),
        torch.zeros(n // 16 * 8, dtype=torch.int32, device=device),
    )


def supports(m: int, n: int, k: int, rounded: bool) -> bool:
    shape = SHAPES.get((n, k))
    return (
        shape is not None
        and shape.rounded == rounded
        and MIN_ROWS <= m <= MAX_ROWS
        and available()
    )


def wide_gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    scales: torch.Tensor,
    g: torch.Tensor,
    gx: torch.Tensor | None = None,
) -> torch.Tensor:
    """`g * x @ weight.T` in BF16 for contiguous rows `x` [m, k], the packed
    weight, its packed scales and the FP32 global scale. With `gx`, the FP32
    multiplier of the activations' rounding, `x` is F16 and holds `gx` times the
    activations; without it `x` is BF16."""
    m, k = x.shape
    n = w.shape[0]
    shape = SHAPES[n, k]
    assert 1 <= m <= MAX_ROWS and w.shape[1] == k // 2 and x.is_contiguous()
    assert x.dtype == (torch.bfloat16 if gx is None else torch.float16)
    for scale in (g, gx):
        assert scale is None or (scale.dtype == torch.float32 and scale.numel() == 1)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    parts, arrived = _workspace(n, k, x.device)
    hip.check(
        _libraries()[shape].muse_glimmer_wide_gemm(
            hip.ptr(x),
            hip.ptr(w),
            hip.ptr(scales),
            hip.ptr(g),
            hip.ptr(gx),
            hip.ptr(y),
            hip.ptr(parts),
            hip.ptr(arrived),
            m,
            n,
            k,
            hip.stream(),
        ),
        "Muse Glimmer's wide GEMM",
    )
    return y


@functools.cache
def warm(n: int, k: int, device: torch.device) -> None:
    """Launches each kernel of a shape once: HIP loads a kernel at its first
    launch, and a layer's first call can be inside a graph capture."""
    rounded = SHAPES[n, k].rounded
    w = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    s = decode_gemm.pack_scales(
        torch.zeros((n, k // 16), dtype=torch.uint8, device=device)
    )
    one = torch.ones((), dtype=torch.float32, device=device)
    for m in (32, 64, 128):
        dtype = torch.float16 if rounded else torch.bfloat16
        x = torch.zeros((m, k), dtype=dtype, device=device)
        wide_gemm(x, w, s, one, one if rounded else None)
