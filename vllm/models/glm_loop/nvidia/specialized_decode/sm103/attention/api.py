# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Typed example arguments for `cute.compile` of the attention kernels (zero
pointers, unit sizes, a `CUstream`), shared by every compile site of the decode
glue (`specialized_decode/sparse_mla.py`)."""


def example_args() -> dict[str, tuple]:
    """Typed example arguments per kernel kind for `cute.compile` (pointers 0,
    sizes 1, scalars 1e-5)."""
    import cuda.bindings.driver as cuda
    from cutlass import Float32, Int32, Int64

    z, f, s = Int64(0), Float32(1e-5), cuda.CUstream(0)
    one = Int32(1)
    return {
        "sparse": (z,) * 5 + (one, f, f, z, z, z, Int32(0), Int32(6), z, z, z, s),
        "prologue": (z,) * 11
        + (one, one)
        + (z,) * 4
        + (f, f)
        + (z,) * 6
        + (f,)
        + (z,) * 13
        + (Int32(0), z, z, s),
    }
