# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx950 FlyDSL persistent BF16 prefill GEMM kernel and op dispatch."""

import os
import subprocess
import sys

import pytest
import torch


def _is_gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")


pytestmark = pytest.mark.skipif(
    not _is_gfx950(), reason="Requires ROCm gfx950 GPU"
)


def _has_flydsl() -> bool:
    try:
        import flydsl.compiler  # noqa: F401

        return True
    except Exception:
        return False


@pytest.mark.skipif(not _has_flydsl(), reason="Requires flydsl")
def test_registered_op_prefill_persistent_gemm_subprocess():
    """Enable VLLM_ROCM_PREFILL_BF16_PERSISTENT=1 before op registration, run
    torch.ops.vllm.rocm_unquantized_gemm on eligible shapes (including tile
    tails) and a shape just below the cutoff, verify the persistent kernel
    actually launched, and check accuracy against an FP32 reference."""
    script = """
import math
import torch
import vllm.model_executor.layers.utils  # triggers direct_register_custom_op
from vllm.model_executor.kernels.linear.flydsl import (
    persistent_gemm,
    persistent_gemm_dispatch as dispatch,
)

tile = persistent_gemm.Tile()
_, cus = persistent_gemm._device_shape(0)
min_tiles = dispatch.MIN_TILES_PER_CU * cus
k = dispatch.MIN_K  # 4096

# 1. Eligible shape with tile tails on both M and N:
#    Pick n_tiles so N is not a multiple of tile.n (256), while still % FRAG (16) == 0.
#    Pick m_tiles so m_tiles * n_tiles >= min_tiles, and M is not a multiple of tile.m (384).
n_tiles = 16
n = (n_tiles - 1) * tile.n + 112  # tail of 112 (multiple of 16, < 256)
m_tiles = math.ceil(min_tiles / n_tiles)
m = (m_tiles - 1) * tile.m + 137  # tail of 137 (< 384)
assert -(-m // tile.m) * -(-n // tile.n) >= min_tiles

# 2. Shape just below the cutoff (same N, one fewer M tile):
m_below = max(tile.m, (m_tiles - 1) * tile.m)
while -(-m_below // tile.m) * -(-n // tile.n) >= min_tiles:
    m_below -= tile.m
assert m_below >= tile.m
assert -(-m_below // tile.m) * -(-n // tile.n) < min_tiles

calls = []
orig_gemm = persistent_gemm.bf16_prefill_gemm

def spy_gemm(x, weight, out=None, tile=persistent_gemm.Tile()):
    calls.append((tuple(x.shape), tuple(weight.shape)))
    return orig_gemm(x, weight, out=out, tile=tile)

persistent_gemm.bf16_prefill_gemm = spy_gemm

torch.manual_seed(0)
x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.02
w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02

out = torch.ops.vllm.rocm_unquantized_gemm(x, w, None)
assert len(calls) == 1, f"Expected persistent kernel to launch once, got {calls}"
assert 0 in dispatch._active_devices

ref = (x.float() @ w.float().T).to(torch.bfloat16)
torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

# Shape just below cutoff should fall back (not call persistent kernel).
x_below = x[:m_below]
out_below = torch.ops.vllm.rocm_unquantized_gemm(x_below, w, None)
assert len(calls) == 1, f"Expected fallback below cutoff, but kernel launched: {calls}"
ref_below = (x_below.float() @ w.float().T).to(torch.bfloat16)
torch.testing.assert_close(out_below, ref_below, rtol=2e-2, atol=2e-2)
"""
    env = os.environ.copy()
    env["VLLM_ROCM_PREFILL_BF16_PERSISTENT"] = "1"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.skipif(not _has_flydsl(), reason="Requires flydsl")
def test_out_and_stride_validation():
    """Validate out (device, overlap, stride) and 32-bit stride bounds."""
    from vllm.model_executor.kernels.linear.flydsl import persistent_gemm

    tile = persistent_gemm.Tile()
    m, n, k = tile.m, tile.n, persistent_gemm.K_MULTIPLE * 32
    x = torch.randn((m, k), dtype=torch.bfloat16, device="cuda") * 0.02
    w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.02

    assert persistent_gemm.supports(x, w, tile=tile)

    # Wrong device for out.
    out_cpu = torch.empty((m, n), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="out must be"):
        persistent_gemm.bf16_prefill_gemm(x, w, out=out_cpu, tile=tile)

    # Overlapping out (aliases x).
    out_alias = x[:, :n]
    with pytest.raises(ValueError, match="overlap"):
        persistent_gemm.bf16_prefill_gemm(x, w, out=out_alias, tile=tile)

    # Bad stride (non-8-aligned row stride).
    buf = torch.empty((m, n + 4), dtype=torch.bfloat16, device="cuda")
    out_bad_stride = buf[:, :n]
    with pytest.raises(ValueError, match="out must be"):
        persistent_gemm.bf16_prefill_gemm(x, w, out=out_bad_stride, tile=tile)

    # 32-bit stride bound check in supports().
    huge_stride = (1 << 31) // ((tile.m - 1) * 2) + 8
    x_huge = torch.empty_strided(
        (m, k), (huge_stride, 1), dtype=torch.bfloat16, device="meta"
    )
    assert not persistent_gemm._stride_fits_i32(
        x_huge.stride(0), tile.m, persistent_gemm.STAGE_K
    )
