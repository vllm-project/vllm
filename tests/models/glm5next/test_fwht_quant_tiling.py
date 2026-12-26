# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`_fwht_quant_kernel` output does not depend on its row tiling."""

import pytest
import torch

from vllm.models.glm5next.nvidia.ops.kpool_compress import (
    _fwht_quant_kernel,
    fwht128_quant_fp8,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Requires a GPU"
)


def _run(q: torch.Tensor, block_r: int, num_warps: int):
    n_rows = q.shape[0]
    q_fp8 = torch.empty((n_rows, 128), dtype=torch.float8_e4m3fn, device=q.device)
    q_scale = torch.empty((n_rows, 1), dtype=torch.float32, device=q.device)
    _fwht_quant_kernel[(triton.cdiv(n_rows, block_r),)](
        q, q_fp8, q_scale, n_rows, BLOCK_R=block_r, num_warps=num_warps
    )
    return q_fp8, q_scale


# Decode rows are tokens x 16 (or 32 padded) indexer heads.
@pytest.mark.parametrize("n_rows", [1, 2, 3, 16, 31, 33, 512, 2048, 4099])
def test_rocm_tiling_bit_exact(n_rows):
    g = torch.Generator(device="cuda").manual_seed(n_rows)
    q = torch.randn(n_rows, 128, generator=g, device="cuda") * 4
    q[::7] *= 1e3  # large rows: scale exponent changes
    q[1::11] = 0  # all-zero rows: the 1e-4 absmax floor
    q = q.bfloat16()

    ref_q, ref_s = _run(q, block_r=32, num_warps=2)
    new_q, new_s = _run(q, block_r=2, num_warps=1)
    assert torch.equal(new_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(new_s, ref_s)

    out_q, out_s = fwht128_quant_fp8(q)
    assert torch.equal(out_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(out_s, ref_s)
