# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-wait weight-streaming decode GEMM (specialized decode): numerics vs torch."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or torch.cuda.get_device_capability()[0] != 10
    or torch.cuda.get_device_capability()[1] != 7,
    reason="sm_107 (Rubin) only",
)


@pytest.mark.parametrize("t", [32, 64, 96])
@pytest.mark.parametrize("n,out_dtype", [(4480, torch.float32), (3584, torch.bfloat16), (1000, torch.float32)])
def test_prewait_gemm_matches_torch(t, n, out_dtype):
    from vllm.models.kimi_k3.nvidia.specialized_decode import prewait_gemm as pg

    torch.manual_seed(t + n)
    k = 7168
    x = torch.randn(t, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    packed = pg.pack_weight(w)
    out = torch.full((t, n), float("nan"), device="cuda", dtype=out_dtype)
    pg.gemm(out, x, packed, n)
    ref = (x.float() @ w.float().t())
    if out_dtype == torch.bfloat16:
        torch.testing.assert_close(out.float(), ref.to(torch.bfloat16).float(), atol=2e-2, rtol=1.6e-2)
    else:
        torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-4)
    # deterministic (rank-ordered split-K sum)
    out2 = torch.empty_like(out)
    pg.gemm(out2, x, packed, n)
    assert torch.equal(out, out2)


@pytest.mark.parametrize("t,ns", [(32, 8), (64, 7), (96, 6)])
@pytest.mark.parametrize("pace", [0, 1440])
def test_prewait_gemm_coresident_bitwise(t, ns, pace):
    """The co-resident form (8 warps, <= 64 registers) with burst or paced pre-wait weight
    issue gives the same bits as the 1-CTA-per-SM form (same K order, same split-K sum)."""
    from vllm.models.kimi_k3.nvidia.specialized_decode import prewait_gemm as pg

    torch.manual_seed(t)
    n, k = 4480, 7168
    x = torch.randn(t, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    packed = pg.pack_weight(w)
    ref = torch.empty(t, n, device="cuda", dtype=torch.float32)
    pg.gemm(ref, x, packed, n, (4, 1, 6, 6, 3, 0, 0))
    out = torch.full_like(ref, float("nan"))
    pg.gemm(out, x, packed, n, (4, 1, ns, 2, 1, pace, 1))
    assert torch.equal(out, ref)
    torch.testing.assert_close(out, x.float() @ w.float().t(), atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("rows", [97, 100, 103, 104, 112])
def test_prewait_gemm_padded_tile(rows):
    """Rows 97-112 run the T = 112 tile with the TMA zero-filling rows past n: the n stored
    rows equal the same tile on an explicitly zero-padded x (bitwise), match torch, and the
    output past n is never written; eager and CUDA graph agree."""
    from vllm.models.kimi_k3.nvidia.specialized_decode import prewait_gemm as pg

    assert pg.tile(rows) == 112 and pg.supported(rows, 7168)
    torch.manual_seed(rows)
    n, k = 4480, 7168
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
    packed = pg.pack_weight(w)
    out = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.float32)
    pg.gemm(out, x, packed, n)
    xp = torch.zeros(112, k, device="cuda", dtype=torch.bfloat16)
    xp[:rows] = x
    ref = torch.full((112, n), float("nan"), device="cuda", dtype=torch.float32)
    pg.gemm(ref, xp, packed, n)
    assert torch.equal(out, ref[:rows])
    torch.testing.assert_close(out, x.float() @ w.float().t(), atol=1e-3, rtol=1e-4)
    # guard: a wider buffer whose first `rows` rows are the output keeps its tail untouched
    big = torch.full((rows + 8, n), 7.0, device="cuda", dtype=torch.float32)
    pg.gemm(big[:rows], x, packed, n)
    assert torch.equal(big[:rows], out) and bool((big[rows:] == 7.0).all())
    g_out = torch.full_like(out, float("nan"))
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        pg.gemm(g_out, x, packed, n)
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_out, out)
