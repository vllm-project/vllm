# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode's attention input projection (`DecodeProjection`: warp
split-K, cluster split-K or cuBLAS per row count) against an FP32 matmul of the same
BF16 operands, at the TP8 K3.1 shapes and every engine's row range, eager and
replayed from a CUDA graph."""

import pytest
import regex as re
import torch

from vllm.platforms import current_platform

if not (
    current_platform.is_cuda() and current_platform.is_device_capability_family(100)
):
    pytest.skip("The specialized decode needs SM10x", allow_module_level=True)
pytest.importorskip("cutlass")

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm import (  # noqa: E402
    decode,
    moon_projection,
    warp_splitk,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (  # noqa: E402
    drf_gemm,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.providers import (  # noqa: E402
    projection_policies,
)

# (N, K): TP8 K3.1 KDA input projection, DSA packed projection, DSA indexer wq_b.
SHAPES = [(6288, 7168), (3808, 7168), (4096, 1536)]
ROWS = [1, 2, 5, 16, 20, 64, 65, 160, 320]
RING = warp_splitk.WarpSplitKTactic(32, 8, 256, 4, 2)
MOON = moon_projection.WarpSplitKTactic(16, 16, 256, 5, 2, compact12=True)


def reference(x, weight):
    return x.float() @ weight.float().T


def check(out, ref):
    """BF16 rounding of an FP32-accumulated dot product (K <= 7168)."""
    assert torch.isfinite(out).all()
    err = (out.float() - ref).norm() / ref.norm()
    assert err < 4e-3, err
    torch.testing.assert_close(out.float(), ref, atol=0.1, rtol=2e-2)


@pytest.mark.parametrize("shape", SHAPES)
def test_decode_projection_rows(shape):
    n, k = shape
    gen = torch.Generator(device="cuda").manual_seed(n)
    weight = (torch.randn(n, k, device="cuda", generator=gen) / k**0.5).bfloat16()
    projection = decode.DecodeProjection(weight, ROWS, projection_policies(8, n, ROWS))
    engines = {}
    for rows in ROWS:
        x = torch.randn(rows, k, device="cuda", generator=gen).bfloat16()
        out = torch.full((rows, n), float("nan"), device="cuda", dtype=torch.bfloat16)
        projection.run(x, out)
        check(out, reference(x, weight))
        engines[rows] = projection.engine(rows)
    # Each engine serves its documented row range.
    assert engines[1] == engines[16] == "warp"
    assert engines[20] == engines[64] == "split_k"
    assert engines[65] == engines[320] == "cublas"


def test_decode_projection_graph_and_pitch():
    """Packed projection buffers with more rows than the step (the providers'
    `projected[:b]` rows) and CUDA-graph replay with new activations, every engine
    (warp split-K, cluster split-K, cuBLAS) checked after each replay."""
    n, k, cap = 3808, 7168, 320
    weight = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    rows = [5, 32, 160]
    projection = decode.DecodeProjection(weight, rows, projection_policies(8, n, rows))
    assert [projection.engine(b) for b in rows] == ["warp", "split_k", "cublas"]
    buffers = {
        b: torch.zeros(cap, n, device="cuda", dtype=torch.bfloat16) for b in rows
    }
    xs = {b: torch.randn(b, k, device="cuda").bfloat16() for b in rows}
    for b in rows:
        projection.run(xs[b], buffers[b][:b])  # warm up / compile outside capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for b in rows:
            projection.run(xs[b], buffers[b][:b])
    for _ in range(2):
        for b in rows:
            xs[b].copy_(torch.randn(b, k, device="cuda"))
            buffers[b].fill_(float("nan"))
        graph.replay()
        torch.accelerator.synchronize()
        for b in rows:
            check(buffers[b][:b], reference(xs[b], weight))
            # Rows past the step stay untouched.
            assert buffers[b][b:].isnan().all()


@pytest.mark.parametrize("m", [1, 8, 9, 16])
def test_warp_tactic_residency(m):
    """Warp split-K tactics keep every wave's CTAs resident (one SM's shared memory
    holds `ceil(ctas / SMs)` rings) and fit the kernel's limits."""
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for n, k in SHAPES:
        t = decode.warp_tactic(m, n, k, sms)
        ctas = (n // t.output_tile) * -(-m // t.token_tile)
        resident = -(-ctas // sms)
        need = resident * (decode._smem_bytes(t) + decode._CTA_RESERVED_SMEM)
        assert need <= decode._SM_SMEM_BYTES or t.stages == 2
        assert t.token_tile >= min(m, 16)


def test_decode_projection_strided_operands():
    """Activations the warp split-K cannot take (a row pitch wider than K, an
    offset not 32 B aligned) fall back to cuBLAS with the same result."""
    n, k, b = 3808, 7168, 5
    weight = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
    projection = decode.DecodeProjection(weight, [b], projection_policies(8, n, [b]))
    assert projection.engine(b) == "warp"
    wide = torch.randn(b, k + 64, device="cuda").bfloat16()
    for x in (wide[:, :k], wide.view(-1)[8 : 8 + b * k].view(b, k)):
        out = torch.empty(b, n, device="cuda", dtype=torch.bfloat16)
        projection.run(x, out)
        check(out, reference(x, weight))


def _drf_kernel(**options):
    options = {"norm": False, "resid": False, "act": False, **options}
    return drf_gemm.DrfWarpSplitKKernel(RING, eps=1e-5, **options)


# Name -> kernel over RING: the decode GEMV, its cluster split-K form (7 K tiles per
# CTA, so the ring is still reused) and the drafter's fused forms. The packed KDA
# projection has its own copy of the ring and one legal tactic.
RING_KERNELS = {
    "decode": lambda: warp_splitk.CpAsyncWarpSplitKKernel(RING, True, False),
    "decode_split4": lambda: warp_splitk.CpAsyncWarpSplitKKernel(RING, True, False, 9),
    "moon": lambda: moon_projection.MoonWarpSplitKKernel(MOON, True, False, 0),
    "draft_norm_resid": lambda: _drf_kernel(norm=True, resid=True),
    "draft_act": lambda: _drf_kernel(act=True),
    "draft_act_split4": lambda: _drf_kernel(act=True, ksplit=4),
}


@pytest.fixture(scope="module", params=list(RING_KERNELS))
def ring_ptx(request, tmp_path_factory):
    """PTX of a kernel whose stage ring is reused (28 K tiles over 4 or 5 stages)."""
    import cutlass
    from cutlass import cute
    from cutlass.cute import experimental as cute_ext
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    n, k = 1792, 7168
    bf16 = cutlass.BFloat16

    def fake(shape, dtype=bf16):
        strides = (shape[1], 1) if len(shape) == 2 else (1,)
        return make_fake_tensor(dtype, shape, strides, assumed_align=32)

    def rows(columns):
        return fake((cute.sym_int32(), columns))

    if request.param.startswith("decode"):
        operands = fake((n, k)), rows(k), fake((n,)), rows(n)
    elif request.param == "moon":
        n, groups = 6288, cutlass.Int32(392)
        operands = fake((n, k)), rows(k), groups, rows(n)
    else:
        columns = n // 2 if "act" in request.param else n
        table = fake((65536,), cutlass.Float32)
        operands = fake((n, k)), rows(k), rows(columns), rows(columns), table
    compiled = cute_ext.compile(
        RING_KERNELS[request.param](),
        *operands,
        make_fake_stream(),
        options=f"--keep-ptx --dump-dir={tmp_path_factory.mktemp('ptx')}",
    )
    assert compiled.__ptx__
    return compiled.__ptx__


# The orderings below are guarantees of the PTX memory model whose absence has not
# been seen to change a result, so they are checked in the PTX.


def test_ring_every_lane_releases_the_stage(ring_ptx, request):
    """A stage is refilled only after an arrive of every lane that read it."""
    counts, constants = [], {}
    for line in ring_ptx.splitlines():
        if mov := re.search(r"mov\.[bsu]32\s+(%r\d+),\s*(\d+);", line):
            constants[mov[1]] = mov[2]
        if init := re.search(r"mbarrier\.init\S*\s+\[.+\],\s*(%?\w+);", line):
            counts.append(int(constants.get(init[1], init[1])))
    loader_threads, compute_threads = (2 + RING.b_loader_warps) * 32, 4 * 32
    if "split" in request.node.callspec.id:
        counts.remove(1)  # the leader's mailbox of partial sums: one transaction
    assert sorted(counts) == sorted([loader_threads, compute_threads])
    assert "elect.sync" not in ring_ptx


def test_ring_epilogue_waits_for_prerequisite_grids(ring_ptx):
    """The warp that stores the output (and reads the residual) waits itself, after
    the reduction barrier and before its first global access."""
    store = ring_ptx.index("st.global")
    barrier = max(ring_ptx.rfind(op, 0, store) for op in ("bar.sync", "barrier.sync"))
    assert barrier > 0
    epilogue = ring_ptx[barrier:store]
    assert "griddepcontrol.wait" in epilogue
    assert "ld.global" not in epilogue[: epilogue.index("griddepcontrol.wait")]


def test_ring_loaders_exit_without_copies_in_flight(ring_ptx):
    """Both loader paths (weight, activation) drain after their last arrive."""
    assert ring_ptx.count("cp.async.wait_all") >= 2
    assert ring_ptx.rindex("cp.async.wait_all") > ring_ptx.rindex(
        "cp.async.mbarrier.arrive"
    )
