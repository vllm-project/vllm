# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test batch-invariant matmul against torch.matmul for various shape combinations.

Tests correctness (matches torch.matmul) and batch invariance (result for one
item doesn't change based on other items in the batch).
"""

import pytest
import torch
from utils import skip_unsupported

import vllm.model_executor.determinism.batch_invariant as bi
from vllm.model_executor.determinism.batch_invariant import (
    bmm_batch_invariant,
    enable_batch_invariant_mode,
    linear_batch_invariant,
    matmul_batch_invariant,
    matmul_persistent,
)
from vllm.model_executor.determinism.batch_invariant_configs import (
    _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS,
    _get_matmul_config,
    _get_tuned_matmul_arch_family,
)
from vllm.platforms import current_platform

DEVICE_TYPE = current_platform.device_type


@skip_unsupported
@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        # 2D x 2D
        ((32, 64), (64, 16)),
        # 2D x 3D
        ((64, 16), (4, 16, 32)),
        # 3D x 2D
        ((4, 32, 64), (64, 16)),
        # 4D x 2D
        ((1, 4, 32, 64), (64, 16)),
        # 3D x 3D
        ((4, 32, 64), (4, 64, 16)),
        # 3D x 4D
        ((2, 32, 64), (1, 2, 64, 16)),
        # 4D x 3D (Gemma4 pattern)
        ((1, 2, 32, 64), (2, 64, 16)),
        # 4D x 4D
        ((1, 2, 32, 64), (4, 2, 64, 16)),
        # 2D x 4D
        ((32, 64), (1, 2, 64, 16)),
        # 2D x 5D
        ((32, 64), (1, 2, 2, 64, 16)),
        # 5D x 2D
        ((1, 2, 2, 32, 64), (64, 16)),
        # 5D x 5D
        ((1, 2, 4, 32, 64), (1, 2, 4, 64, 16)),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_correctness(a_shape, b_shape, dtype):
    """Compare matmul_batch_invariant against torch.matmul for various shapes."""
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    a = torch.rand(a_shape, dtype=dtype, device=device)
    b = torch.rand(b_shape, dtype=dtype, device=device)

    # Standard implementation (CUDA ops)
    standard_output = torch.matmul(a, b)

    # Batch-invariant implementation (Triton)
    triton_output = matmul_batch_invariant(a, b)

    # Compare outputs
    # Use looser tolerance for bfloat16 due to its lower precision
    if dtype == torch.bfloat16:
        rtol, atol = 1e-1, 1e-1  # 10% relative tolerance for bfloat16
    else:
        rtol, atol = 1e-2, 1e-2  # 1% for float16/float32

    torch.testing.assert_close(
        triton_output,
        standard_output,
        rtol=rtol,
        atol=atol,
        msg=f"matmul mismatch for a ndim={a.ndim}, b ndim={b.ndim},",
    )


@skip_unsupported
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matmul_batch_invariance(dtype):
    """Verify that the result for one item is bitwise identical regardless
    of what other items are in the batch.
    """
    device = torch.device(DEVICE_TYPE)

    torch.manual_seed(42)
    a_single = torch.rand((1, 64, 32), dtype=dtype, device=device)
    b = torch.rand((32, 128), dtype=dtype, device=device)

    standard_output = matmul_batch_invariant(a_single, b)

    a_batch = torch.rand((8, 64, 32), dtype=dtype, device=device)
    a_batch[3] = a_single[0]

    batch_output = matmul_batch_invariant(a_batch, b)
    batch_output_a = batch_output[3]

    assert torch.equal(standard_output[0], batch_output_a)


@skip_unsupported
@pytest.mark.parametrize("m", [8, 32, 256, 2048])
@pytest.mark.parametrize("transpose_b", [False, True], ids=["contiguous", "transposed"])
@pytest.mark.parametrize("n,k", [(2048, 2048), (3840, 4096), (8192, 3840)])
def test_matmul_batch_invariance_across_tuned_m_buckets(m, transpose_b, n, k):
    # Tuned M buckets must preserve each row's K-reduction order.
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    arch_family = _get_tuned_matmul_arch_family(capability)
    if arch_family not in _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS:
        pytest.skip("No tuned persistent matmul config for this architecture")

    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(42)
    a = torch.rand((m, k), dtype=torch.bfloat16, device=device)
    if transpose_b:
        b = torch.rand((n, k), dtype=torch.bfloat16, device=device).t()
    else:
        b = torch.rand((k, n), dtype=torch.bfloat16, device=device)

    single_output = matmul_batch_invariant(a[:1], b)
    batch_output = matmul_batch_invariant(a, b)

    assert torch.equal(single_output[0], batch_output[0])


@skip_unsupported
@pytest.mark.parametrize(
    "n,k,has_bias",
    [
        (2048, 1536, True),
        (1536, 1536, False),
        (17920, 1536, False),
        (1536, 8960, False),
    ],
)
def test_qwen25_tuned_linear_batch_invariance(n, k, has_bias):
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    family = _get_tuned_matmul_arch_family(capability)
    if family != "blackwell":
        pytest.skip("Qwen2.5-1.5B projection shapes are tuned for B200")

    assert family is not None
    shape_config = _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS[family].get((n, k))
    assert shape_config is not None
    batch_sizes = {1, 2}
    for (max_m, config), (_, next_config) in zip(
        shape_config.m_buckets, shape_config.m_buckets[1:]
    ):
        if config != next_config:
            batch_sizes.update((max_m, max_m + 1))
    batch_sizes.add(min(shape_config.m_buckets[-1][0], 256))

    torch.manual_seed(42)
    device = torch.device(DEVICE_TYPE)
    x = torch.randn((max(batch_sizes) + 1, k), dtype=torch.bfloat16, device=device)
    weight = torch.randn((n, k), dtype=torch.bfloat16, device=device)
    bias = torch.randn(n, dtype=torch.bfloat16, device=device) if has_bias else None
    first = linear_batch_invariant(x[:1], weight, bias)[0]
    last = linear_batch_invariant(x[-1:], weight, bias)[0]
    torch.testing.assert_close(
        first,
        torch.nn.functional.linear(x[:1], weight, bias)[0],
        rtol=0.1,
        atol=0.1,
    )

    for m in sorted(batch_sizes):
        expected = next(
            (config for max_m, config in shape_config.m_buckets if m <= max_m),
            shape_config.m_buckets[-1][1],
        )
        selected = _get_matmul_config(m, n, k, torch.bfloat16, {})
        assert (
            selected["BLOCK_SIZE_M"],
            selected["BLOCK_SIZE_N"],
            selected["BLOCK_SIZE_K"],
            selected["num_warps"],
            selected["num_stages"],
        ) == (
            expected.block_m,
            expected.block_n,
            shape_config.block_k,
            expected.num_warps,
            expected.num_stages,
        )
        batch = torch.cat((x[: m - 1], x[-1:]))
        output = linear_batch_invariant(batch, weight, bias)
        assert torch.equal(output[0], last if m == 1 else first), f"M={m}"
        assert torch.equal(output[-1], last), f"M={m}"


@pytest.fixture
def batch_invariant_mode():
    # The overrides are process-global: remove them so later tests compare
    # against the stock aten kernels again.
    enable_batch_invariant_mode()
    yield
    assert bi._batch_invariant_LIB is not None
    bi._batch_invariant_LIB._destroy()
    bi._batch_invariant_MODE = False


@skip_unsupported
@pytest.mark.usefixtures("batch_invariant_mode")
@pytest.mark.parametrize("op", ["mm", "addmm", "bmm"])
def test_compiled_matmul_reaches_batch_invariant_out_overloads(op):
    """Inductor lowers mm/addmm/bmm to `extern_kernels.<op>(..., out=buf)`,
    i.e. the `.out` overload, which eager never dispatches."""
    if (
        op != "bmm"
        and current_platform.is_cuda()
        and not current_platform.is_device_capability_family(80)
    ):
        pytest.skip("mm/addmm are not overridden on SM90+")
    torch.manual_seed(0)
    dtype, k, n, needle = torch.bfloat16, 1024, 768, 37
    w = torch.randn(4, k, n, device=DEVICE_TYPE, dtype=dtype)
    bias = torch.randn(n, device=DEVICE_TYPE, dtype=dtype)
    fn = {
        "mm": lambda x: torch.mm(x[0], w[0]),
        # Bare addmm: a following pointwise op would make Inductor unfuse the bias.
        "addmm": lambda x: torch.addmm(bias, x[0], w[0]),
        "bmm": lambda x: torch.bmm(x, w),
    }[op]
    compiled = torch.compile(fn, fullgraph=True)
    x = torch.randn(4, 256, k, device=DEVICE_TYPE, dtype=dtype)
    row = None
    for m in (64, 256, 128):
        xs = x[:, :m].clone()
        # With dynamic=True, a specialization on M would silently recompile.
        torch._dynamo.mark_dynamic(xs, 1)
        out = compiled(xs)
        assert torch.equal(out, fn(xs)), f"compiled {op} bypassed the BI kernel (M={m})"
        row = out[..., needle, :] if row is None else row
        assert torch.equal(out[..., needle, :], row)


requires_matmul_overrides = pytest.mark.skipif(
    not (
        current_platform.is_rocm() or current_platform.is_device_capability_family(80)
    ),
    reason="Triton matmul overrides are only installed on ROCm and SM8x",
)


@skip_unsupported
@requires_matmul_overrides
@pytest.mark.usefixtures("batch_invariant_mode")
def test_mm_out_dtype_batch_invariance():
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(42)
    a = torch.randn((32, 4096), dtype=torch.bfloat16, device=device)
    w = torch.randn((8192, 4096), dtype=torch.bfloat16, device=device) * 0.02

    def head(x):
        return torch.mm(x, w.t(), out_dtype=torch.float32)

    batch_output = head(a)
    assert batch_output.dtype == torch.float32
    torch.testing.assert_close(head(a[:1])[0], batch_output[0], rtol=0, atol=0)
    assert torch.equal(
        batch_output, matmul_persistent(a, w.t(), out_dtype=torch.float32)
    )
    assert torch.equal(torch.compile(head)(a), batch_output)


@skip_unsupported
@requires_matmul_overrides
@pytest.mark.usefixtures("batch_invariant_mode")
def test_mm_out_dtype_keeps_aten_dtype_checks():
    a = torch.randn((4, 64), dtype=torch.bfloat16, device=DEVICE_TYPE)
    b = torch.randn((64, 32), dtype=torch.bfloat16, device=DEVICE_TYPE)
    with pytest.raises(RuntimeError, match="same as input dtype or fp32"):
        torch.mm(a, b, out_dtype=torch.float16)
    out = torch.empty((4, 32), dtype=torch.bfloat16, device=DEVICE_TYPE)
    with pytest.raises(RuntimeError, match="dtype of the provided out tensor"):
        torch.mm(a, b, out_dtype=torch.float32, out=out)


@skip_unsupported
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "b,k,n",
    [(16, 128, 512), (16, 512, 128), (3, 513, 129), (3, 2048, 1)],
)
def test_bmm_row_is_bitwise_invariant_across_tiles(dtype, b, k, n):
    """The same row must stay identical across M/N tile sizes and positions."""
    torch.manual_seed(4327)
    weights = torch.randn(b, n, k, device=DEVICE_TYPE, dtype=dtype).transpose(1, 2)
    rows = torch.randn(b, 513, k * 2, device=DEVICE_TYPE, dtype=dtype)[..., ::2]
    needle = rows[:, 0].clone()
    expected = bmm_batch_invariant(rows, weights)[:, 0].clone()
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    expected_bits = expected.contiguous().view(bit_dtype)
    for m in (1, 16, 17, 32, 33, 64, 65, 129):
        for position in {0, m // 2, m - 1}:
            storage = torch.empty(b, m, k * 2, device=DEVICE_TYPE, dtype=dtype)
            x = storage[..., ::2]
            x.copy_(rows[:, :m])
            x[:, position] = needle
            out = torch.empty(b, n, m, device=DEVICE_TYPE, dtype=dtype).transpose(1, 2)
            assert bmm_batch_invariant(x, weights, out=out) is out
            assert torch.equal(
                out[:, position].contiguous().view(bit_dtype), expected_bits
            )


@skip_unsupported
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_bmm_graph_replay_preserves_tile_invariance(dtype):
    """Graphs captured across adaptive M/N tiles preserve the same row's bits."""
    if not current_platform.is_cuda():
        pytest.skip("CUDA graph validation requires CUDA")
    torch.manual_seed(4607)
    rows = torch.randn(16, 513, 512, device=DEVICE_TYPE, dtype=dtype)
    weights = torch.randn(16, 512, 128, device=DEVICE_TYPE, dtype=dtype)
    needle = rows[:, 0].clone()
    expected = bmm_batch_invariant(rows, weights)[:, 0].clone()
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    for m in (8, 17, 33, 65, 129):
        x = rows[:, :m].clone()
        x[:, -1] = needle
        out = torch.empty(16, m, 128, device=DEVICE_TYPE, dtype=dtype)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                bmm_batch_invariant(x, weights, out=out)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            bmm_batch_invariant(x, weights, out=out)
        graph.replay()
        assert torch.equal(
            out[:, -1].contiguous().view(bit_dtype),
            expected.contiguous().view(bit_dtype),
        )
        x.mul_(0.5)
        graph.replay()
        actual = out.clone()
        eager = bmm_batch_invariant(x, weights)
        assert torch.equal(actual.contiguous().view(bit_dtype), eager.view(bit_dtype))
