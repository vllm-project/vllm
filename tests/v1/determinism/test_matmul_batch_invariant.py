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
import vllm.model_executor.determinism.batch_invariant_configs as bi_configs
from vllm.model_executor.determinism.batch_invariant import (
    bmm_batch_invariant,
    enable_batch_invariant_mode,
    matmul_batch_invariant,
    matmul_persistent,
)
from vllm.model_executor.determinism.batch_invariant_configs import (
    _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS,
    _get_tuned_matmul_arch_family,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability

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
@pytest.mark.parametrize("m", [8, 32, 64, 65, 256, 2048])
@pytest.mark.parametrize("transpose_b", [False, True], ids=["contiguous", "transposed"])
@pytest.mark.parametrize("n,k", [(2048, 2048), (3840, 4096), (8192, 3840)])
def test_matmul_batch_invariance_across_tuned_m_buckets(m, transpose_b, n, k):
    # Tuned M buckets must preserve each row's K-reduction order.
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    arch_family = _get_tuned_matmul_arch_family(capability)
    if (
        capability != DeviceCapability(8, 0)
        and arch_family not in _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS
    ):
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


@pytest.fixture
def mock_cuda_capability(monkeypatch):
    """Simulate CUDA capabilities and restore the per-device cache after the test."""
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", False)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", None)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_ARCH_FAMILY", None)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)

    def set_capability(major, minor):
        monkeypatch.setattr(
            current_platform,
            "get_device_capability",
            lambda: DeviceCapability(major, minor),
        )

    return set_capability


def test_hopper_generic_matmul_config_fallback(mock_cuda_capability):
    """Untuned Hopper bf16 shapes use generic M buckets; tuned shapes win."""
    mock_cuda_capability(9, 0)

    default = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 3,
    }
    expected_by_m = {
        1: (16, 64, 5),
        5: (16, 32, 5),
        32: (32, 32, 5),
        100: (64, 128, 4),
        600: (128, 128, 3),
        16384: (128, 128, 3),
    }
    for m, (block_m, block_n, stages) in expected_by_m.items():
        result = bi_configs._get_matmul_config(m, 12345, 6789, torch.bfloat16, default)
        assert result == {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": stages,
        }

    tuned = bi_configs._get_matmul_config(1, 12288, 2048, torch.bfloat16, default)
    assert (
        tuned["BLOCK_SIZE_K"]
        == _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["hopper"][(12288, 2048)].block_k
    )


def test_hopper_generic_matmul_config_is_bf16_only_and_hopper_only(
    mock_cuda_capability,
):
    mock_cuda_capability(8, 9)
    default = {"BLOCK_SIZE_M": 128}

    assert (
        bi_configs._get_matmul_config(1, 12345, 6789, torch.bfloat16, default)
        is default
    )
    assert (
        bi_configs._get_matmul_config(1, 12345, 6789, torch.float16, default) is default
    )


def test_sm80_generic_matmul_config_fallback(mock_cuda_capability):
    mock_cuda_capability(8, 0)
    default = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 3,
    }
    for m, block_m in ((1, 16), (16, 16), (17, 32), (32, 32), (33, 64), (64, 64)):
        assert bi_configs._get_matmul_config(
            m, 12345, 6789, torch.bfloat16, default
        ) == {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_warps": 4,
            "num_stages": 5,
        }

    for m in (65, 128, 2048):
        assert (
            bi_configs._get_matmul_config(m, 12345, 6789, torch.bfloat16, default)
            is default
        )


@pytest.mark.parametrize(
    "minor,dtype",
    [(0, torch.float16), (0, torch.float32), (6, torch.bfloat16), (7, torch.bfloat16)],
)
def test_sm80_generic_matmul_config_is_sm80_bf16_only(
    mock_cuda_capability, minor, dtype
):
    mock_cuda_capability(8, minor)
    default = {"BLOCK_SIZE_M": 128}
    assert bi_configs._get_matmul_config(1, 12345, 6789, dtype, default) is default


def test_sm80_shape_specific_matmul_config_takes_precedence(
    mock_cuda_capability, monkeypatch
):
    mock_cuda_capability(8, 0)
    tuned = bi_configs._MatmulShapeConfig(
        block_k=128, m_buckets=((64, bi_configs._MatmulMConfig(32, 128, 8, 3)),)
    )
    monkeypatch.setitem(
        _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS, "ampere", {(4096, 2048): tuned}
    )
    default = {"BLOCK_SIZE_M": 128}
    for m in (64, 65):
        assert bi_configs._get_matmul_config(
            m, 4096, 2048, torch.bfloat16, default
        ) == {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_warps": 8,
            "num_stages": 3,
        }


_QWEN35_AMPERE_SHAPES = {
    (18432, 2560): (16, 256, 4, 5),
    (12288, 2560): (16, 128, 4, 5),
    (10240, 2560): (16, 128, 4, 5),
    (248320, 2560): (16, 128, 4, 5),
    (2560, 4096): (16, 64, 4, 5),
    (2560, 9216): (16, 64, 4, 5),
}


def test_sm80_qwen35_ampere_matmul_configs(mock_cuda_capability):
    """Qwen3.5-4B BF16 shapes use tuned small-M tiles and the stock large-M tile."""
    mock_cuda_capability(8, 0)
    stock = {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 3,
    }
    generic_m17 = {
        "BLOCK_SIZE_M": 32,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 5,
    }
    generic_m64 = {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 4,
        "num_stages": 5,
    }
    for (n, k), (block_m, block_n, warps, stages) in _QWEN35_AMPERE_SHAPES.items():
        assert bi_configs._get_matmul_config(8, n, k, torch.bfloat16, stock) == {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_warps": warps,
            "num_stages": stages,
        }
        assert (
            bi_configs._get_matmul_config(17, n, k, torch.bfloat16, stock)
            == generic_m17
        )
        assert (
            bi_configs._get_matmul_config(64, n, k, torch.bfloat16, stock)
            == generic_m64
        )
        assert bi_configs._get_matmul_config(65, n, k, torch.bfloat16, stock) == stock
    # (2560, 4096) has a dedicated M<=4 bucket.
    assert bi_configs._get_matmul_config(2, 2560, 4096, torch.bfloat16, stock) == {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_warps": 8,
        "num_stages": 5,
    }
    # Fixed split_k across M; two-pass up to m_split=256.
    for n, k in ((2560, 4096), (2560, 9216)):
        assert bi_configs._get_matmul_split_k(256, n, k, torch.bfloat16) == (2, True)
        assert bi_configs._get_matmul_split_k(257, n, k, torch.bfloat16) == (2, False)
    assert bi_configs._get_matmul_split_k(8, 18432, 2560, torch.bfloat16) == (
        1,
        False,
    )


@skip_unsupported
@pytest.mark.parametrize("m", [1, 16, 17, 64, 65, 256, 257])
@pytest.mark.parametrize("transpose_b", [False, True], ids=["contiguous", "transposed"])
@pytest.mark.parametrize("n,k", [(10240, 2560), (2560, 4096), (2560, 9216)])
def test_sm80_qwen35_matmul_batch_invariance(m, transpose_b, n, k):
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    if capability != DeviceCapability(8, 0):
        pytest.skip("Qwen3.5-4B SM80 table only applies to SM80")
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(42)
    a = torch.rand((m, k), dtype=torch.bfloat16, device=device)
    if transpose_b:
        b = torch.rand((n, k), dtype=torch.bfloat16, device=device).t()
    else:
        b = torch.rand((k, n), dtype=torch.bfloat16, device=device)
    single = matmul_batch_invariant(a[:1], b)
    batch = matmul_batch_invariant(a, b)
    assert torch.equal(single[0], batch[0])
    rolled = matmul_batch_invariant(a.roll(m - 1, dims=0).contiguous(), b)
    assert torch.equal(single[0], rolled[m - 1])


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
    for m in (64, 65, 256, 128):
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


_SPLIT_K_SHAPES = [
    pytest.param(family, n, k, id=f"{family}-{n}x{k}")
    for family, table in _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS.items()
    for (n, k), config in table.items()
    if config.split_k > 1
]


@skip_unsupported
@pytest.mark.parametrize("family,n,k", _SPLIT_K_SHAPES)
def test_tuned_split_k_shapes_batch_invariance(monkeypatch, family, n, k):
    # M <= m_split takes the two-pass kernels, larger M the segmented persistent one.
    capability = (
        current_platform.get_device_capability() if current_platform.is_cuda() else None
    )
    if _get_tuned_matmul_arch_family(capability) != family:
        pytest.skip(f"{family} table entry")
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", False)
    torch.manual_seed(0)
    x = torch.randn(8192, k, dtype=torch.bfloat16, device=DEVICE_TYPE)
    w = torch.randn(n, k, dtype=torch.bfloat16, device=DEVICE_TYPE) * 0.02
    bias = torch.randn(n, dtype=torch.bfloat16, device=DEVICE_TYPE)
    ms = (1, 2, 3, 7, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 2048)
    for b in (None, bias):
        full = bi.linear_batch_invariant(x, w, b)
        ref = x.float() @ w.float().t() + (0 if b is None else b.float())
        torch.testing.assert_close(full.float(), ref, rtol=2e-2, atol=2e-2)
        for m in ms:
            assert torch.equal(bi.linear_batch_invariant(x[:m], w, b), full[:m]), m
        for pos in (0, 64, 299):
            xs = x[:300].clone()
            xs[pos] = x[5]
            assert torch.equal(bi.linear_batch_invariant(xs, w, b)[pos], full[5])
    if current_platform.is_cuda():
        xs, graph = x[:16].clone(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = bi.linear_batch_invariant(xs, w, bias)
        for rows in (slice(0, 16), slice(16, 32)):
            xs.copy_(x[rows])
            graph.replay()
            assert torch.equal(out, full[rows])
    # Split-K must change the bits, or the checks above could not fail.
    table = bi_configs._TUNED_MATMUL_CONFIGS_FOR_DEVICE
    assert table is not None
    monkeypatch.setitem(table, (n, k), table[(n, k)]._replace(split_k=1))
    assert not torch.equal(bi.linear_batch_invariant(x[:16], w, bias), full[:16])
