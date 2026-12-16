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


def test_hopper_generic_matmul_config_fallback(monkeypatch):
    """Untuned Hopper bf16 shapes use generic M buckets; tuned shapes win."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda: DeviceCapability(9, 0)
    )
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", False)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", None)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_ARCH_FAMILY", None)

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


def test_hopper_generic_matmul_config_is_bf16_only_and_hopper_only(monkeypatch):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda: DeviceCapability(8, 9)
    )
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", False)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", None)
    monkeypatch.setattr(bi_configs, "_TUNED_MATMUL_ARCH_FAMILY", None)
    default = {"BLOCK_SIZE_M": 128}

    assert (
        bi_configs._get_matmul_config(1, 12345, 6789, torch.bfloat16, default)
        is default
    )
    assert (
        bi_configs._get_matmul_config(1, 12345, 6789, torch.float16, default) is default
    )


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


@skip_unsupported
def test_fp32_no_tf32_truncation():
    """Verify FP32 bmm_batch_invariant and matmul_persistent preserve IEEE FP32."""
    device = torch.device(DEVICE_TYPE)
    pos = torch.arange(0, 32768, device=device, dtype=torch.float32)

    out_bmm = bmm_batch_invariant(
        torch.ones((1, 1, 1), device=device, dtype=torch.float32),
        pos.view(1, 1, -1),
    ).view(-1)
    assert torch.equal(out_bmm, pos)

    out_mm = matmul_persistent(
        torch.ones((1, 1), device=device, dtype=torch.float32),
        pos.view(1, -1),
    ).view(-1)
    assert torch.equal(out_mm, pos)

    torch.manual_seed(0)
    x = torch.randn((64, 4096), device=device, dtype=torch.float32)
    w = torch.randn((4096, 128), device=device, dtype=torch.float32) * (4096**-0.5)
    ref = (x.cpu() @ w.cpu()).to(device)
    torch.testing.assert_close(matmul_persistent(x, w), ref, rtol=1e-4, atol=1e-4)

    xb = torch.randn((4, 64, 4096), device=device, dtype=torch.float32)
    wb = torch.randn((4, 4096, 128), device=device, dtype=torch.float32) * (4096**-0.5)
    ref_b = torch.bmm(xb.cpu(), wb.cpu()).to(device)
    torch.testing.assert_close(bmm_batch_invariant(xb, wb), ref_b, rtol=1e-4, atol=1e-4)


def test_fp32_small_tile_config_selection(monkeypatch):
    """CUDA FP32 narrow-N small-M shapes pick 16x16 with the same BLOCK_SIZE_K."""
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(bi, "_fp32_block_size_n", 32)
    monkeypatch.setattr(bi, "_fp32_num_stages", 2)

    for m, n, expected_group_m in (
        (1, 1, 1),
        (1, 64, 1),
        (16, 128, 1),
        (17, 128, 8),
        (256, 384, 8),
    ):
        assert bi._get_fp32_matmul_config(m, n) == {
            "BLOCK_SIZE_M": 16,
            "BLOCK_SIZE_N": 16,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": expected_group_m,
            "num_stages": 4,
            "num_warps": 2,
        }

    for m, n in ((257, 64), (512, 128), (1, 385), (64, 4096)):
        assert bi._get_fp32_matmul_config(m, n) == {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }

    # SM89 N=1 shared-memory guard still applies on the large-M fallback.
    assert bi._get_fp32_matmul_config(300, 1) == {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "num_stages": 2,
        "num_warps": 8,
    }

    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)
    assert bi._get_fp32_matmul_config(1, 64)["BLOCK_SIZE_M"] == 128


@skip_unsupported
@pytest.mark.parametrize(
    "k,n",
    [(2560, 64), (5120, 128), (4096, 352), (513, 17), (2048, 1)],
)
@pytest.mark.parametrize("transpose_b", [False, True], ids=["contiguous", "transposed"])
@pytest.mark.parametrize("use_bias", [False, True], ids=["no_bias", "bias"])
def test_fp32_matmul_bitwise_invariance_across_small_tile_boundary(
    k, n, transpose_b, use_bias
):
    """FP32 rows stay bitwise identical across 16x16 (M<=256) and 128x128 (M>256)."""
    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(1000 + k + n)
    rows = torch.randn((300, k), device=device, dtype=torch.float32)
    b = (
        torch.randn((n, k), device=device, dtype=torch.float32).t()
        if transpose_b
        else torch.randn((k, n), device=device, dtype=torch.float32)
    )
    bias = torch.randn((n,), device=device, dtype=torch.float32) if use_bias else None
    needle = rows[0].clone()
    ref_bits = matmul_persistent(rows, b, bias=bias)[0].contiguous().view(torch.int32)

    for m in (1, 16, 17, 256, 257, 300):
        for position in sorted({0, m // 2, m - 1}):
            x = rows[:m].clone()
            x[position] = needle
            out_bits = (
                matmul_persistent(x, b, bias=bias)[position]
                .contiguous()
                .view(torch.int32)
            )
            assert torch.equal(out_bits, ref_bits)


@skip_unsupported
def test_fp32_matmul_compiled_and_cudagraph_preserve_small_tile_invariance():
    """torch.compile emits the custom op (no frozen M) and graphs match eager."""
    if not current_platform.is_cuda():
        pytest.skip("CUDA custom op and graph validation requires CUDA")

    device = torch.device(DEVICE_TYPE)
    torch.manual_seed(4607)
    rows = torch.randn((300, 2560), device=device, dtype=torch.float32)
    w = torch.randn((64, 2560), device=device, dtype=torch.float32)
    needle = rows[0].clone()
    ref_bits = bi.linear_batch_invariant(rows, w)[0].contiguous().view(torch.int32)

    def router(x):
        return bi.linear_batch_invariant(x, w)

    seen_targets = []

    def capture_backend(gm, example_inputs):
        seen_targets.extend(
            node.target for node in gm.graph.nodes if node.op == "call_function"
        )
        return gm.forward

    compiled = torch.compile(router, fullgraph=True, backend=capture_backend)
    x_big = rows.clone()
    torch._dynamo.mark_dynamic(x_big, 0)
    out_big = compiled(x_big)
    fp32_op = torch.ops.vllm.batch_invariant_fp32_matmul
    assert any(t in (fp32_op, fp32_op.default) for t in seen_targets)
    assert torch.equal(out_big[0].contiguous().view(torch.int32), ref_bits)

    out_small = compiled(rows[:1].clone())
    assert torch.equal(out_small[0].contiguous().view(torch.int32), ref_bits)

    b = w.t()
    for m in (1, 256, 300):
        x = rows[:m].clone()
        x[-1] = needle
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                out = matmul_persistent(x, b)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = matmul_persistent(x, b)
        graph.replay()
        assert torch.equal(out[-1].contiguous().view(torch.int32), ref_bits)
        x.mul_(0.5)
        graph.replay()
        eager = matmul_persistent(x, b)
        assert torch.equal(
            out.contiguous().view(torch.int32), eager.contiguous().view(torch.int32)
        )
