# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test batch-invariant matmul against torch.matmul for various shape combinations.

Tests correctness (matches torch.matmul) and batch invariance (result for one
item doesn't change based on other items in the batch).
"""

import pytest
import torch
from utils import skip_if_not_cuda, skip_unsupported

import vllm.config as vcfg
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
from vllm.model_executor.layers.linear import ReplicatedLinear, RowParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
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


@pytest.mark.usefixtures("dist_init")
def test_matmul_warmup_registry_keys_and_safety(monkeypatch, caplog):
    """Registry covers M buckets, Hopper fallback, fp32 head, bad bias, and errors."""
    ov = {"head_dtype": "float32"}
    m = vcfg.ModelConfig("facebook/opt-125m", skip_tokenizer_init=True, hf_overrides=ov)
    cfg, bf16 = vcfg.VllmConfig(model_config=m), torch.bfloat16
    cfg.scheduler_config.max_num_batched_tokens = 16384
    hopper = _BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["hopper"]
    mp = monkeypatch.setattr
    mp(bi_configs, "_TUNED_MATMUL_CONFIGS_FOR_DEVICE", hopper)
    mp(bi_configs, "_TUNED_MATMUL_ARCH_FAMILY", "hopper")
    mp(bi_configs, "_TUNED_MATMUL_CONFIGS_RESOLVED", True)
    mp(bi.envs, "VLLM_BATCH_INVARIANT", True)
    mp(bi.current_platform, "is_cuda", lambda: True)
    mp(bi.current_platform, "is_rocm", lambda: False)
    mp(bi.current_platform, "is_device_capability_family", lambda fam: False)
    mp(bi, "num_compute_units", lambda _=0: 132)
    mp(torch.accelerator, "current_device_index", lambda: 0)
    reg_sm90 = JitWarmupRegistry(cfg)
    with vcfg.set_current_vllm_config(cfg), reg_sm90.activate(), torch.device("meta"):
        lm = ParallelLMHead(151936, 4096, bias=False, params_dtype=bf16)
        bi.register_batch_invariant_matmul_warmup(lm)
    kern, gm = bi._MATMUL_PERSISTENT_KERNEL, bi_configs._get_matmul_config
    sm90_dts = {a[1] for a, _ in reg_sm90._registrations[kern]}
    assert sm90_dts == {(bf16, bf16, None)}
    mp(bi.current_platform, "is_device_capability_family", lambda fam: fam == 80)
    reg = JitWarmupRegistry(cfg)
    with vcfg.set_current_vllm_config(cfg), reg.activate(), torch.device("meta"):
        assert LogitsProcessor(151936).head_dtype == torch.float32
        row = RowParallelLinear(12288, 4096, bias=True, params_dtype=bf16)
        row.tp_rank = 1
        bad = torch.nn.Linear(512, 1024, bias=False, dtype=bf16)
        bad.bias = torch.nn.Parameter(torch.empty(3, dtype=bf16))
        rep = ReplicatedLinear(4096, 6144, bias=True, params_dtype=bf16)
        sk = ReplicatedLinear(6144, 2048, bias=False, params_dtype=bf16)
        gemma = ReplicatedLinear(8192, 3840, bias=True, params_dtype=bf16)
        for layer in (rep, row, sk, gemma, lm, bad):
            bi.register_batch_invariant_matmul_warmup(layer)
    keys = {k for a, _ in reg._registrations[kern] for k in kern.get_warmup_keys(*a)}
    c1 = ((6144, 4096, bf16, bf16), (4096, 12288, bf16, None), (1024, 512, bf16, None))
    c2 = ((151936, 4096, bf16, None), (151936, 4096, torch.float32, None))
    c3 = ((2048, 6144, bf16, None), (3840, 8192, bf16, bf16))
    sk_has_a = "A_LARGE" in kern._params["split_k"]
    for n, k, out_dt, b_dt in (*c1, *c2, *c3):
        dcfg = bi._default_matmul_config(bf16, n)
        for m in (*range(1, 2050), 8192, 14134, 14135, 14144, 16384):
            split_k, two_pass = bi_configs._get_matmul_split_k(m, n, k, bf16)
            ct = tuple(gm(m, n, k, bf16, dcfg).items())
            vs = (m, n, k, 1, k, 1)
            dims = tuple(1 if v == 1 else 16 if v % 16 == 0 else 2 for v in vs)
            a_l, b_l = bi._is_large_2d(m, k, k, 1), bi._is_large_2d(k, n, 1, k)
            lg = (a_l, b_l, bi._is_large_2d(m, n, n, 1))
            if not two_pass:
                assert ((bf16, out_dt, b_dt), dims, lg, ct, 132, split_k) in keys
            else:
                sk_a = a_l if sk_has_a else False
                assert ("split_k", bf16, dims[:5], sk_a, b_l, split_k, ct) in keys
                rd_d = (dims[0], dims[1], dims[5])
                assert ("reduce", (out_dt, b_dt), rd_d, split_k) in keys
    sk_p = [k for k in keys if not isinstance(k[0], str) and k[-1] == 4]
    assert sk_p and kern.warmup_inputs(sk_p[0])["SEGMENTS"] == 4
    assert all(k[1][0] != 1 and dict(k[3])["BLOCK_SIZE_M"] >= 64 for k in sk_p)
    sk_tp = [k for k in keys if k[0] == "split_k"]
    rd_in = [kern.warmup_inputs(k) for k in keys if k[0] == "reduce"]
    assert list(kern.warmup_inputs(sk_p[0]))[-2:] == ["num_warps", "num_stages"]
    assert list(kern.warmup_inputs(sk_tp[0]))[-2:] == ["num_warps", "num_stages"]
    assert {r["HAS_BIAS"] for r in rd_in} == {False, True}
    assert all(r["BLOCK_SIZE_N"] == 1024 for r in rd_in)
    compiled: list[str] = []

    def _stub(tag: str):
        def _w(**_kw):
            if not compiled:
                compiled.append("fail")
                raise RuntimeError("boom")
            compiled.append(tag)

        return type("K", (), {"__name__": tag, "warmup": staticmethod(_w)})()

    mp(bi.VllmTritonJitKernel, "supports_parallel_compile", property(lambda _: True))
    mp(bi, "compile_triton_warmup", lambda *_: 1 / 0)
    mp(kern, "_kernels", {k: _stub(k) for k in kern._kernels})
    with caplog.at_level("WARNING"):
        reg.warmup()
    assert "Async batch-invariant matmul warmup failed" in caplog.text
    assert "Batch-invariant matmul warmup failed for" in caplog.text
    assert "boom" in caplog.text
    assert len(compiled) == len(keys)


@skip_if_not_cuda
@pytest.mark.usefixtures("dist_init")
def test_warmup_batch_invariant_matmul_zero_live_jits(monkeypatch):
    """Registry warmup eliminates live persistent, split-K, and reduce JITs."""
    from triton import knobs

    monkeypatch.setattr(bi.envs, "VLLM_BATCH_INVARIANT", True)
    cfg, bf16 = vcfg.VllmConfig(), torch.bfloat16
    cfg.scheduler_config.max_num_batched_tokens = 2048
    reg = JitWarmupRegistry(cfg)
    with vcfg.set_current_vllm_config(cfg), reg.activate(), torch.device("cuda"):
        lin = ReplicatedLinear(2048, 4096, bias=True, params_dtype=bf16)
        down = ReplicatedLinear(6144, 2048, bias=False, params_dtype=bf16)
        lm = ParallelLMHead(151936, 2048, bias=False, params_dtype=bf16)
        for mod in (lin, down, lm):
            mod.quant_method.process_weights_after_loading(mod)
    reg.warmup()
    live: list[str] = []
    watched = {
        "matmul_kernel_persistent",
        "matmul_kernel_split_k",
        "_split_k_reduce_kernel",
    }

    def _hook(**kw):
        if (name := getattr(kw.get("fn"), "name", "")) in watched:
            live.append(f"{name}:{kw.get('compile', {}).get('key', '')}")

    monkeypatch.setattr(knobs.runtime, "jit_post_compile_hook", _hook)
    x = torch.randn((2048, 2048), dtype=bf16, device="cuda")
    x_down = torch.randn((128, 6144), dtype=bf16, device="cuda")
    for m in (1, 2, 4, 8, 16, 17, 32, 33, 64, 65, 128, 256, 512, 513, 1024, 1025, 2048):
        bi.linear_batch_invariant(x[:m], lin.weight, lin.bias)
        bi.linear_batch_invariant(x[:m], lm.weight, None)
        if m <= 128:
            bi.linear_batch_invariant(x_down[:m], down.weight, None)
    torch.accelerator.synchronize()
    assert not live, f"Unexpected live matmul JITs: {live}"
