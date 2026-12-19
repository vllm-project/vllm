# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for torch.ops.vllm.quack_gemm_swiglu: numerics against an
FP32 reference at every M bucket (including odd sizes), CUDA-graph capture,
and no runtime autotuning or recompilation for a new M."""

import pytest
import torch

from vllm.model_executor.layers.quack_swiglu import quack_swiglu_available
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not quack_swiglu_available(), reason="needs SM90/SM100/SM103 and quack-kernels"
)

SHAPES = [(1024, 3072), (4096, 12288)]  # (hidden, intermediate)
MS = [1, 7, 16, 33, 128, 129, 256, 257, 384, 385, 777, 2048]


def _ref_fp32(x, w):
    inter = w.shape[0] // 2
    h = x.float() @ w.float().t()
    return torch.nn.functional.silu(h[:, :inter]) * h[:, inter:]


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("hidden,inter", SHAPES)
@pytest.mark.parametrize("M", MS)
def test_numerics_vs_fp32(hidden, inter, M):
    torch.manual_seed(0)
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = _ref_fp32(x, w)
    # The unfused BF16 path (GEMM rounded to BF16, then SiLU-and-mul).
    unfused = torch.empty_like(out)
    torch.ops._C.silu_and_mul(unfused, torch.nn.functional.linear(x, w))
    assert out.shape == (M, inter) and out.dtype == x.dtype
    # Never worse than the unfused path by more than a small margin.
    assert _rel(out, ref) <= 1.1 * _rel(unfused, ref) + 1e-4


# Qwen3-32B gate_up shape: launches the SM90 per-shape table at every bucket
# boundary (and the SM100 buckets elsewhere).
@pytest.mark.parametrize("M", [128, 129, 256, 257, 384, 385, 2048])
def test_numerics_qwen3_32b_shape(M):
    test_numerics_vs_fp32(5120, 25600, M)


# TP2 shards of Qwen3-8B / Qwen3-32B gate_up: every row boundary of their
# SM90 tables.
@pytest.mark.parametrize(
    "hidden,inter,M",
    [(4096, 6144, M) for M in (128, 129, 512, 513)]
    + [(5120, 12800, M) for M in (384, 385, 1024, 1025)],
)
def test_numerics_tp2_shard_shapes(hidden, inter, M):
    test_numerics_vs_fp32(hidden, inter, M)


@pytest.mark.parametrize(
    "hidden,inter,M",
    [(1024, 3072, M) for M in (16, 64, 300)]
    # One M per row of the SM90 per-shape tables (Qwen3-8B, Qwen3-32B gate_up).
    + [(4096, 12288, M) for M in (128, 256, 384, 385)]
    + [(5120, 25600, M) for M in (128, 256, 384, 385)]
    # The TP2 shards of the same models.
    + [(4096, 6144, M) for M in (128, 512, 513)]
    + [(5120, 12800, M) for M in (384, 1024, 1025)],
)
def test_cuda_graph_capture(hidden, inter, M):
    x = torch.randn(M, hidden, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * inter, hidden, device="cuda", dtype=torch.bfloat16) * 0.02
    eager = torch.ops.vllm.quack_gemm_swiglu(x, w)  # compiles outside capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    g.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)


def test_new_m_does_not_tune_or_recompile(monkeypatch):
    import cutlass.cute as cute

    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    # One M per bucket of either table (SM100: <=128, <=256, <=384, more;
    # SM90 generic: <=256, <=384, <=1024, more), so every call below uses an
    # already compiled config.
    for m in (64, 200, 300, 1000, 2000):
        torch.ops.vllm.quack_gemm_swiglu(
            torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16), w
        )
    torch.accelerator.synchronize()

    compiles = []
    real_compile = cute.compile

    def counting_compile(*args, **kwargs):
        compiles.append(1)
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(cute, "compile", counting_compile)
    # Turn QuACK's disk cache off: a new key loaded from a .o on disk would
    # not go through cute.compile and would hide a recompile.
    import quack.cache

    monkeypatch.setattr(quack.cache, "CACHE_ENABLED", False)
    for m in (65, 201, 333, 1501, 4097):  # new row counts, same buckets
        x = torch.randn(m, 1024, device="cuda", dtype=torch.bfloat16)
        torch.ops.vllm.quack_gemm_swiglu(x, w)
    torch.accelerator.synchronize()
    assert not compiles, f"{len(compiles)} QuACK compile(s) for a new row count"


@pytest.mark.skipif(
    current_platform.is_device_capability(90),
    reason="SM90 buckets differ; see test_sm90_per_shape_table_and_fallback",
)
def test_bucket_config_object_is_stable():
    # QuACK caches launches for a pinned config by id(config).
    from vllm.model_executor.layers.quack_swiglu import _bucket_config

    assert _bucket_config(200) is _bucket_config(250)
    assert _bucket_config(1000) is _bucket_config(5000)
    assert _bucket_config(16) is not _bucket_config(1000)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_fp16_and_bf16(dtype):
    torch.manual_seed(0)
    x = torch.randn(300, 1024, device="cuda", dtype=dtype)
    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=dtype) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    assert out.dtype == dtype
    assert _rel(out, _ref_fp32(x, w)) < 1e-2


@pytest.mark.parametrize("case", ["misaligned", "non_contiguous", "k_not_16"])
def test_unsupported_shapes_fall_back(case):
    torch.manual_seed(0)
    K = 1000 if case == "k_not_16" else 1024
    w = torch.randn(2 * 3072, K, device="cuda", dtype=torch.bfloat16) * 0.02
    if case == "misaligned":
        x = torch.randn(64 * K + 1, device="cuda", dtype=torch.bfloat16)[1:]
        x = x.view(64, K)
    elif case == "non_contiguous":
        x = torch.randn(K, 64, device="cuda", dtype=torch.bfloat16).t()
    else:
        x = torch.randn(64, K, device="cuda", dtype=torch.bfloat16)
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = torch.empty_like(out)
    torch.ops._C.silu_and_mul(ref, torch.nn.functional.linear(x, w))
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


def test_falls_back_when_quack_is_unavailable(monkeypatch):
    # A graph from the compile cache can call the op after QuACK is removed.
    import sys

    import vllm.model_executor.layers.quack_swiglu as mod

    monkeypatch.setattr(mod, "quack_swiglu_available", lambda: False)
    monkeypatch.setitem(sys.modules, "quack.gemm_interface", None)
    torch.manual_seed(0)
    x = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2 * 3072, 1024, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    ref = torch.empty_like(out)
    torch.ops._C.silu_and_mul(ref, torch.nn.functional.linear(x, w))
    torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="SM90 tables only"
)
def test_sm90_per_shape_table_and_fallback():
    from vllm.model_executor.layers.quack_swiglu import (
        _SM90_TABLES,
        _bucket_config,
        default_min_tokens,
    )

    assert default_min_tokens() == 128 and default_min_tokens(2) == 512
    # Every per-shape table (TP1 and TP2 shards) ends with a catch-all row.
    for key, rows in _SM90_TABLES.items():
        assert rows[-1][0] == 1 << 31, key
        assert [r[0] for r in rows] == sorted(r[0] for r in rows), key
    assert {(12288, 4096), (25600, 5120)} <= set(_SM90_TABLES)
    known = torch.empty(24576, 4096, device="cuda", dtype=torch.bfloat16)
    unknown = torch.empty(6144, 1024, device="cuda", dtype=torch.bfloat16)
    for M in (128, 129, 256, 300, 385, 4096):
        for w in (known, unknown):
            rows = _SM90_TABLES.get(tuple(w.shape), _SM90_TABLES[None])
            row = next(r for r in rows if r[0] >= M)
            cfg = _bucket_config(M, w)
            assert (cfg.tile_m, cfg.tile_n, cfg.cluster_m, cfg.cluster_n) == row[1:5]
            assert cfg.pingpong == row[5] and cfg.device_capacity == 9
    # QuACK caches launches for a pinned config by id(config): one object per row.
    assert _bucket_config(129, known) is _bucket_config(256, known)
    assert _bucket_config(1000, known) is _bucket_config(5000, known)
    assert _bucket_config(100, known) is not _bucket_config(1000, known)
    assert _bucket_config(200, unknown) is _bucket_config(250, unknown)
    assert _bucket_config(200) is _bucket_config(250, unknown)


@pytest.mark.skipif(
    not current_platform.is_device_capability(100), reason="SM100 tables only"
)
def test_sm100_per_shape_table_and_fallback():
    from vllm.model_executor.layers.quack_swiglu import (
        _SM100_TABLES,
        _bucket,
        _bucket_config,
    )

    for key, rows in _SM100_TABLES.items():
        assert rows[-1][0] == 1 << 31, key
        assert [r[0] for r in rows] == sorted(r[0] for r in rows), key
        assert len(rows) <= 8, key
    known = torch.empty(28672, 4096, device="cuda", dtype=torch.bfloat16)
    unknown = torch.empty(6144, 1024, device="cuda", dtype=torch.bfloat16)
    rows = _SM100_TABLES[(28672, 4096)]
    for M in (16, 128, 129, 300, 1025, 4096):
        row = next(r for r in rows if r[0] >= M)
        cfg = _bucket_config(M, known)
        assert (cfg.tile_m, cfg.tile_n, cfg.cluster_m, cfg.cluster_n) == row[1:5]
        assert cfg.is_dynamic_persistent == row[5]
        tile_m, tile_n, dynamic = _bucket(M)
        cfg = _bucket_config(M, unknown)
        assert (cfg.tile_m, cfg.tile_n, cfg.is_dynamic_persistent) == (
            tile_m,
            tile_n,
            dynamic,
        )
    # QuACK caches launches for a pinned config by id(config): one object per row.
    assert _bucket_config(129, known) is _bucket_config(256, known)
    assert _bucket_config(16, known) is not _bucket_config(4096, known)


@pytest.mark.skipif(
    not current_platform.is_device_capability(100), reason="SM100 tables only"
)
@pytest.mark.parametrize("M", [16, 200, 300, 450, 600, 3000])
def test_sm100_table_numerics(M):
    # Every distinct row config of one per-shape table, against FP32.
    torch.manual_seed(0)
    x = torch.randn(M, 4096, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(28672, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
    out = torch.ops.vllm.quack_gemm_swiglu(x, w)
    assert _rel(out, _ref_fp32(x, w)) < 1e-2
