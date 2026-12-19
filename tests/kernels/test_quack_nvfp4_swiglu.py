# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract tests for torch.ops.vllm.quack_nvfp4_gemm_swiglu: the QuACK
replacement of NVFP4 gate_up GEMM + silu_and_mul_nvfp4_quant. Checks the error
vs an FP32 reference against the unfused vLLM path, code agreement with it,
that down_proj can consume the output, CUDA-graph capture, and no runtime
tuning or recompilation for a new M."""

import gc

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quack_swiglu import quack_nvfp4_swiglu_available

pytestmark = pytest.mark.skipif(
    not quack_nvfp4_swiglu_available(),
    reason="needs SM100/SM103, quack-kernels and FlashInfer",
)

FP4_MAX, E4M3_MAX = 6.0, 448.0
_LUT = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _gscale(t: torch.Tensor) -> torch.Tensor:
    return (FP4_MAX * E4M3_MAX / t.float().abs().max()).reshape(1)


def _dequant(
    q: torch.Tensor, sf: torch.Tensor, rows: int, cols: int, gs
) -> torch.Tensor:
    """Packed FP4 values + vLLM-swizzled E4M3 scales -> fp32 (rows, cols)."""
    lut = torch.tensor(_LUT + [-v for v in _LUT], device=q.device)
    q = q.view(torch.uint8)
    v = torch.stack([lut[(q & 0xF).long()], lut[(q >> 4).long()]], -1).reshape(
        rows, cols
    )
    rm, rk = (rows + 127) // 128, (cols // 16 + 3) // 4
    s = sf.view(torch.uint8).reshape(-1)[: rm * rk * 512].reshape(rm, rk, 32, 4, 4)
    s = s.permute(0, 3, 2, 1, 4).reshape(rm * 128, rk * 4)[:rows, : cols // 16]
    s = s.view(torch.float8_e4m3fn).float()
    return v * s.repeat_interleave(16, -1) / gs


def _setup(M, K, inter, seed=0, register=True):
    torch.manual_seed(seed)
    w = torch.randn(2 * inter, K, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    gw, gx = _gscale(w), _gscale(x)
    wq, wsf = ops.scaled_fp4_quant(w, gw, is_sf_swizzled_layout=True)
    xq, xsf = ops.scaled_fp4_quant(x, gx, is_sf_swizzled_layout=True)
    alpha = (1.0 / (gx * gw)).float()
    pre = _dequant(xq, xsf, M, K, gx) @ _dequant(wq, wsf, 2 * inter, K, gw).t()
    ref = torch.nn.functional.silu(pre[:, :inter]) * pre[:, inter:]
    wsf = wsf.view(torch.float8_e4m3fn)
    if register:
        # What the post-load hook does for a gate_up layer.
        from vllm.model_executor.layers.quack_swiglu import _build_nvfp4_weight

        _build_nvfp4_weight(wq, wsf)
    return xq, xsf, wq, wsf, alpha, ref, _gscale(ref)


@pytest.fixture(autouse=True)
def _clear_registry():
    yield
    from vllm.model_executor.layers import quack_swiglu

    quack_swiglu._NVFP4_WEIGHTS.clear()


class _Layer(torch.nn.Module):
    prefix = "model.layers.0.mlp.gate_up_proj"

    def __init__(self, w, wsf, inter):
        super().__init__()
        self.weight, self.weight_scale = w, wsf
        self.output_partition_sizes = [inter, inter]


class _Mlp(torch.nn.Module):
    """gate_up + a down projection that consumes one half of it."""

    def __init__(self, w, wsf, inter):
        super().__init__()
        self.gate_up_proj = _Layer(w, wsf, inter)
        self.down_proj = torch.nn.Module()
        self.down_proj.prefix = "model.layers.0.mlp.down_proj"
        self.down_proj.weight, self.down_proj.weight_scale = w, wsf
        self.down_proj.input_size_per_partition = inter


def _as_cute_dsl(monkeypatch, *layers):
    """Kernel discovery is covered by the real-model reload test."""
    from vllm.model_executor.layers import quack_swiglu

    monkeypatch.setattr(
        quack_swiglu,
        "_cute_dsl_nvfp4_kernel",
        lambda m: m if any(m is x for x in layers) else None,
    )


def _quack(M, inter, xq, xsf, wq, wsf, alpha, gs, min_tokens=0):
    q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
    torch.ops.vllm.quack_nvfp4_gemm_swiglu(
        q, sf, xq, xsf, wq, wsf, alpha, gs, min_tokens
    )
    return q, sf


def _fused(M, inter, xq, xsf, wq, wsf, alpha, gs):
    """The op at min_tokens=0; fails if it runs the original two ops."""
    from vllm.model_executor.layers import quack_swiglu

    def no_fallback(*args, **kwargs):
        raise AssertionError("quack_nvfp4_gemm_swiglu ran the original two ops")

    fallback, quack_swiglu._nvfp4_two_ops = quack_swiglu._nvfp4_two_ops, no_fallback
    try:
        return _quack(M, inter, xq, xsf, wq, wsf, alpha, gs)
    finally:
        quack_swiglu._nvfp4_two_ops = fallback


def _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs):
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    y = flashinfer_scaled_fp4_mm(
        xq, wq, xsf, wsf, alpha, torch.bfloat16, backend="cute-dsl"
    )
    q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
    torch.ops._C.silu_and_mul_nvfp4_quant(q, sf, y, gs)
    return q, sf


def _rel(a, b):
    return ((a - b).norm() / b.norm()).item()


@pytest.mark.parametrize("K,inter", [(1024, 3072), (5120, 25600)])
@pytest.mark.parametrize("M", [128, 129, 300, 512, 777, 2048])
def test_numerics_vs_fp32_and_unfused(K, inter, M):
    xq, xsf, wq, wsf, alpha, ref, gs = _setup(M, K, inter)
    q, sf = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    err = _rel(_dequant(q, sf, M, inter, gs), ref)
    err_unfused = _rel(_dequant(qu, sfu, M, inter, gs), ref)
    # The concat path quantizes the FP32 accumulator instead of a BF16-rounded
    # GEMM output; the interleaved-copy path is byte-identical (test below).
    assert err <= 1.02 * err_unfused + 1e-4
    assert (q.view(torch.uint8) == qu.view(torch.uint8)).float().mean() > 0.95


def test_down_proj_consumes_output():
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    M, K, inter = 300, 1024, 3072
    xq, xsf, wq, wsf, alpha, ref, gs = _setup(M, K, inter)
    q, sf = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    wd = torch.randn(K, inter, device="cuda", dtype=torch.bfloat16) * 0.02
    gd = _gscale(wd)
    wdq, wdsf = ops.scaled_fp4_quant(wd, gd, is_sf_swizzled_layout=True)
    y = flashinfer_scaled_fp4_mm(
        q,
        wdq,
        sf.view(torch.float8_e4m3fn),
        wdsf.view(torch.float8_e4m3fn),
        (1.0 / (gs * gd)).float(),
        torch.bfloat16,
        backend="cute-dsl",
    )
    y_ref = _dequant(q, sf, M, inter, gs) @ _dequant(wdq, wdsf, K, inter, gd).t()
    assert _rel(y.float(), y_ref) < 1e-2


@pytest.mark.parametrize("M", [128, 512])
def test_cuda_graph_capture(M):
    K, inter = 1024, 3072
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter)
    q0, sf0 = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)  # compiles + caches
    q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.vllm.quack_nvfp4_gemm_swiglu(q, sf, xq, xsf, wq, wsf, alpha, gs)
    g.replay()
    torch.accelerator.synchronize()
    assert torch.equal(q, q0) and torch.equal(sf, sf0)


def test_new_m_does_not_tune_or_recompile(monkeypatch):
    import cutlass.cute as cute

    K, inter = 1024, 3072
    for M in (128, 600):  # one per config: compiles at most 2 kernels
        xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter)
        _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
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
    for M in (129, 333, 1501, 4097):  # new row counts, same configs
        xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter)
        _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    torch.accelerator.synchronize()
    assert not compiles, f"{len(compiles)} QuACK compile(s) for a new row count"


def test_config_object_is_stable_per_bucket():
    # QuACK caches launches for a pinned config by id(config).
    from vllm.model_executor.layers.quack_swiglu import _nvfp4_config

    assert _nvfp4_config(1) is _nvfp4_config(511)
    assert _nvfp4_config(512) is _nvfp4_config(8192)
    assert _nvfp4_config(1) is not _nvfp4_config(512)


def test_operands_built_only_by_the_post_load_hook(monkeypatch):
    """refresh_nvfp4_gate_up_weights (called from finalize_model_weights)
    builds the operand when the fusion is enabled, so its memory exists before
    the KV-cache budget is set; otherwise, or in batch-invariant mode, nothing
    is built and the op runs the original two ops."""
    from vllm.config import (
        CompilationConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers import quack_swiglu

    M, K, inter = 128, 1024, 3072
    xq, xsf, wq, wsf, alpha, ref, gs = _setup(M, K, inter, seed=7, register=False)
    model = _Mlp(wq, wsf, inter)
    _as_cute_dsl(monkeypatch, model.gate_up_proj, model.down_proj)
    monkeypatch.setattr(quack_swiglu, "_model_activation", lambda: "silu")
    key = (wq.data_ptr(), wsf.data_ptr())
    off = VllmConfig(compilation_config=CompilationConfig())
    with set_current_vllm_config(off):
        quack_swiglu.refresh_nvfp4_gate_up_weights(model)
    assert key not in quack_swiglu._NVFP4_WEIGHTS
    q, sf = _quack(M, inter, xq, xsf, wq, wsf, alpha, gs)
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert torch.equal(q, qu) and torch.equal(sf, sfu)
    on = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True)
        )
    )
    monkeypatch.setattr(quack_swiglu.envs, "VLLM_BATCH_INVARIANT", True)
    with set_current_vllm_config(on):
        quack_swiglu.refresh_nvfp4_gate_up_weights(model)
    assert key not in quack_swiglu._NVFP4_WEIGHTS
    monkeypatch.setattr(quack_swiglu.envs, "VLLM_BATCH_INVARIANT", False)
    with set_current_vllm_config(on):
        quack_swiglu.refresh_nvfp4_gate_up_weights(model)
    assert key in quack_swiglu._NVFP4_WEIGHTS
    q, sf = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert _rel(_dequant(q, sf, M, inter, gs), ref) < 0.15


def test_ineligible_layers_get_no_operand():
    """Other layer names, unequal halves and UVA-offloaded weights (CUDA views
    of CPU memory) are not registered."""
    from vllm.model_executor.layers import quack_swiglu

    _, _, wq, wsf, _, _, _ = _setup(128, 1024, 3072, seed=4, register=False)
    for prefix, sizes, uva in [
        ("model.layers.0.mlp.down_proj", [3072, 3072], False),
        ("model.layers.0.mlp.gate_up_proj", [2048, 4096], False),
        ("model.layers.0.mlp.gate_up_proj", [3072, 3072], True),
    ]:
        layer = _Layer(wq, wsf, 3072)
        layer.prefix, layer.output_partition_sizes = prefix, sizes
        wq._vllm_is_uva_offloaded = uva
        quack_swiglu.prepare_nvfp4_gate_up(layer)
        assert not quack_swiglu._NVFP4_WEIGHTS, prefix
    del wq._vllm_is_uva_offloaded


def test_unregistered_weight_runs_original_ops(monkeypatch):
    """A weight the load hook did not register (offloaded or temporary
    tensors, or a cached graph loaded where QuACK is missing) runs the
    original two ops above the threshold too, without importing QuACK."""
    import sys

    M, K, inter = 300, 1024, 3072
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter, register=False)
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    mods = {m for m in sys.modules if m.startswith("quack.")} | {"quack"}
    for mod in mods:
        monkeypatch.setitem(sys.modules, mod, None)
    q, sf = _quack(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert torch.equal(q, qu) and torch.equal(sf, sfu)


@pytest.mark.parametrize("M", [1, 8, 127])
def test_below_threshold_is_bit_identical(M):
    """Below min_tokens the op runs the original GEMM + silu_and_mul_nvfp4_quant."""
    K, inter = 1024, 3072
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter)
    q, sf = _quack(M, inter, xq, xsf, wq, wsf, alpha, gs, min_tokens=128)
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert torch.equal(q, qu) and torch.equal(sf, sfu)


@pytest.mark.parametrize("inter,width", [(48, 64), (64, 128)])
def test_padded_or_unaligned_output_falls_back(inter, width):
    """The replaced quantizer accepts a zero-padded output wider than the
    intermediate size; the fused kernel needs the exact width (a multiple of
    32). Other shapes run the original two ops, bit-identically."""
    M, K = 128, 1024
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter)
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    q, sf = ops.create_fp4_output_tensors(M, width, xq.device, True)
    torch.ops.vllm.quack_nvfp4_gemm_swiglu(q, sf, xq, xsf, wq, wsf, alpha, gs, 0)
    y = flashinfer_scaled_fp4_mm(
        xq, wq, xsf, wsf, alpha, torch.bfloat16, backend="cute-dsl"
    )
    qu, sfu = ops.create_fp4_output_tensors(M, width, xq.device, True)
    torch.ops._C.silu_and_mul_nvfp4_quant(qu, sfu, y, gs)
    assert torch.equal(q, qu) and torch.equal(sf, sfu)


def test_inplace_reload_refreshes_captured_graph():
    """An in-place weight reload (param.copy_ + process_weights_after_loading
    again) refreshes the cached operand in place, so a CUDA graph captured
    before the reload computes with the new weights."""
    from vllm.config import (
        CompilationConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers import quack_swiglu

    M, K, inter = 128, 1024, 3072
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter, seed=1, register=False)
    _, _, wq2, wsf2, alpha2, _, _ = _setup(M, K, inter, seed=2, register=False)

    layer = _Layer(wq, wsf, inter)
    on = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True)
        )
    )
    with set_current_vllm_config(on):
        quack_swiglu.prepare_nvfp4_gate_up(layer)
    q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
    op = torch.ops.vllm.quack_nvfp4_gemm_swiglu
    op(q, sf, xq, xsf, wq, wsf, alpha, gs, 0)  # warm up / compile
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        op(q, sf, xq, xsf, wq, wsf, alpha, gs, 0)
    wq.copy_(wq2)
    wsf.copy_(wsf2)
    alpha.copy_(alpha2)
    with set_current_vllm_config(on):
        quack_swiglu.prepare_nvfp4_gate_up(layer)
    g.replay()
    torch.accelerator.synchronize()
    # Reference: a fresh operand built from a copy of the new weights.
    wq3, wsf3 = wq2.clone(), wsf2.clone()
    quack_swiglu._build_nvfp4_weight(wq3, wsf3)
    qn, sfn = _fused(M, inter, xq, xsf, wq3, wsf3, alpha2, gs)
    assert torch.equal(q, qn) and torch.equal(sf, sfn)


def test_operand_follows_the_layer():
    """New weight tensors drop the old operand; the operand goes with the
    layer, and the registry does not keep the layer alive."""
    from vllm.model_executor.layers import quack_swiglu

    _, _, wq, wsf, _, _, _ = _setup(128, 1024, 3072, seed=3, register=False)
    _, _, wq2, wsf2, _, _, _ = _setup(128, 1024, 3072, seed=5, register=False)
    layer = _Layer(wq, wsf, 3072)
    quack_swiglu.prepare_nvfp4_gate_up(layer)
    key = (wq.data_ptr(), wsf.data_ptr())
    assert set(quack_swiglu._NVFP4_WEIGHTS) == {key}
    layer.weight, layer.weight_scale = wq2, wsf2
    quack_swiglu.prepare_nvfp4_gate_up(layer)
    key2 = (wq2.data_ptr(), wsf2.data_ptr())
    assert set(quack_swiglu._NVFP4_WEIGHTS) == {key2}
    del layer
    gc.collect()
    assert not quack_swiglu._NVFP4_WEIGHTS


def test_released_weight_drops_operand():
    """Weights released after load (param.data replaced, layer kept, as the
    DFlash drafter's free_unused_weights does) must not stay allocated
    through the registry."""
    from vllm.model_executor.layers import quack_swiglu

    _, _, wq, wsf, _, _, _ = _setup(128, 1024, 3072, seed=6, register=False)
    layer = _Layer(wq, wsf, 3072)
    del wq, wsf
    quack_swiglu.prepare_nvfp4_gate_up(layer)
    key = layer.__dict__["_quack_nvfp4_key"][0]
    assert key in quack_swiglu._NVFP4_WEIGHTS
    quack_swiglu.release_freed_nvfp4_weights(layer)  # weights still there: kept
    assert key in quack_swiglu._NVFP4_WEIGHTS
    layer.weight = layer.weight.new_empty(0)
    quack_swiglu.release_freed_nvfp4_weights(layer)
    assert key not in quack_swiglu._NVFP4_WEIGHTS


@pytest.mark.parametrize("branch", ["concat", "legacy"])
def test_both_quack_branches(branch, monkeypatch):
    """The concat path (QuACK with `interleave_gated_scale`: in-place weight,
    per_tensor_scale = 1/output_global_scale) and the older-release path
    (interleaved weight copy, sfd_norm_const = output_global_scale) give the
    same accuracy, and the selected one is the one that runs."""
    from vllm.model_executor.layers import quack_swiglu

    has_concat = quack_swiglu._quack_has_concat_quant_postact()
    if branch == "concat" and not has_concat:
        pytest.skip("installed QuACK lacks interleave_gated_scale")
    monkeypatch.setattr(
        quack_swiglu, "_quack_has_concat_quant_postact", lambda: branch == "concat"
    )
    calls = []
    if branch == "concat":
        import quack.gemm_interface as gi

        real = gi.gemm_act

        def counting_gemm_act(*a, **k):
            calls.append(1)
            return real(*a, **k)

        monkeypatch.setattr(gi, "gemm_act", counting_gemm_act)
    else:
        real_mod = quack_swiglu._legacy_nvfp4_mod

        def counting_mod():
            mod = real_mod()

            def call(*a, **k):
                calls.append(1)
                return mod(*a, **k)

            return call

        monkeypatch.setattr(quack_swiglu, "_legacy_nvfp4_mod", counting_mod)
    M, K, inter = 300, 1024, 3072
    xq, xsf, wq, wsf, alpha, ref, gs = _setup(M, K, inter, seed=11)
    op = quack_swiglu._registered_nvfp4_weight(wq, wsf)
    # concat: weight values read in place; legacy: an interleaved copy.
    assert (op.qdata.data_ptr() == wq.data_ptr()) == (branch == "concat")
    q, sf = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert calls == [1]
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    err = _rel(_dequant(q, sf, M, inter, gs), ref)
    assert err <= 1.02 * _rel(_dequant(qu, sfu, M, inter, gs), ref) + 1e-4
    assert (q.view(torch.uint8) == qu.view(torch.uint8)).float().mean() > 0.95


def _scales_full(sf: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Swizzled scale buffer -> row-major (Rpad, Cpad) bytes, padding included."""
    rm, rk = (rows + 127) // 128, (cols // 16 + 3) // 4
    s = sf.view(torch.uint8).reshape(-1)[: rm * rk * 512].reshape(rm, rk, 32, 4, 4)
    return s.permute(0, 3, 2, 1, 4).reshape(rm * 128, rk * 4)


@pytest.mark.parametrize("M,inter", [(200, 1056), (130, 3072)])
def test_output_padding_like_unfused(M, inter):
    """Output buffers pre-filled with garbage (0x7F): the fused kernel writes
    the padded scale rows/columns exactly like silu_and_mul_nvfp4_quant, and
    down_proj reads a NaN-free result."""
    from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm

    K = 1024
    xq, xsf, wq, wsf, alpha, ref, gs = _setup(M, K, inter, seed=12)
    outs = []
    for fused in (True, False):
        q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
        q.view(torch.uint8).fill_(0x7F)
        sf.view(torch.uint8).fill_(0x7F)
        if fused:
            from vllm.model_executor.layers import quack_swiglu

            def no_fallback(*args, **kwargs):
                raise AssertionError("ran the original two ops")

            real = quack_swiglu._nvfp4_two_ops
            quack_swiglu._nvfp4_two_ops = no_fallback
            try:
                torch.ops.vllm.quack_nvfp4_gemm_swiglu(
                    q, sf, xq, xsf, wq, wsf, alpha, gs, 0
                )
            finally:
                quack_swiglu._nvfp4_two_ops = real
        else:
            y = flashinfer_scaled_fp4_mm(
                xq, wq, xsf, wsf, alpha, torch.bfloat16, backend="cute-dsl"
            )
            torch.ops._C.silu_and_mul_nvfp4_quant(q, sf, y, gs)
        outs.append((q, sf))
    (q, sf), (qu, sfu) = outs
    full, full_u = _scales_full(sf, M, inter), _scales_full(sfu, M, inter)
    pad = torch.ones_like(full, dtype=torch.bool)
    pad[:M, : inter // 16] = False
    assert torch.equal(full[pad], full_u[pad])
    err = _rel(_dequant(q, sf, M, inter, gs), ref)
    assert err <= 1.02 * _rel(_dequant(qu, sfu, M, inter, gs), ref) + 1e-4
    wd = torch.randn(K, inter, device="cuda", dtype=torch.bfloat16) * 0.02
    gd = _gscale(wd)
    wdq, wdsf = ops.scaled_fp4_quant(wd, gd, is_sf_swizzled_layout=True)
    y = flashinfer_scaled_fp4_mm(
        q,
        wdq,
        sf.view(torch.float8_e4m3fn),
        wdsf.view(torch.float8_e4m3fn),
        (1.0 / (gs * gd)).float(),
        torch.bfloat16,
        backend="cute-dsl",
    )
    assert torch.isfinite(y.float()).all()


def test_no_operand_when_the_pass_cannot_run(monkeypatch):
    """Compile modes other than VLLM_COMPILE and LoRA never run the fused
    op, so the load hook builds nothing (the interleaved copy on older QuACK
    is about the gate_up weight size again)."""
    from vllm.config import (
        CompilationConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.config.compilation import CompilationMode
    from vllm.model_executor.layers import quack_swiglu

    _, _, wq, wsf, _, _, _ = _setup(128, 1024, 3072, seed=13, register=False)
    model = _Mlp(wq, wsf, 3072)
    _as_cute_dsl(monkeypatch, model.gate_up_proj, model.down_proj)
    monkeypatch.setattr(quack_swiglu, "_model_activation", lambda: "silu")
    pass_config = PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True)

    def build(mode, lora=False):
        config = VllmConfig(
            compilation_config=CompilationConfig(pass_config=pass_config, mode=mode)
        )
        if lora:
            # A real LoRAConfig needs a model config; the hook only checks
            # that one is set.
            config.lora_config = object()
        with set_current_vllm_config(config):
            quack_swiglu.refresh_nvfp4_gate_up_weights(model)
        built = bool(quack_swiglu._NVFP4_WEIGHTS)
        quack_swiglu._NVFP4_WEIGHTS.clear()
        model.gate_up_proj.__dict__.pop("_quack_nvfp4_key", None)
        return built

    assert build(CompilationMode.VLLM_COMPILE)
    assert not build(CompilationMode.NONE)
    assert not build(CompilationMode.STOCK_TORCH_COMPILE)
    assert not build(CompilationMode.VLLM_COMPILE, lora=True)


def test_no_operand_for_mlps_the_pass_cannot_rewrite(monkeypatch):
    """The pattern needs silu_and_mul_nvfp4_quant: a GELU MLP (Gemma 3) or a
    down projection without NVFP4 input is never rewritten, so the hook builds
    nothing for it (on 0.6.5 the copy is about the gate_up size)."""
    from transformers import Gemma3TextConfig, Qwen3Config

    from vllm.config import (
        CompilationConfig,
        PassConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers import quack_swiglu

    gemma = quack_swiglu._gated_activation(Gemma3TextConfig())
    assert gemma == "gelu_pytorch_tanh"
    assert quack_swiglu._gated_activation(Qwen3Config()) == "silu"

    _, _, wq, wsf, _, _, _ = _setup(128, 1024, 3072, seed=17, register=False)
    model = _Mlp(wq, wsf, 3072)
    config = VllmConfig(
        compilation_config=CompilationConfig(
            pass_config=PassConfig(fuse_gemm_swiglu_quack=True, fuse_act_quant=True)
        )
    )

    def built(act, *cute_dsl):
        _as_cute_dsl(monkeypatch, *cute_dsl)
        monkeypatch.setattr(quack_swiglu, "_model_activation", lambda: act)
        with set_current_vllm_config(config):
            quack_swiglu.refresh_nvfp4_gate_up_weights(model)
        result = bool(quack_swiglu._NVFP4_WEIGHTS)
        quack_swiglu._NVFP4_WEIGHTS.clear()
        model.gate_up_proj.__dict__.pop("_quack_nvfp4_key", None)
        return result

    both = (model.gate_up_proj, model.down_proj)
    assert not built(gemma, *both)
    assert not built("silu", model.gate_up_proj)
    assert built("silu", *both)


@pytest.mark.parametrize("K,inter", [(1024, 3072), (4096, 14336)])
@pytest.mark.parametrize("M", [128, 129, 255, 256, 511, 512, 513, 777])
def test_interleaved_copy_path_is_byte_identical_to_unfused(M, K, inter, monkeypatch):
    """The path for QuACK releases without the concat gemm_act (e.g. 0.6.5)
    rounds gate/up and the SiLU-and-mul result to BF16 where the unfused path
    does, so its output bytes equal the two replaced ops' at every M, across
    the 128-row tiles and the M = 512 config switch."""
    from vllm.model_executor.layers import quack_swiglu

    monkeypatch.setattr(quack_swiglu, "_quack_has_concat_quant_postact", lambda: False)
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter, seed=M)
    q, sf = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    qu, sfu = _unfused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert torch.equal(q.view(torch.uint8), qu.view(torch.uint8))
    rows, cols = M, inter // 16
    assert torch.equal(
        _scales_full(sf, M, inter)[:rows, :cols],
        _scales_full(sfu, M, inter)[:rows, :cols],
    )


def test_concat_output_scale_paths_agree(monkeypatch):
    """With QuACK's concat path, output_global_scale g reaches the kernel
    either as is (`postact_sfd_norm_const`, newer builds: the GEMM is the only
    launch) or as 1/g, which QuACK inverts back (older builds). The two agree
    up to the FP32 rounding of 1/(1/g); the as-is path is the exact one. This
    test's g survives the round trip, so here the bytes must match."""
    from vllm.model_executor.layers import quack_swiglu

    if not quack_swiglu._quack_has_concat_quant_postact():
        pytest.skip("installed QuACK lacks interleave_gated_scale")
    if not quack_swiglu._gemm_act_takes_norm_const():
        pytest.skip("installed QuACK's gemm_act lacks postact_sfd_norm_const")
    M, K, inter = 128, 1024, 3072
    xq, xsf, wq, wsf, alpha, _, gs = _setup(M, K, inter, seed=14)
    assert torch.equal(gs.reciprocal().reciprocal(), gs)
    monkeypatch.setattr(quack_swiglu, "_gemm_act_takes_norm_const", lambda: False)
    q0, sf0 = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    monkeypatch.undo()
    q1, sf1 = _fused(M, inter, xq, xsf, wq, wsf, alpha, gs)
    assert torch.equal(q0, q1) and torch.equal(sf0, sf1)
    q, sf = ops.create_fp4_output_tensors(M, inter, xq.device, True)
    torch.accelerator.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        torch.ops.vllm.quack_nvfp4_gemm_swiglu(q, sf, xq, xsf, wq, wsf, alpha, gs, 0)
        torch.accelerator.synchronize()
    kernels = [
        e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
    ]
    assert len(kernels) == 1, kernels
