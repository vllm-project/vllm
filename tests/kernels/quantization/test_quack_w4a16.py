# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for QuackW4A16LinearKernel (AWQ W4A16 on SM90 with QuACK).

Run `pytest tests/kernels/quantization/test_quack_w4a16.py`.
"""

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm.model_executor.kernels.linear import (
    MacheteLinearKernel,
    MPLinearLayerConfig,
    QuackW4A16LinearKernel,
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision import quack_w4a16
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    pack_cols,
    pack_rows,
    quantize_weights,
)
from vllm.model_executor.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

if not (
    current_platform.is_cuda()
    and current_platform.is_device_capability(90)
    and quack_w4a16._quack_w4a16_available()
):
    pytest.skip(
        "QuACK W4A16 needs an SM90 GPU and quack-kernels", allow_module_level=True
    )

GROUP = 128
# (K, N) with a tuned config on H100 80GB HBM3; the second one uses split-k at
# small M.
SHAPES = [(4096, 6144), (12288, 4096)]
M_VALUES = [1, 7, 16, 33, 128, 129, 300, 2048]


def _has_config(k: int, n: int) -> bool:
    return quack_w4a16.get_quack_w4a16_configs(n, k) is not None


# Tables ship for one device name only; other SM90 parts (H200, H100 PCIe)
# must fall back to Machete, which test_fallback_without_table covers.
requires_tables = pytest.mark.skipif(
    not all(_has_config(k, n) for k, n in SHAPES),
    reason="no QuACK W4A16 tables for this GPU",
)


def _layer_config(k, n, act_type=torch.bfloat16, group_size=GROUP, zp=True):
    return MPLinearLayerConfig(
        full_weight_shape=(k, n),
        partition_weight_shape=(k, n),
        weight_type=scalar_types.uint4,
        act_type=act_type,
        group_size=group_size,
        zero_points=zp,
    )


def _make_layer(k: int, n: int, seed: int = 0):
    """A layer holding AWQ weights in the layout the AWQ method hands to MP
    kernels, plus the FP32 dequantized reference weight (K, N)."""
    torch.manual_seed(seed)
    w = torch.randn(k, n, device="cuda") * 0.05
    _, w_q, w_s, w_zp = quantize_weights(w, scalar_types.uint4, GROUP, zero_points=True)
    w_s = w_s.to(torch.bfloat16)
    w_ref = (
        w_q - w_zp.repeat_interleave(GROUP, 0)
    ).float() * w_s.float().repeat_interleave(GROUP, 0)

    def loader(*args, **kwargs):
        pass

    layer = torch.nn.Module()
    layer.register_parameter(
        "qweight",
        PackedvLLMParameter(
            data=pack_rows(w_q, 4, k, n),
            input_dim=0,
            output_dim=1,
            packed_dim=0,
            packed_factor=8,
            weight_loader=loader,
        ),
    )
    layer.register_parameter(
        "qzeros",
        PackedvLLMParameter(
            data=pack_cols(w_zp, 4, k // GROUP, n),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=8,
            weight_loader=loader,
        ),
    )
    layer.register_parameter(
        "scales",
        GroupQuantScaleParameter(
            data=w_s, input_dim=0, output_dim=1, weight_loader=loader
        ),
    )
    return layer, w_ref


def _build(k: int, n: int):
    layer, w_ref = _make_layer(k, n)
    kernel = QuackW4A16LinearKernel(
        _layer_config(k, n),
        w_q_param_name="qweight",
        w_s_param_name="scales",
        w_zp_param_name="qzeros",
    )
    kernel.process_weights_after_loading(layer)
    return kernel, layer, w_ref


def _rel_err(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).norm() / ref.norm()).item()


def test_fallback_without_table():
    # A shape with no table (any shape on an untuned GPU) stays on Machete.
    assert not _has_config(1024, 1024)
    assert choose_mp_linear_kernel(_layer_config(1024, 1024)) is MacheteLinearKernel
    ok, reason = QuackW4A16LinearKernel.can_implement(_layer_config(1024, 1024))
    assert not ok and reason is not None
    assert "no QuACK W4A16 config" in reason


@requires_tables
def test_batch_invariant_mode_skips_quack(monkeypatch):
    k, n = SHAPES[0]
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    ok, reason = QuackW4A16LinearKernel.can_implement(_layer_config(k, n))
    assert not ok and reason is not None
    assert "batch invariant" in reason
    # Batch-invariant mode puts its own kernels first; QuACK must not be picked.
    assert choose_mp_linear_kernel(_layer_config(k, n)) is not QuackW4A16LinearKernel


@requires_tables
def test_kernel_selection():
    k, n = SHAPES[0]
    assert choose_mp_linear_kernel(_layer_config(k, n)) is QuackW4A16LinearKernel
    # FP16 activations, other group sizes and untuned shapes stay on Machete.
    assert (
        choose_mp_linear_kernel(_layer_config(k, n, act_type=torch.float16))
        is MacheteLinearKernel
    )
    assert (
        choose_mp_linear_kernel(_layer_config(k, n, group_size=64))
        is MacheteLinearKernel
    )


@requires_tables
@pytest.mark.parametrize("k, n", SHAPES)
def test_matches_reference(k, n, dist_init):
    kernel, layer, w_ref = _build(k, n)
    for m in M_VALUES:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        out = kernel.apply_weights(layer, x, bias)
        ref = x.float() @ w_ref + bias.float()
        assert out.shape == (m, n) and out.dtype == torch.bfloat16
        assert _rel_err(out, ref) < 1e-2, f"M={m}"


@requires_tables
def test_3d_input_and_empty_batch(dist_init):
    k, n = SHAPES[0]
    kernel, layer, w_ref = _build(k, n)
    x = torch.randn(2, 5, k, device="cuda", dtype=torch.bfloat16)
    out = kernel.apply_weights(layer, x)
    assert out.shape == (2, 5, n)
    assert _rel_err(out, x.float() @ w_ref) < 1e-2
    empty = kernel.apply_weights(layer, x[:0].reshape(0, k))
    assert empty.shape == (0, n)


@requires_tables
def test_no_recompile_for_new_m(dist_init):
    """process_weights_after_loading compiles every config of the shape; no
    other M may trigger a JIT compile. gemm_w4a16 compiles through QuACK's
    epilogue frontend (`_compile_gemm_epi`), so watch that cache, and first
    check that a config outside the table does add an entry there. `currsize`
    counts in-memory entries, so it moves on a compile and on a disk-cache
    load alike; either would stall a request."""
    from quack.gemm_runtime.host import _compile_gemm_epi
    from quack.gemm_w4 import gemm_w4a16

    k, n = SHAPES[1]
    kernel, layer, _ = _build(k, n)
    configs = quack_w4a16.get_quack_w4a16_configs(n, k)
    assert configs is not None
    unused = next(
        (tm, tn)
        for tm in (64, 128)
        for tn in (16, 32, 64, 128, 192, 256)
        if all((tm, tn) != c[1:3] for c in configs)
    )
    entries = _compile_gemm_epi.cache_info().currsize
    x = torch.randn(5, k, device="cuda", dtype=torch.bfloat16)
    gemm_w4a16(
        x,
        layer.qweight,
        layer.scales,
        wformat="int4awq",
        tile_m=unused[0],
        tile_n=unused[1],
        split_k=1,
    )
    assert _compile_gemm_epi.cache_info().currsize > entries, "wrong cache watched"

    entries = _compile_gemm_epi.cache_info().currsize
    for m in [3, 13, 57, 100, 200, 450, 777, 1500, 5000, 8191]:
        kernel.apply_weights(
            layer, torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        )
    torch.accelerator.synchronize()
    assert _compile_gemm_epi.cache_info().currsize == entries


@requires_tables
@pytest.mark.parametrize("k, n", SHAPES)
def test_cuda_graph(k, n, dist_init):
    kernel, layer, _ = _build(k, n)
    x = torch.randn(8, k, device="cuda", dtype=torch.bfloat16)
    # Warm the split-k workspace outside capture, as vLLM's warm-up runs do. (If
    # it were first allocated inside capture it would come from the graph pool,
    # which is also fine: the semaphore is re-zeroed on every replay.)
    kernel.apply_weights(layer, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = kernel.apply_weights(layer, x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    torch.testing.assert_close(out, kernel.apply_weights(layer, x), rtol=0, atol=0)


@requires_tables
def test_split_k_workspace_bounded(dist_init):
    # quack-kernels 0.6.5 keeps one split-k workspace per distinct M. Eager
    # batches (enforce-eager, FULL_DECODE_ONLY) can have any M, so split-k calls
    # round M up to a CUDA graph size; M = 1..128 must not grow the cache by
    # more than the 19 graph sizes up to 128.
    gemm_w4 = pytest.importorskip("quack.gemm_w4")
    cache = getattr(gemm_w4, "_splitk_buf_cache", None)
    if cache is None:
        pytest.skip("this quack-kernels has no split-k workspace cache")
    k, n = SHAPES[1]
    kernel, layer, w_ref = _build(k, n)
    before = len(cache)
    x_all = torch.randn(128, k, device="cuda", dtype=torch.bfloat16)
    for m in range(1, 129):
        out = kernel.apply_weights(layer, x_all[:m])
        assert out.shape == (m, n)
        assert _rel_err(out, x_all[:m].float() @ w_ref) < 1e-2, f"M={m}"
    assert len(cache) - before <= 19
    # The padding rows do not change the real rows.
    out_5 = kernel.apply_weights(layer, x_all[:5])
    out_8 = kernel.apply_weights(layer, x_all[:8])
    torch.testing.assert_close(out_5, out_8[:5], rtol=0, atol=0)


@requires_tables
def test_opcheck(dist_init):
    k, n = SHAPES[0]
    kernel, layer, _ = _build(k, n)
    x = torch.randn(4, k, device="cuda", dtype=torch.bfloat16)
    opcheck(
        torch.ops.vllm.quack_w4a16_mm,
        (x, layer.qweight, layer.scales, n),
        test_utils=["test_schema", "test_faketensor"],
    )


def test_config_tables_bound_split_k():
    for k, n in [(4096, 6144), (4096, 4096), (4096, 24576), (12288, 4096)]:
        configs = quack_w4a16.get_quack_w4a16_configs(n, k)
        if configs is None:
            continue
        for m_max, _, _, split_k in configs:
            assert split_k == 1 or m_max <= quack_w4a16._SPLIT_K_MAX_M


RELOAD_PROMPTS = [
    "The capital of France is",
    "List the first ten prime numbers:",
    "Explain why the sky is blue in two sentences.",
]


def _zero_quack_weights(worker) -> int:
    n = 0
    for _, m in worker.model_runner.model.named_modules():
        kernel = getattr(getattr(m, "quant_method", None), "kernel", None)
        if isinstance(kernel, QuackW4A16LinearKernel):
            getattr(m, kernel.w_q_name).data.zero_()
            n += 1
    return n


def _quack_weight_ptrs(worker) -> dict[str, int]:
    return {
        f"{name}.{pn}": p.data_ptr()
        for name, m in worker.model_runner.model.named_modules()
        if isinstance(
            getattr(getattr(m, "quant_method", None), "kernel", None),
            QuackW4A16LinearKernel,
        )
        for pn, p in m.named_parameters(recurse=False)
    }


@requires_tables
@pytest.mark.parametrize("reload_mode", ["direct", "layerwise"])
def test_weight_reload(reload_mode, vllm_runner, monkeypatch):
    """Reloading reruns process_weights_after_loading on the same kernels:
    the zero points were retired after the first load and must still be
    found, and the repacked weights must be rewritten in place (CUDA graphs
    keep their addresses)."""
    monkeypatch.setenv("VLLM_RELOAD_MODE", reload_mode)
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    with vllm_runner(
        "Qwen/Qwen3-8B-AWQ",
        dtype="bfloat16",
        max_model_len=1024,
        max_num_seqs=4,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.5,
    ) as llm:
        before = llm.generate_greedy(RELOAD_PROMPTS, max_tokens=16)
        ptrs = llm.collective_rpc(_quack_weight_ptrs)
        assert llm.collective_rpc(_zero_quack_weights)[0] > 0
        assert llm.generate_greedy(RELOAD_PROMPTS, max_tokens=16) != before
        llm.collective_rpc("reload_weights")
        assert llm.collective_rpc(_quack_weight_ptrs) == ptrs
        assert llm.generate_greedy(RELOAD_PROMPTS, max_tokens=16) == before
