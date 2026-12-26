# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's attention projections on AITER's gfx942 kernels for few rows."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import envs
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


pytestmark = pytest.mark.skipif(not _on_gfx942(), reason="the kernels need gfx942")

WQ_B, WO_B = (32768, 1280), (5120, 8192)
GROUPS, RANK, WO_A_K = 8, 1024, 4096
WQA_WKV, BLOCK_SIZE, NUM_BLOCKS, EPS = (1792, 5120), 64, 2, 1e-6


@pytest.fixture
def aiter_gemm(monkeypatch):
    linear = pytest.importorskip("aiter.ops.asm.gemm_bf16_small_m")
    grouped = pytest.importorskip("aiter.ops.asm.batched_gemm_bf16_small_m")
    query = pytest.importorskip("aiter.ops.asm.mla_query_bf16_small_m")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.emulation import _gemm_small_m_op
    from vllm.models.deepseek_v41.amd.rocm import _mla_query_small_m_op
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _batched_gemm_small_m_op

    ops = _gemm_small_m_op, _batched_gemm_small_m_op, _mla_query_small_m_op

    def clear() -> None:
        for op in ops:
            op.cache_clear()

    def switch(on: bool) -> None:
        monkeypatch.setattr(rocm_aiter_ops, "_LINEAR_ENABLED", on)
        clear()

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    switch(True)
    spy = Mock()
    spy.off = lambda: switch(False)
    spy.clear = clear
    for op, name in (
        (linear, "gemm_bf16_small_m"),
        (grouped, "batched_gemm_bf16_small_m"),
        (query, "mla_query_bf16_small_m"),
    ):
        call = Mock(side_effect=getattr(op, name))
        monkeypatch.setattr(op, name, call)
        spy.attach_mock(call, name)
    yield spy
    clear()


def _mxfp8_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    weight = (torch.randn(n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
    scale = torch.randint(112, 118, (n, k // 32), device="cuda", dtype=torch.uint8)
    return weight, scale


def _mxfp8_layer(n: int, k: int, hook=lambda layer: None):
    from vllm.model_executor.kernels.linear import EmulationMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig

    layer = torch.nn.Module()
    kernel = EmulationMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))

    def load(seed: int) -> None:
        kept = getattr(layer, "weight", None)
        for name, value in zip(("weight", "weight_scale"), _mxfp8_weight(n, k, seed)):
            setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
        kernel.process_weights_after_loading(layer)
        if kept is not None:
            kept.data.copy_(layer.weight)
            layer.weight = kept
        hook(layer)

    layer.load = load
    load(0)
    return layer, lambda x: kernel.apply_weights(layer, x)


def _wo_a_layer():
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_inv_rope_einsum,
        rocm_pack_small_m_wo_a,
    )

    wo_a, _ = _mxfp8_layer(
        GROUPS * RANK, WO_A_K, lambda layer: rocm_pack_small_m_wo_a(layer, GROUPS)
    )
    return wo_a, lambda x: rocm_inv_rope_einsum(
        None, x, None, 64, GROUPS, RANK, wo_a, inverse_rope=False
    )


def _attn_out(rows: int) -> torch.Tensor:
    return torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)


def _assert_as_accurate(got, ref, exact) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype
    got_error, ref_error = ((t.double() - exact).abs().mean() for t in (got, ref))
    assert ref_error > 0
    assert got_error <= ref_error * 1.02


def _check_linear(got, x, layer) -> None:
    ref = torch.nn.functional.linear(x, layer.weight)
    _assert_as_accurate(got, ref, x.double() @ layer.weight.double().t())


def _check_grouped(got, x, wo_a) -> None:
    x, weight = x.view(-1, GROUPS, WO_A_K), wo_a.weight.view(GROUPS, RANK, WO_A_K)
    ref, exact = (
        torch.einsum("tgd,grd->tgr", *args)
        for args in ((x, weight), (x.double(), weight.double()))
    )
    _assert_as_accurate(got, ref, exact)


@pytest.mark.parametrize(("n", "k"), [WQ_B, WO_B])
@torch.inference_mode()
def test_linear_matches_f_linear(aiter_gemm, n, k):
    layer, linear = _mxfp8_layer(n, k)
    for rows in (1, 2, 4, 5, 16):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        aiter_gemm.gemm_bf16_small_m.reset_mock()
        got = linear(x)
        aiter_gemm.gemm_bf16_small_m.assert_called_once()
        _check_linear(got, x, layer)


@torch.inference_mode()
def test_grouped_wo_a_matches_einsum(aiter_gemm):
    wo_a, project = _wo_a_layer()
    for rows in (1, 2, 4, 5, 16):
        x = _attn_out(rows)
        aiter_gemm.batched_gemm_bf16_small_m.reset_mock()
        got = project(x)
        aiter_gemm.batched_gemm_bf16_small_m.assert_called_once()
        _check_grouped(got, x, wo_a)


@torch.inference_mode()
def test_other_calls_keep_the_current_path(aiter_gemm):
    layer, linear = _mxfp8_layer(*WQ_B)
    _, project = _wo_a_layer()
    x, o = torch.randn(17, 1280, device="cuda").bfloat16(), _attn_out(17)
    assert torch.equal(linear(x), torch.nn.functional.linear(x, layer.weight))
    project(o)
    _, unused = _wo_a_layer()
    for run, value in ((linear, x), (project, o), (unused, o)):
        torch.compile(run, backend="eager", fullgraph=True)(value[:4])
    other, _ = _mxfp8_layer(1024, 1280)
    assert other._small_m_weight is None
    aiter_gemm.off()
    linear(x[:1])
    project(o[:1])
    assert not aiter_gemm.mock_calls


@pytest.mark.parametrize("why", ["batch invariant", "MI325X"])
@torch.inference_mode()
def test_keeps_the_current_path(aiter_gemm, monkeypatch, why):
    if why == "batch invariant":
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    else:
        device = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
        monkeypatch.setattr(type(current_platform), "get_device_name", device)
    aiter_gemm.clear()
    layer, linear = _mxfp8_layer(*WQ_B)
    _, project = _wo_a_layer()
    assert layer._small_m_weight is None
    linear(torch.randn(1, 1280, device="cuda").bfloat16())
    project(_attn_out(1))
    assert not aiter_gemm.mock_calls


@pytest.mark.parametrize("mode", [CompilationMode.NONE, CompilationMode.VLLM_COMPILE])
def test_only_uncompiled_models_keep_a_copy(aiter_gemm, mode):
    config = VllmConfig(compilation_config=CompilationConfig(mode=mode))
    with set_current_vllm_config(config):
        layer, _ = _mxfp8_layer(*WO_B)
    kept = layer._small_m_weight is not None
    assert kept == (mode == CompilationMode.NONE)


@torch.inference_mode()
def test_graph_replay_reads_new_inputs(aiter_gemm):
    _, linear = _mxfp8_layer(*WO_B)
    _, project = _wo_a_layer()
    o = _attn_out(4)
    linear(project(o).flatten(1))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = linear(project(o).flatten(1))
    assert len(aiter_gemm.mock_calls) == 4
    new = _attn_out(4)
    o.copy_(new)
    graph.replay()
    assert torch.equal(out, linear(project(new).flatten(1)))


@torch.inference_mode()
def test_graph_replay_reads_reloaded_weights(aiter_gemm):
    layer, linear = _mxfp8_layer(*WO_B)
    wo_a, project = _wo_a_layer()
    o, x = _attn_out(4), torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16)
    project(o), linear(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        z, out = project(o), linear(x)
    assert len(aiter_gemm.mock_calls) == 4
    layer.load(1)
    wo_a.load(1)
    graph.replay()
    _check_linear(out, x, layer)
    _check_grouped(z, o, wo_a)


@pytest.fixture
def query_layer(aiter_gemm, monkeypatch):
    from vllm.models.common.ops import fused_q_kv_rmsnorm
    from vllm.models.deepseek_v41.amd import rocm

    wqa_wkv, project = _mxfp8_layer(*WQA_WKV)
    wq_b, wq_b_linear = _mxfp8_layer(*WQ_B)
    torch.manual_seed(1)
    q_norm, kv_norm = (torch.rand(n, device="cuda").bfloat16() for n in (1280, 512))
    cos_sin = torch.randn(4096, 64, device="cuda").clamp(-1, 1)
    layers_per_block = 3
    shape = NUM_BLOCKS, layers_per_block, BLOCK_SIZE, 584
    pages = torch.zeros(shape, dtype=torch.uint8, device="cuda")
    cache = pages[:, 1]
    slots = torch.randperm(NUM_BLOCKS * BLOCK_SIZE, device="cuda")[:16]
    metadata = SimpleNamespace(slot_mapping=slots, block_size=BLOCK_SIZE)
    context = SimpleNamespace(attn_metadata={"swa": metadata})
    monkeypatch.setattr(rocm, "get_forward_context", lambda: context)
    layer = SimpleNamespace(
        wo_a=_wo_a_layer()[0],
        n_local_groups=GROUPS,
        fused_wqa_wkv=wqa_wkv,
        wq_b=wq_b,
        q_norm=SimpleNamespace(weight=q_norm),
        kv_norm=SimpleNamespace(weight=kv_norm),
        rotary_emb=SimpleNamespace(cos_sin_cache=cos_sin),
        swa_cache_layer=SimpleNamespace(kv_cache=cache, prefix="swa"),
        eps=EPS,
        q_lora_rank=1280,
        n_local_heads=64,
        **dict.fromkeys(("indexer", "compressor", "akr", "_small_m_scratch")),
        **dict.fromkeys(("use_pcp", "kv_mxfp8"), False),
    )

    def launches(positions, x):
        qr, kv = project(x).split([1280, 512], dim=-1)
        qr, kv = fused_q_kv_rmsnorm(qr, kv, q_norm, kv_norm, EPS)
        q = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            wq_b_linear(qr).view(-1, 64, 512),
            kv,
            cache.view(NUM_BLOCKS, -1),
            metadata.slot_mapping,
            positions,
            cos_sin,
            64,
            EPS,
            BLOCK_SIZE,
            False,
            False,
            True,
            False,
        )
        return q, qr

    cls = rocm.DeepseekV41ROCMAiterMLAAttention
    layer.process_weights = lambda: cls.process_weights_after_loading(layer)
    layer.process_weights()
    layer.one_launch = lambda positions, x: cls._small_m_query(layer, positions, x)
    layer.launches, layer.pages, layer.metadata = launches, pages, metadata
    return layer


def _query_inputs(rows: int):
    x = torch.randn(rows, 5120, device="cuda", dtype=torch.bfloat16)
    return torch.randint(0, 4096, (rows,), device="cuda"), x


@pytest.mark.parametrize("indexer", [None, object()], ids=["plain", "indexer"])
@torch.inference_mode()
def test_one_launch_query_matches_the_four_launches(aiter_gemm, query_layer, indexer):
    query_layer.indexer = indexer
    query_layer.process_weights()
    slots = query_layer.metadata.slot_mapping
    for rows in (1, 3, 8, 9, 16):
        inputs = _query_inputs(rows)
        query_layer.metadata.slot_mapping = slots[: max(rows - 1, 1)]
        results = []
        for run in (query_layer.launches, query_layer.one_launch):
            aiter_gemm.mla_query_bf16_small_m.reset_mock()
            query_layer.pages.fill_(0xA5)
            results.append((*run(*inputs), query_layer.pages.clone()))
        aiter_gemm.mla_query_bf16_small_m.assert_called_once()
        (q, qr, pages), (new_q, new_qr, new_pages) = results
        assert torch.equal(q, new_q) and torch.equal(pages, new_pages)
        assert new_qr is None if indexer is None else torch.equal(qr, new_qr)
        assert (pages != 0xA5).any()


@torch.inference_mode()
def test_one_launch_query_in_a_graph_and_out_of_range(aiter_gemm, query_layer):
    positions, x = _query_inputs(4)
    query_layer.metadata.slot_mapping = query_layer.metadata.slot_mapping[:4]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, _ = query_layer.one_launch(positions, x)
    for new, old in zip(_query_inputs(4), (positions, x)):
        old.copy_(new)
    query_layer.fused_wqa_wkv.load(1)
    query_layer.wq_b.load(2)
    query_layer.process_weights()
    graph.replay()
    pages = query_layer.pages.clone()
    query_layer.pages.zero_()
    assert torch.equal(q, query_layer.launches(positions, x)[0])
    assert torch.equal(pages, query_layer.pages)
    assert query_layer.one_launch(*_query_inputs(17)) is None


def test_no_copy_for_layers_that_cannot_use_it(aiter_gemm, query_layer, monkeypatch):
    mi325x = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
    for owner, name, value in (
        (type(current_platform), "get_device_name", mi325x),
        (query_layer, "n_local_heads", 8),
        (query_layer, "akr", object()),
        (query_layer.wq_b, "_small_m_weight", None),
        (envs, "VLLM_BATCH_INVARIANT", True),
    ):
        assert query_layer._small_m_wqa_wkv is not None
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, value)
            aiter_gemm.clear()
            query_layer.process_weights()
        assert query_layer._small_m_wqa_wkv is None
        assert query_layer._small_m_scratch is None
        aiter_gemm.clear()
        query_layer.process_weights()
