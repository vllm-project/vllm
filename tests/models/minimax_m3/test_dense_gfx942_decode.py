# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Captured decode of the dense MiniMax M3 attention on AITER's gfx942 kernels."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CompilationMode,
    CUDAGraphMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm MiniMax M3 attention tests", allow_module_level=True)

from vllm.distributed.parallel_state import graph_capture
from vllm.forward_context import override_forward_context
from vllm.model_executor.kernels.linear.mxfp8.emulation import (
    EmulationMxfp8LinearKernel,
)
from vllm.models.minimax_m3.amd import gfx942_decode
from vllm.models.minimax_m3.amd.model import MiniMaxM3Attention
from vllm.utils.platform_utils import num_compute_units
from vllm.v1.attention.backends.rocm_attn import (
    RocmAttentionImpl,
    RocmAttentionMetadata,
)

HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 6144, 64, 4, 128


@pytest.fixture
def module(dist_init):
    if gfx942_decode._aiter() is None or num_compute_units() != 304:
        pytest.skip("needs a full gfx942 GPU and AITER's decode kernels")
    config = SimpleNamespace(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 5e6,
            "partial_rotary_factor": 0.5,
        },
    )
    compilation = CompilationConfig(
        mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE
    )
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with (
            set_current_vllm_config(VllmConfig(compilation_config=compilation)),
            torch.device("cuda"),
            torch.inference_mode(),
        ):
            layer = MiniMaxM3Attention(
                config, 0, prefix="m", cache_config=CacheConfig(cache_dtype="fp8")
            )
            gen = torch.Generator("cuda").manual_seed(0)
            for proj in (layer.qkv_proj, layer.o_proj):
                _load(proj, gen)
            for norm in (layer.q_norm, layer.k_norm):
                norm.weight.data.normal_(0, 0.1, generator=gen)
            yield layer
    finally:
        torch.set_default_dtype(dtype)


def _load(proj: torch.nn.Module, gen: torch.Generator) -> None:
    rows, columns = proj.weight.shape
    values = (torch.randn(rows, columns, generator=gen) * 8).to(torch.float8_e4m3fn)
    loaded = SimpleNamespace(
        weight=torch.nn.Parameter(values, requires_grad=False),
        weight_scale=torch.nn.Parameter(
            torch.full((rows, columns // 32), 127 - 9, dtype=torch.uint8),
            requires_grad=False,
        ),
        pack_weight=proj.pack_weight,
        pack_at_load=proj.pack_at_load,
    )
    if hasattr(proj, "weight_packed"):
        loaded.weight_packed = proj.weight_packed
    EmulationMxfp8LinearKernel.process_weights_after_loading(Mock(), loaded)
    assert torch.equal(loaded.weight, values.to(torch.bfloat16) * 2.0**-9)
    proj.weight.data.copy_(loaded.weight)
    proj.weight_packed = loaded.weight_packed


def _batch(layer, tokens: int, length: int, query_len: int = 1):
    gen = torch.Generator("cuda").manual_seed(1)
    seqs, blocks = tokens // query_len, -(-length // 16)
    order = torch.randperm(seqs * blocks, generator=gen)
    table = order.int().view(seqs, blocks)
    cache = torch.randn(2, seqs * blocks, 16 * KV_HEADS * HEAD_DIM, generator=gen)
    cache = cache.to(current_platform.fp8_dtype()).view(torch.uint8)
    layer.attn.kv_cache = cache.view(2, -1, 16, KV_HEADS * HEAD_DIM).transpose(0, 1)
    positions = torch.arange(length - query_len, length).repeat(seqs)
    rows = torch.arange(seqs).repeat_interleave(query_len)
    metadata = RocmAttentionMetadata(
        num_actual_tokens=tokens,
        max_query_len=query_len,
        query_start_loc=(torch.arange(seqs + 1) * query_len).int(),
        max_seq_len=length,
        seq_lens=torch.full((seqs,), length, dtype=torch.int32),
        block_table=table,
    )
    name = layer.attn.layer_name
    context = SimpleNamespace(
        attn_metadata={name: metadata},
        no_compile_layers={name: layer.attn},
        slot_mapping={name: table[rows, positions // 16].long() * 16 + positions % 16},
        cudagraph_runtime_mode=CUDAGraphMode.FULL,
    )
    x = torch.randn(tokens, HIDDEN, generator=gen)
    return context, positions, x


def _capture(layer, context, positions, x):
    graph = torch.cuda.CUDAGraph()
    with (
        override_forward_context(context),
        graph_capture(torch.device("cuda", 0)) as capture,
        torch.cuda.graph(graph, stream=capture.stream),
    ):
        out = layer(positions, x)
    return graph, out


@pytest.fixture
def taken(monkeypatch):
    results = []
    forward = gfx942_decode.try_forward

    def spy(*args):
        results.append(forward(*args))
        return results[-1]

    monkeypatch.setattr(gfx942_decode, "try_forward", spy)
    return lambda: [r is not None for r in results]


def _close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    actual, expected = actual.float(), expected.float()
    assert expected.count_nonzero() > 0
    error = (actual - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert error.max().item() < 1e-2


@pytest.mark.parametrize(
    "tokens, length", [(1, 1024), (16, 1300), (64, 1700), (256, 2900)]
)
def test_captured_decode(module, taken, tokens, length) -> None:
    context, positions, x = _batch(module, tokens, length)
    before = module.attn.kv_cache.clone()
    with override_forward_context(context):
        expected = module(positions, x)
    stored = module.attn.kv_cache.clone()
    assert taken() == []
    assert module.qkv_proj.weight_packed is module.o_proj.weight_packed is None

    module.attn.kv_cache.copy_(before)
    graph, out = _capture(module, context, positions, x)
    assert taken() == [True]
    assert module.qkv_proj.weight_packed is not None
    assert module.o_proj.weight_packed is not None
    module.attn.kv_cache.copy_(before)
    graph.replay()
    _close(out, expected)
    assert not torch.equal(stored, before)
    different = (module.attn.kv_cache != stored).sum() / (stored != before).sum()
    assert different.item() < 0.05


def test_captured_graph_reads_reloaded_weights(module, taken) -> None:
    context, positions, x = _batch(module, 16, 1300)
    graph, out = _capture(module, context, positions, x)
    packed = module.qkv_proj.weight_packed
    graph.replay()
    old = out.clone()
    gen = torch.Generator("cuda").manual_seed(2)
    for proj in (module.qkv_proj, module.o_proj):
        _load(proj, gen)
    assert module.qkv_proj.weight_packed is packed
    with override_forward_context(context):
        expected = module(positions, x)
    graph.replay()
    assert taken() == [True]
    assert not torch.equal(out, old)
    _close(out, expected)


@pytest.mark.parametrize(
    "tokens, length, timed",
    [(16, 1023, False), (17, 1024, False), (48, 1024, False), (49, 1024, True)]
    + [(65, 1024, False), (192, 1024, False), (193, 1024, True), (257, 1024, False)]
    + [(16, 131073, True), (64, 131074, False), (256, 4097, True)]
    + [(256, 4098, False), (63, 16385, True), (63, 16386, False)]
    + [(255, 4097, True), (255, 4098, False)]
    + [(1, 131073, True), (1, 1048576, False)],
)
def test_timed_range(tokens, length, timed) -> None:
    assert gfx942_decode._is_timed(tokens, length) == timed


def test_longer_than_every_decode_kernel(module, taken) -> None:
    context, positions, x = _batch(module, 2, 1300)
    metadata = context.attn_metadata[module.attn.layer_name]
    metadata.block_table = metadata.block_table.repeat(1, 100)
    metadata.max_seq_len = 131073
    _capture(module, context, positions, x)
    assert taken() == [False]


@pytest.mark.parametrize(
    "case", ["switch", "prefill", "piecewise", "bf16-weight", "mi325x", "untimed"]
)
def test_stock_path(module, taken, monkeypatch, case) -> None:
    query_len = 8 if case == "prefill" else 1
    tokens = 17 if case == "untimed" else 16
    context, positions, x = _batch(module, tokens, 1300, query_len)
    if case == "switch":
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_GFX942_DECODE", "0")
    elif case == "piecewise":
        context.cudagraph_runtime_mode = CUDAGraphMode.PIECEWISE
    elif case == "mi325x":
        device = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
        monkeypatch.setattr(type(current_platform), "get_device_name", device)
        uncached = gfx942_decode._aiter.__wrapped__
        monkeypatch.setattr(gfx942_decode, "_aiter", uncached)
    elif case == "bf16-weight":
        del module.o_proj.weight_packed
    with override_forward_context(context):
        expected = module(positions, x)
    graph, out = _capture(module, context, positions, x)
    graph.replay()
    assert taken() == [False]
    assert module.qkv_proj.weight_packed is None
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "mode, graphs, heads, cache, longest, prepared, at_load",
    [
        ("NONE", "FULL", (64, 4), "fp8", 131072, True, True),
        ("NONE", "FULL", (64, 4), "fp8", 1048576, True, False),
        ("NONE", "NONE", (64, 4), "fp8", 4096, True, False),
        ("VLLM_COMPILE", "FULL", (64, 4), "fp8", 4096, False, None),
        ("NONE", "FULL", (32, 2), "fp8", 4096, False, None),
        ("NONE", "FULL", (64, 4), "auto", 4096, False, None),
    ],
)
def test_when_the_weight_is_packed(
    mode, graphs, heads, cache, longest, prepared, at_load
) -> None:
    impl = object.__new__(RocmAttentionImpl)
    impl.kv_cache_dtype = cache
    layers = [torch.nn.Module(), torch.nn.Module()]
    attention = SimpleNamespace(
        num_heads=heads[0],
        num_kv_heads=heads[1],
        attn=SimpleNamespace(impl=impl),
        qkv_proj=layers[0],
        o_proj=layers[1],
    )
    compilation = CompilationConfig(
        mode=CompilationMode[mode], cudagraph_mode=CUDAGraphMode[graphs]
    )
    config = VllmConfig(compilation_config=compilation)
    config.model_config = SimpleNamespace(max_model_len=longest)
    with set_current_vllm_config(config):
        gfx942_decode.prepare_projections(attention)
    for layer in layers:
        assert hasattr(layer, "pack_weight") == prepared
        assert getattr(layer, "pack_at_load", None) == at_load
