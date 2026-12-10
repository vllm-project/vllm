# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ W2-s prefill globals: optional per-projection float32 tensors
(`prefill_global`) that select W2-s A4 block scales in B12X."""

import inspect
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

EXPERTS = "model.layers.0.mixer.experts"
SHARED = "model.layers.0.mixer.shared_experts.up_proj"
G128 = prq.PrqRecipe(prq.PRQ2, 128, 128)


@pytest.fixture
def b12x_stub(monkeypatch):
    monkeypatch.setattr(
        prq, "get_b12x_fused_moe", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    monkeypatch.setattr(prq, "_require_prq_b12x", lambda codec: None)
    monkeypatch.setattr(
        prq, "get_b12x_blockscaled", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    monkeypatch.setattr(prq, "get_current_vllm_config", lambda: config)
    for name, value in (
        ("_check_parallel", None),
        ("_graph_sizes", ()),
        ("_decode_capacity", 8),
        ("_decode_query", 1),
        ("_decode_bound", 8),
    ):
        monkeypatch.setattr(prq, name, lambda config, value=value: value)
    return config


def _moe_layer(method, experts=2, hidden=256, inter=512, gate=None):
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    layer.layer_name = EXPERTS
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._orient_fused_weight = RoutedExperts._orient_fused_weight
    # ReLU2 checkpoints: up and down; gated (gate="gate_proj"): gate, up and down.
    names = (
        ("up_proj", "down_proj", None)
        if gate is None
        else (gate, "down_proj", "up_proj")
    )
    layer.get_expert_mapping = lambda **kwargs: (
        RoutedExperts.build_expert_params_mapping(
            *names, num_experts=experts, routed_experts_prefix="", **kwargs
        )
    )
    method.create_weights(layer, experts, hidden, inter, torch.bfloat16)
    for name in (
        "w13_weight_scale",
        "w2_weight_scale",
    ):  # finite scales (not torch.empty)
        getattr(layer, name).data.copy_(
            torch.ones(getattr(layer, name).shape).to(torch.float8_e4m3fn)
        )
    return layer


def _moe_method(activation=MoEActivation.RELU2_NO_MUL):
    config = SimpleNamespace(
        moe_backend="auto",
        in_dtype=torch.bfloat16,
        activation=activation,
        has_bias=False,
        experts_per_token=2,
        tp_rank=0,
        moe_parallel_config=SimpleNamespace(
            use_ep=False, ep_size=1, enable_eplb=False, tp_size=1
        ),
    )
    return prq.ModelOptPrqMoEMethod(config, G128, EXPERTS)


def test_routed_prefill_globals_load_as_buffers(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    # Buffers, not parameters: W1 checkpoints without the tensors still load.
    names = {n for n, _ in layer.named_parameters()}
    assert "w13_prefill_global" not in names and "w2_prefill_global" not in names
    assert method._prefill_globals(_moe_layer(method)) is None
    for expert in range(2):
        for proj, value in (("up", 1e-4 * (expert + 1)), ("down", 2e-4 * (expert + 1))):
            loaded = list(
                RoutedExperts.load_weights(
                    layer,
                    [(f"{expert}.{proj}_proj.prefill_global", torch.tensor(value))],
                )
            )
            assert loaded == [
                "w13_prefill_global" if proj == "up" else "w2_prefill_global"
            ]
    g13, g2 = method._prefill_globals(layer)
    assert torch.equal(g13, torch.tensor([1e-4, 2e-4]))
    assert torch.equal(g2, torch.tensor([2e-4, 4e-4]))
    assert not hasattr(layer, "w13_prefill_global")


def test_routed_prefill_globals_must_cover_every_expert(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    list(
        RoutedExperts.load_weights(
            layer, [("0.up_proj.prefill_global", torch.tensor(1e-4))]
        )
    )
    with pytest.raises(ValueError, match="every projection"):
        method._prefill_globals(layer)
    with pytest.raises(ValueError, match="one float32"):
        method.prefill_global_loader(
            layer.w2_prefill_global,
            torch.tensor(1.0, dtype=torch.bfloat16),
            "x",
            "w2",
            0,
        )


def test_routed_prefill_globals_reach_the_runtime(b12x_stub, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    real = prq.PrqMoERuntime

    def runtime(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(prq, "PrqMoERuntime", runtime)
    method = _moe_method()
    layer = _moe_layer(method)
    for expert in range(2):
        for proj in ("up", "down"):
            list(
                RoutedExperts.load_weights(
                    layer,
                    [(f"{expert}.{proj}_proj.prefill_global", torch.tensor(1e-4))],
                )
            )
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    g13, g2 = seen["prefill_globals"]
    assert torch.equal(g13, torch.full((2,), 1e-4)) and torch.equal(g2, g13)


def test_moe_source_selects_w2s():
    calls = []
    moe = SimpleNamespace(PackedSource=lambda **kw: calls.append(kw))
    prq.PRQ2.moe_source(moe, 128, 128)
    prq.PRQ2.moe_source(moe, 128, 128, w2s=True)
    assert "prq_w2s" not in calls[0] and calls[1]["prq_w2s"] is True


def test_dense_prefill_global_reaches_the_runtime(b12x_stub, monkeypatch):
    seen = {}

    class Stop(Exception):
        pass

    real = prq.PrqLinearRuntime

    def runtime(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(prq, "PrqLinearRuntime", runtime)
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    method.graph_sizes, method.decode_capacity, method.decode_query = (), 8, 1
    for value in (None, 3e-4):
        # The layer as create_weights leaves it (its ModelWeightParameter needs
        # a TP group).
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros(256, 512 // 4, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.ones(256, 4).to(torch.float8_e4m3fn), requires_grad=False
        )
        prq._prefill_global_buffer(
            layer, "prefill_global", (), prq._copy_prefill_global, (None,)
        )
        for name in ("input_scale", "weight_scale_2"):
            prq._prefill_global_buffer(
                layer, name, (), prq._copy_prefill_global, (None,)
            )
        if value is not None:
            layer.prefill_global.weight_loader(
                layer.prefill_global, torch.tensor(value)
            )
        seen.clear()
        with pytest.raises(Stop):
            method.process_weights_after_loading(layer)
        g = seen["prefill_global"]
        assert (g is None) if value is None else torch.equal(g, torch.tensor([value]))


def test_fused_dense_globals_need_every_shard_and_one_value(b12x_stub):
    """A fused GEMM (QKV, gate/up) runs one global: every shard must supply the
    same value; a missing shard or a different value raises."""

    def buffer(shards):
        layer = torch.nn.Module()
        prq._prefill_global_buffer(
            layer, "prefill_global", (), prq._copy_prefill_global, shards
        )
        return layer.prefill_global

    # A padded merged layer has shard_ids (0, 1) although it has 3 output partitions.
    g = buffer((0, 1))
    g.weight_loader(g, torch.tensor(2e-4), 0)
    with pytest.raises(ValueError, match="every projection"):
        prq._loaded_prefill_global(g, SHARED)
    with pytest.raises(ValueError, match="different W2-s"):
        g.weight_loader(g, torch.tensor(3e-4), 1)
    g.weight_loader(g, torch.tensor(2e-4), 1)
    assert torch.equal(prq._loaded_prefill_global(g, SHARED), torch.tensor([2e-4]))
    g = buffer(("q", "k", "v"))
    for shard in ("q", "k", "v"):
        g.weight_loader(g, torch.tensor(5e-4), shard)
    assert torch.equal(prq._loaded_prefill_global(g, SHARED), torch.tensor([5e-4]))


def test_prefill_globals_reject_nan_and_keep_w1_for_dummy_loads(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    with pytest.raises(ValueError, match="finite and positive"):
        list(
            RoutedExperts.load_weights(
                layer, [("0.up_proj.prefill_global", torch.tensor(float("nan")))]
            )
        )
    # --load-format dummy fills buffers with dummy_weight_value: NaN, i.e. absent.
    assert torch.isnan(torch.tensor(layer.w13_prefill_global.dummy_weight_value))
    from vllm.model_executor.model_loader.weight_utils import (
        initialize_single_dummy_weight,
    )

    layer = _moe_layer(method)
    for name in ("w13_prefill_global", "w2_prefill_global"):
        initialize_single_dummy_weight(getattr(layer, name))
        assert torch.isnan(getattr(layer, name)).all()
    assert method._prefill_globals(layer) is None


def test_gated_fc1_globals_need_gate_and_up(b12x_stub):
    """Gated experts (real constructor): a gate global alone does not cover the
    up projection; FC1 coverage never asks for the down projection."""
    method = _moe_method(MoEActivation.SILU)
    layer = _moe_layer(method, gate="gate_proj")
    assert set(layer.w13_prefill_global.w2s_shards) == {"w1", "w3"}
    assert layer.w2_prefill_global.w2s_shards == ("w2",)

    def load(proj):  # checkpoint names, through the real expert mapping
        for expert in range(2):
            list(
                RoutedExperts.load_weights(
                    layer,
                    [(f"{expert}.{proj}_proj.prefill_global", torch.tensor(1e-4))],
                )
            )

    load("gate")
    with pytest.raises(ValueError, match="every projection"):
        prq._loaded_prefill_global(layer.w13_prefill_global, EXPERTS)
    load("up")
    assert torch.equal(
        prq._loaded_prefill_global(layer.w13_prefill_global, EXPERTS),
        torch.full((2,), 1e-4),
    )


def test_dense_global_of_a_fused_tensor_and_direct_copies(b12x_stub):
    """A checkpoint global of an already-fused GEMM (shard None) covers every shard;
    a global written without the PRQ loader (pre-sharded state) is refused."""
    layer = torch.nn.Module()
    prq._prefill_global_buffer(
        layer, "prefill_global", (), prq._copy_prefill_global, (0, 1)
    )
    layer.prefill_global.weight_loader(layer.prefill_global, torch.tensor(2e-4))
    assert torch.equal(
        prq._loaded_prefill_global(layer.prefill_global, SHARED), torch.tensor([2e-4])
    )
    layer = torch.nn.Module()
    prq._prefill_global_buffer(
        layer, "prefill_global", (), prq._copy_prefill_global, (None,)
    )
    layer.prefill_global.fill_(2e-4)
    with pytest.raises(ValueError, match="without the PRQ weight loader"):
        prq._loaded_prefill_global(layer.prefill_global, SHARED)


def test_padded_merged_layer_globals_and_scale_padding(b12x_stub, monkeypatch):
    """A real padded MergedColumnParallelLinear: its checkpoint shards (0, 1), not
    its three output partitions, must supply the global; the padding scale rows
    are zeroed before the scale check."""
    import vllm.model_executor.parameter as parameter_module
    from tests.quantization.test_modelopt_prq import _mixed_precision_config
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    # One rank (as test_modelopt_prq.test_prq2_dense_loads_tp_slices does): the
    # loader parameters read the TP group even with disable_tp=True.
    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )

    prefix = "model.layers.0.mixer.shared_experts.gate_up_proj"
    config = _mixed_precision_config(
        {prefix: {"quant_algo": "PRQ2", "group_size": 128}}
    )
    layer = MergedColumnParallelLinear(
        512,
        [256, 256],
        bias=False,
        quant_config=config,
        prefix=prefix,
        disable_tp=True,
        padding_size=8,
        return_bias=False,
        params_dtype=torch.bfloat16,
    )
    method = layer.quant_method
    assert isinstance(method, prq.ModelOptPrqLinearMethod)
    assert layer.prefill_global.w2s_shards == (0, 1)
    g = layer.prefill_global
    g.weight_loader(g, torch.tensor(4e-4), 0)
    with pytest.raises(ValueError, match="every projection"):
        prq._loaded_prefill_global(g, prefix)
    g.weight_loader(g, torch.tensor(4e-4), 1)
    assert torch.equal(prq._loaded_prefill_global(g, prefix), torch.tensor([4e-4]))

    class Stop(Exception):
        pass

    def runtime(*args, **kwargs):
        raise Stop

    monkeypatch.setattr(prq, "PrqLinearRuntime", runtime)
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    layer.weight_scale.data.copy_(
        torch.ones(layer.weight_scale.shape).to(torch.float8_e4m3fn)
    )
    layer.weight_scale.data[-8:].view(torch.uint8).fill_(
        0x7F
    )  # NaN in the padding rows
    method.graph_sizes, method.decode_capacity, method.decode_query = (), 8, 1
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    assert layer.weight_scale.data[-8:].view(torch.uint8).count_nonzero() == 0


@pytest.mark.parametrize(
    "layout,codec,shape,rows,ok",
    [
        # Gemma 4 gated PRQ1 (B12X gated staged shape): accepted.
        (MoEActivation.SILU, "PRQ1", (128, 2816, 704, 8), 131073, True),
        # ReLU2 PRQ1: staged shape, accepted (W2-s adds no check of its own).
        (MoEActivation.RELU2_NO_MUL, "PRQ1", (240, 1024, 1536, 9), 131072, True),
        # PRQ1 outside any staged shape: rejected (W1 and W2-s alike).
        (
            MoEActivation.RELU2_NO_MUL,
            "PRQ1",
            (64, 1024, 1024, 8),
            4096,
            "staged geometry",
        ),
        # PRQ1 above the ReLU2 staged override: rejected.
        (
            MoEActivation.RELU2_NO_MUL,
            "PRQ1",
            (240, 1024, 1536, 9),
            131073,
            "at most 131072",
        ),
        # PRQ2 G128 W2-s outside the staged shapes: accepted (B12X's unstaged dynamic
        # tile applies W2-s scales; its parity test is FlashInfer's
        # test_moe_w2s_unstaged_dynamic_tile). The old W2-s guard rejected this case.
        (MoEActivation.RELU2_NO_MUL, "PRQ2", (64, 1024, 1024, 8), 4096, True),
        # PRQ2 G32 needs staging: above the ReLU2 staged override, rejected.
        (
            MoEActivation.RELU2_NO_MUL,
            "PRQ2-G32",
            (240, 1024, 1536, 9),
            131073,
            "at most 131072",
        ),
    ],
)
def test_w2s_long_prefill_check_is_activation_specific(
    monkeypatch, layout, codec, shape, rows, ok
):
    import sys
    import types

    # The B12X staged shape tables as data (the pinned FlashInfer may predate them).
    tuning = types.ModuleType("b12x.moe.fused_moe._tuning")
    tuning._PRQ2_GATED_STAGED_SHAPES = frozenset(  # ty: ignore[missing-attribute]
        {(128, 2816, 704, 8)}
    )
    tuning._prq2_staged_prefill_geometry = (  # ty: ignore[missing-attribute]
        lambda e, h, i, k: (e, h, i, k) == (240, 1024, 1536, 9)
    )
    for name in ("b12x", "b12x.moe", "b12x.moe.fused_moe"):
        monkeypatch.setitem(
            sys.modules, name, sys.modules.get(name) or types.ModuleType(name)
        )
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe._tuning", tuning)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 1))
    e, h, i, top_k = shape
    runtime = object.__new__(prq.PrqMoERuntime)
    runtime.layout = prq.PRQ_MOE_LAYOUTS[layout]
    codec, _, g = codec.partition("-G")
    group = int(g or 128)
    recipe = prq.PrqRecipe(prq.PRQ_CODECS[codec], group, group)
    runtime.codec = recipe.codec
    runtime.staged_prefill_required = recipe.staged_prefill_required  # as __init__
    runtime.w2s, runtime.hidden, runtime.device = True, h, "cuda"
    runtime.experts = SimpleNamespace(
        plan=SimpleNamespace(
            geometry=SimpleNamespace(num_experts=e, intermediate_size=i),
            source=SimpleNamespace(prq2_group_size=group),
        )
    )
    if ok is True:
        runtime.check_long_prefill(top_k, rows)
    else:
        with pytest.raises(ValueError, match=ok):
            runtime.check_long_prefill(top_k, rows)


@pytest.mark.parametrize(
    "batched,seqs,model_len,graphs,rows",
    [
        (131080, 1, 4096, (), 4096),  # one 4096-token sequence: 4096 rows reachable
        (131080, 64, 131072, (), 131080),  # the token budget binds
        (8192, 256, 4096, (16384,), 16384),  # a graph size above the budget
    ],
)
def test_prefill_rows_is_the_reachable_call_size(
    batched, seqs, model_len, graphs, rows
):
    """The long-prefill check sees the reachable call size, not the allocation
    budget."""
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=batched,
            max_num_scheduled_tokens=None,
            max_num_seqs=seqs,
        ),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=None),
        model_config=SimpleNamespace(max_model_len=model_len),
    )
    assert prq._prefill_rows(config, graphs) == rows
