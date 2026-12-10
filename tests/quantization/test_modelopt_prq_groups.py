# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ scale groups 32 and 16: recipe checks, weight shapes, the B12X
dense codec name per group, the synthetic converter, and the B12X runtimes on
GPU against a dequantized reference."""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.quantization.test_modelopt_prq import (
    _GPU_SKIP,
    EXPERTS,
    SHARED,
    _assert_rel_close,
    _b12x_dense_stub,
    _mixed_precision_config,
    _moe_config,
    _moe_reference,
    _nvfp4_dense,
    _prq2_reference,
    _recipe,
    b12x_stub,  # noqa: F401 (fixture)
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase


def _dense_api(calls):
    """The shared B12X dense stub (B12X's output rule enforced), recording the
    pack and plan recipes."""
    api = _b12x_dense_stub([])
    pack_weight, plan_regimes = api.pack_weight, api.plan_regimes

    def pack(seeds, scales, recipe):
        calls.append(("pack", recipe))
        packed = pack_weight(seeds, scales, recipe)
        group = packed.in_features // scales.shape[1]
        packed.codec = recipe if group == 128 else f"{recipe}_g{group}"
        return packed

    def plan(query, exact_m):
        calls.append(("plan", query.recipe))
        return plan_regimes(query, exact_m)

    api.pack_weight, api.plan_regimes = pack, plan
    return api


def _dense_runtime(monkeypatch, codec, group, n=256, k=512):
    calls = []
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _dense_api(calls))
    seeds = torch.zeros(n, codec.seed_bytes(k), dtype=torch.uint8)
    scales = torch.zeros(n, k // group, dtype=torch.float8_e4m3fn)
    prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=512,
        graph_sizes=(),
        decode_capacity=8,
    )
    return calls


@pytest.mark.parametrize("algo", prq.PRQ_QUANT_ALGOS)
def test_prq_dense_g128_plans_with_the_family_recipe(monkeypatch, algo):
    """G128 keeps the B12X recipe it had: pack and both plans use "prq<b>"."""
    codec = prq.PRQ_CODECS[algo]
    calls = _dense_runtime(monkeypatch, codec, 128)
    family = codec.dense_recipe
    assert calls == [("pack", family), ("plan", family), ("plan", family)]


def test_prq_dense_plans_use_the_packed_codec_name(monkeypatch):
    """pack_weight takes the family; the plans take the packed group codec."""
    calls = _dense_runtime(monkeypatch, prq.PRQ2, 32)
    assert calls == [("pack", "prq2"), ("plan", "prq2_g32"), ("plan", "prq2_g32")]


@pytest.mark.usefixtures("b12x_stub")
def test_prq_recipe_accepts_dense_only_groups(monkeypatch):
    """A group with a dense kernel but no routed kernel parses, loads on dense
    layers, and is rejected on routed experts."""
    codec = dataclasses.replace(
        prq.PRQ2, group_sizes=(128,), dense_group_sizes=(128, 32)
    )
    monkeypatch.setitem(prq.PRQ_CODECS, "PRQ2", codec)
    recipe = prq.prq_recipe(_recipe(32), SHARED)
    assert (recipe.codec, recipe.group_size, recipe.w2_group_size) == (codec, 32, 32)
    prq.ModelOptPrqLinearMethod(recipe, SHARED)
    with pytest.raises(ValueError, match="routed experts require group_size"):
        prq.ModelOptPrqMoEMethod(_moe_config(), recipe, EXPERTS)
    with pytest.raises(ValueError, match="unsupported PRQ2 recipe"):
        prq.prq_recipe(_recipe(16), SHARED)


# Routed and dense kernels: P1, P2 and P3 at G32/G16.
DENSE = [(algo, group) for algo in prq.PRQ_QUANT_ALGOS for group in (32, 16)]
ROUTED = DENSE


@pytest.mark.parametrize("algo,group", DENSE)
@pytest.mark.usefixtures("b12x_stub")
def test_prq_small_groups_set_dense_weight_shapes(monkeypatch, algo, group):
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    config = _mixed_precision_config({SHARED: _recipe(group, algo)})
    method = config.get_quant_method(MagicMock(spec=LinearBase), SHARED)
    assert isinstance(method, prq.ModelOptPrqLinearMethod)
    assert (method.codec, method.group_size) == (prq.PRQ_CODECS[algo], group)
    layer = torch.nn.Module()
    method.create_weights(
        layer, 512, [256], 512, 256, torch.bfloat16, weight_loader=lambda *a: None
    )
    assert layer.weight.shape == (256, prq.PRQ_CODECS[algo].seed_bytes(512))
    assert layer.weight_scale.shape == (256, 512 // group)


@pytest.mark.parametrize("algo,group", ROUTED)
@pytest.mark.usefixtures("b12x_stub")
def test_prq_small_groups_set_routed_weight_shapes(algo, group):
    config = _mixed_precision_config({EXPERTS: _recipe(group, algo)})
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    method = config.get_quant_method(experts, EXPERTS)
    recipe = method.recipe
    assert (recipe.codec, recipe.group_size, recipe.w2_group_size) == (
        prq.PRQ_CODECS[algo],
        group,
        group,
    )
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    method.create_weights(layer, 2, 1024, 512, torch.bfloat16)
    assert layer.w13_weight_scale.shape == (2, 512, 1024 // group)
    assert layer.w2_weight_scale.shape == (2, 1024, 512 // group)


@pytest.mark.parametrize("group", [32, 16])
def test_prq_small_group_fc2_keeps_the_fc1_group(group):
    with pytest.raises(ValueError, match="unsupported PRQ2 recipe"):
        prq.prq_recipe(_recipe(group) | {"moe_w2_group_size": 64}, EXPERTS)


@pytest.mark.parametrize("algo,group", ROUTED)
def test_prq_small_group_moe_source(algo, group):
    """B12X PackedSource: the group and, for P1/P3, the seed codec."""
    codec = prq.PRQ_CODECS[algo]
    moe = SimpleNamespace(PackedSource=lambda **kw: kw)
    extra = {} if codec is prq.PRQ2 else {"prq_codec": codec.b12x_codec}
    assert codec.moe_source(moe, group, group) == {
        "format": "prq2",
        "prq2_group_size": group,
        **extra,
    }


@pytest.mark.parametrize("tp_rank", [0, 1])
@pytest.mark.usefixtures("b12x_stub")
def test_prq2_g16_moe_loads_whole_fc2_groups_per_rank(tp_rank):
    """TP 2 splits FC2 K = I by rank; each rank keeps whole G16 scale groups."""
    hidden, inter, group = 256, 512, 16
    recipe = prq.prq_recipe(_recipe(group), EXPERTS)
    method = prq.ModelOptPrqMoEMethod(_moe_config(2, tp_rank), recipe, EXPERTS)
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    method.create_weights(layer, 2, hidden, inter // 2, torch.bfloat16)
    scales = torch.randn(hidden, inter // group).to(torch.float8_e4m3fn)
    method.weight_loader(layer.w2_weight_scale, scales, "down", "w2", 1)
    cols = inter // group // 2
    expected = scales[:, tp_rank * cols : (tp_rank + 1) * cols]
    assert torch.equal(
        layer.w2_weight_scale.data[1].view(torch.uint8), expected.view(torch.uint8)
    )


@pytest.mark.parametrize("w2s", [False, True])
@pytest.mark.parametrize("group,required", [(128, False), (32, True), (16, True)])
def test_prq2_small_group_prefill_needs_a_staged_geometry(
    monkeypatch, group, required, w2s
):
    """Above 128 tokens B12X runs G32/G16 only in the staged kernels: a geometry
    they do not admit fails at load with a clear error; G128 keeps the default
    plan."""
    import sys

    tuning = SimpleNamespace(_prq2_staged_prefill_geometry=lambda *args: False)
    for name in ("b12x", "b12x.moe", "b12x.moe.fused_moe"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe._tuning", tuning)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
    # B12X stub: plans keep their source and geometry; both handles share weights.
    shared = SimpleNamespace(
        **dict.fromkeys(
            ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale"), torch.empty(1)
        )
    )
    moe = SimpleNamespace(
        PRQ2Weights=lambda **kw: kw,
        PackedSource=lambda **kw: SimpleNamespace(**kw),
        ActivationSpec=lambda **kw: kw,
        MoEGeometry=lambda **kw: SimpleNamespace(**kw),
        plan_weights=lambda source, activation, geometry: SimpleNamespace(
            source=source, geometry=geometry
        ),
        prepare_weights=lambda plan, weights: SimpleNamespace(plan=plan, _impl=shared),
    )
    monkeypatch.setattr(prq, "get_b12x_fused_moe", lambda: moe)
    experts, hidden, inter = 8, 1024, 1536
    recipe = prq.prq_recipe(_recipe(group), EXPERTS)
    seeds = torch.uint8
    runtime = prq.PrqMoERuntime(
        torch.zeros(experts, inter, prq.PRQ2.seed_bytes(hidden), dtype=seeds),
        torch.zeros(experts, inter, hidden // group, dtype=torch.float8_e4m3fn),
        torch.zeros(experts, hidden, prq.PRQ2.seed_bytes(inter), dtype=seeds),
        torch.zeros(experts, hidden, inter // group, dtype=torch.float8_e4m3fn),
        recipe=recipe,
        graph_sizes=(),
        decode_capacity=8,
        # W2-s prefill globals do not change the staging rule.
        prefill_globals=(torch.ones(experts), torch.ones(experts)) if w2s else None,
    )
    assert runtime.staged_prefill_required is required
    assert runtime._staged_prefill_config(129, 2) is None
    runtime.check_long_prefill(2, 128)  # no call above 128 rows: no check
    if required:
        with pytest.raises(
            ValueError, match=f"PRQ2 with group_size {group}: prefill above 128"
        ):
            runtime.check_long_prefill(2, 2048)
        # A staged geometry: 131072 rows pass, one more exceeds the row limit.
        monkeypatch.setattr(tuning, "_prq2_staged_prefill_geometry", lambda *args: True)
        runtime.check_long_prefill(2, 131072)
        with pytest.raises(ValueError, match="at most 131072"):
            runtime.check_long_prefill(2, 131073)
    else:
        runtime.check_long_prefill(2, 2048)


# GPU (SM12x with B12X): small-group runtimes against a dequantized reference.


def _vector_dequant(codec, seeds, scales, group):
    """Vectorized B12X reference: eight E2M1 nibbles per expanded seed word,
    times the signed group scale (b12x decode is per seed in Python)."""
    from b12x._lib.prq_codec import E2M1_VALUES, expand_words

    words = expand_words(codec, seeds)
    nibbles = (words.unsqueeze(-1) >> (4 * torch.arange(8, device=seeds.device))) & 15
    values = torch.tensor(E2M1_VALUES, device=seeds.device)[nibbles.flatten(-2)]
    return values * scales.float().repeat_interleave(group, dim=-1)


def _weights(codec, lead, rows, k, group, device="cuda"):
    """Random seeds (every bit pattern is valid), signed scales, and the
    dequantized FP32 reference."""
    halves = 2 if codec.seed_dtype == torch.int32 else 1
    columns = codec.seed_columns(k) * halves
    seeds = torch.randint(0, 65536, (*lead, rows, columns), dtype=torch.int32)
    seeds = seeds.to(torch.uint16)
    if halves == 2:
        seeds = seeds.view(torch.int32)
    signs = torch.randint(0, 2, (*lead, rows, k // group)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    decode, codecs = _prq2_reference()
    if lead:
        b12x_codec = codecs[codec.b12x_codec]
        reference = _vector_dequant(
            b12x_codec, seeds.to(device), scales.to(device), group
        )
        # The vectorized reference equals the B12X one.
        expected = decode(b12x_codec, seeds[0, :2], scales[0, :2], group)
        torch.testing.assert_close(reference[0, :2].cpu(), expected, atol=0, rtol=0)
    else:
        reference = decode(codecs[codec.b12x_codec], seeds, scales, group)
    # B12X takes the seed bytes.
    return seeds.view(torch.uint8).to(device), scales.to(device), reference.to(device)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group", DENSE)
@pytest.mark.parametrize("rows,decode", [(1, True), (32, True), (300, False)])
def test_prq_small_group_dense_matches_dequantized_reference(algo, group, rows, decode):
    """Decode rows run A16 and prefill rows run A4 at G32/G16."""
    torch.manual_seed(0)
    n, k = 512, 1024
    codec = prq.PRQ_CODECS[algo]
    seeds, scales, weight = _weights(codec, (), n, k, group)
    # P1: pass the default codebook (dual32, or the test override B12X_PRQ1_PRNG
    # that the reference uses) explicitly; B12X then names it in the codec.
    book = None
    if codec.dense_recipe == "prq1":
        from b12x._lib.prq_codec import p1_default_codebook

        book = p1_default_codebook()
    runtime = prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=512,
        graph_sizes=(),
        decode_capacity=32,
        codebook=book,
    )
    assert runtime.packed.codec == f"{codec.dense_recipe}_g{group}" + (
        f"_{book}" if book else ""
    )
    x = (torch.randn(rows, k, device="cuda") * 0.125).bfloat16()
    quant = (lambda t: t.float()) if decode else _nvfp4_dense
    _assert_rel_close(runtime(x).float(), quant(x) @ weight.T)


# A Nemotron-H MoE geometry (latent 1024, top-k 9) that the staged prefill admits.
EXPERTS_N, HIDDEN, INTER, TOP_K = 256, 1024, 1280, 9


@pytest.fixture(scope="module")
def _routed_weights():
    cache = {}

    def get(algo, group):
        if (algo, group) not in cache:
            cache.clear()  # one weight set at a time (about 2.7 GB)
            codec = prq.PRQ_CODECS[algo]
            torch.manual_seed(group)
            cache[algo, group] = (
                _weights(codec, (EXPERTS_N,), INTER, HIDDEN, group),
                _weights(codec, (EXPERTS_N,), HIDDEN, INTER, group),
            )
        return cache[algo, group]

    return get


@_GPU_SKIP
@torch.inference_mode()
# Token cases vary fastest, so the four of them share one routed weight set.
@pytest.mark.parametrize(
    "tokens,decode", [(1, True), (64, True), (8, False), (129, False)]
)
@pytest.mark.parametrize("algo,group", ROUTED)
def test_prq_small_group_moe_matches_dequantized_reference(
    _routed_weights, algo, group, tokens, decode
):
    """Decode-size calls run W2A16 on the A4 planes; longer calls run W2A4
    (the staged kernels at 129 rows)."""
    from tests.quantization.test_modelopt_prq import _routes

    (*w13, up), (*w2, down) = _routed_weights(algo, group)
    runtime = prq.PrqMoERuntime(
        *w13,
        *w2,
        recipe=prq.PrqRecipe(prq.PRQ_CODECS[algo], group, group),
        graph_sizes=(),
        decode_capacity=64 if decode else tokens - 1,
    )
    try:
        if tokens > 128 and torch.cuda.get_device_capability() != (12, 1):
            # The staged kernels (the only G32/G16 A4 path above 128 tokens) are SM121.
            with pytest.raises(ValueError, match="needs a B12X staged geometry"):
                runtime.check_long_prefill(TOP_K, tokens)
            return
        torch.manual_seed(tokens)
        x = (torch.randn(tokens, HIDDEN, device="cuda") * 0.125).bfloat16()
        ids, probs = _routes(tokens, EXPERTS_N, TOP_K, "cuda")
        out = runtime(x, probs, ids).float()
        key = runtime.execution_key
        assert key is not None and key[3] is decode
        reference = _moe_reference(x, probs, ids, up, down, not decode)
        _assert_rel_close(out, reference)
    finally:
        runtime.close()
