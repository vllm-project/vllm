# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ rows padded to whole scale groups: K not a multiple of G is
stored as Kp = ceil(K / G) * G (pad seeds decode to non-zero values). vLLM
loads the rows as stored and passes the logical K (dense) or I (routed FC2)
to B12X."""

from types import SimpleNamespace

import pytest
import torch

import tests.quantization.test_modelopt_prq_w2s as w2s_tests
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.quantization.test_modelopt_prq import _moe_config
from tests.quantization.test_modelopt_prq_input_scale import Stop, _dense_api
from tests.quantization.test_modelopt_prq_w2s import EXPERTS, SHARED, _moe_layer
from tests.quantization.test_modelopt_prq_weight_scale_2 import _record
from vllm.model_executor.layers.fused_moe import RoutedExperts

b12x_stub = w2s_tests.b12x_stub  # the W2-s tests' fixture

K, KP = 320, 384  # logical and stored widths at G128
_CODECS = pytest.mark.parametrize(
    "codec", list(prq.PRQ_CODECS.values()), ids=lambda c: c.quant_algo
)


def _pack_api(padding: bool):
    """A B12X dense API whose pack_weight takes the logical K or not."""
    if padding:

        def pack_weight(weight, scale=None, *, recipe=None, in_features=None):
            pass
    else:

        def pack_weight(weight, scale=None, *, recipe=None):
            pass

    return SimpleNamespace(is_supported=lambda: True, pack_weight=pack_weight)


def _tp(monkeypatch, rank, size):
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_rank", lambda: rank
    )
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: size
    )


def _seeds(shape):
    """Seed bytes with no zero byte, so a dropped pad would show."""
    return torch.randint(1, 256, shape, dtype=torch.uint8)


def _scales(shape):
    return torch.ones(shape).to(torch.float8_e4m3fn)


def _dense(codec, k=K, input_size=K, n=64, parallel="row", prefix=SHARED):
    method = prq.ModelOptPrqLinearMethod(prq.PrqRecipe(codec, 128, 128), prefix)
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        k,
        [n],
        input_size,
        n,
        torch.bfloat16,
        weight_loader=lambda param, w: getattr(
            param, f"load_{parallel}_parallel_weight"
        )(w),
    )
    return method, layer


@_CODECS
def test_dense_padded_rows_load_as_stored(b12x_stub, monkeypatch, codec):
    """K 320 is stored 384 wide: the loader takes the Kp-wide tensors (pad seeds
    included) and the runtime gets the stored bytes and the logical K."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    seen = _record(monkeypatch, "PrqLinearRuntime")
    _tp(monkeypatch, 0, 1)
    method, layer = _dense(codec)
    assert layer.weight.shape == (64, codec.seed_bytes(KP))
    assert layer.weight_scale.shape == (64, KP // 128)
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        layer.weight.weight_loader(layer.weight, _seeds((64, codec.seed_bytes(K))))
    seeds = _seeds((64, codec.seed_bytes(KP)))
    layer.weight.weight_loader(layer.weight, seeds)
    layer.weight_scale.weight_loader(layer.weight_scale, _scales((64, KP // 128)))
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    assert seen["in_features"] == K


def test_dense_runtime_passes_the_logical_k(monkeypatch):
    """Padded: pack_weight(in_features=K), plans for K inputs of Kp stored.
    Unpadded: today's call."""
    packs, queries = [], []
    api = _dense_api([])
    pack = api.pack_weight

    def pack_weight(seeds, scales, *, recipe=None, **kw):
        packs.append(kw)
        return pack(seeds, scales)

    api.pack_weight = pack_weight
    api.BlockscaledQuery = lambda **kw: queries.append(kw) or kw
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: api)
    args = (_seeds((64, KP // 4)), _scales((64, KP // 128)))
    kwargs = dict(capacity=64, graph_sizes=(), decode_capacity=8)
    runtime = prq.PrqLinearRuntime(*args, in_features=K, **kwargs)
    assert runtime.k == K and packs[-1] == {"in_features": K}
    assert {(q["in_features"], q["padded_in_features"]) for q in queries} == {(K, KP)}
    queries.clear()
    assert prq.PrqLinearRuntime(*args, **kwargs).k == KP
    assert packs[-1] == {}
    assert {(q["in_features"], q["padded_in_features"]) for q in queries} == {(KP, KP)}


def test_padding_needs_a_flashinfer_with_the_logical_size(b12x_stub, monkeypatch):
    """An older B12X (no pack_weight(in_features=)) loads unpadded layers and
    refuses padded ones, dense and routed."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(False))
    _tp(monkeypatch, 0, 1)
    _dense(prq.PRQ2, k=512, input_size=512)
    with pytest.raises(ValueError, match="takes the logical K"):
        _dense(prq.PRQ2)
    method = prq.ModelOptPrqMoEMethod(
        _moe_config(), prq.PrqRecipe(prq.PRQ2, 128, 128), EXPERTS
    )
    _moe_layer(method, hidden=256, inter=512)
    with pytest.raises(ValueError, match="takes the logical K"):
        _moe_layer(method, hidden=256, inter=K)


def test_dense_k_rule_checks_the_stored_width(b12x_stub, monkeypatch):
    """B12X needs the stored width Kp divisible by 64, not the logical K: K 96
    is stored 128 wide at G128 and loads; at G32 it is stored 96 wide and
    fails."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    _tp(monkeypatch, 0, 1)
    method, layer = _dense(prq.PRQ2, k=96, input_size=96)
    assert layer.weight.shape == (64, prq.PRQ2.seed_bytes(128))
    method = prq.ModelOptPrqLinearMethod(prq.PrqRecipe(prq.PRQ2, 32, 32), SHARED)
    with pytest.raises(ValueError, match="stored K divisible by 64"):
        method.create_weights(
            torch.nn.Module(), 96, [64], 96, 64, torch.bfloat16, weight_loader=None
        )


def test_dense_prefix_is_unique_in_the_forward_context(b12x_stub, monkeypatch):
    """A second PRQ layer under a prefix that the forward context already maps
    to another layer fails instead of replacing it."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    _tp(monkeypatch, 0, 1)
    _dense(prq.PRQ2, k=512, input_size=512)
    with pytest.raises(ValueError, match="Duplicate layer name"):
        _dense(prq.PRQ2, k=512, input_size=512)


@pytest.mark.parametrize("tp_rank", [0, 1])
def test_dense_tp_split_of_padded_k(b12x_stub, monkeypatch, tp_rank):
    """Column parallel (K not split): every rank stores the full padded row.
    Row parallel: a split must give whole groups, so a padded K is refused (the
    pad would fall inside a group of rank 0)."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    _tp(monkeypatch, tp_rank, 2)
    codec = prq.PRQ2
    _, layer = _dense(codec, n=32, parallel="column")
    for name, source in (
        ("weight", _seeds((64, codec.seed_bytes(KP)))),
        ("weight_scale", _scales((64, KP // 128))),
    ):
        param = getattr(layer, name)
        param.weight_loader(param, source)
        expected = source[tp_rank * 32 : (tp_rank + 1) * 32]
        assert torch.equal(param.view(torch.uint8), expected.view(torch.uint8))
    with pytest.raises(ValueError, match="whole scale groups of 128"):
        _dense(codec, k=K, input_size=2 * K)
    # An unpadded split on group boundaries still loads (another layer).
    _dense(codec, k=256, input_size=512, prefix=SHARED + "_b")


def test_routed_padded_fc2_rows_load_as_stored(b12x_stub, monkeypatch):
    """I 320 pads FC2 (w2) rows to 384; FC1 rows are I rows of H (never
    padded). The runtime gets the stored w2 bytes."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    seen = []

    def runtime(*args, **kwargs):
        seen.extend(args)
        raise Stop

    monkeypatch.setattr(prq, "PrqMoERuntime", runtime)
    codec, hidden = prq.PRQ2, 256
    method = prq.ModelOptPrqMoEMethod(
        _moe_config(), prq.PrqRecipe(codec, 128, 128), EXPERTS
    )
    layer = _moe_layer(method, hidden=hidden, inter=K)
    assert layer.w13_weight.shape == (2, K, codec.seed_bytes(hidden))
    assert layer.w2_weight.shape == (2, hidden, codec.seed_bytes(KP))
    assert layer.w2_weight_scale.shape == (2, hidden, KP // 128)
    sources = {}
    for expert in range(2):
        for proj, shape in (
            ("up", (K, codec.seed_bytes(hidden))),
            ("down", (hidden, codec.seed_bytes(KP))),
        ):
            sources[expert, proj] = _seeds(shape)
            groups = shape[1] * 4 // 128 if proj == "up" else KP // 128
            for suffix, tensor in (
                ("weight", sources[expert, proj]),
                ("weight_scale", _scales((shape[0], groups))),
            ):
                list(
                    RoutedExperts.load_weights(
                        layer, [(f"{expert}.{proj}_proj.{suffix}", tensor)]
                    )
                )
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    assert torch.equal(seen[2][1], sources[1, "down"])
    with pytest.raises(ValueError, match="invalid PRQ tensor"):
        layer.w2_weight.weight_loader(
            layer.w2_weight, _seeds((hidden, codec.seed_bytes(K))), "w", "w2", 0
        )


def test_routed_runtime_plans_the_logical_intermediate(monkeypatch):
    """B12X takes the stored w2 [E, H, Ip] and the logical I in MoEGeometry."""
    geometries = []

    def plan_weights(*, source, activation, geometry):
        geometries.append(geometry)
        raise Stop

    moe = SimpleNamespace(
        PRQ2Weights=lambda *args, **kw: None,
        PackedSource=lambda **kw: kw,
        ActivationSpec=lambda **kw: kw,
        MoEGeometry=lambda **kw: kw,
        plan_weights=plan_weights,
    )
    monkeypatch.setattr(prq, "get_b12x_fused_moe", lambda: moe)
    w13 = (_seeds((2, K, 256 // 4)), _scales((2, K, 2)))
    w2 = (_seeds((2, 256, KP // 4)), _scales((2, 256, KP // 128)))
    with pytest.raises(Stop):
        prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=8)
    assert geometries[-1] == {
        "num_experts": 2,
        "hidden_size": 256,
        "intermediate_size": K,
    }


def test_routed_tp_split_of_padded_intermediate(b12x_stub, monkeypatch):
    """FC2 splits I over TP: a per-rank I that is not whole groups is refused;
    H must stay a multiple of 128 (B12X never pads the FC1 input)."""
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _pack_api(True))
    recipe = prq.PrqRecipe(prq.PRQ2, 128, 128)
    method = prq.ModelOptPrqMoEMethod(_moe_config(2, 1), recipe, EXPERTS)
    with pytest.raises(ValueError, match="whole scale groups of 128"):
        _moe_layer(method, hidden=256, inter=K // 2)
    _moe_layer(method, hidden=256, inter=256)
    with pytest.raises(ValueError, match="must align to 128"):
        _moe_layer(method, hidden=320, inter=256)
