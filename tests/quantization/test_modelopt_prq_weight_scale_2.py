# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ per-tensor weight scales: optional float32 `weight_scale_2`
tensors that multiply the E4M3 group scales. The loader passes them to B12X
unchanged (no folding into the group scales); absent or all-1 values keep
today's call."""

import inspect

import pytest
import torch

import tests.quantization.test_modelopt_prq_w2s as w2s_tests
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.quantization.test_modelopt_prq_input_scale import (
    Stop,
    _dense_api,
    _runtime_moe,
)
from tests.quantization.test_modelopt_prq_w2s import (
    G128,
    SHARED,
    _moe_layer,
    _moe_method,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts

b12x_stub = w2s_tests.b12x_stub  # the W2-s tests' fixture


def _record(monkeypatch, name):
    """Replace the runtime class `name` with a stub that checks the call
    against the real signature, records the keywords and stops."""
    seen = {}
    real = getattr(prq, name)

    def runtime(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(prq, name, runtime)
    return seen


def _dense_layer(monkeypatch, method, shards=None):
    """A dense layer from the real create_weights (single rank); `shards`:
    the shard IDs of a fused layer."""
    import vllm.model_executor.parameter as parameter_module

    monkeypatch.setattr(parameter_module, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        parameter_module, "get_tensor_model_parallel_world_size", lambda: 1
    )
    layer = torch.nn.Module()
    if shards is not None:
        layer.shard_ids = shards
    method.create_weights(
        layer, 512, [256], 512, 256, torch.bfloat16, weight_loader=lambda *a: None
    )
    layer.weight_scale.data.copy_(torch.ones(256, 4).to(torch.float8_e4m3fn))
    return layer


def _dense_method():
    return prq.ModelOptPrqLinearMethod(G128, SHARED)


@pytest.mark.parametrize("value", [None, 1.0, 0.25])
def test_dense_weight_scale_2_reaches_the_runtime(b12x_stub, monkeypatch, value):
    """Absent and all-1 values load as None (today's call, bit-identical);
    other values reach the runtime as a float32 [1]."""
    seen = _record(monkeypatch, "PrqLinearRuntime")
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    method = _dense_method()
    layer = _dense_layer(monkeypatch, method, (0, 1))
    if value is not None:
        for shard in (0, 1):
            layer.weight_scale_2.weight_loader(
                layer.weight_scale_2, torch.tensor(value), shard
            )
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    s = seen["weight_scale_2"]
    if value in (None, 1.0):
        assert s is None
    else:
        assert s.dtype == torch.float32 and torch.equal(s, torch.tensor([value]))


def test_fused_dense_weight_scale_2_must_agree(b12x_stub, monkeypatch):
    layer = _dense_layer(monkeypatch, _dense_method(), ("q", "k", "v"))
    buffer = layer.weight_scale_2
    buffer.weight_loader(buffer, torch.tensor(0.5), "q")
    with pytest.raises(ValueError, match=f"{SHARED}.weight_scale_2.*not support"):
        buffer.weight_loader(buffer, torch.tensor(0.25), "k")
    with pytest.raises(ValueError, match="one float32"):
        buffer.weight_loader(buffer, torch.tensor(0.5, dtype=torch.bfloat16), "k")
    with pytest.raises(ValueError, match="finite and positive"):
        buffer.weight_loader(buffer, torch.tensor(0.0), "k")


def test_dense_runtime_passes_weight_scale_2(monkeypatch):
    """Absent: today's pack call and unit-scale plans. Present: B12X packs it
    and the plans name the packed weight's scale kind (B12X checks it)."""
    packs, queries = [], []
    api = _dense_api([])
    pack = api.pack_weight

    def pack_weight(seeds, scales, *, recipe=None, **kw):
        packs.append(kw)
        return pack(seeds, scales)

    api.pack_weight = pack_weight
    api.BlockscaledQuery = lambda **kw: queries.append(kw) or kw
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: api)
    args = (
        torch.zeros(64, 64, dtype=torch.uint8),
        torch.ones(64, 2).to(torch.float8_e4m3fn),
    )
    kwargs = dict(capacity=64, graph_sizes=(), decode_capacity=8)
    prq.PrqLinearRuntime(*args, **kwargs)
    assert packs[-1] == {}
    assert {q["global_scale_kind"] for q in queries} == {"none"}
    s = torch.tensor([0.25])
    queries.clear()
    prq.PrqLinearRuntime(*args, weight_scale_2=s, **kwargs)
    assert torch.equal(packs[-1]["weight_scale_2"], s)
    assert {q["global_scale_kind"] for q in queries} == {"multiplier"}
    with pytest.raises(ValueError, match="W2-s prefill globals yet"):
        prq.PrqLinearRuntime(
            *args, weight_scale_2=s, prefill_global=torch.tensor([1e-4]), **kwargs
        )


def _load(layer, values):
    """values: {(expert, proj): value}; checkpoint names through the real mapping."""
    for (expert, proj), value in values.items():
        loaded = list(
            RoutedExperts.load_weights(
                layer,
                [(f"{expert}.{proj}_proj.weight_scale_2", torch.tensor(value))],
            )
        )
        assert loaded == [
            "w2_weight_scale_2" if proj == "down" else "w13_weight_scale_2"
        ]


@pytest.mark.parametrize("present", [None, "ones", "values"])
def test_routed_weight_scale_2_reaches_the_runtime(b12x_stub, monkeypatch, present):
    seen = _record(monkeypatch, "PrqMoERuntime")
    method = _moe_method()
    layer = _moe_layer(method)
    names = {n for n, _ in layer.named_parameters()}
    assert "w13_weight_scale_2" not in names  # a buffer: old checkpoints load
    if present == "ones":
        _load(layer, {(e, p): 1.0 for e in range(2) for p in ("up", "down")})
    elif present == "values":
        _load(
            layer,
            {
                (e, p): (0.5 if p == "up" else 0.125) * (e + 1)
                for e in range(2)
                for p in ("up", "down")
            },
        )
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    if present == "values":
        s13, s2 = seen["weight_scales_2"]
        assert torch.equal(s13, torch.tensor([0.5, 1.0]))
        assert torch.equal(s2, torch.tensor([0.125, 0.25]))
    else:
        assert seen["weight_scales_2"] is None


def test_routed_weight_scale_2_needs_both_gemms_and_one_fc1_value(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    _load(layer, {(e, "up"): 0.5 for e in range(2)})
    with pytest.raises(ValueError, match="FC1 or FC2 only"):
        method._weight_scales_2(layer)
    layer = _moe_layer(method)
    _load(layer, {(0, "up"): 0.5})
    with pytest.raises(ValueError, match="every projection"):
        method._weight_scales_2(layer)
    # Gate and up of one expert share one FC1 value (B12X takes [E]).
    buffer = _moe_layer(method).w13_weight_scale_2
    name = f"{w2s_tests.EXPERTS}.0.w13_weight_scale_2"
    method.prefill_global_loader(buffer, torch.tensor(0.5), name, "w1", 0)
    with pytest.raises(ValueError, match="experts.0.w13_weight_scale_2.*not support"):
        method.prefill_global_loader(buffer, torch.tensor(0.25), name, "w3", 0)


def test_moe_runtime_passes_weight_scales_2(monkeypatch):
    fields = ("w13_weight_scale_2", "w2_weight_scale_2")
    seen = _runtime_moe(monkeypatch, fields)
    seeds = torch.zeros(2, 512, 64, dtype=torch.uint8)
    scales = torch.ones(2, 512, 2).to(torch.float8_e4m3fn)
    args = (seeds, scales, seeds, scales)
    kwargs = dict(graph_sizes=(), decode_capacity=8)
    s = (torch.tensor([0.5, 1.0]), torch.tensor([0.125, 0.25]))
    with pytest.raises(Stop):
        prq.PrqMoERuntime(*args, **kwargs)
    assert "w13_weight_scale_2" not in seen
    with pytest.raises(Stop):
        prq.PrqMoERuntime(*args, weight_scales_2=s, **kwargs)
    assert torch.equal(seen["w13_weight_scale_2"], s[0])
    assert torch.equal(seen["w2_weight_scale_2"], s[1])


def test_weight_scale_2_buffers_keep_a_name():
    """The name-based loaders find the buffers by their prq_name."""
    layer = torch.nn.Module()
    prq._prefill_global_buffer(
        layer, "weight_scale_2", (), prq._copy_prefill_global, (None,)
    )
    assert layer.weight_scale_2.prq_name == "weight_scale_2"
    assert torch.isnan(layer.weight_scale_2).all()


from tests.quantization.test_modelopt_prq import (  # noqa: E402
    _GPU_SKIP,
    _planes,
    _routes,
)


def _fold(scales, factor):
    """E4M3 group scales times a power of two per leading index (exact while
    the result stays normal)."""
    shape = (-1,) + (1,) * (scales.dim() - 1)
    return (scales.float() * factor.to(scales.device).reshape(shape)).to(scales.dtype)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("rows", [1, 300])  # A16 decode, A4 prefill
def test_prq_dense_weight_scale_2_matches_folded_scales(rows):
    """B12X applies weight_scale_2: the output matches the same weight with the
    value folded into the group scales (a power of two, so folding is exact)."""
    torch.manual_seed(0)
    n, k, device = 256, 512, "cuda"
    seeds, scales = _planes((), n, k, device)
    s = torch.tensor([4.0])
    kwargs = dict(capacity=512, graph_sizes=(), decode_capacity=32)
    plain, scaled, folded = (
        prq.PrqLinearRuntime(seeds, g, weight_scale_2=w, **kwargs)
        for g, w in ((scales, None), (scales, s), (_fold(scales[None], s)[0], None))
    )
    x = (torch.randn(rows, k, device=device) * 0.125).bfloat16()
    out = scaled(x).float()
    torch.testing.assert_close(out, folded(x).float(), atol=1e-3, rtol=1e-2)
    assert not torch.allclose(out, plain(x).float(), rtol=0.5)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("tokens,decode", [(1, True), (8, False), (129, False)])
def test_prq_moe_weight_scale_2_matches_folded_scales(monkeypatch, tokens, decode):
    """Routed PRQ2 with per-expert w13/w2 weight_scale_2 matches the experts with
    the values folded into their group scales, on A16 and A4 calls."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    s13, s2 = torch.tensor([2.0, 4.0, 2.0, 4.0]), torch.tensor([4.0, 2.0, 2.0, 4.0])
    capacity = 512 if decode else tokens - 1
    kwargs = dict(graph_sizes=(), decode_capacity=max(capacity, 1))
    scaled = prq.PrqMoERuntime(*w13, *w2, weight_scales_2=(s13, s2), **kwargs)
    folded = prq.PrqMoERuntime(
        w13[0], _fold(w13[1], s13), w2[0], _fold(w2[1], s2), **kwargs
    )
    x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
    ids, probs = _routes(tokens, experts, top_k, device)
    torch.testing.assert_close(
        scaled(x, probs, ids).float(),
        folded(x, probs, ids).float(),
        atol=1e-3,
        rtol=1e-2,
    )
    for r in (scaled, folded):
        r.close()
