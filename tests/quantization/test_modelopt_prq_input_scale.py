# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ static A4 input scales: optional `input_scale` tensors
(A_x / 2688, one value per layer projection) that make B12X quantize prefill
rows with the multiplier 1 / input_scale."""

import inspect
from types import SimpleNamespace

import pytest
import torch

import tests.quantization.test_modelopt_prq_w2s as w2s_tests
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.quantization.test_modelopt_prq_w2s import (
    G128,
    SHARED,
    _moe_layer,
    _moe_method,
)
from vllm.model_executor.layers.fused_moe import RoutedExperts

b12x_stub = w2s_tests.b12x_stub  # the W2-s tests' fixture


class Stop(Exception):
    pass


def _load(layer, values):
    """values: {(expert, proj): value}; checkpoint names through the real mapping."""
    for (expert, proj), value in values.items():
        loaded = list(
            RoutedExperts.load_weights(
                layer, [(f"{expert}.{proj}_proj.input_scale", torch.tensor(value))]
            )
        )
        assert loaded == ["w2_input_scale" if proj == "down" else "w13_input_scale"]


def test_routed_input_scales_one_per_layer_projection(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    names = {n for n, _ in layer.named_parameters()}
    assert "w13_input_scale" not in names and "w2_input_scale" not in names
    _load(
        layer,
        {
            (e, p): (4e-3 if p == "up" else 1.5e-2)
            for e in range(2)
            for p in ("up", "down")
        },
    )
    s13, s2 = method._input_scales(layer)
    assert torch.equal(s13, torch.tensor([4e-3])) and torch.equal(
        s2, torch.tensor([1.5e-2])
    )
    assert not hasattr(layer, "w13_input_scale") and not hasattr(
        layer, "w2_input_scale"
    )
    # Absent: None (today's unit global).
    assert method._input_scales(_moe_layer(method)) is None


def test_routed_input_scales_must_match_within_a_layer(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    _load(
        layer, {(0, "up"): 4e-3, (1, "up"): 5e-3, (0, "down"): 1e-2, (1, "down"): 1e-2}
    )
    with pytest.raises(ValueError, match="differ within the layer"):
        method._input_scales(layer)


def test_routed_input_scales_need_every_expert_and_both_gemms(b12x_stub):
    method = _moe_method()
    layer = _moe_layer(method)
    _load(layer, {(0, "up"): 4e-3})
    with pytest.raises(ValueError, match="every projection"):
        method._input_scales(layer)
    layer = _moe_layer(method)
    _load(layer, {(0, "up"): 4e-3, (1, "up"): 4e-3})
    with pytest.raises(ValueError, match="FC1 or FC2 only"):
        method._input_scales(layer)


@pytest.mark.parametrize("present", [False, True])
def test_routed_input_scales_reach_the_runtime(b12x_stub, monkeypatch, present):
    seen = {}
    real = prq.PrqMoERuntime

    def runtime(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(prq, "PrqMoERuntime", runtime)
    method = _moe_method()
    layer = _moe_layer(method)
    if present:
        _load(layer, {(e, p): 2e-3 for e in range(2) for p in ("up", "down")})
    with pytest.raises(Stop):
        method.process_weights_after_loading(layer)
    if present:
        s13, s2 = seen["input_scales"]
        assert torch.equal(s13, torch.tensor([2e-3])) and torch.equal(s2, s13)
    else:
        assert seen["input_scales"] is None


def _runtime_moe(monkeypatch, fields):
    """PrqMoERuntime up to PRQ2Weights, with a B12X stub whose PRQ2Weights
    takes `fields`; returns the keywords it received."""
    seen = {}

    def weights(w13_seeds, w13_scales, w2_seeds, w2_scales, **kw):
        unknown = set(kw) - set(fields)
        if unknown:
            raise TypeError(f"unexpected {unknown}")
        seen.update(kw)
        raise Stop

    params = [
        inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None)
        for n in fields
    ]
    weights.__signature__ = inspect.Signature(  # ty: ignore[missing-attribute]
        [
            inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            for n in ("w13_seeds", "w13_scales", "w2_seeds", "w2_scales")
        ]
        + params
    )
    monkeypatch.setattr(
        prq, "get_b12x_fused_moe", lambda: SimpleNamespace(PRQ2Weights=weights)
    )
    return seen


@pytest.mark.parametrize("supported", [False, True])
def test_moe_runtime_passes_or_refuses_static_scales(monkeypatch, supported):
    fields = ("w13_prefill_global", "w2_prefill_global") + (
        ("w13_input_scale", "w2_input_scale") if supported else ()
    )
    seen = _runtime_moe(monkeypatch, fields)
    seeds = torch.zeros(2, 512, 64, dtype=torch.uint8)
    scales = torch.ones(2, 512, 2).to(torch.float8_e4m3fn)
    args = (seeds, scales, seeds, scales)
    kwargs = dict(graph_sizes=(), decode_capacity=8)
    s = (torch.tensor([2e-3]), torch.tensor([3e-3]))
    # Without input scales the call is today's (no new keyword), on any B12X.
    with pytest.raises(Stop):
        prq.PrqMoERuntime(*args, **kwargs)
    assert "w13_input_scale" not in seen
    if supported:
        with pytest.raises(Stop):
            prq.PrqMoERuntime(*args, input_scales=s, **kwargs)
        assert seen["w13_input_scale"] is s[0] and seen["w2_input_scale"] is s[1]
    else:
        with pytest.raises(ValueError, match="this FlashInfer build does not"):
            prq.PrqMoERuntime(*args, input_scales=s, **kwargs)


def _dense_api(calls):
    def mm(x, packed, out, *, plan, bias=None, **options):
        calls.append(("mm", plan, options))
        return out

    return SimpleNamespace(
        pack_weight=lambda seeds, scales, **kw: SimpleNamespace(
            codec="prq2",
            in_features=256,
            out_features=seeds.shape[0],
            values=seeds,
            metadata=scales,
        ),
        plan_regimes=lambda query, exact_m: query["activation_mode"],
        BlockscaledQuery=lambda **kw: kw,
        workspace_size=lambda plan: 0,
        mm=mm,
    )


@pytest.mark.parametrize("value", [None, 4e-3])
def test_dense_runtime_activation_multiplier(monkeypatch, value):
    calls = []
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: _dense_api(calls))
    runtime = prq.PrqLinearRuntime(
        torch.zeros(64, 64, dtype=torch.uint8),
        torch.ones(64, 2).to(torch.float8_e4m3fn),
        capacity=64,
        graph_sizes=(),
        decode_capacity=8,
        input_scale=None if value is None else torch.tensor([value]),
    )
    expected = torch.ones(1) if value is None else 1.0 / torch.tensor([value])
    assert torch.equal(runtime.activation_scale, expected)
    assert runtime.static_input is (value is not None)
    x = torch.zeros(4, 256, dtype=torch.bfloat16)
    runtime._run(x, None, False)  # A4: the multiplier
    runtime._run(x, None, True)  # A16: no activation scale
    assert torch.equal(calls[0][2]["activation_global_scale"], expected)
    assert "activation_global_scale" not in calls[1][2]


def test_dense_input_scale_reaches_the_runtime_and_shards_agree(b12x_stub, monkeypatch):
    seen = {}
    real = prq.PrqLinearRuntime

    def runtime(*args, **kwargs):
        inspect.signature(real).bind(*args, **kwargs)
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(prq, "PrqLinearRuntime", runtime)
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    method.graph_sizes, method.decode_capacity, method.decode_query = (), 8, 1
    for value in (None, 3e-3):
        layer = torch.nn.Module()
        layer.weight = torch.nn.Parameter(
            torch.zeros(256, 128, dtype=torch.uint8), requires_grad=False
        )
        layer.weight_scale = torch.nn.Parameter(
            torch.ones(256, 4).to(torch.float8_e4m3fn), requires_grad=False
        )
        prq._prefill_global_buffer(
            layer, "prefill_global", (), prq._copy_prefill_global, (None,)
        )
        for name in ("input_scale", "weight_scale_2"):
            prq._prefill_global_buffer(
                layer, name, (), prq._copy_prefill_global, (0, 1)
            )
        if value is not None:
            for shard in (0, 1):
                layer.input_scale.weight_loader(
                    layer.input_scale, torch.tensor(value), shard
                )
        seen.clear()
        with pytest.raises(Stop):
            method.process_weights_after_loading(layer)
        s = seen["input_scale"]
        assert (s is None) if value is None else torch.equal(s, torch.tensor([value]))
    layer = torch.nn.Module()
    prq._prefill_global_buffer(
        layer, "input_scale", (), prq._copy_prefill_global, (0, 1)
    )
    layer.input_scale.weight_loader(layer.input_scale, torch.tensor(3e-3), 0)
    with pytest.raises(ValueError, match="different static input scales"):
        layer.input_scale.weight_loader(layer.input_scale, torch.tensor(4e-3), 1)


def test_input_scale_with_an_infinite_reciprocal_is_refused(b12x_stub):
    layer = torch.nn.Module()
    prq._prefill_global_buffer(
        layer, "input_scale", (), prq._copy_prefill_global, (None,)
    )
    layer.input_scale.weight_loader(layer.input_scale, torch.tensor(1e-39))
    with pytest.raises(ValueError, match="not a finite float32"):
        prq._loaded_input_scale(layer.input_scale, SHARED)


def test_moe_source_declares_static_input():
    calls = []
    moe = SimpleNamespace(PackedSource=lambda **kw: calls.append(kw))
    prq.PRQ2.moe_source(moe, 128, 128)
    prq.PRQ2.moe_source(moe, 128, 128, static_input=True)
    assert "prq_static_input" not in calls[0]
    assert calls[1]["prq_static_input"] is True


from tests.quantization.test_modelopt_prq import (  # noqa: E402
    _GPU_SKIP,
    _assert_rel_close,
    _dequant,
    _nvfp4_round_trip,
    _planes,
    _routes,
)


def _static_quant(gs, divide=True):
    """B12X NVFP4 activation values with the multiplier gs (1 / input_scale)."""
    return lambda t: _nvfp4_round_trip(t.float() * gs, divide) / gs


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("rows,decode", [(1, True), (300, False)])
def test_prq_dense_static_scale_matches_reference(rows, decode):
    """Dense PRQ2 with input_scale: A4 rows match the dequantized weight times
    the activation quantized with 1 / input_scale; A16 rows are unchanged."""
    torch.manual_seed(0)
    n, k, device = 256, 512, "cuda"
    seeds, scales = _planes((), n, k, device)
    # Multiplier 1/8: block scales of these inputs fall into the E4M3 subnormal
    # range, so the static and the unit references differ clearly.
    s = torch.tensor([8.0])
    runtimes = [
        prq.PrqLinearRuntime(
            seeds,
            scales,
            capacity=512,
            graph_sizes=(),
            decode_capacity=32,
            input_scale=scale,
        )
        for scale in (None, s)
    ]
    x = (torch.randn(rows, k, device=device) * 0.125).bfloat16()
    unit_out, static_out = (r(x).float() for r in runtimes)
    weight = _dequant(seeds, scales)
    if decode:
        _assert_rel_close(static_out, x.float() @ weight.T)
        assert torch.equal(static_out, unit_out)
    else:
        static_ref = _static_quant(1 / 8.0, divide=False)(x) @ weight.T
        unit_ref = _static_quant(1.0, divide=False)(x) @ weight.T

        def rel(a, b):
            return ((a - b).norm() / b.norm()).item()

        assert rel(unit_ref, static_ref) > 0.05  # the scales are distinguishable
        assert rel(static_out, static_ref) < 0.2 * rel(static_out, unit_ref)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("tokens,decode", [(1, True), (8, False), (129, False)])
def test_prq_moe_static_scale_matches_reference(tokens, decode):
    """Routed PRQ2 with w13/w2 input scales: A4 calls match a reference that
    quantizes the input with 1 / s1 and the intermediate with 1 / s2; A16 calls
    are unchanged."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k, device = 4, 512, 256, 2, "cuda"
    w13 = _planes((experts,), inter, hidden, device)
    w2 = _planes((experts,), hidden, inter, device)
    capacity = 512 if decode else tokens - 1
    scales = (torch.tensor([8.0]), torch.tensor([4.0]))  # multipliers 1/8 and 1/4
    runtimes = [
        prq.PrqMoERuntime(
            *w13,
            *w2,
            graph_sizes=(),
            decode_capacity=max(capacity, 1),
            input_scales=pair,
        )
        for pair in (None, scales)
    ]
    x = (torch.randn(tokens, hidden, device=device) * 0.125).bfloat16()
    ids, probs = _routes(tokens, experts, top_k, device)
    unit_out, static_out = (r(x, probs, ids).float() for r in runtimes)
    up, down = _dequant(*w13), _dequant(*w2)

    def reference(gs1, gs2):
        q1 = (lambda t: t.float()) if decode else _static_quant(gs1)
        q2 = (lambda t: t.float()) if decode else _static_quant(gs2)
        out = torch.zeros(x.shape, device=device)
        for t in range(tokens):
            for slot in range(top_k):
                e = ids[t, slot]
                h = torch.relu(q1(x[t]) @ up[e].T) ** 2
                out[t] += probs[t, slot] * (q2(h.bfloat16()) @ down[e].T)
        return out

    static_ref = reference(1 / 8.0, 1 / 4.0)
    if decode:
        _assert_rel_close(static_out, static_ref)
        assert torch.equal(static_out, unit_out)
    else:
        unit_ref = reference(1.0, 1.0)
        fc2_unit_ref = reference(1 / 8.0, 1.0)  # a runtime that ignored the FC2 scale

        def rel(a, b):
            return ((a - b).norm() / b.norm()).item()

        for other in (unit_ref, fc2_unit_ref):
            assert rel(other, static_ref) > 0.02  # the scales are distinguishable
            assert rel(static_out, static_ref) < 0.2 * rel(static_out, other)
    for r in runtimes:
        r.close()


@_GPU_SKIP
@torch.inference_mode()
def test_prq_dense_w2s_global_changes_prefill_only():
    """A real dense runtime with a W2-s prefill global: A4 rows match the W2-s weight
    (block scale T_G[|g|] with global G), not the W1 weight; A16 rows are unchanged."""
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table

    torch.manual_seed(0)
    n, k, device = 256, 512, "cuda"
    seeds, scales = _planes((), n, k, device)
    a_w = (6.0 * scales.float().abs().max() * 2.1).reshape(1).bfloat16().cpu()
    g = w2s_global(a_w)
    runtimes = [
        prq.PrqLinearRuntime(
            seeds,
            scales,
            capacity=512,
            graph_sizes=(),
            decode_capacity=32,
            prefill_global=pg,
        )
        for pg in (None, g)
    ]
    w1 = _dequant(seeds, scales)
    # W2-s weight: each 128-group's |g| replaced by e4m3(T_G[|g|]) * G.
    gbyte = scales.view(torch.uint8) & 0x7F
    mapped = (
        w2s_scale_table(g)[0].to(device)[gbyte.long()].view(torch.float8_e4m3fn).float()
    )
    gabs = scales.float().abs()
    factor = torch.where(gabs > 0, mapped * g.to(device) / gabs, 0.0)
    w2s = w1 * factor.repeat_interleave(128, dim=1)

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    x = (torch.randn(300, k, device=device) * 0.125).bfloat16()
    from tests.quantization.test_modelopt_prq import _nvfp4_dense

    a4 = runtimes[1](x).float()
    w2s_ref, w1_ref = _nvfp4_dense(x) @ w2s.T, _nvfp4_dense(x) @ w1.T
    assert rel(w1_ref, w2s_ref) > 0.002  # the W2-s scales are distinguishable
    assert rel(a4, w2s_ref) < 0.5 * rel(a4, w1_ref)
    decode = x[:4]
    assert torch.equal(
        runtimes[0](decode), runtimes[1](decode)
    )  # A16 rows (decode size)


def _scale_buffer(module, path, name, shape, shards, loader=prq._copy_prefill_global):
    """An optional PRQ scale buffer at `path`, as create_weights registers it."""
    target = module
    for part in path.split("."):
        if not hasattr(target, part):
            target.add_module(part, torch.nn.Module())
        target = getattr(target, part)
    prq._prefill_global_buffer(target, name, shape, loader, shards)
    return getattr(target, name)


@pytest.mark.parametrize("value", [None, 4e-3])
def test_dense_producer_path_only_without_a_static_scale(b12x_stub, monkeypatch, value):
    """The real runtime (B12X stubbed) on a scale loaded through the layer: a
    static-scale layer quantizes its own BF16 input; without one, NVFP4
    producers feed it with the unit multiplier, as before."""
    calls = []
    api = _dense_api(calls)
    api.is_supported = lambda: True

    def mm_nvfp4_input(
        values, scales, packed, *, plan, out=None, activation_global_scale=None
    ):
        return None  # a B12X entry that takes a multiplier: still not used

    api.mm_nvfp4_input = mm_nvfp4_input
    monkeypatch.setattr(prq, "get_b12x_blockscaled", lambda: api)
    monkeypatch.setattr(prq, "_token_capacity", lambda config, sizes: 8)
    b12x_stub.scheduler_config = SimpleNamespace(max_num_seqs=4)
    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    method.graph_sizes, method.decode_capacity, method.decode_query = (), 8, 1
    method.decode_bound = None  # host split rule (no engine)
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.zeros(256, 64, dtype=torch.uint8), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(
        torch.ones(256, 2).to(torch.float8_e4m3fn), requires_grad=False
    )
    for name in ("prefill_global", "input_scale", "weight_scale_2"):
        prq._prefill_global_buffer(layer, name, (), prq._copy_prefill_global, (None,))
    if value is not None:
        layer.input_scale.weight_loader(layer.input_scale, torch.tensor(value))
    method.process_weights_after_loading(layer)
    runtime = method.runtime
    assert runtime.static_input is (value is not None)
    assert hasattr(layer, "input_global_scale_inv") is (value is None)
    assert hasattr(layer, "input_quant_key_for_step") is (value is None)
    assert layer.weight.shape == (0, 128)  # kept for both (LoRA reads its device)
    if value is None:
        assert torch.equal(layer.input_global_scale_inv, torch.ones(1))
    else:
        assert torch.equal(runtime.activation_scale, 1.0 / torch.tensor([value]))
        x = SimpleNamespace(
            data=torch.zeros(3, 128, dtype=torch.uint8),
            scale=torch.zeros(1),
            unquantized=None,
            orig_shape=(3, 256),
        )
        runtime._split = lambda rows: (0, None)
        with pytest.raises(RuntimeError, match="take BF16 input"):
            runtime.call_nvfp4_input(x)


def test_static_scale_layer_uses_the_unquantized_rows(b12x_stub, monkeypatch):
    """A producer-quantized activation that still reaches a static-scale layer
    runs on its BF16 rows: the layer quantizes with its own multiplier."""
    from vllm.model_executor.layers.fusion.quant_activation import (
        QuantizedActivation,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kNvfp4Dynamic,
    )

    seen = []

    class Runtime:
        static_input = True

        def __call__(self, x, bias=None):
            seen.append(x)
            return x

    method = prq.ModelOptPrqLinearMethod(G128, SHARED)
    method.runtime, method.breakable = Runtime(), False
    rows = torch.ones(3, 256, dtype=torch.bfloat16)
    x = QuantizedActivation(
        data=torch.zeros(3, 128, dtype=torch.uint8),
        scale=torch.zeros(1),
        orig_dtype=torch.bfloat16,
        orig_shape=rows.shape,
        quant_key=kNvfp4Dynamic,
        unquantized=rows,
    )
    method.apply(torch.nn.Module(), x)
    assert len(seen) == 1 and torch.equal(seen[0], rows)


def test_nemotron_h_mtp_loader_loads_prq_scale_buffers(b12x_stub, monkeypatch):
    """NemotronH MTP looks weights up by name: PRQ scale buffers (dense and routed,
    with the real loaders and expert mapping) receive the checkpoint values."""
    import vllm.model_executor.layers.linear as linear_module
    import vllm.model_executor.parameter as parameter_module
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.models.nemotron_h.common.mtp import NemotronHMTP

    # One rank without a TP group.
    for module in (linear_module, parameter_module):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)

    class Fake(torch.nn.Module):
        load_weights = NemotronHMTP.load_weights
        is_unused_checkpoint_weight = NemotronHMTP.is_unused_checkpoint_weight

    model = Fake()
    model.config = SimpleNamespace(n_routed_experts=2, model_type="nemotron_h")
    model.num_redundant_experts = 0
    model.masked_embedding = None
    dense = _scale_buffer(
        model, "model.layers.0.mixer.shared_experts.up_proj", "input_scale", (), (None,)
    )
    routed = _scale_buffer(
        model,
        "model.layers.0.mixer.experts.routed_experts",
        "w13_input_scale",
        (2,),
        ("w1",),
        _moe_method().prefill_global_loader,
    )
    # A fused checkpoint qkv_proj (a real QKVParallelLinear, one rank): its weight
    # loads whole, split into the Q, K and V rows by the layer's own loader.
    model.get_submodule("model.layers").add_module("1", torch.nn.Module())
    mixer = torch.nn.Module()
    model.get_submodule("model.layers.1").add_module("mixer", mixer)
    mixer.qkv_proj = QKVParallelLinear(
        16, 4, 2, 1, bias=False, params_dtype=torch.float32, disable_tp=True
    )
    qkv = _scale_buffer(
        model, "model.layers.1.mixer.qkv_proj", "input_scale", (), ("q", "k", "v")
    )
    fused = torch.arange(16 * 16, dtype=torch.float32).reshape(16, 16)
    loaded = model.load_weights(
        [
            ("mtp.layers.1.mixer.qkv_proj.weight", fused),
            ("mtp.layers.1.mixer.qkv_proj.input_scale", torch.tensor(3e-3)),
            (
                "mtp.layers.0.mixer.shared_experts.up_proj.input_scale",
                torch.tensor(4e-3),
            ),
            ("mtp.layers.0.mixer.experts.0.up_proj.input_scale", torch.tensor(5e-3)),
            ("mtp.layers.0.mixer.experts.1.up_proj.input_scale", torch.tensor(6e-3)),
        ]
    )
    assert "model.layers.0.mixer.shared_experts.up_proj.input_scale" in loaded
    assert torch.equal(prq._loaded_input_scale(dense, "x"), torch.tensor([4e-3]))
    assert "model.layers.0.mixer.experts.routed_experts.w13_input_scale" in loaded
    assert torch.equal(routed.data, torch.tensor([5e-3, 6e-3]))
    assert routed.w2s_loaded == {("w1", 0), ("w1", 1)}
    # A fused QKV scale loads by its exact name (the "v_proj" stacked mapping
    # would otherwise claim it).
    assert "model.layers.1.mixer.qkv_proj.input_scale" in loaded
    assert torch.equal(prq._loaded_input_scale(qkv, "x"), torch.tensor([3e-3]))
    assert "model.layers.1.mixer.qkv_proj.weight" in loaded
    assert torch.equal(mixer.qkv_proj.weight, fused)  # Q, K, V rows in place


def test_mimo_v2_mtp_loader_loads_fused_qkv_scale(b12x_stub, monkeypatch):
    """MiMoV2 MTP: a scalar PRQ scale of the fused qkv_proj loads through its own
    loader, not through the TP-chunked fused QKV path."""
    import vllm.model_executor.models.mimo_v2_mtp as mimo_v2_mtp

    monkeypatch.setattr(mimo_v2_mtp, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mimo_v2_mtp, "get_tensor_model_parallel_world_size", lambda: 1)

    class Fake(torch.nn.Module):
        load_weights = mimo_v2_mtp.MiMoV2MTP.load_weights

    model = Fake()
    name = "model.mtp.layers.0.self_attn.qkv_proj"
    for buffer in ("input_scale", "prefill_global"):
        _scale_buffer(model, name, buffer, (), (None,))
    loaded = model.load_weights(
        [
            (f"{name}.input_scale", torch.tensor(3e-3)),
            (f"{name}.prefill_global", torch.tensor(2.0)),
        ]
    )
    assert loaded == {f"{name}.input_scale", f"{name}.prefill_global"}
    attn = model.get_submodule(name)
    assert torch.equal(
        prq._loaded_input_scale(attn.input_scale, "x"), torch.tensor([3e-3])
    )
    assert torch.equal(attn.prefill_global, torch.tensor(2.0))


def test_mimo_v2_loader_loads_prq_scale_buffers(b12x_stub, monkeypatch):
    """MiMoV2 looks weights up by name: the PRQ scale buffer of a stacked dense
    GEMM (gate/up) receives the checkpoint value."""
    import vllm.model_executor.models.mimo_v2 as mimo_v2

    monkeypatch.setattr(mimo_v2, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(mimo_v2, "get_tensor_model_parallel_world_size", lambda: 1)

    class Fake(torch.nn.Module):
        load_weights = mimo_v2.MiMoV2Model.load_weights
        _try_load_fp8_qkv_proj = mimo_v2.MiMoV2Model._try_load_fp8_qkv_proj
        get_expert_mapping = mimo_v2.MiMoV2Model.get_expert_mapping

    model = Fake()
    model.config = SimpleNamespace(n_routed_experts=2)
    model.num_redundant_experts = 0
    dense = _scale_buffer(model, "layers.0.mlp.gate_up_proj", "input_scale", (), (0, 1))
    weights = [
        ("layers.0.mlp.gate_proj.input_scale", torch.tensor(4e-3)),
        ("layers.0.mlp.up_proj.input_scale", torch.tensor(4e-3)),
    ]
    loaded = model.load_weights(weights)
    assert "layers.0.mlp.gate_up_proj.input_scale" in loaded
    assert torch.equal(prq._loaded_input_scale(dense, "x"), torch.tensor([4e-3]))


def test_deepseek_v2_loader_loads_a_fused_gate_up_scale(b12x_stub):
    """DeepseekV2: one input scale of the fused gate_up_proj loads by its exact
    name ("up_proj" inside "gate_up_proj" is no stacked shard)."""
    from vllm.model_executor.models.deepseek_v2 import DeepseekV2Model

    class Fake(torch.nn.Module):
        load_weights = DeepseekV2Model.load_weights

    model = Fake()
    model.config = SimpleNamespace(
        n_routed_experts=2, n_shared_experts=0, num_hidden_layers=1
    )
    model.use_mha, model.num_redundant_experts = False, 0
    model.fused_shared_expert_layers = set()
    name = "layers.0.mlp.shared_experts.gate_up_proj"
    dense = _scale_buffer(model, name, "input_scale", (), (0, 1))
    loaded = model.load_weights([(f"{name}.input_scale", torch.tensor(4e-3))])
    assert loaded == {f"{name}.input_scale"}
    assert torch.equal(prq._loaded_input_scale(dense, "x"), torch.tensor([4e-3]))


def test_sharded_state_load_without_optional_prq_scales(tmp_path, monkeypatch):
    """A pre-sharded state without the optional PRQ scales loads (the buffers stay
    absent); other missing keys still fail."""
    from vllm.model_executor.model_loader.sharded_state_loader import (
        ShardedStateLoader,
    )

    model = torch.nn.Module()
    model.layer = torch.nn.Module()
    model.layer.weight = torch.nn.Parameter(torch.zeros(4), requires_grad=False)
    buf = _scale_buffer(model, "layer", "input_scale", (), (None,))
    (tmp_path / "part.safetensors").touch()
    loader = object.__new__(ShardedStateLoader)
    loader.pattern = None
    loader.load_config = SimpleNamespace(load_format="sharded_state")
    monkeypatch.setattr(loader, "_prepare_weights", lambda *a: str(tmp_path))
    monkeypatch.setattr(
        ShardedStateLoader,
        "_render_default_pattern",
        staticmethod(lambda pattern=None, *, part: "part.safetensors"),
    )
    config = SimpleNamespace(model=str(tmp_path), model_weights=None, revision=None)
    monkeypatch.setattr(
        loader,
        "iterate_over_files",
        lambda paths: iter([("layer.weight", torch.ones(4))]),
    )
    loader.load_weights(model, config)
    assert torch.equal(model.layer.weight, torch.ones(4))
    assert prq._loaded_input_scale(buf, "x") is None
    # A second path to the same module (a shared expert registered twice):
    # the state keeps the smaller key, which named_buffers() alone omits.
    model.a_alias = model.layer
    monkeypatch.setattr(
        loader,
        "iterate_over_files",
        lambda paths: iter([("a_alias.weight", torch.ones(4))]),
    )
    loader.load_weights(model, config)
    del model.a_alias
    monkeypatch.setattr(loader, "iterate_over_files", lambda paths: iter([]))
    with pytest.raises(ValueError, match="Missing keys"):
        loader.load_weights(model, config)
