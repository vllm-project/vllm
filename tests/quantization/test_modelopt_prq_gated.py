# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ routed experts: gated (SwiGLU, GeGLU) experts and a group-64
FC2 (Gemma 4, I = 704)."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.quantization.test_modelopt_prq import (
    EXPERTS,
    _assert_rel_close,
    _b12x_gpu,
    _mixed_precision_config,
    _moe_config,
    _nvfp4_round_trip,
    _routes,
    b12x_stub,  # noqa: F401 (fixture)
)
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

GATED = [MoEActivation.SILU, MoEActivation.GELU_TANH]

# Routed FC1 G128, FC2 G64 (the Gemma 4 recipe).
W2G64 = prq.PrqRecipe(prq.PRQ2, 128, 64)


@pytest.mark.usefixtures("b12x_stub")
def test_prq_moe_w2_group_64_admits_intermediate_multiple_of_64():
    """Gemma 4: I = 704 = 5.5 x 128 is whole FC2 groups of 64; at G128 the
    FC2 rows are padded to 768 (a FlashInfer with padded rows)."""
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    prq.ModelOptPrqMoEMethod(_moe_config(), W2G64, EXPERTS).create_weights(
        layer, 2, 256, 704, torch.bfloat16
    )
    assert layer.w2_weight.shape == (2, 256, 704 // 4)
    assert layer.w2_weight_scale.shape == (2, 256, 704 // 64)
    assert layer.w13_weight_scale.shape == (2, 704, 256 // 128)
    g128 = prq.ModelOptPrqMoEMethod(
        _moe_config(), prq.PrqRecipe(prq.PRQ2, 128, 128), EXPERTS
    )
    with pytest.raises(ValueError, match="takes the logical K"):
        g128.create_weights(layer, 2, 256, 704, torch.bfloat16)


@pytest.mark.usefixtures("b12x_stub")
@pytest.mark.parametrize("field", ["swiglu_limit", "swiglu_alpha", "swiglu_beta"])
def test_prq_moe_rejects_swiglu_clamps(field):
    """B12X PRQ experts take no clamp or SwiGLU constants; loading must not
    drop them silently."""
    moe = _moe_config()
    setattr(moe, field, 7.0)
    with pytest.raises(ValueError, match="SwiGLU limit/alpha/beta"):
        prq.ModelOptPrqMoEMethod(moe, prq.PrqRecipe(prq.PRQ2, 128, 128), EXPERTS)


def _w2g64(algo="PRQ2"):
    return {"quant_algo": algo, "group_size": 128, "moe_w2_group_size": 64}


@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
def test_prq_recipes_take_fc2_group_64_with_fc1_group_128(algo):
    recipe = prq.prq_recipe(_w2g64(algo), EXPERTS)
    assert (recipe.group_size, recipe.w2_group_size) == (128, 64)
    with pytest.raises(ValueError, match="moe_w2_group_size"):
        prq.prq_recipe(_w2g64(algo) | {"moe_w2_group_size": 32}, EXPERTS)


@pytest.mark.usefixtures("b12x_stub")
@pytest.mark.parametrize("activation", GATED)
def test_prq_gated_experts_dispatch_with_their_layout(activation):
    """A MIXED_PRECISION Gemma 4 entry: GeGLU or SwiGLU experts, FC2 G64."""
    config = _mixed_precision_config({EXPERTS: _w2g64()})
    experts = MagicMock(spec=RoutedExperts)
    experts.moe_config = _moe_config()
    experts.moe_config.activation = activation
    method = config.get_quant_method(experts, EXPERTS)
    assert isinstance(method, prq.ModelOptPrqMoEMethod)
    assert method.recipe == prq.PrqRecipe(prq.PRQ2, 128, 64)
    assert method.layout == prq.PrqMoELayout(activation.value, 2, ("w3", "w1", "w2"))


def _random_bits(shape, dtype):
    """Random bit patterns of an integer or float8 dtype."""
    size = torch.empty((), dtype=dtype).element_size()
    data = torch.randint(0, 256, (*shape[:-1], shape[-1] * size), dtype=torch.uint8)
    return data.view(dtype)


@pytest.mark.usefixtures("b12x_stub")
@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 1)])
def test_prq_gated_moe_loads_gate_and_up_row_blocks(algo, tp_size, tp_rank):
    """up_proj (w3) fills the first FC1 row block and gate_proj (w1) the second,
    each with this rank's I rows; down_proj keeps this rank's K range with whole
    seeds and G64 scale groups."""
    hidden, inter = 256, 1408
    codec, local_i = prq.PRQ_CODECS[algo], inter // tp_size
    moe = _moe_config(tp_size, tp_rank)
    moe.activation = MoEActivation.GELU_TANH
    method = prq.ModelOptPrqMoEMethod(moe, prq.prq_recipe(_w2g64(algo), EXPERTS), "")
    layer = torch.nn.Module()
    layer.apply_router_weight_on_input = False
    layer.layer_name = EXPERTS
    layer.is_fused_checkpoint_transposed = False
    layer.shared_expert_online_loader = None
    layer._orient_fused_weight = RoutedExperts._orient_fused_weight
    layer.moe_config = SimpleNamespace(is_act_and_mul=True)
    layer.get_expert_mapping = lambda **kwargs: (
        RoutedExperts.build_expert_params_mapping(
            "gate_proj",
            "down_proj",
            "up_proj",
            num_experts=2,
            routed_experts_prefix="",
            **kwargs,
        )
    )
    method.create_weights(layer, 2, hidden, local_i, torch.bfloat16)
    assert layer.w13_weight.shape == (2, 2 * local_i, codec.seed_bytes(hidden))
    assert layer.w2_weight_scale.shape == (2, hidden, local_i // 64)
    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        getattr(layer, name).data.view(torch.uint8).zero_()
    sources = {}
    for projection, name, rows, k, group in (
        ("gate", "w13_weight", inter, hidden, 128),
        ("up", "w13_weight", inter, hidden, 128),
        ("down", "w2_weight", hidden, inter, 64),
    ):
        param, scale = getattr(layer, name), getattr(layer, f"{name}_scale")
        for suffix, target, width in (
            ("weight", param, codec.seed_bytes(k)),
            ("weight_scale", scale, k // group),
        ):
            source = _random_bits((rows, width), target.dtype)
            sources[projection, suffix] = source
            key = f"1.{projection}_proj.{suffix}"
            loaded = list(RoutedExperts.load_weights(layer, [(key, source)]))
            assert loaded == [name if suffix == "weight" else f"{name}_scale"]
    own = slice(tp_rank * local_i, (tp_rank + 1) * local_i)
    for suffix, param in (
        ("weight", layer.w13_weight),
        ("weight_scale", layer.w13_weight_scale),
    ):
        # B12X order: up rows, then gate rows.
        expected = torch.cat((sources["up", suffix][own], sources["gate", suffix][own]))
        assert torch.equal(param[1].view(torch.uint8), expected.view(torch.uint8))
        assert param[0].view(torch.uint8).count_nonzero() == 0
    for suffix, param, per_rank in (
        ("weight", layer.w2_weight, codec.seed_bytes(local_i)),
        ("weight_scale", layer.w2_weight_scale, local_i // 64),
    ):
        cols = slice(tp_rank * per_rank, (tp_rank + 1) * per_rank)
        expected = sources["down", suffix][:, cols]
        assert torch.equal(param[1].view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
@pytest.mark.parametrize("activation", GATED)
def test_prq_gated_runtime_plans_b12x_gated_fc2_g64(monkeypatch, algo, activation):
    """The B12X plan names the gated nonlinearity, the true I (FC1 rows / 2)
    and the FC2 group of the recipe."""
    plans = []
    shared = SimpleNamespace(
        **{
            name: torch.empty(1)
            for name in ("w1_fp4", "w2_fp4", "w1_blockscale", "w2_blockscale")
        }
    )
    fake = SimpleNamespace(
        PRQ2Weights=lambda **kw: kw,
        PackedSource=lambda **kw: kw,
        ActivationSpec=lambda **kw: kw,
        MoEGeometry=lambda **kw: kw,
        plan_weights=lambda **kw: plans.append(kw) or kw,
        prepare_weights=lambda plan, weights: SimpleNamespace(_impl=shared),
    )
    monkeypatch.setattr(prq, "get_b12x_fused_moe", lambda: fake)
    recipe = prq.prq_recipe(_w2g64(algo), EXPERTS)
    codec, experts, hidden, inter = recipe.codec, 4, 1024, 704
    runtime = prq.PrqMoERuntime(
        torch.empty(experts, 2 * inter, codec.seed_bytes(hidden), dtype=torch.uint8),
        torch.empty(experts, 2 * inter, hidden // 128, dtype=torch.float8_e4m3fn),
        torch.empty(experts, hidden, codec.seed_bytes(inter), dtype=torch.uint8),
        torch.empty(experts, hidden, inter // 64, dtype=torch.float8_e4m3fn),
        recipe=recipe,
        layout=prq.prq_moe_layout(activation),
        graph_sizes=(),
        decode_capacity=8,
    )
    assert runtime.hidden == hidden
    assert [plan["activation"]["a16_max_tokens"] for plan in plans] == [0, 8]
    for plan in plans:
        assert plan["activation"]["mode"] == "a4"
        assert plan["activation"]["nonlinearity"] == activation.value
        assert plan["geometry"] == {
            "num_experts": experts,
            "hidden_size": hidden,
            "intermediate_size": inter,
        }
        source = {"format": "prq2", "prq2_group_size": 128, "prq2_w2_group_size": 64}
        if algo != "PRQ2":
            source["prq_codec"] = codec.b12x_codec
        if algo == "PRQ1":
            source["p1_codebook"] = "dual32"  # the recipe's seed_decode_codebook
        assert plan["source"] == source
    prq._MOE_RUNTIMES.discard(runtime)


# --------------------------------------------------------------------------
# GPU: B12X gated PRQ experts against a dequantized reference (SM12x only).
# --------------------------------------------------------------------------


def _b12x_codecs():
    """B12X reference seed codecs by quant_algo, or None in builds without them."""
    try:
        from b12x._lib import prq_codec
    except ImportError:
        return None
    return {"PRQ1": prq_codec.p1_active(), "PRQ2": prq_codec.P2, "PRQ3": prq_codec.P3}


_GPU_SKIP = pytest.mark.skipif(
    not _b12x_gpu() or _b12x_codecs() is None,
    reason="requires B12X with the PRQ reference codecs on an SM12x GPU",
)


def _codec_planes(codec, lead, rows, k, group, device):
    """Random seed bytes (every bit pattern is a valid seed) and signed scales."""
    seeds = _random_bits((*lead, rows, codec.seed_columns(k)), codec.seed_dtype)
    seeds = seeds.view(torch.uint8)
    signs = torch.randint(0, 2, (*lead, rows, k // group)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    return seeds.to(device), scales.to(device)


def _decode(codec, seeds, scales, group):
    """FP32 weights [..., K] = E2M1(seed nibbles, LSB first) x signed scale, with
    the B12X kernel expander (vectorized `prq_codec.decode`)."""
    from b12x._lib.prq_codec import E2M1_VALUES, expand_words

    words = expand_words(_b12x_codecs()[codec.quant_algo], seeds)
    shifts = torch.arange(0, 32, 4, device=words.device)
    nibbles = ((words.unsqueeze(-1) >> shifts) & 15).flatten(-2)
    values = torch.tensor(E2M1_VALUES, device=words.device)[nibbles]
    return values * scales.float().repeat_interleave(group, dim=-1)


def _gated_reference(x, probs, ids, w13, w2, activation, a4):
    """Gated experts on dequantized weights; A4 quantizes the FC1 input and the
    BF16 gated intermediate (the FC2 input) as B12X does."""
    quant = _nvfp4_round_trip if a4 else (lambda t: t.float())
    act = {
        MoEActivation.SILU: F.silu,
        MoEActivation.GELU_TANH: lambda t: F.gelu(t, approximate="tanh"),
    }[activation]
    inter = w13.shape[1] // 2
    xq = quant(x)
    reference = torch.zeros(x.shape, device=x.device)
    for e in ids.unique().tolist():
        tokens, slots = (ids == e).nonzero(as_tuple=True)
        fc1 = xq[tokens] @ w13[e].T
        # FC1 rows: up, then gate (PRQ_MOE_LAYOUTS); act(gate) * up.
        h = act(fc1[:, inter:]) * fc1[:, :inter]
        out = quant(h.bfloat16()) @ w2[e].T
        reference.index_add_(0, tokens, probs[tokens, slots, None] * out)
    return reference


def _run_gated(algo, activation, geometry, tokens, decode):
    torch.manual_seed(0)
    experts, hidden, inter, top_k = geometry
    device = "cuda"
    recipe = prq.prq_recipe(_w2g64(algo), EXPERTS)
    codec = recipe.codec
    w13 = _codec_planes(codec, (experts,), 2 * inter, hidden, 128, device)
    w2 = _codec_planes(codec, (experts,), hidden, inter, 64, device)
    runtime = prq.PrqMoERuntime(
        *w13,
        *w2,
        recipe=recipe,
        layout=prq.prq_moe_layout(activation),
        graph_sizes=(),
        decode_capacity=tokens if decode else max(tokens - 1, 1),
    )
    try:
        x = (torch.randn(tokens, hidden, device=device) * 0.5).bfloat16()
        ids, probs = _routes(tokens, experts, top_k, device)
        out = runtime(x, probs, ids).float()
        key = runtime.execution_key
        assert key is not None and key[3] is decode
        reference = _gated_reference(
            x,
            probs,
            ids,
            _decode(codec, *w13, 128),
            _decode(codec, *w2, 64),
            activation,
            not decode,
        )
        _assert_rel_close(out, reference)
    finally:
        runtime.close()


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
@pytest.mark.parametrize("activation", GATED)
@pytest.mark.parametrize(
    "tokens,decode", [(1, True), (8, True), (8, False), (129, False)]
)
def test_prq_gated_moe_matches_dequantized_reference(algo, activation, tokens, decode):
    """Decode-size calls run W2A16 and longer calls W2A4 (I 704, FC2 G64)."""
    if tokens > 128 and algo != "PRQ2":
        pytest.skip("B12X PRQ1/PRQ3 A4 above 128 tokens needs a staged geometry")
    _run_gated(algo, activation, (8, 1024, 704, 2), tokens, decode)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo", ["PRQ1", "PRQ2", "PRQ3"])
@pytest.mark.parametrize("tokens,decode", [(1, True), (512, False)])
def test_prq_gated_moe_gemma4_geometry(algo, tokens, decode):
    """Gemma 4 26B-A4B routed experts (128 experts, H 2816, I 704, top-k 8,
    GeGLU): B12X runs the gated staged prefill at 512 tokens."""
    _run_gated(algo, MoEActivation.GELU_TANH, (128, 2816, 704, 8), tokens, decode)


def test_qwen_gdn_ba_overlap_stays_off_for_an_prq_qkvz_under_breakable_graphs():
    """A PRQ in_proj_qkvz is an eager break under breakable CUDA graphs: it ends
    the capture segment, so the ba GEMM must not still run on the aux stream.
    Other qkvz methods, and PRQ without breakable graphs, keep the overlap."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn

    method = object.__new__(prq.ModelOptPrqLinearMethod)
    method.breakable = True
    assert not gdn._qkvz_keeps_capture_segment(method, True)
    method.breakable = False
    assert gdn._qkvz_keeps_capture_segment(method, False)
    unquantized = object.__new__(UnquantizedLinearMethod)
    assert gdn._qkvz_keeps_capture_segment(unquantized, True)
    # An NVFP4 hybrid qkvz (PR 2 kernel) is an eager break under breakable
    # graphs too.
    from vllm.model_executor.kernels.linear.nvfp4.hybrid import (
        NvFp4HybridLinearKernel,
    )

    hybrid = SimpleNamespace(kernel=object.__new__(NvFp4HybridLinearKernel))
    assert not gdn._qkvz_keeps_capture_segment(hybrid, True)
    assert gdn._qkvz_keeps_capture_segment(hybrid, False)
