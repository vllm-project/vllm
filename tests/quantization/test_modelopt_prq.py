# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ config dispatch, TP loading, and B12X parity on SM12x."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.mamba.mamba_mixer2 as mamba_mixer2
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
)

EXPERTS = "model.layers.0.mixer.experts"
SHARED = "model.layers.0.mixer.shared_experts.up_proj"
G128 = prq.PrqRecipe(prq.PRQ2, 128)


def _recipe(group=128, algo="PRQ2"):
    return {"quant_algo": algo, "group_size": group}


def _mixed_config(quantized_layers):
    return ModelOptMixedPrecisionConfig.from_config(
        {
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "quantized_layers": quantized_layers,
            }
        }
    )


def _moe_config(tp_size=1, tp_rank=0):
    return SimpleNamespace(
        moe_backend="auto",
        in_dtype=torch.bfloat16,
        activation=MoEActivation.RELU2_NO_MUL,
        has_bias=False,
        experts_per_token=2,
        tp_rank=tp_rank,
        moe_parallel_config=SimpleNamespace(
            use_ep=False, ep_size=1, enable_eplb=False, tp_size=tp_size
        ),
    )


def _random(shape, dtype):
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    return (torch.rand(shape) + 0.5).to(dtype)


@pytest.fixture
def b12x_stub(monkeypatch):
    """Lightweight B12X and TP stubs for CPU config and loader tests."""
    import vllm.model_executor.parameter as param_mod

    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        prq,
        "get_b12x_fused_moe",
        lambda: SimpleNamespace(is_supported=lambda: True, PRQ2Weights=object),
    )
    monkeypatch.setattr(
        prq, "get_b12x_blockscaled", lambda: SimpleNamespace(is_supported=lambda: True)
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=8, max_num_scheduled_tokens=None
        ),
        compilation_config=SimpleNamespace(
            static_forward_context={},
            static_all_moe_layers=[],
            cudagraph_capture_sizes=(),
        ),
    )
    monkeypatch.setattr(prq, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(prq, "_check_parallel", lambda cfg: None)
    return config


def test_prq_mixed_config_and_mamba2_slices(b12x_stub, monkeypatch):
    """Validate MIXED_PRECISION PRQ recipes, routed parent-prefix / mixed-format
    checks, and Mamba2 z_proj PRQ2 alongside NVFP4 x/B/C/dt slices."""
    for extra, match in (
        (_recipe(group=128) | {"moe_w2_group_size": 64}, "moe_w2_group_size"),
        ({"quant_algo": "PRQ2", "group_size": 48}, "unsupported PRQ2 recipe"),
        (
            {"quant_algo": "PRQ2", "group_size": 128, "scale_kind": "reciprocal"},
            "scale_kind",
        ),
        (
            {
                "quant_algo": "PRQ1",
                "group_size": 128,
                "seed_decode_codebook": "lcg64",
            },
            "seed_decode_codebook must be dual32",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _mixed_config({SHARED: extra})

    attn = "model.layers.0.self_attn"
    cfg = _mixed_config(
        {
            f"{attn}.q_proj": _recipe(algo="PRQ1")
            | {
                "scale_kind": "direct",
                "seed_decode_codebook": "dual32",
                "moe_w2_group_size": 128,
            },
            f"{attn}.k_proj": _recipe(algo="PRQ1"),
            f"{attn}.v_proj": _recipe(algo="PRQ1"),
        }
    )
    qkv = cfg.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")
    assert isinstance(qkv, prq.ModelOptPrqLinearMethod)
    assert qkv.recipe == prq.PrqRecipe(prq.PRQ1, 128, "dual32")

    routed = MagicMock(spec=RoutedExperts)
    routed.moe_config = _moe_config()
    for projection in ("up_proj", "down_proj", "w1", "w2", "w3"):
        cfg = _mixed_config({f"model.layers.0.mixer.{projection}": _recipe()})
        method = cfg.get_quant_method(routed, EXPERTS)
        assert isinstance(method, prq.ModelOptPrqMoEMethod) and method.recipe == G128
    # Key order must not let PRQ shared experts hide non-PRQ routed experts.
    import vllm.model_executor.layers.quantization.modelopt as modelopt_mod

    monkeypatch.setattr(modelopt_mod, "ModelOptFp8MoEMethod", lambda *a, **kw: "fp8")
    fp8_routed = {"quant_algo": "FP8"}
    layers = {SHARED: _recipe(), "model.layers.0.mixer.up_proj": fp8_routed}
    for ordered in (layers, dict(reversed(layers.items()))):
        assert _mixed_config(ordered).get_quant_method(routed, EXPERTS) == "fp8"
    # Shared-only mixed recipes (no routed recipe) must leave routed unquantized.
    shared_down = "model.layers.0.mixer.shared_experts.down_proj"
    for layers in (
        {SHARED: _recipe(), shared_down: fp8_routed},
        {shared_down: fp8_routed, SHARED: _recipe()},
    ):
        assert _mixed_config(layers).get_quant_method(routed, EXPERTS) is None
    with pytest.raises(ValueError, match="Mixed quant_algo"):
        _mixed_config(
            {
                f"{EXPERTS}.0.up_proj": {"quant_algo": "FP8"},
                f"{EXPERTS}.1.up_proj": _recipe(),
            }
        ).get_quant_method(routed, EXPERTS)
    with pytest.raises(ValueError, match="Mixed PRQ recipes"):
        _mixed_config(
            {f"{EXPERTS}.0.up_proj": _recipe(128), f"{EXPERTS}.1.up_proj": _recipe(32)}
        ).get_quant_method(routed, EXPERTS)

    # Mamba2 per-slice in_proj: z_proj PRQ2 beside x/B/C/dt NVFP4.
    mixer_prefix = "model.layers.1.mixer"
    nvfp4 = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    mcfg = _mixed_config(
        {
            f"{mixer_prefix}.z_proj": _recipe(),
            **{f"{mixer_prefix}.{s}_proj": nvfp4 for s in ("x", "B", "C", "dt")},
        }
    )
    groups = mamba_mixer2._in_proj_groups(mcfg, mixer_prefix)
    assert groups == [("z",), ("x", "B", "C", "dt")]
    make_lin = lambda *a, quant_config, prefix, **kw: SimpleNamespace(  # noqa: E731
        quant_method=quant_config.get_quant_method(MagicMock(spec=LinearBase), prefix)
    )
    monkeypatch.setattr(mamba_mixer2, "ColumnParallelLinear", make_lin)
    monkeypatch.setattr(mamba_mixer2, "MergedColumnParallelLinear", make_lin)
    mixer = SimpleNamespace()
    for group in groups:
        mamba_mixer2.MambaMixer2._make_group(
            mixer, group, 128, [128] * len(group), False, mcfg, mixer_prefix
        )
    assert isinstance(mixer.z_proj.quant_method, prq.ModelOptPrqLinearMethod)
    assert isinstance(mixer.x_B_C_dt_proj.quant_method, ModelOptLinearMethod)


def test_prq_guards_and_reload(b12x_stub, monkeypatch):
    from vllm.config import LoadConfig
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    moe = prq.ModelOptPrqMoEMethod(_moe_config(), G128, EXPERTS)
    mlayer = torch.nn.Module()
    mlayer.apply_router_weight_on_input = False
    with pytest.raises(ValueError, match="align to 128"):
        moe.create_weights(mlayer, 2, 256, 64, torch.bfloat16)
    moe.create_weights(mlayer, 2, 256, 256, torch.bfloat16)

    # reload_weights rejects PRQ via WeightReloadValidator before mutating any layer.
    model = torch.nn.Module()
    model.embed = torch.nn.Module()
    model.embed.weight = torch.nn.Parameter(torch.zeros(4, 4), requires_grad=False)
    model.moe = mlayer
    rcfg = SimpleNamespace(
        model_config=SimpleNamespace(quantization="modelopt"),
        load_config=LoadConfig(),
        device_config=SimpleNamespace(device="cpu"),
        lora_config=None,
    )
    for ckpt_fmt in (True, False):
        with pytest.raises(RuntimeError, match="Weight reloading is not supported"):
            reload_weights(
                rcfg, model, iter([("embed.weight", torch.ones(4, 4))]), None, ckpt_fmt
            )
        assert torch.equal(model.embed.weight, torch.zeros(4, 4))

    monkeypatch.undo()
    with pytest.raises(ValueError, match="PRQ does not support sleep mode"):
        prq._check_parallel(
            SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))
        )


@pytest.mark.parametrize("tp_size,tp_rank", [(1, 0), (2, 0), (2, 1)])
def test_prq_tp_loading_and_coverage(b12x_stub, monkeypatch, tp_size, tp_rank):
    """Dense and routed TP weight slicing, uint8-only seed checks, and
    every-expert coverage."""
    import vllm.model_executor.parameter as param_mod

    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: tp_rank)
    monkeypatch.setattr(
        param_mod, "get_tensor_model_parallel_world_size", lambda: tp_size
    )

    layer = torch.nn.Module()
    dense = prq.ModelOptPrqLinearMethod(G128, SHARED)
    dense.create_weights(
        layer,
        512 // tp_size,
        [64],
        512,
        64,
        torch.bfloat16,
        weight_loader=lambda p, w: p.load_row_parallel_weight(w),
    )
    seeds = _random((64, 512 // 4), torch.uint8)
    for bad in (seeds.view(torch.uint16), seeds[:, :-4]):
        with pytest.raises(ValueError, match="invalid PRQ tensor"):
            layer.weight.weight_loader(layer.weight, bad)
    layer.weight.weight_loader(layer.weight, seeds)
    part = (512 // 4) // tp_size
    assert torch.equal(
        layer.weight.data, seeds[:, tp_rank * part : (tp_rank + 1) * part]
    )

    # Stop at the GPU constructor after the real loader assembles its arguments.
    def runtime_args(method, layer, runtime_name):
        ctor = MagicMock(side_effect=NotImplementedError("GPU runtime"))
        monkeypatch.setattr(prq, runtime_name, ctor)
        with pytest.raises(NotImplementedError, match="GPU runtime"):
            method.process_weights_after_loading(layer)
        return ctor.call_args.kwargs

    layer.weight_scale_2.weight_loader(layer.weight_scale_2, torch.tensor(4.0))
    args = runtime_args(dense, layer, "PrqLinearRuntime")
    assert args["weight_scale_2"].item() == 4.0

    hidden, inter = 256, 512
    local_i = inter // tp_size
    moe = prq.ModelOptPrqMoEMethod(_moe_config(tp_size, tp_rank), G128, EXPERTS)
    mlayer = torch.nn.Module()
    mlayer.apply_router_weight_on_input = False
    mlayer.layer_name = EXPERTS
    mlayer.is_fused_checkpoint_transposed = False
    mlayer.shared_expert_online_loader = None
    mlayer._orient_fused_weight = RoutedExperts._orient_fused_weight
    mlayer.get_expert_mapping = lambda **kw: RoutedExperts.build_expert_params_mapping(
        "up_proj", "down_proj", None, num_experts=2, routed_experts_prefix="", **kw
    )
    moe.create_weights(mlayer, 2, hidden, local_i, torch.bfloat16)
    expert_zero = []
    for proj, name, full in (
        ("up", "w13_weight", (inter, hidden // 4)),
        ("up", "w13_weight_scale", (inter, hidden // 128)),
        ("down", "w2_weight", (hidden, inter // 4)),
        ("down", "w2_weight_scale", (hidden, inter // 128)),
    ):
        param = getattr(mlayer, name)
        src = _random(full, param.dtype)
        suffix = "weight_scale" if name.endswith("scale") else "weight"
        list(RoutedExperts.load_weights(mlayer, [(f"1.{proj}_proj.{suffix}", src)]))
        expert_zero.append((f"0.{proj}_proj.{suffix}", src))
        exp = (
            src[tp_rank * local_i : (tp_rank + 1) * local_i]
            if proj == "up"
            else src[
                :,
                tp_rank * (full[1] // tp_size) : (tp_rank + 1) * (full[1] // tp_size),
            ]
        )
        assert torch.equal(param[1].view(torch.uint8), exp.view(torch.uint8))
    with pytest.raises(ValueError, match="no tensor for"):
        moe.process_weights_after_loading(mlayer)
    list(RoutedExperts.load_weights(mlayer, expert_zero))
    for expert in range(2):
        for projection, value in (("up", 4.0), ("down", 5.0)):
            key = f"{expert}.{projection}_proj.weight_scale_2"
            list(RoutedExperts.load_weights(mlayer, [(key, torch.tensor(value))]))
    up, down = runtime_args(moe, mlayer, "PrqMoERuntime")["weight_scales_2"]
    assert torch.all(up == 4.0) and torch.all(down == 5.0)


def _prq2_reference():
    try:
        from b12x._lib.prq_codec import P1_CODEBOOKS, P2, P3, decode, p1_active
    except ImportError:
        return None
    codecs = {"p1": p1_active(), "p2": P2, "p3": P3}
    codecs |= {f"p1_{book}": c for book, c in P1_CODEBOOKS.items()}
    return decode, codecs


def _b12x_gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (12, 0),
        (12, 1),
    ):
        return False
    try:
        prq._require_prq_b12x(prq.PRQ2)
    except ValueError:
        return False
    return True


_GPU_SKIP = pytest.mark.skipif(
    not _b12x_gpu() or _prq2_reference() is None,
    reason="requires B12X with the PRQ reference decode on an SM12x GPU",
)


def _planes(lead, rows, k, device, codec=prq.PRQ2, group=128):
    halves = 2 if codec.seed_dtype == torch.int32 else 1
    cols = codec.seed_columns(k) * halves
    seeds = torch.randint(0, 65536, (*lead, rows, cols), dtype=torch.int32).to(
        torch.uint16
    )
    signs = torch.randint(0, 2, (*lead, rows, k // group)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    return seeds.view(torch.uint8).to(device), scales.to(device)


def _dequant(seeds, scales, codec=prq.PRQ2, group=128):
    from b12x._lib.prq_codec import E2M1_VALUES, expand_words

    _, codecs = _prq2_reference()
    key = (
        f"{codec.b12x_codec}_{codec.default_codebook}"
        if codec.default_codebook
        else codec.b12x_codec
    )
    words = expand_words(codecs[key], seeds.view(codec.seed_dtype))
    nibbles = (words.unsqueeze(-1) >> (4 * torch.arange(8, device=seeds.device))) & 15
    vals = torch.tensor(E2M1_VALUES, device=seeds.device)[nibbles.flatten(-2)]
    return vals * scales.float().repeat_interleave(group, dim=-1)


def _assert_rel_close(out, reference, tol=0.05):
    reference = reference.float()
    err = (out.float() - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(
        1e-12
    )
    worst = err.max().item()
    assert worst < tol, f"relative row error {worst:.4f} >= {tol}"


def _routes(tokens, experts, top_k, device):
    ids = torch.stack(
        [torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    return ids, torch.softmax(torch.randn(tokens, top_k, device=device), -1)


def _moe_ref(x, probs, ids, up, down):
    out = torch.zeros(x.shape, device=x.device)
    for t in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = ids[t, slot]
            h = torch.relu(x[t].float() @ up[e].T) ** 2
            out[t] += probs[t, slot] * (h.bfloat16().float() @ down[e].T)
    return out


_PARITY_RECIPES = [("PRQ1", 16), ("PRQ2", 128), ("PRQ3", 32)] + [
    (algo, group) for algo in prq.PRQ_QUANT_ALGOS for group in (64, 256)
]


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group", _PARITY_RECIPES)
def test_prq_dense_gpu_parity(algo, group):
    """Check A16 on one row and across a chunk boundary."""
    torch.manual_seed(0)
    codec = prq.PRQ_CODECS[algo]
    seeds, scales = _planes((), 256, 512, "cuda", codec, group)
    runtime = prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=256,
        graph_sizes=(),
        weight_scale_2=torch.tensor([2.0]),
        codebook=codec.default_codebook,
    )
    weight = _dequant(seeds, scales, codec, group) * 2
    x = (torch.randn(300, 512, device="cuda") * 0.125).bfloat16()
    for inputs in (x[:1], x):
        _assert_rel_close(runtime(inputs), inputs.float() @ weight.T)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group", _PARITY_RECIPES)
def test_prq_moe_gpu_parity(algo, group):
    """Check per-expert weight scales and A16 on both routed projections."""
    torch.manual_seed(0)
    codec = prq.PRQ_CODECS[algo]
    experts, hidden, inter, top_k = 4, 512, 256, 2
    w13 = _planes((experts,), inter, hidden, "cuda", codec, group)
    w2 = _planes((experts,), hidden, inter, "cuda", codec, group)
    s13 = torch.tensor([2.0, 4.0, 2.0, 4.0], device="cuda")
    s2 = torch.tensor([4.0, 2.0, 2.0, 4.0], device="cuda")
    runtime = prq.PrqMoERuntime(
        *w13,
        *w2,
        recipe=prq.prq_recipe(_recipe(group, algo), EXPERTS),
        graph_sizes=(),
        capacity=128,
        weight_scales_2=(s13, s2),
    )
    try:
        up = _dequant(*w13, codec, group) * s13[:, None, None]
        down = _dequant(*w2, codec, group) * s2[:, None, None]
        for tokens in (1, 129):
            x = (torch.randn(tokens, hidden, device="cuda") * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, "cuda")
            _assert_rel_close(runtime(x, probs, ids), _moe_ref(x, probs, ids, up, down))
    finally:
        runtime.close()
