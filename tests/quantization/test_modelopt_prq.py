# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ1/PRQ2/PRQ3 tests: config dispatch, host phase split, TP loading,
and real B12X GPU parity on SM12x."""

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
G128 = prq.PrqRecipe(prq.PRQ2, 128, 128)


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


def _forward_context(monkeypatch, mode, metadata):
    import vllm.forward_context as fc

    context = SimpleNamespace(cudagraph_runtime_mode=mode, attn_metadata=metadata)
    monkeypatch.setattr(fc, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(fc, "get_forward_context", lambda: context)


def _no_forward_context(monkeypatch):
    import vllm.forward_context as fc

    monkeypatch.setattr(fc, "is_forward_context_available", lambda: False)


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
        compilation_config=SimpleNamespace(static_forward_context={})
    )
    monkeypatch.setattr(prq, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(prq, "_check_parallel", lambda cfg: None)
    monkeypatch.setattr(prq, "_graph_sizes", lambda cfg: ())
    monkeypatch.setattr(prq, "_decode_capacity", lambda cfg: 8)
    monkeypatch.setattr(prq, "_decode_query", lambda cfg: 1)
    return config


# --------------------------------------------------------------------------
# CPU unit tests: MIXED_PRECISION dispatch, phase split, guards, TP loading.
# --------------------------------------------------------------------------


def test_prq_mixed_config_and_mamba2_slices(b12x_stub, monkeypatch):
    """Validate MIXED_PRECISION PRQ recipes, routed parent-prefix / mixed-format
    checks, and Mamba2 z_proj PRQ2 alongside NVFP4 x/B/C/dt slices."""
    for extra, match in (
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
    assert qkv.recipe == prq.PrqRecipe(prq.PRQ1, 128, 128, "dual32")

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


def test_prq_decode_rows_dispatch(monkeypatch):
    """Host-only A16/A4 dispatch, spec-decode lone-chunk A4 at max_num_seqs > 1,
    and no-context encoder A4."""
    from vllm.config import CUDAGraphMode

    def split(decodes, prefills, decode_tokens=None, **extra):
        return SimpleNamespace(
            num_decodes=decodes,
            num_decode_tokens=decodes if decode_tokens is None else decode_tokens,
            num_prefills=prefills,
            **extra,
        )

    def rows(
        metadata,
        n=100,
        decode_query=1,
        single_request=False,
        mode=CUDAGraphMode.PIECEWISE,
    ):
        _forward_context(monkeypatch, mode, metadata)
        return prq._decode_rows(n, decode_query, single_request)

    _no_forward_context(monkeypatch)
    assert (prq._decode_rows(8, 1), prq._decode_rows(9, 1)) == (0, 0)
    assert rows(None, n=4, mode=CUDAGraphMode.FULL) == 4
    assert rows(None, n=100, mode=CUDAGraphMode.NONE) == 0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert rows(None, n=4, mode=CUDAGraphMode.NONE) == 4
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert rows({"mamba": split(1, 1)}) == 100
    assert rows({"mamba": split(0, 1)}) == 0
    gdn = split(0, 1, decode_tokens=0, num_spec_decodes=1, num_spec_decode_tokens=4)
    assert rows({"gdn": gdn, "other": split(0, 1)}) == 100
    assert (
        rows({"mamba": split(0, 1, num_prefill_tokens=40)}, n=40, decode_query=4) == 0
    )
    assert (
        rows(
            {"mamba": split(0, 1, num_spec_decodes=1, num_prefill_tokens=40)},
            n=44,
            decode_query=4,
        )
        == 44
    )
    assert rows({"mamba": split(0, 1, num_prefill_tokens=4)}, n=4, decode_query=4) == 4
    attn_only = {"attn": SimpleNamespace(max_query_len=40)}
    assert rows(attn_only, n=40, decode_query=4, single_request=False) == 40
    assert rows(attn_only, n=40, decode_query=4, single_request=True) == 0
    triton_one = {"attn": SimpleNamespace(max_query_len=4096, num_actual_tokens=4096)}
    triton_two = {"attn": SimpleNamespace(max_query_len=4096, num_actual_tokens=4097)}
    assert rows(triton_one, n=4096, decode_query=1, single_request=False) == 0
    assert rows(triton_two, n=4097, decode_query=1, single_request=False) == 4097


def test_prq_guards_graph_modes_and_reload(b12x_stub, monkeypatch):
    """Splitting-op registration, graph-mode refusals, ReLU2 I % 128 check,
    and pre-write reload refusal via WeightReloadValidator."""
    from vllm.config import CUDAGraphMode, LoadConfig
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

    # Encoder capture without forward context skips decoder graph_sizes/warmed checks.
    _no_forward_context(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    rt = object.__new__(prq.PrqLinearRuntime)
    rt.k, rt.outputs, rt.capacity, rt.decode_capacity = 4, 2, 256, 32
    rt.decode_query, rt.graph_sizes, rt.warmed = 1, frozenset((1, 256)), {1, 256}
    seen = []
    rt._run = lambda x, bias, decode, out: seen.append((x.shape[0], decode))
    rt(torch.zeros(96, 4, dtype=torch.bfloat16))
    rt(torch.zeros(384, 4, dtype=torch.bfloat16))
    assert seen == [(96, False), (256, False), (128, False)]

    monkeypatch.undo()
    with pytest.raises(ValueError, match="PRQ does not support sleep mode"):
        prq._check_parallel(
            SimpleNamespace(model_config=SimpleNamespace(enable_sleep_mode=True))
        )

    def engine_cfg(mode, splitting_ops, breakable=False):
        return SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            speculative_config=None,
            compilation_config=SimpleNamespace(
                cudagraph_mode=CUDAGraphMode[mode],
                cudagraph_capture_sizes=[1, 2, 4, 512],
                max_cudagraph_capture_size=512,
                splitting_ops=splitting_ops,
                use_breakable_cudagraph=breakable,
            ),
        )

    cfg = engine_cfg("FULL_AND_PIECEWISE", ["vllm::unified_attention"])
    assert prq._graph_sizes(cfg) == (1, 2, 4, 512)
    assert cfg.compilation_config.splitting_ops == [
        "vllm::unified_attention",
        *prq._PRQ_SPLITTING_OPS,
    ]
    with pytest.raises(ValueError, match="cudagraph_mode=FULL"):
        prq._graph_sizes(engine_cfg("FULL", []))
    with pytest.raises(ValueError, match="breakable CUDA graphs"):
        prq._graph_sizes(engine_cfg("FULL_AND_PIECEWISE", None, breakable=True))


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

    scalar_values = {"input_scale": 2.0, "prefill_global": 3.0, "weight_scale_2": 4.0}
    # Dense B12X accepts only one of prefill_global and weight_scale_2.
    dense_scale = "prefill_global" if tp_rank == 0 else "weight_scale_2"
    for name in ("input_scale", dense_scale):
        param = getattr(layer, name)
        param.weight_loader(param, torch.tensor(scalar_values[name]))
    monkeypatch.setattr(prq, "_token_capacity", lambda *_: 8)
    args = runtime_args(dense, layer, "PrqLinearRuntime")
    for name in ("input_scale", dense_scale):
        assert args[name].item() == scalar_values[name]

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
    for name, value in scalar_values.items():
        for expert in range(2):
            for projection, offset in (("up", 0), ("down", 1)):
                key = f"{expert}.{projection}_proj.{name}"
                list(
                    RoutedExperts.load_weights(
                        mlayer, [(key, torch.tensor(value + offset))]
                    )
                )
    args = runtime_args(moe, mlayer, "PrqMoERuntime")
    for key, value in (
        ("input_scales", 2.0),
        ("prefill_globals", 3.0),
        ("weight_scales_2", 4.0),
    ):
        up, down = args[key]
        assert torch.all(up == value) and torch.all(down == value + 1)


# --------------------------------------------------------------------------
# Real B12X GPU parity & plan-cache tests (SM12x).
# --------------------------------------------------------------------------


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


def _nvfp4_quant(x, gs=1.0, divide=True):
    blocks = x.float().reshape(*x.shape[:-1], -1, 16)
    scale = (
        (blocks.abs().amax(-1, keepdim=True) * gs / 6).to(torch.float8_e4m3fn).float()
    )
    scaled = (
        torch.where(scale == 0, 0.0, blocks * gs / scale)
        if divide
        else blocks * gs * torch.where(scale == 0, 0.0, 1 / scale)
    )
    z = scaled.abs().clamp_max(6)
    code = sum(
        (z > t if strict else z >= t).to(torch.int64)
        for t, strict in (
            (0.25, True),
            (0.75, False),
            (1.25, True),
            (1.75, False),
            (2.5, True),
            (3.5, False),
            (5.0, True),
        )
    )
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    return (e2m1[code] * blocks.sign() * scale / gs).reshape(x.shape)


def _routes(tokens, experts, top_k, device):
    ids = torch.stack(
        [torch.randperm(experts, device=device)[:top_k] for _ in range(tokens)]
    ).to(torch.int32)
    return ids, torch.softmax(torch.randn(tokens, top_k, device=device), -1)


def _moe_ref(x, probs, ids, up, down, a4, gs1=1.0, gs2=1.0):
    q1 = (lambda t: _nvfp4_quant(t, gs1)) if a4 else (lambda t: t.float())
    q2 = (lambda t: _nvfp4_quant(t, gs2)) if a4 else (lambda t: t.float())
    out = torch.zeros(x.shape, device=x.device)
    for t in range(x.shape[0]):
        for slot in range(ids.shape[1]):
            e = ids[t, slot]
            h = torch.relu(q1(x[t]) @ up[e].T) ** 2
            out[t] += probs[t, slot] * (q2(h.bfloat16()) @ down[e].T)
    return out


def _fold(scales, factor):
    shape = (-1,) + (1,) * (scales.dim() - 1)
    return (scales.float() * factor.to(scales.device).reshape(shape)).to(scales.dtype)


def _set_phase(monkeypatch, decode: bool):
    from vllm.config import CUDAGraphMode

    if decode:
        _forward_context(monkeypatch, CUDAGraphMode.FULL, None)
    else:
        _no_forward_context(monkeypatch)


_PARITY_RECIPES = [("PRQ1", 16), ("PRQ2", 128), ("PRQ3", 32)] + [
    (algo, group) for algo in prq.PRQ_QUANT_ALGOS for group in (64, 256)
]


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group", _PARITY_RECIPES)
@pytest.mark.parametrize("rows,decode", [(1, True), (300, False)])
def test_prq_dense_gpu_parity(monkeypatch, algo, group, rows, decode):
    """Dense PRQ matches the dequantized reference on A16 and A4."""
    torch.manual_seed(0)
    codec = prq.PRQ_CODECS[algo]
    seeds, scales = _planes((), 256, 512, "cuda", codec, group)
    runtime = prq.PrqLinearRuntime(
        seeds,
        scales,
        codec=codec,
        capacity=256,
        graph_sizes=(),
        decode_capacity=32,
        codebook=codec.default_codebook,
    )
    _set_phase(monkeypatch, decode)
    x = (torch.randn(rows, 512, device="cuda") * 0.125).bfloat16()
    quant = (
        (lambda t: t.float()) if decode else (lambda t: _nvfp4_quant(t, divide=False))
    )
    _assert_rel_close(
        runtime(x).float(), quant(x) @ _dequant(seeds, scales, codec, group).T
    )


@_GPU_SKIP
@torch.inference_mode()
def test_prq_dense_optional_scales_gpu_parity(monkeypatch):
    """Dense input_scale, W2-s prefill_global, and weight_scale_2 match references."""
    from b12x._lib.prq_codec import w2s_global, w2s_scale_table

    torch.manual_seed(0)
    seeds, scales = _planes((), 256, 512, "cuda")
    w1 = _dequant(seeds, scales)
    x_a4 = (torch.randn(300, 512, device="cuda") * 0.125).bfloat16()
    x_a16 = x_a4[:4]
    kw = dict(capacity=512, graph_sizes=(), decode_capacity=32)

    def rel(a, b):
        return ((a - b).norm() / b.norm()).item()

    plain = prq.PrqLinearRuntime(seeds, scales, **kw)
    static_rt = prq.PrqLinearRuntime(
        seeds, scales, input_scale=torch.tensor([8.0]), **kw
    )
    _set_phase(monkeypatch, True)
    assert torch.equal(static_rt(x_a16), plain(x_a16))
    _set_phase(monkeypatch, False)
    s_ref = _nvfp4_quant(x_a4, 1 / 8.0, divide=False) @ w1.T
    u_ref = _nvfp4_quant(x_a4, 1.0, divide=False) @ w1.T
    assert rel(u_ref, s_ref) > 0.05 and rel(static_rt(x_a4).float(), s_ref) < 0.2 * rel(
        static_rt(x_a4).float(), u_ref
    )

    g = w2s_global((6.0 * scales.float().abs().max() * 2.1).reshape(1).bfloat16().cpu())
    w2s_rt = prq.PrqLinearRuntime(seeds, scales, prefill_global=g, **kw)
    gbyte = scales.view(torch.uint8) & 0x7F
    mapped = (
        w2s_scale_table(g)[0].to("cuda")[gbyte.long()].view(torch.float8_e4m3fn).float()
    )
    gabs = scales.float().abs()
    w2s_w = w1 * torch.where(
        gabs > 0, mapped * g.to("cuda") / gabs, 0.0
    ).repeat_interleave(128, dim=1)
    _set_phase(monkeypatch, True)
    assert torch.equal(w2s_rt(x_a16), plain(x_a16))
    _set_phase(monkeypatch, False)
    w2s_ref = _nvfp4_quant(x_a4, divide=False) @ w2s_w.T
    assert rel(u_ref, w2s_ref) > 0.002 and rel(
        w2s_rt(x_a4).float(), w2s_ref
    ) < 0.5 * rel(w2s_rt(x_a4).float(), u_ref)

    s = torch.tensor([4.0])
    scaled_rt = prq.PrqLinearRuntime(seeds, scales, weight_scale_2=s, **kw)
    folded_rt = prq.PrqLinearRuntime(seeds, _fold(scales[None], s)[0], **kw)
    for decode, inp in ((True, x_a16), (False, x_a4)):
        _set_phase(monkeypatch, decode)
        out = scaled_rt(inp).float()
        torch.testing.assert_close(out, folded_rt(inp).float(), atol=1e-3, rtol=1e-2)
        assert not torch.allclose(out, plain(inp).float(), rtol=0.5)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group", _PARITY_RECIPES)
@pytest.mark.parametrize("tokens,decode", [(1, True), (8, False), (129, False)])
def test_prq_moe_gpu_parity(monkeypatch, algo, group, tokens, decode):
    """Routed PRQ matches the dequantized reference on A16 and A4."""
    codec = prq.PRQ_CODECS[algo]
    recipe = prq.prq_recipe(_recipe(group, algo), EXPERTS)
    if recipe.staged_prefill_required and tokens > 128 and not decode:
        experts, hidden, inter, top_k = 240, 1024, 1536, 9
    else:
        experts, hidden, inter, top_k = 4, 512, 256, 2
    torch.manual_seed(0)
    w13 = _planes((experts,), inter, hidden, "cuda", codec, group)
    w2 = _planes((experts,), hidden, inter, "cuda", codec, group)
    runtime = prq.PrqMoERuntime(
        *w13, *w2, recipe=recipe, graph_sizes=(), decode_capacity=64
    )
    try:
        if recipe.staged_prefill_required and tokens > 128 and not decode:
            assert runtime._staged_geometry(top_k)
        _set_phase(monkeypatch, decode)
        x = (torch.randn(tokens, hidden, device="cuda") * 0.125).bfloat16()
        ids, probs = _routes(tokens, experts, top_k, "cuda")
        out = runtime(x, probs, ids).float()
        up, down = _dequant(*w13, codec, group), _dequant(*w2, codec, group)
        _assert_rel_close(out, _moe_ref(x, probs, ids, up, down, not decode))
    finally:
        runtime.close()


@_GPU_SKIP
@torch.inference_mode()
def test_prq_moe_optional_scales_gpu_parity(monkeypatch):
    """Routed input_scale and weight_scale_2 match references on A16 and A4."""
    torch.manual_seed(0)
    experts, hidden, inter, top_k = 4, 512, 256, 2
    w13 = _planes((experts,), inter, hidden, "cuda")
    w2 = _planes((experts,), hidden, inter, "cuda")
    up, down = _dequant(*w13), _dequant(*w2)
    plain = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=32)
    static_rt = prq.PrqMoERuntime(
        *w13,
        *w2,
        graph_sizes=(),
        decode_capacity=32,
        input_scales=(torch.tensor([8.0]), torch.tensor([4.0])),
    )
    s13, s2 = torch.tensor([2.0, 4.0, 2.0, 4.0]), torch.tensor([4.0, 2.0, 2.0, 4.0])
    ws2_rt = prq.PrqMoERuntime(
        *w13, *w2, graph_sizes=(), decode_capacity=32, weight_scales_2=(s13, s2)
    )
    folded_rt = prq.PrqMoERuntime(
        w13[0],
        _fold(w13[1], s13),
        w2[0],
        _fold(w2[1], s2),
        graph_sizes=(),
        decode_capacity=32,
    )
    try:
        for tokens, decode in ((1, True), (8, False), (129, False)):
            _set_phase(monkeypatch, decode)
            x = (torch.randn(tokens, hidden, device="cuda") * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, "cuda")
            if decode:
                assert torch.equal(static_rt(x, probs, ids), plain(x, probs, ids))
            else:
                s_ref = _moe_ref(x, probs, ids, up, down, True, 1 / 8.0, 1 / 4.0)
                u_ref = _moe_ref(x, probs, ids, up, down, True)
                out = static_rt(x, probs, ids).float()
                assert (out - s_ref).norm() < 0.2 * (out - u_ref).norm()
            torch.testing.assert_close(
                ws2_rt(x, probs, ids).float(),
                folded_rt(x, probs, ids).float(),
                atol=1e-3,
                rtol=1e-2,
            )
    finally:
        for r in (plain, static_rt, ws2_rt, folded_rt):
            r.close()


@_GPU_SKIP
@torch.inference_mode()
def test_prq_mixed_step_and_plan_caches_gpu(monkeypatch):
    """Mixed step runs all rows A16; eager decode reuses power-of-two plans;
    workspace growth closes and re-warms the short prefill plan."""
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.manual_seed(0)
    experts, hidden, inter, top_k = 4, 512, 256, 2
    w13 = _planes((experts,), inter, hidden, "cuda")
    w2 = _planes((experts,), hidden, inter, "cuda")
    up, down = _dequant(*w13), _dequant(*w2)

    init_workspace_manager(torch.device("cuda"))
    runtime = prq.PrqMoERuntime(*w13, *w2, graph_sizes=(), decode_capacity=64)
    try:
        x200 = (torch.randn(200, hidden, device="cuda") * 0.125).bfloat16()
        ids200, probs200 = _routes(200, experts, top_k, "cuda")
        _forward_context(
            monkeypatch,
            CUDAGraphMode.PIECEWISE,
            {
                "mamba": SimpleNamespace(
                    num_decodes=5, num_decode_tokens=5, num_prefills=1
                )
            },
        )
        _assert_rel_close(
            runtime(x200, probs200, ids200).float(),
            _moe_ref(x200, probs200, ids200, up, down, False),
        )

        runtime.close()
        runtime.prepared_calls = 0
        _set_phase(monkeypatch, True)
        for tokens in (9, 10, 12, 9, 20, 40, 64, 3):
            x = (torch.randn(tokens, hidden, device="cuda") * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, "cuda")
            _assert_rel_close(
                runtime(x, probs, ids).float(), _moe_ref(x, probs, ids, up, down, False)
            )
        assert runtime.prepared_calls == 4

        runtime.prefill_rows = 4096
        runtime.warmup(top_k)
        _set_phase(monkeypatch, False)
        for tokens in (50, 4096, 60):
            x = (torch.randn(tokens, hidden, device="cuda") * 0.125).bfloat16()
            ids, probs = _routes(tokens, experts, top_k, "cuda")
            out = runtime(x, probs, ids).float()
            if tokens == 4096:
                after_long = runtime.prepared_calls
            else:
                _assert_rel_close(out, _moe_ref(x, probs, ids, up, down, True))
        assert runtime.prepared_calls == after_long
    finally:
        runtime.close()
        reset_workspace_manager()
