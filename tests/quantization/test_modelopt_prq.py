# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ModelOpt PRQ config dispatch and B12X parity on SM12x."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import vllm.model_executor.layers.mamba.mamba_mixer2 as mamba_mixer2
import vllm.model_executor.layers.quantization.modelopt_prq as prq
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.model_executor.layers.fused_moe import RoutedExperts, fused_topk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptLinearMethod,
    ModelOptMixedPrecisionConfig,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic

MIXER = "model.layers.0.mixer"
EXPERTS = f"{MIXER}.experts"


def _recipe(algo="PRQ2", group=128):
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


def _moe_config(hidden=256, inter=256, experts=4, top_k=2):
    return make_dummy_moe_config(
        num_experts=experts,
        experts_per_token=top_k,
        hidden_dim=hidden,
        intermediate_size=inter,
        activation=MoEActivation.RELU2_NO_MUL,
    )


@pytest.fixture
def tp1(monkeypatch):
    import vllm.model_executor.parameter as param_mod

    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(param_mod, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.fixture
def b12x_stub(monkeypatch, tp1):
    monkeypatch.setattr(prq, "_require_b12x_prq", lambda quant_algo: None)


def test_prq_mixed_config_dispatch(b12x_stub, monkeypatch):
    for bad in (
        _recipe() | {"moe_w2_group_size": 64},
        _recipe(group=48),
        _recipe() | {"scale_kind": "reciprocal"},
        _recipe("PRQ1") | {"seed_decode_codebook": "lcg64"},
    ):
        with pytest.raises(ValueError, match="unsupported PRQ recipe"):
            _mixed_config({f"{MIXER}.shared_experts.up_proj": bad})

    attn = "model.layers.0.self_attn"
    cfg = _mixed_config(
        {
            f"{attn}.q_proj": _recipe("PRQ1", 64)
            | {"scale_kind": "direct", "seed_decode_codebook": "dual32"},
            f"{attn}.k_proj": _recipe("PRQ1", 64),
            f"{attn}.v_proj": _recipe("PRQ1", 64),
        }
    )
    qkv = cfg.get_quant_method(MagicMock(spec=LinearBase), f"{attn}.qkv_proj")
    assert isinstance(qkv, prq.ModelOptPrqLinearMethod)
    assert (qkv.quant_algo, qkv.group_size) == ("PRQ1", 64)

    routed = MagicMock(spec=RoutedExperts)
    routed.moe_config = _moe_config()
    for key in (EXPERTS, f"{EXPERTS}.0.up_proj", f"{MIXER}.down_proj"):
        method = _mixed_config({key: _recipe("PRQ3", 32)}).get_quant_method(
            routed, EXPERTS
        )
        assert isinstance(method, prq.ModelOptPrqMoEMethod)
        assert (method.quant_algo, method.group_size) == ("PRQ3", 32)
    for hint in ("nvfp4", "BF16"):
        cfg = _mixed_config(
            {
                f"{EXPERTS}.0.up_proj": _recipe() | {"input_quant_algo": "NVFP4"},
                f"{EXPERTS}.0.down_proj": _recipe() | {"input_quant_algo": hint},
            }
        )
        cfg.allow_disaggregated_quantization = True
        assert cfg.get_quant_method(routed, EXPERTS).prefill == (
            kNvfp4Dynamic if hint == "nvfp4" else None
        )
    for other in ({"quant_algo": "FP8"}, _recipe(group=32)):
        with pytest.raises(ValueError, match="need one quant_algo and group_size"):
            _mixed_config(
                {f"{EXPERTS}.0.up_proj": _recipe(), f"{EXPERTS}.1.up_proj": other}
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


@pytest.mark.parametrize("algo,seed_bytes", [("PRQ1", 32), ("PRQ2", 64), ("PRQ3", 96)])
def test_prq_parameter_shapes(b12x_stub, algo, seed_bytes):
    layer = torch.nn.Module()
    prq.ModelOptPrqLinearMethod(algo, 64).create_weights(
        layer, 256, [64, 32], 256, 96, torch.bfloat16, weight_loader=None
    )
    assert layer.weight.shape == (96, seed_bytes)
    assert layer.weight_scale.shape == (96, 4)
    assert torch.equal(layer.weight_scale_2, torch.ones(2))

    moe = prq.ModelOptPrqMoEMethod(_moe_config(), algo, 64)
    with pytest.raises(ValueError, match="must align to 128"):
        moe.create_weights(layer, 4, 256, 64, torch.bfloat16)
    moe.create_weights(layer, 4, 256, 512, torch.bfloat16)
    assert layer.w13_weight.shape == (4, 512, seed_bytes)
    assert layer.w2_weight.shape == (4, 256, 2 * seed_bytes)
    assert layer.w13_weight_scale.shape == (4, 512, 4)
    assert layer.w2_weight_scale.shape == (4, 256, 8)
    assert layer.w13_weight_scale_2.shape == (4, 1)
    assert layer.w2_weight_scale_2.shape == (4,)


def _b12x_gpu():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (12, 0),
        (12, 1),
    ):
        return False
    try:
        prq._require_b12x_prq("PRQ2")
        from b12x._lib.prq_codec import E2M1_VALUES  # noqa: F401
    except (ImportError, ValueError):
        return False
    return True


_GPU_SKIP = pytest.mark.skipif(
    not _b12x_gpu(), reason="requires B12X with PRQ support on an SM12x GPU"
)


def _planes(lead, rows, k, algo, group):
    seeds = torch.randint(
        0, 256, (*lead, rows, prq._seed_bytes(algo, k)), dtype=torch.uint8
    )
    signs = torch.randint(0, 2, (*lead, rows, k // group)) * 2 - 1
    scales = (signs / (2.64 * k**0.5)).to(torch.float8_e4m3fn)
    return seeds.cuda(), scales.cuda()


def _dequant(seeds, scales, algo, group):
    from b12x._lib.prq_codec import E2M1_VALUES, P1_CODEBOOKS, P2, P3, expand_words

    codec, dtype = {
        "PRQ1": (P1_CODEBOOKS["dual32"], torch.uint16),
        "PRQ2": (P2, torch.uint16),
        "PRQ3": (P3, torch.int32),
    }[algo]
    words = expand_words(codec, seeds.view(dtype))
    nibbles = (words.unsqueeze(-1) >> (4 * torch.arange(8, device=seeds.device))) & 15
    vals = torch.tensor(E2M1_VALUES, device=seeds.device)[nibbles.flatten(-2)]
    return vals * scales.float().repeat_interleave(group, dim=-1)


def _a4(x, gs):
    # Match B12X threshold comparisons. Apply the global scale after the GEMM.
    blocks = x.float().unflatten(-1, (-1, 16))
    mag = blocks.abs()
    scale = (mag.amax(-1, keepdim=True) * gs / 6).clamp_max(448)
    scale = scale.to(torch.float8_e4m3fn).float()
    step = scale / gs
    thresholds = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
    code = sum(
        (mag >= step * t if i % 2 else mag > step * t).long()
        for i, t in enumerate(thresholds)
    )
    values = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    return (values[code] * blocks.sign() * scale).view_as(x)


def _assert_rel_close(out, reference, tol=0.05):
    reference = reference.float()
    err = (out.float() - reference).norm(dim=-1) / reference.norm(dim=-1).clamp_min(
        1e-12
    )
    worst = err.max().item()
    assert worst < tol, f"relative row error {worst:.4f} >= {tol}"


_PARITY_RECIPES = [("PRQ1", 16), ("PRQ2", 128), ("PRQ3", 32)] + [
    (algo, group) for algo in prq.PRQ_QUANT_ALGOS for group in (64, 256)
]


_CASES = [(a, g, None) for a, g in _PARITY_RECIPES] + [("PRQ2", 128, kNvfp4Dynamic)]


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group,prefill", _CASES)
def test_prq_dense_gpu_parity(algo, group, prefill, tp1):
    torch.manual_seed(0)
    method = prq.ModelOptPrqLinearMethod(algo, group, prefill)
    layer = torch.nn.Module()
    with torch.device("cuda"):
        method.create_weights(
            layer, 512, [128, 128], 512, 256, torch.bfloat16, weight_loader=None
        )
    seeds, scales = _planes((), 256, 512, algo, group)
    layer.weight.copy_(seeds)
    layer.weight_scale.copy_(scales)
    layer.weight_scale_2.fill_(2.0)
    layer.input_scale.fill_(1 / 448)
    config = VllmConfig()
    with set_current_vllm_config(config):
        method.process_weights_after_loading(layer)
    assert layer.weight.numel() == 0
    weight = _dequant(seeds, scales, algo, group) * 2
    x = (torch.randn(300, 512, device="cuda") * 0.125).bfloat16()
    for rows, a4 in (
        ((17, False), (17, True)) if prefill else ((1, False), (300, False))
    ):
        gs = layer.input_scale[0].reciprocal()
        ref = x[:rows].float() @ weight.T
        if a4:
            ref = (_a4(x[:rows], gs) @ weight.T) / gs
        with set_forward_context(
            None, config, batch_descriptor=BatchDescriptor(rows, prefill_only=a4)
        ):
            _assert_rel_close(method.apply(layer, x[:rows]), ref)


@_GPU_SKIP
@torch.inference_mode()
@pytest.mark.parametrize("algo,group,prefill", _CASES)
def test_prq_moe_gpu_graph_parity(algo, group, prefill, workspace_init):
    """Per-expert weight_scale_2 on both routed projections, eagerly
    and in a replayed CUDA graph."""
    torch.manual_seed(0)
    e, h, i, top_k = 4, 512, 256, 2
    method = prq.ModelOptPrqMoEMethod(_moe_config(h, i, e, top_k), algo, group, prefill)
    layer = torch.nn.Module()
    with torch.device("cuda"):
        method.create_weights(layer, e, h, i, torch.bfloat16)
    w13, w2 = _planes((e,), i, h, algo, group), _planes((e,), h, i, algo, group)
    s13 = torch.tensor([2.0, 4.0, 2.0, 4.0], device="cuda")
    s2 = torch.tensor([4.0, 2.0, 2.0, 4.0], device="cuda")
    for name, value in zip(
        ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
        (*w13, *w2),
    ):
        getattr(layer, name).copy_(value)
    layer.w13_weight_scale_2.copy_(s13[:, None])
    layer.w2_weight_scale_2.copy_(s2)
    layer.w13_input_scale.fill_(1 / 448)
    layer.w2_input_scale.fill_(1 / 448)
    gs = layer.w13_input_scale[0].reciprocal()
    layer.activation = MoEActivation.RELU2_NO_MUL
    layer.apply_router_weight_on_input = False
    layer.global_num_experts, layer.expert_map = e, None
    layer._expert_routing_tables = lambda: None
    config = VllmConfig()
    with set_current_vllm_config(config):
        method.process_weights_after_loading(layer)
    up = _dequant(*w13, algo, group) * s13[:, None, None]
    down = _dequant(*w2, algo, group) * s2[:, None, None]

    def reference(x, weights, ids):
        def project(x, weight):
            inputs = _a4(x, gs) if a4 else x.float()
            out = torch.einsum("tjk,tjnk->tjn", inputs, weight[ids])
            return out / gs if a4 else out

        act = torch.relu(project(x[:, None, :], up)) ** 2
        out = project(act.bfloat16(), down)
        return (out * weights[..., None]).sum(1)

    for tokens, a4 in (
        ((17, False), (17, True)) if prefill else ((1, False), (129, False))
    ):
        x = (torch.randn(tokens, h, device="cuda") * 0.125).bfloat16()
        scores = torch.randn(tokens, e, device="cuda", dtype=torch.bfloat16)
        weights, ids, _ = fused_topk(x, scores, top_k, renormalize=False)

        with set_forward_context(
            None, config, batch_descriptor=BatchDescriptor(tokens, prefill_only=a4)
        ):
            eager = method.apply(layer, x, weights, ids, None, None)
            _assert_rel_close(eager, reference(x, weights, ids))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = method.apply(layer, x, weights, ids, None, None)
        x.normal_(std=0.125)
        new_weights, new_ids, _ = fused_topk(x, scores, top_k, renormalize=False)
        weights.copy_(new_weights)
        ids.copy_(new_ids)
        graph.replay()
        _assert_rel_close(output, reference(x, weights, ids))
        graph.reset()
