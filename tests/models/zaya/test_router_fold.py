# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's router fold (additional_config={"zaya_router_fold": true}): the
folded weights are derived buffers that a reload refreshes in place, their
FP64 math is the router's down_proj, and on a real checkpoint the folded
routes agree with the stock router's."""

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.platforms import current_platform
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

MODEL = "Zyphra/ZAYA1-8B"

HIDDEN, Q, PROJ, ROUTER = 64, 32, 48, 16


class _Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(HIDDEN))
        self.variance_epsilon = 1e-6


def _linear(in_features: int, out_features: int) -> nn.Linear:
    linear = nn.Linear(in_features, out_features)
    linear.quant_method = UnquantizedLinearMethod()
    return linear


class _Layer(nn.Module):
    """The parameters of a ZayaDecoderLayer that the fold reads."""

    def __init__(self):
        from vllm.models.zaya.nvidia.norm import ZayaResidualScaling

        super().__init__()
        self.input_layernorm, self.post_attention_layernorm = _Norm(), _Norm()
        self.self_attn = nn.Module()
        self.self_attn.o_proj = _linear(Q, HIDDEN)
        self.self_attn.qkv_proj = nn.Module()
        self.self_attn.qkv_proj.proj = _linear(HIDDEN, PROJ)
        self.post_attention_residual_scale = ZayaResidualScaling(HIDDEN)
        self.mlp = nn.Module()
        self.mlp.is_sequence_parallel = False
        self.mlp.gate = nn.Module()
        self.mlp.gate.down_proj = _linear(HIDDEN, ROUTER)


def _weights(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, param in _Layer().state_dict().items():
        value = torch.randn(param.shape, generator=g)
        if name.endswith(("layernorm.weight", "_scale")):
            value = value * 0.2 + 1  # norm weights and scales: about 1
        out[name] = value.to(torch.bfloat16)
    return out


def _folded_layer() -> tuple[_Layer, nn.Module]:
    from vllm.models.zaya.nvidia.router_fold import ZayaRouterFold

    layer = _Layer().to(torch.bfloat16)
    assert ZayaRouterFold.supported(layer, 1)
    assert not ZayaRouterFold.supported(layer, 0)
    layer.router_fold = ZayaRouterFold(layer)
    return layer, layer.router_fold


def test_reload_refreshes_in_place():
    layer, fold = _folded_layer()
    names = set(_Layer().state_dict())
    assert set(layer.state_dict()) == names  # the fold adds no state
    first = _weights(0)
    layer.load_state_dict(first)
    fold.refresh()
    snapshot = {k: v.clone() for k, v in fold.named_buffers()}
    pointers = {k: v.data_ptr() for k, v in fold.named_buffers()}

    # The same weights again: same buffers, same storage, parameters untouched
    layer.load_state_dict(first)
    fold.refresh()
    for name, buffer in fold.named_buffers():
        assert torch.equal(buffer, snapshot[name]), name
        assert buffer.data_ptr() == pointers[name], name
    for name, value in layer.state_dict().items():
        assert torch.equal(value, first[name]), name

    # New weights: the buffers equal a fresh fold of them, still in place
    second = _weights(1)
    layer.load_state_dict(second)
    fold.refresh()
    fresh_layer, fresh = _folded_layer()
    fresh_layer.load_state_dict(second)
    fresh.refresh()
    for (name, buffer), (_, expected) in zip(
        fold.named_buffers(), fresh.named_buffers()
    ):
        assert torch.equal(buffer, expected), name
        assert buffer.data_ptr() == pointers[name], name


def test_folded_rows_are_down_proj_fp64():
    """The folded rows give down_proj(norm(r)) in FP64:
    inv * (D1 a + D2 qkv_input / inv' + c) + b,
    with the stored hi/lo rows standing for D1 and D2."""
    layer, fold = _folded_layer()
    layer.load_state_dict(_weights(2))
    fold.refresh()
    f64 = torch.float64
    g = torch.Generator().manual_seed(3)
    rows = 7
    attn_out = torch.randn(rows, Q, generator=g, dtype=f64)
    res = torch.randn(rows, HIDDEN, generator=g, dtype=f64) * 3

    def norm(x, weight):
        inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * inv * weight.to(f64), inv

    qkv_input, inv_in = norm(res, layer.input_layernorm.weight)
    attn = layer.self_attn
    o = attn_out @ attn.o_proj.weight.to(f64).T + attn.o_proj.bias.to(f64)
    post = layer.post_attention_residual_scale
    p = {k: v.to(f64) for k, v in post.named_parameters()}
    r = (o + p["hidden_states_bias"]) * p["hidden_states_scale"]
    r = r + (res + p["residual_bias"]) * p["residual_scale"]
    normed, inv = norm(r, layer.post_attention_layernorm.weight)
    down = layer.mlp.gate.down_proj
    expected = normed @ down.weight.to(f64).T + down.bias.to(f64)

    def folded(weight, bias, n, x):
        wide = x @ weight.to(f64).T
        if bias is not None:
            wide = wide + bias.to(f64)
        assert bias is None or not bool(bias[n:].any())
        return wide[:, n : n + ROUTER] + wide[:, n + ROUTER :]

    t1 = folded(fold.o_weight, fold.o_bias, HIDDEN, attn_out)
    t2 = folded(fold.qkv_weight, fold.qkv_bias, PROJ, qkv_input)
    hidden = inv * (t1 + t2 / inv_in + fold.bias.to(f64)) + down.bias.to(f64)
    error = (hidden - expected).norm() / expected.norm()
    # BF16 hi/lo rows: about 2^-16 relative; one BF16 row would be about 2^-9
    assert error < 1e-4, error


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA or ROCm")
def test_folded_routes_match_stock(vllm_runner, monkeypatch, example_prompts):
    """On real hidden states, each folded layer's top-1 routes against the
    stock router (down_proj of the same normed rows, same router states)."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    prompts = [" ".join([p] * 16) for p in example_prompts]
    with vllm_runner(
        MODEL,
        enforce_eager=True,
        max_model_len=2048,
        enable_chunked_prefill=True,
        max_num_batched_tokens=512,
        enable_prefix_caching=False,
        additional_config={"zaya_router_fold": True},
        # MegaMoE (the SM100 default) takes its input staged by the norm and
        # skips the BF16 normed rows the stock-router check re-routes from
        moe_backend="triton",
    ) as runner:
        llm = runner.llm
        folded, num_layers = llm.apply_model(_install_route_check)[0]
        assert folded == num_layers - 1  # all but the first layer
        runner.generate_greedy(prompts, max_tokens=1)
        flips, rows = llm.apply_model(_route_flips)[0]
    assert rows > 0
    # About 26 per 10^4 serving rows: each path flips 22-23 per 10^4 against an
    # FP64 router
    assert flips / rows < 5e-3, (flips, rows)


_COUNTS: dict[int, list[int]] = {}


def _install_route_check(model) -> tuple[int, int]:
    """Hooks each folded layer's router: the stock routing of the same rows."""
    for i, layer in enumerate(model.model.layers):
        if layer.router_fold is None:
            continue
        _COUNTS[i] = [0, 0]

        def hook(router, args, out, i=i):
            hidden_states, router_states, router_hidden = args
            if router_hidden is None:  # above the row ceiling: stock already
                return
            stock = router.forward(hidden_states, router_states)[0]
            ids, ref = out[0][:, 1].view(torch.int32), stock[:, 1].view(torch.int32)
            skip, ref_skip = out[0][:, 0] == 0, stock[:, 0] == 0
            # The test's own count; CI runs with VLLM_GPU_SYNC_CHECK=error
            with gpu_sync_allowed():
                _COUNTS[i][0] += int(((ids != ref) | (skip != ref_skip)).sum())
            _COUNTS[i][1] += ids.numel()

        layer.mlp.gate.register_forward_hook(hook)
    return len(_COUNTS), len(model.model.layers)


def _route_flips(model) -> tuple[int, int]:
    return sum(c[0] for c in _COUNTS.values()), sum(c[1] for c in _COUNTS.values())
