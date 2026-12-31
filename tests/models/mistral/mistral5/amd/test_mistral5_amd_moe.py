# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
from tests.kernels.moe.modular_kernel_tools import common as moe_tools
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig
from vllm.config.quantization import QuantSpec, layer_target_spec_scope
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
    _expert_gemm_config,
    _validate_pair,
    fused_mxfp4_experts,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    mxfp4_round_up_hidden_size_and_intermediate_size,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Static,
    kMxfp8Dynamic,
)
from vllm.models.mistral.mistral5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral5.amd.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral5.amd.mxfp4_routed_experts import (
    MistralMxfp4Mxfp8MoEMethod,
    _checked_weight_loader,
)
from vllm.models.mistral.mistral5.quant_config import Mistral5QuantConfig
from vllm.platforms import current_platform

BACKEND = Mxfp4MoeBackend.ROCM_TRITON_MXFP4_MXFP8


def _clamped_moe_config(*, hidden=96, intermediate=96):
    moe = make_dummy_moe_config(
        num_experts=4,
        experts_per_token=2,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
    )
    return replace(moe, activation_clamped_relu2_limit=16.0)


@pytest.fixture
def mock_gfx950(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        RocmTritonMxfp4Mxfp8Experts,
        "_supports_current_device",
        staticmethod(lambda: True),
    )


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_shared_config_selects_packed_gfx950_experts(mock_gfx950, backend):
    config = Mistral5QuantConfig.from_config({"mxfp8_linears": True})
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = replace(_clamped_moe_config(), moe_backend=backend)
    method = config.get_quant_method(layer, "model.layers.0.mlp.experts")
    assert isinstance(method, MistralMxfp4Mxfp8MoEMethod)
    assert (method.mxfp4_backend, method.experts_cls) == (
        BACKEND,
        RocmTritonMxfp4Mxfp8Experts,
    )
    assert mxfp4_round_up_hidden_size_and_intermediate_size(BACKEND, 96, 192) == (
        96,
        192,
    )


def test_mistral5_uses_shared_quant_registry():
    assert get_quantization_config("mistral5") is Mistral5QuantConfig


def test_oracle_auto_checks_gfx950(mock_gfx950, monkeypatch):
    monkeypatch.setattr(
        RocmTritonMxfp4Mxfp8Experts,
        "_supports_current_device",
        staticmethod(lambda: False),
    )
    with pytest.raises(
        (NotImplementedError, ValueError), match="current device|EMULATION"
    ):
        MistralMxfp4Mxfp8MoEMethod(_clamped_moe_config())


def test_oracle_auto_does_not_fall_back_for_expert_parallelism(mock_gfx950):
    moe = _clamped_moe_config()
    moe.moe_parallel_config = replace(moe.moe_parallel_config, use_ep=True)
    with pytest.raises(
        (NotImplementedError, ValueError), match="parallel config|EMULATION"
    ):
        MistralMxfp4Mxfp8MoEMethod(moe)


@pytest.mark.parametrize("backend", ["auto", "triton"])
def test_oracle_rejects_bf16_activation_override(mock_gfx950, backend):
    with (
        layer_target_spec_scope(QuantSpec(activation=None)),
        pytest.raises(
            (NotImplementedError, ValueError),
            match="does not support|No MXFP4 MoE backend|EMULATION",
        ),
    ):
        MistralMxfp4Mxfp8MoEMethod(replace(_clamped_moe_config(), moe_backend=backend))


def test_oracle_rejects_emulation_for_clamped_relu2(mock_gfx950):
    moe = replace(_clamped_moe_config(), moe_backend="emulation")
    with pytest.raises(ValueError, match="backend 'EMULATION'"):
        MistralMxfp4Mxfp8MoEMethod(moe)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"has_bias": True}, "expert bias"),
        ({"is_lora_enabled": True}, "LoRA"),
        ({"in_dtype": torch.float16}, "requires BF16"),
        ({"intermediate_size": 80}, "32-element MX blocks"),
        ({"activation_clamped_relu2_limit": None}, "limit"),
    ],
)
def test_packed_expert_rejects_unsupported_config(mock_gfx950, changes, reason):
    moe = replace(_clamped_moe_config(), **changes)
    supported, rejection = RocmTritonMxfp4Mxfp8Experts.is_supported_config(
        RocmTritonMxfp4Mxfp8Experts,
        moe,
        kMxfp4Static,
        kMxfp8Dynamic,
        moe.activation_format,
    )
    assert not supported
    assert rejection is not None and reason in rejection


def test_mxfp4_kernel_creation_runs_standard_validation(mock_gfx950):
    scale = torch.empty(4, 96, 3, dtype=torch.uint8)
    quant = make_mxfp4_moe_quant_config(BACKEND, scale, scale)
    assert quant is not None
    with pytest.raises(ValueError, match="parallel config"):
        moe = _clamped_moe_config()
        moe.moe_parallel_config = replace(moe.moe_parallel_config, use_ep=True)
        make_mxfp4_moe_kernel(quant, moe, RocmTritonMxfp4Mxfp8Experts, BACKEND)


def test_modular_harness_propagates_clamp_limit(monkeypatch):
    moe = _clamped_moe_config()
    monkeypatch.setattr(moe_tools, "get_tensor_model_parallel_world_size", lambda: 1)
    group = SimpleNamespace(world_size=1)
    monkeypatch.setattr(moe_tools, "get_pcp_group", lambda: group)
    monkeypatch.setattr(moe_tools, "get_dp_group", lambda: group)
    config = moe_tools.Config(
        Ms=4,
        K=96,
        N=96,
        E=4,
        topks=2,
        dtype=torch.bfloat16,
        quant_config=None,
        prepare_finalize_type=moe_tools.mk.FusedMoEPrepareAndFinalizeModular,
        fused_experts_type=RocmTritonMxfp4Mxfp8Experts,
        world_size=1,
        activation=moe.activation,
    )
    moe_config = moe_tools.make_moe_config(config, VllmConfig())
    assert moe_config.activation_clamped_relu2_limit == 16.0


def test_tanh_clamped_squared_relu():
    x = torch.linspace(-48, 48, 257).bfloat16()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    expected = clamped.clamp_min(0).square().bfloat16()
    torch.testing.assert_close(clamped_relu2(x, 16.0), expected)
    assert clamped_relu2(x, 16.0)[-1] < 16**2
    assert clamped_relu2(x, 16.0)[0] == 0


@pytest.mark.parametrize("bias_space", ["logit", "score"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_router_bias_selects_but_does_not_weight(bias_space, device):
    if device == "cuda":
        from vllm.platforms import current_platform

        if not current_platform.is_rocm():
            pytest.skip("requires ROCm")
    logits = torch.tensor(
        [[2.0, 0.0, -2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], device=device
    )
    bias = torch.tensor([0.0, 0.0, 0.6], device=device)
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=bias,
        bias_space=bias_space,
        routed_scale=2.5,
        is_padding=torch.tensor([False, False, True], device=device),
    )
    expected = torch.tensor(
        [[0, 1 if bias_space == "logit" else 2], [2, 0]], device=device
    )
    torch.testing.assert_close(ids[:2].long(), expected)
    scores = logits[:2].sigmoid().gather(-1, expected)
    torch.testing.assert_close(weights[:2], 2.5 * scores / scores.sum(-1, keepdim=True))
    assert ids[-1].tolist() == [-1, -1]
    assert weights[-1].tolist() == [0.0, 0.0]


def test_router_published_shape_matches_cpu_with_cutoff_tie():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    experts, topk = 512, 10
    logits = torch.stack(
        (torch.ones(experts), torch.linspace(-2, 2, experts), torch.zeros(experts))
    )
    bias = torch.zeros(experts)
    bias[-1] = 0.5
    padding = torch.tensor([False, False, True])

    def route(device):
        x = logits.to(device)
        return sigmoid_bias_routing(
            x,
            x,
            topk,
            True,
            router_biases=bias.to(device),
            bias_space="logit",
            routed_scale=2.5,
            is_padding=padding.to(device),
        )

    expected_weights, expected_ids = route("cpu")
    assert expected_ids[0].tolist() == [experts - 1, *range(topk - 1)]
    weights, ids = route("cuda")
    torch.testing.assert_close(ids.cpu(), expected_ids)
    torch.testing.assert_close(weights.cpu(), expected_weights)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_logit_bias_router_nan_does_not_win_tie(device):
    if device == "cuda" and not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    logits = torch.tensor([[float("nan"), 1.0, 1.0, 1.0]], device=device)
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=torch.zeros(4, device=logits.device),
        bias_space="logit",
        routed_scale=1.0,
    )
    assert ids.tolist() == [[1, 2]]
    torch.testing.assert_close(weights, torch.full_like(weights, 0.5))


def test_mxfp4_rejects_mismatched_scale_blocks():
    w = torch.zeros((2, 96, 48), dtype=torch.uint8)
    s = torch.zeros((2, 96, 3), dtype=torch.uint8)
    _validate_pair(w, s, 2, 96, 96)
    with pytest.raises(ValueError, match="E8M0"):
        _validate_pair(w, s[:, :, :2].contiguous(), 2, 96, 96)


def test_packed_loader_keeps_e8m0_codes_and_rejects_short_scale():
    class Loader:
        def copy(self, param, src, name, shard, expert, *, return_success):
            del name, shard, expert
            torch.testing.assert_close(src, expected)
            return return_success

    base = Loader()
    load = _checked_weight_loader(base.copy, tp_size=4)
    param = torch.empty(1, 96, 3, dtype=torch.uint8)
    expected = (120 + torch.arange(12, dtype=torch.uint8)).repeat(96, 1)
    scale = expected.view(torch.float8_e8m0fnu)
    assert load(param, scale, "w2_weight_scale", "w2", 0, return_success=True)
    with pytest.raises(ValueError, match="expected"):
        load(param, scale[:, :-1], "w2_weight_scale", "w2", 0)
    with pytest.raises(ValueError, match="torch.uint8"):
        load(param, scale.float(), "w2_weight_scale", "w2", 0)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("topk", [2, 10])
@pytest.mark.parametrize(("tokens", "invariant"), [(3, False), (73, False), (73, True)])
def test_native_mxfp4_gfx950_matches_tp_sharded_reference(
    workspace_init, monkeypatch, tp, topk, tokens, invariant
):
    if not RocmTritonMxfp4Mxfp8Experts._supports_current_device():
        pytest.skip("native MXFP4 experts require ROCm gfx950")

    import vllm.envs as envs
    from tests.kernels.moe.modular_kernel_tools.common import (
        WeightTensors,
        reference_mxfp4_mxfp8_moe,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", invariant)
    torch.manual_seed(42)
    device = "cuda"
    e, h, full_i = max(4, topk + 1), 96, 384  # local I=192/96; masked K tails.
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    if topk == 10:
        # A large single input exercises saturation without GEMM1 cancellation
        # at BF16 or MXFP8 rounding boundaries.
        x[1].zero_()
        x[1, 0] = 256
    ids = torch.arange(topk * tokens, device=device, dtype=torch.int32)
    ids = ids.view(tokens, topk) % e
    ids[0, -1] = -1
    ids[-1] = -1
    if topk == 2:
        weights = torch.tensor([0.75, 0.25], device=device)
    else:
        weights = torch.arange(topk, 0, -1, device=device, dtype=torch.float32)
        weights /= weights.sum()
    weights = weights.expand(tokens, -1).clone()
    weights.masked_fill_(ids < 0, 0.0)
    # Independent random low/high nibbles and independent scales per expert,
    # row and K block catch layout errors and accidental w1/w2 scale swaps.
    w1 = torch.randint(0, 256, (e, full_i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, full_i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, full_i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, full_i // 32), dtype=torch.uint8, device=device)

    moe = replace(
        _clamped_moe_config(hidden=h, intermediate=full_i // tp),
        num_experts=e,
        num_local_experts=e,
        num_logical_experts=e,
        experts_per_token=topk,
    )
    method = MistralMxfp4Mxfp8MoEMethod(moe)
    backend, experts = method.mxfp4_backend, method.experts_cls
    assert backend == BACKEND
    tp_actual, tp_expected = [], []
    for rank in range(tp):
        start, stop = rank * (full_i // tp), (rank + 1) * (full_i // tp)
        q1 = w1[:, start:stop, :].contiguous()
        a1 = s1[:, start:stop, :].contiguous()
        q2 = w2[:, :, start // 2 : stop // 2].contiguous()
        a2 = s2[:, :, start // 32 : stop // 32].contiguous()
        quant = make_mxfp4_moe_quant_config(backend, a1, a2)
        assert quant is not None
        kernel = make_mxfp4_moe_kernel(quant, moe, experts, backend)
        actual = kernel.apply(
            x,
            q1,
            q2,
            weights,
            ids,
            activation=moe.activation,
            global_num_experts=e,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
        assert isinstance(actual, torch.Tensor)
        expected = reference_mxfp4_mxfp8_moe(
            x, WeightTensors(q1, q2, a1, a2), ids, weights, 16.0
        )
        if invariant:
            short = kernel.apply(
                x[:3],
                q1,
                q2,
                weights[:3],
                ids[:3],
                activation=moe.activation,
                global_num_experts=e,
                expert_map=None,
                apply_router_weight_on_input=False,
            )
            torch.testing.assert_close(short, actual[:3], rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.005)
        assert actual[-1].count_nonzero() == 0
        tp_actual.append(actual)
        tp_expected.append(expected)
    torch.testing.assert_close(sum(tp_actual), sum(tp_expected), rtol=0.03, atol=0.01)


def test_nano_mxfp4_tile_selection(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    shape = (512, 10, 768, 4096)
    assert _expert_gemm_config(64, *shape) == (16, 32, 256, 2)
    assert _expert_gemm_config(65, *shape) == (32, 128, 256, 4)
    assert _expert_gemm_config(8193, *shape) == (32, 64, 128, 4)
    assert _expert_gemm_config(64, 512, 10, 768, 2048) == (16, 64, 128, 4)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert _expert_gemm_config(65, *shape) == (16, 64, 128, 4)


@pytest.mark.parametrize("tokens", [1, 64, 65])
def test_nano_mxfp4_tiles_match_default(workspace_init, monkeypatch, tokens):
    if not RocmTritonMxfp4Mxfp8Experts._supports_current_device():
        pytest.skip("native MXFP4 experts require ROCm gfx950")

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    torch.manual_seed(42)
    hidden, intermediate, topk = 768, 4096, 10
    # Route only to the first 11 experts. Slicing off unused experts selects
    # the default tiles without duplicating weights or changing the problem.
    live = topk + 1

    def packed(n, k):
        w = torch.empty((512, n, k // 2), dtype=torch.uint8, device="cuda")
        s = torch.empty((512, n, k // 32), dtype=torch.uint8, device="cuda")
        w[:live].random_(0, 256)
        s[:live].random_(119, 124)
        return w, s

    w1, s1 = packed(intermediate, hidden)
    w2, s2 = packed(hidden, intermediate)
    x = torch.randn((tokens, hidden), device="cuda", dtype=torch.bfloat16)
    scores = torch.randn((tokens, live), device="cuda")
    weights, ids = scores.topk(topk)
    ids = ids.int()
    ids[0, -1] = -1
    weights = weights.softmax(-1)

    def run(e):
        out = torch.empty_like(x)
        up = x.new_empty((tokens * topk, intermediate))
        down = x.new_empty((tokens * topk, 2 * hidden))
        fused_mxfp4_experts(
            out, x, w1[:e], s1[:e], w2[:e], s2[:e], ids, weights, up, down, 16.0
        )
        return up, down.view(torch.float32), out

    for actual, expected in zip(run(512), run(live)):
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
