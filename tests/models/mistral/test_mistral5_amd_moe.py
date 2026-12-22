# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.kernels.moe.modular_kernel_tools import common as moe_tools
from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.config import VllmConfig
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.rocm_triton_mxfp4_moe import (
    RocmTritonMxfp4Mxfp8Experts,
    _validate_pair,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    make_mxfp4_moe_kernel,
    make_mxfp4_moe_quant_config,
    mxfp4_round_up_hidden_size_and_intermediate_size,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization import get_quantization_config
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.models.mistral.mistral5.amd import mlp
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
    with pytest.raises(NotImplementedError, match="current device"):
        select_mxfp4_moe_backend(_clamped_moe_config(), activation_key=kMxfp8Dynamic)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"moe_backend": "emulation"}, "moe_backend='emulation'"),
        ({"moe_backend": "triton", "has_bias": True}, "expert bias"),
        ({"moe_backend": "triton", "is_lora_enabled": True}, "LoRA"),
        ({"moe_backend": "triton", "in_dtype": torch.float16}, "requires BF16"),
        ({"moe_backend": "triton", "intermediate_size": 80}, "32-element MX blocks"),
        ({"moe_backend": "triton", "activation_clamped_relu2_limit": None}, "limit"),
    ],
)
def test_oracle_rejects_unsupported_packed_config(mock_gfx950, changes, reason):
    with pytest.raises(ValueError, match=reason):
        select_mxfp4_moe_backend(
            replace(_clamped_moe_config(), **changes), activation_key=kMxfp8Dynamic
        )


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


@pytest.mark.parametrize("tp", [2, 4])
def test_packed_tp_slices_keep_weight_and_scale_aligned(tp):
    # Use the same non-gated checkpoint loader routines as the AMD quant method.
    h, full_i = 96, 384
    local_i = full_i // tp
    loader = SimpleNamespace(
        moe_config=SimpleNamespace(
            is_act_and_mul=False, moe_parallel_config=SimpleNamespace(tp_size=tp)
        ),
        _get_hidden_dim=RoutedExperts._get_hidden_dim,
        _narrow_expert_data_for_padding=lambda dst, src, **kw: dst,
    )
    for rank in range(tp):
        i = slice(rank * local_i, (rank + 1) * local_i)
        for packing in (2, 32):
            w1 = (
                torch.arange(full_i * (h // packing)).view(full_i, h // packing)
                + 29 * (torch.arange(full_i)[:, None] // local_i)
            ).to(torch.uint8)
            w2 = (
                torch.arange(h * (full_i // packing), dtype=torch.int64)
                .view(h, full_i // packing)
                .to(torch.uint8)
            )
            local_w1 = torch.zeros_like(w1[:local_i])
            local_w2 = torch.zeros_like(w2[:, : local_i // packing])
            RoutedExperts._load_w13(loader, local_w1, 0, "w1", w1, rank)
            RoutedExperts._load_w2(loader, local_w2, 1, w2, rank)
            torch.testing.assert_close(local_w1, w1[i])
            torch.testing.assert_close(
                local_w2, w2[:, i.start // packing : i.stop // packing]
            )


def test_mxfp4_rejects_mismatched_scale_blocks():
    w = torch.zeros((2, 96, 48), dtype=torch.uint8)
    s = torch.zeros((2, 96, 3), dtype=torch.uint8)
    _validate_pair(w, s, 2, 96, 96)
    with pytest.raises(ValueError, match="E8M0"):
        _validate_pair(w, s[:, :, :2].contiguous(), 2, 96, 96)


@pytest.mark.parametrize("tp", [2, 4])
def test_shared_mlp_tp_shard_outputs_sum_to_dense(monkeypatch, tp):
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(4, 8, generator=rng)
    w1 = torch.randn(12, 8, generator=rng)
    w2 = torch.randn(8, 12, generator=rng)

    class Linear(torch.nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = weight

        def forward(self, x):
            return x @ self.weight.T, None

    def row_parallel(*args, reduce_results, **kwargs):
        assert not reduce_results
        return Linear(w2.chunk(tp, dim=1)[rank])

    monkeypatch.setattr(mlp, "RowParallelLinear", row_parallel)
    out = torch.zeros_like(x)
    for rank in range(tp):
        monkeypatch.setattr(
            mlp,
            "ColumnParallelLinear",
            lambda *a, r=rank, **kw: Linear(w1.chunk(tp)[r]),
        )
        shared = mlp.ClampedReLU2FeedForward(
            hidden_size=8,
            intermediate_size=12,
            clamp_scale=16.0,
            quant_config=None,
            prefix="shared_experts",
            reduce_results=False,
        )
        out += shared(x)
    expected = clamped_relu2(x @ w1.T, 16.0) @ w2.T
    torch.testing.assert_close(out, expected)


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
@pytest.mark.parametrize(("tokens", "invariant"), [(3, False), (73, False), (73, True)])
def test_native_mxfp4_gfx950_matches_tp_sharded_reference(
    workspace_init, monkeypatch, tp, tokens, invariant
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
    e, h, full_i = 4, 96, 384  # local I=192/96; exercise masked K tails.
    x = torch.randn(tokens, h, device=device, dtype=torch.bfloat16)
    ids = torch.arange(2 * tokens, device=device, dtype=torch.int32).view(-1, 2) % e
    ids[-1] = -1
    weights = torch.tensor([0.75, 0.25], device=device).expand(tokens, -1).clone()
    weights[-1] = 0.0
    # Independent random low/high nibbles and independent scales per expert,
    # row and K block catch layout errors and accidental w1/w2 scale swaps.
    w1 = torch.randint(0, 256, (e, full_i, h // 2), dtype=torch.uint8, device=device)
    w2 = torch.randint(0, 256, (e, h, full_i // 2), dtype=torch.uint8, device=device)
    s1 = torch.randint(119, 124, (e, full_i, h // 32), dtype=torch.uint8, device=device)
    s2 = torch.randint(119, 124, (e, h, full_i // 32), dtype=torch.uint8, device=device)

    moe = _clamped_moe_config(hidden=h, intermediate=full_i // tp)
    backend, experts = select_mxfp4_moe_backend(moe, activation_key=kMxfp8Dynamic)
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
