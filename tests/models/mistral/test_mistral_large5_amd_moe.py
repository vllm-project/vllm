# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.models.mistral.mistral_large5.amd import mlp
from vllm.models.mistral.mistral_large5.amd.mlp import clamped_relu2
from vllm.models.mistral.mistral_large5.amd.moe import sigmoid_bias_routing
from vllm.models.mistral.mistral_large5.amd.mxfp4_routed_experts import (
    MistralMxfp4TritonExperts,
    _checked_weight_loader,
    _validate_pair,
    fused_mxfp4_experts,
)


@pytest.mark.parametrize("round_clamp", [False, True])
def test_tanh_clamped_squared_relu(round_clamp):
    x = torch.linspace(-48, 48, 257).bfloat16()
    clamped = 16.0 * torch.tanh(x.float() / 16.0)
    if round_clamp:
        clamped = clamped.bfloat16()
    expected = clamped.clamp_min(0).square().bfloat16()
    torch.testing.assert_close(
        clamped_relu2(x, 16.0, round_clamp=round_clamp), expected
    )
    assert clamped_relu2(x, 16.0)[-1] < 16**2
    assert clamped_relu2(x, 16.0)[0] == 0


@pytest.mark.parametrize("bias_space", ["logit", "score"])
def test_router_bias_selects_but_does_not_weight(bias_space):
    logits = torch.tensor([[2.0, 0.0, -2.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    bias = torch.tensor([0.0, 0.0, 0.6])
    weights, ids = sigmoid_bias_routing(
        logits,
        logits,
        2,
        True,
        router_biases=bias,
        bias_space=bias_space,
        routed_scale=2.5,
        is_padding=torch.tensor([False, False, True]),
    )
    expected = torch.tensor([[0, 1 if bias_space == "logit" else 2], [2, 0]])
    torch.testing.assert_close(ids[:2].long(), expected)
    scores = logits[:2].sigmoid().gather(-1, expected)
    torch.testing.assert_close(weights[:2], 2.5 * scores / scores.sum(-1, keepdim=True))
    assert ids[-1].tolist() == [-1, -1]
    assert weights[-1].tolist() == [0.0, 0.0]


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
    load = _checked_weight_loader(base.copy, tp_size=4, packed=True)
    param = torch.empty(1, 96, 3, dtype=torch.uint8)
    expected = (120 + torch.arange(12, dtype=torch.uint8)).repeat(96, 1)
    scale = expected.view(torch.float8_e8m0fnu)
    assert load(param, scale, "w2_weight_scale", "w2", 0, return_success=True)
    with pytest.raises(ValueError, match="expected"):
        load(param, scale[:, :-1], "w2_weight_scale", "w2", 0)
    with pytest.raises(ValueError, match="torch.uint8"):
        load(param, scale.float(), "w2_weight_scale", "w2", 0)


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("tokens", [3, 73])
def test_native_mxfp4_gfx950_matches_tp_sharded_reference(tp, tokens):
    if not MistralMxfp4TritonExperts._supports_current_device():
        pytest.skip("native MXFP4 experts require ROCm gfx950")

    from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
        dequantize_mxfp4_e8m0,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )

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

    def qdq(a):
        return dequant_mxfp8_to_bf16(*mxfp8_e4m3_quantize(a)).float()

    x_qdq = qdq(x)
    tp_actual, tp_expected = [], []
    for rank in range(tp):
        start, stop = rank * (full_i // tp), (rank + 1) * (full_i // tp)
        q1 = w1[:, start:stop, :].contiguous()
        a1 = s1[:, start:stop, :].contiguous()
        q2 = w2[:, :, start // 2 : stop // 2].contiguous()
        a2 = s2[:, :, start // 32 : stop // 32].contiguous()
        actual = fused_mxfp4_experts(x, q1, a1, q2, a2, ids, weights, 16.0)
        dense1 = dequantize_mxfp4_e8m0(q1, a1, torch.bfloat16).float()
        dense2 = dequantize_mxfp4_e8m0(q2, a2, torch.bfloat16).float()
        mapped = ids.clamp_min(0).long()
        intermediate = torch.einsum("mh,mkih->mki", x_qdq, dense1[mapped]).bfloat16()
        act = clamped_relu2(intermediate, 16.0, round_clamp=True)
        act = qdq(act.flatten(0, 1)).reshape_as(act)
        expected = (
            (torch.einsum("mki,mkhi->mkh", act, dense2[mapped]) * weights[..., None])
            .sum(dim=1)
            .bfloat16()
        )
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.005)
        assert actual[-1].count_nonzero() == 0
        tp_actual.append(actual)
        tp_expected.append(expected)
    torch.testing.assert_close(sum(tp_actual), sum(tp_expected), rtol=0.03, atol=0.01)
