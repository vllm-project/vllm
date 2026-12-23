# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for MiniMax-M3's MoE layers on AITER MegaMoE."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.models.minimax_m3.amd import aiter_mega_moe as moe
from vllm.models.minimax_m3.amd.akr_gemm import AkrMxfp8LinearKernel

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _MegaMoEV2:
    """Routed returns 1. `shared_in`, taken up to 512 rows, adds 2."""

    def __init__(self, *, act, quant, max_tok_per_rank, large_m_state_slots, **kwargs):
        assert (act, quant) == ("swigluoai", "a8w4")
        self.capacity, self.slots = max_tok_per_rank, large_m_state_slots
        self.prepared, self.slot = False, None

    def shared_in_violation(self, max_tokens: int):
        return None if max_tokens <= 512 else "large input"

    def prepare_shared_in(self):
        self.prepared = True

    def bind_layer(self, slot, w1, w1_scale, w2, w2_scale):
        assert 0 <= slot < self.slots
        self.slot = slot

    def forward(self, x, wts, topk_ids, *, max_tokens, shared_in=None):
        assert len(x) <= max_tokens <= self.capacity
        assert wts.dtype == torch.float32 and topk_ids.dtype == torch.int32
        assert shared_in is None or self.prepared
        return torch.full_like(x, 1 if shared_in is None else 3)


@pytest.fixture
def aiter(monkeypatch):
    mega = SimpleNamespace(MegaMoEV2=_MegaMoEV2)
    weights = SimpleNamespace(
        block_major_shared_scales=lambda scale: scale + 1,
        SharedExpertInput=lambda *args: args,
    )
    name = "aiter.ops.flydsl.kernels.mega_moe"
    monkeypatch.setitem(sys.modules, name, mega)
    monkeypatch.setitem(sys.modules, f"{name}.weights", weights)
    ops = SimpleNamespace(
        shuffle_weight_a16w4=lambda w, lanes, gate_up: w + 1,
        shuffle_scale_a16w4=lambda s, experts, gate_up: s,
    )
    monkeypatch.setattr(moe, "rocm_aiter_ops", ops)
    return mega


@pytest.fixture
def config(default_vllm_config):
    config = default_vllm_config
    config.kernel_config.moe_backend = "aiter_mega_moe"
    pc = config.parallel_config
    pc.enable_expert_parallel = True
    pc.data_parallel_size = 4
    pc.all2all_backend = "mori"
    pc.mori_ep_v2 = False
    return config


def test_backend_gate(config):
    assert moe.use_aiter_mega_moe(config)
    config.kernel_config.moe_backend = "auto"
    assert not moe.use_aiter_mega_moe(config)


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("data_parallel_size", 1, "DP attention"),
        ("tensor_parallel_size", 2, "DP attention"),
        ("expert_placement_strategy", "round_robin", "linear"),
        ("enable_eplb", True, "EPLB"),
        ("mori_ep_v2", True, "EPv1"),
    ],
)
def test_backend_refuses(config, field, value, match):
    setattr(config.parallel_config, field, value)
    with pytest.raises(NotImplementedError, match=match):
        moe.use_aiter_mega_moe(config)


@pytest.fixture
def runtime(aiter, monkeypatch):
    ep = SimpleNamespace(rank_in_group=1, world_size=4)
    monkeypatch.setattr(moe, "get_ep_group", lambda: ep)
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    config = PreTrainedConfig(
        num_local_experts=8,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=32,
        swiglu_limit=7.0,
    )
    return moe.AiterMegaMoERuntime(config, 5000)


def _shared(kernel=AiterFlyDSLMxfp8LinearKernel):
    shared = nn.Module()
    for name, k in (("gate_up_proj", 64), ("down_proj", 32)):
        linear = nn.Module()
        linear.weight = torch.zeros(64, k, dtype=torch.uint8)
        linear.weight_scale = torch.zeros(64, k // 32, dtype=torch.uint8)
        linear.scheme = nn.Module()
        linear.scheme.ocp_mx_linear = object.__new__(kernel)
        setattr(shared, name, linear)
    return shared


def test_local_expert_layout(runtime):
    """EP4 rank 1 owns experts 2 and 3, with gate stacked above up."""
    experts = moe.MiniMaxM3AiterMegaMoEExperts(runtime)
    for suffix, divisor in (("weight", 2), ("weight_scale", 32)):
        for i, shard in enumerate(("w1", "w3", "w2")):
            n, k = (64, 32) if shard == "w2" else (32, 64)
            values = torch.arange(8, dtype=torch.uint8) * 10 + i
            tensors = values[:, None, None].expand(8, n, k // divisor)
            weights = [(f"{e}.{shard}.{suffix}", w) for e, w in enumerate(tensors)]
            assert set(experts.load_weights(weights)) == {
                ("w2_" if shard == "w2" else "w13_") + suffix
            }
        for local, val in enumerate((20, 30)):
            w13 = getattr(experts, "w13_" + suffix)[local]
            assert (w13[:32] == val).all() and (w13[32:] == val + 1).all()
            assert (getattr(experts, "w2_" + suffix)[local] == val + 2).all()
    storage = experts.w13_weight.data_ptr()
    experts.finalize_weights(_shared())
    assert experts.w13_weight[0, 0, 0].item() == 21
    assert experts.w13_weight.data_ptr() == storage


def test_reload_is_refused_before_any_write(runtime):
    experts = moe.MiniMaxM3AiterMegaMoEExperts(runtime)
    with pytest.raises(NotImplementedError, match="Weight updates"):
        reload_weights(Mock(), experts, iter([]), None, is_checkpoint_format=False)


def test_second_finalize_is_refused(runtime):
    """Sparse weight transfer ends in finalize_model_weights, not reload_weights."""
    experts = moe.MiniMaxM3AiterMegaMoEExperts(runtime)
    experts.finalize_weights(_shared())
    before = experts.w2_weight.clone()
    with pytest.raises(NotImplementedError, match="Weight updates"):
        experts.finalize_weights(_shared())
    assert torch.equal(experts.w2_weight, before)


def test_shared_weight_layouts(runtime):
    """AITER's linears share their shuffled storage; other kernels' layouts are
    not read."""
    shared = _shared()
    weights = moe._shared_expert_weights(shared)
    assert weights is not None
    assert weights[0].data_ptr() == shared.gate_up_proj.weight.data_ptr()
    assert (weights[1] == 1).all()
    assert moe._shared_expert_weights(_shared(AkrMxfp8LinearKernel)) is None


@pytest.mark.parametrize(
    "kernel,peer_rows,fused",
    [
        (AiterFlyDSLMxfp8LinearKernel, 512, True),
        (AiterFlyDSLMxfp8LinearKernel, 513, False),
        (AkrMxfp8LinearKernel, 1, False),
    ],
)
def test_shared_path(runtime, kernel, peer_rows, fused):
    """The busiest rank's rows pick the path; without fusion the shared MLP
    runs on the prequantized rows."""
    layers = [moe.MiniMaxM3AiterMegaMoEExperts(runtime) for _ in range(2)]
    for layer in layers:
        layer.finalize_weights(_shared(kernel))
    mlp = Mock(side_effect=lambda x: torch.full_like(x, 2))
    dp = DPMetadata(torch.tensor([peer_rows, 1, 1, 1]))
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    qa = SimpleNamespace(
        data=torch.zeros(1, 64, dtype=torch.float8_e4m3fn),
        scale=torch.zeros(1, 2, dtype=torch.uint8),
    )
    ids = torch.zeros(1, 2, dtype=torch.int32)
    with override_forward_context(ForwardContext({}, {}, {}, dp_metadata=dp)):
        for slot, layer in enumerate(layers):
            out = layer(x, torch.ones(1, 2), ids, mlp, qa)
            assert (out == 3).all() and runtime.op.slot == slot
    assert runtime.op.slots == 2 and runtime.op.capacity == 8192
    assert mlp.call_count == mlp.set_prequant.call_count == 2 * int(not fused)
