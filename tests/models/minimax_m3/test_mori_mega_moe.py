# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regressions for MiniMax-M3's MoRI experts."""

import os
import sys
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from transformers import PreTrainedConfig

from vllm.forward_context import DPMetadata, ForwardContext, override_forward_context
from vllm.model_executor.kernels.linear.mxfp8.aiter import AiterFlyDSLMxfp8LinearKernel
from vllm.models.minimax_m3.amd import mori_mega_moe as moe
from vllm.models.minimax_m3.amd.akr_gemm import AkrMxfp8LinearKernel

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

# MoRI's MegaMoeWeights is a NamedTuple.
_Packed = namedtuple("_Packed", "w1 w1_scale w2 w2_scale shared")


class _Op:
    """Routed returns 1. Fused also adds the shared MLP's 2."""

    def __init__(
        self, comm, *, act, swiglu_alpha, m_max, small, shared_inter=None, **kwargs
    ):
        assert act == "swigluoai" and os.environ["MORI_ENABLE_SDMA"] == "1"
        self.fused = shared_inter is not None
        self.capacity = m_max
        assert not self.fused or m_max <= small

    def __call__(self, x, w, ids, *, expert_weights, out, max_tokens):
        assert len(x) <= max_tokens <= self.capacity
        assert not self.fused or expert_weights.shared is not None
        return out.fill_(3 if self.fused else 1)

    vmm_bytes_for = staticmethod(lambda world, *, small, **kw: 0)

    def warmup(self, **kwargs):
        pass

    self_test = close = warmup


@pytest.fixture
def mori(monkeypatch):
    def pack(w1, s1, w2, s2, shared=None):
        return _Packed(w1 + 1, s1, w2, s2, shared)

    mega = SimpleNamespace(
        MegaMoeOp=_Op,
        preshuffle_weights=pack,
        MegaMoeSharedWeights=SimpleNamespace(from_preshuffled=lambda *args: args),
        preshuffle_shared_weights=lambda *args: tuple(t.clone() for t in args),
    )
    ops = SimpleNamespace(mega_moe=mega)
    monkeypatch.setitem(sys.modules, "mori", SimpleNamespace(ops=ops))
    monkeypatch.setitem(sys.modules, "mori.ops", ops)
    monkeypatch.setitem(sys.modules, "mori.ops.mega_moe", mega)
    return mega


def test_backend_gate(default_vllm_config, monkeypatch):
    config = default_vllm_config
    assert not moe.use_mori_mega_moe(config)
    config.kernel_config.moe_backend = "mori_mega_moe"
    pc = config.parallel_config
    pc.enable_expert_parallel = True
    pc.data_parallel_size = pc.data_parallel_size_local = 4
    monkeypatch.setitem(
        sys.modules, "vllm.platforms.rocm", SimpleNamespace(on_gfx950=lambda: True)
    )
    assert moe.use_mori_mega_moe(config)
    # MoRI validates the EP size, dtype and token capacity itself.
    pc.data_parallel_size = pc.data_parallel_size_local = 2
    pc.pipeline_parallel_size = 2
    config.scheduler_config.max_num_batched_tokens = 65536
    assert moe.use_mori_mega_moe(config)
    pc.tensor_parallel_size = 2
    with pytest.raises(NotImplementedError, match="tensor-parallel"):
        moe.use_mori_mega_moe(config)
    pc.tensor_parallel_size = 1
    pc.prefill_context_parallel_size = 2
    with pytest.raises(NotImplementedError, match="PCP"):
        moe.use_mori_mega_moe(config)
    pc.prefill_context_parallel_size = 1
    draft = SimpleNamespace(hf_config=SimpleNamespace(model_type="minimax_m3_mtp"))
    spec = SimpleNamespace(draft_model_config=draft)
    monkeypatch.setattr(config, "speculative_config", spec)
    with pytest.raises(NotImplementedError, match="MTP"):
        moe.use_mori_mega_moe(config)
    draft.hf_config.model_type = "minimax_m3_dspark"
    assert moe.use_mori_mega_moe(config)


@pytest.fixture
def experts(mori, monkeypatch):
    ep = SimpleNamespace(rank_in_group=1, world_size=4, cpu_group=None)
    monkeypatch.setattr(moe, "get_ep_group", lambda: ep)
    monkeypatch.delenv("MM_SMALL", raising=False)
    monkeypatch.setitem(sys.modules, "mori.cco", Mock())
    small = SimpleNamespace(small_supported=lambda **kw: True)
    monkeypatch.setitem(sys.modules, "mori.ops.mega_moe.small", small)
    props = SimpleNamespace(gcnArchName="gfx950", multi_processor_count=256)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda: props)
    config = PreTrainedConfig(
        num_local_experts=8,
        num_experts_per_tok=2,
        hidden_size=64,
        intermediate_size=32,
        swiglu_limit=7.0,
        swiglu_alpha=1.702,
    )
    return moe.MiniMaxM3MoriMegaMoEExperts(moe.MoriMegaMoERuntime(config, 8192))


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


def test_local_expert_layout_and_reload(experts):
    """EP4 rank 1 owns experts 2 and 3, with gate stacked above up."""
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
    experts.finalize_weights(_shared())
    assert experts.w13_weight[0, 0, 0].item() == 21
    reload = [("2.w1.weight", torch.zeros(32, 32, dtype=torch.uint8))]
    with pytest.raises(NotImplementedError, match="reloading"):
        list(experts.load_weights(reload))


@pytest.mark.parametrize(
    "case,peer_rows,fused",
    [
        ("normal", 512, True),
        ("normal", 513, False),
        ("mixed", 1, False),
    ],
)
def test_shared_path(experts, monkeypatch, case, peer_rows, fused):
    """One incompatible layer disables fusion for the model; 513 rows take
    the routed op."""
    from vllm.distributed.device_communicators import cuda_wrapper

    monkeypatch.setattr(cuda_wrapper, "CudaRTLibrary", Mock())
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)

    monkeypatch.setattr(torch.distributed, "broadcast_object_list", Mock())
    monkeypatch.setenv("MORI_ENABLE_SDMA", "0")
    shared = _shared()
    experts.finalize_weights(shared)
    assert experts.weights.shared[0] is shared.gate_up_proj.weight
    if case == "mixed":
        # A subclass of a supported kernel that shuffles the weights at load.
        other = moe.MiniMaxM3MoriMegaMoEExperts(experts.runtime)
        other.finalize_weights(_shared(AkrMxfp8LinearKernel))
    experts.runtime.initialize(experts.weights)
    assert os.environ["MORI_ENABLE_SDMA"] == "0"
    assert (experts.runtime.fused is not None) == (case == "normal")
    mlp = Mock(side_effect=lambda x: torch.full_like(x, 2))
    dp = DPMetadata(torch.tensor([peer_rows, 1, 1, 1]))
    x = torch.zeros(1, 64, dtype=torch.bfloat16)
    with override_forward_context(ForwardContext({}, {}, {}, dp_metadata=dp)):
        out = experts(x, torch.ones(1, 2), torch.zeros(1, 2), mlp, "qa")
    assert (out == 3).all()
    assert mlp.call_count == mlp.set_prequant.call_count == int(not fused)
