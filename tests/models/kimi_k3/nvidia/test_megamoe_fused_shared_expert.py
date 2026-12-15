# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 fuses its cross-width shared expert into the MegaMoE launch.

The routed experts run at the 3584-wide latent while the shared expert reads
the full hidden width, so fusing it means: register the shared weights at the
shared width, arm on any checkpoint precision (BF16 requants at load), return
the shared output beside the routed latent, and route the checkpoint's
`shared_experts.*` tensors into the fused layer. No MegaMoE kernel runs here.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP8,
    MegaMoEActivation,
)
from vllm.models.kimi_k3.nvidia.model import KimiK3MegaMoEExperts
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Kimi K3 MegaMoE requires CUDA"
)

HIDDEN = 256
LATENT = 128
ROUTED_INTER = 128
SHARED_INTER = 256
# 256 = 2 * 128: two routed-expert slots of shared intermediate.


def _fake_deep_gemm():
    """A DeepGEMM build whose fp8_fp4_mega_moe takes cross-width shared."""
    def buffer(group, *args, num_shared_experts=0, shared_dtype=None, **kwargs): ...

    def kernel(
        y,
        shared_l1_weights=None,
        shared_l2_weights=None,
        shared_hidden_size=None,
        shared_y=None,
        **kwargs,
    ): ...

    return SimpleNamespace(
        get_symm_buffer_for_mega_moe=buffer,
        fp8_fp4_mega_moe=kernel,
        bf16_mega_moe=kernel,
        nvfp4_mega_moe=kernel,
        get_block_m_for_mega_moe=lambda *args: 8,
        get_block_m_for_nvfp4_mega_moe=lambda *args: 8,
    )


def _shared_mlp(dtype, scale_dtype=torch.float8_e8m0fnu):
    def linear(n, k):
        scale = (
            None
            if scale_dtype is None
            else torch.empty(n, k // 32, dtype=scale_dtype)
        )
        return SimpleNamespace(
            weight=torch.empty(n, k, dtype=dtype), weight_scale_inv=scale
        )

    return SimpleNamespace(
        gate_up_proj=linear(2 * SHARED_INTER, HIDDEN),
        down_proj=linear(HIDDEN, SHARED_INTER),
    )


def _experts(monkeypatch, shared, api=True):
    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: _fake_deep_gemm() if api else SimpleNamespace(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe."
        "check_deep_gemm_mega_moe_supported",
        lambda *args: None,
    )
    return KimiK3MegaMoEExperts(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4),
            compilation_config=SimpleNamespace(static_forward_context={}),
        ),
        num_experts=2,
        num_local_experts=2,
        experts_start_idx=0,
        top_k=1,
        hidden_size=LATENT,
        intermediate_size=ROUTED_INTER,
        activation=MegaMoEActivation("situ"),
        weight_format=MEGA_MOE_MXFP4,
        shared_experts=shared,
        shared_hidden_size=HIDDEN,
        shared_intermediate_size=SHARED_INTER,
        prefix="layers.0.block_sparse_moe.experts",
    )


@pytest.mark.parametrize(
    "dtype,scale_dtype",
    [
        (torch.bfloat16, None),  # The MXFP4 checkpoints' shared expert.
        (torch.float8_e4m3fn, torch.float8_e8m0fnu),  # The NVFP4 checkpoint.
    ],
)
def test_fuses_shared_expert_at_both_checkpoint_precisions(
    monkeypatch, dtype, scale_dtype
):
    """The shared expert fuses from BF16 (requant at load) or MXFP8."""
    experts = _experts(monkeypatch, _shared_mlp(dtype, scale_dtype))
    assert experts.has_fused_shared_experts
    assert experts.num_shared_experts == SHARED_INTER // ROUTED_INTER
    assert experts.shared_spec == MEGA_MOE_MXFP8.routed
    # Shared weights register at the shared width, not the routed latent's.
    assert experts.shared_l1_weight.shape == (2 * SHARED_INTER, HIDDEN)
    assert experts.shared_l2_weight.shape == (HIDDEN, SHARED_INTER)


def test_older_deep_gemm_builds_fall_back(monkeypatch):
    """Without the cross-width kernel parameters, the shared MLP survives."""
    experts = _experts(
        monkeypatch, _shared_mlp(torch.bfloat16, None), api=False
    )
    assert not experts.has_fused_shared_experts
    assert experts.shared_spec is None
    assert not hasattr(experts, "shared_l1_weight")


def test_sharded_shared_mlp_does_not_fuse(monkeypatch):
    """A TP/SP-sharded shared MLP (K3's sequence-parallel layout) falls back."""
    gate_up, down = _shared_mlp(torch.bfloat16, None), None
    gate_up.gate_up_proj = SimpleNamespace(
        weight=torch.empty(2 * SHARED_INTER // 8, HIDDEN, dtype=torch.bfloat16),
        weight_scale_inv=None,
    )
    experts = _experts(monkeypatch, gate_up)
    assert not experts.has_fused_shared_experts


def _load_bf16_shared(monkeypatch):
    """Load a full BF16 shared expert; return the experts module."""
    experts = _experts(monkeypatch, _shared_mlp(torch.bfloat16, None)).cuda()
    torch.manual_seed(0)
    names = {}
    for name, (n, k) in {
        "layers.0.block_sparse_moe.shared_experts.gate_up_proj.weight": (
            2 * SHARED_INTER,
            HIDDEN,
        ),
        "layers.0.block_sparse_moe.shared_experts.down_proj.weight": (
            HIDDEN,
            SHARED_INTER,
        ),
    }.items():
        names[name] = (
            torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.1
        )
    for name, weight in names.items():
        experts.load_shared_expert_weights(name, weight)
    return experts, names


def test_bf16_shared_weights_load_as_mxfp8(monkeypatch):
    """BF16 shared tensors requantize to the shared spec's MXFP8 at load, in
    the kernel layout."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
    )

    experts, names = _load_bf16_shared(monkeypatch)
    gate_up, down = (
        names["layers.0.block_sparse_moe.shared_experts.gate_up_proj.weight"],
        names["layers.0.block_sparse_moe.shared_experts.down_proj.weight"],
    )
    # The stored L1 weights dequantize back to requantized gate/up halves:
    # the 8-row gate/up interleave pairs (2m, 2m+1) in the stored layout.
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )

    l1 = experts.shared_l1_weight.view(torch.float8_e4m3fn)
    assert l1.shape == (2 * SHARED_INTER, HIDDEN)
    # The stored rows are the requantized gate/up halves in the kernel's
    # 8-row interleave; dequantize with the checkpoint halves' own scales
    # (scale placement has its own test below).
    for half_id, half in zip((0, 1), gate_up.chunk(2)):
        values, scales = mxfp8_e4m3_quantize(half.contiguous())
        ref = dequant_mxfp8_to_bf16(values, scales)
        stored = dequant_mxfp8_to_bf16(
            l1.view(-1, 2, 8, HIDDEN)[:, half_id].reshape(-1, HIDDEN),
            scales,
        )
        assert torch.allclose(stored, ref, atol=1e-2, rtol=1e-2)
    values, scales = mxfp8_e4m3_quantize(down.contiguous())
    assert experts.shared_l2_weight.dtype == torch.float8_e4m3fn
    # MN-major int32 scales, four UE8M0 bytes per word along K.
    assert experts.shared_l2_weight_scale.shape == (HIDDEN, SHARED_INTER // 128)


def test_mxfp8_shared_scales_load_directly(monkeypatch):
    """Prequantized (NVFP4-checkpoint) shared scales land unmodified."""
    experts = _experts(
        monkeypatch, _shared_mlp(torch.float8_e4m3fn, torch.float8_e8m0fnu)
    )
    torch.manual_seed(0)
    scale = torch.randint(
        120, 126, (HIDDEN, SHARED_INTER // 32), dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    loaded = experts.load_shared_expert_weights(
        "layers.0.block_sparse_moe.shared_experts.down_proj.weight_scale", scale
    )
    assert loaded == {
        "layers.0.block_sparse_moe.experts.shared_l2_weight_scale"
    }
    # The scale bytes sit in the kernel's UTCCP-packed layout.
    assert experts.shared_l2_weight_scale.numel() * 4 == scale.numel()


def test_forward_returns_routed_latent_and_shared_output(monkeypatch):
    """The fused launch returns the routed latent and the shared expert's
    unreduced output beside it; the model folds the latter into the
    up-projection as its residual."""
    experts = _experts(monkeypatch, _shared_mlp(torch.bfloat16, None)).cuda()
    launches = []

    def kernel(y, l1, l2, symm_buffer, fast_math=True, **kwargs):
        launches.append(kwargs)
        y.fill_(1.0)
        kwargs["shared_y"].fill_(2.0)

    monkeypatch.setattr(
        "vllm.utils.deep_gemm._import_deep_gemm",
        lambda: SimpleNamespace(
            fp8_fp4_mega_moe=kernel,
            get_block_m_for_mega_moe=lambda *args: 8,
        ),
    )
    module = "vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe"
    monkeypatch.setattr(f"{module}.prepare_megamoe_inputs", lambda *a, **k: None)
    monkeypatch.setattr(f"{module}.get_ep_group", lambda: SimpleNamespace(world_size=1))
    symm_buffer = SimpleNamespace(
        x=torch.empty(4, LATENT, device="cuda"),
        x_sf=torch.empty(4, 1, device="cuda"),
        topk_idx=torch.empty(4, 1, device="cuda"),
        topk_weights=torch.empty(4, 1, device="cuda"),
        shared_l1_acts=torch.empty(4, HIDDEN, device="cuda"),
        shared_l1_acts_sf=torch.empty(128, HIDDEN // 128, device="cuda"),
        num_max_tokens_per_rank=4,
    )
    monkeypatch.setattr(experts, "get_symm_buffer", lambda: symm_buffer)
    monkeypatch.setattr(experts, "_synchronize_first_launch", lambda: None)
    routed_x = torch.zeros(2, LATENT, dtype=torch.bfloat16, device="cuda")
    shared_x = torch.zeros(2, HIDDEN, dtype=torch.bfloat16, device="cuda")
    routed, shared_y = experts(
        routed_x,
        torch.ones(2, 1),
        torch.zeros(2, 1, dtype=torch.int64),
        shared_x=shared_x,
    )
    assert torch.all(routed == 1) and routed.shape == (2, LATENT)
    assert torch.all(shared_y == 2) and shared_y.shape == (2, HIDDEN)
    assert launches[-1]["shared_hidden_size"] == HIDDEN
    assert launches[-1]["shared_y"] is shared_y
