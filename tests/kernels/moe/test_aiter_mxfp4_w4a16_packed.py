# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for gfx942 micro-block packed MXFP4 W4A16 MoE weights and kernels."""

import pytest
import torch

from vllm.models.deepseek_v41.amd.packed_a16w4_moe import (
    PACK_KP,
    PACK_N,
    can_pack_gfx942_a16w4,
    is_packed_mxfp4_weight,
    pack_fp4_microblocks,
    pack_scales_pairs,
    packed_moe_gemm_a16w4,
    prepare_packed_mxfp4_layer,
)


def _make_col_major_u8(e: int, kp: int, n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    storage = torch.randint(0, 256, (e, n, kp), dtype=torch.uint8, generator=g)
    return storage.transpose(1, 2)


def test_pack_fp4_microblocks_exact_permutation():
    e, kp, n = 2, 64, 256
    w = _make_col_major_u8(e, kp, n, seed=11)
    assert not is_packed_mxfp4_weight(w)

    packed = pack_fp4_microblocks(w, pack_n=PACK_N, pack_kp=PACK_KP)
    assert packed.shape == (e, n // PACK_N, kp // PACK_KP, PACK_N, PACK_KP)
    assert is_packed_mxfp4_weight(packed)
    assert not is_packed_mxfp4_weight(packed.transpose(3, 4))

    # Reconstruct [E, Kp, N] using the exact kernel micro-block addressing.
    recon = packed.permute(0, 2, 4, 1, 3).reshape(e, kp, n)
    assert torch.equal(recon, w)


@pytest.mark.parametrize(("ks", "n", "split_k"), [(160, 1152, 2), (16, 256, 2)])
def test_pack_scales_pairs_exact_mapping(ks: int, n: int, split_k: int):
    e = 2
    g = torch.Generator().manual_seed(7)
    scales = torch.randint(115, 130, (e, ks, n), dtype=torch.uint8, generator=g)

    paired = pack_scales_pairs(scales, split_k=split_k, pack_n=PACK_N)
    ns = n // PACK_N
    pairs = ks // (2 * split_k)
    assert paired.shape == (e, ns, split_k * pairs, PACK_N, 2)
    assert paired.is_contiguous()

    # Check every (pk, p, j) slot matches original K-scale pk + split_k * (2*p + j).
    sc = scales.view(e, ks, ns, PACK_N)
    for pk in range(split_k):
        for p in range(pairs):
            for j in range(2):
                expected = sc[:, pk + split_k * (2 * p + j), :, :]
                actual = paired[:, :, pk * pairs + p, :, j]
                assert torch.equal(actual, expected)


def test_can_pack_gfx942_a16w4_shape_gating():
    e = 2
    w1 = _make_col_major_u8(e, 2560, 1536, seed=1)
    s1 = torch.randint(118, 126, (e, 160, 1536), dtype=torch.uint8)
    w2 = _make_col_major_u8(e, 384, 5120, seed=2)
    s2 = torch.randint(118, 126, (e, 24, 5120), dtype=torch.uint8)

    # DeepSeek-V4.1 TP4 shape: eligible.
    assert can_pack_gfx942_a16w4(w1, s1, w2, s2, 1152, 5120, 5120, 576)

    # Unaligned unpadded_n_w1 (e.g. TP8 576 not divisible by 128): ineligible.
    assert not can_pack_gfx942_a16w4(w1, s1, w2, s2, 576, 5120, 5120, 576)

    # Row-major w1 violates the column-major storage contract.
    assert not can_pack_gfx942_a16w4(w1.contiguous(), s1, w2, s2, 1152, 5120, 5120, 576)

    # Swizzled/mismatched scale shape: ineligible.
    assert not can_pack_gfx942_a16w4(
        w1, s1.reshape(e, 80, 3072), w2, s2, 1152, 5120, 5120, 576
    )

    # Small K1 <= 1024 does not use paired split_k=2 unroll2 decode scales.
    w1_small = _make_col_major_u8(e, 512, 256, seed=3)
    s1_small = torch.randint(118, 126, (e, 32, 256), dtype=torch.uint8)
    assert not can_pack_gfx942_a16w4(w1_small, s1_small, w2, s2, 256, 1024, 5120, 576)


def test_prepare_packed_mxfp4_layer_gates_to_dsv41_tp4(monkeypatch):
    from types import SimpleNamespace

    from vllm.platforms import current_platform, rocm

    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm, "get_cdna_version", lambda: 3)

    def _cfg(tp=4, ep=1, experts=384, topk=6, k=5120, n=576):
        return SimpleNamespace(
            moe_parallel_config=SimpleNamespace(tp_size=tp, ep_size=ep),
            num_experts=experts,
            num_local_experts=experts,
            experts_per_token=topk,
            hidden_dim_unpadded=k,
            intermediate_size_per_partition_unpadded=n,
        )

    qcfg = SimpleNamespace(w1_precision=None, w2_precision=None)
    layer = torch.nn.Module()

    # Non-DSv4.1 models, TP8, EP>1, and non-CDNA3 must exit before repacking.
    assert prepare_packed_mxfp4_layer(layer, _cfg(), qcfg, "qwen3_moe") is None
    assert prepare_packed_mxfp4_layer(layer, _cfg(), qcfg, None) is None
    assert prepare_packed_mxfp4_layer(layer, _cfg(tp=8), qcfg, "deepseek_v41") is None
    assert prepare_packed_mxfp4_layer(layer, _cfg(ep=4), qcfg, "deepseek_v41") is None
    assert (
        prepare_packed_mxfp4_layer(layer, _cfg(experts=128), qcfg, "deepseek_v41")
        is None
    )
    monkeypatch.setattr(rocm, "get_cdna_version", lambda: 4)
    assert prepare_packed_mxfp4_layer(layer, _cfg(), qcfg, "deepseek_v41") is None


@pytest.mark.parametrize("num_tokens", [12, 48, 512])
def test_packed_moe_gemm_a16w4_matches_unpacked_gfx942(num_tokens: int):
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        pytest.skip("ROCm gfx942 only")
    from vllm.platforms.rocm import get_cdna_version

    if get_cdna_version() != 3:
        pytest.skip("ROCm gfx942 only")

    aiter_gemm = pytest.importorskip("aiter.ops.triton.moe.moe_op_gemm_a16w4")
    aiter_routing = pytest.importorskip("aiter.ops.triton.moe.moe_routing.routing")

    device = torch.device("cuda")
    torch.manual_seed(42 + num_tokens)

    num_experts, topk = 16, 4
    k1, n1_pad, n1_real = 2048, 512, 384
    k2_pad, k2_real, n2 = 256, 192, 2048

    x = torch.randn(num_tokens, k1, dtype=torch.bfloat16, device=device) * 0.25
    logits = torch.randn(num_tokens, num_experts, dtype=torch.float32, device=device)
    routing_data, gather_idx, scatter_idx = aiter_routing.routing(
        logits, topk, sm_first=False
    )

    w1 = _make_col_major_u8(num_experts, k1 // 2, n1_pad, seed=101).to(device)
    s1 = torch.randint(
        118, 124, (num_experts, k1 // 32, n1_pad), dtype=torch.uint8, device=device
    )
    # Zero padded gate/up columns just like vLLM's checkpoint loader.
    w1[:, :, n1_real:] = 0
    s1[:, :, n1_real:] = 0

    w2 = _make_col_major_u8(num_experts, k2_pad // 2, n2, seed=102).to(device)
    s2 = torch.randint(
        118, 124, (num_experts, k2_pad // 32, n2), dtype=torch.uint8, device=device
    )
    w2[:, k2_real // 2 :, :] = 0
    s2[:, k2_real // 32 :, :] = 0

    # Reference: stock unpacked aiter moe_gemm_a16w4.
    ref_inter = aiter_gemm.moe_gemm_a16w4(
        x,
        w1,
        None,
        s1,
        None,
        None,
        None,
        routing_data,
        gather_indx=gather_idx,
        apply_swiglu=True,
        alpha=1.0,
        limit=None,
        swiglu_add_residual=False,
        unpadded_N=n1_real,
        unpadded_K=k1,
        backend="triton",
    )
    ref_out = aiter_gemm.moe_gemm_a16w4(
        ref_inter,
        w2,
        None,
        s2,
        None,
        None,
        None,
        routing_data,
        scatter_indx=scatter_idx,
        gammas=routing_data.gate_scal,
        unpadded_N=n2,
        unpadded_K=k2_real,
        backend="triton",
    )

    # Packed weights & scales.
    w1_p = pack_fp4_microblocks(w1)
    s1_paired = pack_scales_pairs(s1[:, :, :n1_real].contiguous())
    s1_dense = s1.contiguous()
    w2_p = pack_fp4_microblocks(w2)
    s2_dense = s2.contiguous()

    s1_use = s1_paired if routing_data.block_m == 16 else s1_dense
    got_inter = packed_moe_gemm_a16w4(
        x,
        w1_p,
        s1_use,
        None,
        routing_data,
        gather_indx=gather_idx,
        apply_swiglu=True,
        alpha=1.0,
        limit=None,
        swiglu_add_residual=False,
        unpadded_N=n1_real,
        unpadded_K=k1,
    )
    got_out = packed_moe_gemm_a16w4(
        got_inter,
        w2_p,
        s2_dense,
        None,
        routing_data,
        scatter_indx=scatter_idx,
        gammas=routing_data.gate_scal,
        unpadded_N=n2,
        unpadded_K=k2_real,
    )

    torch.testing.assert_close(got_out, ref_out, rtol=2e-2, atol=2e-2)
