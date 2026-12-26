# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for INT2/INT4 UVA cold-tail MoE kernels against BF16 references."""

from __future__ import annotations

import pytest
import torch

from vllm.model_executor.offloader.uva_compressed_moe import (
    HotColdStreamOverlapRunner,
    dequantize_unpack_uva_int,
    pack_cold_experts,
    quantize_pack_uva_int,
    reference_cold_moe_forward,
    triton_uva_cold_moe_forward,
    update_cold_map_inplace_,
)
from vllm.utils.platform_utils import is_uva_available

pytestmark = pytest.mark.skip_global_cleanup


def _bf16_swiglu_moe_reference(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cold_map: torch.Tensor,
    w13_bf16: torch.Tensor,
    w2_bf16: torch.Tensor,
) -> torch.Tensor:
    m_tok, k_dim = x.shape
    n_dim = w13_bf16.shape[1] // 2
    out = torch.zeros((m_tok, k_dim), device=x.device, dtype=torch.float32)
    for m in range(m_tok):
        xm = x[m].to(torch.float32)
        for s in range(topk_ids.shape[1]):
            eid = int(topk_ids[m, s].item())
            if eid < 0 or eid >= cold_map.shape[0]:
                continue
            c_slot = int(cold_map[eid].item())
            if c_slot < 0:
                continue
            wr = float(topk_weights[m, s].item())
            gu = torch.matmul(w13_bf16[c_slot].to(torch.float32), xm)
            act = torch.nn.functional.silu(gu[:n_dim]) * gu[n_dim:]
            out[m] += torch.matmul(w2_bf16[c_slot].to(torch.float32), act) * wr
    return out.to(x.dtype)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("group_size", [64, 128])
def test_pack_unpack_roundtrip_and_compression(bits: int, group_size: int) -> None:
    torch.manual_seed(7 + bits)
    w_bf16 = torch.randn((6, 64, 256), dtype=torch.bfloat16) * 0.05
    qw, sc, zp = quantize_pack_uva_int(w_bf16, bits=bits, group_size=group_size)
    rec = dequantize_unpack_uva_int(qw, sc, zp, bits=bits, group_size=group_size)
    assert rec.shape == w_bf16.shape

    max_err = float((w_bf16.float() - rec).abs().max().item())
    half_step = float(0.5 * sc.float().max().item()) + 1e-3
    assert max_err <= half_step

    bf16_bytes = w_bf16.numel() * w_bf16.element_size()
    packed_bytes = (
        qw.numel() * qw.element_size()
        + sc.numel() * sc.element_size()
        + zp.numel() * zp.element_size()
    )
    if bits == 2 and group_size == 128:
        assert bf16_bytes / packed_bytes > 6.8
    elif bits == 4 and group_size == 128:
        assert bf16_bytes / packed_bytes > 3.4


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("deterministic", [False, True])
def test_cold_moe_forward_against_bf16_and_dequant_ref(
    bits: int, deterministic: bool
) -> None:
    torch.manual_seed(42 + bits)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_cold, k_dim, n_dim, top_k = 8, 256, 128, 4

    w13_bf16 = (
        torch.randn((num_cold, 2 * n_dim, k_dim), device=device, dtype=torch.bfloat16)
        * 0.04
    )
    w2_bf16 = (
        torch.randn((num_cold, k_dim, n_dim), device=device, dtype=torch.bfloat16)
        * 0.04
    )
    packed = pack_cold_experts(w13_bf16, w2_bf16, bits=bits, group_size=128)

    cold_map = torch.tensor([-1] * 8 + list(range(8)), device=device, dtype=torch.int32)
    x = torch.randn((5, k_dim), device=device, dtype=torch.bfloat16) * 0.5
    topk_ids = torch.tensor(
        [
            [0, 1, 8, 12],
            [2, 9, 10, 15],
            [0, 3, 4, 7],
            [8, 11, 13, 14],
            [-1, 2, 9, 12],
        ],
        device=device,
        dtype=torch.int32,
    )
    topk_w = torch.softmax(
        torch.randn((5, top_k), device=device, dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)

    y_out = triton_uva_cold_moe_forward(
        x, topk_ids, topk_w, cold_map, packed, deterministic=deterministic
    )
    y_deq_ref = reference_cold_moe_forward(x, topk_ids, topk_w, cold_map, packed)
    y_bf16_ref = _bf16_swiglu_moe_reference(
        x, topk_ids, topk_w, cold_map, w13_bf16, w2_bf16
    )

    assert float(y_out[2].float().abs().max().item()) == 0.0
    assert float((y_out.float() - y_deq_ref.float()).abs().max().item()) < 2e-2
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            y_out[3].float().unsqueeze(0), y_bf16_ref[3].float().unsqueeze(0)
        ).item()
    )
    assert cos_sim > (0.97 if bits == 4 else 0.70)

    if deterministic:
        y_single = triton_uva_cold_moe_forward(
            x[1:2],
            topk_ids[1:2],
            topk_w[1:2],
            cold_map,
            packed,
            deterministic=True,
        )
        assert torch.equal(y_out[1:2], y_single)


def test_update_cold_map_inplace_and_cuda_graph_overlap() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cm = torch.tensor([-1, -1, 0, 1], device=device, dtype=torch.int32)
    new_cm = torch.tensor([0, -1, -1, 1], device=device, dtype=torch.int32)
    orig_ptr = cm.data_ptr()
    update_cold_map_inplace_(cm, new_cm)
    assert cm.data_ptr() == orig_ptr
    assert cm.tolist() == [0, -1, -1, 1]

    if torch.cuda.is_available():
        w13 = torch.randn((2, 256, 128), device=device, dtype=torch.float16) * 0.04
        w2 = torch.randn((2, 128, 128), device=device, dtype=torch.float16) * 0.04
        packed = pack_cold_experts(w13, w2, bits=4, group_size=64)
        x = torch.randn((4, 128), device=device, dtype=torch.float16)
        ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [0, 3]], device=device, dtype=torch.int32
        )
        ws = torch.full((4, 2), 0.5, device=device, dtype=torch.float16)

        overlap = HotColdStreamOverlapRunner(device=device)
        hot_val = torch.ones_like(x) * 0.25

        for _ in range(3):
            _ = overlap.forward(
                lambda: hot_val, x, ids, ws, cm, packed, deterministic=True
            )
        torch.accelerator.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            g_out = overlap.forward(
                lambda: hot_val, x, ids, ws, cm, packed, deterministic=True
            )
        torch.accelerator.synchronize()

        g.replay()
        torch.accelerator.synchronize()
        ref1 = hot_val + reference_cold_moe_forward(x, ids, ws, cm, packed)
        assert float((g_out.float() - ref1.float()).abs().max().item()) < 5e-3

        cm2 = torch.tensor([-1, 0, 1, -1], device=device, dtype=torch.int32)
        update_cold_map_inplace_(cm, cm2)
        g.replay()
        torch.accelerator.synchronize()
        ref2 = hot_val + reference_cold_moe_forward(x, ids, ws, cm, packed)
        assert float((g_out.float() - ref2.float()).abs().max().item()) < 5e-3


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_uva_available()),
    reason="Requires accelerator UVA support",
)
@pytest.mark.parametrize("bits", [2, 4])
def test_pinned_host_uva_zero_copy_views_cuda(bits: int) -> None:
    torch.manual_seed(99 + bits)
    dev = torch.device("cuda")
    w13_cpu = torch.randn((4, 256, 256), dtype=torch.bfloat16) * 0.04
    w2_cpu = torch.randn((4, 256, 128), dtype=torch.bfloat16) * 0.04

    pinned_bank = pack_cold_experts(
        w13_cpu, w2_cpu, bits=bits, group_size=128, pin_memory=True
    )
    uva_bank = pinned_bank.as_uva_views(dev)
    hbm_bank = uva_bank.to_device(dev)

    assert uva_bank.w13_q.is_cuda
    assert hbm_bank.w13_q.is_cuda
    assert uva_bank.w13_q.data_ptr() != hbm_bank.w13_q.data_ptr()

    cold_map = torch.tensor([-1, -1, 0, 1, 2, 3], device=dev, dtype=torch.int32)
    x = torch.randn((3, 256), device=dev, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 2], [3, 5], [0, 1]], device=dev, dtype=torch.int32)
    ws = torch.full((3, 2), 0.5, device=dev, dtype=torch.bfloat16)

    y_uva = triton_uva_cold_moe_forward(
        x, ids, ws, cold_map, uva_bank, deterministic=True
    )
    y_hbm = triton_uva_cold_moe_forward(
        x, ids, ws, cold_map, hbm_bank, deterministic=True
    )
    y_ref = reference_cold_moe_forward(x, ids, ws, cold_map, pinned_bank)

    assert torch.equal(y_uva, y_hbm)
    assert float((y_uva.float() - y_ref.float()).abs().max().item()) < 2e-2
