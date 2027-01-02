# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FLA chunk kernels on batches whose offsets do not fit in int32."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)

BT = 64


def _skip_if_low_memory(need: int) -> None:
    free, _ = current_platform.mem_get_info()
    if free < need + (1 << 30):
        pytest.skip("not enough free device memory")


@torch.inference_mode()
def test_chunk_delta_h_int64_seq_offset():
    """A later sequence's start offsets need int64.

    The second sequence starts at token 2^31 // (H * V), so its v, w and v_new
    offsets (bos * H * V) and its h offset (chunk * H * V * K) pass 2^31.
    """
    H, Hg, K, V = 64, 16, 128, 128
    L1, L2 = 2**31 // (H * V), 2 * BT
    T = L1 + L2
    # k, w, u, v_new and h, all bf16.
    _skip_if_low_memory(T * (Hg * K + 3 * H * V) * 2 + T // BT * H * V * K * 2)

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)

    def randn(*shape, scale=1.0):
        x = torch.randn(*shape, device=device, generator=gen, dtype=torch.bfloat16)
        return x.mul_(scale)

    k = randn(1, T, Hg, K, scale=0.09)
    w = randn(1, T, H, K, scale=0.05)
    u = randn(1, T, H, V)
    # Chunk-local cumulative log decay, as chunk_local_cumsum produces it.
    g = torch.rand(1, T // BT, BT, H, device=device, generator=gen) * -0.05
    g = g.cumsum(2).view(1, T, H)
    h0 = torch.randn(2, H, V, K, device=device, generator=gen) * 0.1
    cu_seqlens = torch.tensor([0, L1, T], dtype=torch.int32, device=device)

    h, v_new, ht = chunk_gated_delta_rule_fwd_h(
        k,
        w,
        u,
        g=g,
        initial_state=h0,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
    )

    # Reference: the second sequence on its own, where its offsets are 0.
    h_ref, v_new_ref, ht_ref = chunk_gated_delta_rule_fwd_h(
        k[:, L1:].contiguous(),
        w[:, L1:].contiguous(),
        u[:, L1:].contiguous(),
        g=g[:, L1:].contiguous(),
        initial_state=h0[1:].contiguous(),
        output_final_state=True,
        cu_seqlens=torch.tensor([0, L2], dtype=torch.int32, device=device),
    )
    assert v_new is not None and ht is not None
    assert v_new_ref is not None and ht_ref is not None
    torch.testing.assert_close(h[:, L1 // BT :], h_ref, atol=0, rtol=0)
    torch.testing.assert_close(v_new[:, L1:], v_new_ref, atol=0, rtol=0)
    torch.testing.assert_close(ht[1:], ht_ref, atol=0, rtol=0)


@torch.inference_mode()
def test_solve_tril_int64_offsets():
    """Rows past 2^31 // (H * BT) need int64 offsets.

    The first sequence runs past row 2^31 // (H * BT), which the per-row loads
    reach, and the second sequence starts past it, which the base offset
    (bos * H * BT) reaches.
    """
    H = 64
    L1, L2 = 2**31 // (H * BT) + 2 * BT, 2 * BT
    T = L1 + L2
    # A in fp32 and its inverse in bf16.
    _skip_if_low_memory(T * H * BT * (4 + 2))

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    # Strictly lower triangular inside each chunk of BT rows.
    A = torch.randn(1, T, H, BT, device=device, generator=gen).mul_(0.1)
    mask = torch.ones(BT, BT, device=device).tril(-1)
    A.view(1, T // BT, BT, H, BT).mul_(mask[:, None, :])
    cu_seqlens = torch.tensor([0, L1, T], dtype=torch.int32, device=device)

    Ai = solve_tril(A, cu_seqlens=cu_seqlens, output_dtype=torch.bfloat16)

    # Chunks are independent, so the last two chunks of each sequence on
    # their own are the reference.
    for end in (L1, T):
        start = end - 2 * BT
        ref = solve_tril(
            A[:, start:end].contiguous(),
            cu_seqlens=torch.tensor([0, 2 * BT], dtype=torch.int32, device=device),
            output_dtype=torch.bfloat16,
        )
        torch.testing.assert_close(Ai[:, start:end], ref, atol=0, rtol=0)


@pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="Kimi-K3 AMD KDA kernels require ROCm",
)
@torch.inference_mode()
def test_kimi_k3_amd_chunk_gla_fwd_o_int64_offsets():
    """Chunk state offsets (i_tg * H + i_h) * K * V overflow int32 past 87K tokens.

    For Kimi-K3 TP1 (H=96, K=128, V=128, BT=64), chunk index i_tg=1366 pushes
    (i_tg * H) * K * V past 2^31 in chunk_gla_fwd_kernel_o.
    """
    from vllm.models.kimi_k3.amd.ops.third_party.kda.chunk import chunk_gla_fwd_o_gk

    H, K, V = 96, 128, 128
    # First chunk whose base offset in h passes 2^31: ceil(2^31 / (H * K * V)).
    chunks_1 = (2**31 // (H * K * V)) + 1  # 1366 -> 87,424 tokens
    L1, L2 = chunks_1 * BT, 2 * BT
    T = L1 + L2
    num_chunks = T // BT
    # q, v, o (bf16), g (fp32), A (bf16), h (bf16).
    need = (
        T * H * (3 * K * 2 + K * 4 + BT * 2)
        + num_chunks * H * V * K * 2
        + L2 * H * V * 2
    )
    torch.accelerator.empty_cache()
    _skip_if_low_memory(need)

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(0)
    q = torch.zeros((1, T, H, K), device=device, dtype=torch.bfloat16)
    v = torch.zeros((1, T, H, V), device=device, dtype=torch.bfloat16)
    o = torch.zeros((1, T, H, V), device=device, dtype=torch.bfloat16)
    g = torch.zeros((1, T, H, K), device=device, dtype=torch.float32)
    A = torch.zeros((1, T, H, BT), device=device, dtype=torch.bfloat16)
    h = torch.zeros((1, num_chunks, H, V, K), device=device, dtype=torch.bfloat16)

    q[:, L1:] = (
        torch.randn((1, L2, H, K), device=device, generator=gen, dtype=torch.bfloat16)
        * 0.2
    )
    v[:, L1:] = (
        torch.randn((1, L2, H, V), device=device, generator=gen, dtype=torch.bfloat16)
        * 0.2
    )
    g[:, L1:] = (
        torch.rand((1, L2, H, K), device=device, generator=gen, dtype=torch.float32)
        * -0.05
    )
    A[:, L1:] = (
        torch.randn((1, L2, H, BT), device=device, generator=gen, dtype=torch.bfloat16)
        * 0.1
    )
    h[:, chunks_1:] = (
        torch.randn(
            (1, L2 // BT, H, V, K), device=device, generator=gen, dtype=torch.bfloat16
        )
        * 0.1
    )
    cu_seqlens = torch.tensor([0, L1, T], dtype=torch.int32, device=device)

    chunk_gla_fwd_o_gk(
        q=q,
        v=v,
        g=g,
        A=A,
        h=h,
        o=o,
        scale=K**-0.5,
        cu_seqlens=cu_seqlens,
        chunk_size=BT,
    )

    o_ref = torch.empty((1, L2, H, V), device=device, dtype=torch.bfloat16)
    chunk_gla_fwd_o_gk(
        q=q[:, L1:].contiguous(),
        v=v[:, L1:].contiguous(),
        g=g[:, L1:].contiguous(),
        A=A[:, L1:].contiguous(),
        h=h[:, chunks_1:].contiguous(),
        o=o_ref,
        scale=K**-0.5,
        cu_seqlens=torch.tensor([0, L2], dtype=torch.int32, device=device),
        chunk_size=BT,
    )
    torch.testing.assert_close(o[:, L1:], o_ref, atol=0, rtol=0)
