# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The non-causal split-KV decode kernel against a float32 reference and the
unified Triton kernel, on an FP8 cache (the DSpark FP8 draft path)."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.noncausal_decode import noncausal_decode_attention
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)

NUM_HEADS = 48
NUM_KV_HEADS = 8
HEAD_SIZE = 256
K_SCALE = 0.7
V_SCALE = 1.3


def _case(seq_lens: list[int], query_len: int, block_size: int, seed: int):
    device = torch.device(current_platform.device_type)
    fp8 = current_platform.fp8_dtype()
    gen = torch.Generator(device=device).manual_seed(seed)
    num_seqs = len(seq_lens)
    blocks_per_seq = [-(-s // block_size) for s in seq_lens]
    num_blocks = sum(blocks_per_seq) + 4
    cache_shape = (num_blocks, block_size, NUM_KV_HEADS, HEAD_SIZE)
    k = (torch.randn(cache_shape, device=device, generator=gen) * 0.5).to(fp8)
    v = (torch.randn(cache_shape, device=device, generator=gen) * 0.5).to(fp8)
    # Shuffled, ragged block tables padded with block 0.
    perm = torch.randperm(num_blocks, device=device, generator=gen).int()
    table = torch.zeros(
        (num_seqs, max(blocks_per_seq)), dtype=torch.int32, device=device
    )
    used = 0
    for i, n in enumerate(blocks_per_seq):
        table[i, :n] = perm[used : used + n]
        used += n
    q = torch.randn(
        (num_seqs * query_len, NUM_HEADS, HEAD_SIZE), device=device, generator=gen
    ).to(torch.bfloat16)
    seqused = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * query_len
    return q, k, v, table, seqused, cu


def _reference(q, k, v, table, seqused, query_len, scale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    group = NUM_HEADS // NUM_KV_HEADS
    for i, seq_len in enumerate(seqused.tolist()):
        pages = table[i].long()
        kk = k[pages].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:seq_len].float() * K_SCALE
        vv = v[pages].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[:seq_len].float() * V_SCALE
        kk = kk.repeat_interleave(group, 1)
        vv = vv.repeat_interleave(group, 1)
        qi = q[i * query_len : (i + 1) * query_len].float()
        probs = torch.softmax(torch.einsum("qhd,shd->hqs", qi, kk) * scale, dim=-1)
        out[i * query_len : (i + 1) * query_len] = torch.einsum(
            "hqs,shd->qhd", probs, vv
        )
    return out


def _run_unified(q, k, v, table, seqused, cu, query_len, scale):
    num_seqs = seqused.shape[0]
    device = q.device
    k_descale = torch.full((num_seqs, NUM_KV_HEADS), K_SCALE, device=device)
    v_descale = torch.full((num_seqs, NUM_KV_HEADS), V_SCALE, device=device)
    threshold, segments = 64, 16
    out = torch.zeros_like(q)
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu,
        max_seqlen_q=query_len,
        seqused_k=seqused,
        max_seqlen_k=int(seqused.max()),
        softmax_scale=scale,
        causal=False,
        window_size=(-1, -1),
        block_table=table,
        softcap=0.0,
        q_descale=None,
        k_descale=k_descale,
        v_descale=v_descale,
        seq_threshold_3D=threshold,
        num_par_softmax_segments=segments,
        softmax_segm_output=torch.empty(
            threshold, NUM_HEADS, segments, HEAD_SIZE, device=device
        ),
        softmax_segm_max=torch.empty(threshold, NUM_HEADS, segments, device=device),
        softmax_segm_expsum=torch.empty(threshold, NUM_HEADS, segments, device=device),
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    return out


# 16-aligned divisors of the 3136-token manager block, as a derived draft block
# can be, and a block that is not a multiple of the 64-token tile.
@pytest.mark.parametrize("block_size", [16, 64, 112, 224, 448, 784, 1568])
@pytest.mark.parametrize(
    ("seq_lens", "query_len"),
    [
        ([1024], 8),
        ([3600, 3600, 3600, 3600], 8),
        # Ragged lengths, including one shorter than a tile.
        ([37, 900, 2048, 3600], 8),
        ([2900] * 3, 16),
    ],
)
def test_noncausal_decode_matches_reference(seq_lens, query_len, block_size):
    q, k, v, table, seqused, cu = _case(seq_lens, query_len, block_size, seed=7)
    scale = HEAD_SIZE**-0.5
    out = torch.zeros_like(q)
    noncausal_decode_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu,
        max_seqlen_q=query_len,
        seqused_k=seqused,
        block_table=table,
        softmax_scale=scale,
        k_descale=torch.tensor([K_SCALE], device=q.device),
        v_descale=torch.tensor([V_SCALE], device=q.device),
    )
    expected = _reference(q, k, v, table, seqused, query_len, scale)
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=0)

    # The same inputs through the unified kernel give the same answer.
    unified = _run_unified(q, k, v, table, seqused, cu, query_len, scale)
    torch.testing.assert_close(out.float(), unified.float(), atol=2e-3, rtol=0)


def test_every_query_row_sees_the_whole_sequence():
    """Rows of one request must not be causally masked against each other."""
    q, k, v, table, seqused, cu = _case([512], 8, 16, seed=3)
    # Identical query rows must produce identical outputs under a non-causal mask.
    q[1:8] = q[0:1]
    out = torch.zeros_like(q)
    noncausal_decode_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu,
        max_seqlen_q=8,
        seqused_k=seqused,
        block_table=table,
        softmax_scale=HEAD_SIZE**-0.5,
        k_descale=torch.tensor([K_SCALE], device=q.device),
        v_descale=torch.tensor([V_SCALE], device=q.device),
    )
    torch.testing.assert_close(out[1:8], out[0:1].expand_as(out[1:8]), atol=0, rtol=0)
