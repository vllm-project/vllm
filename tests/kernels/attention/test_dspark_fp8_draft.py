# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark FP8 draft path: `unified_attention(causal=False)` over the packed
sink-plus-window table, against a float32 reference on the unpacked tokens."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.dspark_draft_window import build_draft_window_sink_tables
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
SINK = 4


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
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cu = torch.arange(num_seqs + 1, dtype=torch.int32, device=device) * query_len
    return q, k, v, table, seq_lens_t, cu


def _visible_tokens(seq_len: int, block_size: int, window: int) -> torch.Tensor:
    """The sink page plus the window's pages, taken from the token positions."""
    if seq_len <= SINK + window:
        return torch.arange(seq_len)
    sink_blocks = -(-SINK // block_size)
    win_start = max((seq_len - window) // block_size, sink_blocks)
    return torch.cat(
        [
            torch.arange(sink_blocks * block_size),
            torch.arange(win_start * block_size, seq_len),
        ]
    )


def _reference(q, k, v, table, seq_lens, query_len, block_size, window, scale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    group = NUM_HEADS // NUM_KV_HEADS
    for i, seq_len in enumerate(seq_lens.tolist()):
        tokens = _visible_tokens(seq_len, block_size, window).to(q.device)
        pages = table[i].long()
        kk = k[pages].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[tokens].float() * K_SCALE
        vv = v[pages].reshape(-1, NUM_KV_HEADS, HEAD_SIZE)[tokens].float() * V_SCALE
        kk = kk.repeat_interleave(group, 1)
        vv = vv.repeat_interleave(group, 1)
        qi = q[i * query_len : (i + 1) * query_len].float()
        probs = torch.softmax(torch.einsum("qhd,shd->hqs", qi, kk) * scale, dim=-1)
        out[i * query_len : (i + 1) * query_len] = torch.einsum(
            "hqs,shd->qhd", probs, vv
        )
    return out


def _draft_attention(q, k, v, table, seq_lens, cu, query_len, scale):
    """The call `AiterFlashAttentionDSparkImpl` makes for an FP8 cache."""
    descale_shape = (seq_lens.shape[0], NUM_KV_HEADS)
    k_scale = torch.tensor([K_SCALE], device=q.device)
    v_scale = torch.tensor([V_SCALE], device=q.device)
    out = torch.zeros_like(q)
    unified_attention(
        q=q,
        k=k,
        v=v,
        out=out,
        cu_seqlens_q=cu,
        max_seqlen_q=query_len,
        seqused_k=seq_lens,
        max_seqlen_k=int(seq_lens.max()),
        softmax_scale=scale,
        causal=False,
        window_size=(-1, -1),
        block_table=table,
        softcap=0,
        q_descale=None,
        k_descale=k_scale.expand(descale_shape),
        v_descale=v_scale.expand(descale_shape),
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    return out


@pytest.mark.parametrize("block_size", [64, 784, 1568])
@pytest.mark.parametrize("window", [0, 2048])
@pytest.mark.parametrize(
    ("seq_lens", "query_len"),
    [
        ([1024], 8),
        # Ragged lengths, one shorter than a tile, one past sink plus window.
        ([37, 900, 2900, 9000], 8),
        ([5000] * 3, 7),
    ],
)
def test_fp8_draft_matches_reference(seq_lens, query_len, block_size, window):
    q, k, v, table, seq_lens_t, cu = _case(seq_lens, query_len, block_size, seed=7)
    scale = HEAD_SIZE**-0.5
    packed_table, packed_lens = table, seq_lens_t
    if window:
        packed_table, packed_lens = build_draft_window_sink_tables(
            table, seq_lens_t, block_size=block_size, window=window, sink=SINK
        )
    out = _draft_attention(q, k, v, packed_table, packed_lens, cu, query_len, scale)
    expected = _reference(
        q,
        k,
        v,
        table,
        seq_lens_t,
        query_len,
        block_size,
        window or max(seq_lens),
        scale,
    )
    torch.testing.assert_close(out.float(), expected, atol=2e-3, rtol=0)


def test_every_query_row_sees_the_whole_window():
    """Rows of one request must not be causally masked against each other."""
    q, k, v, table, seq_lens, cu = _case([512], 8, 64, seed=3)
    q[1:8] = q[0:1]
    out = _draft_attention(q, k, v, table, seq_lens, cu, 8, HEAD_SIZE**-0.5)
    torch.testing.assert_close(out[1:8], out[0:1].expand_as(out[1:8]), atol=0, rtol=0)
