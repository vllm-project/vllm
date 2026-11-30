# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Triton unified attention kernel's set mask (`set_state_lens`) against a
dense reference: a token in the state sees and is seen by every token, any
other token sees only its own range."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.triton_unified_attention import unified_attention

pytestmark = [
    pytest.mark.skip_global_cleanup,
    pytest.mark.skipif(not current_platform.is_cuda(), reason="needs a CUDA GPU"),
]

BLOCK_SIZE = 16
NUM_HEADS, NUM_KV_HEADS, HEAD_SIZE = 4, 2, 128
SCALE = HEAD_SIZE**-0.5


def dense_reference(query, key, value, seq_lens, state_lens, ranges):
    outputs, start = [], 0
    for seq_len, state_len, own in zip(seq_lens, state_lens, ranges):
        q = query[start : start + seq_len].float()
        k = key[start : start + seq_len].float()
        v = value[start : start + seq_len].float()
        pos = torch.arange(seq_len, device=query.device)
        keep = pos[:, None] >= pos[None, :]
        if state_len >= 0:
            keep = (pos[:, None] < state_len) | (pos[None, :] < state_len)
        for lo, hi in own:
            inside = (pos >= lo) & (pos <= hi)
            keep |= inside[:, None] & inside[None, :]
        k = torch.repeat_interleave(k, NUM_HEADS // NUM_KV_HEADS, dim=1)
        v = torch.repeat_interleave(v, NUM_HEADS // NUM_KV_HEADS, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q, k) * SCALE
        scores.masked_fill_(~keep[None], float("-inf"))
        outputs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), v))
        start += seq_len
    return torch.cat(outputs)


@pytest.mark.parametrize("seq_threshold_3D", [0, 8])
@torch.inference_mode()
def test_set_mask_matches_dense_reference(seq_threshold_3D):
    """A packed sequence, a whole-prompt PrefixLM sequence and a causal one in
    one batch; each keeps its own mask."""
    set_random_seed(0)
    device = "cuda"
    seq_lens = [160, 96, 64]
    state_lens = [40, -1, -1]
    ranges = [[(40, 79), (80, 119), (120, 159)], [(0, 95)], []]

    total = sum(seq_lens)
    query = torch.randn(
        total, NUM_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device=device
    )
    key = torch.randn(
        total, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16, device=device
    )
    value = torch.randn_like(key)

    blocks = [(n + BLOCK_SIZE - 1) // BLOCK_SIZE for n in seq_lens]
    key_cache = torch.zeros(
        sum(blocks),
        BLOCK_SIZE,
        NUM_KV_HEADS,
        HEAD_SIZE,
        dtype=torch.bfloat16,
        device=device,
    )
    value_cache = torch.zeros_like(key_cache)
    block_table = torch.zeros(
        len(seq_lens), max(blocks), dtype=torch.int32, device=device
    )
    token, block = 0, 0
    for i, (n, b) in enumerate(zip(seq_lens, blocks)):
        block_table[i, :b] = torch.arange(block, block + b, dtype=torch.int32)
        flat_k = key_cache[block : block + b].view(-1, NUM_KV_HEADS, HEAD_SIZE)
        flat_v = value_cache[block : block + b].view(-1, NUM_KV_HEADS, HEAD_SIZE)
        flat_k[:n] = key[token : token + n]
        flat_v[:n] = value[token : token + n]
        token, block = token + n, block + b

    max_ranges = max(len(r) for r in ranges)
    mm_prefix_range = torch.tensor(
        [r + [(0, 0)] * (max_ranges - len(r)) for r in ranges],
        dtype=torch.int32,
        device=device,
    )
    out = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=out,
        cu_seqlens_q=torch.tensor([0, *seq_lens], device=device).cumsum(
            0, dtype=torch.int32
        ),
        max_seqlen_q=max(seq_lens),
        seqused_k=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        max_seqlen_k=max(seq_lens),
        softmax_scale=SCALE,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=seq_threshold_3D,
        mm_prefix_range=mm_prefix_range,
        set_state_lens=torch.tensor(state_lens, dtype=torch.int32, device=device),
    )

    expected = dense_reference(query, key, value, seq_lens, state_lens, ranges)
    torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)
    causal_ranges = dense_reference(query, key, value, seq_lens, [-1, -1, -1], ranges)
    assert not torch.allclose(expected[:160], causal_ranges[:160], atol=2e-2)
