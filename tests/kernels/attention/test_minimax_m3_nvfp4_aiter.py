# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 NVFP4 K/V cache on gfx1250 through AITER's paged attention: the
attend over vLLM's NVFP4 pages matches attention over the dequantized cache."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm (gfx1250) AITER NVFP4 path", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1250  # noqa: E402

if not on_gfx1250():
    pytest.skip("gfx1250 AITER NVFP4 path", allow_module_level=True)

from tests.kernels.attention import minimax_m3_nvfp4_ref as ref  # noqa: E402
from vllm.forward_context import (  # noqa: E402
    ForwardContext,
    override_forward_context,
)
from vllm.models.minimax_m3.amd.sparse_attention_nvfp4 import (  # noqa: E402
    MiniMaxM3SparseRocmNvfp4AiterImpl,
)
from vllm.models.minimax_m3.common.sparse_attention import (  # noqa: E402
    MiniMaxM3SparseDecodeMetadata,
    MiniMaxM3SparseMetadata,
    MiniMaxM3SparsePrefillMetadata,
    minimax_m3_query_token_positions,
)
from vllm.utils.torch_utils import nvfp4_split_data_scale  # noqa: E402

DEV = "cuda"
GROUP, D, BLK, TOPK = 16, 128, 128, 16
LAYER = "layer"
# Uniform 4-row decodes (one shorter than a block), then (seq_len, query_len)
# prefills: a fresh one and a chunk over cached context.
DECODE_LENS, QLEN = [1000, 2900, 130], 4
PREFILLS = [(300, 300), (1833, 333)]


def _nvfp4_kv_cache(num_blocks: int, num_kv_heads: int):
    """Random NVFP4 pages in vLLM's layout, on a block stride wider than a
    page, and their K, V dequantization `[blocks, kv_heads, 128, 128]`."""
    stride = 2 * num_kv_heads * BLK * 72 + 256
    cache = torch.empty(num_blocks * stride, dtype=torch.uint8, device=DEV).as_strided(
        (num_blocks, 2 * num_kv_heads, BLK, 72), (stride, BLK * 72, 72, 1)
    )
    deq = []
    for side in cache.split(num_kv_heads, dim=1):
        data, scale = nvfp4_split_data_scale(side)
        data.random_(0, 256)
        scales = (torch.rand(scale.shape, device=DEV) * 0.5).to(torch.float8_e4m3fn)
        scale.view(torch.uint8).copy_(scales.view(torch.uint8))
        deq.append(ref.dequant(data, scale.view(torch.uint8)))
    return cache, *deq


def _topk(row_pos: torch.Tensor, num_kv_heads: int) -> torch.Tensor:
    """Random visible blocks; the row's own block is always among them."""
    own = (row_pos // BLK).tolist()
    topk = torch.full((num_kv_heads, len(own), TOPK), -1, dtype=torch.int32)
    for h in range(num_kv_heads):
        for r, last in enumerate(own):
            picked = torch.randperm(last)[: TOPK - 1].tolist() + [last]
            topk[h, r, : len(picked)] = torch.tensor(picked)[
                torch.randperm(len(picked))
            ]
    return topk.to(DEV)


def _batch():
    """Metadata and block table of the mixed batch, with each row's request and
    absolute position."""
    seq_lens = torch.tensor(DECODE_LENS + [s for s, _ in PREFILLS], dtype=torch.int32)
    q_lens = torch.tensor([q for _, q in PREFILLS], dtype=torch.int32)
    num_blocks = int(seq_lens.max()) // BLK + 1
    reqs, nd_reqs = len(seq_lens), len(DECODE_LENS)
    block_table = torch.randperm(reqs * num_blocks).view(reqs, num_blocks).int().to(DEV)
    seq_lens, q_lens = seq_lens.to(DEV), q_lens.to(DEV)
    cu = torch.cat([q_lens.new_zeros(1), q_lens.cumsum(0).int()])
    context_lens = seq_lens[nd_reqs:] - q_lens
    num_prefill = int(q_lens.sum())
    req_id, abs_pos = minimax_m3_query_token_positions(cu, context_lens, num_prefill)
    nd = nd_reqs * QLEN
    row = torch.arange(nd, device=DEV)
    row_req = torch.cat([row // QLEN, req_id + nd_reqs])
    row_pos = torch.cat([seq_lens[row // QLEN] - QLEN + row % QLEN, abs_pos])
    metadata = MiniMaxM3SparseMetadata(
        seq_lens=seq_lens,
        max_seq_len=int(seq_lens.max()),
        slot_mapping=torch.empty(0, dtype=torch.int64, device=DEV),
        num_actual_tokens=nd + num_prefill,
        num_decodes=nd_reqs,
        num_decode_tokens=nd,
        num_prefills=len(PREFILLS),
        num_prefill_tokens=num_prefill,
        prefill=MiniMaxM3SparsePrefillMetadata(
            cu_seqlens_q=cu,
            cu_seqlens_k=torch.cat(
                [cu.new_zeros(1), seq_lens[nd_reqs:].cumsum(0).int()]
            ),
            seq_lens=seq_lens[nd_reqs:],
            context_lens=context_lens,
            block_table=block_table[nd_reqs:],
            max_query_len=int(q_lens.max()),
            max_seq_len=int(seq_lens[nd_reqs:].max()),
            total_kv_blocks=len(PREFILLS) * num_blocks,
            query_req_id=req_id,
            query_abs_pos=abs_pos,
        ),
        decode=MiniMaxM3SparseDecodeMetadata(
            seq_lens=seq_lens[:nd_reqs],
            block_table=block_table[:nd_reqs],
            decode_query_len=QLEN,
        ),
    )
    return metadata, block_table, row_req, row_pos


def _reference(q, k, v, topk, block_table, row_req, row_pos, scale):
    """Attention of each row of one KV head's queries `[rows, GROUP, 128]` over
    the tokens of its selected blocks at or before its position."""
    out = torch.empty(q.shape, dtype=torch.float32, device=DEV)
    token = torch.arange(BLK, device=DEV)
    for r in range(q.shape[0]):
        blocks = topk[r][topk[r] >= 0].long()
        pages = block_table[row_req[r], blocks].long()
        seen = (blocks[:, None] * BLK + token <= row_pos[r]).flatten()
        weights = torch.softmax(
            q[r].float() @ k[pages].flatten(0, 1)[seen].T * scale, dim=-1
        )
        out[r] = weights @ v[pages].flatten(0, 1)[seen]
    return out


@pytest.mark.parametrize("local_blocks", [0, 1])
@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_attend_matches_dequantized_cache(num_kv_heads, local_blocks):
    """A mixed decode + prefill batch through two layers of one step, each with
    its own selection: every KV head's rows attend their own selected blocks,
    causally, as on the dequantized cache, also when the layers share the
    step's decode plan (local_blocks=1)."""
    torch.manual_seed(0)
    metadata, block_table, row_req, row_pos = _batch()
    kv_cache, k, v = _nvfp4_kv_cache(int(block_table.max()) + 1, num_kv_heads)
    heads, scale = num_kv_heads * GROUP, D**-0.5
    query = torch.randn(metadata.num_actual_tokens, heads * D, device=DEV).bfloat16()
    q = query.view(-1, num_kv_heads, GROUP, D)
    context = ForwardContext(
        no_compile_layers={}, attn_metadata={LAYER: metadata}, slot_mapping={}
    )
    with override_forward_context(context):
        for _ in range(2):
            topk = _topk(row_pos, num_kv_heads)
            impl = MiniMaxM3SparseRocmNvfp4AiterImpl(
                heads,
                D,
                scale,
                num_kv_heads,
                "nvfp4",
                topk_blocks=TOPK,
                sparse_block_size=BLK,
                local_blocks=local_blocks,
            )
            layer = SimpleNamespace(layer_name=LAYER, topk_indices_buffer=topk)
            output = impl.forward(layer, query, kv_cache, torch.empty_like(query))
            output = output.float().view(-1, num_kv_heads, GROUP, D)
            for h in range(num_kv_heads):
                expected = _reference(
                    q[:, h],
                    k[:, h],
                    v[:, h],
                    topk[h],
                    block_table,
                    row_req,
                    row_pos,
                    scale,
                )
                # BF16 output: half an ulp is 1.6e-2 for values in [4, 8).
                torch.testing.assert_close(output[:, h], expected, rtol=0, atol=2e-2)
