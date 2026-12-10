# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ v2's single-GPU kernels against the stock ops they replace:

- shardq_kv_insert writes the local and the workspace FP8 MLA rows bitwise as
  two concat_and_cache_mla calls;
- shardq_query_quant_pad is the layer's cat + static scaled_fp8_quant plus a
  zero head pad, bitwise;
- the rank-major pack copies every context row a rank owns to its rank-major
  workspace row.
"""

import numpy as np
import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="needs CUDA"
)

NOPE, ROPE = 512, 64


@pytest.mark.parametrize("num_tokens,ws_first", [(1, 0), (37, 5), (2048, 300)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@torch.inference_mode()
def test_kv_insert_matches_two_concat_and_cache_mla(num_tokens, ws_first, dtype):
    from vllm.v1.attention.ops.dcp_shardq.kv_insert import (
        shardq_kv_insert,
        shardq_kv_insert_supported,
    )

    torch.manual_seed(0)
    device = "cuda"
    fp8 = current_platform.fp8_dtype()
    kv_c = torch.randn(num_tokens, NOPE, dtype=dtype, device=device) * 4
    k_pe = torch.randn(num_tokens, 1, ROPE, dtype=dtype, device=device) * 4
    scale = torch.tensor([0.37], dtype=torch.float32, device=device)
    blocks, block_size = 64, 64
    local_slots = torch.randperm(blocks * block_size, device=device)[:num_tokens]
    # Tokens this rank does not own have no local slot.
    local_slots[::3] = -1
    ws_slots = torch.randperm(blocks * 64, device=device)[: num_tokens - ws_first]

    want_local = torch.zeros(blocks, block_size, NOPE + ROPE, device=device).to(fp8)
    want_ws = torch.zeros(blocks, 64, NOPE + ROPE, device=device).to(fp8)
    ops.concat_and_cache_mla(
        kv_c, k_pe.squeeze(1), want_local.view(torch.uint8), local_slots, "fp8", scale
    )
    ops.concat_and_cache_mla(
        kv_c[ws_first:],
        k_pe[ws_first:].squeeze(1),
        want_ws.view(torch.uint8),
        ws_slots,
        "fp8",
        scale,
    )

    got_local = torch.zeros_like(want_local)
    got_ws = torch.zeros_like(want_ws)
    assert shardq_kv_insert_supported(kv_c, k_pe.squeeze(1), got_local)
    shardq_kv_insert(
        kv_c, k_pe, scale, got_local, local_slots, got_ws, ws_slots, ws_first
    )
    torch.accelerator.synchronize()
    assert torch.equal(got_local.view(torch.uint8), want_local.view(torch.uint8))
    assert torch.equal(got_ws.view(torch.uint8), want_ws.view(torch.uint8))


@pytest.mark.parametrize("num_tokens", [0, 1, 300])
@pytest.mark.parametrize("num_heads,padded_heads", [(96, 128), (64, 64), (16, 128)])
@torch.inference_mode()
def test_query_quant_pad_matches_cat_and_static_quant(
    num_tokens, num_heads, padded_heads
):
    from vllm.v1.attention.ops.dcp_shardq.query_quant import shardq_query_quant_pad

    torch.manual_seed(0)
    device = "cuda"
    ql_nope = torch.randn(
        num_tokens, num_heads, NOPE, dtype=torch.bfloat16, device=device
    )
    # The rope part as it arrives: a slice of the exchanged [T, H, P + R] query.
    q = torch.randn(
        num_tokens, num_heads, 128 + ROPE, dtype=torch.bfloat16, device=device
    )
    q_pe = q[..., 128:]
    scale = torch.tensor([0.05], dtype=torch.float32, device=device)
    got = shardq_query_quant_pad(ql_nope, q_pe, scale, padded_heads)
    assert got is not None and got.shape == (num_tokens, padded_heads, NOPE + ROPE)
    if num_tokens == 0:
        return
    query = torch.cat((ql_nope, q_pe), dim=-1)
    want, _ = ops.scaled_fp8_quant(query.view(num_tokens * num_heads, -1), scale)
    want = want.view(num_tokens, num_heads, -1)
    torch.accelerator.synchronize()
    assert torch.equal(
        got[:, :num_heads].view(torch.uint8), want.view(torch.uint8)
    )
    assert not got[:, num_heads:].view(torch.uint8).any()


@pytest.mark.parametrize("interleave", [1, 64, 896, 1024])
@pytest.mark.parametrize("world,rank", [(2, 1), (4, 0), (8, 5)])
@torch.inference_mode()
def test_rank_major_pack_addresses_every_context_row(world, rank, interleave):
    from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS
    from vllm.v1.attention.ops.dcp_shardq.rank_major import (
        local_lens,
        pack,
        plan_rank_major,
        rank_major_slots,
    )

    device = torch.device("cuda")
    row_bytes = NOPE + ROPE
    seq_lens = np.array([1000, 4097, 64, 333])
    query_lens = np.array([100, 97, 3, 300])
    num_decodes = 2
    pages = 512

    def to_device(array, dtype):
        return torch.from_numpy(np.ascontiguousarray(array)).to(dtype).to(device)

    plan = plan_rank_major(
        seq_lens, query_lens, num_decodes, pages, PAGE_TOKENS, world, rank, to_device,
        interleave=interleave,
    )  # fmt: skip
    assert plan is not None
    # Every rank's context rows: its tokens of each context.
    for r in range(world):
        for q, (s_len, q_len) in enumerate(zip(seq_lens, query_lens)):
            t = np.arange(s_len - q_len)
            owned = int(((t // interleave) % world == r).sum())
            assert plan.context_rows[q, r] == owned
    # The new tokens' rows: their owner's region, at their local positions.
    slots = rank_major_slots(plan, seq_lens, query_lens)
    t = np.concatenate([np.arange(s - n, s) for s, n in zip(seq_lens, query_lens)])
    req = np.repeat(np.arange(len(seq_lens)), query_lens)
    owner = (t // interleave) % world
    local = (t // (world * interleave)) * interleave + t % interleave
    np.testing.assert_array_equal(
        slots, owner * plan.region_rows + plan.starts[req] + local
    )
    assert (local < local_lens(seq_lens[req], owner, world, interleave)).all()
    # A DCP-local paged cache of 64-row blocks: local row i of request q in
    # block block_table[q, i // 64]; each row holds (q, i) in its first bytes.
    rows_per_block = 64
    local_rows = local_lens(seq_lens, rank, world, interleave)
    blocks_per_req = -(-local_rows // rows_per_block)
    width = int(blocks_per_req.max())
    num_blocks = int(blocks_per_req.sum()) + 1
    cache = torch.zeros(num_blocks, rows_per_block, row_bytes, dtype=torch.uint8)
    block_table = torch.zeros(num_decodes + len(seq_lens), width, dtype=torch.int32)
    next_block = 1
    for q, n in enumerate(blocks_per_req.tolist()):
        for j in range(n):
            block_table[num_decodes + q, j] = next_block
            for i in range(rows_per_block):
                cache[next_block, i, 0] = q + 1
                cache[next_block, i, 1] = (j * rows_per_block + i) % 251
            next_block += 1
    workspace = torch.zeros(pages * PAGE_TOKENS * row_bytes, dtype=torch.uint8)
    cache_gpu, table_gpu, workspace_gpu = (
        cache.to(device),
        block_table.to(device),
        workspace.to(device),
    )
    pack(plan, cache_gpu, table_gpu, num_decodes, workspace_gpu)
    got = workspace_gpu.cpu().view(-1, row_bytes)
    for q in range(len(seq_lens)):
        for i in range(int(plan.context_rows[q, rank])):
            row = rank * plan.region_rows + int(plan.starts[q]) + i
            assert got[row, 0] == q + 1 and got[row, 1] == i % 251
