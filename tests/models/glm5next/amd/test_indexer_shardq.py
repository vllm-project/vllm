# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ split of the GLM-5.3-Flash ROCm kpool indexer prefill.

One GPU plays every TP rank: each rank scores only its zigzag tokens, writing
their top-k compactly in the order ShardQ attention reads them, which must
select what the replicated run selects for those tokens. Rows compare as sets:
the top-k order within a row depends on the batch shape."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

HEADS, DIM, PAGE, TOPK, KPOOL = 32, 128, 64, 2048, 4
WIDTH = round_up(TOPK + KPOOL - 1, 128)
PREFIX = "indexer"
# (cached context, new rows) per request, in two chunks of 2 + 1 requests.
REQUESTS = [(0, 1500), (9000, 300), (0, 2600)]
CHUNKS = [(0, 2), (2, 3)]
ROWS = sum(new for _, new in REQUESTS)


@pytest.fixture(autouse=True)
def _aiter(monkeypatch):
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import mqa_logits_module
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
    )

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    if mqa_logits_module() is None:
        pytest.skip("AITER's MQA logits module is not installed")
    if not is_workspace_manager_initialized():
        init_workspace_manager(torch.device("cuda"))


def _cache():
    """Queries, weights, positions, a paged pool cache and its block tables."""
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        indexer_k_quant_and_cache_triton,
    )

    torch.manual_seed(0)
    q = (torch.randn(ROWS, HEADS, DIM, device="cuda") * 0.5).to(
        current_platform.fp8_dtype()
    )
    weights = torch.randn(ROWS, HEADS, device="cuda")
    positions = torch.cat(
        [torch.arange(ctx, ctx + new, device="cuda") for ctx, new in REQUESTS]
    )
    pools = [(ctx + new) // KPOOL for ctx, new in REQUESTS]
    pages = [(n + PAGE - 1) // PAGE for n in pools]
    perm = torch.randperm(sum(pages), device="cuda").int().split(pages)
    tables = torch.zeros(len(REQUESTS), max(pages), dtype=torch.int32, device="cuda")
    slots = []
    for i, (n, row) in enumerate(zip(pools, perm)):
        tables[i, : len(row)] = row
        pos = torch.arange(n, device="cuda")
        slots.append(tables[i, pos // PAGE].long() * PAGE + pos % PAGE)
    kv = torch.zeros(sum(pages), PAGE, DIM + 4, dtype=torch.uint8, device="cuda")
    k = torch.randn(sum(pools), DIM, dtype=torch.bfloat16, device="cuda")
    indexer_k_quant_and_cache_triton(k, kv, torch.cat(slots), 128, "ue8m0")
    return q, weights, positions, kv, tables, pools


def _chunks(cache, tokens: np.ndarray):
    """The prefill chunks of `tokens` (ascending ids into all the rows),
    numbered compactly, as the indexer builder chunks a ShardQ split."""
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )

    *_, tables, pools = cache
    starts = np.cumsum([0] + [new for _, new in REQUESTS])
    req = np.searchsorted(starts, tokens, side="right") - 1
    chunks, row = [], 0
    for lo, hi in CHUNKS:
        mine = (req >= lo) & (req < hi)
        cu = torch.tensor([0, *pools[lo:hi]], device="cuda").cumsum(0).int()
        r = req[mine]
        pos = torch.from_numpy(tokens[mine] - starts[r] + np.array(REQUESTS)[r, 0])
        ks = cu[torch.from_numpy(r - lo).cuda()]
        ke = ks + (pos.cuda() + 1) // KPOOL
        chunks.append(
            DeepseekV32IndexerPrefillChunkMetadata(
                block_table=tables[lo:hi],
                cu_seqlen_ks=ks.int(),
                cu_seqlen_ke=ke.int(),
                cu_seq_lens=cu,
                token_to_seq=torch.repeat_interleave(
                    torch.arange(hi - lo, dtype=torch.int32, device="cuda"),
                    torch.tensor(pools[lo:hi], device="cuda"),
                ),
                total_seq_lens=int(cu[-1]),
                max_seqlen_k=int((ke - ks).max()),
                token_start=row,
                token_end=row + int(mine.sum()),
                num_reqs=hi - lo,
            )
        )
        row += int(mine.sum())
    return chunks


def _run(monkeypatch, cache, tokens=None):
    """One kpool indexer layer over all the rows, or over a rank's `tokens`."""
    from vllm.models.glm5next.amd import sparse_indexer
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    q, weights, positions, kv, _, _ = cache
    indices = None if tokens is None else torch.from_numpy(tokens).cuda()
    chunks = _chunks(cache, np.arange(ROWS) if tokens is None else tokens)
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=torch.empty(0, device="cuda"),
        max_seq_len=0,
        slot_mapping=torch.empty(ROWS, dtype=torch.int64, device="cuda"),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=len(REQUESTS),
        num_prefill_tokens=ROWS,
        prefill=DeepseekV32IndexerPrefillMetadata(
            chunks,
            max_prefill_seq_len=max(ctx + new for ctx, new in REQUESTS),
            shardq_gather_indices=indices,
        ),
    )
    context = SimpleNamespace(attn_metadata={PREFIX: metadata})
    monkeypatch.setattr(sparse_indexer, "get_forward_context", lambda: context)
    out = torch.full((ROWS, WIDTH), -7, dtype=torch.int32, device="cuda")
    sparse_indexer.sparse_attn_indexer_kpool(
        torch.empty(ROWS, 1, device="cuda"),
        PREFIX,
        kv,
        q,
        None,
        None,
        weights,
        128,
        "ue8m0",
        TOPK,
        DIM,
        max(cache[5]),
        max(c.total_seq_lens for c in chunks),
        out,
        skip_k_cache_insert=True,
        index_kpool=KPOOL,
        positions=positions,
    )
    return out


@pytest.mark.parametrize("world", [2, 4])
def test_shardq_split_matches_replicated(monkeypatch, world):
    from vllm.v1.attention.ops.shardq import zigzag_split

    def sets(t):
        return t.sort(dim=-1).values

    cache = _cache()
    ref = _run(monkeypatch, cache)
    assert int((ref >= 0).sum(-1).max()) >= TOPK
    token_ids, counts = zigzag_split(np.array([new for _, new in REQUESTS]), world)
    for rank in range(world):
        start = counts[:rank].sum()
        tokens = token_ids[start : start + counts[rank]]
        out = _run(monkeypatch, cache, tokens)
        mine = torch.from_numpy(tokens).cuda()
        assert torch.equal(sets(out[: len(mine)]), sets(ref[mine]))
