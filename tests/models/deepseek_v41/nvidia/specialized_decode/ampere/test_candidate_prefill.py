# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 V4.1 candidate prefill against the gathered, dense prefill path."""

from dataclasses import replace

import pytest
import torch

from vllm.platforms import current_platform

from . import reference

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not any(current_platform.is_device_capability(sm) for sm in (80, 90)),
    reason="the paged candidate kernel is built for SM80 and SM90",
)


def _ints(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


@pytest.mark.parametrize("width,page", [(32769, 32), (1 << 20, 64)])
def test_paged_prefill(width, page):
    """Real source selections, unordered blocks, partial blocks, threshold
    ties and two requests with different offsets into a padded page table."""
    from vllm import _custom_ops as ops
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        select_candidate_blocks,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        candidate_prefill,
        mqa_logits,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    torch.manual_seed(0)
    lens = _ints([0, 7, 512, 513, 16385, width])
    starts = _ints([0, 0, 0, 0, 513, 513])
    ends = starts + lens
    total = 513 + width
    cu = _ints([0, 513, total])
    requests = (torch.arange(total, device="cuda") >= 513).int()
    columns = (width + page - 1) // page
    pages = 2 * (columns + 1)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(2, -1)[:, :-1]
    # Each page has separate MXFP4 value and scale sections plus 32 pad bytes.
    raw = torch.randint(256, (pages, page * 68 + 32), device="cuda", dtype=torch.uint8)
    raw[:, page * 64 : page * 68].random_(124, 131)
    cache = raw[:, : page * 68].view(pages, page, 68)
    # Leave a leading decode token and a trailing padding row untouched.
    rows = lens.numel() + 2
    q, qs = reference.mxfp4_quantize(torch.randn(rows, 32, 128, device="cuda"))
    weights = torch.randn(rows, 32, device="cuda")
    weights[-3].zero_()  # Force ties across non-adjacent logical keys.
    blocks = torch.full((rows, 2056), -1, device="cuda", dtype=torch.int32)[:, :2048]
    source_scores = torch.randn(lens.numel(), width, device="cuda")
    pre = slice(1, -1)
    select_candidate_blocks(source_scores, None, lens, 2048, 8, blocks[pre])
    original = blocks.clone()

    k = q.new_empty((total, 64))
    ks = qs.new_empty((total, 4))
    ops.cp_gather_indexer_k_quant_cache(cache, k, ks, table.contiguous(), cu)
    dense = mqa_logits.mqa_logits(
        q[pre], qs[pre], k, ks, weights[pre], starts, ends, width
    )
    apply_candidate_mask(dense, None, lens, blocks[pre], 8)
    scores, lengths, ordered, key_lens = torch.ops._C.dsv41_sm80_candidate_logits(
        q[pre],
        qs[pre],
        cache,
        weights[pre],
        starts,
        ends,
        requests,
        table,
        blocks[pre],
        width,
    )
    assert scores.shape == (lens.numel(), 16384)
    assert torch.equal(key_lens, lens)
    assert torch.equal(lengths, ((lens + 7) // 8).clamp_max(2048) * 8)
    for i, row in enumerate(blocks[pre]):
        ids = row[row >= 0].sort().values
        assert torch.equal(ordered[i, : ids.numel()], ids)
        assert (ordered[i, ids.numel() :] == -1).all()
        keys = (ids[:, None] * 8 + torch.arange(8, device="cuda")).flatten()
        keys = keys[keys < lens[i]]
        assert torch.equal(scores[i, : keys.numel()], dense[i, keys])
        assert torch.isneginf(scores[i, keys.numel() :]).all()

    # A continuation shares the key map but has its own row bounds.
    def chunk(lo, hi):
        return DeepseekV32IndexerPrefillChunkMetadata(
            block_table=table,
            cu_seqlen_ks=starts[lo:hi],
            cu_seqlen_ke=ends[lo:hi],
            cu_seq_lens=cu,
            token_to_seq=requests,
            total_seq_lens=total,
            local_total_seq_lens=total,
            max_local_total_seq_lens=total,
            local_cu_seq_lens=cu,
            max_seqlen_k=width,
            token_start=lo + 1,
            token_end=hi + 1,
            num_reqs=2,
            skip_kv_gather=lo > 0,
        )

    first, second = chunk(0, 5), chunk(5, 6)
    out = torch.full((rows, 512), -2, dtype=torch.int32, device="cuda")

    def run(*chunks):
        return candidate_prefill.try_candidate_prefill(
            DeepseekV32IndexerPrefillMetadata(list(chunks)),
            1,
            cache,
            q,
            qs,
            weights,
            out,
            blocks,
        )

    # An unsupported continuation must decline the entire step so that the
    # fallback can gather in the first chunk and reuse it in the second.
    assert not run(replace(first, max_seqlen_k=32767))
    assert not run(replace(first, token_start=0, token_end=5))
    assert not run(first, replace(second, max_seqlen_k=(1 << 20) + 1))
    assert (out == -2).all()
    assert run(first, second)
    assert torch.equal(blocks, original)
    assert (out[[0, -1]] == -2).all()
    # The shared prefill selector can order picks differently. Compare the
    # exact best scores, using the lowest logical key to resolve each tie.
    assert torch.equal(out[pre], reference.decode_topk(dense, lens, 512))


def test_invalid_candidate_metadata():
    """Bound each device-side indirection, including a malformed partial page."""
    op = torch.ops._C.dsv41_sm80_candidate_logits
    q = torch.zeros(5, 32, 64, device="cuda", dtype=torch.uint8)
    cache = q.new_zeros((1, 8, 68))
    blocks = _ints([0] + [-1] * 2047).repeat(5, 1)
    blocks[4, 0] = 2**31 - 1
    # Valid key, truncated bounds, negative start, bad request, bad block.
    args = (
        q,
        q.new_zeros((5, 32, 4)),
        cache,
        q.new_ones((5, 32), dtype=torch.float32),
        _ints([0, 0, -1, 1, 0]),
        _ints([1, 3, 0, 2, 1]),
        _ints([0, 1]),
    )
    torch.library.opcheck(
        op, (*args, _ints([[0]]), blocks, 2), test_utils=("test_schema",)
    )
    scores, _, ids, key_lens = op(*args, _ints([[0]]), blocks, 2)
    assert key_lens.tolist() == [1, 0, 0, 0, 0]
    assert scores[0, 0] == 0 and ids[0, 0] == 0
    assert torch.isneginf(scores[0, 1:]).all()
    assert torch.isneginf(scores[1:]).all()
    assert (ids[1:] == -1).all()
    scores, _, ids, key_lens = op(*args, _ints([[1]]), blocks, 2)
    assert not key_lens.any()
    assert torch.isneginf(scores).all() and (ids == -1).all()
    with pytest.raises(RuntimeError, match="candidates"):
        op(*args, _ints([[0]]), blocks[:, :-1], 2)
