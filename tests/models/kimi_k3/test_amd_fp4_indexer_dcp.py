# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Kimi-K3.1 MXFP4 indexer under DCP selects the DCP1 top-k.

Prefill scores the keys gathered from every rank, each rank a share of the
query rows, so it needs global row bounds next to the rank-local ones. Decode
scores each rank's keys: mixed batches merge the candidates to global ids,
decode-only batches leave local ids and scores to the sparse MLA's merge.
"""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform


def _on_gfx950() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


pytestmark = pytest.mark.skipif(not _on_gfx950(), reason="needs gfx950 (MI350/MI355)")

TOPK, HEADS, PAGE = 2048, 32, 64
WEIGHT_SCALE = (HEADS * 128) ** -0.5
# A merged block row: the index pages sit between other layers' pages.
ROW_STRIDE, ROW_OFFSET = 46592, 41984
# (seq_len, query_len): decodes first, then prefills, as the runner orders them.
DECODES = [(9000, 8), (2100, 8), (300, 3), (17000, 8)]
PREFILLS = [(6000, 6000), (12000, 500), (2500, 200), (70, 70)]


def _chunk_bounds(world, rank, interleave, query_slice=None):
    from vllm.v1.attention.backends.mla.indexer import build_prefill_chunk_metadata

    seq_lens = torch.tensor([s for s, _ in PREFILLS], dtype=torch.int32)
    query_lens = torch.tensor([q for _, q in PREFILLS], dtype=torch.int32)
    qsl = torch.cat((query_lens.new_zeros(1), query_lens.cumsum(0, dtype=torch.int32)))
    table = torch.zeros((len(PREFILLS), 256), dtype=torch.int32, device="cuda")
    return build_prefill_chunk_metadata(
        0,
        len(PREFILLS),
        qsl.cuda(),
        qsl,
        seq_lens.cuda(),
        seq_lens.cuda(),
        seq_lens,
        table,
        1,
        query_slice=query_slice,
        dcp_rank=rank,
        dcp_world_size=world,
        cp_kv_cache_interleave_size=interleave,
        global_row_bounds=True,
    )


@pytest.mark.parametrize("interleave", [1, 64, 1280])
@pytest.mark.parametrize("query_slice", [None, slice(3000, 6600)])
def test_global_row_bounds_match_the_dcp1_bounds(interleave, query_slice):
    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

    reference = _chunk_bounds(1, 0, interleave, query_slice)
    assert reference.global_cu_seqlen_ks is None
    for rank in (0, 3, 7):
        chunk = _chunk_bounds(8, rank, interleave, query_slice)
        torch.testing.assert_close(chunk.global_cu_seqlen_ks, reference.cu_seqlen_ks)
        torch.testing.assert_close(chunk.global_cu_seqlen_ke, reference.cu_seqlen_ke)
        # The rank-local bounds are kept as they were.
        global_ctx = reference.cu_seqlen_ke - reference.cu_seqlen_ks
        local_ctx = get_dcp_local_seq_lens(global_ctx, 8, rank, interleave)
        torch.testing.assert_close(chunk.cu_seqlen_ke - chunk.cu_seqlen_ks, local_ctx)


class _DCPGroup:
    """`GroupCoordinator.all_gather` over the default process group."""

    def __init__(self) -> None:
        self.world_size = dist.get_world_size()
        self.rank_in_group = dist.get_rank()

    def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
        dim %= tensor.dim()
        tensor = tensor.contiguous()
        out = tensor.new_empty((self.world_size, *tensor.shape))
        dist.all_gather_into_tensor(out, tensor)
        out = out.movedim(0, dim)
        return out.reshape(
            *tensor.shape[:dim], -1, *tensor.shape[dim + 1 :]
        ).contiguous()


def _owner_and_local(pos, world, interleave):
    local = pos // (interleave * world) * interleave + pos % interleave
    return pos // interleave % world, local


class _Batch:
    """One batch's keys and queries, identical on every rank."""

    def __init__(self, requests, num_decodes):
        gen = torch.Generator().manual_seed(1234)
        self.requests, self.num_decodes = requests, num_decodes
        self.seq_lens = torch.tensor([s for s, _ in requests], dtype=torch.int32)
        self.query_lens = torch.tensor([q for _, q in requests], dtype=torch.int32)
        self.qsl = torch.cat(
            (self.query_lens.new_zeros(1), self.query_lens.cumsum(0, dtype=torch.int32))
        )
        rows = int(self.qsl[-1])
        self.keys = [
            torch.randn((s, 128), generator=gen).to(torch.bfloat16) for s, _ in requests
        ]
        self.q = torch.randn((rows, HEADS, 128), generator=gen).to(torch.bfloat16)
        self.weights = torch.rand((rows, HEADS), generator=gen).to(torch.bfloat16)
        self.query_keys = torch.cat(
            [k[s - q :] for k, (s, q) in zip(self.keys, requests)]
        )


def _run(batch, world, rank, interleave, chunk_specs):
    """Run the registered op as DCP `rank` of `world`."""
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.models.kimi_k3.amd import dsa  # noqa: F401
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_layout, store_keys
    from vllm.models.kimi_k3.amd.ops.fp4_indexer_prefill import (
        prepare_prefill_metadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepSeekV32IndexerDecodeMetadata,
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
        build_prefill_chunk_metadata,
    )
    from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

    nd = batch.num_decodes
    num_reqs = len(batch.requests)
    # Rank 0 holds the most keys of each request.
    widths = [
        -(-int(n) // PAGE)
        for n in get_dcp_local_seq_lens(batch.seq_lens, world, 0, interleave)
    ]
    pages = sum(widths)
    order = torch.randperm(pages, generator=torch.Generator().manual_seed(world))
    table = torch.zeros((num_reqs, max(widths)), dtype=torch.int32)
    start = 0
    for i, w in enumerate(widths):
        table[i, :w] = order[start : start + w]
        start += w
    storage = torch.full((pages, ROW_STRIDE), 173, dtype=torch.uint8, device="cuda")
    cache = storage[:, ROW_OFFSET : ROW_OFFSET + PAGE * 68].view(pages, PAGE, 68)

    def slots(i, positions):
        owner, local = _owner_and_local(positions, world, interleave)
        slot = table[i, local // PAGE].long() * PAGE + local % PAGE
        return torch.where(owner == rank, slot, -1)

    for i, (s, q) in enumerate(batch.requests):
        prefix = torch.arange(s - q)
        store_keys(
            batch.keys[i][: s - q].cuda(), cache, slots(i, prefix).cuda().contiguous()
        )
    slot_mapping = torch.cat(
        [slots(i, torch.arange(s - q, s)) for i, (s, q) in enumerate(batch.requests)]
    ).cuda()

    seq_lens, table_gpu, qsl = batch.seq_lens.cuda(), table.cuda(), batch.qsl.cuda()
    decode = prefill = None
    num_decode_tokens = int(batch.qsl[nd])
    if nd:
        starts, ends = decode_layout(
            seq_lens[:nd],
            qsl[1 : nd + 1] - qsl[:nd],
            num_decode_tokens,
            rank,
            world,
            interleave,
        )
        decode = DeepSeekV32IndexerDecodeMetadata(
            block_table=table_gpu[:nd],
            seq_lens=ends.unsqueeze(-1),
            decode_lens=torch.ones(num_decode_tokens, dtype=torch.int32, device="cuda"),
            requires_padding=False,
            schedule_metadata=torch.empty(0, dtype=torch.int32, device="cuda"),
            per_req_decode_lens=qsl[1 : nd + 1] - qsl[:nd],
            write_max_decode_len=int(batch.query_lens[:nd].max()),
            query_start_loc=starts,
        )
    if nd < num_reqs:
        chunks = [
            build_prefill_chunk_metadata(
                req_slice.start,
                req_slice.stop,
                qsl,
                batch.qsl,
                seq_lens,
                seq_lens,
                batch.seq_lens,
                table_gpu,
                1,
                query_slice=query_slice,
                skip_kv_gather=query_slice.start > 0,
                dcp_rank=rank,
                dcp_world_size=world,
                cp_kv_cache_interleave_size=interleave,
                global_row_bounds=True,
            )
            for req_slice, query_slice in chunk_specs
        ]
        prefill = prepare_prefill_metadata(
            DeepseekV32IndexerPrefillMetadata(chunks), world, rank, interleave
        )
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=int(batch.seq_lens.max()),
        slot_mapping=slot_mapping,
        num_decodes=nd,
        num_decode_tokens=num_decode_tokens,
        num_prefills=num_reqs - nd,
        num_prefill_tokens=int(batch.qsl[-1]) - num_decode_tokens,
        decode=decode,
        prefill=prefill,
        block_table=table_gpu,
    )
    rows = batch.q.shape[0]
    out = torch.full((rows, TOPK), -7, dtype=torch.int32, device="cuda")
    scores = torch.empty((rows, TOPK), device="cuda") if world > 1 else None
    with set_forward_context({"indexer": metadata}, VllmConfig()):
        torch.ops.vllm.kimi_fp4_indexer(
            batch.q.cuda(),
            batch.query_keys.cuda(),
            batch.weights.cuda(),
            cache,
            out,
            "indexer",
            1 << 15,
            rank,
            world,
            interleave,
            WEIGHT_SCALE,
            scores,
        )
    torch.cuda.synchronize()
    return out, scores, table_gpu, cache


def _decode_logits(batch, cache, table):
    """The DCP1 decode rows' scores, as the op computes them."""
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_layout, score_paged

    nd = batch.num_decodes
    rows = int(batch.qsl[nd])
    starts, ends = decode_layout(
        batch.seq_lens[:nd].cuda(), batch.query_lens[:nd].cuda(), rows
    )
    logits = score_paged(
        batch.q[:rows].cuda(),
        cache,
        batch.weights[:rows].cuda().float() * WEIGHT_SCALE,
        table[:nd],
        starts,
        ends,
        int(batch.query_lens[:nd].max()),
    )
    return logits, ends


def _merged_decode_rows(local, scores, table, rank, world, interleave):
    """The global ids the sparse MLA's score merge keeps on all ranks."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import merge_dcp_scores

    group = _DCPGroup()
    rows = local.shape[0]
    # Identity pages: a kept slot is the local position itself.
    pages = torch.arange(table.shape[1], dtype=torch.int32, device="cuda")
    slots, indptr = merge_dcp_scores(
        group.all_gather(scores.view(torch.int32), dim=1).view(torch.float32),
        local,
        pages.expand(rows, -1).contiguous(),
        rank,
        world,
        PAGE,
        PAGE,
    )
    counts = (indptr[1:] - indptr[:-1]).long()
    row = torch.repeat_interleave(torch.arange(rows, device="cuda"), counts)
    col = torch.arange(row.numel(), device="cuda") - indptr[:-1].long()[row]
    kept = torch.full((rows, TOPK), -1, dtype=torch.int32, device="cuda")
    local_ids = slots[: row.numel()].long()
    kept[row, col] = (
        local_ids // interleave * (world * interleave)
        + rank * interleave
        + local_ids % interleave
    ).int()
    return group.all_gather(kept, dim=1)


def _assert_same_sets(actual, expected, what):
    for row, (a, e) in enumerate(zip(actual.tolist(), expected.tolist())):
        a = [x for x in a if x >= 0]
        e = [x for x in e if x >= 0]
        assert len(a) == len(set(a)), f"{what} row {row}: duplicate ids"
        assert set(a) == set(e), (
            f"{what} row {row}: {len(set(a) - set(e))} ids not in the DCP1 top-k, "
            f"{len(set(e) - set(a))} missing"
        )


def _assert_same_scores(actual, expected, logits, ends, what):
    """Selections of equal scores: tied keys may be swapped at the k-th score."""
    for row in range(logits.shape[0]):
        a, e = actual[row], expected[row]
        a, e = a[a >= 0].long(), e[e >= 0].long()
        assert a.unique().numel() == a.numel(), f"{what} row {row}: duplicate ids"
        assert bool((a < ends[row]).all()), f"{what} row {row}: id past the row"
        torch.testing.assert_close(
            logits[row, a].sort().values,
            logits[row, e].sort().values,
            rtol=0,
            atol=0,
            msg=lambda m, row=row: f"{what} row {row}: {m}",
        )


def _dcp_worker(rank, world, init_method, interleave, scenario):
    from vllm.model_executor.layers import sparse_attn_indexer
    from vllm.models.kimi_k3.amd.ops import fp4_indexer_prefill
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadataBuilder,
    )

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        backend="nccl", init_method=init_method, rank=rank, world_size=world
    )
    try:
        group = _DCPGroup()
        fp4_indexer_prefill.get_dcp_group = lambda: group
        sparse_attn_indexer.get_dcp_group = lambda: group
        requests, nd = {
            "prefill": (PREFILLS, 0),
            "mixed": (DECODES + PREFILLS, len(DECODES)),
            "decode": (DECODES, len(DECODES)),
        }[scenario]
        batch = _Batch(requests, nd)
        # A small logits budget: the long request is split by query rows and
        # the others share a chunk, so key staging is both reused and redone.
        chunk_specs = DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks(
            batch.seq_lens[nd:],
            batch.query_lens[nd:],
            1 << 22,
            64 << 20,
            request_offset=nd,
        )
        expected, _, table1, cache1 = _run(batch, 1, 0, interleave, chunk_specs)
        out, scores, table, _ = _run(batch, world, rank, interleave, chunk_specs)
        assert bool((expected != -7).all()) and bool((out != -7).all())
        what = f"rank {rank} {scenario}"
        # Prefill selects stably over the same global key order: exact ids.
        num_decode_tokens = int(batch.qsl[nd])
        _assert_same_sets(out[num_decode_tokens:], expected[num_decode_tokens:], what)
        if nd:
            if scenario == "decode":
                out = _merged_decode_rows(out, scores, table, rank, world, interleave)
            logits, ends = _decode_logits(batch, cache1, table1)
            _assert_same_scores(out, expected, logits, ends, what)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 8, reason="DCP8 needs eight GPUs"
)
@pytest.mark.parametrize("scenario", ["prefill", "mixed", "decode"])
@pytest.mark.parametrize("interleave", [1, 64, 1280])
def test_dcp8_selects_the_dcp1_topk(scenario, interleave):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(
            _dcp_worker,
            args=(8, f"file://{os.path.join(tmp, 'store')}", interleave, scenario),
            nprocs=8,
            join=True,
        )
