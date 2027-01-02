# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1's ROCm MXFP4 sparse indexer against a torch reference.

The indexer K cache is a view into vLLM's block-major KV pool: its pages are
a block stride apart with other layers' pages in between, so the tests put
it there. The reference reads the keys back from a second cache the same
writer fills in natural order, so it shares none of the preshuffled
addressing it checks.
"""

import itertools
import types

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-only", allow_module_level=True)

from vllm.config import CUDAGraphMode
from vllm.models.deepseek_v41.amd.rocm import (
    _compute_global_topk_ragged_indices_and_indptr_old,
    _mxfp4_decode_row_lens,
    _pack_topk_ragged_from_lens,
    rocm_mxfp4_indexer_k_store,
    rocm_mxfp4_indexer_q_quant,
)
from vllm.platforms.rocm import get_cdna_version
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerPrefillChunkMetadata,
)
from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
    DecodeRowShard,
    RocmMxfp4IndexerMetadata,
    RocmMxfp4VarlenDecode,
    native_decode,
    plan_gather_launches,
    plan_prefill_chunks,
)
from vllm.v1.attention.ops import rocm_aiter_mla_sparse
from vllm.v1.attention.ops import rocm_paged_mxfp4_indexer as ops
from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

if get_cdna_version() != 4:
    pytest.skip("CDNA4-only", allow_module_level=True)

HEADS, HEAD_DIM = 32, 128
WIDTH = HEAD_DIM // 2 + HEAD_DIM // 32
# V4.1's 8-token blocks, with the pool (2048 blocks) and top-k (512) scaled
# down so short test contexts still select.
CAND_BLOCK, POOL_BLOCKS, TOPK = 8, 16, 32
MAX_LEN = 4096
DEVICE = "cuda"

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1 = torch.cat([_E2M1, -_E2M1])


def _dequant(packed, e8m0):
    """[..., D/2] e2m1 pairs and [..., D/32] e8m0 to [..., D] fp32."""
    table = E2M1.to(packed.device)
    vals = torch.stack([table[(packed & 0xF).long()], table[(packed >> 4).long()]], -1)
    scale = torch.pow(2.0, e8m0.float() - 127)
    return (vals.flatten(-2).unflatten(-1, (-1, 32)) * scale[..., None]).flatten(-2)


@pytest.fixture(autouse=True)
def _workspace():
    init_workspace_manager(torch.device(DEVICE))
    yield
    reset_workspace_manager()


class _Case:
    """Requests with their keys written into a block-major pool (ratio-2 and
    ratio-1 pages side by side in every block) and into natural-order caches
    the reference reads. The bf16 inputs are kept for the end-to-end test."""

    def __init__(self, seq_lens, block):
        from aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache import (
            k_norm_rope_mxfp4_cache,
        )

        self.seq_lens = seq_lens
        num_blocks = sum(cdiv(n, block) for n in seq_lens) + 3
        perm = torch.randperm(num_blocks)
        width = max(cdiv(n, block) for n in seq_lens)
        self.block_table = torch.zeros(len(seq_lens), width, dtype=torch.int32)
        used = 0
        for req, n in enumerate(seq_lens):
            self.block_table[req, : cdiv(n, block)] = perm[used : used + cdiv(n, block)]
            used += cdiv(n, block)
        self.block_table = self.block_table.to(DEVICE)

        def align(n):
            return cdiv(n, 576) * 576

        page2, page1 = block // 2 * WIDTH, block * WIDTH
        stride = align(page2) + align(page1) + 576
        self.pool = torch.zeros(num_blocks * stride, dtype=torch.uint8, device=DEVICE)
        self.page_bytes = torch.zeros_like(self.pool, dtype=torch.bool)
        for i in range(num_blocks):
            base = i * stride
            self.page_bytes[base : base + page2] = True
            base += align(page2)
            self.page_bytes[base : base + page1] = True
        self.cache = {
            2: torch.as_strided(
                self.pool, (num_blocks, block // 2, WIDTH), (stride, WIDTH, 1), 0
            ),
            1: torch.as_strided(
                self.pool,
                (num_blocks, block, WIDTH),
                (stride, WIDTH, 1),
                align(page2),
            ),
        }
        self.offsets = [0]
        for n in seq_lens:
            self.offsets.append(self.offsets[-1] + n)
        # the same keys in natural order, one entry per page
        self.natural = {
            r: torch.zeros(self.offsets[-1], 1, WIDTH, dtype=torch.uint8, device=DEVICE)
            for r in (1, 2)
        }
        self.cos_sin = cos_sin = torch.randn(MAX_LEN, 64, device=DEVICE)
        self.norm = norm = torch.rand(HEAD_DIM, device=DEVICE) + 0.5
        self.k_pre = {}
        for req, n in enumerate(seq_lens):
            if n == 0:
                continue
            k_pre = torch.randn(n, HEAD_DIM, device=DEVICE).to(torch.bfloat16)
            self.k_pre[req] = k_pre
            pos = torch.arange(n, device=DEVICE)
            for ratio, cache in self.cache.items():
                comp = pos // ratio
                boundary = (pos + 1) % ratio == 0
                entries = cache.shape[1]
                page = self.block_table[req, comp // entries].long()
                slot = torch.where(boundary, page * entries + comp % entries, -1)
                nat = torch.where(boundary, self.offsets[req] + comp, -1)
                rocm_mxfp4_indexer_k_store(
                    k_pre,
                    pos,
                    cos_sin,
                    norm,
                    1e-6,
                    cache,
                    slot,
                    ratio,
                    True,
                    num_heads=HEADS,
                )
                k_norm_rope_mxfp4_cache(
                    k_pre, pos, cos_sin, norm, 1e-6, self.natural[ratio], nat, ratio
                )

    def keys(self, ratio, req, n):
        nat = self.natural[ratio][self.offsets[req] : self.offsets[req] + n, 0]
        return _dequant(nat[:, : HEAD_DIM // 2], nat[:, HEAD_DIM // 2 :])


def _queries(num_rows):
    q = torch.randint(0, 256, (num_rows, HEADS, HEAD_DIM // 2), dtype=torch.uint8)
    scales = torch.randint(122, 130, (num_rows, HEADS, HEAD_DIM // 32))
    q, scales = q.to(DEVICE), scales.to(torch.uint8).to(DEVICE)
    weights = torch.randn(num_rows, HEADS, device=DEVICE)
    # the fused Q kernel returns the scales as one int32 per head
    return q, scales.view(torch.int32).squeeze(-1), weights, _dequant(q, scales)


def _scores(q, w, keys):
    return (torch.relu(q @ keys.T) * w[:, None]).sum(0)


def _assert_topk(row, scores, k):
    """`row` is a top-k of the entries of `scores` above -inf, up to the
    fp32 reduce order."""
    valid = scores > float("-inf")
    want = min(k, int(valid.sum()))
    sel = row[row >= 0].long()
    assert sel.numel() == want and sel.unique().numel() == want
    if want:
        assert bool(valid[sel].all())
        kth = scores[valid].topk(want).values[-1]
        finite = scores[torch.isfinite(scores)]
        tol = 1e-4 * float(finite.abs().max()) if finite.numel() else 0.0
        assert bool((scores[sel] >= kth - tol).all())


def _block_maxima(scores):
    end = scores.numel()
    if end == 0:
        return scores
    padded = torch.full((cdiv(end, CAND_BLOCK) * CAND_BLOCK,), float("-inf"))
    padded[:end] = scores.cpu()
    out = padded.view(-1, CAND_BLOCK).amax(1)
    out[(end - 1) // CAND_BLOCK] = float("inf")
    return out.to(scores.device)


def _forward_context(monkeypatch, metadata):
    context = types.SimpleNamespace(
        attn_metadata={"indexer": metadata},
        no_compile_layers={"indexer": types.SimpleNamespace(gather_shardq_topk=True)},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    for module in (ops, rocm_aiter_mla_sparse):
        monkeypatch.setattr(module, "get_forward_context", lambda: context)


def _decode_metadata(case, rows, ratio, query_lens, world=1, rank=0, *, varlen=False):
    lens = torch.tensor([(p + 1) // ratio for _, p in rows], dtype=torch.int32)
    lens = lens.to(DEVICE)
    block_table = case.block_table[[req for req, _ in rows]].contiguous()
    entries = case.cache[ratio].shape[1]
    next_n = max(query_lens)
    context_lens = (torch.tensor(case.seq_lens, dtype=torch.int32) // ratio).to(DEVICE)
    native = native_decode(lens, block_table, query_lens, next_n, context_lens)
    unit = 1 if native is None else native.next_n
    shard = DecodeRowShard.plan(len(rows), unit, world, rank, 2 * len(rows))
    step_lens = lens
    if shard is not None:
        lens, block_table, native = shard.narrow(lens, block_table, native)
    # As in the builder, a step the row shard cuts keeps the per-row launch.
    decode_varlen = None
    if varlen and native is None and shard is None:
        starts = [0, *itertools.accumulate(query_lens)]
        decode_varlen = RocmMxfp4VarlenDecode(
            next_n,
            torch.tensor(starts, dtype=torch.int32, device=DEVICE),
            context_lens,
            case.block_table[: len(query_lens)].contiguous(),
        )
    schedule = torch.empty(
        ops.rocm_mxfp4_decode_schedule_words(HEADS, HEAD_DIM, entries, next_n),
        dtype=torch.int32,
        device=DEVICE,
    )
    return RocmMxfp4IndexerMetadata(
        seq_lens=None,
        max_seq_len=max(case.seq_lens),
        slot_mapping=None,
        num_decodes=len(case.seq_lens),
        num_decode_tokens=len(rows),
        num_prefills=0,
        num_prefill_tokens=0,
        decode=types.SimpleNamespace(block_table=block_table, seq_lens=lens[:, None]),
        decode_row_lens=lens,
        decode_step_row_lens=step_lens,
        decode_block_ends=(lens + CAND_BLOCK - 1) // CAND_BLOCK,
        decode_native=native,
        decode_varlen=decode_varlen,
        decode_schedule=ops.build_rocm_mxfp4_decode_schedule(
            lens,
            HEADS,
            HEAD_DIM,
            entries,
            schedule,
            MAX_LEN // ratio,
            native,
            varlen=decode_varlen,
        ),
        decode_shard=shard,
    )


def _prefill_metadata(
    case, rows, ratio, chunk_bounds, query_start_loc, gather_rows, gather, split=None
):
    """`split`: (ShardQ split, this rank's token indices) when `rows` and
    the bounds are a rank's tokens, numbered compactly."""
    chunks = []
    for req_lo, req_hi, t0, t1 in chunk_bounds:
        ends = torch.tensor(
            [(rows[t][1] + 1) // ratio for t in range(t0, t1)], dtype=torch.int32
        ).to(DEVICE)
        chunks.append(
            DeepseekV32IndexerPrefillChunkMetadata(
                block_table=case.block_table[req_lo:req_hi],
                cu_seqlen_ks=torch.zeros_like(ends),
                cu_seqlen_ke=ends,
                cu_seq_lens=torch.zeros(1, dtype=torch.int32, device=DEVICE),
                token_to_seq=torch.zeros(1, dtype=torch.int32, device=DEVICE),
                total_seq_lens=1,
                max_seqlen_k=int(ends.max()),
                token_start=t0,
                token_end=t1,
                num_reqs=req_hi - req_lo,
                req_start=req_lo,
            )
        )
    seq_lens = torch.tensor(case.seq_lens)
    context_lens = (seq_lens // ratio).int().to(DEVICE)
    plans = plan_prefill_chunks(
        chunks,
        query_start_loc,
        seq_lens,
        context_lens,
        ratio,
        CAND_BLOCK,
        0.0 if gather else None,
        torch.tensor(query_start_loc, dtype=torch.int32, device=DEVICE),
    )
    return RocmMxfp4IndexerMetadata(
        seq_lens=None,
        max_seq_len=max(case.seq_lens),
        slot_mapping=None,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=len(case.seq_lens),
        num_prefill_tokens=len(rows),
        prefill=types.SimpleNamespace(
            chunks=chunks,
            shardq_split=split and split[0],
            shardq_gather_indices=split and split[1],
        ),
        prefill_plans=plans,
        gather_launches=plan_gather_launches(chunks, plans, gather_rows),
    )


# The kernel prefers 128-token pages.
BLOCKS = pytest.mark.parametrize("block", [128, 64])


@BLOCKS
def test_k_store_stays_inside_its_pages(block):
    """The writer touches only its pages of the block-major pool. What they hold
    is checked by the layer tests, which read them back through aiter's kernel."""
    set_random_seed(0)
    case = _Case([700, 333], block)
    assert int(case.pool[~case.page_bytes].count_nonzero()) == 0


@pytest.mark.parametrize(
    "rows, width, k, step_rows",
    # vLLM's kernel below 128 step rows, aiter's from 128 and on every k=2048:
    # FlyDSL decode on <= 32 rows of >= 131072 columns, radix one-block otherwise
    [
        (8, 4096, 512, None),
        (128, 4096, 512, None),
        (128, 16384, 512, None),
        (128, 4096, 1024, None),
        (8, 131072, 512, 128),
        (8, 16384, 2048, None),
        (8, 131072, 2048, None),
    ],
)
def test_topk_matches_torch_on_both_kernels(rows, width, k, step_rows):
    set_random_seed(0)
    logits = torch.randn(rows, width, device=DEVICE)
    lengths = torch.randint(1, width + 1, (rows,), dtype=torch.int32, device=DEVICE)
    lengths[0] = k // 2  # shorter than k, so the rest of the row pads with -1
    lengths[1] = 0
    lengths[2] = -7
    out = torch.full((rows, k), 7, dtype=torch.int32, device=DEVICE)
    ops._topk(logits, lengths, out, k, step_rows)
    for r in range(rows):
        length = max(int(lengths[r]), 0)
        n = min(k, length)
        want = torch.topk(logits[r, :length], n).indices.sort().values
        got = out[r]
        assert torch.equal(got[got >= 0].sort().values, want.int())
        assert int((got == -1).sum()) == k - n


def _assert_packs_from_row_lens(out, md, block_table, block_size):
    """The decode ragged top-k packed in one launch from the step's row bounds
    equals the counted 4-launch path."""
    n = md.num_decode_tokens
    if n == 0:
        return
    args = (
        torch.arange(n, dtype=torch.int32, device=DEVICE),
        block_table,
        block_size,
        torch.ones(n, dtype=torch.bool, device=DEVICE),
    )
    row_lens = _mxfp4_decode_row_lens({"indexer": md}, "indexer")
    got = _pack_topk_ragged_from_lens(out[:n], row_lens, *args)
    assert got is not None
    want = _compute_global_topk_ragged_indices_and_indptr_old(out[:n], *args)
    nnz = int(want[1][-1])
    assert torch.equal(got[1], want[1]) and torch.equal(got[2], want[2])
    assert torch.equal(got[0][:nnz], want[0][:nnz])


def _run_layers(
    monkeypatch, case, rows, metadata, k=TOPK, pad=0, pool_blocks=POOL_BLOCKS
):
    """Ratio-2 dense layer, the candidate source, and a consumer both ways;
    each checked against the torch reference."""
    num_rows = len(rows)
    q, q_scale, weights, q_ref = _queries(num_rows)
    hidden = torch.empty(num_rows + pad, 1, device=DEVICE)

    def topk_buffer():
        return torch.full((num_rows + pad + 2, k), 7, dtype=torch.int32, device=DEVICE)

    def assert_tail(out):
        assert bool((out[num_rows : num_rows + pad] == -1).all())
        assert bool((out[num_rows + pad :] == 7).all())

    def assert_packs_from_row_lens(out, md, ratio):
        if md.decode is None:
            return
        _assert_packs_from_row_lens(
            out, md, md.decode.block_table, case.cache[ratio].shape[1]
        )

    dense = metadata(2)
    _forward_context(monkeypatch, dense)
    out = topk_buffer()
    ops.rocm_mxfp4_sparse_attn_indexer(
        hidden,
        "indexer",
        case.cache[2],
        q,
        q_scale,
        weights,
        k,
        HEAD_DIM,
        MAX_LEN // 2,
        out,
        compress_ratio=2,
    )
    for i, (req, pos) in enumerate(rows):
        end = (pos + 1) // 2
        keys = case.keys(2, req, end)
        _assert_topk(out[i], _scores(q_ref[i], weights[i], keys), k)
    assert_tail(out)
    assert_packs_from_row_lens(out, dense, 2)

    source = metadata(1)
    _forward_context(monkeypatch, source)
    pool = torch.full(
        (num_rows + pad + 2, pool_blocks), 5, dtype=torch.int32, device=DEVICE
    )
    out = topk_buffer()
    ops.rocm_mxfp4_sparse_attn_indexer(
        hidden,
        "indexer",
        case.cache[1],
        q,
        q_scale,
        weights,
        k,
        HEAD_DIM,
        MAX_LEN,
        out,
        compress_ratio=1,
        candidate_blocks=pool,
        candidate_block_size=CAND_BLOCK,
        candidate_write=True,
    )
    allowed = []
    for i, (req, pos) in enumerate(rows):
        scores = _scores(q_ref[i], weights[i], case.keys(1, req, pos + 1))
        _assert_topk(out[i], scores, k)
        _assert_topk(pool[i], _block_maxima(scores), pool_blocks)
        mask = torch.zeros_like(scores, dtype=torch.bool)
        for block in pool[i][pool[i] >= 0].tolist():
            mask[block * CAND_BLOCK : (block + 1) * CAND_BLOCK] = True
        allowed.append(torch.where(mask, scores, float("-inf")))
    assert_tail(out)
    assert_packs_from_row_lens(out, source, 1)

    pa = ops._aiter()
    build = pa.build_candidate_gather
    builds = []

    def counting_build(*args, **kwargs):
        builds.append(1)
        return build(*args, **kwargs)

    monkeypatch.setattr(pa, "build_candidate_gather", counting_build)
    if k == 512:
        monkeypatch.setattr(ops, "_remap_compact_topk", None)
    for gather in (True, False):
        consumer = metadata(1, gather)
        consumer.decode_use_gather = gather
        _forward_context(monkeypatch, consumer)
        builds.clear()
        # Two consumer layers of one step: the second reuses the first's pools.
        for _ in range(2):
            out = topk_buffer()
            ops.rocm_mxfp4_sparse_mqa_indexer(
                hidden,
                "indexer",
                case.cache[1],
                q,
                q_scale,
                weights,
                k,
                HEAD_DIM,
                MAX_LEN,
                out,
                1,
                pool,
                CAND_BLOCK,
                pool_blocks * CAND_BLOCK,
            )
            for i in range(num_rows):
                _assert_topk(out[i], allowed[i], k)
            assert_tail(out)
            assert_packs_from_row_lens(out, consumer, 1)
        if gather:
            launches = len(consumer.gather_launches) + (consumer.decode is not None)
            assert len(builds) == launches


@BLOCKS
@pytest.mark.parametrize(
    "query_lens",
    # Uniform steps launch the dense layers on next_n-row sequences, also with
    # cudagraph padding (query length 0) after them; a ragged step keeps a row
    # per token.
    [[6, 6, 6, 6], [2, 2, 2], [2, 2, 2, 0], [2, 1, 2]],
    ids=["native6", "native2", "padded", "ragged"],
)
def test_decode_layers_match_reference(monkeypatch, block, query_lens):
    set_random_seed(0)
    next_n = max(query_lens)
    case = _Case([q and n for q, n in zip(query_lens, [900, 333, 610, 1200])], block)
    # a padding request has next_n rows of its own and no context
    rows = [
        (req, n - q + j if q else -1)
        for req, (n, q) in enumerate(zip(case.seq_lens, query_lens))
        for j in range(q or next_n)
    ]
    _run_layers(
        monkeypatch,
        case,
        rows,
        lambda r, gather=False: _decode_metadata(case, rows, r, query_lens),
    )


@BLOCKS
@pytest.mark.parametrize(
    "query_lens",
    # Adaptive verification: requests of 1 to next_n rows; trailing slots are empty.
    [[2, 1, 2], [6, 1, 3, 6], [6, 3, 1, 0]],
    ids=["ragged2", "ragged6", "empty_slot"],
)
def test_varlen_decode_layers_match_reference(monkeypatch, block, query_lens):
    set_random_seed(0)
    case = _Case([q and n for q, n in zip(query_lens, [900, 333, 610, 1200])], block)
    rows = [
        (req, n - q + j)
        for req, (n, q) in enumerate(zip(case.seq_lens, query_lens))
        for j in range(q)
    ]
    assert (
        _decode_metadata(case, rows, 1, query_lens, varlen=True).decode_varlen
        is not None
    )
    _run_layers(
        monkeypatch,
        case,
        rows,
        lambda r, gather=False: _decode_metadata(
            case, rows, r, query_lens, varlen=True
        ),
    )

    # Varlen launches select the same entries as per-row ones, in any order.
    q, q_scale, weights, _ = _queries(len(rows))
    hidden = torch.empty(len(rows), 1, device=DEVICE)
    outs = []
    for varlen in (False, True):
        out = torch.full((len(rows), TOPK), 7, dtype=torch.int32, device=DEVICE)
        _forward_context(
            monkeypatch, _decode_metadata(case, rows, 2, query_lens, varlen=varlen)
        )
        ops.rocm_mxfp4_sparse_attn_indexer(
            hidden,
            "indexer",
            case.cache[2],
            q,
            q_scale,
            weights,
            TOPK,
            HEAD_DIM,
            MAX_LEN // 2,
            out,
            compress_ratio=2,
        )
        source = torch.full((len(rows), TOPK), 7, dtype=torch.int32, device=DEVICE)
        pool = torch.full((len(rows), POOL_BLOCKS), 5, dtype=torch.int32, device=DEVICE)
        _forward_context(
            monkeypatch, _decode_metadata(case, rows, 1, query_lens, varlen=varlen)
        )
        ops.rocm_mxfp4_sparse_attn_indexer(
            hidden,
            "indexer",
            case.cache[1],
            q,
            q_scale,
            weights,
            TOPK,
            HEAD_DIM,
            MAX_LEN,
            source,
            compress_ratio=1,
            candidate_blocks=pool,
            candidate_block_size=CAND_BLOCK,
            candidate_write=True,
        )
        outs.append((out, source, pool))
    for rowwise, varlen in zip(*outs):
        assert torch.equal(rowwise.sort(dim=1).values, varlen.sort(dim=1).values)


@pytest.mark.parametrize(
    "seq_lens,new_tokens,chunks",
    [
        # one request past a cached prefix, then one sliced into two chunks
        ([760, 500], [300, 500], [(0, 1, 0, 300), (1, 2, 300, 560), (1, 2, 560, 800)]),
        # three requests in one chunk, the first two with equal rows
        ([600, 450, 900], [200, 200, 120], [(0, 3, 0, 520)]),
        # four requests with four different query lengths in one chunk
        ([900, 600, 450, 700], [150, 90, 200, 60], [(0, 4, 0, 500)]),
    ],
    ids=["sliced", "batched", "ragged"],
)
# The consumers rejoin a request's rows across chunks, then cut them at most
# gather_rows a launch.
@pytest.mark.parametrize("gather_rows", [1 << 20, 128], ids=["joined", "cut"])
@BLOCKS
def test_prefill_layers_match_reference(
    monkeypatch, seq_lens, new_tokens, chunks, gather_rows, block
):
    set_random_seed(0)
    case = _Case(seq_lens, block)
    rows = [
        (req, n - q + i)
        for req, (n, q) in enumerate(zip(seq_lens, new_tokens))
        for i in range(q)
    ]
    query_start_loc = [0, *itertools.accumulate(new_tokens)]
    _run_layers(
        monkeypatch,
        case,
        rows,
        lambda r, gather=True: _prefill_metadata(
            case, rows, r, chunks, query_start_loc, gather_rows, gather
        ),
    )


@pytest.mark.parametrize("k", [TOPK, 512, 1024])
@pytest.mark.parametrize("step, pad", [("decode", 3), ("mixed", 0), ("mixed", 3)])
def test_decode_rows_skip_the_fill_in_mixed_and_padded_steps(monkeypatch, step, pad, k):
    set_random_seed(0)
    dec_lens = [900, 1500, 610, 0]
    pre_lens, new_tokens = ([760, 450], [60, 40]) if step == "mixed" else ([], [])
    case = _Case(dec_lens + pre_lens, 128)
    nd = len(dec_lens)
    rows = [(req, n - 1 if n else -1) for req, n in enumerate(dec_lens)]
    rows += [
        (nd + r, n - q + i)
        for r, (n, q) in enumerate(zip(pre_lens, new_tokens))
        for i in range(q)
    ]
    query_start_loc = [
        *range(nd + 1),
        *(nd + t for t in itertools.accumulate(new_tokens)),
    ]

    def metadata(ratio, gather=True):
        md = _decode_metadata(case, rows[:nd], ratio, [1] * nd)
        md.num_decodes = nd
        if pre_lens:
            chunk = [(nd, len(case.seq_lens), nd, len(rows))]
            pre = _prefill_metadata(
                case, rows, ratio, chunk, query_start_loc, 1 << 20, gather
            )
            md.prefill, md.prefill_plans = pre.prefill, pre.prefill_plans
            md.gather_launches = pre.gather_launches
            md.num_prefills = len(pre_lens)
            md.num_prefill_tokens = len(rows) - nd
        return md

    pool_blocks = max(POOL_BLOCKS, 2 * k // CAND_BLOCK)
    _run_layers(monkeypatch, case, rows, metadata, k, pad, pool_blocks)


def _rope_gptj(x, cos_sin, positions):
    """GPT-J RoPE on the last 64 dims, as the indexer rotates Q and K: bf16 in
    and out."""
    x = x.bfloat16().float()
    cos, sin = cos_sin[positions].chunk(2, dim=-1)
    if x.dim() == 3:
        cos, sin = cos[:, None], sin[:, None]
    rot = x[..., -64:]
    even, odd = rot[..., 0::2].clone(), rot[..., 1::2].clone()
    rot[..., 0::2] = even * cos - odd * sin
    rot[..., 1::2] = odd * cos + even * sin
    return x.bfloat16()


def _mxfp4_round_trip(x):
    """MXFP4 round trip of x, rounded as the writers do: a scale of
    2^ceil(log2(amax / 6)) per 32 values, then the nearest e2m1 value, ties to
    even."""
    blocks = x.float().unflatten(-1, (-1, 32))
    amax = blocks.abs().amax(-1, keepdim=True).clamp(min=2**-126)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 6)))
    y = (blocks / scale).clamp(-6, 6)
    # Even codes first: argmin keeps the first of two equal distances.
    grid = torch.cat([_E2M1[0::2], _E2M1[1::2]]).to(x.device)
    idx = (y.abs()[..., None] - grid).abs().argmin(-1)
    return (grid[idx] * y.sign() * scale).flatten(-2)


def _torch_keys(case, ratio, req):
    """A request's compressed keys in torch: k_norm of each group's last
    token, rotated at the group's first position, through MXFP4."""
    k = case.k_pre[req][ratio - 1 :: ratio].float()
    k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6) * case.norm
    pos = torch.arange(k.shape[0], device=DEVICE) * ratio
    return _mxfp4_round_trip(_rope_gptj(k, case.cos_sin, pos))


def _topk_indices(q, weights, keys, ends, k):
    """Top-k of sum_h relu(q_h . key) * weights_h over each row's [0, end)."""
    scores = (torch.einsum("thd,cd->thc", q, keys).relu() * weights[..., None]).sum(1)
    cols = torch.arange(keys.shape[0], device=DEVICE)
    return scores.masked_fill(cols >= ends[:, None], float("-inf")).topk(k).indices


def _recall(selected, reference):
    """Per row, the fraction of the reference top-k that `selected` picked."""
    return (selected[:, :, None] == reference[:, None, :]).any(1).float().mean(1)


@BLOCKS
@pytest.mark.parametrize("ratio", [2, 1])
@pytest.mark.parametrize("step", ["decode", "prefill"])
def test_selection_from_bf16_matches_torch(monkeypatch, step, ratio, block):
    """End to end from bf16 K and Q: vLLM's MXFP4 K store and Q quant, the
    paged pool, metadata from the planning functions the builder calls, and
    the indexer op pick what the same MXFP4 math picks in torch."""
    set_random_seed(0)
    if step == "decode":
        case = _Case([3000, 2600, 1900, 3500, 1200, 2200, 3900, 1600], block)
        rows = [(req, n - 1) for req, n in enumerate(case.seq_lens)]
        metadata = _decode_metadata(case, rows, ratio, [1] * len(rows))
    else:
        new_tokens = [300, 200, 250]
        case = _Case([1500, 900, 2000], block)
        rows = [
            (req, n - q + i)
            for req, (n, q) in enumerate(zip(case.seq_lens, new_tokens))
            for i in range(q)
        ]
        metadata = _prefill_metadata(
            case,
            rows,
            ratio,
            [(0, len(new_tokens), 0, len(rows))],
            [0, *itertools.accumulate(new_tokens)],
            1 << 20,
            gather=False,
        )
    num_rows = len(rows)
    q_bf16 = torch.randn(num_rows, HEADS, HEAD_DIM, device=DEVICE).to(torch.bfloat16)
    w = torch.randn(num_rows, HEADS, device=DEVICE)
    pos = torch.tensor([p for _, p in rows], device=DEVICE)
    scales = (HEAD_DIM**-0.5, HEADS**-0.5)

    (q, q_scale), weights = rocm_mxfp4_indexer_q_quant(
        pos, q_bf16, case.cos_sin, w, *scales
    )
    _forward_context(monkeypatch, metadata)
    out = torch.full((num_rows, TOPK), 7, dtype=torch.int32, device=DEVICE)
    ops.rocm_mxfp4_sparse_attn_indexer(
        torch.empty(num_rows, 1, device=DEVICE),
        "indexer",
        case.cache[ratio],
        q,
        q_scale,
        weights,
        TOPK,
        HEAD_DIM,
        MAX_LEN // ratio,
        out,
        compress_ratio=ratio,
    )
    ends = (pos + 1) // ratio
    assert bool(((out >= 0) & (out < ends[:, None])).all())
    assert all(row.unique().numel() == TOPK for row in out)

    q_ref = _mxfp4_round_trip(_rope_gptj(q_bf16, case.cos_sin, pos))
    w_ref = w * scales[0] * scales[1]
    agree = []
    for req in range(len(case.seq_lens)):
        mine = torch.tensor([r == req for r, _ in rows], device=DEVICE)
        ref = _topk_indices(
            q_ref[mine], w_ref[mine], _torch_keys(case, ratio, req), ends[mine], TOPK
        )
        agree.append(_recall(out[mine], ref))
    assert torch.cat(agree).mean().item() >= 0.99


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize(
    "query_lens",
    [[7] * 8 + [0], [7] * 8 + [0] * 2, [7, 3, 5, 1, 6, 2, 4] * 5 + [0]],
    ids=["below-gate", "native-padded", "flat-padded"],
)
def test_decode_row_shard_matches_replicated(monkeypatch, world, query_lens):
    set_random_seed(0)
    next_n = max(query_lens)
    case = _Case([q and 24 + 211 * i % 1500 for i, q in enumerate(query_lens)], 128)
    rows = [
        (req, n - q + j if q else -1)
        for req, (n, q) in enumerate(zip(case.seq_lens, query_lens))
        for j in range(q or next_n)
    ]
    num_rows = len(rows)
    q, q_scale, weights, _ = _queries(num_rows)
    hidden = torch.empty(num_rows, 1, device=DEVICE)

    def layers(tp, rank, pool):
        def run(op, ratio, *args, **kwargs):
            metadata = _decode_metadata(case, rows, ratio, query_lens, tp, rank)
            metadata.decode_use_gather = True
            _forward_context(monkeypatch, metadata)
            out = torch.arange(2 * num_rows * TOPK, device=DEVICE).int().view(-1, TOPK)
            op(
                hidden,
                "indexer",
                case.cache[ratio],
                q,
                q_scale,
                weights,
                TOPK,
                HEAD_DIM,
                MAX_LEN // ratio,
                out,
                *args,
                **kwargs,
            )
            return out

        return [
            run(ops.rocm_mxfp4_sparse_attn_indexer, 2, compress_ratio=2),
            run(
                ops.rocm_mxfp4_sparse_attn_indexer,
                1,
                compress_ratio=1,
                candidate_blocks=pool,
                candidate_block_size=CAND_BLOCK,
                candidate_write=True,
            ),
            run(
                ops.rocm_mxfp4_sparse_mqa_indexer,
                1,
                1,
                pool,
                CAND_BLOCK,
                POOL_BLOCKS * CAND_BLOCK,
            ),
        ]

    def sets(t):
        return t.sort(dim=-1).values

    pool = torch.empty(2 * num_rows, POOL_BLOCKS, dtype=torch.int32, device=DEVICE)
    ref = layers(1, 0, pool)
    shard = _decode_metadata(case, rows, 1, query_lens, world).decode_shard
    assert (shard is not None) == (num_rows >= 64)
    span = 0 if shard is None else shard.span
    sent: list[list[torch.Tensor]] = [[] for _ in range(world)]
    for exchange in (False, True):
        gathered: list[torch.Tensor] = [torch.cat(layer) for layer in zip(*sent)]
        for rank in range(world):
            pending = iter(gathered)

            def all_gather(local, dim, rank=rank, exchange=exchange, pending=pending):
                local = local.view(torch.int32)
                assert dim == 0 and local.shape == (span, TOPK)
                if not exchange:
                    sent[rank].append(local.clone())
                    return local.new_zeros(world * span, TOPK).view(torch.float32)
                out = next(pending).clone()
                out[rank * span : (rank + 1) * span] = local
                return out.view(torch.float32)

            group = types.SimpleNamespace(all_gather=all_gather)
            monkeypatch.setattr(ops, "get_tp_group", lambda group=group: group)
            outs = layers(world, rank, torch.randint_like(pool, 0, 200))
            assert len(sent[rank]) == (3 if shard else 0)
            if exchange:
                for got, want, ratio in zip(outs, ref, (2, 1, 1)):
                    assert torch.equal(sets(got), sets(want))
                    _assert_packs_from_row_lens(
                        got,
                        _decode_metadata(case, rows, ratio, query_lens, world, rank),
                        case.block_table[[req for req, _ in rows]],
                        case.cache[ratio].shape[1],
                    )


@pytest.mark.parametrize("world", [2, 4])
@pytest.mark.parametrize("gather", [True, False], ids=["gather", "dense"])
def test_prefill_shardq_split_matches_replicated(monkeypatch, world, gather):
    """Each TP rank scores its ShardQ tokens: the ratio-2 layer, the candidate
    source, and a consumer whose candidate rows of other ranks hold junk must
    select what the replicated run selects for them, and the exchange puts
    every row back in token order. Rows compare as sets: the top-k order
    within a row depends on the batch shape."""
    from vllm.v1.attention.ops.pcp import segment_token_ids, zigzag_partition

    set_random_seed(0)
    # The first request is too short to reach every rank.
    seq_lens, new_tokens = [1400, 900, 1600], [2, 500, 1600]
    chunk_bounds = [(0, 2, 0, 502), (2, 3, 502, 1302), (2, 3, 1302, 2102)]
    case = _Case(seq_lens, 128)
    rows = [
        (req, n - q + i)
        for req, (n, q) in enumerate(zip(seq_lens, new_tokens))
        for i in range(q)
    ]
    num_rows = len(rows)
    query_start_loc = [0, *itertools.accumulate(new_tokens)]
    q, q_scale, weights, _ = _queries(num_rows)
    hidden = torch.empty(num_rows, 1, device=DEVICE)
    rank_token_ids = [
        segment_token_ids(segments, np.asarray(query_start_loc))
        for segments in zigzag_partition(np.array(new_tokens), world)
    ]
    token_ids = np.concatenate(rank_token_ids)
    # What the layers read of the attention PCP batch.
    split = types.SimpleNamespace(
        num_decode_tokens=0,
        num_tokens_per_rank=list(map(len, rank_token_ids)),
        token_ids=torch.from_numpy(token_ids).to(DEVICE),
    )

    def layers(tokens, pool):
        """The three layers over `tokens` (all rows when None)."""
        meta_rows, bounds, qsl, shardq = rows, chunk_bounds, query_start_loc, None
        if tokens is not None:
            meta_rows = [rows[t] for t in tokens]
            compact = np.searchsorted(tokens, [b[2:] for b in chunk_bounds])
            bounds = [
                (lo, hi, t0, t1)
                for (lo, hi, _, _), (t0, t1) in zip(chunk_bounds, compact)
                if t1 > t0
            ]
            qsl = np.searchsorted(tokens, query_start_loc).tolist()
            shardq = (split, torch.from_numpy(tokens).to(DEVICE))

        def run(op, ratio, *args, **kwargs):
            metadata = _prefill_metadata(
                case, meta_rows, ratio, bounds, qsl, 128, gather, shardq
            )
            _forward_context(monkeypatch, metadata)
            out = torch.full((num_rows, TOPK), 7, dtype=torch.int32, device=DEVICE)
            op(hidden, "indexer", case.cache[ratio], q, q_scale, weights, TOPK,
               HEAD_DIM, MAX_LEN // ratio, out, *args, **kwargs)  # fmt: skip
            return out

        return (
            run(ops.rocm_mxfp4_sparse_attn_indexer, 2, compress_ratio=2),
            run(
                ops.rocm_mxfp4_sparse_attn_indexer,
                1,
                compress_ratio=1,
                candidate_blocks=pool,
                candidate_block_size=CAND_BLOCK,
                candidate_write=True,
            ),
            run(
                ops.rocm_mxfp4_sparse_mqa_indexer,
                1,
                1,
                pool,
                CAND_BLOCK,
                POOL_BLOCKS * CAND_BLOCK,
            ),
        )

    def sets(t):
        return t.sort(dim=-1).values

    ref_pool = torch.empty(num_rows, POOL_BLOCKS, dtype=torch.int32, device=DEVICE)
    ref = layers(None, ref_pool)
    for rank, tokens in enumerate(rank_token_ids):
        mine = torch.from_numpy(tokens).to(DEVICE)
        gathered: list[torch.Tensor] = []

        def all_gatherv(local, dim, sizes, gathered=gathered):
            gathered.append(local.clone())
            # The other ranks' rows, so the exchange can be checked whole.
            return ref[len(gathered) - 1][torch.from_numpy(token_ids).to(DEVICE)]

        group = types.SimpleNamespace(rank_in_group=rank, all_gatherv=all_gatherv)
        monkeypatch.setattr(
            rocm_aiter_mla_sparse, "get_pcp_group", lambda _, g=group: g
        )
        pool = torch.randint(0, 200, ref_pool.shape, dtype=torch.int32, device=DEVICE)
        outs = layers(tokens, pool)
        assert len(gathered) == 3
        for local, out, want in zip(gathered, outs, ref):
            assert torch.equal(sets(local), sets(want[mine]))
            assert torch.equal(sets(out), sets(want))
        assert torch.equal(sets(pool[: len(tokens)]), sets(ref_pool[mine]))
