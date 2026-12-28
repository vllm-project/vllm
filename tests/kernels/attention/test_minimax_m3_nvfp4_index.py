# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 NVFP4 index scorers (FlyDSL) against AITER's FP8 scorers and an
fp32 reference over the same e4m3 keys; the context-parallel push scorer
(4-row and 8-row request builds) against the single-head scorer, bit for bit,
on one GPU."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm (gfx950) FlyDSL kernels", allow_module_level=True)

from vllm.platforms.rocm import on_gfx950  # noqa: E402

if not on_gfx950():
    pytest.skip("gfx950 instructions", allow_module_level=True)

from tests.kernels.attention.minimax_m3_nvfp4_ref import dequant  # noqa: E402
from tests.kernels.attention.test_minimax_m3_index_topk_decode import (  # noqa: E402
    KINDS,
    _scores,
    _topk_out,
    _width,
)
from vllm.config import KVTransferConfig  # noqa: E402
from vllm.models.minimax_m3.amd import indexer_nvfp4  # noqa: E402
from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (  # noqa: E402
    minimax_m3_index_topk_decode_indices,
)
from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode import (  # noqa: E402
    host as decode_host,
)
from vllm.models.minimax_m3.amd.ops.nvfp4_index_decode import (  # noqa: E402
    kernel_cp_push as cp,
)
from vllm.models.minimax_m3.amd.ops.nvfp4_index_prefill import (  # noqa: E402
    host as prefill_host,
)

minimax_m3_nvfp4_index_score_decode = decode_host.minimax_m3_nvfp4_index_score_decode
minimax_m3_nvfp4_index_score_prefill = prefill_host.minimax_m3_nvfp4_index_score_prefill

BLOCK = 128
D = 128
SPECIAL_LENS = [0, 1, 2, 3, 127, 128, 129, 1024]  # padding, short and edge rows


def _index_cache(num_blocks: int, page_step: int = 1) -> torch.Tensor:
    """Random NVFP4 index pages `page_step` pages apart (a view of a larger
    cache)."""
    n = num_blocks * page_step
    cache = torch.randint(0, 256, (n, BLOCK * 72), device="cuda").to(torch.uint8)
    s = torch.rand(n, BLOCK * 8, device="cuda") * 1.75 + 0.25
    cache[:, BLOCK * 64 :] = s.to(torch.float8_e4m3fn).view(torch.uint8)
    return cache.view(n, BLOCK, 72)[::page_step]


def _fp8_keys(cache: torch.Tensor) -> torch.Tensor:
    """Every page's keys as e4m3_rn_satfinite(e2m1 x scale), [nb, 128, 128]."""
    flat = cache.reshape(cache.shape[0], -1)
    keys = dequant(
        flat[:, : BLOCK * 64].view(-1, BLOCK, 64),
        flat[:, BLOCK * 64 :].view(-1, BLOCK, 8),
    )
    return keys.clamp(-448, 448).to(torch.float8_e4m3fn)


def _block_table(seq_lens, share=False):
    """Shuffled pages per request; `share`: some requests start with another
    request's pages (a shared prefix)."""
    widths = [(s + BLOCK - 1) // BLOCK for s in seq_lens]
    num_blocks = sum(widths) + 2
    perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
    table = torch.zeros(len(seq_lens), max(widths), dtype=torch.int32, device="cuda")
    start = 0
    for r, w in enumerate(widths):
        table[r, :w] = perm[start : start + w]
        start += w
    for r in range(len(seq_lens) if share else 0):
        src = 0 if r % 2 == 0 else 3 * (r // 6)
        n = min(widths[r], widths[src], 10 if r % 2 == 0 else 6)
        if r != src:
            table[r, :n] = table[src, :n]
    return table, num_blocks


def _spoil_unwritten(cache, table, seq_lens):
    """Random scale bytes, NaN and the largest ones included, in every token
    slot past its requests' ends. Only `local_blocks=0` scores the blocks that
    hold them."""
    tokens = torch.arange(table.shape[1] * BLOCK, device="cuda").view(-1, BLOCK)
    written = tokens < seq_lens[:, None, None]
    used = written[..., 0]
    count = torch.zeros(cache.shape[:2], dtype=torch.int32, device="cuda")
    count.index_add_(0, table[used].long(), written[used].int())
    scales = cache.view(cache.shape[0], -1)[:, BLOCK * 64 :].view(-1, BLOCK, 8)
    noise = torch.randint(0, 256, scales.shape, device="cuda").to(torch.uint8)
    scales[count == 0] = noise[count == 0]


def _lens(num_reqs: int, hi: int) -> list[int]:
    lens = torch.randint(1, hi, (num_reqs,)).tolist()
    for i, v in enumerate(SPECIAL_LENS[: num_reqs // 2]):
        lens[2 * i + 1] = v
    return lens


def _ref_block_scores(q_rows, keys, kv_lens, init_blocks, local_blocks):
    """[H, R, nb] per-block max of q . k over each row's visible tokens, -inf
    where none is visible, AITER's init (1e30) / local (1e29) sentinels."""
    nb = keys.shape[0] // BLOCK
    dots = torch.einsum("rhd,td->hrt", q_rows.float(), keys)
    tok = torch.arange(nb * BLOCK, device=keys.device)
    dots = dots.masked_fill(tok[None, None, :] >= kv_lens[None, :, None], -torch.inf)
    mx = dots.view(dots.shape[0], dots.shape[1], nb, BLOCK).amax(-1)
    rb = (kv_lens.clamp(min=0) + BLOCK - 1) // BLOCK  # visible blocks per row
    blk = torch.arange(nb, device=keys.device)[None, :]
    vis = blk < rb[:, None]
    init = vis & (blk < init_blocks)
    local = vis & (blk >= (rb - local_blocks).clamp(min=0)[:, None])
    mx = torch.where(init[None], torch.full_like(mx, 1e30), mx)
    return torch.where(local[None], torch.full_like(mx, 1e29), mx)


def _assert_scores(got, want, msg=None):
    """Sentinels and -inf identical; finite scores close."""
    exact = ~torch.isfinite(want) | (want >= 1e28)
    assert torch.equal(got[exact], want[exact]), msg
    torch.testing.assert_close(got[~exact], want[~exact], rtol=2e-4, atol=1e-3, msg=msg)


def _check_decode(actual, q, keys, table, lens, query_len, init_blocks, local_blocks):
    """Each request's rows against the reference; nothing past its blocks
    written."""
    for r, s in enumerate(lens):
        nb = (s + BLOCK - 1) // BLOCK
        sl = slice(r * query_len, (r + 1) * query_len)
        assert actual[:, sl, nb:].isnan().all(), (r, s)
        if nb == 0:
            continue
        kv_lens = (s - query_len + 1 + torch.arange(query_len, device="cuda")).clamp(
            min=0
        )
        page_keys = keys[table[r, :nb].long()].reshape(-1, D)
        want = _ref_block_scores(q[sl], page_keys, kv_lens, init_blocks, local_blocks)
        _assert_scores(actual[:, sl, :nb], want, (r, s))


@pytest.mark.parametrize(
    ("num_heads", "query_len"),
    [(1, 1), (1, 4), (1, 16), (2, 4), (4, 1), (4, 4), (4, 5), (4, 8)],
)
@pytest.mark.parametrize("page_step", [1, 2])
def test_index_decode_matches_aiter_fp8(num_heads, query_len, page_step):
    """Every block a row can see against AITER's FP8 decode scorer."""
    from aiter.ops.msa_attention import pa_sparse_block_score_decode

    torch.manual_seed(0)
    lens = [5, 300, 2100, 9000]
    table, num_blocks = _block_table(lens)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cache = _index_cache(num_blocks, page_step)
    rows = len(lens) * query_len
    q = (torch.randn(rows, num_heads, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    width = (max(lens) + BLOCK - 1) // BLOCK
    args = (table, seq_lens, 1, 2, query_len, max(lens))
    actual = torch.full((num_heads, rows, width), float("nan"), device="cuda")
    minimax_m3_nvfp4_index_score_decode(q, cache, actual, *args)
    expected = torch.full_like(actual, float("nan"))
    pages = _fp8_keys(cache)
    for h0 in range(0, num_heads, 2):  # AITER builds one- and two-head scorers
        pa_sparse_block_score_decode(
            q[:, h0 : h0 + 2].contiguous(), pages, expected[h0 : h0 + 2], *args
        )
    torch.accelerator.synchronize()
    for r, s in enumerate(lens):
        for t in range(query_len):
            row = r * query_len + t
            seen = (max(s - query_len + t + 1, 0) + BLOCK - 1) // BLOCK
            got, want = actual[:, row, :seen], expected[:, row, :seen]
            finite = want < 1e28
            assert torch.equal(got[~finite], want[~finite])
            torch.testing.assert_close(got[finite], want[finite], rtol=1e-5, atol=1e-4)


@pytest.mark.parametrize(
    ("num_heads", "query_len"), [(1, 1), (1, 4), (2, 3), (4, 1), (4, 4), (4, 6), (4, 8)]
)
@pytest.mark.parametrize("num_reqs", [1, 40, 130])
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(1, 2), (0, 1)])
@pytest.mark.parametrize("buffered", [False, True])
def test_index_decode_matches_reference(
    num_heads, query_len, num_reqs, init_blocks, local_blocks, buffered, monkeypatch
):
    """Request chunks, shared prefixes, padding requests, sequences shorter
    than the query; `buffered` forces the LDS-buffered variant."""
    if buffered:
        monkeypatch.setattr(decode_host, "BUFFER_MIN_BYTES", 0)
        monkeypatch.setattr(decode_host, "UNITS_PER_SLOT", 1)
    torch.manual_seed(num_reqs)
    lens = _lens(num_reqs, 6000)
    table, num_blocks = _block_table(lens, share=True)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cache = _index_cache(num_blocks, 2 if num_reqs == 40 else 1)
    rows = num_reqs * query_len
    q = (torch.randn(rows, num_heads, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    width = (max(lens) + BLOCK - 1) // BLOCK + 2
    actual = torch.full((num_heads, rows, width), float("nan"), device="cuda")
    minimax_m3_nvfp4_index_score_decode(
        q,
        cache,
        actual,
        table,
        seq_lens,
        init_blocks,
        local_blocks,
        query_len,
        max(lens),
    )
    keys = _fp8_keys(cache).float()
    torch.accelerator.synchronize()
    _check_decode(actual, q, keys, table, lens, query_len, init_blocks, local_blocks)


@pytest.mark.parametrize(("num_heads", "query_len"), [(1, 4), (4, 4)])
def test_index_decode_graph_replays_new_lengths(num_heads, query_len):
    """Captured once at a large max_seq_len, replayed with new lengths and
    queries."""
    torch.manual_seed(5)
    sets = [
        [140000, 6, 70001, 129, 7, 5000, 0, 128],
        [6, 127, 2048, 140000, 40000, 300, 129, 0],
    ]
    table, num_blocks = _block_table([max(x) for x in zip(*sets)])
    cache = _index_cache(num_blocks)
    seq_lens = torch.tensor(sets[0], dtype=torch.int32, device="cuda")
    rows = len(sets[0]) * query_len
    q = torch.zeros(rows, num_heads, D, device="cuda", dtype=torch.float8_e4m3fn)
    max_seq_len = 1 << 18
    out = torch.empty(num_heads, rows, max_seq_len // BLOCK, device="cuda")
    args = (q, cache, out, table, seq_lens, 1, 2, query_len, max_seq_len)
    minimax_m3_nvfp4_index_score_decode(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        minimax_m3_nvfp4_index_score_decode(*args)
    keys = _fp8_keys(cache).float()
    for lens in sets + sets[:1]:
        seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        q.copy_((torch.randn(q.shape, device="cuda") * 0.5).to(q.dtype))
        out.fill_(float("nan"))
        graph.replay()
        torch.accelerator.synchronize()
        _check_decode(out, q, keys, table, lens, query_len, 1, 2)


def _owned(cache, table, seq_lens, rank, query_len, width):
    """Rank `rank`'s share of a block-owned cache (page p at slot p // 4, copied
    so that any other page read differs), its score columns and its blocks per
    row."""
    num_reqs, nb = table.shape
    cols = torch.empty(num_reqs, width + cp.OWNED_PAD, dtype=torch.int32, device="cuda")
    owned = decode_host.minimax_m3_nvfp4_owned_blocks(
        table, seq_lens, rank, nb, query_len, cols,
        *torch.empty(2, num_reqs, dtype=torch.int32, device="cuda"),
    )  # fmt: skip
    mine = torch.zeros(num_reqs * query_len, width, dtype=torch.bool, device="cuda")
    mine[:, :nb] = (table % cp.WORLD == rank).repeat_interleave(query_len, 0)
    return cache[rank :: cp.WORLD].contiguous(), owned, mine


def _by_block(raw, owned, query_len, width):
    """Scores in an owned plan's columns back in block order; nothing may be
    past the columns."""
    cols, ncols, _ = owned
    req = torch.arange(raw.shape[1], device="cuda") // query_len
    c = torch.arange(raw.shape[2], device="cuda")
    assert raw[:, c >= ncols[req, None]].isnan().all()
    row, col = ((c < ncols[req, None]) & (cols[req] < width)).nonzero(as_tuple=True)
    out = torch.full((*raw.shape[:2], width), float("nan"), device="cuda")
    out[:, row, cols[req[row], col].long()] = raw[:, row, col]
    return out


def _check_cp_push(lens, page_step, init_blocks, local_blocks, grid, owned=False):
    """The context-parallel scorer on one GPU, the other ranks' index-q rows
    and flags pre-set locally: per rank, the single-head scorer's bits on its
    blocks, -inf past the length inside its last run, nothing elsewhere; the
    four ranks cover every block once. `owned`: a block-owned cache, scored
    into the plan's columns."""
    num_reqs = len(lens)
    table, num_blocks = _block_table(lens, share=True)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cache = _index_cache(num_blocks, page_step)
    query_len, heads = cp.QL, cp.HEADS
    rows = num_reqs * query_len
    q = (torch.randn(rows, heads, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    max_seq_len = max(lens)
    width = max(64, ((max_seq_len + BLOCK - 1) // BLOCK + 63) // 64 * 64)
    expected = torch.full((heads, rows, width), float("nan"), device="cuda")
    for h in range(heads):
        decode_host.minimax_m3_nvfp4_index_score_decode(
            q[:, h : h + 1], cache, expected[h : h + 1], table, seq_lens,
            init_blocks, local_blocks, query_len, max_seq_len,
        )  # fmt: skip
    blocks = torch.arange(width, device="cuda")
    nblk = ((seq_lens + BLOCK - 1) // BLOCK).repeat_interleave(query_len)[:, None]
    seen = torch.zeros(heads, rows, width, dtype=torch.int32, device="cuda")
    if owned:
        _spoil_unwritten(cache, table, seq_lens)
    for rank in range(cp.WORLD):
        counts = torch.zeros(cp.CNT_WORDS, dtype=torch.int32, device="cuda")
        flags = torch.zeros(cp.FLAG_BYTES // 4, dtype=torch.int32, device="cuda")
        flags[cp.SC_FLAGS : cp.SC_FLAGS + cp.WORLD] = 1 << 30
        flags[cp.SC_FLAGS + rank] = 0
        iq_buf = torch.full((heads, rows, D), 0x7F, dtype=torch.uint8, device="cuda")
        iq_buf = iq_buf.view(torch.float8_e4m3fn)
        for p in range(heads):
            if p != rank:
                iq_buf[p] = q[:, p]
                w = cp.SC_IQ + p * cp.SC_MAX_REQS
                flags[w : w + cp.SC_MAX_REQS] = 1 << 30
        rank_cache, own, mine = cache, None, (blocks // cp.CP_CH) % cp.WORLD == rank
        in_runs = mine & (blocks // cp.CP_CH * cp.CP_CH < nblk)
        if owned:
            rank_cache, own, mine = _owned(
                cache, table, seq_lens, rank, query_len, width
            )
            in_runs = mine & (blocks < nblk)
        ow = width + cp.OWNED_PAD if owned else width
        outs = []
        for _ in range(2):
            actual = torch.full((heads, rows, ow), float("nan"), device="cuda")
            dests = [actual[h].data_ptr() for h in range(heads)]
            decode_host.minimax_m3_nvfp4_index_score_push_cp(
                q[:, rank].contiguous(), rank_cache, dests, ow, rows * ow * 4,
                table, seq_lens, init_blocks, local_blocks, rank, counts,
                [flags.data_ptr()] * 4, [iq_buf.data_ptr()] * 4, rows, grid=grid,
                owned=None if own is None else own[::2],
            )  # fmt: skip
            outs.append(actual)
        torch.accelerator.synchronize()
        actual = outs[0]
        assert torch.equal(actual.view(torch.int32), outs[1].view(torch.int32))
        if owned:
            actual = _by_block(actual, own, query_len, width)
        inside = in_runs & (blocks < nblk)
        assert actual[:, ~in_runs].isnan().all(), rank
        assert (actual[:, in_runs & ~inside] == float("-inf")).all(), rank
        assert torch.equal(
            actual[:, inside].view(torch.int32), expected[:, inside].view(torch.int32)
        ), rank
        seen += inside.int()
    assert torch.equal(seen, (~expected.isnan()).int())


@pytest.mark.parametrize("num_reqs", [1, 5, 17, 45])
@pytest.mark.parametrize("page_step", [1, 2])
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(1, 2), (0, 1)])
@pytest.mark.parametrize("grid", [3, 768])
def test_index_decode_cp_push_matches_single_head(
    num_reqs, page_step, init_blocks, local_blocks, grid
):
    """Grid 3: many runs and requests per workgroup."""
    torch.manual_seed(num_reqs)
    _check_cp_push(_lens(num_reqs, 9000), page_step, init_blocks, local_blocks, grid)


@pytest.mark.parametrize("num_reqs", [1, 5, 17, 45])
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(1, 2), (0, 0)])
@pytest.mark.parametrize("grid", [3, 768])
def test_index_decode_cp_push_owned(num_reqs, init_blocks, local_blocks, grid):
    """A block-owned cache: every block scored once, by the rank that keeps its
    page, bit for bit."""
    torch.manual_seed(num_reqs)
    lens = _lens(num_reqs, 9000)
    _check_cp_push(lens, 2, init_blocks, local_blocks, grid, owned=True)


@pytest.mark.parametrize("grid", [3, 768])
def test_index_decode_cp_push_all_padding(grid):
    """Padding requests only (graph capture): nothing written."""
    _check_cp_push([0] * 5, 1, 1, 2, grid)


@pytest.mark.parametrize("num_reqs", [1, 5, 17, 45])
@pytest.mark.parametrize("grid", [3, 768])
def test_index_decode_cp_push_split_requests(num_reqs, grid):
    """DSpark 7 (8 rows a request) scored as two 4-row CP requests
    (`indexer_nvfp4._cp_requests`): the four ranks' blocks of every row's
    visible context match the single-head scorer bit for bit, and so do the
    top-k ids."""
    from vllm.models.minimax_m3.amd.indexer_msa import _score_width
    from vllm.models.minimax_m3.amd.indexer_nvfp4 import _cp_requests
    from vllm.models.minimax_m3.amd.ops.index_topk_decode.host import (
        minimax_m3_index_topk_decode_indices,
    )
    from vllm.models.minimax_m3.common.indexer import MiniMaxM3IndexerDecodeMetadata

    torch.manual_seed(num_reqs)
    query_len, heads, init_blocks, local_blocks = 8, cp.HEADS, 1, 2
    lens = [s and max(s, query_len) for s in _lens(num_reqs, 9000)]  # 0: padding
    lens[0] = 16 * cp.CP_CH * BLOCK + 2  # the first rows' last block opens a run
    table, num_blocks = _block_table(lens, share=True)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cache = _index_cache(num_blocks)
    rows = num_reqs * query_len
    q = (torch.randn(rows, heads, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    max_seq_len = max(lens)
    width = _score_width(max_seq_len, BLOCK)  # the top-k's slots
    expected = torch.full((heads, rows, width), float("nan"), device="cuda")
    for h in range(heads):
        decode_host.minimax_m3_nvfp4_index_score_decode(
            q[:, h : h + 1], cache, expected[h : h + 1], table, seq_lens,
            init_blocks, local_blocks, query_len, max_seq_len,
        )  # fmt: skip
    meta = MiniMaxM3IndexerDecodeMetadata(
        seq_lens, table, max_seq_len, query_len, query_len
    )
    cp_table, cp_lens = _cp_requests(meta)
    blocks = torch.arange(width, device="cuda")
    gathered = torch.full_like(expected, float("nan"))
    for rank in range(cp.WORLD):
        counts = torch.zeros(cp.CNT_WORDS, dtype=torch.int32, device="cuda")
        flags = torch.zeros(cp.FLAG_BYTES // 4, dtype=torch.int32, device="cuda")
        flags[cp.SC_FLAGS : cp.SC_FLAGS + cp.WORLD] = 1 << 30
        flags[cp.SC_FLAGS + rank] = 0
        iq_buf = torch.full((heads, rows, D), 0x7F, dtype=torch.uint8, device="cuda")
        iq_buf = iq_buf.view(torch.float8_e4m3fn)
        for p in range(heads):
            if p != rank:
                iq_buf[p] = q[:, p]
                w = cp.SC_IQ + p * cp.SC_MAX_REQS
                flags[w : w + cp.SC_MAX_REQS] = 1 << 30
        actual = torch.full_like(expected, float("nan"))
        dests = [actual[h].data_ptr() for h in range(heads)]
        decode_host.minimax_m3_nvfp4_index_score_push_cp(
            q[:, rank].contiguous(), cache, dests, width, rows * width * 4,
            cp_table, cp_lens, init_blocks, local_blocks,
            rank, counts, [flags.data_ptr()] * 4, [iq_buf.data_ptr()] * 4, rows,
            grid=grid,
        )  # fmt: skip
        mine = (blocks // cp.CP_CH) % cp.WORLD == rank
        gathered[:, :, mine] = actual[:, :, mine]
    torch.accelerator.synchronize()
    row = torch.arange(rows, device="cuda")
    visible = seq_lens.repeat_interleave(query_len) - query_len + 1 + row % query_len
    seen = blocks[None, :] < ((visible + BLOCK - 1) // BLOCK)[:, None]
    seen = seen[None].expand(heads, -1, -1)
    assert torch.equal(
        gathered[seen].view(torch.int32), expected[seen].view(torch.int32)
    )
    ids = [torch.empty(heads, rows, 16, dtype=torch.int32, device="cuda") for _ in "ab"]
    for score, out in zip((expected, gathered), ids):
        minimax_m3_index_topk_decode_indices(
            score, out, seq_lens, max_seq_len=max_seq_len, query_len=query_len
        )
    assert torch.equal(ids[0], ids[1])


@pytest.mark.parametrize("num_reqs", [1, 3, 12, 20, 45])
@pytest.mark.parametrize("page_step", [1, 2])
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(0, 0), (1, 2)])
@pytest.mark.parametrize("grid", [3, 512, 768])
@pytest.mark.parametrize("owned", [False, True])
def test_index_decode_cp_push_8row_requests(
    num_reqs, page_step, init_blocks, local_blocks, grid, owned
):
    """DSpark 7's 8-row requests scored directly (both 4-row column groups per
    page read, the host's 8-row build): per rank, the single-head scorer's bits
    on every block of its runs, -inf past the length inside its last run,
    nothing elsewhere; the four ranks cover every block once; top-k ids equal.
    `owned`: a block-owned cache, scored into the plan's columns, whose top-k
    walks them through its column map."""
    from vllm.models.minimax_m3.amd.indexer_msa import _score_width

    torch.manual_seed(1000 + num_reqs + grid)
    query_len, heads = 8, cp.HEADS
    lens = [s and max(s, query_len) for s in _lens(num_reqs, 40000)]  # 0: padding
    if num_reqs > 1:
        lens[0] = 16 * cp.CP_CH * BLOCK + 2  # the first rows' last block opens a run
    table, num_blocks = _block_table(lens, share=True)
    seq_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    cache = _index_cache(num_blocks, page_step)
    rows = num_reqs * query_len
    q = (torch.randn(rows, heads, D, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    max_seq_len = max(max(lens), 1)
    width = _score_width(max_seq_len, BLOCK)
    expected = torch.full((heads, rows, width), float("nan"), device="cuda")
    for h in range(heads):
        decode_host.minimax_m3_nvfp4_index_score_decode(
            q[:, h : h + 1], cache, expected[h : h + 1], table, seq_lens,
            init_blocks, local_blocks, query_len, max_seq_len,
        )  # fmt: skip
    ch = decode_host.CP8_CH
    blocks = torch.arange(width, device="cuda")
    nblk = ((seq_lens + BLOCK - 1) // BLOCK).repeat_interleave(query_len)[:, None]
    seen = torch.zeros(heads, rows, width, dtype=torch.int32, device="cuda")
    gathered = torch.full_like(expected, float("nan"))
    raw = torch.full((heads, rows, width + cp.OWNED_PAD), float("nan"), device="cuda")
    if owned:
        _spoil_unwritten(cache, table, seq_lens)
    for rank in range(cp.WORLD):
        counts = torch.zeros(cp.CNT_WORDS, dtype=torch.int32, device="cuda")
        flags = torch.zeros(cp.FLAG_BYTES // 4, dtype=torch.int32, device="cuda")
        flags[cp.SC_FLAGS : cp.SC_FLAGS + cp.WORLD] = 1 << 30
        flags[cp.SC_FLAGS + rank] = 0
        iq_buf = torch.full((heads, rows, D), 0x7F, dtype=torch.uint8, device="cuda")
        iq_buf = iq_buf.view(torch.float8_e4m3fn)
        for p in range(heads):
            if p != rank:
                iq_buf[p] = q[:, p]
                w = cp.SC_IQ + p * cp.SC_MAX_REQS
                flags[w : w + cp.SC_MAX_REQS] = 1 << 30
        rank_cache, own, mine = cache, None, (blocks // ch) % cp.WORLD == rank
        in_runs = mine & (blocks // ch * ch < nblk)
        if owned:
            rank_cache, own, mine = _owned(
                cache, table, seq_lens, rank, query_len, width
            )
            in_runs = mine & (blocks < nblk)
        ow = raw.shape[2] if owned else width
        outs = []
        for _ in range(2):
            actual = torch.full((heads, rows, ow), float("nan"), device="cuda")
            dests = [actual[h].data_ptr() for h in range(heads)]
            decode_host.minimax_m3_nvfp4_index_score_push_cp(
                q[:, rank].contiguous(), rank_cache, dests, ow, rows * ow * 4,
                table, seq_lens, init_blocks, local_blocks, rank, counts,
                [flags.data_ptr()] * 4, [iq_buf.data_ptr()] * 4, rows, grid=grid,
                query_len=query_len, owned=None if own is None else own[::2],
            )  # fmt: skip
            outs.append(actual)
        torch.accelerator.synchronize()
        actual = outs[0]
        assert torch.equal(actual.view(torch.int32), outs[1].view(torch.int32))
        if owned:
            raw = torch.where(actual.isnan(), raw, actual)
            actual = _by_block(actual, own, query_len, width)
        inside = in_runs & (blocks < nblk)
        assert actual[:, ~in_runs].isnan().all(), rank
        assert (actual[:, in_runs & ~inside] == float("-inf")).all(), rank
        assert torch.equal(
            actual[:, inside].view(torch.int32), expected[:, inside].view(torch.int32)
        ), rank
        seen += inside.int()
        mine = mine.expand(rows, -1)
        gathered[:, mine] = actual[:, mine]
    assert torch.equal(seen, (~expected.isnan()).int())
    ids = [torch.empty(heads, rows, 16, dtype=torch.int32, device="cuda") for _ in "ab"]
    got, mapped = (gathered, None) if own is None else (raw, own[:2])
    for score, out, m in zip((expected, got), ids, (None, mapped)):
        minimax_m3_index_topk_decode_indices(
            score, out, seq_lens, max_seq_len=max_seq_len, query_len=query_len,
            mapped=m,
        )  # fmt: skip
    assert torch.equal(ids[0], ids[1])


def _prefill_case(q_lens, seq_lens_list, num_heads, page_step=1):
    torch.manual_seed(0)
    table, num_blocks = _block_table(seq_lens_list)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="cuda")
    cu = torch.zeros(len(q_lens) + 1, dtype=torch.int32, device="cuda")
    cu[1:] = torch.tensor(q_lens, dtype=torch.int32, device="cuda").cumsum(0)
    cache = _index_cache(num_blocks, page_step)
    q = torch.randn(sum(q_lens), num_heads, D, device="cuda") * 0.5
    return table, seq_lens, cu, cache, q.to(torch.float8_e4m3fn)


def _causal_blocks(q_len, s, num_heads):
    """[H, q_len, nb] blocks each row of a chunk ending its sequence sees."""
    nb = (s + BLOCK - 1) // BLOCK
    row_pos = s - q_len + torch.arange(q_len, device="cuda")
    seen = torch.arange(nb, device="cuda")[None, :] <= (row_pos // BLOCK)[:, None]
    return row_pos, seen[None].expand(num_heads, -1, -1)


@pytest.mark.parametrize("num_heads", [1, 2, 4])
@pytest.mark.parametrize(
    ("q_lens", "seq_lens_list"),
    [
        ([129, 300, 5], [129, 2500, 2049]),  # 128-row tiles, ragged
        ([1000, 700], [4300, 700]),  # 256-row tiles, unaligned prefix
    ],
)
@pytest.mark.parametrize("page_step", [1, 2])
def test_index_prefill_matches_aiter_fp8(num_heads, q_lens, seq_lens_list, page_step):
    """Every block a row can see against AITER's FP8 prefill scorer."""
    from aiter.ops.msa_attention import pa_sparse_block_score_prefill

    table, seq_lens, cu, cache, q = _prefill_case(
        q_lens, seq_lens_list, num_heads, page_step
    )
    msl = max(seq_lens_list)
    args = (table, cu, seq_lens, 1, 2, max(q_lens), msl)
    width = (msl + BLOCK - 1) // BLOCK
    actual = torch.full((num_heads, sum(q_lens), width), float("nan"), device="cuda")
    minimax_m3_nvfp4_index_score_prefill(q, cache, actual, *args)
    expected = torch.full_like(actual, float("nan"))
    pages = _fp8_keys(cache)
    for h in range(num_heads):
        pa_sparse_block_score_prefill(
            q[:, h : h + 1].contiguous(), pages, expected[h : h + 1], *args
        )
    torch.accelerator.synchronize()
    q_start = 0
    for q_len, s in zip(q_lens, seq_lens_list):
        _, seen = _causal_blocks(q_len, s, num_heads)
        rows = slice(q_start, q_start + q_len)
        got = actual[:, rows, : seen.shape[2]][seen]
        want = expected[:, rows, : seen.shape[2]][seen]
        finite = want < 1e28
        assert torch.equal(got[~finite], want[~finite])
        torch.testing.assert_close(got[finite], want[finite], rtol=1e-5, atol=1e-4)
        q_start += q_len


@pytest.mark.parametrize(
    ("q_lens", "seq_lens_list"),
    [
        ([4096], [4096]),  # fresh prompt: every tile diagonal
        ([2000, 513, 3000], [9000, 513, 20000]),  # ragged, unaligned prefixes
        ([700, 1500], [30000, 1500]),  # long cached prefix + fresh
    ],
)
@pytest.mark.parametrize(("init_blocks", "local_blocks"), [(0, 0), (2, 2)])
@pytest.mark.parametrize("num_heads", [1, 2, 4])
def test_index_prefill_matches_reference(
    q_lens, seq_lens_list, init_blocks, local_blocks, num_heads, monkeypatch
):
    """Every kernel the host can pick (`kernel_shared.py` with 128- and
    256-row tiles, `kernel.py`) bit for bit alike, and against an fp32
    reference."""
    table, seq_lens, cu, cache, q = _prefill_case(
        q_lens, seq_lens_list, num_heads, page_step=2 if num_heads == 2 else 1
    )
    _spoil_unwritten(cache, table, seq_lens)
    width = (max(seq_lens_list) + BLOCK - 1) // BLOCK + 3
    args = (
        table,
        cu,
        seq_lens,
        init_blocks,
        local_blocks,
        max(q_lens),
        max(seq_lens_list),
    )

    def run(shared, mq):
        monkeypatch.setattr(prefill_host, "PIN_SHARED", shared)
        monkeypatch.setattr(prefill_host, "PIN_MQ", mq)
        out = torch.full((num_heads, sum(q_lens), width), float("nan"), device="cuda")
        minimax_m3_nvfp4_index_score_prefill(q, cache, out, *args)
        return out

    variants = [(True, 1), (True, 2), (False, None)]
    outs = [run(*v) for v in variants]
    keys = _fp8_keys(cache).float()
    torch.accelerator.synchronize()
    q_start = 0
    for req, (q_len, s) in enumerate(zip(q_lens, seq_lens_list)):
        row_pos, seen = _causal_blocks(q_len, s, num_heads)
        nb = seen.shape[2]
        rows = slice(q_start, q_start + q_len)
        for v, out in zip(variants[1:], outs[1:]):
            got, ref = out[:, rows, :nb][seen], outs[0][:, rows, :nb][seen]
            assert torch.equal(got, ref), (v, q_len, s)
        page_keys = keys[table[req, :nb].long()].reshape(-1, D)
        for r0 in range(0, q_len, 512):  # [H, rows, tokens] dots in slices
            r1 = min(q_len, r0 + 512)
            want = _ref_block_scores(
                q[q_start + r0 : q_start + r1], page_keys, row_pos[r0:r1] + 1,
                init_blocks, local_blocks,
            )  # fmt: skip
            got = outs[0][:, q_start + r0 : q_start + r1, :nb]
            sl = seen[:, r0:r1]
            _assert_scores(got[sl], want[sl], (q_len, s))
        q_start += q_len


@pytest.mark.parametrize(
    ("num_decodes", "query_len", "scores_with_cp"),
    [
        (indexer_nvfp4.CP_MIN_REQS - 1, 8, False),  # DSpark 7 below the gate
        (indexer_nvfp4.CP_MIN_REQS, 8, True),
        (1, 4, True),  # DSpark 3 keeps CP at any batch size
    ],
)
def test_decode_cp_gate(monkeypatch, num_decodes, query_len, scores_with_cp):
    """DSpark 7 steps with fewer than `CP_MIN_REQS` requests score locally."""
    from types import SimpleNamespace

    from vllm.models.minimax_m3.amd.ops.index_cp import host as index_cp

    cp = SimpleNamespace(max_rows=1024)
    monkeypatch.setattr(index_cp, "get", lambda: cp)
    impl = object.__new__(indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl)
    impl.num_index_heads = 1
    expected = cp if scores_with_cp else None
    assert impl._decode_cp(num_decodes, query_len) is expected


@pytest.mark.parametrize(
    ("connector", "kv_role", "read_mode", "fills"),
    [
        ("MoRIIOConnector", "kv_consumer", False, True),
        ("MoRIIOConnector", "kv_consumer", True, False),
        ("MoRIIOConnector", "kv_both", False, False),
        ("NixlConnector", "kv_consumer", False, False),
    ],
)
def test_block_owned_cache_connectors(connector, kv_role, read_mode, fills):
    """Only a MoRIIO WRITE consumer receives index pages at their owners' slots."""
    config = KVTransferConfig(
        kv_connector=connector,
        kv_role=kv_role,
        kv_connector_extra_config={"read_mode": read_mode},
    )
    assert indexer_nvfp4._fills_owned_pages(config) is fills


@pytest.mark.parametrize(
    ("query_lens", "num_decodes", "max_context"),
    [
        ([4] * 5, 5, 9000),
        ([4, 4, 4, 1, 7, 13], 3, 9000),
        ([1, 1, 1, 300, 40], 3, 2000),
        ([4, 4, 40, 9000], 2, 9000),
    ],
)
def test_owned_index_step(monkeypatch, dist_init, query_lens, num_decodes, max_context):
    """A block-owned step, uniform decode or decode requests cut into pieces
    next to prefill requests, planned and scored without host syncs: decode
    rows in calls of `max_rows` rows, the last one partial, and prefill rows
    over their pages gathered from the four ranks' caches, one gather or more
    by the planner's cap, into a top-k buffer longer than the step. Each call's
    scores come from the single-head scorer in place of the four ranks, moved
    to the plan's columns, and every token's top-k is that of the token scored
    alone. Each block a prefill table names is its own page in the gather."""
    from types import SimpleNamespace

    import vllm.models.minimax_m3.amd.indexer_owned as indexer_owned
    import vllm.utils.gpu_sync_debug as gsd
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
    from vllm.models.minimax_m3.amd.indexer_owned import OwnedIndexPlanner
    from vllm.models.minimax_m3.amd.ops.index_cp import host as index_cp
    from vllm.v1.kv_cache_interface import BlockOwnedMLASpec

    torch.manual_seed(0)
    ql, dev = 4, torch.device("cuda")
    contexts = _lens(len(query_lens), max_context)
    seq_lens = [c + n for c, n in zip(contexts, query_lens)]
    max_len, tokens = max(seq_lens), sum(query_lens)
    nd = sum(query_lens[:num_decodes])
    cm = create_common_attn_metadata(
        BatchSpec(seq_lens, query_lens), BLOCK, dev, max_block_idx=400
    )
    cache = _index_cache(400)
    q = (torch.randn(tokens, D, device=dev) * 0.5).to(torch.float8_e4m3fn)
    kv = [s - n + i + 1 for s, n in zip(seq_lens, query_lens) for i in range(n)]
    kv = torch.tensor(kv, dtype=torch.int32, device=dev)
    gathered = []

    def owned_pages(_, slots):
        gathered.append(torch.cat([cache[r::4][s] for r, s in enumerate(slots)]))
        return gathered[-1]

    monkeypatch.setattr(indexer_owned, "owned_pages", owned_pages)

    def score(iq, kv, bt, sl, init, local, width, query_len, owned=None):
        bw = indexer_nvfp4._score_width(max_len, BLOCK)
        out = torch.full((1, iq.shape[0], bw), float("nan"), device=dev)
        minimax_m3_nvfp4_index_score_decode(
            iq[:, None], kv, out, bt, sl, init, local, query_len, max_len
        )
        if owned is None:
            return out
        cols = owned[0][:, :width].repeat_interleave(query_len, 0)
        moved = out.gather(2, cols.clamp(0, bw - 1)[None])
        return torch.where((cols >= 0) & (cols < bw), moved, float("nan"))

    monkeypatch.setattr(
        index_cp, "get", lambda: SimpleNamespace(max_rows=2 * ql, score_push=score)
    )
    planner = OwnedIndexPlanner(
        BlockOwnedMLASpec(
            block_size=BLOCK,
            num_kv_heads=1,
            head_size=D,
            dtype=torch.uint8,
            owned_block_world=4,
        ),
        SimpleNamespace(
            speculative_config=SimpleNamespace(num_speculative_tokens=ql - 1),
            scheduler_config=SimpleNamespace(
                max_num_seqs=8, max_num_batched_tokens=max(64, tokens)
            ),
            model_config=SimpleNamespace(max_model_len=16384),
        ),
        dev,
    )
    impl = object.__new__(indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl)
    impl.index_cache = SimpleNamespace(kv_cache=cache)
    impl.init_blocks, impl.local_blocks, impl.block_size = 1, 2, BLOCK
    impl.num_index_heads = 1
    buf = torch.full((1, tokens + 9, 16), -7, dtype=torch.int32, device=dev)

    prefill = SimpleNamespace(
        cu_seqlens_q=cm.query_start_loc[num_decodes:] - nd,
        seq_lens=cm.seq_lens[num_decodes:], max_query_len=max(query_lens),
        max_seq_len=max_len,
    )  # fmt: skip

    def step():
        plan = planner.build(
            cm, uniform_decode=nd == tokens == ql * len(query_lens),
            num_decodes=num_decodes,
        )  # fmt: skip
        md = SimpleNamespace(
            owned=plan, num_actual_tokens=tokens, num_decode_tokens=nd,
            num_decodes=num_decodes, num_prefills=len(seq_lens) - num_decodes,
            max_seq_len=max_len, prefill=prefill,
            prefill_num_valid_pages=((kv + BLOCK - 1) // BLOCK)[nd:],
        )  # fmt: skip
        impl._forward_owned(md, q[:, None], buf)
        return plan

    monkeypatch.setattr(gsd, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gsd, "_sync_check_enabled", True)
    monkeypatch.setattr(torch.Tensor, "to", gsd._checked_to)
    monkeypatch.setattr(torch.Tensor, "copy_", gsd._checked_copy_)
    plan = gsd.with_gpu_sync_check(step)()

    req = torch.repeat_interleave(torch.tensor(query_lens, device=dev))
    want = torch.empty(1, tokens, 16, dtype=torch.int32, device=dev)
    width = indexer_nvfp4._score_width(max_len, BLOCK)
    minimax_m3_index_topk_decode_indices(
        score(q, cache, cm.block_table_tensor[req], kv, 1, 2, width, 1), want, kv,
        max_seq_len=max_len, query_len=1,
    )  # fmt: skip
    assert torch.equal(buf[:, :tokens], want)
    assert (buf[:, tokens:] == -7).all()
    assert len(gathered) == len(plan.prefill_groups)
    for g, (a, b, _, _) in enumerate(plan.prefill_groups):
        r, table = slice(num_decodes + a, num_decodes + b), plan.prefill_table[g]
        valid = torch.arange(table.shape[1], device=dev) * BLOCK < cm.seq_lens[r, None]
        named = cache[cm.block_table_tensor[r, : table.shape[1]]]
        assert torch.equal(gathered[g][table[: b - a].long()][valid], named[valid])


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "heads,reqs,query_len,max_seq_len",
    [
        (1, 16, 1, 1 << 20),
        (1, 17, 1, 1 << 20),
        (2, 2, 4, 1 << 20),
        (2, 3, 4, 1 << 20),
        (1, 2, 8, 1 << 20),
        (1, 3, 8, 1 << 20),
        (1, 2, 8, 0),
        (1, 5, 4, 65536),
    ],
)
def test_parallel_decode_matches_flydsl(
    monkeypatch, kind, heads, reqs, query_len, max_seq_len
):
    """Both merge paths preserve FlyDSL ordering, causal masks and output guards."""
    from vllm.models.minimax_m3.amd.ops.index_topk_decode.parallel_kernel import (
        parallel_decode_topk,
    )

    rows = reqs * query_len
    lengths = [1024 * BLOCK + query_len // 2, max_seq_len, 0, 1, 128, 65536]
    seq = torch.tensor((lengths * reqs)[:reqs], dtype=torch.int32)
    tok = torch.arange(rows) % query_len
    live = (seq.repeat_interleave(query_len) - query_len + tok + 1).clamp(min=0)
    gen = torch.Generator().manual_seed(4671)
    scores = _scores(
        kind, heads, rows, _width(max_seq_len), (live + BLOCK - 1) // BLOCK, gen
    )
    storage = torch.empty(heads, rows + 7, scores.shape[-1], device="cuda")
    score = storage[:, 3 : 3 + rows]
    score.copy_(scores)
    seq = seq.cuda()
    results = []
    for enabled in ("0", "1"):
        monkeypatch.setenv("VLLM_ROCM_PARALLEL_INDEX_TOPK", enabled)
        output, compared = _topk_out(heads, rows, pad=True)
        minimax_m3_index_topk_decode_indices(
            score, output, seq, max_seq_len=max_seq_len, query_len=query_len
        )
        results.append(compared)
    torch.testing.assert_close(results[1], results[0], rtol=0, atol=0)
    output, compared = _topk_out(heads, rows, pad=True)
    cols = 64 if max_seq_len == 0 else _width(max_seq_len)
    parallel_decode_topk(score, output, seq, query_len, cols)
    torch.testing.assert_close(compared, results[0], rtol=0, atol=0)


@pytest.mark.parametrize("query_len", [1, 4, 8])
@pytest.mark.parametrize("fused", [True, False])
def test_parallel_decode_graph_replay_resets_counters(monkeypatch, query_len, fused):
    """Two streams change the same rows between direct selection and merge."""
    from vllm.models.minimax_m3.amd.ops.index_topk_decode.parallel_kernel import (
        _buffers,
        parallel_decode_topk,
    )

    reqs = 2 if fused else 16 // query_len + 1
    rows, cols = reqs * query_len, 8192
    gen = torch.Generator().manual_seed(65032)
    score = _scores("nan", 1, rows, cols, torch.full((rows,), cols), gen).cuda()
    # The first length crosses the adaptive boundary within one verify request.
    # Subsequent replays cross it in both directions and change active CTA count.
    cases = [
        [1024 * BLOCK + query_len // 2, cols * BLOCK],
        [0, 1],
        [cols * BLOCK, 512 * BLOCK],
        [128 * BLOCK, 2049 * BLOCK],
    ]
    lengths = [
        torch.tensor((case * reqs)[:reqs], dtype=torch.int32, device="cuda")
        for case in cases
    ]
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    graphs, inputs, outputs, counters = [], [], [], []
    monkeypatch.setenv("VLLM_ROCM_PARALLEL_INDEX_TOPK", "0")
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            seq = lengths[0].clone()
            output, compared = _topk_out(1, rows, pad=True)
            parallel_decode_topk(score, output, seq, query_len, cols)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            parallel_decode_topk(score, output, seq, query_len, cols)
        graphs.append(graph)
        inputs.append(seq)
        outputs.append(compared)
        counters.append(
            _buffers(1, rows, cols, score.device.index, stream.cuda_stream)[1]
        )
    assert counters[0].data_ptr() != counters[1].data_ptr()
    snapshots = []
    for step in range(12):
        for i, stream in enumerate(streams):
            case = (step + i) % len(lengths)
            with torch.cuda.stream(stream):
                inputs[i].copy_(lengths[case])
                graphs[i].replay()
                snapshots.append((case, outputs[i].clone(), counters[i].clone()))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    references = []
    for seq in lengths:
        output, compared = _topk_out(1, rows, pad=True)
        minimax_m3_index_topk_decode_indices(
            score, output, seq, max_seq_len=cols * BLOCK, query_len=query_len
        )
        references.append(compared)
    for case, output, counter in snapshots:
        torch.testing.assert_close(output, references[case], rtol=0, atol=0)
        assert torch.count_nonzero(counter).item() == 0
