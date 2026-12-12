# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Double-forward decode attention on gfx950 (MI350X / MI355X): up to 32 rows per
request attend to their request's paged prefix and, under a mask, to each
other through this step's K/V (read from the given rows, not the cache).

- Verify forward: the scheduled rows, causal.
- Draft forward: the newest token (causal: itself only) and the canvas rows
  after it (all rows).

The prefix is cut into fixed 512-token chunks, which persistent programs take
from a device-side (request, chunk) list, so the serial chain does not grow
with context length; a second kernel merges the chunks and adds the in-step
attention. Grid and buffers are fixed for a batch size (CUDA-graph safe).
"""

import torch

from vllm.triton_utils import tl, triton

PAGE_SIZE = 16
CHUNK_PAGES = 32  # 512 tokens per chunk ...
MAX_SPLITS = 32  # ... or more, so that a request has at most MAX_SPLITS chunks
PAGES_PER_TILE = 4
PROGRAMS = 512
MAX_ROWS = 32
HEAD_DIM = 128
GROUP = 4  # query heads per KV head
# Merge: chunk partials GROUP_CHUNKS at a time, head_dim in DSPLIT slices. From
# MERGE_REQS requests the grid fills the GPU with fewer, longer programs: 2 at a
# time in 2 slices
GROUP_CHUNKS = 4
DSPLIT = 4
MERGE_REQS = 32


@triton.jit
def _tile(
    q,
    m_i,
    l_i,
    acc,
    pages,
    base,
    page_end,
    prefix_len,
    key_cache,
    value_cache,
    offs_t,
    offs_d,
    kv_head,
    stride_page,
    stride_token,
    stride_head,
    scale,
    PAGE: tl.constexpr,
):
    page_idx = base + offs_t // PAGE
    in_page = offs_t % PAGE
    page_ok = page_idx < page_end
    page = tl.load(pages + page_idx, mask=page_ok, other=0).to(tl.int64)
    ok = page_ok & (page_idx * PAGE + in_page < prefix_len)
    offset = (
        page[:, None] * stride_page
        + in_page[:, None] * stride_token
        + kv_head * stride_head
        + offs_d[None, :]
    )
    k = tl.load(key_cache + offset, mask=ok[:, None], other=0.0)
    v = tl.load(value_cache + offset, mask=ok[:, None], other=0.0)
    qk = tl.dot(q, tl.trans(k)) * scale
    qk = tl.where(ok[None, :], qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(qk - m_new[:, None])
    l_i = alpha * l_i + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
    return m_new, l_i, acc


@triton.jit
def _chunk_partials(
    query,
    part_acc,
    part_m,
    part_l,
    key_cache,
    value_cache,
    page_table,
    query_start,
    prefix_lens,
    num_reqs,
    stride_q_t,
    stride_q_h,
    stride_pa_s,
    stride_pa_t,
    stride_pm_s,
    stride_pm_t,
    stride_page,
    stride_token,
    stride_head,
    stride_pt,
    scale,
    REQS: tl.constexpr,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    PAGE: tl.constexpr,
    CHUNK: tl.constexpr,
    PAGES: tl.constexpr,
    PROGRAMS: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    kv_head = tl.program_id(1)
    reqs = tl.arange(0, REQS)
    live = reqs < num_reqs
    lens = tl.maximum(tl.load(prefix_lens + reqs, mask=live, other=0), 0)
    pages = (lens + PAGE - 1) // PAGE
    sizes = tl.maximum(CHUNK, (pages + MAX_SPLITS - 1) // MAX_SPLITS)
    chunks = tl.where(live, (pages + sizes - 1) // sizes, 0)
    ends = tl.cumsum(chunks, axis=0)
    starts = ends - chunks
    total = tl.sum(chunks, axis=0)

    offs_d = tl.arange(0, D)
    offs_m = tl.arange(0, G * ROWS)
    head = kv_head * G + offs_m // ROWS
    row = offs_m % ROWS
    offs_t = tl.arange(0, PAGE * PAGES)
    for task in range(pid, total, PROGRAMS):
        match = live & (task >= starts) & (task < ends)
        r = tl.sum(tl.where(match, reqs, 0), axis=0)
        chunk = task - tl.sum(tl.where(match, starts, 0), axis=0)
        prefix_len = tl.sum(tl.where(match, lens, 0), axis=0)
        num_pages = tl.sum(tl.where(match, pages, 0), axis=0)
        size = tl.sum(tl.where(match, sizes, 0), axis=0)
        first = tl.load(query_start + r)
        row_ok = row < tl.load(query_start + r + 1) - first
        token = first + row
        q = tl.load(
            query + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d,
            mask=row_ok[:, None],
            other=0.0,
        )
        m_i = tl.full((G * ROWS,), -1e30, dtype=tl.float32)
        l_i = tl.zeros((G * ROWS,), dtype=tl.float32)
        acc = tl.zeros((G * ROWS, D), dtype=tl.float32)
        page_start = chunk * size
        page_end = tl.minimum(page_start + size, num_pages)
        for base in range(page_start, page_end, PAGES):
            m_i, l_i, acc = _tile(
                q,
                m_i,
                l_i,
                acc,
                page_table + r * stride_pt,
                base,
                page_end,
                prefix_len,
                key_cache,
                value_cache,
                offs_t,
                offs_d,
                kv_head,
                stride_page,
                stride_token,
                stride_head,
                scale,
                PAGE,
            )
        stat = chunk * stride_pm_s + token * stride_pm_t + head
        tl.store(
            part_acc
            + chunk * stride_pa_s
            + token[:, None] * stride_pa_t
            + head[:, None] * D
            + offs_d,
            acc,
            mask=row_ok[:, None],
        )
        tl.store(part_m + stat, m_i, mask=row_ok)
        tl.store(part_l + stat, l_i, mask=row_ok)


@triton.jit
def _merge(
    query,
    key,
    value,
    part_acc,
    part_m,
    part_l,
    output,
    query_start,
    prefix_lens,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_o_t,
    stride_o_h,
    stride_pa_s,
    stride_pa_t,
    stride_pm_s,
    stride_pm_t,
    scale,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    PAGE: tl.constexpr,
    CHUNK: tl.constexpr,
    MAX_SPLITS: tl.constexpr,
    MAX_CHUNKS: tl.constexpr,
    GROUP_CHUNKS: tl.constexpr,
    DSPLIT: tl.constexpr,
    SEED_ROOT: tl.constexpr,
):
    """One (query head, head_dim slice, request): merges the chunk partials,
    then attends the step's own rows over the full head_dim."""
    head = tl.program_id(0) // DSPLIT
    DS: tl.constexpr = D // DSPLIT
    r = tl.program_id(1)
    first = tl.load(query_start + r)
    num_rows = tl.load(query_start + r + 1) - first
    if num_rows == 0:
        return
    kv_head = head * KV_HEADS // HEADS
    rows = tl.arange(0, ROWS)
    row_ok = rows < num_rows
    token = first + rows
    offs_d = (tl.program_id(0) % DSPLIT) * DS + tl.arange(0, DS)
    offs_f = tl.arange(0, D)
    pages = (tl.maximum(tl.load(prefix_lens + r), 0) + PAGE - 1) // PAGE
    size = tl.maximum(CHUNK, (pages + MAX_SPLITS - 1) // MAX_SPLITS)
    num_chunks = (pages + size - 1) // size

    chunks = tl.arange(0, MAX_CHUNKS)
    stat = chunks[:, None] * stride_pm_s + token[None, :] * stride_pm_t + head
    have = (chunks[:, None] < num_chunks) & row_ok[None, :]
    chunk_m = tl.load(part_m + stat, mask=have, other=-1e30)
    m_i = tl.max(chunk_m, axis=0)
    chunk_l = tl.load(part_l + stat, mask=have, other=0.0)
    l_i = tl.sum(tl.where(have, tl.exp(chunk_m - m_i[None, :]), 0.0) * chunk_l, 0)
    acc = tl.zeros((ROWS, DS), dtype=tl.float32)
    group = tl.arange(0, GROUP_CHUNKS)
    for g in tl.range(0, num_chunks, GROUP_CHUNKS, num_stages=2):
        c = g + group
        ok = (c[:, None] < num_chunks) & row_ok[None, :]
        cm = tl.load(
            part_m + c[:, None] * stride_pm_s + token[None, :] * stride_pm_t + head,
            mask=ok,
            other=-1e30,
        )
        w = tl.where(ok, tl.exp(cm - m_i[None, :]), 0.0)
        pa = tl.load(
            part_acc
            + c[:, None, None] * stride_pa_s
            + token[None, :, None] * stride_pa_t
            + head * D
            + offs_d[None, None, :],
            mask=ok[:, :, None],
            other=0.0,
        )
        acc += tl.sum(w[:, :, None] * pa, axis=0)

    q = tl.load(
        query + token[:, None] * stride_q_t + head * stride_q_h + offs_f[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        key + token[:, None] * stride_k_t + kv_head * stride_k_h + offs_f[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        value + token[:, None] * stride_v_t + kv_head * stride_v_h + offs_d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    ).to(tl.float32)
    if SEED_ROOT:
        mask = (rows[:, None] != 0) | (rows[None, :] == 0)
    else:
        mask = rows[None, :] <= rows[:, None]
    mask = mask & row_ok[None, :]
    qk = tl.dot(q, tl.trans(k)) * scale
    qk = tl.where(mask, qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    alpha = tl.exp(m_i - m_new)
    p = tl.exp(qk - m_new[:, None])
    l_i = alpha * l_i + tl.sum(p, axis=1)
    acc = (acc * alpha[:, None] + tl.dot(p, v)) / l_i[:, None]
    tl.store(
        output + token[:, None] * stride_o_t + head * stride_o_h + offs_d[None, :],
        acc.to(output.dtype.element_ty),
        mask=row_ok[:, None],
    )


def supports(max_rows: int, query: torch.Tensor, key_cache: torch.Tensor) -> bool:
    """Up to MAX_ROWS rows per request, 128-dim heads in groups of GROUP per KV
    head, and a BF16 `[blocks, block, kv_heads, 128]` cache whose blocks split
    into 16-token pages at a common page stride."""
    if key_cache.dim() != 4 or query.dim() != 3:
        return False
    _, block_size, kv_heads, head_dim = key_cache.shape
    return (
        0 < max_rows <= MAX_ROWS
        and query.dtype == key_cache.dtype == torch.bfloat16
        and query.shape[2] == head_dim == HEAD_DIM
        and query.shape[1] == kv_heads * GROUP
        and query.stride(2) == key_cache.stride(3) == 1
        and block_size % PAGE_SIZE == 0
        and key_cache.stride(0) % (PAGE_SIZE * key_cache.stride(1)) == 0
    )


def page_table(block_table: torch.Tensor, key_cache: torch.Tensor) -> torch.Tensor:
    """The 16-token page of each request's cache positions: page s of block b
    starts page_factor * b + s pages into the cache."""
    pages_per_block = key_cache.shape[1] // PAGE_SIZE
    page_factor = key_cache.stride(0) // (PAGE_SIZE * key_cache.stride(1))
    offsets = torch.arange(
        pages_per_block, device=block_table.device, dtype=block_table.dtype
    )
    pages = block_table[:, :, None] * page_factor + offsets
    return pages.flatten(1).to(torch.int32)


def tf_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    pages: torch.Tensor,
    query_start_loc: torch.Tensor,
    prefix_lens: torch.Tensor,
    scale: float,
    output: torch.Tensor,
    max_rows: int,
    seed_root: bool,
) -> None:
    """`output` [T, heads, 128] for `query` [T, heads, 128] and this step's
    `key` / `value` [T, kv_heads, 128]. Request r owns rows
    `query_start_loc[r]:query_start_loc[r + 1]` (at most `max_rows`) and
    attends to the first `prefix_lens[r]` tokens of its cache through
    `pages` (`page_table`), then to its own rows: causally, or with
    `seed_root` its first row to itself only and the others to all rows."""
    num_tokens, heads, head_dim = query.shape
    num_reqs = prefix_lens.shape[0]
    kv_heads = key_cache.shape[2]
    rows = max(16, triton.next_power_of_2(max_rows))
    max_chunks = min(triton.cdiv(pages.shape[1], CHUNK_PAGES), MAX_SPLITS)
    part_acc = query.new_empty(
        (max_chunks, num_tokens, heads, head_dim), dtype=torch.float32
    )
    part_m = query.new_empty((max_chunks, num_tokens, heads), dtype=torch.float32)
    part_l = torch.empty_like(part_m)
    page_stride = PAGE_SIZE * key_cache.stride(1)
    _chunk_partials[(PROGRAMS, kv_heads)](
        query,
        part_acc,
        part_m,
        part_l,
        key_cache,
        value_cache,
        pages,
        query_start_loc,
        prefix_lens,
        num_reqs,
        query.stride(0),
        query.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_m.stride(0),
        part_m.stride(1),
        page_stride,
        key_cache.stride(1),
        key_cache.stride(2),
        pages.stride(0),
        scale,
        REQS=max(16, triton.next_power_of_2(num_reqs)),
        ROWS=4 if max_rows == 1 else rows,
        D=head_dim,
        G=heads // kv_heads,
        PAGE=PAGE_SIZE,
        CHUNK=CHUNK_PAGES,
        PAGES=PAGES_PER_TILE,
        PROGRAMS=PROGRAMS,
        MAX_SPLITS=MAX_SPLITS,
        num_warps=2 if rows == 16 else 4,
        num_stages=3,
    )
    dsplit, group = (DSPLIT, GROUP_CHUNKS) if num_reqs < MERGE_REQS else (2, 2)
    _merge[(heads * dsplit, num_reqs)](
        query,
        key,
        value,
        part_acc,
        part_m,
        part_l,
        output,
        query_start_loc,
        prefix_lens,
        query.stride(0),
        query.stride(1),
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        output.stride(0),
        output.stride(1),
        part_acc.stride(0),
        part_acc.stride(1),
        part_m.stride(0),
        part_m.stride(1),
        scale,
        ROWS=rows,
        HEADS=heads,
        KV_HEADS=kv_heads,
        D=head_dim,
        PAGE=PAGE_SIZE,
        CHUNK=CHUNK_PAGES,
        MAX_SPLITS=MAX_SPLITS,
        MAX_CHUNKS=triton.next_power_of_2(max_chunks),
        GROUP_CHUNKS=group,
        DSPLIT=dsplit,
        SEED_ROOT=seed_root,
        matrix_instr_nonkdim=16,
        num_warps=4,
        num_stages=1,
    )
