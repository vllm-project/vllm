# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The prompt-lookup kernel against a plain Python reference and against a
single program per request.

The kernel only fills the draft slots after MTP's, so a wrong slot never shows
in outputs, which verification keeps lossless: it only costs acceptance. It is
asserted here instead, on request rows held in UVA memory as the model runner
holds them.
"""

import random

import numpy as np
import pytest
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor, UvaBuffer
from vllm.v1.worker.gpu.spec_decode.gemma4.prompt_lookup import (
    LOOKUP_BLOCK,
    LOOKUP_SPLITS,
    STATS,
    new_lookup_scratch,
    prompt_lookup,
)

pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA required for prompt lookup tests", allow_module_level=True)

MAX_REQS = 16
MAX_LEN = 8192
VOCAB = 40


def _reference(row, length, mtp, m, k, min_n, max_n):
    """The draft for one request, its extension flag, and whether a match
    exists."""
    seq = list(row[:length]) + list(mtp[:m])
    best = None
    for end in range(min_n, length):
        n = 0
        for i in range(max_n):
            if end - 1 - i < 0 or row[end - 1 - i] != seq[-1 - i]:
                break
            n = i + 1
        if n >= min_n and (best is None or (n, end) > best):
            best = (n, end)
    out = list(mtp[:m]) + [mtp[m - 1]] * (k - m)
    available = 0
    if best is not None:
        available = min(length - best[1], k - m)
        out[m : m + available] = row[best[1] : best[1] + available]
    return out, available > 0, best is not None


@pytest.mark.parametrize(("m", "k", "min_n", "max_n"), [(9, 15, 2, 8), (5, 11, 4, 6)])
@pytest.mark.parametrize("seed", range(20))
def test_prompt_lookup_matches_reference(seed, m, k, min_n, max_n):
    rng = random.Random(seed)
    tokens = StagedWriteTensor(
        (MAX_REQS, MAX_LEN), dtype=torch.int32, device="cuda", uva_instead_of_gpu=True
    )
    rows, lengths = [], []
    for r in range(MAX_REQS):
        length = rng.choice(
            [0, 1, 3, 9, rng.randint(10, 200), rng.randint(200, MAX_LEN)]
        )
        rows.append([rng.randrange(VOCAB) for _ in range(length)])
        lengths.append(length)
        if length:
            tokens.stage_write(r, 0, rows[-1])
    tokens.apply_write()
    total = torch.tensor(lengths, dtype=torch.int32, device="cuda")

    num_reqs = MAX_REQS - 2
    idx = list(range(MAX_REQS))
    rng.shuffle(idx)
    idx = idx[:num_reqs]
    idx[rng.randrange(num_reqs)] = -1
    drafts = []
    for r in idx:
        draft = [rng.randrange(VOCAB) for _ in range(k)]
        if r >= 0 and lengths[r] > 40 and rng.random() < 0.6:
            # MTP's draft copies an earlier span, as it does in copied text.
            start = rng.randrange(0, lengths[r] - m)
            draft[:m] = rows[r][start : start + m]
        drafts.append(draft)

    draft = torch.tensor(drafts, dtype=torch.int64, device="cuda")
    out = torch.zeros_like(draft)
    flags = [rng.randint(0, 1) for _ in range(MAX_REQS)]
    extended = torch.tensor(flags, dtype=torch.int32, device="cuda")
    sampled = [rng.choice([0, 1, rng.randint(1, k + 1)]) for _ in idx]
    rejected = [k + 1 - s if rng.random() < 0.7 else 0 for s in sampled]
    stats = torch.zeros(len(STATS), dtype=torch.int64, device="cuda")
    prompt_lookup(
        tokens.gpu,
        total,
        torch.tensor(idx, dtype=torch.int32, device="cuda"),
        draft,
        out,
        extended,
        torch.tensor(sampled, dtype=torch.int32, device="cuda"),
        torch.tensor(rejected, dtype=torch.int32, device="cuda"),
        stats,
        m,
        min_n,
        max_n,
    )

    expected_stats = [0] * len(STATS)
    for b, r in enumerate(idx):
        if r < 0:
            assert out[b].tolist() == drafts[b][:m] + [drafts[b][m - 1]] * (k - m)
            continue
        if sampled[b] + rejected[b] == k + 1:
            expected_stats[0] += 1
            expected_stats[1] += sampled[b] - 1
            if flags[r]:
                expected_stats[2] += 1
                expected_stats[3] += max(sampled[b] - 1 - m, 0)
        ref, was_extended, found = _reference(
            rows[r], lengths[r], drafts[b], m, k, min_n, max_n
        )
        assert out[b].tolist() == ref, (b, r, lengths[r])
        assert int(extended[r]) == int(was_extended)
        expected_stats[4] += 1
        expected_stats[5] += int(found)
    assert stats.tolist() == expected_stats


# The lookup as one program per request scanning every candidate in order.


@triton.jit
def _one_cta_kernel(
    token_ids_ptr,
    token_ids_stride,
    total_len_ptr,
    idx_mapping_ptr,
    draft_ptr,
    draft_stride,
    out_ptr,
    out_stride,
    extended_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    stats_ptr,
    MIN_N: tl.constexpr,
    MAX_N: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(0)
    slots = tl.arange(0, K_PAD)
    in_draft = slots < K
    mtp = tl.load(draft_ptr + batch * draft_stride + slots, mask=slots < M, other=0)
    last = tl.load(draft_ptr + batch * draft_stride + M - 1)
    padded = tl.where(slots < M, mtp, last)
    req = tl.load(idx_mapping_ptr + batch)
    if req < 0:
        tl.store(out_ptr + batch * out_stride + slots, padded, mask=in_draft)
        return

    # Account for the draft just verified: a step that verified all K slots
    # sampled its accepted tokens plus one and rejected the rest.
    num_sampled = tl.load(num_sampled_ptr + batch)
    verified = num_sampled + tl.load(num_rejected_ptr + batch) == K + 1
    accepted = (num_sampled - 1).to(tl.int64)
    was_extended = tl.load(extended_ptr + req) != 0
    one = tl.full((), 1, tl.int64)
    tl.atomic_add(stats_ptr + 0, one, mask=verified)
    tl.atomic_add(stats_ptr + 1, accepted, mask=verified)
    tl.atomic_add(stats_ptr + 2, one, mask=verified & was_extended)
    extension = tl.maximum(accepted - M, 0)
    tl.atomic_add(stats_ptr + 3, extension, mask=verified & was_extended)

    # The sequence to continue is the request's tokens followed by MTP's draft.
    # Candidates are positions `end` of the request's tokens right after an
    # n-gram equal to that sequence's tail: the longest match wins, then the
    # latest position.
    length = tl.load(total_len_ptr + req)
    row = token_ids_ptr + req.to(tl.int64) * token_ids_stride
    best = tl.full((), -1, tl.int64)
    offsets = tl.arange(0, BLOCK)
    for start in range(0, length, BLOCK):
        end = start + offsets
        alive = (end >= MIN_N) & (end < length)
        matched = tl.zeros((BLOCK,), tl.int64)
        for i in tl.static_range(MAX_N):
            token = tl.load(
                row + end - 1 - i, mask=alive & (end - 1 - i >= 0), other=-1
            ).to(tl.int64)
            if i < M:
                tail = tl.load(draft_ptr + batch * draft_stride + M - 1 - i)
            else:
                tail = tl.load(
                    row + length + M - 1 - i,
                    mask=length + M - 1 - i >= 0,
                    other=-2,
                ).to(tl.int64)
            alive = alive & (token == tail)
            matched = tl.where(alive, i + 1, matched)
        score = tl.where(matched >= MIN_N, matched * 2147483648 + end, -1)
        best = tl.maximum(best, tl.max(score, axis=0))

    found = best >= 0
    match_end = tl.where(found, best % 2147483648, 0)
    available = tl.where(found, tl.minimum(length - match_end, K - M), 0)
    copied = (slots >= M) & (slots < M + available)
    continuation = tl.load(
        row + match_end + slots - M, mask=in_draft & copied, other=0
    ).to(tl.int64)
    tl.store(
        out_ptr + batch * out_stride + slots,
        tl.where(copied, continuation, padded),
        mask=in_draft,
    )
    tl.store(extended_ptr + req, (available > 0).to(tl.int32))
    tl.atomic_add(stats_ptr + 4, one)
    tl.atomic_add(stats_ptr + 5, found.to(tl.int64))


def _one_cta_lookup(
    token_ids,
    total_len,
    idx_mapping,
    draft,
    out,
    extended,
    num_sampled,
    num_rejected,
    stats,
    mtp_steps,
    min_n,
    max_n,
):
    num_reqs, k = draft.shape
    _one_cta_kernel[(num_reqs,)](
        token_ids,
        token_ids.stride(0),
        total_len,
        idx_mapping,
        draft,
        draft.stride(0),
        out,
        out.stride(0),
        extended,
        num_sampled,
        num_rejected,
        stats,
        MIN_N=min_n,
        MAX_N=max_n,
        M=mtp_steps,
        K=k,
        K_PAD=triton.next_power_of_2(k),
        BLOCK=1024,
        num_warps=4,
    )


EDGE_LENGTHS = [
    0,
    1,
    2,
    7,
    8,
    9,
    1023,
    1024,
    1025,
    4096,
    22000,
    32768,
    32769,
    65536,
]
ROW_LEN = 65536 + 64


def _slice_starts(length):
    """Where each program's slice of candidates starts."""
    per_split = -(-length // LOOKUP_SPLITS)
    chunk = -(-per_split // LOOKUP_BLOCK) * LOOKUP_BLOCK
    return list(range(chunk, length, chunk)) if chunk else []


def _lookup_inputs(rng, lengths, m, k, max_n, vocab, num_skipped):
    """Rows of random tokens with copies of each row's tail planted across
    slice starts, at several places for ties, and a longer copy before a
    shorter one."""
    num_reqs = len(lengths) + num_skipped
    rows = rng.integers(0, vocab, size=(num_reqs + 2, ROW_LEN), dtype=np.int32)
    total = np.zeros(num_reqs + 2, dtype=np.int32)
    draft = rng.integers(0, vocab, size=(num_reqs, k), dtype=np.int64)
    idx = rng.permutation(num_reqs + 2)[:num_reqs].astype(np.int32)
    idx[rng.permutation(num_reqs)[:num_skipped]] = -1
    lengths = iter(lengths)
    for b, r in enumerate(idx):
        if r < 0:
            continue
        length = next(lengths)
        total[r] = length
        seq = np.concatenate([rows[r, :length], draft[b, :m].astype(np.int32)])
        tail = seq[-max_n:]
        # Planted copies stay clear of the row's own tail.
        limit = length - max_n
        if limit <= max_n:
            continue
        ends = []
        for start in _slice_starts(length)[:6]:
            ends += [start - 1, start, start + 1, start + max_n // 2]
        ends += list(rng.integers(max_n, limit, size=3))
        for end in ends:
            if max_n <= end <= limit:
                n = int(rng.integers(1, len(tail) + 1))
                rows[r, end - n : end] = tail[-n:]
        if limit > 4 * max_n and rng.random() < 0.5:
            # The longest copy early, a shorter one later: the longest wins.
            rows[r, max_n : 2 * max_n] = tail
            rows[r, limit - max_n + 1 : limit] = tail[1:]
    return rows, total, idx, draft


def _run(fn, inputs, flags, sampled, rejected, m, min_n, max_n, **kwargs):
    tokens, total, idx, draft = inputs
    out = torch.full_like(draft, -7)
    extended = flags.clone()
    stats = torch.zeros(len(STATS), dtype=torch.int64, device="cuda")
    fn(
        tokens,
        total,
        idx,
        draft,
        out,
        extended,
        sampled,
        rejected,
        stats,
        m,
        min_n,
        max_n,
        **kwargs,
    )
    return out, extended, stats


@pytest.mark.parametrize(
    ("m", "k", "min_n", "max_n"),
    [
        (9, 15, 1, 8),
        (9, 31, 1, 8),
        (4, 15, 2, 4),
        (1, 15, 3, 6),
        (4, 31, 3, 8),
        (9, 15, 2, 5),
        (1, 31, 1, 7),
    ],
)
@pytest.mark.parametrize("seed", range(3))
def test_prompt_lookup_matches_one_program(seed, m, k, min_n, max_n):
    """The split search writes the same drafts, extension flags and counters
    as one program per request, with ties and matches across slice starts."""
    rng = np.random.default_rng(seed * 1000 + m * 100 + k + min_n * 10 + max_n)
    lengths = list(EDGE_LENGTHS)
    rng.shuffle(lengths)
    vocab = [4, 50, 32000][seed]
    rows, total, idx, draft = _lookup_inputs(rng, lengths, m, k, max_n, vocab, 3)
    # Request rows in UVA memory, as the model runner holds them.
    uva = UvaBuffer(rows.shape, torch.int32)
    uva.np[:] = rows
    inputs = (
        uva.uva(),
        torch.from_numpy(total).cuda(),
        torch.from_numpy(idx).cuda(),
        torch.from_numpy(draft).cuda(),
    )
    num_reqs = len(idx)
    flags = torch.from_numpy(rng.integers(0, 2, size=len(total), dtype=np.int32))
    flags = flags.cuda()
    sampled_np = rng.integers(1, k + 2, size=num_reqs).astype(np.int32)
    rejected_np = np.where(rng.random(num_reqs) < 0.7, k + 1 - sampled_np, 0)
    sampled = torch.from_numpy(sampled_np).cuda()
    rejected = torch.from_numpy(rejected_np.astype(np.int32)).cuda()

    args = (flags, sampled, rejected, m, min_n, max_n)
    expected = _run(_one_cta_lookup, inputs, *args)
    scratch = new_lookup_scratch(num_reqs + 5, torch.device("cuda"))
    for kwargs in ({}, {"scratch": scratch}):
        got = _run(prompt_lookup, inputs, *args, **kwargs)
        for name, a, b in zip(("out", "extended", "stats"), got, expected):
            assert torch.equal(a, b), (name, a, b)
    assert scratch[:, 0].eq(-1).all() and scratch[:, 1].eq(0).all()

    # Short rows against the Python reference too.
    out = expected[0].tolist()
    for b, r in enumerate(idx.tolist()):
        if r >= 0 and total[r] <= 4096:
            ref, _, _ = _reference(
                rows[r].tolist(),
                int(total[r]),
                draft[b].tolist(),
                m,
                k,
                min_n,
                max_n,
            )
            assert out[b] == ref, (b, int(total[r]))


def test_prompt_lookup_cuda_graph_replay():
    """A captured lookup reads its inputs at replay and leaves its scratch as
    it found it, including across back-to-back replays."""
    m, k, min_n, max_n = 9, 15, 1, 8
    num_reqs = 8
    rng = np.random.default_rng(0)
    tokens = torch.zeros((num_reqs + 2, ROW_LEN), dtype=torch.int32, device="cuda")
    total = torch.zeros(num_reqs + 2, dtype=torch.int32, device="cuda")
    idx = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    draft = torch.zeros((num_reqs, k), dtype=torch.int64, device="cuda")
    out = torch.zeros_like(draft)
    extended = torch.zeros(num_reqs + 2, dtype=torch.int32, device="cuda")
    sampled = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    rejected = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    stats = torch.zeros(len(STATS), dtype=torch.int64, device="cuda")
    scratch = new_lookup_scratch(num_reqs, torch.device("cuda"))
    args = (tokens, total, idx, draft, out, extended, sampled, rejected, stats)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        prompt_lookup(*args, m, min_n, max_n, scratch=scratch)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        prompt_lookup(*args, m, min_n, max_n, scratch=scratch)

    for step in range(4):
        lengths = [int(x) for x in rng.choice(EDGE_LENGTHS, size=num_reqs - 1)]
        rows, total_np, idx_np, draft_np = _lookup_inputs(
            rng, lengths, m, k, max_n, [4, 50, 32000][step % 3], 1
        )
        tokens.copy_(torch.from_numpy(rows))
        total.copy_(torch.from_numpy(total_np))
        idx.copy_(torch.from_numpy(idx_np))
        draft.copy_(torch.from_numpy(draft_np))
        extended.copy_(torch.from_numpy(rng.integers(0, 2, num_reqs + 2)))
        sampled_np = rng.integers(1, k + 2, size=num_reqs)
        sampled.copy_(torch.from_numpy(sampled_np))
        rejected.copy_(torch.from_numpy(k + 1 - sampled_np))
        stats.zero_()

        expected_extended, expected_stats = extended.clone(), stats.clone()
        expected_out = torch.zeros_like(out)
        for _ in range(step + 1):
            _one_cta_lookup(
                tokens,
                total,
                idx,
                draft,
                expected_out,
                expected_extended,
                sampled,
                rejected,
                expected_stats,
                m,
                min_n,
                max_n,
            )
        out.fill_(-7)
        for _ in range(step + 1):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected_out)
        assert torch.equal(extended, expected_extended)
        assert torch.equal(stats, expected_stats)
        assert scratch[:, 0].eq(-1).all() and scratch[:, 1].eq(0).all()


def test_prompt_lookup_allocates_nothing_with_scratch():
    m, k = 9, 15
    rng = np.random.default_rng(1)
    rows, total, idx, draft = _lookup_inputs(rng, [22000, 128], m, k, 8, 50, 1)
    tokens = torch.from_numpy(rows).cuda()
    total_t = torch.from_numpy(total).cuda()
    idx_t = torch.from_numpy(idx).cuda()
    draft_t = torch.from_numpy(draft).cuda()
    out = torch.zeros_like(draft_t)
    extended = torch.zeros(len(total), dtype=torch.int32, device="cuda")
    sampled = torch.ones(len(idx), dtype=torch.int32, device="cuda")
    stats = torch.zeros(len(STATS), dtype=torch.int64, device="cuda")
    scratch = new_lookup_scratch(len(idx), torch.device("cuda"))
    args = (tokens, total_t, idx_t, draft_t, out, extended, sampled, sampled, stats)
    prompt_lookup(*args, m, 1, 8, scratch=scratch)
    torch.cuda.synchronize()
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    prompt_lookup(*args, m, 1, 8, scratch=scratch)
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before


def test_prompt_lookup_deterministic_cross_slice_tie_and_all_skipped():
    """Equal-length matches in distinct slices break ties to the latest slice,
    and an all-skipped batch leaves scratch, extended, and stats untouched."""
    m, k, min_n, max_n = 4, 15, 1, 8
    length = 32769  # chunk=2048, num_slices=17 with a 1-token final slice
    tokens = torch.full((2, ROW_LEN), 3, dtype=torch.int32, device="cuda")
    total = torch.tensor([length, 0], dtype=torch.int32, device="cuda")
    draft = torch.full((1, k), 9, dtype=torch.int64, device="cuda")
    draft[0, :m] = torch.tensor([41, 42, 43, 44], dtype=torch.int64, device="cuda")
    # Tail of prompt + draft is [37, 38, 39, 40, 41, 42, 43, 44].
    tail = torch.tensor(
        [37, 38, 39, 40, 41, 42, 43, 44], dtype=torch.int32, device="cuda"
    )
    tokens[0, length - 4 : length] = tail[:4]
    # Plant two identical max_n matches in distinct slices (slice 1 vs slice 5)
    # with distinct continuations; the later slice must win.
    early_end = 2048 + 100
    late_end = 5 * 2048 + 200
    tokens[0, early_end - max_n : early_end] = tail
    tokens[0, early_end : early_end + (k - m)] = 100
    tokens[0, late_end - max_n : late_end] = tail
    tokens[0, late_end : late_end + (k - m)] = 200

    idx = torch.tensor([0], dtype=torch.int32, device="cuda")
    flags = torch.zeros(2, dtype=torch.int32, device="cuda")
    sampled = torch.tensor([k + 1], dtype=torch.int32, device="cuda")
    rejected = torch.tensor([0], dtype=torch.int32, device="cuda")
    scratch = new_lookup_scratch(2, torch.device("cuda"))
    got = _run(
        prompt_lookup,
        (tokens, total, idx, draft),
        flags,
        sampled,
        rejected,
        m,
        min_n,
        max_n,
        scratch=scratch,
    )
    expected = _run(
        _one_cta_lookup,
        (tokens, total, idx, draft),
        flags,
        sampled,
        rejected,
        m,
        min_n,
        max_n,
    )
    for a, b in zip(got, expected):
        assert torch.equal(a, b)
    assert got[0][0, m:].eq(200).all()
    assert scratch[:, 0].eq(-1).all() and scratch[:, 1].eq(0).all()

    # All-skipped batch: pads with last MTP token and leaves state untouched.
    all_skipped = torch.tensor([-1, -1], dtype=torch.int32, device="cuda")
    skip_draft = torch.arange(2 * k, dtype=torch.int64, device="cuda").view(2, k)
    skip_flags = torch.tensor([1, 0], dtype=torch.int32, device="cuda")
    skip_sampled = torch.tensor([k + 1, k + 1], dtype=torch.int32, device="cuda")
    skip_rejected = torch.zeros(2, dtype=torch.int32, device="cuda")
    got_skip = _run(
        prompt_lookup,
        (tokens, total, all_skipped, skip_draft),
        skip_flags,
        skip_sampled,
        skip_rejected,
        m,
        min_n,
        max_n,
        scratch=scratch,
    )
    expected_skip = _run(
        _one_cta_lookup,
        (tokens, total, all_skipped, skip_draft),
        skip_flags,
        skip_sampled,
        skip_rejected,
        m,
        min_n,
        max_n,
    )
    for a, b in zip(got_skip, expected_skip):
        assert torch.equal(a, b)
    assert torch.equal(got_skip[1], skip_flags)
    assert got_skip[2].eq(0).all()
    assert scratch[:, 0].eq(-1).all() and scratch[:, 1].eq(0).all()


def test_prompt_lookup_rejects_invalid_scratch():
    tokens = torch.zeros((2, 32), dtype=torch.int32, device="cuda")
    total = torch.zeros(2, dtype=torch.int32, device="cuda")
    idx = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    draft = torch.zeros((2, 15), dtype=torch.int64, device="cuda")
    out = torch.zeros_like(draft)
    extended = torch.zeros(2, dtype=torch.int32, device="cuda")
    sampled = torch.ones(2, dtype=torch.int32, device="cuda")
    stats = torch.zeros(len(STATS), dtype=torch.int64, device="cuda")
    args = (tokens, total, idx, draft, out, extended, sampled, sampled, stats, 9, 1, 8)
    bad_scratches = [
        new_lookup_scratch(1, torch.device("cuda")),  # too few rows
        torch.zeros((2, 3), dtype=torch.int64, device="cuda"),  # wrong cols
        torch.zeros((2, 2), dtype=torch.int32, device="cuda"),  # wrong dtype
        new_lookup_scratch(4, torch.device("cuda"))[::2],  # non-contiguous
        new_lookup_scratch(2, torch.device("cpu")),  # wrong device
    ]
    for bad in bad_scratches:
        with pytest.raises(AssertionError):
            prompt_lookup(*args, scratch=bad)
