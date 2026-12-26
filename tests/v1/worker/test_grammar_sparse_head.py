# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare all head paths to independent masking and vLLM's native sampler."""

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.sample import grammar_sparse_head as head

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires CUDA PTX",
)


def _pack(allowed):
    pad = (-allowed.shape[1]) % 32
    padded = np.pad(allowed, ((0, 0), (0, pad)), constant_values=True)
    return np.packbits(padded, axis=1, bitorder="little").view(np.int32)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("fp64", [False, True])
@pytest.mark.parametrize("factor", [False, True])
def test_mixed_sampling(dtype, fp64, factor):
    # Exact dot products isolate token selection from GEMM rounding.
    torch.manual_seed(42)
    vocab, dim = 2051, 96
    support = [
        [31, 32, 2050],
        [1, 2, 3, 33],
        [1, 2, 3, 4],
        [1, 3, 33, 1027, 2048],
        range(127),
    ]
    allowed = np.zeros((len(support), vocab), dtype=bool)
    for i, ids in enumerate(support):
        allowed[i, ids] = True
    mapping = np.array([2, 0, 4, -1, 3, 1] * 8, dtype=np.int32)
    n = len(mapping)
    h = torch.randint(-2, 3, (n, dim), device="cuda").to(dtype) / 8
    w = torch.randint(-2, 3, (vocab, dim), device="cuda").to(dtype) / 8
    ws = (
        head.WhitespaceCandidates.from_vocab(
            [b"", b" ", b"\r", b"\t", b"\n ", b" x"], w, vocab
        )
        if factor
        else None
    )
    req = torch.randperm(n, device="cuda", dtype=torch.int32)
    temp = torch.tensor([0.0, 1.0, 0.7] * (n // 3), device="cuda")
    seeds = torch.arange(n, device="cuda") - 20
    pos = torch.arange(173, 173 + n, device="cuda")
    legal = allowed[mapping]
    legal[mapping < 0] = True
    logits = (h @ w.T).masked_fill(~torch.as_tensor(legal, device="cuda"), -torch.inf)
    expected = head.gumbel_sample(
        logits, req, temp, seeds, pos, True, False, use_fp64=fp64
    )
    for sparse in (False, True):
        out = head.sample_head(
            h,
            w,
            _pack(allowed),
            mapping,
            3,
            ws,
            req,
            temp,
            seeds,
            pos,
            sparse=sparse,
            use_fp64=fp64,
        )
        torch.testing.assert_close(out, expected)


def test_mixed_penalties_preserve_request_and_output_order():
    # Interleave dense, ordinary sparse and whitespace rows, and permute requests.
    n, v = 24, 67
    hidden = torch.ones(n, 32, device="cuda", dtype=torch.bfloat16)
    weight = hidden.new_zeros((v, 32))
    weight[:, 0] = torch.arange(v, device="cuda") / 64
    allowed = np.ones((n, v), dtype=bool)
    allowed[1::3, 2:] = False
    allowed[2::3, 4:] = False
    ws = head.WhitespaceCandidates.from_vocab([b" ", b"\n"], weight, v)
    req = torch.arange(n - 1, -1, -1, dtype=torch.int32, device="cuda")
    temp = (req % 4).float() / 2
    counts = req.new_zeros((n, v))
    counts[::2, -2:] = 3
    opts = head.SamplingOptions(
        top_k=req % 3 + 2,
        top_k_max=4,
        top_p=0.6 + temp / 5,
        min_p=torch.full_like(temp, 0.05),
        penalties=(
            torch.full_like(temp, 1.1),
            torch.full_like(temp, 0.2),
            torch.full_like(temp, 0.1),
            req.new_zeros((n, (v + 31) // 32)),
            counts,
        ),
    )
    args = (hidden, weight, _pack(allowed), None, 2, ws, req, temp, req.long(), req + 9)
    expected = head.sample_head(*args, params=opts, sparse=False)
    actual = head.sample_head(*args, params=opts)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("limit", [1, 2, 32])
def test_ties_and_padding(limit):
    # A forbidden whitespace token has the largest logit. On ties the smallest
    # legal vocabulary ID must win regardless of which group it belongs to.
    h = torch.ones((3, 128), device="cuda", dtype=torch.float16)
    w = h.new_zeros((67, 128))
    w[0] = 1
    ws = head.WhitespaceCandidates.from_vocab([b" ", b"x", b"\t", b"\r", b"\n"], w, 67)
    legal = np.zeros((3, 67), dtype=bool)
    legal[0, [1, 2, 3, 4]] = True
    legal[1, [2, 3, 4, 66]] = True
    legal[2, 66] = True
    idx = torch.arange(3, device="cuda")
    out = head.sample_head(
        h,
        w,
        _pack(legal),
        None,
        limit,
        ws,
        idx,
        torch.zeros(3, device="cuda"),
        idx,
        idx,
    )
    assert out.tolist() == [1, 2, 66]

    # Top-1 must break ties by vocabulary ID even when the first legal ID
    # lives in the separately projected group. Exercise a dense row as well.
    mixed = np.array([1, 0, -1, 2], dtype=np.int32)
    req = idx.new_tensor([2, 0, 3, 1])
    params = head.SamplingOptions(
        top_k=torch.ones_like(req, dtype=torch.int32), top_k_max=1
    )
    sampled = head.sample_head(
        h.new_ones((4, 128)),
        w,
        _pack(legal),
        mixed,
        limit,
        ws,
        req,
        torch.ones(4, device="cuda"),
        req,
        req,
        params=params,
        use_fp64=True,
    )
    assert sampled.tolist() == [2, 1, 0, 66]


@pytest.mark.parametrize("pooled", [False, True])
def test_all_dense_and_empty_mask(pooled):
    from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

    pool = UvaBufferPool((2, 2), torch.int32) if pooled else None
    h = torch.ones((2, 32), device="cuda", dtype=torch.float16)
    w = (
        torch.arange(35, device="cuda", dtype=h.dtype)[:, None]
        .expand(35, 32)
        .contiguous()
    )
    idx = torch.arange(2, device="cuda")
    legal = np.zeros((2, 35), dtype=bool)
    legal[0, :33] = True
    out = head.sample_head(
        h,
        w,
        _pack(legal),
        None,
        32,
        None,
        idx,
        torch.zeros(2, device="cuda"),
        idx,
        idx,
        mask_pool=pool,
    )
    assert out.tolist() == [32, 0]


@pytest.mark.parametrize("vocab", [67, 127, 128])
def test_partition_and_candidates(vocab):
    # Exercise both host word widths, with and without padding in the last word.
    allowed = np.zeros((5, vocab), dtype=bool)
    allowed[0, [31, 32, vocab - 1]] = True
    allowed[1, :10] = True
    allowed[2, [0, 1, 3, 4]] = True
    allowed[3, [0, 1, 2, 3]] = True
    weight = torch.ones((vocab, 32), device="cuda", dtype=torch.float16)
    ws = head.WhitespaceCandidates.from_vocab(
        [b" ", b"\n", b"\t", b"\r"], weight, vocab
    )
    from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool

    pool = UvaBufferPool((1, (vocab + 31) // 32), torch.int32)
    result = head.project_head(
        weight[:5], weight, _pack(allowed), None, 3, ws, mask_pool=pool
    )
    assert result.sparse_rows.tolist() == [2, 3, 0]
    assert result.dense_rows.tolist() == [1, 4]
    assert len(result.ws_scores) == 2
    assert result.ids[result.sparse_rows].tolist() == [
        [4, -1, -1],
        [-1, -1, -1],
        [31, 32, vocab - 1],
    ]


@pytest.mark.parametrize("mode", ["top_k", "top_p", "min_p", "history", "combined"])
@pytest.mark.parametrize("bounded", [False, True])
def test_filtered_sampling(mode, bounded):
    # Include interleaved whitespace IDs, sign changes, and an illegal high bias.
    # Reordering the request states must not change a token's RNG offset.
    n, v = 96, 259
    h = torch.ones(n, 64, device="cuda", dtype=torch.float16)
    w = h.new_zeros((v, 64))
    candidates = [0, 1, 3, 7, 31, 32, 146, 258, 9, 12, 18, 42, 78, 190, 237, 254]
    w[candidates, 0] = h.new_tensor(
        [
            -1.2,
            1.4,
            1.2,
            0.6,
            0.2,
            -0.4,
            0.8,
            -1.7,
            -2.0,
            -2.1,
            -2.2,
            -2.3,
            -2.4,
            -2.5,
            -2.6,
            -2.7,
        ]
    )
    allowed = np.zeros((n, v), dtype=bool)
    allowed[:, candidates] = True
    allowed[1::2, 3] = False
    vocab = [b"x"] * v
    for j in [1, 3, 9, 12, 18, 32, 42, 78, 190, 237, 254]:
        vocab[j] = b" "
    ws = head.WhitespaceCandidates.from_vocab(vocab, w, v)
    req = torch.arange(n - 1, -1, -1, dtype=torch.int32, device="cuda")
    pos = req.long() + 180
    seeds = req.long() * 10271 - 3
    temp = (req % 3).float() * 0.25 + 0.75
    temp[::11] = 0
    opt = head.SamplingOptions()
    scores = (
        (h @ w.T)
        .float()
        .masked_fill(~torch.as_tensor(allowed, device="cuda"), -torch.inf)
    )
    if mode in ("history", "combined"):
        bias_ids = req.new_tensor([3, 7, 200]).repeat(n, 1)
        values = temp.new_tensor([0.4, -1.3, 100]).repeat(n, 1)
        opt.bias = (torch.full_like(req, 3), bias_ids, values)
        prompt = np.zeros((n, v), dtype=bool)
        prompt[::2, [1, 31]] = True
        counts = req.new_zeros((n, v))
        counts[:, 7] = 1
        counts[::3, 3] = 2
        rep, freq, pres = (torch.full_like(temp, x) for x in (1.3, 0.35, -0.1))
        opt.penalties = (
            rep,
            freq,
            pres,
            torch.as_tensor(_pack(prompt), device="cuda"),
            counts,
        )
        scores.scatter_add_(1, bias_ids[req].long(), values[req])
        seen = (torch.as_tensor(prompt, device="cuda") | (counts > 0))[req]
        scores = torch.where(
            seen, torch.where(scores > 0, scores / 1.3, scores * 1.3), scores
        )
        scores -= counts[req] * 0.35
        scores += (counts[req] > 0) * 0.1

    scores /= torch.where(temp[req] > 0, temp[req], 1.0)[:, None]
    if mode in ("min_p", "combined"):
        opt.min_p = torch.full_like(temp, 0.28)
        threshold = scores.amax(1, keepdim=True) + np.log(0.28)
        scores.masked_fill_(scores < threshold, -torch.inf)
    ordered, ids = scores.sort(dim=1, descending=True, stable=True)
    if mode in ("top_k", "combined"):
        opt.top_k = req % 4 + 2
        opt.top_k_max = 5 if bounded else 0
        rank = torch.arange(v, device="cuda")[None, :]
        ordered.masked_fill_(rank >= opt.top_k[req, None], -torch.inf)
    if mode in ("top_p", "combined"):
        opt.top_p = torch.full_like(temp, 0.76)
        prob = ordered.softmax(1)
        ordered.masked_fill_(prob.cumsum(1) - prob >= 0.76, -torch.inf)
    scores.scatter_(1, ids, ordered)
    expected = head.gumbel_sample(scores, req, temp, seeds, pos, False, False)
    for sparse in (True, False):
        projected = head.project_head(h, w, _pack(allowed), None, 5, ws, sparse=sparse)
        if sparse:
            assert projected.dense is None and len(projected.ws_scores) == n
        for _ in range(2):
            actual = head.sample_logits(projected, req, temp, seeds, pos, params=opt)
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("seed", [None, 42])
def test_native_sampler_state_preserves_seed_and_backend_selection(seed):
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    n, vocab = 4, 67
    device = torch.device("cuda")
    states = RequestState(n, 64, 16, 1, vocab, device)
    sampler = Sampler(VllmConfig(), n, vocab, device, states)
    for i in range(n):
        sampler.add_request(
            i, SamplingParams(temperature=0.8, top_k=i + 2, top_p=0.9, seed=seed)
        )
    sampler.apply_staged_writes()
    mapping = np.array([2, 0, 3, 1], dtype=np.int32)
    req = torch.as_tensor(mapping, device=device)
    positions = req.long() + 17
    params = head.SamplingOptions.from_sampler(sampler, mapping)
    assert params.top_k_max == 5
    assert params.use_flashinfer == (sampler.use_flashinfer and seed is None)
    logits = (-torch.arange(vocab, device=device).float() / 4).repeat(n, 1)
    expected, _ = sampler.sample(
        logits,
        req,
        req,
        mapping,
        positions,
        torch.zeros_like(req),
        torch.zeros_like(req),
        np.full(n, 64, dtype=np.int32),
    )
    sampling = sampler.sampling_states
    actual = head.sample_logits(
        head.HeadLogits(vocab, logits),
        req,
        sampling.temperature.gpu,
        sampling.seeds.gpu,
        positions,
        params=params,
    )
    if seed is not None:
        torch.testing.assert_close(actual, expected)
    assert actual.dtype == torch.int64
    assert torch.all((actual >= 0) & (actual < params.top_k[req]))
