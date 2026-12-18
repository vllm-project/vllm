# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA's fused FP8 Markov chain against the speculator's per-step loop
over the same FP8 draft heads. The two sum the FP8 bias GEMM in different
orders, so the cached draft logits agree to a couple of BF16 ulps and, up to
16 rows, the drafted tokens almost everywhere; each path verifies against what
it cached. Above 16 rows the chain draws in two stages (a vocabulary range from
its mass, then the Gumbel argmax inside it): the same law, another random
stream, so those tests compare the logits and the law instead of the draws."""

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="CUDA or ROCm gfx950 only"
)


@pytest.fixture(autouse=True)
def _gfx950_on_rocm():
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            pytest.skip("ROCm gfx950 only")


VOCAB, HIDDEN, RANK, N_SPEC = 65536, 512, 256, 7
# Above this many requests the fused chain draws in two stages
ONE_STAGE_ROWS = 16


def _head():
    from vllm.models.zaya.nvidia.canvas import ZayaSingleForwardHead

    config = PreTrainedConfig(
        vocab_size=VOCAB, hidden_size=HIDDEN, single_forward={"markov_rank": RANK}
    )
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.device("cuda"):
        head = ZayaSingleForwardHead(config).to(torch.bfloat16)
    for param, std in (
        (head.output_weight, 0.02),
        (head.markov_w1, 1.0),
        (head.markov_w2, 0.05),
    ):
        param.data.copy_(torch.randn(param.shape, generator=g, device="cuda") * std)
    head.quantize_fp8()
    return head


def _loop(
    head, base, prev, idx_mapping, pos, temperature, seeds, cache, inv_scale=None
):
    from vllm.models.zaya.nvidia.single_forward_speculator import calibrate_draft_logits
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    tokens = torch.zeros(base.shape[0], N_SPEC, dtype=torch.int64, device="cuda")
    cols = torch.arange(N_SPEC, dtype=torch.int32, device="cuda")
    for i in range(N_SPEC):
        logits = head.add_markov_bias(base[:, i], prev)
        if inv_scale is not None:
            logits = calibrate_draft_logits(logits, inv_scale[:, i])
        prev = gumbel_sample(
            logits,
            idx_mapping,
            temperature,
            seeds,
            pos + i,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=cols[i],
            logits_cache_row_mapping=None,
        )
        tokens[:, i] = prev
    return tokens


@pytest.mark.parametrize("num_reqs", [4, 16, 24, 64])
@pytest.mark.usefixtures("default_vllm_config")
def test_fused_chain_matches_loop(num_reqs: int):
    head = _head()
    g = torch.Generator(device="cuda").manual_seed(num_reqs)
    hidden = torch.randn(num_reqs * N_SPEC, HIDDEN, generator=g, device="cuda")
    base = head.compute_draft_logits(hidden.to(torch.bfloat16))
    base = base.view(num_reqs, N_SPEC, VOCAB)
    prev = torch.randint(0, VOCAB, (num_reqs,), generator=g, device="cuda")
    idx_mapping = torch.randperm(num_reqs, generator=g, device="cuda").int()
    pos = torch.randint(0, 4096, (num_reqs,), generator=g, device="cuda")
    temperature = torch.tensor([0.6, 1.0], device="cuda").repeat(num_reqs // 2)
    seeds = torch.randint(0, 2**62, (num_reqs,), generator=g, device="cuda")
    shape = (num_reqs, N_SPEC, VOCAB)
    ref_cache = torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
    ref = _loop(head, base, prev, idx_mapping, pos, temperature, seeds, ref_cache)

    sample = head.sequential_sampler(num_reqs, torch.device("cuda"), False)
    cache = torch.zeros_like(ref_cache)
    tokens = torch.zeros_like(ref)
    sample(base, prev, idx_mapping, pos, temperature, seeds, cache, None, tokens)
    if num_reqs > ONE_STAGE_ROWS:
        # Another random stream: only the first step's logits, which no draw
        # of this chain feeds, are comparable (test_two_stage_draw_law)
        torch.testing.assert_close(cache[:, 0], ref_cache[:, 0], atol=0.125, rtol=0)
        return
    assert (tokens == ref).float().mean().item() >= 0.99
    torch.testing.assert_close(cache, ref_cache, atol=0.125, rtol=0)


def _inputs(num_reqs: int, head):
    g = torch.Generator(device="cuda").manual_seed(num_reqs)
    hidden = torch.randn(num_reqs * N_SPEC, HIDDEN, generator=g, device="cuda")
    base = head.compute_draft_logits(hidden.to(torch.bfloat16))
    return (
        base.view(num_reqs, N_SPEC, VOCAB),
        torch.randint(0, VOCAB, (num_reqs,), generator=g, device="cuda"),
        torch.randperm(num_reqs, generator=g, device="cuda").int(),
        torch.randint(0, 4096, (num_reqs,), generator=g, device="cuda"),
        torch.tensor([0.6, 1.0], device="cuda").repeat(num_reqs // 2),
        torch.randint(0, 2**62, (num_reqs,), generator=g, device="cuda"),
    )


def _fused(head, num_reqs, base, prev, idx_mapping, pos, temp, seeds, inv_scale):
    sample = head.sequential_sampler(num_reqs, torch.device("cuda"), False)
    cache = torch.zeros(num_reqs, N_SPEC, VOCAB, dtype=torch.bfloat16, device="cuda")
    tokens = torch.zeros(num_reqs, N_SPEC, dtype=torch.int64, device="cuda")
    args = (idx_mapping, pos, temp, seeds, cache, None, tokens, inv_scale)
    sample(base, prev, *args)
    return tokens, cache


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("num_reqs", [4, 64])
@pytest.mark.parametrize("calibration", ["scale", "table"])
def test_fused_chain_calibration(num_reqs: int, calibration: str):
    """The draft calibration inside the fused chain: the calibrated logits
    are the ones cached and the ones sampled, as in the speculator loop."""
    from vllm.models.zaya.nvidia.single_forward_speculator import calibrate_draft_logits
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample

    head = _head()
    base, prev, idx_mapping, pos, temp, seeds = _inputs(num_reqs, head)
    if calibration == "scale":
        inv_scale = torch.full((num_reqs, N_SPEC), 1 / 0.6, device="cuda")
    else:
        # A per-(accepted count, step) table gathered by each row's count, as
        # `SingleForwardSpeculator._propose` does
        g = torch.Generator(device="cuda").manual_seed(1)
        table = 0.4 + torch.rand(N_SPEC + 1, N_SPEC, generator=g, device="cuda")
        accepted = torch.randint(0, N_SPEC + 1, (num_reqs,), device="cuda")
        inv_scale = 1.0 / table[accepted]
    args = (idx_mapping, pos, temp, seeds)
    tokens, cache = _fused(head, num_reqs, base, prev, *args, inv_scale)
    _, plain_cache = _fused(head, num_reqs, base, prev, *args, None)
    rows = idx_mapping.long()

    # Exact, whatever the bias GEMM's summation order: the first step's cache is
    # the uncalibrated chain's logits calibrated by the loop's own function
    expected = calibrate_draft_logits(plain_cache[rows, 0], inv_scale[:, 0])
    assert torch.equal(cache[rows, 0], expected)
    assert not torch.equal(cache[rows, 0], plain_cache[rows, 0])
    if num_reqs > ONE_STAGE_ROWS:
        # The two-stage draw is not vLLM's per-token Gumbel stream; its law is
        # test_two_stage_draw_law's
        return
    # Exact: every draft is vLLM's Gumbel draw from the calibrated logits cached
    # for it, which the rejection sampler verifies against
    scratch = torch.zeros_like(cache)
    cols = torch.arange(N_SPEC, dtype=torch.int32, device="cuda")
    for i in range(N_SPEC):
        redraw = gumbel_sample(
            cache[rows, i].contiguous(),
            idx_mapping,
            temp,
            seeds,
            pos + i,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=scratch,
            logits_cache_col=cols[i],
        )
        assert torch.equal(redraw, tokens[:, i])

    # Against the loop over the same FP8 rows: the platform FP8 GEMM and the
    # fused dot product sum in different orders, so the cache agrees to a
    # couple of BF16 ulps (scaled by 1/tau) and the tokens almost everywhere
    ref_cache = torch.zeros_like(cache)
    ref = _loop(head, base, prev, idx_mapping, pos, temp, seeds, ref_cache, inv_scale)
    assert (tokens == ref).float().mean().item() >= 0.99
    # A step's cache is comparable while the row's earlier drafts agree
    same = (tokens == ref).int().cumprod(1)
    comparable = torch.cat([torch.ones_like(same[:, :1]), same[:, :-1]], 1).bool()
    atol = 0.125 * inv_scale.max().item()
    torch.testing.assert_close(
        cache[rows][comparable], ref_cache[rows][comparable], atol=atol, rtol=0
    )


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("num_reqs", [24, 64])
def test_two_stage_draw_law(num_reqs: int):
    """Above 16 rows each draft is a draw from softmax(cached logits / T):
    the frequencies of the first step's tokens over many seeds against those
    probabilities (chi-square over the eight likeliest tokens and the rest)."""
    runs, temp = 3072 // num_reqs, 0.8
    head = _head()
    base, prev, _, _, _, _ = _inputs(num_reqs, head)
    # One request repeated: the same logits in every row, with a few likely
    # tokens so that the test has power
    bump = 9.0 - 0.5 * torch.arange(8, device="cuda")
    base = base[:1].repeat(num_reqs, 1, 1).clone()
    base[:, :, : bump.numel()] += bump.to(base.dtype)
    prev = prev[:1].repeat(num_reqs)
    idx_mapping = torch.arange(num_reqs, dtype=torch.int32, device="cuda")
    pos = torch.full((num_reqs,), 100, dtype=torch.int64, device="cuda")
    temperature = torch.full((num_reqs,), temp, device="cuda")
    draws = []
    for run in range(runs):
        seeds = torch.arange(num_reqs, device="cuda") + run * num_reqs + 12345
        tokens, cache = _fused(
            head, num_reqs, base, prev, idx_mapping, pos, temperature, seeds, None
        )
        draws.append(tokens[:, 0])
    draws = torch.cat(draws)
    probs = torch.softmax(cache[0, 0].float() / temp, dim=-1)
    torch.testing.assert_close(
        cache[:, 0].float(), cache[:1, 0].float().expand(num_reqs, -1)
    )
    # Every token expected at least 20 times (up to eight) and the rest
    top = probs.topk(8).indices
    top = top[probs[top] * draws.numel() >= 20]
    assert top.numel() >= 3
    hit = draws[:, None] == top[None, :]
    expected = torch.cat([probs[top], 1 - probs[top].sum(0, keepdim=True)])
    expected = expected * draws.numel()
    observed = torch.cat(
        [hit.sum(0).float(), (~hit.any(1)).sum(0, keepdim=True).float()]
    )
    chi2 = ((observed - expected) ** 2 / expected).sum().item()
    # top.numel() degrees of freedom; well past the 1e-5 tail for 3 to 8
    dof = top.numel()
    limit = dof + 8 * (2 * dof) ** 0.5
    assert chi2 < limit, (chi2, observed.tolist(), expected.tolist())


@pytest.mark.usefixtures("default_vllm_config")
@pytest.mark.parametrize("num_reqs", [40, 64])
def test_bias_gemm_matches_in_kernel_dot(num_reqs: int):
    """From `gemm_rows` rows the chain takes each step's bias from one FP8 GEMM:
    the same products in another summation order, so the cache agrees to a BF16
    ulp or two and the drafts (same noise) almost everywhere."""
    from vllm.models.zaya.nvidia.specialized_decode.sampling.fp8_markov import (
        Fp8FusedMarkov,
        quantize_markov_w1,
    )

    head = _head()
    base, prev, idx_mapping, pos, temp, seeds = _inputs(num_reqs, head)
    w1 = quantize_markov_w1(head.markov_w1.data, head._fp8[1].kernel.quant_fp8)
    w2 = head._fp8[1].rows
    inv_scale = torch.full((num_reqs, N_SPEC), 1 / 0.6, device="cuda")
    out = []
    for gemm_rows in (None, 1):
        chain = Fp8FusedMarkov(
            VOCAB, RANK, num_reqs, "cuda", vb=1024, two_stage=True, gemm_rows=gemm_rows
        )
        cache = torch.zeros(
            num_reqs, N_SPEC, VOCAB, dtype=torch.bfloat16, device="cuda"
        )
        tokens = torch.zeros(num_reqs, N_SPEC, dtype=torch.int64, device="cuda")
        chain.run(
            num_reqs,
            prev,
            base,
            w1,
            w2,
            cache,
            None,
            idx_mapping,
            pos,
            temp,
            seeds,
            tokens,
            inv_scale,
        )
        out.append((cache, tokens))
    (cache, tokens), (gcache, gtokens) = out
    assert (tokens == gtokens).float().mean().item() >= 0.99
    rows = idx_mapping.long()
    same = (tokens == gtokens).int().cumprod(1)
    comparable = torch.cat([torch.ones_like(same[:, :1]), same[:, :-1]], 1).bool()
    torch.testing.assert_close(
        gcache[rows][comparable], cache[rows][comparable], atol=0.125 / 0.6, rtol=0
    )
