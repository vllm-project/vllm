# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.v1.worker.gpu.spec_decode.dspark.fused_markov import FusedMarkovChainSampler


class _TinyMarkovModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        rank: int,
        hidden_size: int,
        *,
        dtype: torch.dtype,
        device: torch.device,
        recurrent: bool = False,
    ) -> None:
        super().__init__()
        self.has_recurrent_markov_head = recurrent
        markov_w1 = nn.Embedding(vocab_size, rank, dtype=dtype, device=device)
        markov_w2 = nn.Linear(rank, vocab_size, bias=False, dtype=dtype, device=device)
        with torch.no_grad():
            gen = torch.Generator(device=device).manual_seed(7)
            markov_w1.weight.copy_(
                torch.randn(vocab_size, rank, dtype=dtype, device=device, generator=gen)
                * 0.1
            )
            markov_w2.weight.copy_(
                torch.randn(vocab_size, rank, dtype=dtype, device=device, generator=gen)
                * 0.1
            )
        self.model = SimpleNamespace(
            markov_head=SimpleNamespace(markov_w1=markov_w1, markov_w2=markov_w2)
        )
        self.conf_proj = nn.Linear(
            hidden_size + rank, 1, dtype=torch.float32, device=device
        )

    def markov_embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.markov_w1(token_ids)

    def markov_step(
        self,
        prev: torch.Tensor,
        draft_hidden: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.markov_embed(prev)
        next_state = emb if state is None else 0.5 * (state + emb)
        return next_state, next_state

    def markov_bias(self, markov_embed: torch.Tensor) -> torch.Tensor:
        return self.model.markov_head.markov_w2(markov_embed)

    def compute_confidence(
        self, head_hidden: torch.Tensor, markov_embed: torch.Tensor
    ) -> torch.Tensor:
        x = torch.cat([head_hidden, markov_embed], dim=-1).float()
        return torch.sigmoid(self.conf_proj(x).squeeze(-1))


def _make_spec_stub(
    model: _TinyMarkovModel,
    *,
    max_num_reqs: int,
    num_steps: int,
    vocab_size: int,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
    cache_dtype: torch.dtype,
    device: torch.device,
    use_confidence_head: bool = False,
    row_mapping: torch.Tensor | None = None,
    cache_rows: int | None = None,
):
    rows = max_num_reqs if cache_rows is None else cache_rows
    draft_logits = SimpleNamespace(
        values=torch.full(
            (rows, num_steps, vocab_size), -1e9, dtype=cache_dtype, device=device
        ),
        row_mapping=row_mapping,
    )

    def _markov_step(prev, draft_hidden, state):
        if getattr(model, "has_recurrent_markov_head", False):
            return model.markov_step(prev, draft_hidden, state)
        return model.markov_embed(prev), None

    return SimpleNamespace(
        model=model,
        device=device,
        max_num_reqs=max_num_reqs,
        num_speculative_steps=num_steps,
        draft_logits=draft_logits,
        _d2t_scatter_index=None,
        draft_watermarker=None,
        acceptance_estimator=None,
        use_fp64_gumbel=False,
        _draft_topk=None,
        use_confidence_head=use_confidence_head,
        temperature=temperature,
        seeds=seeds,
        _markov_step=_markov_step,
    )


def test_maybe_create_returns_none_on_cpu_or_ineligible():
    device = torch.device("cpu")
    model = _TinyMarkovModel(64, 16, 32, dtype=torch.float32, device=device)
    spec = _make_spec_stub(
        model,
        max_num_reqs=4,
        num_steps=3,
        vocab_size=64,
        temperature=torch.zeros(4, device=device),
        seeds=torch.zeros(4, dtype=torch.int64, device=device),
        cache_dtype=torch.float32,
        device=device,
    )
    assert FusedMarkovChainSampler.maybe_create(spec) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("rank", [64, 96])
@pytest.mark.parametrize("use_confidence_head", [False, True])
@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_fused_markov_greedy_and_cache_parity_cuda(
    rank: int,
    use_confidence_head: bool,
    recurrent: bool,
    sharded: bool,
):
    device = torch.device("cuda")
    vocab_size, num_steps, max_reqs, hidden_size = 5000, 4, 8, 64
    num_rows = 4
    dtype = torch.bfloat16

    model = _TinyMarkovModel(
        vocab_size, rank, hidden_size, dtype=dtype, device=device, recurrent=recurrent
    )
    temperature = torch.zeros(max_reqs, dtype=torch.float32, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device)
    row_mapping = None
    cache_rows = max_reqs
    if sharded:
        # Only even slots have a local row; odd slots map to -1 (remote rank).
        row_mapping = torch.tensor(
            [0, -1, 1, -1, 2, -1, 3, -1], dtype=torch.int32, device=device
        )
        cache_rows = 4

    spec = _make_spec_stub(
        model,
        max_num_reqs=max_reqs,
        num_steps=num_steps,
        vocab_size=vocab_size,
        temperature=temperature,
        seeds=seeds,
        cache_dtype=dtype,
        device=device,
        use_confidence_head=use_confidence_head,
        row_mapping=row_mapping,
        cache_rows=cache_rows,
    )
    sampler = FusedMarkovChainSampler.maybe_create(spec)
    assert sampler is not None

    gen = torch.Generator(device=device).manual_seed(99)
    base_logits = torch.randn(
        num_rows, num_steps, vocab_size, dtype=dtype, device=device, generator=gen
    )
    hidden = torch.randn(
        num_rows * num_steps, hidden_size, dtype=dtype, device=device, generator=gen
    )
    anchor = torch.randint(0, vocab_size, (num_rows,), device=device, generator=gen)
    # Include a -1 padding row to mirror _sample_sequential_sharded.
    idx_map = torch.tensor([0, 2, 1, -1], dtype=torch.int32, device=device)[:, None]
    idx_map = idx_map.expand(num_rows, num_steps).contiguous()
    sample_pos = torch.arange(
        1, num_steps + 1, dtype=torch.int64, device=device
    ).expand(num_rows, num_steps)
    out_tokens = torch.empty((num_rows, num_steps), dtype=torch.int64, device=device)

    ran, fused_embeds = sampler.run(
        spec, base_logits, hidden, anchor, idx_map, sample_pos, out_tokens
    )
    assert ran is True

    # Reference sequential greedy chain.
    ref_tokens = torch.empty_like(out_tokens)
    ref_embeds = []
    prev = anchor
    state = None
    hidden_by_step = hidden.view(num_rows, num_steps, hidden_size)
    for step in range(num_steps):
        emb, state = spec._markov_step(prev, hidden_by_step[:, step], state)
        ref_embeds.append(emb)
        bias = model.markov_bias(emb)
        logits = (base_logits[:, step].float() + bias.float()).to(dtype)
        ref_tokens[:, step] = logits.argmax(dim=-1)
        prev = ref_tokens[:, step]
        # Verify cached logits for rows owned by this rank.
        for r in range(num_rows):
            req_slot = int(idx_map[r, step].item())
            if req_slot < 0:
                continue
            cache_row = (
                req_slot if row_mapping is None else int(row_mapping[req_slot].item())
            )
            if cache_row >= 0:
                torch.testing.assert_close(
                    spec.draft_logits.values[cache_row, step],
                    logits[r],
                    atol=0.0,
                    rtol=0.0,
                )

    assert torch.equal(out_tokens, ref_tokens)
    if use_confidence_head:
        assert fused_embeds is not None
        expected_embeds = torch.stack(ref_embeds, dim=1)
        torch.testing.assert_close(fused_embeds, expected_embeds, atol=0.0, rtol=0.0)
    else:
        assert fused_embeds is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fused_markov_probabilistic_distribution_and_cudagraph_cuda():
    """Empirical draws at temperature > 0 match exact softmax(logits / temp)."""
    device = torch.device("cuda")
    vocab_size, num_steps, rank, hidden_size = 4500, 2, 64, 32
    num_draws = 8192
    temp_val = 0.8
    dtype = torch.float32

    model = _TinyMarkovModel(vocab_size, rank, hidden_size, dtype=dtype, device=device)
    # Use small support of 8 non-negligible logits spread across multiple blocks.
    base_single = torch.full((vocab_size,), -1e4, dtype=dtype, device=device)
    hot_tokens = torch.tensor(
        [3, 17, 2047, 2048, 2049, 4095, 4096, 4499], device=device
    )
    hot_logits = torch.tensor(
        [1.2, 0.5, -0.3, 0.9, -0.8, 0.1, 1.5, -0.1], dtype=dtype, device=device
    )
    base_single[hot_tokens] = hot_logits
    # Zero markov bias so step 0 logits are exactly base_single.
    with torch.no_grad():
        model.model.markov_head.markov_w2.weight.zero_()

    # Batch of 128 requests drawn over 64 distinct positions = 8192 independent samples.
    batch_size = 128
    temperature = torch.full((batch_size,), temp_val, dtype=torch.float32, device=device)
    seeds = torch.arange(1, batch_size + 1, dtype=torch.int64, device=device)
    spec = _make_spec_stub(
        model,
        max_num_reqs=batch_size,
        num_steps=num_steps,
        vocab_size=vocab_size,
        temperature=temperature,
        seeds=seeds,
        cache_dtype=dtype,
        device=device,
        use_confidence_head=True,
    )
    sampler = FusedMarkovChainSampler.maybe_create(spec)
    assert sampler is not None

    base_logits = base_single.view(1, 1, vocab_size).expand(
        batch_size, num_steps, vocab_size
    ).contiguous()
    hidden = torch.zeros(batch_size * num_steps, hidden_size, dtype=dtype, device=device)
    anchor = torch.zeros(batch_size, dtype=torch.int64, device=device)
    idx_map = (
        torch.arange(batch_size, dtype=torch.int32, device=device)[:, None]
        .expand(batch_size, num_steps)
        .contiguous()
    )
    out_tokens = torch.empty((batch_size, num_steps), dtype=torch.int64, device=device)
    sample_pos = torch.ones((batch_size, num_steps), dtype=torch.int64, device=device)

    counts = torch.zeros(vocab_size, dtype=torch.int64, device=device)
    for round_idx in range(num_draws // batch_size):
        sample_pos.fill_(round_idx + 1)
        ran, _ = sampler.run(
            spec, base_logits, hidden, anchor, idx_map, sample_pos, out_tokens
        )
        assert ran is True
        counts.scatter_add_(
            0, out_tokens[:, 0], torch.ones(batch_size, dtype=torch.int64, device=device)
        )

    empirical = counts[hot_tokens].float() / num_draws
    expected = torch.softmax(hot_logits / temp_val, dim=0)
    # Total variation distance well below 0.03 for 8192 draws over 8 outcomes.
    tv_dist = 0.5 * (empirical - expected).abs().sum().item()
    assert tv_dist < 0.03, f"TV distance too large: {tv_dist}"
    assert int(counts.sum().item()) == num_draws
    assert int(counts[hot_tokens].sum().item()) == num_draws

    # Verify CUDA graph capture and replay.
    sample_pos.fill_(1000)
    out_ref = torch.empty_like(out_tokens)
    ran, _ = sampler.run(
        spec, base_logits, hidden, anchor, idx_map, sample_pos, out_ref
    )
    assert ran is True

    out_cg = torch.empty_like(out_tokens)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampler.run(spec, base_logits, hidden, anchor, idx_map, sample_pos, out_cg)
    graph.replay()
    assert torch.equal(out_cg, out_ref)
