# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for hybrid probabilistic MTP + one-hot prompt lookup verification
and probabilistic top_k_first verification."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.sample.top_k_first import (
    select_top_k_soft_capped,
    verify_top_k,
)
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.gemma4.prompt_lookup import (
    Gemma4PromptLookupSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    MultiModuleMTPSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    StandaloneARSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)
from vllm.v1.worker.gpu.spec_decode.xpress.speculator import XPressSpeculator

cuda_only = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for Triton hybrid verification kernels",
)


def test_supports_draft_logits_lse_policy():
    """Only speculators whose every draft-logits write goes through
    sample_draft (without watermarking) opt into DraftLogitsCache.logsumexp."""
    assert not DraftModelSpeculator.supports_draft_logits_lse(
        SimpleNamespace(draft_watermarker=None)
    )
    assert TargetDependentARSpeculator.supports_draft_logits_lse(
        SimpleNamespace(draft_watermarker=None)
    )
    assert not TargetDependentARSpeculator.supports_draft_logits_lse(
        SimpleNamespace(draft_watermarker=object())
    )

    for cls in (DSparkSpeculator, DFlash2Speculator, XPressSpeculator):
        inst = object.__new__(cls)
        inst.draft_watermarker = None
        assert not inst.supports_draft_logits_lse()

    for cls in (
        Gemma4Speculator,
        Gemma4PromptLookupSpeculator,
        MultiModuleMTPSpeculator,
        StandaloneARSpeculator,
        DFlashSpeculator,
    ):
        inst = object.__new__(cls)
        inst.draft_watermarker = None
        assert inst.supports_draft_logits_lse()
        inst.draft_watermarker = object()
        assert not inst.supports_draft_logits_lse()


@cuda_only
def test_gumbel_sample_caches_lse_and_isolates_skipped_rows():
    """gumbel_sample caches exact logsumexp(logits / temp), respects
    row_mapping, and ignores -1 skipped rows."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    max_reqs = 16
    m_steps = 9
    vocab_size = 65536
    cache = DraftLogitsCache(
        max_reqs, m_steps, vocab_size, dtype=torch.bfloat16, fill=0.0, device=device
    )
    cache.logsumexp.fill_(-999.0)

    idx_map = torch.tensor([2, -1, 7, 11], dtype=torch.int64, device=device)
    temp = torch.full((max_reqs,), 1.0, dtype=torch.float32, device=device)
    temp[2] = 0.8
    temp[7] = 1.0
    temp[11] = 1.25
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device) + 42
    pos = torch.tensor([10, 11, 12, 13], dtype=torch.int64, device=device)

    for step in (0, 4, 8):
        logits = (torch.randn(4, vocab_size, device=device) * 3.0).to(torch.bfloat16)
        col = torch.tensor(step, dtype=torch.int32, device=device)
        gumbel_sample(
            logits,
            idx_map,
            temp,
            seeds,
            pos,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache.values,
            logits_cache_col=col,
            logits_cache_lse=cache.logsumexp,
        )
        for bi, r in ((0, 2), (2, 7), (3, 11)):
            ref_lse = torch.logsumexp(logits[bi].float() / temp[r].item(), dim=-1)
            assert abs(ref_lse.item() - cache.logsumexp[r, step].item()) < 1e-4
            assert torch.equal(cache.values[r, step], logits[bi])
    assert (cache.logsumexp[0] == -999.0).all()

    # Sharded row_mapping routes writes only to local rows (>= 0).
    sharded_vals = torch.zeros(
        (4, m_steps, vocab_size), dtype=torch.bfloat16, device=device
    )
    sharded_lse = torch.full((4, m_steps), -999.0, dtype=torch.float32, device=device)
    row_mapping = torch.full((max_reqs,), -1, dtype=torch.int32, device=device)
    row_mapping[2] = 1
    row_mapping[11] = 3
    logits = (torch.randn(4, vocab_size, device=device) * 2.0).to(torch.bfloat16)
    gumbel_sample(
        logits,
        idx_map,
        temp,
        seeds,
        pos,
        apply_temperature=True,
        is_drafting=True,
        logits_cache=sharded_vals,
        logits_cache_col=torch.tensor(2, dtype=torch.int32, device=device),
        logits_cache_row_mapping=row_mapping,
        logits_cache_lse=sharded_lse,
    )
    for bi, req_id, local_row in ((0, 2, 1), (3, 11, 3)):
        ref_lse = torch.logsumexp(logits[bi].float() / temp[req_id].item(), dim=-1)
        assert abs(ref_lse.item() - sharded_lse[local_row, 2].item()) < 1e-4
    assert (sharded_lse[0] == -999.0).all()
    assert (sharded_lse[2] == -999.0).all()


@cuda_only
def test_verify_top_k_matches_full_rejection_hybrid_prob_and_lookup():
    """verify_top_k matches full-vocab rejection_sample bit-for-bit across
    probabilistic MTP slots (0..M-1), one-hot lookup slots (M..K-1), -1
    placeholders, bonus tokens, and diverse temperatures."""
    device = torch.device("cuda")
    torch.manual_seed(777)
    max_reqs = 32
    num_reqs = 24
    m_steps = 9
    k_total = 15
    vocab_size = 65536
    soft_cap = 30.0

    cache = DraftLogitsCache(
        max_reqs, m_steps, vocab_size, dtype=torch.bfloat16, fill=0.0, device=device
    )

    idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
    temp = torch.full((max_reqs,), 1.0, dtype=torch.float32, device=device)
    for r in range(num_reqs):
        temp[r] = [0.7, 1.0, 1.25][r % 3]
    top_k = torch.full((max_reqs,), 64, dtype=torch.int32, device=device)
    top_p = torch.full((max_reqs,), 0.9, dtype=torch.float32, device=device)
    seeds = torch.arange(max_reqs, dtype=torch.int64, device=device) * 13 + 99

    num_logits = num_reqs * (k_total + 1)
    cu_num_logits = torch.arange(
        0, num_logits + 1, k_total + 1, dtype=torch.int32, device=device
    )
    expanded_idx = idx_mapping.repeat_interleave(k_total + 1)
    expanded_local_pos = torch.arange(
        k_total + 1, dtype=torch.int32, device=device
    ).repeat(num_reqs)
    pos = torch.arange(100, 100 + k_total + 1, dtype=torch.int64, device=device).repeat(
        num_reqs
    )

    raw_target = (torch.randn(num_logits, vocab_size, device=device) * 1.5).to(
        torch.bfloat16
    )
    hot_tokens = torch.randint(0, vocab_size, (num_logits, 8), device=device)
    for j in range(8):
        raw_target[torch.arange(num_logits, device=device), hot_tokens[:, j]] = (
            12.0 - 1.2 * j
        )

    draft_sampled = torch.full((num_logits,), -1, dtype=torch.int64, device=device)
    for r in range(num_reqs):
        base = r * (k_total + 1)
        draft_sampled[base] = hot_tokens[base, 0]
        for s in range(m_steps):
            d_logits = raw_target[base + s].clone()
            if r % 4 == 0:
                d_logits = d_logits + (torch.randn_like(d_logits) * 2.0).to(
                    torch.bfloat16
                )
            tok = gumbel_sample(
                d_logits.unsqueeze(0),
                torch.tensor([r], dtype=torch.int64, device=device),
                temp,
                seeds,
                torch.tensor([100 + s], dtype=torch.int64, device=device),
                apply_temperature=True,
                is_drafting=True,
                logits_cache=cache.values,
                logits_cache_col=torch.tensor(s, dtype=torch.int32, device=device),
                logits_cache_lse=cache.logsumexp,
            )
            draft_sampled[base + s + 1] = tok[0]
        for s in range(m_steps, k_total):
            if r % 5 == 0 and s >= m_steps + 2:
                draft_sampled[base + s + 1] = -1
            elif r % 3 == 0:
                draft_sampled[base + s + 1] = hot_tokens[base + s, 0]
            else:
                draft_sampled[base + s + 1] = hot_tokens[base + s, (s - m_steps) % 4]

    tk_logits, tk_ids = select_top_k_soft_capped(
        raw_target, expanded_idx, top_k, top_p, temp, soft_cap
    )
    sampled_tk, num_tk = verify_top_k(
        tk_logits,
        tk_ids,
        draft_sampled,
        pos,
        expanded_idx,
        cu_num_logits,
        idx_mapping,
        temp,
        seeds,
        k_total,
        use_fp64=False,
        draft_logits_cache=cache,
    )

    full_processed = torch.full(
        (num_logits, vocab_size), float("-inf"), dtype=torch.float32, device=device
    )
    full_processed.scatter_(1, tk_ids, tk_logits)
    sampled_full, num_full = rejection_sample(
        full_processed,
        cache,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx,
        expanded_local_pos,
        temp,
        seeds,
        k_total,
        use_fp64=False,
        skip_masked_vocab_blocks=True,
    )

    assert torch.equal(num_tk, num_full)
    for r in range(num_reqs):
        n = int(num_tk[r].item())
        assert torch.equal(sampled_tk[r, :n], sampled_full[r, :n])

    counts = num_tk.tolist()
    assert any(c <= m_steps for c in counts)
    assert any(c > m_steps for c in counts)

    # Full-vocab block verification also handles num_draft_logit_steps < k_total
    # cleanly without out-of-bounds draft-logit indexing.
    sampled_blk, num_blk = rejection_sample(
        full_processed,
        cache,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx,
        expanded_local_pos,
        temp,
        seeds,
        k_total,
        use_fp64=False,
        use_block_verification=True,
        skip_masked_vocab_blocks=True,
    )
    assert ((num_blk >= 1) & (num_blk <= k_total + 1)).all()
    for r in range(num_reqs):
        n = int(num_blk[r].item())
        assert (sampled_blk[r, :n] >= 0).all()


@cuda_only
def test_hybrid_prob_and_lookup_statistical_lossless_parity():
    """Empirical marginal distribution of both the probabilistic slot (0) and
    the one-hot lookup extension slot (1) matches the exact target top-k/top-p
    distribution."""
    device = torch.device("cuda")
    torch.manual_seed(2026)
    n_trials = 48000
    vocab_size = 4096
    m_steps = 1
    k_total = 2
    soft_cap = 30.0

    raw_t = torch.full((vocab_size,), -20.0, dtype=torch.bfloat16, device=device)
    t_vals = torch.tensor(
        [6.0, 5.4, 5.0, 4.6, 4.2, 3.8, 3.4, 3.0, 2.5, 2.0, 1.5, 1.0], device=device
    )
    raw_t[:12] = t_vals.to(torch.bfloat16)

    tk_l, tk_i = select_top_k_soft_capped(
        raw_t.unsqueeze(0),
        torch.zeros(1, dtype=torch.int64, device=device),
        torch.tensor([64], dtype=torch.int32, device=device),
        torch.tensor([0.9], dtype=torch.float32, device=device),
        torch.tensor([1.0], dtype=torch.float32, device=device),
        soft_cap,
    )
    p_exact = torch.zeros(vocab_size, dtype=torch.float64, device=device)
    p_exact.scatter_(0, tk_i[0], F.softmax(tk_l[0].double(), dim=-1))

    d_logits = torch.full((vocab_size,), -20.0, dtype=torch.bfloat16, device=device)
    d_vals = torch.tensor(
        [4.5, 6.2, 5.5, 3.2, 4.8, 3.0, 2.5, 4.0, 3.5, 2.0, 1.0, 5.0], device=device
    )
    d_logits[:12] = d_vals.to(torch.bfloat16)
    d_lse = torch.logsumexp(d_logits.float(), dim=-1)
    q_probs = F.softmax(d_logits.float(), dim=-1)

    bs = 4000
    cache = DraftLogitsCache(
        bs, m_steps, vocab_size, dtype=torch.bfloat16, fill=0.0, device=device
    )
    cache.values[:, 0, :] = d_logits.unsqueeze(0)
    cache.logsumexp[:, 0] = d_lse

    idx_mapping = torch.arange(bs, dtype=torch.int64, device=device)
    temp = torch.ones(bs, dtype=torch.float32, device=device)
    cu_num_logits = torch.arange(
        0, bs * (k_total + 1) + 1, k_total + 1, dtype=torch.int32, device=device
    )
    exp_idx = idx_mapping.repeat_interleave(k_total + 1)
    tk_l_b = tk_l.expand(bs * (k_total + 1), -1).contiguous()
    tk_i_b = tk_i.expand(bs * (k_total + 1), -1).contiguous()

    hist_slot0 = torch.zeros(vocab_size, dtype=torch.int64, device=device)
    hist_slot1 = torch.zeros(vocab_size, dtype=torch.int64, device=device)
    slot1_count = 0

    for rnd in range(n_trials // bs):
        seeds = torch.arange(bs, dtype=torch.int64, device=device) + rnd * bs + 10000
        pos = torch.arange(
            500 + rnd * (k_total + 1),
            500 + (rnd + 1) * (k_total + 1),
            dtype=torch.int64,
            device=device,
        ).repeat(bs)
        d0 = torch.multinomial(q_probs, num_samples=bs, replacement=True)
        draft_sampled = torch.zeros(
            bs * (k_total + 1), dtype=torch.int64, device=device
        )
        draft_sampled[1::3] = d0
        draft_sampled[2::3] = 1
        sampled, num_sampled = verify_top_k(
            tk_l_b,
            tk_i_b,
            draft_sampled,
            pos,
            exp_idx,
            cu_num_logits,
            idx_mapping,
            temp,
            seeds,
            k_total,
            use_fp64=False,
            draft_logits_cache=cache,
        )
        hist_slot0.scatter_add_(
            0, sampled[:, 0], torch.ones(bs, dtype=torch.int64, device=device)
        )
        m1 = num_sampled >= 2
        s1_toks = sampled[m1, 1]
        hist_slot1.scatter_add_(0, s1_toks, torch.ones_like(s1_toks))
        slot1_count += int(m1.sum().item())

    emp0 = hist_slot0.double() / n_trials
    emp1 = hist_slot1.double() / max(1, slot1_count)
    tv0 = 0.5 * (emp0 - p_exact).abs().sum().item()
    tv1 = 0.5 * (emp1 - p_exact).abs().sum().item()
    assert tv0 < 0.012
    assert tv1 < 0.015
