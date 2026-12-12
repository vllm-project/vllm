# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Spec-decode verification without full-vocabulary logits.

The target model must opt in explicitly (`SpecDecodeVerifier`); a model that
merely has `get_top_tokens` keeps the stock path. The fast paths refuse any
batch that reads or changes the logits (logprobs, logprob_token_ids, logits
processing, NaN counting, sampling masks, watermarks, adaptive or FLy
verification, trace replay). `greedy_verify` equals the stock greedy rejection
sampler (GPU).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.verifier import (
    SpecDecodeVerifier,
    get_spec_decode_verifier,
)

K = 3


class _Verifier(SpecDecodeVerifier):
    pass


def _sampler(num_reqs, temperature=0.0, logprobs_dims=None):
    return SimpleNamespace(
        compute_nans=False,
        return_sampling_mask=False,
        use_fp64_gumbel=False,
        trace_replay_state=None,
        needs_logits_processing=np.zeros(num_reqs, dtype=bool),
        get_logprobs_dims=lambda idx: logprobs_dims,
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(
                np=np.full(num_reqs, temperature, dtype=np.float32)
            )
        ),
    )


def _rejection_sampler(sampler):
    rs = object.__new__(RejectionSampler)
    rs.sampler = sampler
    rs.num_speculative_steps = K
    rs.enable_adaptive_verification = False
    rs.synthetic_conditional_rates = None
    rs.use_block_verification = False
    rs.fly_window_size = 0
    rs.watermark_key = None
    return rs


def _batch(num_reqs, logits_per_req=K + 1):
    return SimpleNamespace(
        num_reqs=num_reqs,
        idx_mapping_np=np.arange(num_reqs, dtype=np.int32),
        cu_num_logits_np=np.arange(num_reqs + 1) * logits_per_req,
    )


def test_verifier_requires_explicit_opt_in():
    # MTP drafters and other models define get_top_tokens / verify_sampled for
    # their own use; that alone must not switch the target's verification.
    class HasMethods:
        def get_top_tokens(self, h):
            return h

        def verify_sampled(self, *a, **k):
            return None

    assert get_spec_decode_verifier(HasMethods()) is None
    assert get_spec_decode_verifier(None) is None
    v = _Verifier()
    assert get_spec_decode_verifier(v) is v
    # Defaults cover nothing.
    assert v.verify_greedy(torch.zeros(1)) is None
    assert v.verify_sampled(torch.zeros(1), K) is None


def test_no_verifier_keeps_stock_path():
    rs = _rejection_sampler(_sampler(2))
    assert not rs.can_verify_greedy(None, _batch(2))
    assert not rs.can_verify_sharded(None, _batch(2))


def test_greedy_and_sharded_gates():
    v = _Verifier()
    rs = _rejection_sampler(_sampler(2, temperature=0.0))
    assert rs.can_verify_greedy(v, _batch(2))
    assert rs.can_verify_sharded(v, _batch(2))
    # Temperature > 0: only the sharded (sampled) path.
    rs = _rejection_sampler(_sampler(2, temperature=1.0))
    assert not rs.can_verify_greedy(v, _batch(2))
    assert rs.can_verify_sharded(v, _batch(2))
    # Non-uniform drafts (not a decode batch): no sharded verify.
    batch = _batch(2)
    batch.cu_num_logits_np = np.array([0, 4, 6])
    assert not rs.can_verify_sharded(v, batch)
    # Empty batch.
    assert not rs.can_verify_greedy(v, _batch(0))


@pytest.mark.parametrize(
    "mutate",
    [
        lambda rs: setattr(rs.sampler, "compute_nans", True),
        lambda rs: setattr(rs.sampler, "return_sampling_mask", True),
        lambda rs: setattr(rs.sampler, "trace_replay_state", object()),
        lambda rs: rs.sampler.needs_logits_processing.__setitem__(1, True),
        lambda rs: setattr(rs.sampler, "get_logprobs_dims", lambda idx: (0, 2)),
        lambda rs: setattr(rs.sampler, "get_logprobs_dims", lambda idx: (5, 0)),
        lambda rs: setattr(rs, "watermark_key", 7),
        lambda rs: setattr(rs, "enable_adaptive_verification", True),
        lambda rs: setattr(rs, "fly_window_size", 2),
    ],
)
def test_fast_paths_refuse_logits_readers(mutate):
    v = _Verifier()
    rs = _rejection_sampler(_sampler(2))
    mutate(rs)
    assert not rs.can_verify_greedy(v, _batch(2))
    assert not rs.can_verify_sharded(v, _batch(2))


def test_sharded_refuses_fp64_draws():
    rs = _rejection_sampler(_sampler(2, temperature=1.0))
    rs.sampler.use_fp64_gumbel = True
    assert not rs.can_verify_sharded(_Verifier(), _batch(2))


def test_verify_sharded_passes_through_none():
    class Declines(SpecDecodeVerifier):
        def verify_sampled(self, hidden_states, num_speculative_steps, **kw):
            assert num_speculative_steps == K
            return None

    rs = _rejection_sampler(_sampler(2, temperature=1.0))
    rs.sampler.req_states = SimpleNamespace(prefill_len=SimpleNamespace(gpu=None))
    rs.sampler.sampling_states.temperature.gpu = None
    rs.sampler.sampling_states.seeds = SimpleNamespace(gpu=None)
    batch = SimpleNamespace(
        input_ids=None,
        positions=None,
        logits_indices=None,
        expanded_local_pos=None,
        idx_mapping=None,
        seq_lens=None,
    )
    assert rs.verify_sharded(Declines(), torch.zeros(1), batch, None) is None
    # Remapped draft-logit rows: declined before the model is called.
    remapped = SimpleNamespace(row_mapping=torch.zeros(1), values=None)
    assert rs.verify_sharded(_Verifier(), torch.zeros(1), batch, remapped) is None


def test_prepare_draft_logits_defaults_to_noop():
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

    assert BaseSpeculator.prepare_draft_logits(object(), torch.zeros(1)) is None

    calls = []
    model = SimpleNamespace(
        shards_draft_logits=True,
        gather_draft_logits=lambda values, idx: calls.append((values, idx)),
    )
    spec = object.__new__(DSparkSpeculator)
    spec.model = model
    spec.draft_logits = SimpleNamespace(row_mapping=None, values="cache")
    spec.prepare_draft_logits("idx")
    assert calls == [("cache", "idx")]
    # Not sharded, batch-sharded cache, or greedy drafts: untouched.
    calls.clear()
    model.shards_draft_logits = False
    spec.prepare_draft_logits("idx")
    model.shards_draft_logits = True
    spec.draft_logits = SimpleNamespace(row_mapping=torch.zeros(1), values="c")
    spec.prepare_draft_logits("idx")
    spec.draft_logits = None
    spec.prepare_draft_logits("idx")
    assert calls == []


def test_store_output_skips_in_place_copies():
    from vllm.v1.worker.gpu.cudagraph_utils import store_output

    dst = torch.zeros(4, 3)
    store_output(dst[:2], dst[:2])  # same memory: nothing to copy
    src = torch.ones(2, 3)
    store_output(dst[:2], src)
    assert torch.equal(dst[:2], src) and torch.equal(dst[2:], torch.zeros(2, 3))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("synthetic", [False, True])
def test_greedy_verify_matches_stock_rejection_sampler(synthetic):
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
        gather_draft_sampled,
    )
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        greedy_verify,
        rejection_sample,
    )

    device = torch.device("cuda")
    torch.manual_seed(0)
    num_reqs, vocab = 6, 4096
    num_logits = num_reqs * (K + 1)
    logits = torch.randn(num_logits, vocab, device=device)
    target_argmax = logits.argmax(-1)
    # Drafts: the target argmax with a few mismatches, so lengths vary.
    input_ids = target_argmax.roll(1).to(torch.int32).clone()
    flip = torch.rand(num_logits, device=device) < 0.3
    input_ids[flip] = (input_ids[flip] + 1) % vocab
    positions = torch.arange(num_logits, device=device, dtype=torch.int64) + 100
    logits_indices = torch.arange(num_logits, device=device, dtype=torch.int64)
    cu_num_logits = torch.arange(num_reqs + 1, device=device, dtype=torch.int32) * (
        K + 1
    )
    idx_mapping = torch.arange(num_reqs, device=device, dtype=torch.int32)
    expanded_idx_mapping = idx_mapping.repeat_interleave(K + 1)
    expanded_local_pos = torch.arange(K + 1, device=device, dtype=torch.int32).repeat(
        num_reqs
    )
    # Request 1 is still chunked-prefilling; request 2's drafts are placeholders.
    prefill_len = torch.full((num_reqs,), 50, device=device, dtype=torch.int32)
    prefill_len[1] = 10_000
    prefill_len[2] = 110
    seq_lens = positions.view(num_reqs, K + 1)[:, -1].to(torch.int32) + 1
    temperature = torch.zeros(num_reqs, device=device)
    seeds = torch.arange(num_reqs, device=device, dtype=torch.int64) + 1234
    rates = (
        torch.tensor([0.9, 0.6, 0.3], device=device, dtype=torch.float32)
        if synthetic
        else None
    )

    draft_sampled, pos = gather_draft_sampled(
        input_ids,
        positions,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        prefill_len,
    )
    ref, ref_num = rejection_sample(
        logits,
        None,
        draft_sampled,
        cu_num_logits,
        pos,
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        temperature,
        seeds,
        K,
        rates,
    )
    ref_num, ref_rej = get_num_sampled_and_rejected(
        ref_num, seq_lens, cu_num_logits, idx_mapping, prefill_len
    )
    got, got_num, got_rej = greedy_verify(
        target_argmax,
        input_ids,
        positions,
        logits_indices,
        expanded_local_pos,
        cu_num_logits,
        idx_mapping,
        seq_lens,
        prefill_len,
        seeds,
        K,
        rates,
    )
    assert torch.equal(got_num, ref_num)
    assert torch.equal(got_rej, ref_rej)
    for r in range(num_reqs):
        n = int(ref_num[r])
        assert torch.equal(got[r, :n], ref[r, :n])
