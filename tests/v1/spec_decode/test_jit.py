# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for just-in-time speculative decoding."""

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.jit.regression import OnlineKernelRidge


@pytest.mark.parametrize("prompt_len", [1, 2, 7])
def test_online_predictions_match_refit(prompt_len: int):
    """Compare against a fresh solve after each independent FIFO eviction."""
    rng = torch.Generator().manual_seed(42)

    def rows(n):
        return torch.randn(n, 8, generator=rng, dtype=torch.float64)

    fit = OnlineKernelRidge(12, 8, torch.device("cpu"))
    h, e = rows(prompt_len), rows(prompt_len)
    fit.fit(h, e)
    accepted = list(zip(fit.features(h[:-1], e[1:]), h[1:]))
    rejected = []

    for k, keep in [(4, 1), (3, 3), (1, 1), (5, 2), (6, 6), (4, 2)] * 6:
        z, t = fit.features(rows(k), rows(k)), rows(k)
        fit.update(z, t, torch.arange(k) < keep)
        accepted = (accepted + list(zip(z[:keep], t[:keep])))[-6:]
        rejected = (rejected + list(zip(z[keep:], t[keep:])))[len(accepted) - 12 :]
        x, y = map(torch.stack, zip(*(accepted + rejected)))
        query, embed = rows(1), rows(1)
        gram = fit.kernel(x, x) + 100 * torch.eye(len(x), dtype=x.dtype)
        expected = fit.kernel(fit.features(query, embed), x) @ torch.linalg.solve(
            gram, y
        )
        torch.testing.assert_close(
            fit.predict(query, embed), expected, rtol=1e-10, atol=1e-12
        )


def test_jit_invalid_options():
    from vllm.config import SpeculativeConfig

    for options in ({"budget": 7}, {"budget": 8.5}, {"unknown": 1}):
        with pytest.raises(ValueError, match="JIT"):
            SpeculativeConfig(
                method="jit", num_speculative_tokens=3, speculator_options=options
            )


@pytest.fixture
def jit_inputs():
    from tests.config_utils import create_test_vllm_config
    from vllm.config import SchedulerConfig, SpeculativeConfig
    from vllm.v1.worker.gpu.spec_decode.jit.speculator import JITSpeculator

    device = torch.device("cpu")
    config = create_test_vllm_config(
        scheduler_config=SchedulerConfig.default_factory(max_num_seqs=2),
    )
    config.speculative_config = SpeculativeConfig(
        method="jit", num_speculative_tokens=2, speculator_options={"budget": 8}
    )
    drafter = JITSpeculator(config, device)
    rng = torch.Generator().manual_seed(42)
    h = torch.randn(8, 256, generator=rng)
    vocab = torch.randn(32, 256, generator=rng)

    class Target(torch.nn.Module):
        def embed_input_ids(self, ids):
            return vocab[ids]

        def compute_logits(self, hidden):
            return hidden @ vocab.T

    drafter.bind_target_model(Target())
    return drafter, h, vocab


def test_jit_chunked_prefill_and_rejection(jit_inputs):
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    device = torch.device("cpu")
    drafter, h, vocab = jit_inputs

    def step(start, end, rejected=0):
        batch = InputBatch.make_dummy(1, end - start, InputBuffers(1, 8, device))
        batch.input_ids.copy_(torch.arange(start, end))
        batch.prefill_len_np[0] = 5
        batch.num_computed_prefill_tokens_np[0] = min(5, start)
        return drafter.propose(
            batch,
            {},
            {},
            h[start:end],
            None,
            torch.ones(1, dtype=torch.int32),
            torch.tensor([rejected], dtype=torch.int32),
            torch.tensor([[end]]),
            torch.zeros(1, 1),
            torch.zeros(1),
            torch.zeros(1),
        )

    prompt = step(0, 5)
    drafts = step(5, 8, rejected=2)
    reference = OnlineKernelRidge(8, 256, device)
    reference.fit(h[:5], vocab[:5])
    reference.update(
        reference.features(h[4:7], vocab[5:8]), h[5:8], torch.arange(3) < 1
    )
    pred = reference.predict(h[5:6], vocab[8:9])
    assert drafts[0, 0] == (pred @ vocab.T).argmax()
    drafter.reset_state()
    step(0, 2)
    assert torch.equal(step(2, 5), prompt)
    assert torch.equal(step(5, 8, rejected=2), drafts)


def test_jit_slot_reuse_and_reordering(jit_inputs):
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    drafter, h, _ = jit_inputs
    batch = InputBatch.make_dummy(2, 8, InputBuffers(2, 8, torch.device("cpu")))
    batch.input_ids.copy_(torch.arange(8))
    tokens = torch.tensor([[11], [12]])
    zero = torch.zeros(2, dtype=torch.int32)

    def propose(hidden):
        return drafter.propose(
            batch,
            {},
            {},
            hidden,
            None,
            zero + 1,
            zero,
            tokens,
            torch.zeros(1, 2),
            zero.float(),
            zero.long(),
        )

    reference = propose(h)
    assert not torch.equal(reference[0], reference[1])
    for slot in range(2):
        drafter.add_request(
            slot,
            NewRequestData(
                req_id=f"new-{slot}",
                prompt_token_ids=[1, 2, 3, 4],
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                packed_block_ids=(),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=[1, 2, 3, 4],
            ),
        )
    batch.idx_mapping_np[:] = [1, 0]
    batch.idx_mapping.copy_(torch.tensor([1, 0]))
    batch.input_ids.copy_(torch.arange(8).roll(4))
    assert torch.equal(propose(h.roll(4, dims=0)), reference.flip(0))
