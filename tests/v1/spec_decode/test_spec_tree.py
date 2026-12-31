# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for tree verify inputs and the tree rejection sampler."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.spec_tree import SpecTreeInputs
from vllm.v1.worker.gpu.spec_decode.tree_rejection_sampler import (
    TreeRejectionSampler,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = current_platform.device_type


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="triton kernel")
def test_spec_tree_inputs_move_positions_to_depth():
    """Verify rows sit at their tree depth; rows past the verify, bad parents,
    prefills, padded rows, requests that verify as chains and dummy batches (as
    CUDA graphs capture them) stay a chain."""
    device = torch.device(DEVICE)
    parents_by_req = torch.full((4, 4), -7, dtype=torch.int32, device=device)
    parents_by_req[2] = torch.tensor([-1, 0, 0, 1])
    parents_by_req[0] = torch.tensor([-1, 0, 5, 1])
    buffers = InputBuffers(max_num_reqs=4, max_num_tokens=16, device=device)
    tree = SpecTreeInputs(*parents_by_req.shape, device)
    buffers.spec_tree_chain = tree.chain
    # Request state 2 verifies 4 rows, then a 5-token prefill chunk (1 logit),
    # then request state 0 verifies 4 rows; one padded row.
    chain_positions = [10, 11, 12, 13, 0, 1, 2, 3, 4, 20, 21, 22, 23]
    positions = torch.tensor(chain_positions, device=device)
    batch = SimpleNamespace(
        num_reqs=3,
        num_reqs_after_padding=4,
        num_draft_tokens=6,
        positions=positions,
        idx_mapping=torch.tensor([2, 1, 0, 0], device=device),
        query_start_loc=torch.tensor([0, 4, 9, 13, 13], device=device),
        cu_num_logits=torch.tensor([0, 4, 5, 9, 9], device=device),
        spec_tree_parents=None,
    )
    tree.gather_parents(parents_by_req, batch, dummy=False)
    assert positions.tolist() == [10, 11, 11, 12, 0, 1, 2, 3, 4, 20, 21, 22, 22]
    assert batch.spec_tree_parents.tolist() == [
        [-1, 0, 0, 1],
        [-1, 0, 1, 2],
        [-1, 0, 1, 1],
        [-1, 0, 1, 2],
    ]
    tree.add_request(2, SamplingParams(presence_penalty=1.0))
    positions.copy_(torch.tensor(chain_positions))
    tree.gather_parents(parents_by_req, batch, dummy=False)
    assert positions.tolist()[:4] == chain_positions[:4]
    assert batch.spec_tree_parents[0].tolist() == [-1, 0, 1, 2]
    tree.gather_parents(parents_by_req, batch, dummy=True)
    assert batch.spec_tree_parents.tolist() == [[-1, 0, 1, 2]] * 4
    dummy = InputBatch.make_dummy(3, 12, buffers)
    assert dummy.spec_tree_parents is not None
    assert dummy.spec_tree_parents.tolist() == [[-1, 0, 1, 2]] * 3


def test_tree_verify_samples_like_nonspec_decoding():
    """A tree verify accepts, from the root, the child whose draft is its
    parent's sample, and each output token is the one non-speculative decoding
    samples at that position. So seeded requests reproduce non-speculative
    output and logprobs, whatever the temperature."""
    device = torch.device(DEVICE)
    vocab_size, req = 64, 1
    req_states = RequestState(
        max_num_reqs=2,
        max_model_len=64,
        max_num_batched_tokens=16,
        num_speculative_steps=3,
        vocab_size=vocab_size,
        device=device,
    )
    req_states.prefill_len.np[:] = 8
    req_states.prefill_len.copy_to_uva()
    sampler = Sampler(
        vllm_config=SimpleNamespace(reasoning_config=None, speculative_config=None),
        max_num_reqs=2,
        vocab_size=vocab_size,
        device=device,
        req_states=req_states,
    )
    sampler.add_request(req, SamplingParams(temperature=1.0, seed=7, logprobs=2))
    sampler.apply_staged_writes()
    logits = torch.randn(
        4, vocab_size, device=device, generator=torch.Generator(device).manual_seed(0)
    )

    def nonspec_sample(row: int, pos: int):
        i32 = dict(dtype=torch.int32, device=device)
        batch = SimpleNamespace(
            num_reqs=1,
            idx_mapping=torch.tensor([req], **i32),
            idx_mapping_np=np.array([req], dtype=np.int32),
            expanded_idx_mapping=torch.tensor([req], **i32),
            expanded_local_pos=torch.tensor([0], **i32),
            cu_num_logits=torch.tensor([0, 1], **i32),
            cu_num_logits_np=np.array([0, 1], dtype=np.int32),
            positions=torch.tensor([pos], device=device),
            logits_indices=torch.tensor([0], device=device),
            input_ids=torch.tensor([0], **i32),
            seq_lens=torch.tensor([pos + 1], **i32),
            seq_lens_cpu_upper_bound=torch.tensor([pos + 1], dtype=torch.int32),
        )
        return sampler(logits[row : row + 1], batch)

    # Rows 1 and 2 are children of the root, row 3 is row 2's child: depths
    # 0, 1, 1, 2 at positions 10, 11, 11, 12.
    nonspec = [nonspec_sample(0, 10), nonspec_sample(2, 11), nonspec_sample(3, 12)]
    expected = [int(out.sampled_token_ids) for out in nonspec]
    drafts = [0, (expected[0] + 1) % vocab_size, expected[0], expected[1]]

    parents_by_req = torch.arange(-1, 3, dtype=torch.int32, device=device).repeat(2, 1)
    parents_by_req[req] = torch.tensor([-1, 0, 0, 2])
    tree = SpecTreeInputs(*parents_by_req.shape, device)
    i32 = dict(dtype=torch.int32, device=device)
    batch = SimpleNamespace(
        num_reqs=1,
        num_reqs_after_padding=1,
        num_draft_tokens=3,
        idx_mapping=torch.tensor([req], **i32),
        idx_mapping_np=np.array([req], dtype=np.int32),
        expanded_idx_mapping=torch.tensor([req] * 4, **i32),
        expanded_local_pos=torch.arange(4, **i32),
        query_start_loc=torch.tensor([0, 4], **i32),
        cu_num_logits=torch.tensor([0, 4], **i32),
        cu_num_logits_np=np.array([0, 4], dtype=np.int32),
        positions=torch.arange(10, 14, device=device),
        logits_indices=torch.arange(4, device=device),
        input_ids=torch.tensor(drafts, **i32),
        seq_lens=torch.tensor([14], **i32),
        seq_lens_cpu_upper_bound=torch.tensor([14], dtype=torch.int32),
        spec_tree_parents=None,
    )
    tree.gather_parents(parents_by_req, batch, dummy=False)
    output = TreeRejectionSampler(sampler, 2, 4, device)(logits, batch)

    assert output.num_sampled.tolist() == [3]
    assert output.sampled_token_ids[0, :3].tolist() == expected
    assert batch.spec_tree_path[0, :3].tolist() == [0, 2, 3]
    logprobs = output.logprobs_tensors
    for i, out in enumerate(nonspec):
        ref = out.logprobs_tensors
        assert (
            logprobs.logprob_token_ids[i].tolist() == ref.logprob_token_ids[0].tolist()
        )
        torch.testing.assert_close(logprobs.logprobs[i], ref.logprobs[0])
