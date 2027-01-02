# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for tree verify inputs and the tree rejection sampler."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config import SpeculativeConfig
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import ChainRejectionSampler
from vllm.v1.worker.gpu.spec_decode.spec_tree import SpecTreeInputs
from vllm.v1.worker.gpu.spec_decode.tree_rejection_sampler import (
    TreeRejectionSampler,
)
from vllm.v1.worker.gpu.states import RequestState

DEVICE = current_platform.device_type
PREFILL_LEN = 8
JSON = StructuredOutputsParams(json='{"type": "object"}')
THINK_START, THINK_END = 40, 41


def _make_sampler(
    max_num_reqs: int, vocab_size: int, tree_size: int, device: torch.device
) -> Sampler:
    """A sampler whose requests have all sampled past their prefill."""
    req_states = RequestState(
        max_num_reqs=max_num_reqs,
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=tree_size - 1,
        vocab_size=vocab_size,
        device=device,
    )
    req_states.prefill_len.np[:] = PREFILL_LEN
    req_states.prefill_len.copy_to_uva()
    return Sampler(
        create_test_vllm_config(), max_num_reqs, vocab_size, device, req_states
    )


def _verify_batch(
    req_state_idxs: list[int],
    input_ids: list[list[int]],
    first_positions: list[int],
    device: torch.device,
) -> InputBatch:
    """A decode batch in which request i verifies the rows `input_ids[i]` (its
    last token, then its drafts) from position `first_positions[i]`, each row
    a logits row."""
    num_rows = np.array([len(ids) for ids in input_ids], dtype=np.int32)
    cu_num_rows = np.concatenate([[0], np.cumsum(num_rows)]).astype(np.int32)
    seq_lens = np.array(first_positions, dtype=np.int32) + num_rows
    idx_mapping = np.array(req_state_idxs, dtype=np.int32)
    num_tokens = int(cu_num_rows[-1])

    def gpu(x: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(x).to(device)

    return InputBatch(
        req_ids=[str(i) for i in req_state_idxs],
        num_reqs=len(req_state_idxs),
        num_reqs_after_padding=len(req_state_idxs),
        idx_mapping=gpu(idx_mapping),
        idx_mapping_np=idx_mapping,
        expanded_idx_mapping=gpu(np.repeat(idx_mapping, num_rows)),
        expanded_local_pos=gpu(
            np.concatenate([np.arange(n, dtype=np.int32) for n in num_rows])
        ),
        num_scheduled_tokens=num_rows,
        num_tokens=num_tokens,
        num_tokens_after_padding=num_tokens,
        num_draft_tokens=int(num_rows.sum()) - len(num_rows),
        num_draft_tokens_per_req=num_rows - 1,
        query_start_loc=gpu(cu_num_rows),
        query_start_loc_np=cu_num_rows,
        seq_lens=gpu(seq_lens),
        seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens),
        dcp_local_seq_lens=None,
        num_computed_tokens_np=seq_lens - num_rows,
        prefill_len_np=np.full(len(num_rows), PREFILL_LEN, dtype=np.int32),
        num_computed_prefill_tokens_np=np.full(
            len(num_rows), PREFILL_LEN, dtype=np.int32
        ),
        is_prefilling_np=np.zeros(len(num_rows), dtype=bool),
        has_prefill=False,
        decode_graph_eligible=True,
        input_ids=gpu(np.concatenate(input_ids).astype(np.int32)),
        positions=gpu(
            np.concatenate(
                [p + np.arange(n) for p, n in zip(first_positions, num_rows)]
            )
        ),
        is_padding=torch.zeros(num_tokens, dtype=torch.bool, device=device),
        logits_indices=torch.arange(num_tokens, device=device),
        cu_num_logits=gpu(cu_num_rows),
        cu_num_logits_np=cu_num_rows,
        has_structured_output_reqs=False,
        prompt_lens=None,
    )


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="triton kernel")
def test_spec_tree_inputs_move_positions_to_depth():
    """Verify rows sit at their tree depth; rows past the verify, bad parents,
    prefills, padded rows, requests that verify as chains and dummy batches (as
    CUDA graphs capture them) stay a chain."""
    device = torch.device(DEVICE)
    parents_by_req = torch.full((4, 4), -7, dtype=torch.int32, device=device)
    parents_by_req[2] = torch.tensor([-1, 0, 0, 1])
    parents_by_req[0] = torch.tensor([-1, 0, 5, 1])
    tree = SpecTreeInputs(*parents_by_req.shape, device)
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
    tree.add_request(2, SamplingParams(structured_outputs=JSON))
    positions.copy_(torch.tensor(chain_positions))
    tree.gather_parents(parents_by_req, batch, dummy=False)
    assert positions.tolist()[:4] == chain_positions[:4]
    assert batch.spec_tree_parents[0].tolist() == [-1, 0, 1, 2]
    tree.gather_parents(parents_by_req, batch, dummy=True)
    assert batch.spec_tree_parents.tolist() == [[-1, 0, 1, 2]] * 4


def test_tree_verify_samples_like_nonspec_decoding():
    """A tree verify accepts, from the root, the child whose draft is its
    parent's sample, and each output token is the one non-speculative decoding
    samples at that position. So seeded requests reproduce non-speculative
    output and logprobs, whatever the temperature."""
    device = torch.device(DEVICE)
    vocab_size, req = 64, 1
    sampler = _make_sampler(2, vocab_size, 4, device)
    sampler.add_request(req, SamplingParams(temperature=1.0, seed=7, logprobs=2))
    sampler.apply_staged_writes()
    logits = torch.randn(
        4, vocab_size, device=device, generator=torch.Generator(device).manual_seed(0)
    )

    def nonspec_sample(row: int, pos: int):
        batch = _verify_batch([req], [[0]], [pos], device)
        return sampler(logits[row : row + 1], batch)

    # Rows 1 and 2 are children of the root, row 3 is row 2's child: depths
    # 0, 1, 1, 2 at positions 10, 11, 11, 12.
    nonspec = [nonspec_sample(0, 10), nonspec_sample(2, 11), nonspec_sample(3, 12)]
    expected = [int(out.sampled_token_ids) for out in nonspec]
    drafts = [0, (expected[0] + 1) % vocab_size, expected[0], expected[1]]

    parents_by_req = torch.arange(-1, 3, dtype=torch.int32, device=device).repeat(2, 1)
    parents_by_req[req] = torch.tensor([-1, 0, 0, 2])
    tree = SpecTreeInputs(*parents_by_req.shape, device)
    batch = _verify_batch([req], [drafts], [10], device)
    tree.gather_parents(parents_by_req, batch, dummy=False)
    output = TreeRejectionSampler(sampler, tree)(logits, batch)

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


@pytest.mark.parametrize("seed", range(3))
def test_tree_verify_follows_the_first_matching_child(seed: int):
    """In a batch of random trees whose drafts match their parent's sample
    never (a rejection at the root), always (a full path), or in between, and
    a request without drafts: from the root, each step accepts the first child
    whose draft is its parent's sample. Outputs, path and logprobs follow it."""
    device = torch.device(DEVICE)
    rng = np.random.default_rng(seed)
    vocab_size, tree_size = 64, 8
    req_state_idxs = [3, 0, 4, 1, 2]
    match_probs = [0.0, 1.0, 0.5, 0.8, None]
    num_rows = [tree_size if p is not None else 1 for p in match_probs]
    sampler = _make_sampler(5, vocab_size, tree_size, device)
    for req in req_state_idxs:
        sampler.add_request(req, SamplingParams(temperature=0.0, logprobs=0))
    sampler.apply_staged_writes()
    logits = torch.randn(
        sum(num_rows),
        vocab_size,
        device=device,
        generator=torch.Generator(device).manual_seed(seed),
    )
    targets = logits.argmax(dim=-1).tolist()

    parents_by_req = torch.arange(-1, tree_size - 1, dtype=torch.int32).repeat(5, 1)
    input_ids, paths, starts = [], [], np.cumsum([0, *num_rows])
    for req, p, n, start in zip(req_state_idxs, match_probs, num_rows, starts):
        parents = [-1] + [int(rng.integers(i)) for i in range(1, n)]
        drafts = [0]
        for i in range(1, n):
            target = targets[start + parents[i]]
            miss = (target + int(rng.integers(1, vocab_size))) % vocab_size
            drafts.append(target if rng.random() < p else miss)
        parents_by_req[req, :n] = torch.tensor(parents)
        path = [0]
        while child := next(
            (
                i
                for i in range(1, n)
                if parents[i] == path[-1] and drafts[i] == targets[start + path[-1]]
            ),
            None,
        ):
            path.append(child)
        input_ids.append(drafts)
        paths.append(path)

    batch = _verify_batch(req_state_idxs, input_ids, [10, 20, 30, 40, 50], device)
    tree = SpecTreeInputs(5, tree_size, device)
    tree.gather_parents(parents_by_req.to(device), batch, dummy=False)
    output = TreeRejectionSampler(sampler, tree)(logits, batch)

    assert output.num_sampled.tolist() == [len(path) for path in paths]
    for i, (path, start) in enumerate(zip(paths, starts)):
        rows = [start + row for row in path]
        tokens = [targets[row] for row in rows]
        assert output.sampled_token_ids[i, : len(path)].tolist() == tokens
        assert batch.spec_tree_path[i, : len(path)].tolist() == path
        logprobs = output.logprobs_tensors.logprobs[start : start + len(path), 0]
        expected = logits[rows].log_softmax(dim=-1)[range(len(rows)), tokens]
        torch.testing.assert_close(logprobs, expected)


def test_chain_only_requests_verify_like_the_chain_sampler():
    """In a batch with a tree, a request with structured outputs verifies its
    drafts as a chain, whatever parents its speculator set, with the chain
    rejection sampler's outputs."""
    device = torch.device(DEVICE)
    vocab_size, tree_size = 64, 4
    tree_req, chain_req = 1, 0
    greedy = SamplingParams(temperature=0.0)
    # After 9, 3 is banned.
    chain_params = SamplingParams(
        temperature=0.0,
        repetition_penalty=100.0,
        _bad_words_token_ids=[[9, 3]],
        structured_outputs=JSON,
    )
    sampler = _make_sampler(2, vocab_size, tree_size, device)
    sampler.add_request(tree_req, greedy)
    sampler.add_request(chain_req, chain_params)
    sampler.apply_staged_writes()
    tree = SpecTreeInputs(2, tree_size, device)
    tree.add_request(tree_req, greedy)
    tree.add_request(chain_req, chain_params)
    parents_by_req = torch.tensor(
        [[-1, 0, 0, 1], [-1, 0, 0, 2]], dtype=torch.int32, device=device
    )

    # Rows 0-3 are the tree request's, rows 4-7 the chain request's. Left
    # alone, the chain request would sample 9 at every row, then 3.
    logits = torch.randn(
        2 * tree_size,
        vocab_size,
        device=device,
        generator=torch.Generator(device).manual_seed(0),
    )
    logits[tree_size:, 9] += 20
    logits[tree_size:, 3] += 10
    targets = logits.argmax(dim=-1).tolist()
    # The tree request accepts rows 2 and 3, its root's second child.
    tree_drafts = [0, (targets[0] + 1) % vocab_size, targets[0], targets[2]]

    # Each chain draft is the chain sampler's sample at the row before it, so
    # the chain request accepts every row.
    chain_sampler = ChainRejectionSampler(
        sampler,
        SpeculativeConfig(method="suffix", num_speculative_tokens=tree_size - 1),
        device,
    )
    chain_drafts = [0] * tree_size
    for i in range(1, tree_size + 1):
        batch = _verify_batch(
            [tree_req, chain_req], [tree_drafts, chain_drafts], [10, 20], device
        )
        expected = chain_sampler(logits, batch)
        if i < tree_size:
            chain_drafts[i] = int(expected.sampled_token_ids[1, i - 1])
    assert int(expected.num_sampled[1]) == tree_size
    # The repetition penalty drops 9 after the first row, and the bad word
    # drops 3 right after 9.
    assert int(expected.sampled_token_ids[1, 0]) == 9
    assert int(expected.sampled_token_ids[1, 1]) not in (9, 3)

    tree.gather_parents(parents_by_req, batch, dummy=False)
    output = TreeRejectionSampler(sampler, tree)(logits, batch)

    assert output.num_sampled.tolist() == [3, tree_size]
    assert batch.spec_tree_path[0, :3].tolist() == [0, 2, 3]
    assert output.sampled_token_ids[0, :3].tolist() == [targets[r] for r in (0, 2, 3)]
    assert (
        output.sampled_token_ids[1].tolist() == expected.sampled_token_ids[1].tolist()
    )


HOT = [9, 3, 5, 7]
# Bans a or b right after a, b: rows that read a decoy as their previous
# draft ban their own sample.
BAD_WORDS = [[a, b, c] for a in HOT for b in HOT if a != b for c in (a, b)]


@pytest.mark.parametrize(
    "params",
    [
        dict(repetition_penalty=5.0, frequency_penalty=1.5),
        dict(_bad_words_token_ids=BAD_WORDS),
        dict(thinking_token_budget=2),
        dict(
            repetition_penalty=5.0,
            _bad_words_token_ids=BAD_WORDS,
            thinking_token_budget=3,
        ),
    ],
    ids=["penalties", "bad_words", "thinking_budget", "all"],
)
@pytest.mark.parametrize("seed", range(3))
def test_tree_rows_follow_their_ancestors_drafts(params: dict, seed: int):
    """Penalties, bad words and thinking budgets see a tree row's ancestors as
    the drafts before it, not the rows before it. Each accepted row's first
    child is a decoy drafting what its sibling samples, yet along the path the
    tree verify samples what the chain rejection sampler samples for it."""
    device = torch.device(DEVICE)
    rng = np.random.default_rng(seed)
    vocab_size, tree_size, req = 64, 8, 1
    sampler = _make_sampler(2, vocab_size, tree_size, device)
    sampler.thinking_budget_state = ThinkingBudgetState(
        sampler.req_states,
        SimpleNamespace(
            reasoning_start_token_ids=[THINK_START],
            reasoning_end_token_ids=[THINK_END],
            natural_reasoning_end_token_ids=[THINK_END],
        ),
    )
    sampling_params = SamplingParams(temperature=0.0, **params)
    sampler.add_request(req, sampling_params)
    sampler.apply_staged_writes()
    tree = SpecTreeInputs(2, tree_size, device)
    tree.add_request(req, sampling_params)
    chain_sampler = ChainRejectionSampler(
        sampler,
        SpeculativeConfig(method="suffix", num_speculative_tokens=tree_size - 1),
        device,
    )
    # Hot tokens win unless a feature penalizes, bans or forces another, and
    # the root starts thinking.
    logits = torch.randn(
        tree_size,
        vocab_size,
        device=device,
        generator=torch.Generator(device).manual_seed(seed),
    )
    logits[:, rng.permutation(HOT)] += torch.linspace(20, 10, len(HOT), device=device)
    logits[0, THINK_START] += 30

    # Rows 1, 3 and 5 are decoys, the first children of rows 0, 2 and 4.
    parents = [-1, 0, 0, 2, 2, 4, 4, 6]
    path = [0, 2, 4, 6, 7]
    drafts = [0] * tree_size
    samples = []
    # Each path row drafts the chain sampler's sample at the row before it.
    for i in range(1, len(path) + 1):
        rows = path[:i]
        batch = _verify_batch([req], [[drafts[r] for r in rows]], [10], device)
        out = chain_sampler(logits[rows], batch)
        assert int(out.num_sampled[0]) == i
        samples.append(int(out.sampled_token_ids[0, i - 1]))
        if i < len(path):
            drafts[path[i]] = samples[-1]
    for decoy, row in zip((1, 3, 5), (2, 4, 6)):
        sibling_sample = samples[path.index(row)]
        drafts[decoy] = next(t for t in (sibling_sample, *HOT) if t != drafts[row])

    parents_by_req = torch.arange(-1, tree_size - 1, dtype=torch.int32).repeat(2, 1)
    parents_by_req[req] = torch.tensor(parents)
    batch = _verify_batch([req], [drafts], [10], device)
    tree.gather_parents(parents_by_req.to(device), batch, dummy=False)
    output = TreeRejectionSampler(sampler, tree)(logits, batch)

    assert output.num_sampled.tolist() == [len(path)]
    assert batch.spec_tree_path[0, : len(path)].tolist() == path
    assert output.sampled_token_ids[0, : len(path)].tolist() == samples
