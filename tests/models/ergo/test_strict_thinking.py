# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo strict thinking: inside the reasoning block only `<ctrl2>` among the
special ids, and not while the block is empty."""

import json

import numpy as np
import pytest
import torch

from tests.tokenizers_.test_ergo import ctrl, make_ergo_tokenizer
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.models.config import ERGO_STRICT_THINKING
from vllm.models.ergo.strict_thinking import (
    ErgoStrictThinkingLogitsProcessor,
    scan_block_end,
)
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.ergo import ErgoTokenizer
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)
from vllm.v1.worker.gpu.states import RequestState

PROMPT_LEN = 5
requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires a Triton device"
)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> ErgoTokenizer:
    return make_ergo_tokenizer(tmp_path_factory.mktemp("ergo"))


ERGO_CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "hidden_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 32,
    "vocab_size": 400,
    "max_position_embeddings": 128,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "eos_token_id": 1,
}


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, [ERGO_STRICT_THINKING]),
        ({"logits_processors": [ERGO_STRICT_THINKING]}, [ERGO_STRICT_THINKING]),
        ({"logits_processors": ["a.b:C"]}, ["a.b:C", ERGO_STRICT_THINKING]),
        ({"skip_tokenizer_init": True}, None),
    ],
)
def test_ergo_serves_with_strict_thinking(tmp_path, kwargs, expected):
    """Like the reference, Ergo always loads strict thinking (given its tokenizer)."""
    make_ergo_tokenizer(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(ERGO_CONFIG))
    model_config = ModelConfig(model=str(tmp_path), **kwargs)
    assert model_config.logits_processors == expected


@requires_gpu
def test_close_is_found_in_unscanned_committed_tokens(tokenizer):
    end = ctrl(tokenizer, 2)
    all_token_ids = torch.zeros(3, 16, dtype=torch.int32, device="cuda")
    # Slot 0: `<ctrl2>` before its scan position (the prompt or an earlier
    # check). Slot 1: committed after it. Slot 2: past the committed length.
    all_token_ids[0, 2] = end
    all_token_ids[1, PROMPT_LEN + 1] = end
    all_token_ids[2, PROMPT_LEN + 3] = end
    total_len = torch.tensor(
        [PROMPT_LEN + 2] * 2 + [PROMPT_LEN + 3], dtype=torch.int32, device="cuda"
    )
    scanned = torch.full_like(total_len, PROMPT_LEN)
    closed = torch.zeros(3, dtype=torch.bool, device="cuda")
    slots = torch.arange(3, dtype=torch.int32, device="cuda")
    scan_block_end(all_token_ids, slots, total_len, scanned, closed, end)
    assert closed.tolist() == [False, True, False]
    assert scanned.tolist() == total_len.tolist()


def _request_state(tokenizer, rows, prompt_lens) -> LogitsProcRequestState:
    state = RequestState(
        max_num_reqs=len(rows),
        max_model_len=64,
        max_num_batched_tokens=64,
        num_speculative_steps=2,
        vocab_size=tokenizer.vocab_size,
        device=torch.device("cuda"),
    )
    for slot in reversed(range(len(rows))):
        state.add_request(str(slot), prompt_lens[slot], rows[slot], 0, 32)
    state.apply_staged_writes()
    return LogitsProcRequestState.from_request_state(state)


def _make_processor(tmp_path, req_states) -> ErgoStrictThinkingLogitsProcessor:
    (tmp_path / "config.json").write_text(json.dumps(ERGO_CONFIG))
    config = VllmConfig(model_config=ModelConfig(model=str(tmp_path)))
    return ErgoStrictThinkingLogitsProcessor(config, req_states)


def _commit_token(state: LogitsProcRequestState, slot: int, pos: int, token: int):
    state.all_token_ids.stage_write(slot, pos, [token])
    state.total_len.stage_write_elem(slot, pos + 1)
    state.all_token_ids.apply_write()
    state.total_len.apply_write()


def _masked(processor, slots, input_ids, local_pos, pos):
    """Masked ids of each logits row after `apply`; one slot per row."""
    idx = sorted(set(slots), key=slots.index)
    state = processor.req_states
    device = state.device
    logits = torch.zeros(len(slots), state.vocab_size, device=device)
    processor.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=torch.tensor(slots, dtype=torch.int32, device=device),
            idx_mapping=torch.tensor(idx, dtype=torch.int32, device=device),
            idx_mapping_np=np.array(idx, dtype=np.int32),
            expanded_local_pos=torch.tensor(
                local_pos, dtype=torch.int32, device=device
            ),
            input_ids=torch.tensor(input_ids, dtype=torch.int32, device=device),
            pos=torch.tensor(pos, dtype=torch.int64, device=device),
            seq_lens_upper_bound_np=state.total_len.gpu[idx]
            .cpu()
            .numpy()
            .astype(np.int64),
        ),
    )
    return [set(torch.isinf(row).nonzero().flatten().tolist()) for row in logits]


@requires_gpu
def test_processor_tracks_each_request_across_steps(tmp_path):
    """Fresh, resumed and thinking-off requests and a spec-decode verify step,
    through `add_request` / `apply_staged_writes` / `apply`."""
    tokenizer = make_ergo_tokenizer(tmp_path)
    c = {n: ctrl(tokenizer, n) for n in (0, 1, 2)}
    prompt = [300, 301, 302, c[0], c[1]]
    rows = [
        prompt,  # fresh, thinking
        prompt + [303, c[2], 304],  # resumed after the block closed
        prompt + [303],  # one thinking token committed
        prompt[:-1] + [c[1], c[2]],  # thinking off
    ]
    state = _request_state(tokenizer, rows, [5, 5, 5, 6])
    processor = _make_processor(tmp_path, state)
    for slot in range(len(rows)):
        assert processor.add_request(slot, SamplingParams())
    processor.apply_staged_writes()

    def step(slots, input_ids, local_pos, pos):
        """Masked ids of each logits row; one slot per row."""
        return _masked(processor, slots, input_ids, local_pos, pos)

    special = set(tokenizer.all_special_ids)
    reasoning = special - {c[2]}
    # Slot 2 verifies two drafts, the first of them `<ctrl2>`: its later rows
    # are content, while slot 0 after it still has an empty block.
    assert step(
        [1, 2, 2, 2, 0, 3],
        [304, 303, c[2], 305, c[1], c[2]],
        [0, 0, 1, 2, 0, 0],
        [7, 5, 6, 7, 4, 5],
    ) == [set(), reasoning, set(), set(), special, set()]

    # Slot 0 commits a thinking token, then the close.
    for pos, token in enumerate((306, c[2]), start=len(prompt)):
        _commit_token(state, 0, pos, token)
        (masked,) = step([0], [token], [0], [pos])
        assert masked == (reasoning if token == 306 else set())


@requires_gpu
def test_close_reaches_a_rank_that_samples_the_request_later(tmp_path):
    """Batch-sharded sampling: each TP rank keeps its own processor state and
    applies it only to the requests it samples this step. A rank that takes
    over a request many steps after its `<ctrl2>` must still treat its block
    as closed, or it would mask EOS forever."""
    tokenizer = make_ergo_tokenizer(tmp_path)
    c1, c2 = ctrl(tokenizer, 1), ctrl(tokenizer, 2)
    prompt = [300, 301, 302, 303, c1]
    state = _request_state(tokenizer, [prompt], [len(prompt)])
    ranks = [_make_processor(tmp_path, state) for _ in range(2)]
    for rank in ranks:
        rank.add_request(0, SamplingParams())
        rank.apply_staged_writes()

    pos = len(prompt) - 1
    last_token = prompt[-1]

    def step(owner: int) -> set[int]:
        (masked,) = _masked(ranks[owner], [0], [last_token], [0], [pos])
        return masked

    def commit(token: int) -> None:
        nonlocal pos, last_token
        pos += 1
        last_token = token
        _commit_token(state, 0, pos, token)

    commit(310)
    assert step(owner=0) == set(tokenizer.all_special_ids) - {c2}
    commit(c2)
    # Rank 0 samples the request for the next 16 steps.
    for token in range(311, 327):
        assert step(owner=0) == set()
        commit(token)
    assert step(owner=1) == set()
