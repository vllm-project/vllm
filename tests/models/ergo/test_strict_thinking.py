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
    committed_block_end,
)
from vllm.sampling_params import SamplingParams
from vllm.tokenizers.ergo import ErgoTokenizer
from vllm.v1.worker.gpu.sample.logits_processor import (
    LogitsContext,
    LogitsProcRequestState,
)

PROMPT_LEN = 5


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


def test_committed_close_is_found_in_output_only(tokenizer):
    end = ctrl(tokenizer, 2)
    all_token_ids = torch.zeros(3, 16, dtype=torch.int32)
    # Slot 0: `<ctrl2>` in the prompt only (a past turn). Slot 1: committed in
    # the last two output tokens. Slot 2: older than the window.
    all_token_ids[0, 2] = end
    all_token_ids[1, PROMPT_LEN + 1] = end
    all_token_ids[2, PROMPT_LEN] = end
    total_len = torch.tensor([PROMPT_LEN + 2] * 2 + [PROMPT_LEN + 4])
    prompt_len = torch.full((3,), PROMPT_LEN)
    closed = committed_block_end(
        all_token_ids, torch.arange(3), total_len, prompt_len, 2, end
    )
    assert closed.tolist() == [False, True, False]


class _Buffer:
    def __init__(self, values: torch.Tensor):
        self.gpu = values
        self.np = values.numpy()


def test_processor_tracks_each_request_across_steps(tmp_path):
    """Fresh, resumed and thinking-off requests and a spec-decode verify step,
    through `add_request` / `apply_staged_writes` / `apply`."""
    tokenizer = make_ergo_tokenizer(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(ERGO_CONFIG))
    c = {n: ctrl(tokenizer, n) for n in (0, 1, 2)}
    prompt = [300, 301, 302, c[0], c[1]]
    rows = {
        0: prompt,  # fresh, thinking
        1: prompt + [303, c[2], 304],  # resumed after the block closed
        2: prompt + [303],  # one thinking token committed
        3: prompt[:-1] + [c[1], c[2]],  # thinking off
    }
    all_token_ids = torch.zeros(4, 32, dtype=torch.int32)
    for slot, ids in rows.items():
        all_token_ids[slot, : len(ids)] = torch.tensor(ids)
    prefill_len = torch.tensor([len(ids) for ids in rows.values()], dtype=torch.int32)
    prompt_len = torch.tensor([5, 5, 5, 6], dtype=torch.int32)
    total_len = prefill_len.clone()
    # Attached after construction: the CPU platform's model runner rejects
    # custom logits processors at VllmConfig validation.
    vllm_config = VllmConfig()
    vllm_config.model_config = ModelConfig(model=str(tmp_path))
    processor = ErgoStrictThinkingLogitsProcessor(
        vllm_config,
        LogitsProcRequestState(
            device=torch.device("cpu"),
            max_num_reqs=4,
            vocab_size=tokenizer.vocab_size,
            all_token_ids=_Buffer(all_token_ids),
            prompt_len=_Buffer(prompt_len),
            prefill_len=_Buffer(prefill_len),
            total_len=_Buffer(total_len),
        ),
    )
    for slot in rows:
        assert processor.add_request(slot, SamplingParams())
    processor.apply_staged_writes()

    def step(slots, input_ids, local_pos, pos):
        """Masked ids of each logits row; one slot per row."""
        idx = sorted(set(slots), key=slots.index)
        logits = torch.zeros(len(slots), tokenizer.vocab_size)
        processor.apply(
            logits,
            LogitsContext(
                expanded_idx_mapping=torch.tensor(slots, dtype=torch.int32),
                idx_mapping=torch.tensor(idx, dtype=torch.int32),
                idx_mapping_np=np.array(idx, dtype=np.int32),
                expanded_local_pos=torch.tensor(local_pos, dtype=torch.int32),
                input_ids=torch.tensor(input_ids, dtype=torch.int32),
                pos=torch.tensor(pos, dtype=torch.int64),
                seq_lens_upper_bound_np=total_len[idx].numpy().astype(np.int64),
            ),
        )
        return [set(torch.isinf(row).nonzero().flatten().tolist()) for row in logits]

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
    for token in (306, c[2]):
        all_token_ids[0, total_len[0]] = token
        total_len[0] += 1
        (masked,) = step([0], [token], [0], [int(total_len[0]) - 1])
        assert masked == (reasoning if token == 306 else set())
