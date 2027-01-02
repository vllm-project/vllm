# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from os.path import commonprefix
from pathlib import Path

import pytest
from transformers import ByT5Tokenizer


@pytest.mark.parametrize(
    "prefix_tokens,expected_shared", [(0, 0), (1, 1), (2, 1), (8, 7)]
)
def test_common_prefix_stays_within_budget(
    tmp_path, monkeypatch, prefix_tokens, expected_shared
):
    monkeypatch.syspath_prepend(Path(__file__).parents[2] / "benchmarks" / "multi_turn")
    from bench_dataset import ConstantDistribution, GenConvArgs, generate_conversations

    # ByT5 uses one token per byte for this ASCII input.
    text = tmp_path / "input.txt"
    text.write_text("x" * 4096)
    args = GenConvArgs(
        num_conversations=2,
        text_files=[str(text)],
        input_num_turns=ConstantDistribution(2),
        input_common_prefix_num_tokens=ConstantDistribution(prefix_tokens),
        input_prefix_num_tokens=ConstantDistribution(0),
        input_num_tokens=ConstantDistribution(128),
        output_num_tokens=ConstantDistribution(4),
        print_stats=False,
    )

    conversations = generate_conversations(args, ByT5Tokenizer())
    prompts = [messages[0]["content"] for messages in conversations.values()]
    assert len(commonprefix(prompts)) == expected_shared
    assert [len(prompt) for prompt in prompts] == [128, 128]
