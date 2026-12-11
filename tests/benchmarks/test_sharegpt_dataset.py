# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

from transformers import AutoTokenizer

from vllm.benchmarks.datasets import ShareGPTDataset


def _conversation(*turns: tuple[str, str]) -> dict:
    return {"conversations": [{"from": role, "value": text} for role, text in turns]}


def test_sharegpt_pairs_prompt_and_reply_by_role(tmp_path: Path) -> None:
    """The prompt is the first user turn that an assistant turn answers, not
    conversations[0], which can be an assistant or a system turn."""
    question = "What is the capital city of France, and why?"
    answer = "Paris is the capital city of France for historical reasons."
    path = tmp_path / "sharegpt.json"
    path.write_text(
        json.dumps(
            [
                _conversation(
                    ("gpt", "Here is the rest of my earlier long answer."),
                    ("human", question),
                    ("gpt", answer),
                ),
                _conversation(
                    ("system", "You are a helpful and very concise assistant."),
                    ("human", question),
                    ("gpt", answer),
                ),
                _conversation(
                    ("gpt", "Here is the rest of my earlier long answer."),
                    ("human", "A follow-up question that nobody answered."),
                ),
                _conversation(("human", question), ("gpt", answer)),
            ]
        )
    )
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    dataset = ShareGPTDataset(dataset_path=str(path), disable_shuffle=True)

    samples = dataset.sample(tokenizer=tokenizer, num_requests=4, no_oversample=True)

    assert [s.prompt for s in samples] == [question] * 3
    assert [s.expected_output_len for s in samples] == [
        len(tokenizer(answer).input_ids)
    ] * 3
