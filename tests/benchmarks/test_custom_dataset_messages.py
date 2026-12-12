# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import argparse
import copy
import json
from pathlib import Path

import pytest

from vllm.benchmarks.datasets import CustomDataset


class _RecordingTokenizer:
    """Minimal tokenizer that records the rendered conversation."""

    def __init__(self, fail: bool = False) -> None:
        self.conversation: list[dict] | None = None
        self.fail = fail

    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **kwargs,
    ) -> str:
        self.conversation = copy.deepcopy(conversation)
        if self.fail:
            raise RuntimeError("template failed")
        return "rendered text"

    def __call__(self, text: str):
        return argparse.Namespace(input_ids=list(range(len(text))))


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def _dataset(tmp_path: Path, rows: list[dict]) -> CustomDataset:
    return CustomDataset(
        dataset_path=_write_jsonl(tmp_path / "data.jsonl", rows),
        disable_shuffle=True,
    )


MESSAGES_ROW = {
    "messages": [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": '{"a": 1}'},
                }
            ],
        },
    ]
}


@pytest.mark.benchmark
def test_messages_row_produces_chat_request(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [MESSAGES_ROW])
    requests = dataset.sample(
        _RecordingTokenizer(), num_requests=1, output_len=4, no_oversample=True
    )

    assert len(requests) == 1
    assert requests[0].chat_messages == MESSAGES_ROW["messages"]
    assert requests[0].prompt == "rendered text"
    assert requests[0].prompt_len == len("rendered text")


@pytest.mark.benchmark
def test_tool_call_arguments_parsed_on_copies_only(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [MESSAGES_ROW])
    rows_before = copy.deepcopy(dataset.data)
    tokenizer = _RecordingTokenizer()

    dataset.sample(tokenizer, num_requests=1, output_len=4, no_oversample=True)

    # The render sees parsed arguments, as the server does before templating.
    tool_call = tokenizer.conversation[2]["tool_calls"][0]
    assert tool_call["function"]["arguments"] == {"a": 1}
    # The stored row and the request keep the wire form untouched.
    assert dataset.data == rows_before
    assert dataset.data[0]["messages"][2]["tool_calls"][0]["function"]["arguments"] == (
        '{"a": 1}'
    )


@pytest.mark.benchmark
def test_prompt_and_messages_rows_mix(tmp_path: Path) -> None:
    dataset = _dataset(
        tmp_path,
        [
            {"prompt": "plain", "output_tokens": 2},
            {"messages": [{"role": "user", "content": "chat"}]},
        ],
    )
    requests = dataset.sample(
        _RecordingTokenizer(),
        num_requests=2,
        output_len=4,
        skip_chat_template=True,
        no_oversample=True,
    )

    assert requests[0].prompt == "plain"
    assert requests[0].chat_messages is None
    assert requests[1].chat_messages == [{"role": "user", "content": "chat"}]


@pytest.mark.benchmark
def test_row_without_prompt_or_messages_raises(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [{"prompt": "ok"}, {"foo": 1}])

    with pytest.raises(ValueError, match="Row 1"):
        dataset.sample(
            _RecordingTokenizer(), num_requests=2, output_len=4, no_oversample=True
        )


@pytest.mark.benchmark
def test_messages_must_be_a_list_of_dicts(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [{"messages": [["not", "a", "dict"]]}])

    with pytest.raises(ValueError, match="Row 0"):
        dataset.sample(
            _RecordingTokenizer(), num_requests=1, output_len=4, no_oversample=True
        )


@pytest.mark.benchmark
def test_messages_without_tokenizer(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [{"messages": [{"role": "user", "content": "hi"}]}])

    requests = dataset.sample(None, num_requests=1, no_oversample=True)

    assert requests[0].prompt == ""
    assert requests[0].prompt_len == 1
    assert requests[0].expected_output_len == 1


@pytest.mark.benchmark
def test_render_failure_falls_back_to_content(tmp_path: Path) -> None:
    dataset = _dataset(tmp_path, [{"messages": [{"role": "user", "content": "hi"}]}])

    requests = dataset.sample(
        _RecordingTokenizer(fail=True),
        num_requests=1,
        output_len=4,
        no_oversample=True,
    )

    assert requests[0].prompt == "hi"
    assert requests[0].prompt_len == len("hi")


@pytest.mark.benchmark
def test_load_requires_prompt_or_messages_column(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="'messages'"):
        _dataset(tmp_path, [{"foo": 1}, {"bar": 2}])
