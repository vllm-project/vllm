# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.benchmarks.datasets import add_dataset_parser, get_samples
from vllm.benchmarks.datasets.datasets import TimedTrace
from vllm.utils.argparse_utils import FlexibleArgumentParser


def _make_tokenizer() -> TokenizersBackend:
    vocab = {f"tok{i}": i for i in range(64)}
    return TokenizersBackend(tokenizer_object=Tokenizer(WordLevel(vocab)))


def _make_timed_trace_kwargs(dataset_path: str | None) -> dict:
    return {
        "dataset_path": dataset_path,
        "random_seed": 0,
        "timed_trace_chunk_hash_size": 4,
        "timed_trace_sec_multiplier": 1.0,
        "timed_trace_label_timestamp": "timestamp",
        "timed_trace_label_input_length": "input_length",
        "timed_trace_label_output_length": "output_length",
        "timed_trace_label_hash_ids": "hash_ids",
    }


def _sample_lines() -> list[str]:
    rows = [
        {"timestamp": 0.0, "input_length": 6, "output_length": 3, "hash_ids": [10, 11]},
        {"timestamp": 0.5, "input_length": 5, "output_length": 4, "hash_ids": [10, 12]},
        {"timestamp": 1.25, "input_length": 4, "output_length": 2, "hash_ids": [13]},
        {"timestamp": 2.0, "input_length": 7, "output_length": 5, "hash_ids": [10, 14]},
    ]
    return [json.dumps(row) + "\n" for row in rows]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="requires POSIX mkfifo")
def test_timed_trace_returns_requested_rows_before_eof(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    os.mkfifo(path)
    parser = FlexibleArgumentParser()
    add_dataset_parser(parser)
    args = parser.parse_args(
        [
            "--dataset-name",
            "timed_trace",
            "--dataset-path",
            str(path),
            "--num-prompts",
            "1",
        ]
    )
    tokenizer = _make_tokenizer()
    with ThreadPoolExecutor() as pool:
        result = pool.submit(get_samples, args, tokenizer)
        with path.open("w") as writer:
            writer.write(
                '{"timestamp":0,"input_length":2,"output_length":3,"hash_ids":[1]}\n'
            )
            writer.flush()
            (request,) = result.result(timeout=10)
    assert request.prompt_len == 2
    assert request.expected_output_len == 3
    assert request.timestamp == 0.0
    assert request.request_id == "0"


def test_timed_trace_streaming_parity_and_repeat_calls(tmp_path: Path) -> None:
    lines = _sample_lines()
    path = tmp_path / "trace.jsonl"
    path.write_text("".join(lines))
    tokenizer = _make_tokenizer()

    streamed = TimedTrace(**_make_timed_trace_kwargs(str(path)))
    first_two = streamed.sample(tokenizer, num_requests=2, request_id_prefix="req-")
    all_four = streamed.sample(tokenizer, num_requests=10, request_id_prefix="req-")

    in_memory = TimedTrace(**_make_timed_trace_kwargs(str(path)))
    in_memory.data = list(lines)
    expected = in_memory.sample(tokenizer, num_requests=10, request_id_prefix="req-")

    assert len(first_two) == 2
    assert len(all_four) == 4
    assert first_two == all_four[:2]
    assert all_four == expected


def test_timed_trace_eager_path_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="dataset_path must be provided"):
        TimedTrace(**_make_timed_trace_kwargs(None))

    with pytest.raises(FileNotFoundError):
        TimedTrace(**_make_timed_trace_kwargs(str(tmp_path / "missing.jsonl")))

    with pytest.raises(IsADirectoryError):
        TimedTrace(**_make_timed_trace_kwargs(str(tmp_path)))


def test_timed_trace_boundary_and_trailing_malformed_lines(tmp_path: Path) -> None:
    tokenizer = _make_tokenizer()

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("")
    empty_ds = TimedTrace(**_make_timed_trace_kwargs(str(empty_path)))
    assert empty_ds.sample(tokenizer, num_requests=5) == []

    # Malformed JSON past num_requests is never parsed.
    trailing_bad = tmp_path / "trailing_bad.jsonl"
    trailing_bad.write_text(
        '{"timestamp":0.25,"input_length":4,"output_length":2,"hash_ids":[1]}\n'
        "not-json\n"
    )
    ds = TimedTrace(**_make_timed_trace_kwargs(str(trailing_bad)))
    assert ds.sample(tokenizer, num_requests=0) == []
    assert ds.sample(tokenizer, num_requests=-1) == []
    (req,) = ds.sample(tokenizer, num_requests=1)
    assert req.prompt_len == 4
    assert req.expected_output_len == 2
    assert req.timestamp == 0.25
    with pytest.raises(json.JSONDecodeError):
        ds.sample(tokenizer, num_requests=2)

    # Blank lines within num_requests preserve upstream JSONDecodeError behavior.
    blank_path = tmp_path / "blank.jsonl"
    blank_path.write_text(
        '\n{"timestamp":0,"input_length":2,"output_length":1,"hash_ids":[1]}\n'
    )
    blank_ds = TimedTrace(**_make_timed_trace_kwargs(str(blank_path)))
    with pytest.raises(json.JSONDecodeError):
        blank_ds.sample(tokenizer, num_requests=1)
