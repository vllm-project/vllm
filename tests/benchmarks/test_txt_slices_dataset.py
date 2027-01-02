# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from vllm.benchmarks.datasets import CustomDataset
from vllm.benchmarks.datasets.create_txt_slices_dataset import create_txt_slices_jsonl


@pytest.fixture(scope="session")
def hf_tokenizer() -> PreTrainedTokenizerBase:
    # Use a small, commonly available tokenizer
    return AutoTokenizer.from_pretrained("openai-community/gpt2")


text_content = """
Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor
incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, quis nostrud
exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.
Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore eu fugiat
nulla pariatur. Excepteur sint occaecat cupidatat non proident,
sunt in culpa qui officia deserunt mollit anim id est laborum.
"""


@pytest.mark.benchmark
@pytest.mark.parametrize("use_symlink", [False, True])
@pytest.mark.parametrize("existing_mode", [None, 0o640, 0o600])
def test_create_txt_slices_jsonl(
    hf_tokenizer: PreTrainedTokenizerBase,
    tmp_path: Path,
    use_symlink: bool,
    existing_mode: int | None,
) -> None:
    """Test that create_txt_slices_jsonl produces valid JSONL for CustomDataset."""
    txt_path = tmp_path / "input.txt"
    jsonl_path = tmp_path / "input.txt.jsonl"
    txt_path.write_text(text_content)
    expected_mode = stat.S_IMODE(txt_path.stat().st_mode)
    if existing_mode is not None:
        jsonl_path.touch()
        jsonl_path.chmod(existing_mode)
        expected_mode = existing_mode
    output_path = jsonl_path
    if use_symlink:
        output_path = tmp_path / "current.jsonl"
        output_path.symlink_to(jsonl_path.name)

    create_txt_slices_jsonl(
        input_path=str(txt_path),
        output_path=str(output_path),
        tokenizer_name="openai-community/gpt2",
        num_prompts=10,
        input_len=10,
        output_len=10,
    )

    # Verify the JSONL file is valid and has the expected structure
    assert output_path.is_symlink() == use_symlink
    assert stat.S_IMODE(jsonl_path.stat().st_mode) == expected_mode
    records = [json.loads(line) for line in jsonl_path.read_text().splitlines()]

    assert len(records) == 10
    for record in records:
        assert "prompt" in record
        assert "output_tokens" in record
        assert isinstance(record["prompt"], str)
        assert record["output_tokens"] == 10

    # Verify the JSONL file can be loaded by CustomDataset
    dataset = CustomDataset(dataset_path=str(jsonl_path))
    samples = dataset.sample(
        tokenizer=hf_tokenizer,
        num_requests=10,
        output_len=10,
        skip_chat_template=True,
    )

    assert len(samples) == 10
    assert all(sample.expected_output_len == 10 for sample in samples)


@pytest.mark.benchmark
def test_txt_slices_preserves_fifo_target(tmp_path: Path) -> None:
    txt_path = tmp_path / "input.txt"
    fifo = tmp_path / "pipe"
    jsonl_path = tmp_path / "output.jsonl"
    txt_path.write_text(text_content)
    os.mkfifo(fifo)
    jsonl_path.symlink_to(fifo.name)

    with pytest.raises(ValueError, match="non-regular file"):
        create_txt_slices_jsonl(
            input_path=str(txt_path),
            output_path=str(jsonl_path),
            tokenizer_name="openai-community/gpt2",
            num_prompts=0,
            input_len=10,
            output_len=10,
        )

    assert jsonl_path.is_symlink()
    assert fifo.is_fifo()


@pytest.mark.benchmark
def test_txt_slices_stops_at_write_error(
    hf_tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    txt_path = tmp_path / "input.txt"
    jsonl_path = tmp_path / "output.jsonl"
    txt_path.write_text(text_content)
    jsonl_path.write_bytes(b"previous dataset\n")

    # The second prompt cannot be written as UTF-8.
    prompts = ["valid", "\ud800", AssertionError("Decoded past the write error")]
    with (
        patch.object(type(hf_tokenizer), "decode", side_effect=prompts),
        pytest.raises(UnicodeEncodeError),
    ):
        create_txt_slices_jsonl(
            input_path=str(txt_path),
            output_path=str(jsonl_path),
            tokenizer_name="openai-community/gpt2",
            num_prompts=3,
            input_len=10,
            output_len=10,
        )

    assert jsonl_path.read_bytes() == b"previous dataset\n"
    assert set(tmp_path.iterdir()) == {txt_path, jsonl_path}
