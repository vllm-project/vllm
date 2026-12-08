# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.benchmarks.datasets import add_dataset_parser, get_samples
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("source", ["legacy", "canonical", "local"])
def test_aimo_dataset_path(monkeypatch, tmp_path: Path, source: str) -> None:
    legacy_id = "AI-MO/NuminaMath-1.5"
    canonical_id = "project-numina/NuminaMath-1.5"
    dataset_path = canonical_id if source == "canonical" else legacy_id
    expected_path = canonical_id
    cli_args = [
        "--dataset-name",
        "hf",
        "--dataset-path",
        dataset_path,
        "--disable-shuffle",
    ]
    monkeypatch.chdir(tmp_path)
    if source == "local":
        (tmp_path / legacy_id).mkdir(parents=True)
        expected_path = legacy_id
        cli_args += ["--hf-name", legacy_id]

    def load_dataset(path, **kwargs):
        assert path == expected_path
        assert kwargs["split"] == "train"
        return [{"problem": "2 + 2", "solution": "4"}]

    monkeypatch.setattr("vllm.benchmarks.datasets.datasets.load_dataset", load_dataset)
    parser = FlexibleArgumentParser()
    add_dataset_parser(parser)
    parser.set_defaults(backend="openai-chat", num_prompts=1, hf_output_len=1)
    args = parser.parse_args(cli_args)
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )

    assert [sample.prompt for sample in get_samples(args, tokenizer)] == ["2 + 2"]
