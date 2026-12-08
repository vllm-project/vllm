# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.benchmarks.datasets import add_dataset_parser, get_samples
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.skip_global_cleanup
def test_aimo_canonical_dataset_path(monkeypatch) -> None:
    dataset_path = "project-numina/NuminaMath-1.5"

    def load_dataset(path, **kwargs):
        assert path == dataset_path
        assert kwargs["split"] == "train"
        return [{"problem": "2 + 2", "solution": "4"}]

    monkeypatch.setattr("vllm.benchmarks.datasets.datasets.load_dataset", load_dataset)
    parser = FlexibleArgumentParser()
    add_dataset_parser(parser)
    parser.set_defaults(backend="openai-chat", num_prompts=1, hf_output_len=1)
    args = parser.parse_args(
        ["--dataset-name", "hf", "--dataset-path", dataset_path, "--disable-shuffle"]
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        unk_token="[UNK]",
    )

    assert [sample.prompt for sample in get_samples(args, tokenizer)] == ["2 + 2"]
