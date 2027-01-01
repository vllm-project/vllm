# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.benchmarks.datasets import add_dataset_parser, get_samples
from vllm.utils.argparse_utils import FlexibleArgumentParser


@pytest.mark.parametrize("chunk_size", [16, 64])
def test_timed_trace_warns_once_for_short_prompts(tmp_path, caplog_vllm, chunk_size):
    path = tmp_path / "trace.jsonl"
    rows = [
        dict(timestamp=0, input_length=n, output_length=1, hash_ids=[1])
        for n in (17, 18, 13, 100)
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows))
    parser = FlexibleArgumentParser()
    add_dataset_parser(parser)
    args = parser.parse_args(
        [
            "--dataset-name=timed_trace",
            f"--dataset-path={path}",
            "--num-prompts=3",
            f"--timed-trace-chunk-hash-size={chunk_size}",
        ]
    )
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "a": 1, "b": 2})),
        unk_token="[UNK]",
    )
    samples = get_samples(args, tokenizer)

    assert [len(s.prompt) for s in samples] == [
        min(n, chunk_size) for n in (17, 18, 13)
    ]
    warnings = [m for m in caplog_vllm.messages if "--timed-trace-chunk-hash-size" in m]
    if chunk_size == 16:
        assert len(warnings) == 1
        assert "2 of 3" in warnings[0]
        assert "Total input token shortfall: 3" in warnings[0]
    else:
        assert not warnings
