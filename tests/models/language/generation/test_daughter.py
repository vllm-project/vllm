# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import math

import pytest
import torch
from safetensors.torch import save_file

from examples.generate.convert_daughter import convert


def test_daughter_copy_probabilities(tmp_path, vllm_runner):
    """The shifted key doubles the copy probability mass immediately after 花."""
    page = "~＊月花"
    c = dict(vocab=4, width=128, period=128, layers=1, heads=1)
    (tmp_path / "daughter-meta.json").write_text(json.dumps(dict(page=page, c=c)))
    weights = {
        name: torch.zeros(128, 4)
        for name in ("bias", "descriptors", "input.word", "output.word")
    }
    for name in (
        "input.meaning",
        "output.meaning",
        "position.0",
        "position.1",
        "layers.0.first",
        "layers.0.second",
        "pointer.q",
        "pointer.k",
    ):
        weights[name] = torch.zeros(128, 128)
    for proj in "qkvo":
        weights[f"layers.0.heads.0.{proj}"] = torch.zeros(128, 128)
    # RMS-normalized inputs have one nonzero coordinate. Every query
    # scores log(2) against the shifted part of a 花 key, zero otherwise.
    weights["input.word"][0, 2] = 1
    weights["input.word"][1, 3] = 1
    weights["pointer.q"][0, :2] = 1
    weights["pointer.k"][0, 1] = math.log(2) * (1 + 128e-6) / math.sqrt(128)
    save_file(weights, tmp_path / "daughter-step400.safetensors")
    model = tmp_path / "converted"
    convert(tmp_path, model)

    with vllm_runner(
        str(model),
        max_model_len=128,
        dtype="float32",
        enforce_eager=True,
        block_size=32,
        max_num_seqs=2,
    ) as runner:
        results = runner.generate_greedy_logprobs(["月花月", "花" * 33], 2, 1)

    # Three vocabulary votes survive unknown suppression. In 月花月,
    # 月 gets 1 + 2 copy votes. In the second prompt all but the first
    # 花 get two votes, including the first token across a block boundary.
    for (ids, text, logs), token, fractions in zip(
        results, (2, 3), ((4 / 7, 5 / 8), (66 / 68, 68 / 70)), strict=True
    ):
        assert ids == [token, token]
        assert text == page[token] * 2
        for log, expected in zip(logs, fractions, strict=True):
            assert log[token].logprob == pytest.approx(math.log(expected), abs=1e-6)
