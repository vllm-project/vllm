# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from tests.models.inkling2.test_model import TINY_CONFIG
from tests.utils import multi_gpu_test
from tests.v1.e2e.general.test_sharded_sampling import (
    PROMPTS,
    _assert_outputs_match,
    _configure_test_environment,
    _generate,
    _sampling_params,
)


@multi_gpu_test(num_gpus=2)
def test_inkling2_sharded_sampling_outputs_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """Inkling2 (random weights) samples the same with batch sharding."""
    _configure_test_environment(monkeypatch)
    (tmp_path / "config.json").write_text(json.dumps(TINY_CONFIG))
    prompts = [
        {"prompt_token_ids": list(range(2 + 100 * i, 10 + 100 * i + i))}
        for i in range(len(PROMPTS))
    ]
    sampling_params = _sampling_params(len(prompts))
    ref_outputs, shard_outputs = (
        _generate(
            disable_sharding=disable_sharding,
            model=str(tmp_path),
            prompts=prompts,
            sampling_params=sampling_params,
            revision=None,
            model_impl="auto",
            load_format="dummy",
            skip_tokenizer_init=True,
            tokenizer_mode="hf",
            limit_mm_per_prompt={"image": 0},
        )
        for disable_sharding in (True, False)
    )
    _assert_outputs_match(
        ref_outputs, shard_outputs, sampling_params + sampling_params[::-1]
    )
