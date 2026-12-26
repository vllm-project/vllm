# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 on a compressed-tensors checkpoint without a KV-cache scheme.

The checkpoint is a scaled-down Mistral-format Mistral Large 4 with random
weights, laid out like RedHatAI/Mistral-Large-4-1T-A52B-MXFP4xFP8: block-FP8
`wo` in the target and the DSpark draft, block-FP8 draft `joint_proj` and
`target_projection`, BF16 elsewhere, and `"kv_cache_scheme": null`.
"""

import json
from pathlib import Path

import pytest
from safetensors.torch import save_file

from tests.models.mistral.ml4_checkpoint_utils import _checkpoint_tensors, _params
from vllm import SamplingParams
from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(90)):
    pytest.skip("Mistral Large 4 sparse MLA needs SM90+", allow_module_level=True)


@pytest.fixture(scope="module")
def ml4_compressed_tensors_checkpoint(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("ml4_compressed_tensors")
    (path / "params.json").write_text(json.dumps(_params()))
    save_file(_checkpoint_tensors(), path / "consolidated.safetensors")
    return path


def test_compressed_tensors_without_kv_cache_scheme_loads(
    vllm_runner, ml4_compressed_tensors_checkpoint
):
    """compressed-tensors puts a KV-cache method on every attention layer; its
    scales are absent from a checkpoint without a KV-cache scheme and must not
    fail the strict Mistral Large 4 loader."""
    with vllm_runner(
        str(ml4_compressed_tensors_checkpoint),
        config_format="mistral",
        load_format="mistral",
        skip_tokenizer_init=True,
        block_size=64,
        max_model_len=512,
        enforce_eager=True,
    ) as llm:
        outputs = llm.llm.generate(
            [{"prompt_token_ids": list(range(1, 65))}],
            SamplingParams(
                temperature=0, max_tokens=4, ignore_eos=True, detokenize=False
            ),
        )
    assert len(outputs[0].outputs[0].token_ids) == 4
