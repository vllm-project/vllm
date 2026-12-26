# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.platforms.interface import Platform
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = pytest.mark.skip_global_cleanup


class NoPromptLogprobsPlatform(Platform):
    @classmethod
    def supports_prompt_logprobs(cls) -> bool:
        return False


@pytest.mark.parametrize(
    "kwargs,parameter",
    [
        ({"prompt_logprobs": 1}, "prompt_logprobs"),
        ({"prompt_logprobs": 0}, "prompt_logprobs"),
        ({"prompt_logprob_token_ids": [[1]]}, "prompt_logprob_token_ids"),
    ],
)
def test_platform_without_prompt_logprobs_rejects(kwargs, parameter):
    with (
        patch(
            "vllm.v1.engine.input_processor.current_platform",
            NoPromptLogprobsPlatform,
        ),
        pytest.raises(VLLMValidationError, match=parameter) as exc_info,
    ):
        InputProcessor._validate_params(
            SimpleNamespace(), SamplingParams(**kwargs), ("generate",)
        )
    assert exc_info.value.parameter == parameter


def test_platforms_compute_prompt_logprobs_by_default():
    assert Platform.supports_prompt_logprobs()
