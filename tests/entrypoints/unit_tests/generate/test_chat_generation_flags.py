# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from pydantic import ValidationError

from vllm.entrypoints.generate.base.protocol import ChatGenerationFlagsMixin
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize("value", [None, False, True])
def test_generation_flags_preserve_tristate(value):
    prompt = ChatGenerationFlagsMixin(add_generation_prompt=value)
    continuation = ChatGenerationFlagsMixin(continue_final_message=value)
    assert prompt.add_generation_prompt is value
    assert prompt.continue_final_message is None
    assert continuation.continue_final_message is value
    assert continuation.add_generation_prompt is None


@pytest.mark.parametrize("flag", ["add_generation_prompt", "continue_final_message"])
@pytest.mark.parametrize("value", [0, 1, "false", "true"])
def test_generation_flags_reject_coercion(flag, value):
    flags = {"add_generation_prompt": True, "continue_final_message": True}
    flags[flag] = value
    with pytest.raises(ValidationError, match=flag):
        ChatGenerationFlagsMixin.model_validate(flags)


def test_generation_flags_are_mutually_exclusive():
    with pytest.raises(VLLMValidationError, match="Cannot set both"):
        ChatGenerationFlagsMixin(
            add_generation_prompt=True, continue_final_message=True
        )
