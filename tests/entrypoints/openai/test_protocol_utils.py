# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest

from vllm.entrypoints.openai.protocol_utils import validate_integer_input
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize("value", [None, 0, -3, 2.0, -1.0])
def test_validate_integer_input_accepts_integer_values(value):
    assert validate_integer_input(value, "field") is value


@pytest.mark.parametrize(
    "value", [True, False, 1.5, -0.5, math.nan, math.inf, -math.inf, "2", [], {}]
)
def test_validate_integer_input_rejects_non_integer_values(value):
    with pytest.raises(VLLMValidationError) as exc_info:
        validate_integer_input(value, "field")

    error = exc_info.value
    assert error.args[0] == "field must be an integer."
    assert error.parameter == "field"
    assert error.value is value
