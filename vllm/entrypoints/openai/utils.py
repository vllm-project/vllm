# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

from vllm.exceptions import VLLMValidationError


def validate_integer_input(value: object, field_name: str) -> object:
    """Validate a raw value for an integer-typed request field."""
    if value is None or isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return value

    raise VLLMValidationError(
        f"`{field_name}` must be an integer.",
        parameter=field_name,
        value=value,
    )
