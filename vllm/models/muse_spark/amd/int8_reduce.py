# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `additional_config={"int8_reduce": true}` option: the exchanges that have
an INT8 form send the ranks' partial rows as INT8 with per-group FP32 scales, in
half the bytes. By default partial rows are reduced in BF16."""

from vllm.config import VllmConfig

_OPTION = "int8_reduce"


def int8_reduce_enabled(vllm_config: VllmConfig) -> bool:
    extra = vllm_config.additional_config
    value = extra.get(_OPTION, False) if isinstance(extra, dict) else False
    if not isinstance(value, bool):
        raise ValueError(
            f"additional_config {_OPTION!r} must be true or false, got {value!r}."
        )
    return value
