# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks of a request's auxiliary-output sampling parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.aux_output_connector.object_store import aux_object_cache_salt
from vllm.exceptions import VLLMValidationError

if TYPE_CHECKING:
    from vllm.config import AuxOutputConfig
    from vllm.sampling_params import SamplingParams


def prepare_aux_request(
    config: AuxOutputConfig,
    params: SamplingParams,
    resumable: bool,
    cache_salt: str | None,
) -> str | None:
    """Check a request's auxiliary-output parameters and return its cache
    salt: with `object_key_prefix` set, every request delivers objects and
    runs with `aux_object_cache_salt`."""
    if (key_prefix := config.object_key_prefix) is None or not config.enabled:
        return cache_salt
    if params.stop:
        reason, parameter = "stop strings; use stop_token_ids", "stop"
    elif params.n > 1:
        reason, parameter = "n > 1", "n"
    elif resumable:
        reason, parameter = "streaming input", None
    else:
        return aux_object_cache_salt(key_prefix, cache_salt)
    raise VLLMValidationError(
        "An engine with AuxOutputConfig.object_key_prefix set does not support "
        f"{reason}.",
        parameter=parameter,
    )
