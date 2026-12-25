# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checks of the requests of an engine that delivers auxiliary outputs as
objects."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.aux_output_connector.object_store import aux_object_cache_salt
from vllm.exceptions import VLLMValidationError

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.engine import EngineCoreRequest


def check_object_request_n(vllm_config: VllmConfig, params: SamplingParams) -> None:
    """Reject `n > 1` on an engine that delivers objects. The frontend checks
    it, as the engine core receives each sample as its own request."""
    config = vllm_config.aux_output_config
    if config.enabled and config.object_key_prefix is not None and params.n > 1:
        raise _unsupported("n > 1", "n")


def aux_output_window(params: SamplingParams) -> tuple[int, int | None] | None:
    """Resolve an explicit window; `None` preserves the legacy prompt offset."""
    if params.aux_output_start is None and params.aux_output_end is None:
        return None
    return params.aux_output_start or 0, params.aux_output_end


def prepare_object_request(vllm_config: VllmConfig, request: EngineCoreRequest) -> None:
    """Check a request on an engine that delivers objects, and fold its cache
    salt with the key prefix so that its prefix-cache hits stay in its scope.
    Prompt block hashes a frontend computed carry the client's salt, so the
    engine hashes the prompt itself."""
    config = vllm_config.aux_output_config
    params = request.sampling_params
    key_prefix = config.object_key_prefix
    windowed = params is not None and aux_output_window(params) is not None
    if key_prefix is None or not config.enabled or params is None:
        if windowed:
            raise VLLMValidationError(
                "aux_output_start/aux_output_end require "
                "auxiliary object-store delivery",
                parameter="aux_output_start"
                if params is not None and params.aux_output_start is not None
                else "aux_output_end",
            )
        return
    if (
        windowed
        and params.aux_output_end is None
        and params.aux_output_start
        and getattr(vllm_config, "kv_transfer_config", None) is not None
    ):
        raise _unsupported(
            "open-ended aux_output_start > 0 with a KV connector; "
            "remote KV does not carry Aux coverage",
            "aux_output_start",
        )
    if params.stop:
        raise _unsupported("stop strings; use stop_token_ids", "stop")
    if request.resumable:
        raise _unsupported("streaming input")
    # Only finite windows need private objects and a separate KV namespace.
    namespace = (
        f"{key_prefix}/windowed" if params.aux_output_end is not None else key_prefix
    )
    request.cache_salt = aux_object_cache_salt(namespace, request.cache_salt)
    request.block_hashes = None


def _unsupported(reason: str, parameter: str | None = None) -> VLLMValidationError:
    return VLLMValidationError(
        "An engine with AuxOutputConfig.object_key_prefix set does not support "
        f"{reason}.",
        parameter=parameter,
    )
