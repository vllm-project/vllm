# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EngineCore resolves and validates pooling params from frontends that send
the request's own values (the Rust frontend)."""

from types import SimpleNamespace

import pytest

from vllm.config import PoolerConfig, VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore


def _engine_core(supported_tasks, *, is_matryoshka=False) -> EngineCore:
    core = object.__new__(EngineCore)
    core.vllm_config = VllmConfig()
    core.vllm_config.model_config = SimpleNamespace(
        pooler_config=PoolerConfig(use_activation=False),
        served_model_name="test-model",
        embedding_size=8,
        is_matryoshka=is_matryoshka,
        matryoshka_dimensions=None,
    )
    core.mm_receiver_cache = None
    core.request_block_hasher = None
    core.prefix_hash_config = None
    core.get_supported_tasks = lambda: supported_tasks
    return core


def _preprocess(
    core: EngineCore,
    params: PoolingParams | None,
    sampling_params: SamplingParams | None = None,
) -> PoolingParams:
    request = EngineCoreRequest(
        request_id="request",
        prompt_token_ids=[1],
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=params,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    core.preprocess_add_request(request)
    assert request.pooling_params is not None
    return request.pooling_params


def test_preprocess_resolves_pooler_config_defaults():
    params = _preprocess(_engine_core(("embed",)), PoolingParams(task="embed"))

    assert params.use_activation is False
    assert params.skip_reading_prefix_cache is False


def test_preprocess_rejects_unsupported_task():
    with pytest.raises(VLLMValidationError, match="Unsupported task: 'embed'"):
        _preprocess(_engine_core(("generate",)), PoolingParams(task="embed"))


def test_preprocess_rejects_generation_on_pooling_model():
    with pytest.raises(VLLMValidationError, match="does not support generation"):
        _preprocess(_engine_core(("embed",)), None, SamplingParams())


def test_preprocess_rejects_invalid_params():
    with pytest.raises(VLLMValidationError, match="does not support Matryoshka"):
        _preprocess(_engine_core(("embed",)), PoolingParams(task="embed", dimensions=4))
