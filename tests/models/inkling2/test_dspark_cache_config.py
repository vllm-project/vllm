# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import pytest

from vllm.config import CacheConfig
from vllm.models.inkling2.nvidia.dspark import _draft_cache_config
from vllm.models.inkling2.speculator_config import Inkling2DSparkSpeculatorConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dspark.config import DSparkSpeculatorConfig


@pytest.mark.parametrize("cache_dtype", ["auto", "fp8"])
def test_draft_attention_gets_fp8_cache_config_only_for_fp8(cache_dtype):
    cache_config = CacheConfig(cache_dtype=cache_dtype)
    cache_config.sliding_window = 1024

    draft = _draft_cache_config(cache_config)

    if cache_dtype == "auto":
        assert draft is None
    else:
        # The draft's full-attention layer must not inherit the model window.
        assert draft.cache_dtype == "fp8" and draft.sliding_window is None
        assert cache_config.sliding_window == 1024


@pytest.mark.parametrize("family", [90, 120])
def test_fp8_draft_kv_is_an_sm90_opt_in(monkeypatch, family):
    monkeypatch.setattr(
        DSparkSpeculatorConfig, "apply_options", classmethod(lambda cls, spec: None)
    )
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda f: f == family
    )
    spec = SimpleNamespace(kv_cache_dtype=None)
    Inkling2DSparkSpeculatorConfig.apply_options(spec)
    assert spec.kv_cache_dtype == "auto"

    spec = SimpleNamespace(kv_cache_dtype="fp8")
    if family == 90:
        Inkling2DSparkSpeculatorConfig.apply_options(spec)
        assert spec.kv_cache_dtype == "fp8"
    else:
        with pytest.raises(ValueError, match="only supported on SM90"):
            Inkling2DSparkSpeculatorConfig.apply_options(spec)
