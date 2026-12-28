# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which CUDA architectures and models accept `indexer_kv_dtype='mxfp4'` for the
DeepSeek sparse indexer: DeepGEMM has MXFP4 MQA logits kernels for SM100 and
SM120, and SM120 is validated for DeepSeek-V4 and V4.1 only."""

from types import SimpleNamespace

import pytest

from vllm.config import AttentionConfig, VllmConfig
from vllm.v1.attention.backends.mla import indexer


def _mxfp4_config_on_cuda(
    monkeypatch: pytest.MonkeyPatch, family: int, model_type: str = "deepseek_v4"
) -> VllmConfig:
    config = VllmConfig(attention_config=AttentionConfig(indexer_kv_dtype="mxfp4"))
    monkeypatch.setattr(
        config,
        "model_config",
        SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type)),
    )
    monkeypatch.setattr(indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(indexer.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(indexer.current_platform, "is_xpu", lambda: False)
    monkeypatch.setattr(
        indexer.current_platform,
        "is_device_capability_family",
        lambda cap, device_id=0: cap // 10 == family // 10,
    )
    return config


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("family", "model_type"),
    [(100, "deepseek_v4"), (120, "deepseek_v4"), (120, "deepseek_v41")],
)
def test_mxfp4_indexer_cache_accepted_on_blackwell(
    monkeypatch: pytest.MonkeyPatch, family: int, model_type: str
) -> None:
    config = _mxfp4_config_on_cuda(monkeypatch, family, model_type)

    assert indexer.dsa_indexer_uses_fp4(config)


@pytest.mark.cpu_test
def test_mxfp4_indexer_cache_on_sm120_rejects_other_dsa_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _mxfp4_config_on_cuda(monkeypatch, 120, model_type="deepseek_v32")

    with pytest.raises(ValueError, match="on sm_12x is only supported for"):
        indexer.dsa_indexer_uses_fp4(config)


@pytest.mark.cpu_test
@pytest.mark.parametrize("family", [80, 90])
def test_mxfp4_indexer_cache_rejected_before_blackwell(
    monkeypatch: pytest.MonkeyPatch, family: int
) -> None:
    config = _mxfp4_config_on_cuda(monkeypatch, family)

    with pytest.raises(ValueError, match="indexer_kv_dtype='mxfp4' requires"):
        indexer.dsa_indexer_uses_fp4(config)
