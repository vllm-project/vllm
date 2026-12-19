# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which CUDA architectures accept `indexer_kv_dtype='mxfp4'` for the DeepSeek
sparse indexer: DeepGEMM has MXFP4 MQA logits kernels for SM100 and SM120."""

import pytest

from vllm.config import AttentionConfig, VllmConfig
from vllm.v1.attention.backends.mla import indexer


def _mxfp4_config_on_cuda(monkeypatch: pytest.MonkeyPatch, family: int) -> VllmConfig:
    config = VllmConfig(attention_config=AttentionConfig(indexer_kv_dtype="mxfp4"))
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
@pytest.mark.parametrize("family", [100, 120])
def test_mxfp4_indexer_cache_accepted_on_blackwell(
    monkeypatch: pytest.MonkeyPatch, family: int
) -> None:
    config = _mxfp4_config_on_cuda(monkeypatch, family)

    assert indexer.dsa_indexer_uses_fp4(config)


@pytest.mark.cpu_test
@pytest.mark.parametrize("family", [80, 90])
def test_mxfp4_indexer_cache_rejected_before_blackwell(
    monkeypatch: pytest.MonkeyPatch, family: int
) -> None:
    config = _mxfp4_config_on_cuda(monkeypatch, family)

    with pytest.raises(ValueError, match="indexer_kv_dtype='mxfp4' requires"):
        indexer.dsa_indexer_uses_fp4(config)
