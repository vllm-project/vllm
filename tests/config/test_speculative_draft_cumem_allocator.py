# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Drafts that rebuild a VllmConfig around the draft ModelConfig (e.g. Qwen4Exp
MTP) must pass the same KV connector / allocator validation as the target."""

from dataclasses import replace

import pytest

from vllm.config import (
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
from vllm.platforms import current_platform

AR_MODEL = "vllm/llama-68m"  # public; only config/tokenizer files are fetched


@pytest.mark.cpu_test
def test_draft_vllm_config_keeps_cumem_allocator(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # CPU builds do not ship the cumem extension; only config logic is tested.
    monkeypatch.setattr(
        type(current_platform), "is_cumem_allocator_available", lambda self: True
    )
    model_config = ModelConfig(AR_MODEL, enable_cumem_allocator=True)
    speculative_config = SpeculativeConfig(
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
        model=AR_MODEL,
        method="draft_model",
        num_speculative_tokens=2,
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        speculative_config=speculative_config,
        kv_transfer_config=KVTransferConfig(
            kv_connector="OffloadingConnector", kv_role="kv_both"
        ),
    )

    draft_model_config = speculative_config.draft_model_config
    assert draft_model_config.enable_cumem_allocator
    # What Qwen4Exp MTP does in the draft worker; must not raise.
    replace(vllm_config, model_config=draft_model_config)
