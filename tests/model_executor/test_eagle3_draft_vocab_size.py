# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail-fast guard for draft models missing both vocab sizes.

Eagle3 draft models default ``draft_vocab_size`` to the base ``vocab_size``
when the draft config omits it. When both are absent the config is broken;
construction must fail immediately with an AssertionError instead of crashing
later inside ParallelLMHead / torch.zeros.
"""

from unittest.mock import Mock, patch

import pytest


def test_eagle3_llama_missing_draft_and_base_vocab_size_fails_fast():
    from vllm.model_executor.models.llama_eagle3 import Eagle3LlamaForCausalLM

    mock_hf_config = Mock()
    mock_hf_config.draft_vocab_size = None
    mock_hf_config.vocab_size = None
    mock_hf_config.hidden_size = 256
    mock_hf_config.logit_scale = 1.0

    mock_vllm_config = Mock()
    mock_vllm_config.speculative_config.draft_model_config.hf_config = mock_hf_config

    with (
        patch("vllm.model_executor.models.llama_eagle3.LlamaModel"),
        patch("vllm.model_executor.models.llama_eagle3.ParallelLMHead"),
        patch("vllm.model_executor.models.llama_eagle3.LogitsProcessor"),
        patch(
            "vllm.model_executor.models.llama_eagle3.get_draft_quant_config",
            return_value=None,
        ),
        pytest.raises(AssertionError),
    ):
        Eagle3LlamaForCausalLM(vllm_config=mock_vllm_config)
