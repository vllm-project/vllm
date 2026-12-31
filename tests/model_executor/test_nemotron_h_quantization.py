# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, patch

import torch

from vllm.model_executor.layers.quantization.fp8 import Fp8Config


def test_nemotron_h_lm_head_receives_quant_config():
    from vllm.models.nemotron_h.common.model import NemotronHForCausalLM

    quant_config = Fp8Config()

    mock_hf_config = Mock()
    mock_hf_config.vocab_size = 128
    mock_hf_config.hidden_size = 64
    mock_hf_config.n_groups = 8

    mock_vllm_config = Mock()
    mock_vllm_config.model_config.hf_config = mock_hf_config
    mock_vllm_config.model_config.dtype = None
    mock_vllm_config.scheduler_config = Mock()
    mock_vllm_config.quant_config = quant_config

    mock_pp_group = Mock()
    mock_pp_group.is_last_rank = True

    with (
        patch("vllm.models.nemotron_h.common.model.NemotronHModel") as MockModel,
        patch("vllm.models.nemotron_h.common.model.ParallelLMHead") as MockLMHead,
        patch("vllm.models.nemotron_h.common.model.LogitsProcessor"),
        patch(
            "vllm.models.nemotron_h.common.model.get_pp_group",
            return_value=mock_pp_group,
        ),
        patch(
            "vllm.models.nemotron_h.common.model.get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        MockModel.return_value.make_empty_intermediate_tensors = Mock()
        MockModel.return_value.has_moe = False

        NemotronHForCausalLM(vllm_config=mock_vllm_config)

        MockLMHead.assert_called_once()
        call_kwargs = MockLMHead.call_args.kwargs
        assert call_kwargs["quant_config"] is quant_config


def test_relu2_fp8_fusion_uses_registry():
    from vllm.models.nemotron_h.common.model import NemotronHMLP

    projected = torch.empty((1, 1), dtype=torch.bfloat16)
    fused = Mock()
    act_fn = Mock()
    down_proj = Mock(side_effect=lambda x: (x, None))

    mlp = NemotronHMLP.__new__(NemotronHMLP)
    torch.nn.Module.__init__(mlp)
    mlp.up_proj = Mock(return_value=(projected, None))
    mlp.down_proj = down_proj
    mlp.act_fn = act_fn

    with patch(
        "vllm.models.nemotron_h.common.model.maybe_fused_act_quant",
        return_value=fused,
    ) as maybe_fused:
        result = mlp(Mock())

    maybe_fused.assert_called_once_with(act_fn, projected, down_proj)
    act_fn.assert_not_called()
    assert result is fused
