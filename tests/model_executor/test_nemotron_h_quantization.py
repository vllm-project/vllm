# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, patch

import torch


def test_nemotron_h_lm_head_receives_quant_config():
    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

    mock_quant_config = Mock()

    mock_hf_config = Mock()
    mock_hf_config.vocab_size = 128
    mock_hf_config.hidden_size = 64
    mock_hf_config.n_groups = 8

    mock_vllm_config = Mock()
    mock_vllm_config.model_config.hf_config = mock_hf_config
    mock_vllm_config.model_config.dtype = None
    mock_vllm_config.scheduler_config = Mock()
    mock_vllm_config.quant_config = mock_quant_config

    mock_pp_group = Mock()
    mock_pp_group.is_last_rank = True

    with (
        patch("vllm.model_executor.models.nemotron_h.NemotronHModel") as MockModel,
        patch("vllm.model_executor.models.nemotron_h.ParallelLMHead") as MockLMHead,
        patch("vllm.model_executor.models.nemotron_h.LogitsProcessor"),
        patch(
            "vllm.model_executor.models.nemotron_h.get_pp_group",
            return_value=mock_pp_group,
        ),
        patch(
            "vllm.model_executor.models.nemotron_h."
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        MockModel.return_value.make_empty_intermediate_tensors = Mock()
        MockModel.return_value.has_moe = False

        NemotronHForCausalLM(vllm_config=mock_vllm_config)

        MockLMHead.assert_called_once()
        call_kwargs = MockLMHead.call_args.kwargs
        assert call_kwargs["quant_config"] is mock_quant_config


def test_nemotron_h_maps_per_slice_in_proj_into_groups():
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

    mixer = Mock(spec=MambaMixer2)
    mixer.in_proj_groups = [("z", "x"), ("B", "C", "dt")]
    mock_vllm_config = Mock()
    mock_vllm_config.model_config.hf_config = Mock(
        vocab_size=128, hidden_size=64, n_groups=8
    )
    mock_vllm_config.model_config.dtype = None
    with (
        patch("vllm.model_executor.models.nemotron_h.NemotronHModel") as MockModel,
        patch("vllm.model_executor.models.nemotron_h.ParallelLMHead"),
        patch("vllm.model_executor.models.nemotron_h.LogitsProcessor"),
        patch(
            "vllm.model_executor.models.nemotron_h.get_pp_group",
            return_value=Mock(is_last_rank=True),
        ),
        patch(
            "vllm.model_executor.models.nemotron_h."
            "get_tensor_model_parallel_world_size",
            return_value=1,
        ),
    ):
        MockModel.return_value.has_moe = False
        MockModel.return_value.named_modules.return_value = [("layers.1.mixer", mixer)]
        mapper = NemotronHForCausalLM(vllm_config=mock_vllm_config).hf_to_vllm_mapper

    names = [
        "backbone.layers.1.mixer.C_proj.weight",
        # Layer 1's rules leave layer 11 alone, and attention q/k/v still stack.
        "backbone.layers.11.mixer.C_proj.weight",
        "backbone.layers.2.mixer.q_proj.weight",
    ]
    mapped = mapper.apply((name, torch.empty(0)) for name in names)
    assert [(name, getattr(w, "shard_id", None)) for name, w in mapped] == [
        ("model.layers.1.mixer.B_C_dt_proj.weight", 1),
        ("model.layers.11.mixer.C_proj.weight", None),
        ("model.layers.2.mixer.qkv_proj.weight", "q"),
    ]


def test_relu2_fp8_fusion_uses_registry():
    from vllm.model_executor.models.nemotron_h import NemotronHMLP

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
        "vllm.model_executor.models.nemotron_h.maybe_fused_act_quant",
        return_value=fused,
    ) as maybe_fused:
        result = mlp(Mock())

    maybe_fused.assert_called_once_with(act_fn, projected, down_proj)
    act_fn.assert_not_called()
    assert result is fused
