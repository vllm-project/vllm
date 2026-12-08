# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock, patch

import pytest
import torch

from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.model_executor.layers.quantization.modelopt import ModelOptFp8Config


def test_nemotron_h_lm_head_receives_quant_config():
    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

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
        assert call_kwargs["quant_config"] is quant_config


# in_proj groups of a mixer with all slices in one format, and with z_proj apart.
FUSED = [("z", "x", "B", "C", "dt")]
Z_ALONE = [("z",), ("x", "B", "C", "dt")]


def make_nemotron_h(quant_config, groupings):
    """A NemotronHForCausalLM whose Mamba2 mixer `layers.<i>.mixer` has the in_proj
    groups `groupings[i]`."""
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
    from vllm.model_executor.models.nemotron_h import NemotronHForCausalLM

    mixers = [
        (f"layers.{i}.mixer", Mock(spec=MambaMixer2, in_proj_groups=groups))
        for i, groups in groupings.items()
    ]
    mock_vllm_config = Mock(quant_config=quant_config)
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
        MockModel.return_value.named_modules.return_value = mixers
        return NemotronHForCausalLM(vllm_config=mock_vllm_config)


def map_names(model, names):
    mapped = model.hf_to_vllm_mapper.apply((name, torch.empty(0)) for name in names)
    return [(name, getattr(w, "shard_id", None)) for name, w in mapped]


def test_nemotron_h_maps_per_slice_in_proj_with_generic_entries():
    """Layers that group the slices alike share the generic `.mixer.` entries, so
    name mapping does not grow with the number of layers."""
    quant_config = ModelOptFp8Config("FP8", True, None, ["*.z_proj"])
    model = make_nemotron_h(quant_config, {1: Z_ALONE, 3: Z_ALONE})
    stacked = model.hf_to_vllm_mapper.orig_to_new_stacked
    assert [key for key in stacked if ".mixer." in key] == [
        ".mixer.x_proj.",
        ".mixer.B_proj.",
        ".mixer.C_proj.",
        ".mixer.dt_proj.",
    ]
    names = [
        "backbone.layers.1.mixer.z_proj.weight",
        "backbone.layers.3.mixer.C_proj.weight",
        # Attention q/k/v still stack.
        "backbone.layers.2.mixer.q_proj.weight",
    ]
    assert map_names(model, names) == [
        ("model.layers.1.mixer.z_proj.weight", None),
        ("model.layers.3.mixer.x_B_C_dt_proj.weight", 2),
        ("model.layers.2.mixer.qkv_proj.weight", "q"),
    ]


def test_nemotron_h_maps_per_slice_in_proj_per_layer_when_groups_differ():
    """With different groupings each layer maps by its own groups: generic entries
    from layer 3 would send layer 1's z_proj, kept alone, into an in_proj."""
    quant_config = ModelOptFp8Config("FP8", True, None, ["*.layers.1.mixer.z_proj"])
    model = make_nemotron_h(quant_config, {1: Z_ALONE, 3: FUSED})
    names = [
        "backbone.layers.1.mixer.z_proj.weight",
        "backbone.layers.3.mixer.z_proj.weight",
        "backbone.layers.1.mixer.C_proj.weight",
        "backbone.layers.3.mixer.C_proj.weight",
        # Layer 1's entries leave layer 11 alone, and attention q/k/v still stack.
        "backbone.layers.11.mixer.C_proj.weight",
        "backbone.layers.2.mixer.q_proj.weight",
    ]
    assert map_names(model, names) == [
        ("model.layers.1.mixer.z_proj.weight", None),
        ("model.layers.3.mixer.in_proj.weight", 0),
        ("model.layers.1.mixer.x_B_C_dt_proj.weight", 2),
        ("model.layers.3.mixer.in_proj.weight", 3),
        ("model.layers.11.mixer.C_proj.weight", None),
        ("model.layers.2.mixer.qkv_proj.weight", "q"),
    ]


def test_nemotron_h_rejects_per_slice_in_proj_with_one_format_for_all_slices():
    """A config without per-layer formats would put an unquantized z_proj into a
    quantized in_proj, so per-slice tensors load only unquantized or with ModelOpt."""
    name = "backbone.layers.1.mixer.C_proj.weight"
    unquantized = make_nemotron_h(None, {1: FUSED})
    assert map_names(unquantized, [name]) == [
        ("model.layers.1.mixer.in_proj.weight", 3)
    ]
    fp8 = make_nemotron_h(Fp8Config(), {1: FUSED})
    assert map_names(fp8, [name]) == [("model.layers.1.mixer.C_proj.weight", None)]
    with pytest.raises(ValueError, match=r"C_proj.*not supported with fp8"):
        fp8.load_weights([(name, torch.empty(0))])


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
