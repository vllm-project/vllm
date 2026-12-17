# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree server wiring: which layer classes the target model is built
from. The generic tree support is tested in `test_tree_utils_*.py`, the tree
head in `test_litetree_head.py`."""

from types import SimpleNamespace
from typing import Any

import pytest

from tests.models.nemotron_h.utils import HEAD_SERVED_CONFIG, requires_tree_kernels
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.models.nemotron_h.common import model as nemotron_h

# The speculator config class that the LiLiCorr draft model declares.
LILICORR_CONFIG = (
    "vllm.v1.worker.gpu.spec_decode.lilicorr.config.LiLiCorrSpeculatorConfig"
)


def make_speculative_config(litetree: bool) -> SpeculativeConfig:
    """The speculative config of a server with a LiLiCorr drafter, as far as
    the layers of the target read it. With `litetree` the config of the
    draft model declares a tree head, which is what turns LiteTree on."""
    num_drafts = HEAD_SERVED_CONFIG.num_drafts
    dflash_config: dict[str, Any] = {"lilicorr_enabled": True}
    if litetree:
        dflash_config.update(litetree_enabled=True, litetree_num_drafts=num_drafts)
    hf_config = SimpleNamespace(dflash_config=dflash_config)
    # The config's own `speculator_config` reads the method and the draft
    # model's config. Built without the constructor, which loads that config
    # from a checkpoint.
    speculative_config = object.__new__(SpeculativeConfig)
    object.__setattr__(speculative_config, "method", "dflash")
    object.__setattr__(
        speculative_config,
        "draft_model_config",
        SimpleNamespace(hf_config=hf_config, speculator_config_class=LILICORR_CONFIG),
    )
    # A LiteTree server drafts a token per draft row of its tree head.
    object.__setattr__(speculative_config, "num_speculative_tokens", num_drafts)
    object.__setattr__(speculative_config, "enable_adaptive_verification", False)
    object.__setattr__(speculative_config, "rejection_sample_method", "standard")
    return speculative_config


@requires_tree_kernels
@pytest.mark.parametrize("litetree", [False, True])
def test_tree_layers_are_built_only_with_litetree(monkeypatch, litetree):
    """When the config of the draft model declares a tree head, the Mamba
    layer and the attention layer of the model are built from the tree
    classes of the `nvidia` folder, otherwise from the stock ones."""
    from vllm.models.nemotron_h.nvidia import tree_attention, tree_mamba

    vllm_config = VllmConfig()
    vllm_config.speculative_config = make_speculative_config(litetree)
    tp_group = SimpleNamespace(world_size=1, rank_in_group=0)
    monkeypatch.setattr(parallel_state, "get_tp_group", lambda: tp_group)
    # The class a constructor picks is recorded, not built.
    monkeypatch.setattr(nemotron_h, "MambaMixer2", lambda **kwargs: "stock")
    monkeypatch.setattr(tree_mamba, "TreeMambaMixer2", lambda **kwargs: "tree")
    monkeypatch.setattr(
        nemotron_h, "Attention", lambda *args, attn_backend, **kwargs: attn_backend
    )
    # Every field of the model config that the two constructors read.
    fields = (
        "hidden_size num_attention_heads num_key_value_heads head_dim ssm_state_size "
        "conv_kernel mamba_num_heads mamba_head_dim use_conv_bias use_bias n_groups "
        "layer_norm_epsilon mamba_hidden_act"
    )
    config = SimpleNamespace(**dict.fromkeys(fields.split(), 4))

    with set_current_vllm_config(vllm_config):
        mixer = nemotron_h.NemotronHMambaDecoderLayer(config, layer_idx=0).mixer
        attn_backend = nemotron_h.NemotronHAttention(config, layer_idx=0).attn

    assert mixer == ("tree" if litetree else "stock")
    tree_backend = tree_attention.TreeVerifyFlashInferBackend
    assert attn_backend is (tree_backend if litetree else None)
