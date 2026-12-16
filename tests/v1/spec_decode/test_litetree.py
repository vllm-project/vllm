# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiteTree server wiring: which layer classes the target model is built
from, and which requests the engine admits. The generic tree support is
tested in `test_tree_utils_*.py`, the speculator in
`test_litetree_speculator.py`, the tree head in `test_litetree_head.py`."""

from types import SimpleNamespace
from typing import Any

import pytest

from tests.models.nemotron_h.utils import HEAD_SERVED_CONFIG, requires_tree_kernels
from vllm.config import SpeculativeConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.exceptions import VLLMValidationError
from vllm.models.nemotron_h.common import model as nemotron_h
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.engine.input_processor import InputProcessor

# The speculator config class that the LiLiCorr draft model declares.
LILICORR_CONFIG = (
    "vllm.v1.worker.gpu.spec_decode.lilicorr.config.LiLiCorrSpeculatorConfig"
)


def make_speculative_config(litetree: bool) -> SpeculativeConfig:
    """The speculative config of a server with a LiLiCorr drafter, as far as
    the layers of the target and the admission of a request read it. With
    `litetree` the config of the draft model declares a tree head, which is
    what turns LiteTree on."""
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


def admit(params: SamplingParams, litetree: bool) -> None:
    """Run the admission checks of the engine for a request to a server with
    a LiLiCorr drafter, with or without a tree head."""
    processor = SimpleNamespace(
        model_config=SimpleNamespace(
            is_diffusion=False,
            max_logprobs=20,
            max_model_len=1024,
            return_sampling_mask=False,
            enable_trace_replay=False,
            get_vocab_size=lambda: 1024,
        ),
        vllm_config=SimpleNamespace(
            # With a reasoning parser, which a thinking budget requires.
            reasoning_config=SimpleNamespace(enabled=True),
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        ),
        speculative_config=make_speculative_config(litetree),
        structured_outputs_config=None,
        tokenizer=None,
        validate_logits_processors_params=lambda params: None,
        resolve_watermarking=lambda params: False,
        _validate_spec_tree_params=InputProcessor._validate_spec_tree_params,
    )
    InputProcessor._validate_params(processor, params, ("generate",))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"logprobs": 1},
        {"logprob_token_ids": [1, 2]},
        {"repetition_penalty": 1.1},
        {"frequency_penalty": 0.5},
        {"presence_penalty": 0.5},
        {"bad_words": ["foo"]},
        {"thinking_token_budget": 16},
        {"structured_outputs": StructuredOutputsParams(regex="a+")},
    ],
)
def test_litetree_refuses_what_tree_verification_does_not_serve(kwargs):
    """A LiteTree config drafts trees, so the engine admits its requests by
    the rule of tree verification
    (`InputProcessor._validate_spec_tree_params`): logprobs, and the features
    that read the rows before a row as its history, are refused, each by its
    name. The same server with the chain drafter admits them."""
    (name,) = kwargs
    refusal = f"{name} is not supported with tree speculative decoding"

    with pytest.raises(VLLMValidationError, match=refusal):
        admit(SamplingParams(**kwargs), litetree=True)
    admit(SamplingParams(**kwargs), litetree=False)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 20},
        {"min_p": 0.1},
        {"min_tokens": 4},
        {"logit_bias": {0: 1.0}},
        {"allowed_token_ids": [0, 1]},
        {"prompt_logprobs": 1},
        {"prompt_logprob_token_ids": [[1, 2]]},
    ],
)
def test_litetree_admits_what_tree_verification_admits(kwargs):
    """LiteTree adds no rule of its own to the admission of a request: what
    `InputProcessor._validate_spec_tree_params` does not refuse is admitted,
    such as `min_tokens`, a logit bias, a token allow-list and prompt
    logprobs."""
    admit(SamplingParams(**kwargs), litetree=True)
