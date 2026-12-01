# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`tree_head`: the setups and the request parameters it refuses."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vllm import SamplingParams
from vllm.config import SpeculativeConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import StructuredOutputsParams

# An existing file: the checkpoint is not read before the drafter is loaded.
TREE_HEAD = __file__


def _tree_head_config(
    architecture: str = "LiLiCorrDraftModel", **overrides
) -> SpeculativeConfig:
    """The supported setup, built without the constructor: a real
    `SpeculativeConfig` of this setup needs a draft model on disk. The tests
    therefore call its `tree_head` validator, `_verify_tree_head`, directly."""
    fields: dict[str, Any] = dict(
        tree_head=TREE_HEAD,
        method="dflash",
        draft_model_config=SimpleNamespace(architectures=[architecture]),
        num_speculative_tokens=7,
        draft_sample_method="greedy",
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        num_speculative_tokens_per_batch_size=None,
    )
    fields.update(overrides)
    config = object.__new__(SpeculativeConfig)
    for name, value in fields.items():
        setattr(config, name, value)
    return config


DRAFTERS = "method='dflash' with a LiLiCorr draft model, or method='solospec'"


@pytest.mark.parametrize(
    ("overrides", "unmet"),
    [
        ({"method": "dspark"}, DRAFTERS),
        ({"architecture": "DFlash2DraftModel"}, DRAFTERS),
        ({"num_speculative_tokens": 31}, "num_speculative_tokens <= 30"),
        ({"enable_adaptive_verification": True}, "enable_adaptive_verification=False"),
        (
            {"num_speculative_tokens_per_batch_size": [(1, 8, 7)]},
            "no num_speculative_tokens_per_batch_size",
        ),
        ({"draft_sample_method": "probabilistic"}, "draft_sample_method='greedy'"),
        ({"rejection_sample_method": "block"}, "rejection_sample_method='standard'"),
        (
            {"tree_head": "/no/such/head.pt"},
            "an existing checkpoint file or 'headless', got '/no/such/head.pt'",
        ),
    ],
)
def test_tree_head_rejects_unsupported_setups(overrides, unmet):
    """The error names the unmet requirement and no other."""
    with pytest.raises(ValueError) as exc_info:
        _tree_head_config(**overrides)._verify_tree_head()
    assert str(exc_info.value) == f"tree_head requires {unmet}"


def test_tree_head_accepts_solospec():
    """SoloSpec drafts with the target: there is no draft model to check."""
    options = {"adapter_path": "adapter"}
    config = SpeculativeConfig(
        method="solospec",
        num_speculative_tokens=11,
        tree_head=TREE_HEAD,
        speculator_options=options,
    )
    assert config.tree_head == TREE_HEAD
    # The headless tree head has no checkpoint.
    config = SpeculativeConfig(
        method="solospec",
        num_speculative_tokens=11,
        tree_head="headless",
        speculator_options=options,
    )
    assert config.tree_head == "headless"
    with pytest.raises(ValueError, match="tree_head requires num_speculative_tokens"):
        SpeculativeConfig(
            method="solospec",
            num_speculative_tokens=31,
            tree_head=TREE_HEAD,
            speculator_options=options,
        )


def test_tree_head_is_validated_at_construction():
    with pytest.raises(ValueError, match="tree_head requires method='dflash'"):
        SpeculativeConfig(method="ngram", num_speculative_tokens=7, tree_head=TREE_HEAD)
    with pytest.raises(ValueError, match="tree_hedge_weight"):
        SpeculativeConfig(
            method="ngram", num_speculative_tokens=7, tree_hedge_weight=1.5
        )


@pytest.mark.parametrize("num_speculative_tokens", [1, 11, 30])
def test_tree_head_takes_any_depth_of_the_kernels(num_speculative_tokens):
    """The head's depth, checked against its checkpoint at load."""
    config = _tree_head_config(num_speculative_tokens=num_speculative_tokens)
    config._verify_tree_head()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"presence_penalty": 0.5},
        {"frequency_penalty": 0.5},
        {"repetition_penalty": 1.1},
        {"bad_words": ["foo"]},
        {"min_tokens": 2},
        {"allowed_token_ids": [0, 1]},
        {"logprobs": 1},
        {"prompt_logprobs": 1},
        {"prompt_logprob_token_ids": np.array([[0, 1]])},
        {"logprob_token_ids": [0, 1]},
        {"structured_outputs": StructuredOutputsParams(regex="a+")},
        {"thinking_token_budget": 8},
    ],
)
def test_tree_head_rejects_unsupported_request_params(kwargs: dict):
    params = SamplingParams(**kwargs)
    (name,) = kwargs

    # `SamplingParams.verify` runs this check, but it also needs a `ModelConfig`.
    with pytest.raises(VLLMValidationError, match=rf"TreeFlash.*: {name}\.$"):
        params._validate_spec_decode(_tree_head_config())
    # The chain serves the same request.
    params._validate_spec_decode(_tree_head_config(tree_head=None))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "seed": 1234},
        # A one-token request is sampled before any draft is verified.
        {"max_tokens": 1, "logprobs": 5, "prompt_logprobs": 1},
        {"max_tokens": 1, "logprob_token_ids": [0, 1]},
        {"max_tokens": 1, "prompt_logprob_token_ids": np.array([[0, 1]])},
    ],
)
def test_tree_head_accepts_supported_request_params(kwargs: dict):
    SamplingParams(**kwargs)._validate_spec_decode(_tree_head_config())
