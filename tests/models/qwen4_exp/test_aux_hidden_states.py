# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Aux hidden-state capture for EAGLE3/DFlash2 speculative decoding.

A full forward needs GPU attention metadata, so the decoder layers here are a
minimal harness. Everything else is real: Qwen4ExpTextConfig, the
Qwen4ExpModel/ForCausalLM classes, and the eagle3_utils wiring used by the
model runner. The stubbed HC combine follows the hc_combine contract: a
missing injection applies the block output to every stream with unit weight.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen4ExpTextConfig

from vllm.model_executor.models.config import (
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.interfaces import EagleModelMixin, SupportsEagle3
from vllm.models.qwen4_exp.nvidia.model import (
    Qwen4ExpForCausalLM,
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpModel,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    get_eagle3_aux_layers_from_config,
    set_eagle3_aux_hidden_state_layers,
)

HC_COUNT = 2
HIDDEN_SIZE = 4
NUM_TOKENS = 3


def _text_config() -> Qwen4ExpTextConfig:
    return Qwen4ExpTextConfig(
        vocab_size=32,
        hidden_size=HIDDEN_SIZE,
        num_hidden_layers=2,
        hc_count=HC_COUNT,
    )


def _streams(stream0: float, stream1: float) -> torch.Tensor:
    return torch.cat(
        [
            torch.full((NUM_TOKENS, HIDDEN_SIZE), stream0),
            torch.full((NUM_TOKENS, HIDDEN_SIZE), stream1),
        ],
        dim=-1,
    )


def _hc_combine(
    hidden: torch.Tensor,
    block: torch.Tensor,
    injection: torch.Tensor | None = None,
) -> torch.Tensor:
    return (hidden.unflatten(-1, (HC_COUNT, HIDDEN_SIZE)) + block.unsqueeze(1)).flatten(
        -2
    )


class _HarnessLayer:
    def __init__(self, streams: torch.Tensor, block_value: float):
        self.ple = None
        self.mlp_hyper_connection = SimpleNamespace(combine=_hc_combine)
        self._streams = streams
        self._block = torch.full((NUM_TOKENS, HIDDEN_SIZE), block_value)
        self._injection = torch.zeros(NUM_TOKENS, HC_COUNT)

    def __call__(self, **kwargs):
        return self._streams, self._block, self._injection


def _final_mixer() -> SimpleNamespace:
    def combine_and_mix(
        hidden: torch.Tensor, block: torch.Tensor, injection: torch.Tensor | None
    ):
        combined = _hc_combine(hidden, block)
        sample = combined.unflatten(-1, (HC_COUNT, HIDDEN_SIZE)).mean(-2)
        return combined, sample, None

    return SimpleNamespace(combine_and_mix=combine_and_mix)


def _make_model(aux_hidden_state_layers: tuple[int, ...]) -> Qwen4ExpModel:
    model = object.__new__(Qwen4ExpModel)
    torch.nn.Module.__init__(model)
    model.config = _text_config()
    model.use_hc_sequence_parallel = False
    model.use_sequence_parallel = False
    model.start_layer = 0
    model.end_layer = 2
    model.aux_hidden_state_layers = aux_hidden_state_layers
    model._mtp_hidden_buffer = None
    model.layers = [
        _HarnessLayer(_streams(2.0, 4.0), 1.0),
        _HarnessLayer(_streams(10.0, 12.0), 3.0),
    ]
    model.hyper_connection_mixer = _final_mixer()
    return model


def _forward(model: Qwen4ExpModel):
    inputs_embeds = torch.zeros(NUM_TOKENS, HIDDEN_SIZE)
    positions = torch.arange(NUM_TOKENS)
    with patch(
        "vllm.models.qwen4_exp.nvidia.model.get_pp_group",
        return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True),
    ):
        return model.forward(None, positions, None, inputs_embeds, None, None, None)


def test_forward_returns_aux_hidden_states_tuple() -> None:
    """Aux taps are captured after each configured layer as single streams."""
    model = _make_model((1, 2))
    hidden_states, aux_hidden_states = _forward(model)

    # Final-mixer sample stream: combined (10+3, 12+3) averaged -> 14.
    assert torch.equal(hidden_states, torch.full((NUM_TOKENS, HIDDEN_SIZE), 14.0))
    assert len(aux_hidden_states) == 2
    # Tap after layer 0: combined (2+1, 4+1) averaged -> 4.
    assert torch.equal(aux_hidden_states[0], torch.full((NUM_TOKENS, HIDDEN_SIZE), 4.0))
    # Tap after layer 1: combined (10+3, 12+3) averaged -> 14.
    assert torch.equal(
        aux_hidden_states[1], torch.full((NUM_TOKENS, HIDDEN_SIZE), 14.0)
    )


def test_forward_without_aux_layers_returns_single_tensor() -> None:
    model = _make_model(())
    hidden_states = _forward(model)

    assert isinstance(hidden_states, torch.Tensor)
    assert torch.equal(hidden_states, torch.full((NUM_TOKENS, HIDDEN_SIZE), 14.0))


def test_eagle3_interface_wiring() -> None:
    assert SupportsEagle3 in Qwen4ExpForCausalLM.__mro__
    assert SupportsEagle3 in Qwen4ExpForConditionalGeneration.__mro__
    assert EagleModelMixin in Qwen4ExpModel.__mro__


def test_set_eagle3_aux_layers_end_to_end() -> None:
    """The runner's aux-layer setup reaches the model through the protocol."""
    model = _make_model(())
    causal_lm = object.__new__(Qwen4ExpForCausalLM)
    torch.nn.Module.__init__(causal_lm)
    causal_lm.model = model

    spec_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(
                eagle_aux_hidden_state_layer_ids=None,
                dflash_config={"target_layer_ids": [19, 23, 27, 31, 35]},
                dspark_target_layer_ids=None,
                target_layer_ids=None,
                model_type=None,
            )
        )
    )
    assert get_eagle3_aux_layers_from_config(spec_config) == (20, 24, 28, 32, 36)

    set_eagle3_aux_hidden_state_layers(causal_lm, spec_config)
    assert model.aux_hidden_state_layers == (20, 24, 28, 32, 36)


def _spec_gate_vllm_config(method: str | None):
    text_config = SimpleNamespace(
        hc_count=HC_COUNT,
        ple_layer_ids=[],
        indexer_n_heads=None,
        mamba_ssm_dtype=None,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text_config),
        cache_config=SimpleNamespace(mamba_ssm_cache_dtype="auto"),
        parallel_config=SimpleNamespace(
            use_sequence_parallel_moe=False,
            pipeline_parallel_size=1,
            enable_dbo=False,
            ubatch_size=1,
        ),
        speculative_config=None if method is None else SimpleNamespace(method=method),
    )


@pytest.mark.parametrize("method", ["mtp", "ngram", "ngram_gpu", "dflash"])
def test_spec_gate_accepts_supported_methods(method: str) -> None:
    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
        _spec_gate_vllm_config(method)
    )


def test_spec_gate_rejects_other_methods() -> None:
    with pytest.raises(NotImplementedError):
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(
            _spec_gate_vllm_config("eagle3")
        )
