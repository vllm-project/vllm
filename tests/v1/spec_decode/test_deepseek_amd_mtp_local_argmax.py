# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`get_top_tokens` on the ROCm DeepSeek V4 and V3.2 MTP drafters.

The speculator opts into `use_local_argmax_reduction` by probing the draft
model for `get_top_tokens`, and expects it to select the same greedy draft
token as the full-vocab argmax over `compute_logits`, using the head of the
MTP layer chosen by `spec_step_idx`.
"""

from types import SimpleNamespace
from typing import TypeVar
from unittest import mock

import pytest
import torch
from transformers import PreTrainedConfig

from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mhc import HCHeadOp
from vllm.model_executor.models.deepseek_mtp import SharedHead
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip(
        "get_top_tokens is implemented on the ROCm DeepSeek MTP drafters only.",
        allow_module_level=True,
    )

from vllm.models.deepseek_v4.amd.mtp import (  # noqa: E402
    DeepSeekV4MTP,
    DeepSeekV4MultiTokenPredictor,
)
from vllm.models.deepseek_v32.amd.mtp import (  # noqa: E402
    DeepseekV32MTP,
    DeepseekV32MultiTokenPredictor,
)

DEVICE_TYPE = current_platform.device_type
START_LAYER_IDX = 61
HIDDEN_SIZE = 4096
HC_MULT = 4
RMS_NORM_EPS = 1e-6
HC_EPS = 1e-6
_EMBEDDING = "vllm.model_executor.layers.vocab_parallel_embedding"
_Predictor = TypeVar("_Predictor", bound=torch.nn.Module)


def _config(vocab_size: int) -> PreTrainedConfig:
    config = PreTrainedConfig()
    config.hidden_size = HIDDEN_SIZE
    config.vocab_size = vocab_size
    config.rms_norm_eps = RMS_NORM_EPS
    return config


def _shared_head(
    config: PreTrainedConfig, generator: torch.Generator, vary_norm: bool
) -> SharedHead:
    with (
        mock.patch(f"{_EMBEDDING}.get_tensor_model_parallel_rank", return_value=0),
        mock.patch(
            f"{_EMBEDDING}.get_tensor_model_parallel_world_size", return_value=1
        ),
    ):
        shared_head = SharedHead(config=config, prefix="shared_head")
    assert shared_head.head is not None
    with torch.no_grad():
        shared_head.head.weight.normal_(0.0, 0.02, generator=generator)
        if vary_norm:
            # The argmax is invariant to the norm's per-row rescale, so a
            # uniform gain would hide a skipped shared_head norm.
            shared_head.norm.weight.normal_(1.0, 0.5, generator=generator)
    return shared_head.to(device=DEVICE_TYPE, dtype=torch.bfloat16)


def _bare_predictor(
    cls: type[_Predictor], layers: list[SimpleNamespace], vocab_size: int
) -> _Predictor:
    predictor = object.__new__(cls)
    torch.nn.Module.__init__(predictor)
    predictor.layers = {
        str(START_LAYER_IDX + i): layer for i, layer in enumerate(layers)
    }
    predictor.mtp_start_layer_idx = START_LAYER_IDX
    predictor.num_mtp_layers = len(layers)
    predictor.logits_processor = LogitsProcessor(vocab_size)
    return predictor


def _make_v4_predictor(
    vocab_size: int, num_mtp_layers: int = 1
) -> DeepSeekV4MultiTokenPredictor:
    config = _config(vocab_size)
    generator = torch.Generator().manual_seed(7)
    layers = []
    for _ in range(num_mtp_layers):
        shared_head = _shared_head(config, generator, vary_norm=True)
        hc_head_fn = torch.randn(
            HC_MULT, HC_MULT * HIDDEN_SIZE, dtype=torch.float32, generator=generator
        )
        # Non-zero scale and base, so a skipped hc_head mix is visible.
        scale = torch.randn(1, dtype=torch.float32, generator=generator) * 0.1
        base = torch.randn(HC_MULT, dtype=torch.float32, generator=generator) * 0.1
        layers.append(
            SimpleNamespace(
                config=config,
                hc_mult=HC_MULT,
                hc_eps=HC_EPS,
                rms_norm_eps=RMS_NORM_EPS,
                hc_head_op=HCHeadOp(),
                hc_head_fn=(hc_head_fn * 1e-4).to(DEVICE_TYPE),
                hc_head_scale=scale.to(DEVICE_TYPE),
                hc_head_base=base.to(DEVICE_TYPE),
                shared_head=shared_head,
            )
        )
    return _bare_predictor(DeepSeekV4MultiTokenPredictor, layers, vocab_size)


def _make_v32_predictor(
    vocab_size: int, num_mtp_layers: int = 1
) -> DeepseekV32MultiTokenPredictor:
    config = _config(vocab_size)
    generator = torch.Generator().manual_seed(7)
    layers = [
        SimpleNamespace(shared_head=_shared_head(config, generator, vary_norm=False))
        for _ in range(num_mtp_layers)
    ]
    return _bare_predictor(DeepseekV32MultiTokenPredictor, layers, vocab_size)


MODELS = [
    pytest.param((_make_v4_predictor, HC_MULT * HIDDEN_SIZE), id="dsv4"),
    pytest.param((_make_v32_predictor, HIDDEN_SIZE), id="dsv32"),
]


def _hidden_states(num_tokens: int, seed: int, width: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(
        num_tokens, width, dtype=torch.float32, generator=generator
    )
    return hidden_states.to(device=DEVICE_TYPE, dtype=torch.bfloat16)


def _assert_selects_max_logit(top: torch.Tensor, logits: torch.Tensor) -> None:
    """The selected token must carry the row's maximum logit.

    Logits are bf16, so rows can tie for the maximum and no single index is
    the right answer; compare the values the two paths select.
    """
    assert top.shape == (logits.shape[0],)
    selected = logits.gather(1, top.unsqueeze(1)).squeeze(1)
    assert torch.equal(selected, logits.max(dim=-1).values)


@pytest.mark.parametrize("model", MODELS)
def test_get_top_tokens_matches_full_argmax(default_vllm_config, model):
    """Same draft token as the path taken when the reduction is off."""
    make_predictor, width = model
    predictor = make_predictor(vocab_size=512)

    for num_tokens in (1, 16, 128):
        hidden_states = _hidden_states(num_tokens, seed=11, width=width)

        logits = predictor.compute_logits(hidden_states)
        top = predictor.get_top_tokens(hidden_states)

        assert top.dtype == torch.int64
        _assert_selects_max_logit(top, logits)


@pytest.mark.parametrize("model", MODELS)
def test_get_top_tokens_honors_padded_vocab(default_vllm_config, model):
    """Padding entries above `org_vocab_size` must never win the argmax."""
    make_predictor, width = model
    vocab_size = 500
    predictor = make_predictor(vocab_size)
    head = predictor.layers[str(START_LAYER_IDX)].shared_head.head
    assert head.shard_indices.num_org_vocab_padding > 0

    hidden_states = _hidden_states(32, seed=13, width=width)
    logits = predictor.compute_logits(hidden_states)
    top = predictor.get_top_tokens(hidden_states)

    _assert_selects_max_logit(top, logits)
    assert (top < vocab_size).all()


@pytest.mark.parametrize("model", MODELS)
def test_get_top_tokens_routes_to_the_step_s_head(default_vllm_config, model):
    """`spec_step_idx` selects the same head as `compute_logits`."""
    make_predictor, width = model
    predictor = make_predictor(vocab_size=512, num_mtp_layers=2)
    hidden_states = _hidden_states(16, seed=17, width=width)

    tops = []
    for spec_step_idx in (0, 1, 2, 3):
        logits = predictor.compute_logits(hidden_states, spec_step_idx)
        tops.append(predictor.get_top_tokens(hidden_states, spec_step_idx))
        _assert_selects_max_logit(tops[-1], logits)

    assert not torch.equal(tops[0], tops[1])
    assert torch.equal(tops[2], tops[0])
    assert torch.equal(tops[3], tops[1])


@pytest.mark.parametrize("wrapper_cls", [DeepSeekV4MTP, DeepseekV32MTP])
def test_wrapper_forwards_spec_step_idx(wrapper_cls):
    """The wrapper is what the speculator probes, so it must forward the step."""
    hidden_states = torch.empty(0)
    wrapper = object.__new__(wrapper_cls)
    wrapper.model = SimpleNamespace(get_top_tokens=lambda *args: args)

    assert wrapper_cls.get_top_tokens(wrapper, hidden_states, 2) == (hidden_states, 2)
    assert wrapper_cls.get_top_tokens(wrapper, hidden_states) == (hidden_states, 0)
