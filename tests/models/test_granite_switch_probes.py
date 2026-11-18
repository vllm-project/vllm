# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for Granite Switch activation probes.

A probe slot shares the adapter-index machinery with LoRA slots but must never
reach the LoRA kernel, and its verdict must come out as one of its label words.
Each of those is a silent-misrouting failure rather than an error, so this file
pins the config validation, the index split, the head and the logit rewrite.

CPU only; no GPU, no network and no checkpoint required.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.granite_switch import (
    GraniteSwitchForCausalLM,
    SwitchedProbeHead,
    build_adapter_kind_lut,
    split_adapter_indices,
)
from vllm.transformers_utils.configs.granite_switch import (
    SWITCH_CACHE_LAYERS,
    GraniteSwitchConfig,
)

NUM_DECODER_LAYERS = 4


def _config(**overrides) -> GraniteSwitchConfig:
    """A tiny 3-slot config: two LoRA slots and one probe in slot 2."""
    kwargs = dict(
        num_adapters=3,
        adapter_token_ids=[100, 101, 102],
        adapter_substitute_token_ids=[10, 11, 12],
        adapter_ranks=[8, 8, 8],
        max_lora_rank=8,
        adapter_kinds=["lora", "probe", "lora"],
        probe_label_token_ids=[None, [7, 8, 9], None],
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=NUM_DECODER_LAYERS + SWITCH_CACHE_LAYERS,
        vocab_size=128,
    )
    kwargs.update(overrides)
    return GraniteSwitchConfig(**kwargs)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


def test_derives_probe_fields() -> None:
    cfg = _config()
    assert cfg.probe_num_labels_per_slot == [0, 3, 0]
    assert cfg.max_probe_labels == 3
    assert cfg.probe_control_token_ids == [101]


def test_probe_control_ids_skip_a_leading_base_reset_token() -> None:
    cfg = _config(
        adapter_token_ids=[99, 100, 101, 102],
        adapter_substitute_token_ids=[9, 10, 11, 12],
    )
    assert cfg.probe_control_token_ids == [101]


def test_defaults_every_slot_to_lora() -> None:
    cfg = _config(adapter_kinds=None, probe_label_token_ids=None)
    assert cfg.adapter_kinds == ["lora", "lora", "lora"]
    assert cfg.max_probe_labels == 0
    assert cfg.probe_control_token_ids == []


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"adapter_kinds": ["lora", "probe"]}, "adapter_kinds length"),
        ({"adapter_kinds": ["lora", "classifier", "lora"]}, "must be one of"),
        ({"probe_label_token_ids": None}, "probe_label_token_ids is unset"),
        ({"probe_label_token_ids": [None, [7]]}, "probe_label_token_ids length"),
        ({"probe_label_token_ids": [None, [], None]}, "must declare its label"),
        ({"probe_label_token_ids": [None, [7, -1], None]}, "must all be >= 0"),
        ({"probe_label_token_ids": [[5], [7], None]}, "non-probe slot 0"),
        ({"probe_read_layers": [None, 1]}, "probe_read_layers length"),
        ({"probe_read_layers": [0, None, None]}, "non-probe slot 0"),
        ({"probe_read_layers": [None, NUM_DECODER_LAYERS, None]}, "must be an int"),
        ({"probe_read_layers": [None, -1, None]}, "must be an int"),
        ({"probe_read_layers": [None, True, None]}, "must be an int"),
    ],
)
def test_rejects_malformed_probe_metadata(overrides, match) -> None:
    with pytest.raises(ValueError, match=match):
        _config(**overrides)


def test_probe_fields_survive_a_dict_round_trip() -> None:
    # to_dict also writes the derived fields, which come back as kwargs.
    cfg = _config(probe_read_layers=[None, 1, None])
    reloaded = GraniteSwitchConfig.from_dict(cfg.to_dict())
    for field in (
        "adapter_kinds",
        "probe_label_token_ids",
        "probe_read_layers",
        "probe_num_labels_per_slot",
        "max_probe_labels",
        "probe_control_token_ids",
    ):
        assert getattr(reloaded, field) == getattr(cfg, field), field


def test_accepts_the_last_decoder_layer_as_read_layer() -> None:
    cfg = _config(probe_read_layers=[None, NUM_DECODER_LAYERS - 1, None])
    assert cfg.probe_read_layers == [None, NUM_DECODER_LAYERS - 1, None]


# --------------------------------------------------------------------------- #
# Index split
# --------------------------------------------------------------------------- #


def test_split_routes_probe_positions_out_of_the_lora_stream() -> None:
    lut = build_adapter_kind_lut(_config())
    assert lut is not None
    assert lut.tolist() == [False, False, True, False]

    adapter_indices = torch.tensor([0, 1, 2, 2, 3, 0])
    lora, probe = split_adapter_indices(lut, adapter_indices)
    assert lora.tolist() == [0, 1, 0, 0, 3, 0]
    assert probe.tolist() == [0, 0, 2, 2, 0, 0]


def test_split_is_identity_without_probe_slots() -> None:
    lut = build_adapter_kind_lut(
        _config(adapter_kinds=None, probe_label_token_ids=None)
    )
    assert lut is None
    adapter_indices = torch.tensor([0, 1, 2, 3])
    lora, probe = split_adapter_indices(lut, adapter_indices)
    assert lora is adapter_indices
    assert probe.tolist() == [0, 0, 0, 0]


# --------------------------------------------------------------------------- #
# Probe head
# --------------------------------------------------------------------------- #


def test_head_scores_the_selected_slot_and_zeros_the_rest() -> None:
    torch.manual_seed(0)
    head = SwitchedProbeHead(hidden_size=4, num_probe_slots=3, max_num_labels=2)
    head.weight.data.normal_()
    head.bias.data.normal_()
    x = torch.randn(3, 4)
    probe_indices = torch.tensor([0, 2, 3])

    out = head(x, probe_indices)

    assert out.shape == (3, 2)
    assert torch.equal(out[0], torch.zeros(2))
    for row, slot in ((1, 1), (2, 2)):
        expected = head.weight[slot] @ x[row] + head.bias[slot]
        torch.testing.assert_close(out[row], expected)


# --------------------------------------------------------------------------- #
# Verdict rewrite
# --------------------------------------------------------------------------- #


def _apply(logits, verdict, slot):
    cfg = _config()
    fake = SimpleNamespace(
        config=cfg,
        model=SimpleNamespace(
            probe_slot_mask_t=torch.tensor(
                [False, *[k == "probe" for k in cfg.adapter_kinds]]
            )
        ),
    )
    return GraniteSwitchForCausalLM._apply_probe_verdict(fake, logits, verdict, slot)


def test_verdict_rewrites_only_probe_rows_onto_their_label_ids() -> None:
    vocab = 16
    logits = torch.randn(3, vocab)
    original = logits.clone()
    verdict = torch.tensor([[5.0, 6.0, 7.0], [0.1, 0.9, 0.3], [1.0, 2.0, 3.0]])
    # Row 0: base. Row 1: the probe slot. Row 2: a LoRA slot, which has no
    # labels and must be left alone even though its slot id is nonzero.
    slot = torch.tensor([0.0, 2.0, 1.0])

    out = _apply(logits, verdict, slot)

    assert torch.equal(out[0], original[0])
    assert torch.equal(out[2], original[2])
    label_ids = [7, 8, 9]
    assert torch.equal(out[1, label_ids], verdict[1])
    others = [i for i in range(vocab) if i not in label_ids]
    assert torch.isinf(out[1, others]).all() and (out[1, others] < 0).all()
    assert out[1].argmax().item() == 8


def test_verdict_ignores_out_of_range_slot_values() -> None:
    # The profiling run feeds random hidden states, so the slot column can hold
    # anything; values outside the slot range must not index anything.
    logits = torch.randn(2, 16)
    original = logits.clone()
    out = _apply(logits, torch.zeros(2, 3), torch.tensor([-3.7, 1e4]))
    assert torch.equal(out, original)


def test_verdict_passes_through_missing_logits() -> None:
    assert _apply(None, torch.zeros(1, 3), torch.ones(1)) is None
