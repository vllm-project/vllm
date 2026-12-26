# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the shared `sample_from_anchor` resolution."""

from types import SimpleNamespace

import pytest

from vllm.v1.worker.gpu.spec_decode.dflash.config import resolve_sample_from_anchor


def _spec_config(hf_config: object) -> SimpleNamespace:
    return SimpleNamespace(
        draft_model_config=SimpleNamespace(hf_config=hf_config)
    )


def test_nested_flag_wins_when_the_top_level_is_absent():
    """A speculators-format checkpoint sets the flag only in dflash_config."""
    hf_config = SimpleNamespace(dflash_config={"sample_from_anchor": False})
    # dspark's family default is anchor-first; the nested flag must override it.
    assert resolve_sample_from_anchor(_spec_config(hf_config), True) is False


def test_top_level_is_used_when_dflash_config_is_silent():
    hf_config = SimpleNamespace(sample_from_anchor=False)
    assert resolve_sample_from_anchor(_spec_config(hf_config), True) is False


def test_conflicting_flags_raise():
    hf_config = SimpleNamespace(
        dflash_config={"sample_from_anchor": True}, sample_from_anchor=False
    )
    with pytest.raises(ValueError, match="Conflicting sample_from_anchor"):
        resolve_sample_from_anchor(_spec_config(hf_config), False)


def test_default_applies_when_neither_is_set():
    hf_config = SimpleNamespace()
    # dflash stays fill-in by default, dspark stays anchor-first.
    assert resolve_sample_from_anchor(_spec_config(hf_config), False) is False
    assert resolve_sample_from_anchor(_spec_config(hf_config), True) is True


def test_missing_draft_model_config_returns_the_default():
    spec_config = SimpleNamespace(draft_model_config=None)
    assert resolve_sample_from_anchor(spec_config, False) is False
    assert resolve_sample_from_anchor(spec_config, True) is True


def test_empty_dflash_config_falls_back_to_the_default():
    hf_config = SimpleNamespace(dflash_config={})
    assert resolve_sample_from_anchor(_spec_config(hf_config), True) is True
