# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for BaseRenderer.get_dec_start_token_id."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.renderers.base import BaseRenderer


class _StubRenderer(BaseRenderer):
    def render_messages(self, *args, **kwargs):  # pragma: no cover
        raise NotImplementedError


def _make_renderer(
    *,
    hf_config=None,
    hf_text_config=None,
    override_generation_config=None,
    try_get_generation_config=None,
    bos_token_id=None,
) -> _StubRenderer:
    renderer = _StubRenderer.__new__(_StubRenderer)
    model_config = SimpleNamespace(
        hf_config=hf_config if hf_config is not None else SimpleNamespace(),
    )
    if hf_text_config is not None:
        model_config.hf_text_config = hf_text_config
    if override_generation_config is not None:
        model_config.override_generation_config = override_generation_config
    if try_get_generation_config is not None:
        model_config.try_get_generation_config = try_get_generation_config
    renderer.model_config = model_config
    renderer.tokenizer = SimpleNamespace(bos_token_id=bos_token_id)
    return renderer


def test_generation_config_used_when_bos_is_none():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 7})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=None,
    )

    assert renderer.get_dec_start_token_id() == 7
    gen_cfg_fn.assert_called_once()


def test_generation_config_used_instead_of_bos_fallback():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 7})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=1,
    )

    assert renderer.get_dec_start_token_id() == 7
    gen_cfg_fn.assert_called_once()


def test_generation_config_zero_token_id_preserved():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 0})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=1,
    )

    assert renderer.get_dec_start_token_id() == 0
    gen_cfg_fn.assert_called_once()


def test_generation_config_result_is_cached():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 7})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=None,
    )

    assert renderer.get_dec_start_token_id() == 7
    assert renderer.get_dec_start_token_id() == 7
    gen_cfg_fn.assert_called_once()


def test_missing_generation_config_is_cached_and_falls_back_to_bos():
    gen_cfg_fn = MagicMock(return_value={})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=2,
    )

    assert renderer.get_dec_start_token_id() == 2
    assert renderer.get_dec_start_token_id() == 2
    gen_cfg_fn.assert_called_once()


def test_hf_config_skips_generation_config_lookup():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 99})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=5),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=1,
    )

    assert renderer.get_dec_start_token_id() == 5
    gen_cfg_fn.assert_not_called()


def test_hf_text_config_fallback_before_generation_config():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 99})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=None),
        hf_text_config=SimpleNamespace(decoder_start_token_id=11),
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=1,
    )

    assert renderer.get_dec_start_token_id() == 11
    gen_cfg_fn.assert_not_called()


def test_override_generation_config_takes_precedence():
    gen_cfg_fn = MagicMock(return_value={"decoder_start_token_id": 99})
    renderer = _make_renderer(
        hf_config=SimpleNamespace(decoder_start_token_id=5),
        override_generation_config={"decoder_start_token_id": 13},
        try_get_generation_config=gen_cfg_fn,
        bos_token_id=1,
    )

    assert renderer.get_dec_start_token_id() == 13
    gen_cfg_fn.assert_not_called()


def test_minimal_model_config_without_bos_raises():
    renderer = _make_renderer(
        hf_config=SimpleNamespace(),
        bos_token_id=None,
    )

    with pytest.raises(RuntimeError, match="Cannot find decoder start token id"):
        renderer.get_dec_start_token_id()
