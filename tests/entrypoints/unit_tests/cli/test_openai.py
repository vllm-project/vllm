# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the `vllm chat` / `vllm complete` CLI model resolution."""

import argparse
from unittest.mock import MagicMock, patch

import pytest

from vllm.entrypoints.cli.openai import _interactive_cli


def _args(model_name: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(
        url="http://localhost:8000/v1",
        api_key=None,
        model_name=model_name,
    )


def test_interactive_cli_empty_model_list_raises_clear_error():
    """An empty /v1/models list must surface a clear error, not IndexError."""
    client = MagicMock()
    client.models.list.return_value.data = []

    with (
        patch("vllm.entrypoints.cli.openai.OpenAI", return_value=client),
        pytest.raises(ValueError, match="No models found"),
    ):
        _interactive_cli(_args())


def test_interactive_cli_selects_first_model_when_list_is_nonempty():
    """With models available, the first model's id is used."""
    first_model = MagicMock()
    first_model.id = "first-model"
    client = MagicMock()
    client.models.list.return_value.data = [first_model, MagicMock()]

    with patch("vllm.entrypoints.cli.openai.OpenAI", return_value=client):
        model_name, returned_client = _interactive_cli(_args())

    assert model_name == "first-model"
    assert returned_client is client


def test_interactive_cli_explicit_model_name_skips_list_lookup():
    """--model-name is honored without querying /v1/models."""
    client = MagicMock()

    with patch("vllm.entrypoints.cli.openai.OpenAI", return_value=client):
        model_name, _ = _interactive_cli(_args(model_name="explicit-model"))

    assert model_name == "explicit-model"
    client.models.list.assert_not_called()


def test_interactive_cli_none_model_list_raises_clear_error():
    """None models list must surface a clear ValueError."""
    client = MagicMock()
    client.models.list.return_value.data = None

    with (
        patch("vllm.entrypoints.cli.openai.OpenAI", return_value=client),
        pytest.raises(ValueError, match="No models found"),
    ):
        _interactive_cli(_args())


def test_interactive_cli_missing_or_empty_model_id_raises_clear_error():
    """First model entry with empty/None/missing id must raise ValueError."""
    for bad_model in [
        MagicMock(id=""),
        MagicMock(id=None),
        MagicMock(spec=[]),
    ]:
        client = MagicMock()
        client.models.list.return_value.data = [bad_model]

        with (
            patch("vllm.entrypoints.cli.openai.OpenAI", return_value=client),
            pytest.raises(ValueError, match="without a valid id"),
        ):
            _interactive_cli(_args())
