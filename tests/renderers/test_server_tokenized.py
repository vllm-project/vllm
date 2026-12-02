# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The renderer's `server_tokenized` contract: a renderer may mark the prompts
whose token ids it produced itself, and the input processor then skips the
out-of-vocabulary scan of those ids. User-supplied prompts never carry it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.renderers.base import SERVER_TOKENIZED_KEY, BaseRenderer
from vllm.v1.engine.input_processor import InputProcessor

pytestmark = pytest.mark.cpu_test


def _processor(validate: MagicMock):
    return SimpleNamespace(
        renderer=SimpleNamespace(validate_token_ids=validate),
        _validate_prompt_len=lambda prompt_len, prompt_type: None,
    )


def test_input_processor_skips_the_scan_only_for_marked_prompts():
    validate = MagicMock()
    stub = _processor(validate)
    InputProcessor._validate_model_input(
        stub, {"type": "token", "prompt_token_ids": [1, 2, 3]}, "decoder"
    )
    validate.assert_called_once_with([1, 2, 3])

    validate.reset_mock()
    InputProcessor._validate_model_input(
        stub,
        {"type": "token", "prompt_token_ids": [1, 2, 3], "server_tokenized": True},
        "decoder",
    )
    validate.assert_not_called()


def test_process_tokens_carries_the_mark():
    stub = SimpleNamespace()
    marked = BaseRenderer._process_tokens(
        stub, {"prompt_token_ids": [4, 5], SERVER_TOKENIZED_KEY: True}
    )
    assert marked.get("server_tokenized") is True
    unmarked = BaseRenderer._process_tokens(stub, {"prompt_token_ids": [4, 5]})
    assert "server_tokenized" not in unmarked


def test_user_prompts_never_carry_the_mark():
    stub = SimpleNamespace(
        _copy_prompt_dict=BaseRenderer._copy_prompt_dict,
        _drop_server_tokenized=BaseRenderer._drop_server_tokenized,
    )
    user = {"prompt_token_ids": [1], SERVER_TOKENIZED_KEY: True}
    rendered = BaseRenderer.render_prompt(stub, user)
    assert SERVER_TOKENIZED_KEY not in rendered
    # The caller's dict is not mutated.
    assert user[SERVER_TOKENIZED_KEY] is True

    enc_dec = {
        "encoder_prompt": {"prompt_token_ids": [1], SERVER_TOKENIZED_KEY: True},
        "decoder_prompt": {"prompt_token_ids": [2], SERVER_TOKENIZED_KEY: True},
    }
    rendered = BaseRenderer.render_prompt(stub, enc_dec)
    assert SERVER_TOKENIZED_KEY not in rendered["encoder_prompt"]
    assert SERVER_TOKENIZED_KEY not in rendered["decoder_prompt"]


def test_prompt_extras_cannot_set_the_mark(monkeypatch):
    import vllm.renderers.base as base

    monkeypatch.setattr(base, "extract_target_prompt", lambda config, p: p)
    stub = SimpleNamespace(model_config=None)
    prompt = {"prompt_token_ids": [1]}
    BaseRenderer._apply_prompt_extras(
        stub, [prompt], {SERVER_TOKENIZED_KEY: True, "cache_salt": "s"}
    )
    assert prompt == {"prompt_token_ids": [1], "cache_salt": "s"}
