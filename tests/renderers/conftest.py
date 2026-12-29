# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from transformers import GPT2Config

from vllm.config import ModelConfig, VllmConfig
from vllm.renderers.hf import HfRenderer
from vllm.renderers.types import ChatTemplateConfig, MultiModalRequestPolicy


@pytest.fixture
def make_renderer(tmp_path: Path) -> Iterator[Callable[..., HfRenderer]]:
    """Factory for a tokenizer-less `HfRenderer` on a synthetic GPT2 config."""
    GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(tmp_path)
    created: list[HfRenderer] = []

    def _factory(
        *,
        chat_template_config: ChatTemplateConfig | None = None,
        mm_request_policy: MultiModalRequestPolicy | None = None,
    ) -> HfRenderer:
        model_config = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True)
        renderer = HfRenderer(VllmConfig(model_config=model_config), tokenizer=None)
        if chat_template_config is not None:
            renderer.set_chat_template_config(chat_template_config)
        if mm_request_policy is not None:
            renderer.set_mm_request_policy(mm_request_policy)
        created.append(renderer)
        return renderer

    yield _factory
    for renderer in created:
        renderer.shutdown()
