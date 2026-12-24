# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm.renderers import ChatParams
from vllm.renderers.registry import _VLLM_RENDERERS, RENDERER_REGISTRY


class _Parsed(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.parametrize("renderer_mode", sorted(_VLLM_RENDERERS))
async def test_renderers_parse_with_their_own_mm_processor(renderer_mode):
    """Calling `parse_chat_messages` directly can build a processor per request."""
    renderer_cls = RENDERER_REGISTRY.load_renderer_cls(renderer_mode)
    renderer = MagicMock(spec=renderer_cls)
    renderer.model_config = MagicMock(enable_prompt_embeds=False)
    renderer._parse_chat_messages = MagicMock(side_effect=_Parsed)
    renderer._parse_chat_messages_async = AsyncMock(side_effect=_Parsed)
    messages = [{"role": "user", "content": "Hello"}]

    with pytest.raises(_Parsed):
        renderer_cls.render_messages(renderer, messages, ChatParams())
    with pytest.raises(_Parsed):
        await renderer_cls.render_messages_async(renderer, messages, ChatParams())
