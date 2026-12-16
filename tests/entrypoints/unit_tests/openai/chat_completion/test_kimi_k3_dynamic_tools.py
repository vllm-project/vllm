# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dynamic tools declared on K3 `system` messages must reach the encoder.

K3 lets a `system` message carry a `tools` block that applies from that
point on. Generic parsing only preserves `tools` for role "developer", so
the K3 renderer copies them back into the parsed conversation after
parsing, for both "system" and "developer" messages.
"""

import pytest
from transformers import LlamaConfig

from vllm.config import ModelConfig
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.kimi_k3 import _keep_k3_message_tools

TOOL = {
    "type": "function",
    "function": {"name": "f", "parameters": {"type": "object", "properties": {}}},
}


@pytest.fixture
def model_config(tmp_path):
    """A text-only ModelConfig, the shape parse_chat_messages needs."""
    LlamaConfig().save_pretrained(tmp_path)
    return ModelConfig(model=str(tmp_path))


def test_dynamic_tools_on_system_messages_are_kept(model_config):
    """Stock parsing drops "system" tools; the renderer restores them."""
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "system", "tools": [TOOL], "content": ""},
        {"role": "developer", "tools": [TOOL], "content": ""},
    ]
    conversation, _, _ = parse_chat_messages(messages, model_config, "openai")
    assert "tools" not in conversation[1]  # what stock parsing does for "system"
    _keep_k3_message_tools(messages, conversation)
    assert conversation[1]["tools"] == [TOOL]
    assert conversation[2]["tools"] == [TOOL]
    assert "tools" not in conversation[0]
