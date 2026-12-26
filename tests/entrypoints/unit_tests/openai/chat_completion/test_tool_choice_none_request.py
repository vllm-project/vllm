# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An explicitly requested `tool_choice="none"` must reach the renderer.

`build_chat_params` drops `tool_choice` for requests without a
`tools` block, because the API layer defaults an omitted `tool_choice`
to `"none"` for such requests and renderers should not see that default
as an instruction. The K3 encoder, however, renders a `tool_choice` the
client itself sent even without a `tools` block, so the wrap validator
records whether `"none"` was requested and `build_chat_params` keeps
it then.
"""

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


def _tool_choice(body: dict):
    request = ChatCompletionRequest.model_validate({"model": "m", **body})
    return request.build_chat_params().tool_choice


def test_explicit_tool_choice_none_without_tools_reaches_the_renderer():
    """A "none" the client sent must survive the no-tools default collapsing."""
    messages = [{"role": "user", "content": "hi"}]
    assert _tool_choice({"messages": messages, "tool_choice": "none"}) == "none"


def test_omitted_or_auto_tool_choice_without_tools_stays_dropped():
    """Omitted/"auto" is a default, not a request: it stays collapsed."""
    messages = [{"role": "user", "content": "hi"}]
    assert _tool_choice({"messages": messages}) is None
    assert _tool_choice({"messages": messages, "tool_choice": "auto"}) is None


def test_tool_choice_with_tools_is_unchanged():
    """With a tools block the existing behavior holds for every choice."""
    tool = {
        "type": "function",
        "function": {"name": "f", "parameters": {"type": "object"}},
    }
    messages = [{"role": "user", "content": "hi"}]
    assert _tool_choice({"messages": messages, "tools": [tool]}) == "auto"
    assert (
        _tool_choice({"messages": messages, "tools": [tool], "tool_choice": "required"})
        == "required"
    )
