# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Claude Code's attribution header in chat completions system messages."""

import asyncio

import pytest
from openai_harmony import Message, Role

from vllm.renderers import ChatParams
from vllm.renderers.base import BaseRenderer
from vllm.renderers.chat_utils import strip_claude_code_billing_header

HEADER = (
    "x-anthropic-billing-header: cc_version=2.1.220.300; "
    "cc_entrypoint=claude-desktop; cch=7adab;"
)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "header",
    [
        HEADER,
        "x-anthropic-billing-header: cc_version=2.1.286.99b; cc_entrypoint=sdk-cli;",
    ],
)
def test_system_header_part_is_dropped(header):
    (msg,) = strip_claude_code_billing_header(
        [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": header},
                    {"type": "text", "text": "You are a Claude agent."},
                ],
            }
        ]
    )
    assert msg["content"] == [{"type": "text", "text": "You are a Claude agent."}]


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("content", "expected"),
    [(HEADER + "\nYou are a Claude agent.", "You are a Claude agent."), (HEADER, [])],
)
def test_system_header_line_is_stripped_from_string(content, expected):
    (msg,) = strip_claude_code_billing_header([{"role": "system", "content": content}])
    assert msg["content"] == expected


@pytest.mark.skip_global_cleanup
def test_requests_differing_only_in_cch_strip_identically():
    def system(cch):
        return [
            {
                "role": "system",
                "content": HEADER.replace("7adab", cch) + "\nYou are a Claude agent.",
            }
        ]

    assert strip_claude_code_billing_header(
        system("7adab")
    ) == strip_claude_code_billing_header(system("986dd"))


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    "message",
    [
        {"role": "system", "content": "You are a Claude agent."},
        {"role": "system", "content": "Quote: " + HEADER},
        {"role": "user", "content": HEADER + "Hello"},
        {"role": "system", "content": "x-anthropic-billing-header is a header."},
        # Chat requests also accept Harmony messages, which are not dicts.
        Message.from_role_and_content(Role.USER, "Hello"),
    ],
)
def test_other_content_is_unchanged(message):
    assert strip_claude_code_billing_header([message]) == [message]


class _RecordingRenderer(BaseRenderer):
    """Records the messages that the chat path hands to `render_messages`."""

    tokenize_in_chat_template = False

    def __init__(self):
        # No super().__init__: the stages below stand in for everything that
        # needs a config or a tokenizer.
        self.seen: list = []

    def render_messages(self, messages, params):
        self.seen.append(messages)
        return [], {"prompt_token_ids": [1]}

    def tokenize_prompts(self, prompts, params):
        return list(prompts)

    async def tokenize_prompts_async(self, prompts, params):
        return list(prompts)

    def process_for_engine(
        self, prompt, arrival_time, *, skip_mm_cache=False, tok_params=None
    ):
        return prompt

    async def process_for_engine_async(
        self, prompt, arrival_time, *, skip_mm_cache=False, tok_params=None
    ):
        return prompt


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_render_chat_strips_header_before_render_messages(is_async):
    renderer = _RecordingRenderer()
    conversations = [
        [
            {"role": "system", "content": HEADER + "\nYou are a Claude agent."},
            {"role": "user", "content": "hi"},
        ]
    ]
    tok_params = object()
    if is_async:
        asyncio.run(renderer.render_chat_async(conversations, ChatParams(), tok_params))
    else:
        renderer.render_chat(conversations, ChatParams(), tok_params)

    assert renderer.seen == [
        [
            {"role": "system", "content": "You are a Claude agent."},
            {"role": "user", "content": "hi"},
        ]
    ]
