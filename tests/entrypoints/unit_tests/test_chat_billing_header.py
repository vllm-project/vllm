# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Claude Code's attribution header in chat completions system messages."""

import pytest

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
    ],
)
def test_other_content_is_unchanged(message):
    assert strip_claude_code_billing_header([message]) == [message]
