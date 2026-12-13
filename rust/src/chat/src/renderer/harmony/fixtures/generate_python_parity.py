# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refresh the expected output in `python_parity.json` from Python vLLM.

The JSON file is the source of the cases: each one holds a request in the Rust
renderer fixture format (`reasoning_content` on assistant messages) and whether
it renders with `VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS=1`. This script
renders every request the way `OnlineRenderer._make_request_with_harmony` does
(`build_harmony_preamble`, `parse_chat_inputs_to_harmony_messages` and
`render_for_completion`) and rewrites its `text` and `token_ids`, so the token
IDs come from oss-harmony's embedded o200k_harmony vocabulary, segmented as
Python encodes each piece. To add a case, add an entry with its `name`,
`system_instructions` and `request`, then run this with a vLLM checkout
installed in the environment:

    python generate_python_parity.py python_parity.json

The checked-in file was produced at vLLM commit c98998bb4e with oss-harmony
0.0.12.
"""

import copy
import json
import os
import sys

import regex as re

FIXTURE = sys.argv[1]
with open(FIXTURE) as f:
    fixtures = json.load(f)
os.environ["VLLM_SYSTEM_START_DATE"] = fixtures["system_start_date"]

from vllm.entrypoints.openai.chat_completion.protocol import (  # noqa: E402
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.parser.harmony_utils import (  # noqa: E402
    build_harmony_preamble,
    extract_instructions_from_messages,
    get_encoding,
    parse_chat_inputs_to_harmony_messages,
    render_for_completion,
)
from vllm.tokenizers import mistral as _mt  # noqa: E402


def to_python_request(request):
    request = copy.deepcopy(request)
    for message in request["messages"]:
        if "reasoning_content" in message:
            message["reasoning"] = message.pop("reasoning_content")
    return request


def render(request):
    """Mirror `OnlineRenderer._make_request_with_harmony`."""
    request = ChatCompletionRequest(model="openai/gpt-oss-20b", **request)
    _mt.maybe_serialize_tool_calls(request)
    instructions, messages = extract_instructions_from_messages(list(request.messages))
    harmony_messages = build_harmony_preamble(
        instructions=instructions,
        tools=request.tools,
        reasoning_effort=request.reasoning_effort,
        with_custom_tools=request.tools is not None,
    )
    harmony_messages.extend(parse_chat_inputs_to_harmony_messages(messages))
    return render_for_completion(harmony_messages)


for case in fixtures["cases"]:
    os.environ["VLLM_GPT_OSS_HARMONY_SYSTEM_INSTRUCTIONS"] = str(
        int(case["system_instructions"])
    )
    token_ids = render(to_python_request(case["request"]))
    case["text"] = get_encoding().decode(token_ids)
    # Keep each token array on one line.
    case["token_ids"] = "@@" + json.dumps(token_ids) + "@@"

output = json.dumps(fixtures, indent=2, ensure_ascii=False)
with open(FIXTURE, "w") as f:
    f.write(re.sub(r'"@@(\[.*?\])@@"', r"\1", output) + "\n")
