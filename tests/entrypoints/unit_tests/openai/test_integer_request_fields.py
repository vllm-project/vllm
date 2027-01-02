# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.exceptions import VLLMValidationError


@pytest.mark.parametrize(
    ("request_cls", "payload", "fields"),
    [
        (
            CompletionRequest,
            {"prompt": "hello"},
            ("max_tokens", "n", "seed", "min_tokens"),
        ),
        (
            ChatCompletionRequest,
            {"messages": [{"role": "user", "content": "hello"}]},
            (
                "max_tokens",
                "max_completion_tokens",
                "n",
                "seed",
                "min_tokens",
            ),
        ),
        (
            BatchChatCompletionRequest,
            {"messages": [[{"role": "user", "content": "hello"}]]},
            ("max_tokens", "max_completion_tokens", "n", "seed"),
        ),
    ],
)
@pytest.mark.parametrize("value", [True, False])
def test_integer_request_fields_reject_booleans(request_cls, payload, fields, value):
    for field in fields:
        with pytest.raises(VLLMValidationError, match=field):
            request_cls.model_validate({**payload, field: value})


@pytest.mark.parametrize(
    ("request_cls", "payload", "fields"),
    [
        (
            CompletionRequest,
            {"prompt": "hello"},
            ("max_tokens", "n", "seed", "min_tokens"),
        ),
        (
            ChatCompletionRequest,
            {"messages": [{"role": "user", "content": "hello"}]},
            (
                "max_tokens",
                "max_completion_tokens",
                "n",
                "seed",
                "min_tokens",
            ),
        ),
        (
            BatchChatCompletionRequest,
            {"messages": [[{"role": "user", "content": "hello"}]]},
            ("max_tokens", "max_completion_tokens", "n", "seed"),
        ),
    ],
)
def test_integer_request_fields_accept_integers(request_cls, payload, fields):
    values = {field: (1 if field == "n" else 7) for field in fields}
    request = request_cls.model_validate({**payload, **values})

    assert all(getattr(request, field) == value for field, value in values.items())
