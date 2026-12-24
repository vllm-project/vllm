# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import pytest

from tests.utils import RemoteOpenAIServer
from vllm.tokenizers import get_tokenizer


@pytest.mark.asyncio
async def test_null_enable_thinking_uses_template_default(tmp_path):
    """A null kwarg counts as unset: the prompt opens the template's default
    thinking block, and the parser reads the output as reasoning."""
    model = "Qwen/Qwen3-1.7B"
    template = tmp_path / "chat_template.jinja"
    template.write_text(
        "{%- for message in messages %}"
        "{{ '<|im_start|>' + message.role + '\\n' + message.content"
        " + '<|im_end|>\\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}"
        "{{ '<|im_start|>assistant\\n' }}"
        "{%- if enable_thinking | default(true) %}"
        "{{ '<think>\\n' }}"
        "{%- endif %}"
        "{%- endif %}",
        encoding="utf-8",
    )
    tokenizer = get_tokenizer(model)
    (token_id,) = tokenizer.encode("Hello", add_special_tokens=False)
    args = [
        "--enforce-eager",
        "--max-model-len",
        "1024",
        "--reasoning-parser",
        "qwen3",
        "--chat-template",
        str(template),
    ]

    with RemoteOpenAIServer(model, args) as server:
        async with server.get_async_client() as client:
            request: dict[str, Any] = dict(
                input="Say hello.",
                max_output_tokens=1,
                temperature=0.0,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": None},
                    "logit_bias": {str(token_id): 100},
                },
            )
            response = await client.responses.create(**request)
            (item,) = response.output
            assert item.type == "reasoning"
            assert item.content[0].text == "Hello"

            stream = await client.responses.create(**request, stream=True)
            events = [event async for event in stream]
            assert [
                event.delta
                for event in events
                if event.type == "response.reasoning_text.delta"
            ] == ["Hello"]

            completion = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Say hello."}],
                max_completion_tokens=1,
                temperature=0.0,
                logit_bias={str(token_id): 100},
                extra_body={"chat_template_kwargs": {"enable_thinking": None}},
            )
            assert completion.choices[0].message.reasoning == "Hello"
