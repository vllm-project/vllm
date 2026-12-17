# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import openai  # use the official client for correctness check
import openai.types.responses as openai_responses_types
import pytest


@pytest.mark.asyncio
async def test_input_list_validation_stops_at_first_invalid_item(
    client: openai.AsyncOpenAI,
):
    valid_item = {"role": "user", "content": "hello"}
    invalid_item = {"type": "message", "role": "user"}
    with pytest.raises(openai.BadRequestError) as first:
        await client.responses.create(input=[valid_item, invalid_item])
    with pytest.raises(openai.BadRequestError) as multiple:
        await client.responses.create(input=[valid_item, invalid_item, invalid_item])

    first_message = first.value.response.json()["error"]["message"]
    multiple_message = multiple.value.response.json()["error"]["message"]
    assert multiple_message.splitlines()[0] == first_message.splitlines()[0]


@pytest.mark.skip_rust_frontend("inline compaction is not supported")
@pytest.mark.asyncio
async def test_inline_compaction_round_trip(client: openai.AsyncOpenAI):
    stream = await client.responses.create(
        input=[
            {"role": "user", "content": "The project name is Saturn."},
            {"type": "compaction_trigger"},
        ],
        stream=True,
        store=False,
        temperature=0,
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"choice": ["yes", "no"]},
            "stop": ["Saturn"],
        },
    )
    events = [event async for event in stream]
    assert [event.sequence_number for event in events] == list(range(len(events)))
    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.output_item.done",
        "response.completed",
    ]
    item = events[-2].item
    assert item.type == "compaction"
    assert item.encrypted_content
    assert events[-1].response.output == [item]
    assert events[-1].response.usage.output_tokens > 0

    response = await client.responses.create(
        input=[
            {"type": "compaction", "encrypted_content": item.encrypted_content},
            {"role": "user", "content": "What is the project name?"},
        ],
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert "Saturn" in response.output_text


@pytest.mark.skip_rust_frontend("inline compaction is not supported")
@pytest.mark.asyncio
async def test_incomplete_compaction(client: openai.AsyncOpenAI):
    response = await client.responses.create(
        input=[
            {"role": "user", "content": "The project name is Saturn."},
            {"type": "compaction_trigger"},
        ],
        max_output_tokens=1,
        temperature=0,
    )
    assert response.status == "incomplete"
    assert response.output == []


@pytest.mark.asyncio
async def test_simple_input(client: openai.AsyncOpenAI):
    response = await client.responses.create(input="What is 13 * 24?")
    print(response)

    outputs = response.output
    # Whether the output contains the answer.
    assert outputs[-1].type == "message"
    assert "312" in outputs[-1].content[0].text

    # Whether the output contains the reasoning.
    assert outputs[0].type == "reasoning"
    assert outputs[0].content[0].text != ""


@pytest.mark.asyncio
async def test_instructions(client: openai.AsyncOpenAI):
    response = await client.responses.create(
        instructions="Finish the answer with QED.",
        input="What is 13 * 24?",
    )
    print(response)

    output_text = response.output[-1].content[0].text
    assert "312" in output_text
    assert "QED" in output_text


@pytest.mark.asyncio
async def test_chat(client: openai.AsyncOpenAI):
    response = await client.responses.create(
        input=[
            {"role": "system", "content": "Finish the answer with QED."},
            {"role": "user", "content": "What is 5 * 3?"},
            {"role": "assistant", "content": "15. QED."},
            {"role": "user", "content": "Multiply the result by 2."},
        ],
    )
    print(response)

    output_text = response.output[-1].content[0].text
    assert "30" in output_text
    assert "QED" in output_text


@pytest.mark.asyncio
async def test_chat_with_input_type(client: openai.AsyncOpenAI):
    response = await client.responses.create(
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": "Hello!"}],
            },
        ],
    )
    print(response)
    assert response.status == "completed"


@pytest.mark.skip_rust_frontend("rejects agent_message input items")
@pytest.mark.asyncio
async def test_agent_message_input(client: openai.AsyncOpenAI):
    """A task Codex sends a subagent: a header, then the payload in plain text."""
    response = await client.responses.create(
        input=[
            {
                "type": "agent_message",
                "author": "/root",
                "recipient": "/root/child",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Message Type: NEW_TASK\nPayload:\n",
                    },
                    {
                        "type": "encrypted_content",
                        "encrypted_content": "What is 13 * 24?",
                    },
                ],
            }
        ],
    )
    print(response)

    assert response.output[-1].type == "message"
    assert "312" in response.output[-1].content[0].text


@pytest.mark.skip_rust_frontend("rejects output logprobs")
@pytest.mark.asyncio
async def test_logprobs(client: openai.AsyncOpenAI):
    response = await client.responses.create(
        include=["message.output_text.logprobs"],
        input="What is 13 * 24?",
        top_logprobs=5,
    )
    print(response)
    outputs = response.output
    assert outputs[-1].content[-1].logprobs
    assert len(outputs[-1].content[-1].logprobs[0].top_logprobs) == 5


@pytest.mark.asyncio
async def test_streaming(client: openai.AsyncOpenAI):
    stream = await client.responses.create(
        input="What is 13 * 24?",
        stream=True,
    )
    events = [event async for event in stream]
    assert isinstance(events[0], openai_responses_types.ResponseCreatedEvent)
    assert any(
        isinstance(event, openai_responses_types.ResponseTextDeltaEvent)
        for event in events
    )
    assert isinstance(events[-1], openai_responses_types.ResponseCompletedEvent)
