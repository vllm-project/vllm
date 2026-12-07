# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import openai  # use the official client for correctness check
import pytest

from vllm.tokenizers import get_tokenizer

from .conftest import retry_for_tool_call

MODEL_NAME = "Qwen/Qwen3-1.7B"
tools = [
    {
        "type": "function",
        "name": "get_current_weather",
        "description": "Get the current weather in a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city to find the weather for, e.g. 'Vienna'",
                    "default": "Vienna",
                },
                "country": {
                    "type": "string",
                    "description": "The country that the city is in, e.g. 'Austria'",
                },
                "unit": {
                    "type": "string",
                    "description": "The unit to fetch the temperature in",
                    "enum": ["celsius", "fahrenheit"],
                },
                "options": {
                    "$ref": "#/$defs/WeatherOptions",
                    "description": "Optional parameters for weather query",
                },
            },
            "required": ["country", "unit"],
            "$defs": {
                "WeatherOptions": {
                    "title": "WeatherOptions",
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "unit": {
                            "type": "string",
                            "enum": ["celsius", "fahrenheit"],
                            "default": "celsius",
                            "description": "Temperature unit",
                            "title": "Temperature Unit",
                        },
                        "include_forecast": {
                            "type": "boolean",
                            "default": False,
                            "description": "Whether to include a 24-hour forecast",
                            "title": "Include Forecast",
                        },
                        "language": {
                            "type": "string",
                            "default": "zh-CN",
                            "description": "Language of the response",
                            "title": "Language",
                            "enum": ["zh-CN", "en-US", "ja-JP"],
                        },
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "name": "get_forecast",
        "description": "Get the weather forecast for a given location",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city to get the forecast for, e.g. 'Vienna'",
                    "default": "Vienna",
                },
                "country": {
                    "type": "string",
                    "description": "The country that the city is in, e.g. 'Austria'",
                },
                "days": {
                    "type": "integer",
                    "description": "Number of days to get the forecast for (1-7)",
                },
                "unit": {
                    "type": "string",
                    "description": "The unit to fetch the temperature in",
                    "enum": ["celsius", "fahrenheit"],
                },
            },
            "required": ["country", "days", "unit"],
        },
    },
]


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
@pytest.mark.parametrize("tool_choice", ["auto", "required"])
async def test_function_tool_use(
    client: openai.AsyncOpenAI, model_name: str, tool_choice: str
):
    prompt = [
        {
            "role": "user",
            "content": "Can you tell me what the current weather is in Berlin and the "
            "forecast for the next 5 days, in fahrenheit?",
        },
    ]
    response = await client.responses.create(
        model=model_name,
        input=prompt,
        tools=tools,
        tool_choice=tool_choice,
        temperature=0.0,
    )
    assert len(response.output) >= 1
    tool_call = None
    reasoning = None
    for out in response.output:
        if out.type == "function_call":
            tool_call = out
        if out.type == "reasoning":
            reasoning = out
    if response.incomplete_details is None:
        assert tool_call is not None
        assert tool_call.type == "function_call"
        assert json.loads(tool_call.arguments) is not None
        assert reasoning is not None
        assert reasoning.type == "reasoning"
    else:
        print(response.model_dump_json(indent=2))
        assert response.incomplete_details.reason == "max_output_tokens"


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_max_tokens_with_tool_choice_required(
    client: openai.AsyncOpenAI, model_name: str
):
    prompt = [
        {
            "role": "user",
            "content": "Can you tell me what the current weather is in Berlin and the "
            "forecast for the next 5 days, in fahrenheit?",
        },
    ]
    response = await client.responses.create(
        model=model_name,
        input=prompt,
        tools=tools,
        tool_choice="required",
        max_output_tokens=10,
    )
    assert len(response.output) >= 1
    for out in response.output:
        # When `tool_choice="required"` and the tokens of `tools`
        # exceed `max_output_tokens`,`function_call` should be empty.
        # This behavior should be consistent with OpenAI
        assert out.type != "function_call"
    assert response.incomplete_details.reason == "max_output_tokens"


@pytest.mark.skip_rust_frontend("does not support custom tools")
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_call_parser", "call_prefix", "call_suffix"),
    [
        pytest.param(
            "hermes",
            '<tool_call>\n{"name":"echo","arguments":',
            "}</tool_call>",
            id="hermes",
        ),
        pytest.param(
            "kimi_k2",
            "<|tool_calls_section_begin|><|tool_call_begin|>functions.echo:0\n"
            "<|tool_call_argument_begin|>",
            "<|tool_call_end|><|tool_calls_section_end|>",
            id="kimi_k2",
        ),
    ],
    scope="module",
)
async def test_truncated_custom_tool_input_streaming(
    client: openai.AsyncOpenAI, call_prefix: str, call_suffix: str
):
    payload = "pwd"
    tokenizer = get_tokenizer(MODEL_NAME)
    prefix_ids = tokenizer.encode(
        call_prefix + '{"input": "' + payload,
        add_special_tokens=False,
    )
    suffix_ids = tokenizer.encode('def"}' + call_suffix, add_special_tokens=False)
    # force the exact token sequence so the budget always cuts inside the string
    tag = json.dumps(
        {
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    {"type": "token", "token": token_id}
                    for token_id in prefix_ids + suffix_ids
                ],
            },
        }
    )
    stream = await client.responses.create(
        model=MODEL_NAME,
        input="Call echo.",
        tools=[{"type": "custom", "name": "echo"}],
        tool_choice="auto",
        temperature=0.0,
        stream=True,
        max_output_tokens=len(prefix_ids),
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"structural_tag": tag},
        },
    )
    events = [event async for event in stream]

    terminal = events[-1]
    assert terminal.type == "response.incomplete"
    assert terminal.response.status == "incomplete"
    assert terminal.response.incomplete_details.reason == "max_output_tokens"
    assert terminal.response.usage.output_tokens == len(prefix_ids)
    [item] = [i for i in terminal.response.output if i.type == "custom_tool_call"]
    assert (item.name, item.input) == ("echo", payload)
    [done] = [e for e in events if e.type == "response.custom_tool_call_input.done"]
    assert (done.item_id, done.input) == (item.id, payload)
    [item_done] = [
        e.item
        for e in events
        if e.type == "response.output_item.done" and e.item.type == "custom_tool_call"
    ]
    assert (item_done.id, item_done.input) == (item.id, payload)
    deltas = [e for e in events if e.type == "response.custom_tool_call_input.delta"]
    assert {e.item_id for e in deltas} == {item.id}
    assert "".join(e.delta for e in deltas) == payload


@pytest.mark.asyncio
async def test_named_tool_use(client: openai.AsyncOpenAI):
    def get_weather(latitude: float, longitude: float) -> str:
        """Mock function to simulate getting weather data.
        In a real application, this would call an external weather API.
        """
        return f"Current temperature at ({latitude}, {longitude}) is 20°C."

    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": (
                "Get current temperature for provided coordinates in celsius."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "latitude": {"type": "number"},
                    "longitude": {"type": "number"},
                },
                "required": ["latitude", "longitude"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]

    input_messages = [
        {"role": "user", "content": "What's the weather like in Paris today?"}
    ]

    response = await client.responses.create(
        model=MODEL_NAME,
        input=input_messages,
        tools=tools,
        tool_choice={"type": "function", "name": "get_weather"},
    )
    assert len(response.output) >= 1
    for out in response.output:
        if out.type == "function_call":
            tool_call = out
    assert tool_call is not None
    assert tool_call.type == "function_call"
    assert tool_call.name == "get_weather"
    args = json.loads(tool_call.arguments)
    assert args["latitude"] is not None
    assert args["longitude"] is not None
    # call the tool
    result = get_weather(args["latitude"], args["longitude"])
    input_messages.append(tool_call)  # append model's function call message
    input_messages.append(
        {  # append result message
            "type": "function_call_output",
            "call_id": tool_call.call_id,
            "output": str(result),
        }
    )
    # create a new response with the tool call result
    response_2 = await client.responses.create(model=MODEL_NAME, input=input_messages)
    # check the output
    assert len(response_2.output_text) > 0


rust_frontend_skip = pytest.mark.skip_rust_frontend(
    "does not support custom tools or tool search yet"
)


@rust_frontend_skip
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tools", "tool_choice", "name", "namespace"),
    [
        (
            [
                {
                    "type": "custom",
                    "name": "emit_command",
                    "description": "Emit a shell command.",
                    "format": {
                        "type": "grammar",
                        "syntax": "lark",
                        "definition": 'start: "pwd"',
                    },
                }
            ],
            {"type": "custom", "name": "emit_command"},
            "emit_command",
            None,
        ),
        (
            [
                {
                    "type": "namespace",
                    "name": "crm",
                    "description": "CRM tools.",
                    "tools": [
                        {
                            "type": "custom",
                            "name": "apply_patch",
                            "description": "Apply a patch.",
                        }
                    ],
                }
            ],
            {"type": "custom", "name": "crm__apply_patch"},
            "apply_patch",
            "crm",
        ),
    ],
)
async def test_custom_tool_use(
    client: openai.AsyncOpenAI, tools, tool_choice, name, namespace
):
    response = await client.responses.create(
        model=MODEL_NAME,
        input="Call the provided tool with the text 'pwd'.",
        tools=tools,
        tool_choice=tool_choice,
        temperature=0.0,
    )

    [tool_call] = [out for out in response.output if out.type == "custom_tool_call"]
    assert tool_call.name == name
    assert tool_call.namespace == namespace
    assert tool_call.input


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
async def test_function_calling_with_streaming_expected_arguments(
    client: openai.AsyncOpenAI, model_name: str
):
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get current temperature for provided location in celsius.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
            "strict": True,
        },
        {
            "type": "function",
            "name": "get_time",
            "description": "Get current local time for provided location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    ]

    stream_response = await client.responses.create(
        model=model_name,
        input=(
            "Use tools only. Call get_weather for Berlin and get_time for Tokyo. "
            "Do not answer directly."
        ),
        tools=tools,
        stream=True,
    )

    tool_call_items = {}
    arguments_done_events = {}
    completed_events = {}
    async for event in stream_response:
        if (
            event.type == "response.output_item.added"
            and event.item.type == "function_call"
        ):
            tool_call_items[event.output_index] = event.item
        elif event.type == "response.function_call_arguments.delta":
            tool_call_item = tool_call_items[event.output_index]
            tool_call_item.arguments += event.delta
        elif event.type == "response.function_call_arguments.done":
            arguments_done_events[event.output_index] = event
        elif (
            event.type == "response.output_item.done"
            and event.item.type == "function_call"
        ):
            completed_events[event.output_index] = event
    assert len(tool_call_items) >= 2
    assert len(arguments_done_events) >= 2
    assert len(completed_events) >= 2

    tool_calls_by_name = {
        event.item.name: (
            tool_call_items[output_index],
            arguments_done_events[output_index],
            event.item,
        )
        for output_index, event in completed_events.items()
    }
    assert {"get_weather", "get_time"}.issubset(tool_calls_by_name)
    for added_item, arguments_done_event, completed_item in tool_calls_by_name.values():
        assert added_item.type == "function_call"
        assert added_item.arguments == arguments_done_event.arguments
        assert added_item.arguments == completed_item.arguments
        assert added_item.name == arguments_done_event.name
        assert added_item.name == completed_item.name
        args = json.loads(added_item.arguments)
        assert "location" in args
        assert args["location"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
@pytest.mark.parametrize(
    "tool_choice",
    ["auto", "required", {"type": "function", "name": "get_current_weather"}],
)
@pytest.mark.parametrize(
    "enable_thinking",
    [True, False],
)
async def test_function_calling_with_streaming_types(
    client: openai.AsyncOpenAI, model_name: str, tool_choice, enable_thinking: bool
):
    # this links the "done" type with the "start" type
    # so every "done" type should have a corresponding "start" type
    # and every open block should be closed by the end of the stream
    #
    # stream of events for a response with function call could look like this:
    # option1: reasoning -> content(option) -> function_call
    # response.created
    # -> response.in_progress
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.reasoning_text.delta
    # ....
    # -> response.reasoning_text.delta
    # -> response.reasoning_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.output_text.delta
    # ...
    # -> response.output_text.delta
    # -> response.output_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.output_item.added
    # -> response.function_call_arguments.delta
    # ...
    # -> response.function_call_arguments.delta
    # -> response.function_call_arguments.done
    # -> response.output_item.done
    # -> response.completed
    #
    #
    # option2: reasoning -> content
    # response.created
    # -> response.in_progress
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.reasoning_text.delta
    # ....
    # -> response.reasoning_text.delta
    # -> response.reasoning_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.output_text.delta
    # ..
    # -> response.output_text.delta
    # -> response.output_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.completed
    #
    # option3: content
    #
    # response.created
    # -> response.in_progress
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.output_text.delta
    # ...
    # -> response.output_text.delta
    # -> response.output_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.completed
    #
    # option4: content -> function_call
    # response.created
    # -> response.in_progress
    # -> response.output_item.added
    # -> response.content_part.added
    # -> response.output_text.delta
    # ...
    # -> response.output_text.delta
    # -> response.output_text.done
    # -> response.content_part.done
    # -> response.output_item.done
    # -> response.output_item.added
    # -> response.function_call_arguments.delta
    # ...
    # -> response.function_call_arguments.delta
    # -> response.function_call_arguments.done
    # -> response.output_item.done
    # -> response.completed

    pairs_of_event_types = {
        "response.completed": "response.created",
        "response.output_item.done": "response.output_item.added",
        "response.output_text.done": "response.output_text.delta",
        "response.content_part.done": "response.content_part.added",
        "response.reasoning_text.done": "response.reasoning_text.delta",
        "response.function_call_arguments.done": "response.function_call_arguments.delta",  # noqa
    }

    input_list = [
        {
            "role": "user",
            "content": "Can you tell me what the current weather is in Berlin?",
        }
    ]
    stream_response = await client.responses.create(
        model=model_name,
        input=input_list,
        tools=tools,
        tool_choice=tool_choice,
        extra_body={"chat_template_kwargs": {"enable_thinking": enable_thinking}},
        stream=True,
    )

    stack_of_event_types = []
    async for event in stream_response:
        if event.type == "response.created":
            stack_of_event_types.append(event.type)
        elif event.type == "response.completed":
            assert stack_of_event_types[-1] == pairs_of_event_types[event.type]
            stack_of_event_types.pop()
        if event.type.endswith("added"):
            stack_of_event_types.append(event.type)
        elif event.type.endswith("delta"):
            if stack_of_event_types[-1] == event.type:
                continue
            stack_of_event_types.append(event.type)
        elif event.type.endswith("done"):
            assert stack_of_event_types[-1] == pairs_of_event_types[event.type]
            stack_of_event_types.pop()
    assert len(stack_of_event_types) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("model_name", [MODEL_NAME])
@pytest.mark.parametrize(
    "tool_choice",
    ["required", "auto", {"type": "function", "name": "get_weather"}],
)
async def test_function_calling_with_streaming_forced_tool_choice(
    client: openai.AsyncOpenAI, model_name: str, tool_choice: str
):
    tools = [
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get current temperature for provided location in celsius.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                },
                "required": ["location"],
                "additionalProperties": False,
            },
            "strict": True,
        }
    ]

    stream_response = await client.responses.create(
        model=model_name,
        input="Call the get_weather function for Berlin and do not answer directly.",
        tools=tools,
        tool_choice=tool_choice,
        stream=True,
    )

    tool_call_item = None
    completed_event = None
    text_deltas = []
    async for event in stream_response:
        if (
            event.type == "response.output_item.added"
            and event.item.type == "function_call"
        ):
            tool_call_item = event.item
        elif event.type == "response.output_text.delta":
            text_deltas.append(event.delta)
        elif event.type == "response.function_call_arguments.delta" and tool_call_item:
            tool_call_item.arguments += event.delta
        elif (
            event.type == "response.output_item.done"
            and event.item.type == "function_call"
        ):
            completed_event = event

    assert tool_call_item is not None
    assert tool_call_item.type == "function_call"
    assert tool_call_item.name == "get_weather"
    assert completed_event is not None
    assert tool_call_item.arguments == completed_event.item.arguments
    assert tool_call_item.name == completed_event.item.name
    args = json.loads(tool_call_item.arguments)
    assert "location" in args
    assert args["location"] is not None
    # Forced tool choice should not leak tool-call JSON via output_text delta.
    assert "".join(text_deltas).strip() == ""


# Client-executed tool search: the model calls `tool_search`, the client
# returns the tools it found, and the model then calls one of them.
TOOL_SEARCH = {"type": "tool_search", "execution": "client"}
SEARCH_ISSUES = {
    "type": "function",
    "name": "search_issues",
    "description": "Search Jira issues with a JQL query.",
    "defer_loading": True,
    "parameters": {
        "type": "object",
        "properties": {"jql": {"type": "string", "description": "The JQL query."}},
        "required": ["jql"],
        "additionalProperties": False,
    },
}
JIRA = {
    "type": "namespace",
    "name": "jira",
    "description": "Jira tools.",
    "tools": [SEARCH_ISSUES],
}
TOOL_SEARCH_PROMPT = "Find a tool that can search Jira, then list my open bugs."


def _tool_search_history(call) -> list:
    """The prompt, the model's search call and the client's search result."""
    return [
        {"role": "user", "content": TOOL_SEARCH_PROMPT},
        {
            "type": "tool_search_call",
            "call_id": call.call_id,
            "execution": "client",
            "arguments": call.arguments,
        },
        {
            "type": "tool_search_output",
            "call_id": call.call_id,
            "execution": "client",
            "tools": [JIRA],
        },
    ]


@rust_frontend_skip
@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "undeclared"])
async def test_client_tool_search_round_trip(
    client: openai.AsyncOpenAI, declared: bool
):
    # Turn 1: only `tool_search` is callable, so the model has to search.
    response = await client.responses.create(
        model=MODEL_NAME,
        input=TOOL_SEARCH_PROMPT,
        tools=[TOOL_SEARCH],
        tool_choice="required",
    )
    [call] = [item for item in response.output if item.type == "tool_search_call"]
    assert call.execution == "client"
    assert call.call_id
    assert isinstance(call.arguments, dict)

    # Turn 2: the search result loads `jira.search_issues`, either a tool the
    # request declares with `defer_loading` or one it does not declare at all.
    response = await retry_for_tool_call(
        client,
        model=MODEL_NAME,
        expected_tool_type="function_call",
        input=_tool_search_history(call),
        tools=[TOOL_SEARCH, JIRA] if declared else [TOOL_SEARCH],
        tool_choice="required",
    )
    function_calls = [item for item in response.output if item.type == "function_call"]
    assert function_calls, response.output
    tool_call = function_calls[0]
    assert (tool_call.namespace, tool_call.name) == ("jira", "search_issues")
    assert json.loads(tool_call.arguments)["jql"]


@rust_frontend_skip
@pytest.mark.asyncio
async def test_client_tool_search_streaming(client: openai.AsyncOpenAI):
    stream = await client.responses.create(
        model=MODEL_NAME,
        input=TOOL_SEARCH_PROMPT,
        tools=[TOOL_SEARCH],
        tool_choice="required",
        stream=True,
    )
    events = [event async for event in stream]

    search_events = [
        event
        for event in events
        if event.type.startswith("response.output_item.")
        and event.item.type == "tool_search_call"
    ]
    assert [event.type for event in search_events] == [
        "response.output_item.added",
        "response.output_item.done",
    ]
    added, done = (event.item for event in search_events)
    assert added.status == "in_progress"
    assert (done.status, done.execution) == ("completed", "client")
    assert (added.id, added.call_id) == (done.id, done.call_id)
    assert isinstance(done.arguments, dict)
    # The final response holds the same item.
    [completed] = [e for e in events if e.type == "response.completed"]
    assert [
        item.type for item in completed.response.output if item.type != "reasoning"
    ] == ["tool_search_call"]
