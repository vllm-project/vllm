# Tool Calling

vLLM currently supports named function calling, as well as the `auto`, `required` (as of `vllm>=0.8.3`), and `none` options for the `tool_choice` field in the chat completion API.

## Quickstart

Start the server with tool calling enabled. This example uses Meta's Llama 3.1 8B model, so we need to use the `llama3_json` tool calling chat template from the vLLM examples directory:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
    --enable-auto-tool-choice \
    --tool-call-parser llama3_json \
    --chat-template examples/tool_chat_template_llama3.1_json.jinja
```

Next, make a request that triggers the model to use the available tools:

??? code

    ```python
    from openai import OpenAI
    import json

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

    def get_weather(location: str, unit: str):
        return f"Getting the weather for {location} in {unit}..."
    tool_functions = {"get_weather": get_weather}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string", "description": "City and state, e.g., 'San Francisco, CA'"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["location", "unit"],
                },
            },
        },
    ]

    response = client.chat.completions.create(
        model=client.models.list().data[0].id,
        messages=[{"role": "user", "content": "What's the weather like in San Francisco?"}],
        tools=tools,
        tool_choice="auto",
    )

    tool_call = response.choices[0].message.tool_calls[0].function
    print(f"Function called: {tool_call.name}")
    print(f"Arguments: {tool_call.arguments}")
    print(f"Result: {tool_functions[tool_call.name](**json.loads(tool_call.arguments))}")
    ```

Example output:

```text
Function called: get_weather
Arguments: {"location": "San Francisco, CA", "unit": "fahrenheit"}
Result: Getting the weather for San Francisco, CA in fahrenheit...
```

This example demonstrates:

* Setting up the server with tool calling enabled
* Defining an actual function to handle tool calls
* Making a request with `tool_choice="auto"`
* Handling the structured response and executing the corresponding function

You can also specify a particular function using named function calling by setting `tool_choice={"type": "function", "function": {"name": "get_weather"}}`. Note that this will use the structured outputs backend - so the first time this is used, there will be several seconds of latency (or more) as the FSM is compiled for the first time before it is cached for subsequent requests.

Remember that it's the caller's responsibility to:

1. Define appropriate tools in the request
2. Include relevant context in the chat messages
3. Handle the tool calls in your application logic

For more advanced usage, including parallel tool calls and different model-specific parsers, see the sections below.

## Named Function Calling

vLLM supports named function calling in the chat completion API when the server runs a tool parser. Start the server with both `--enable-auto-tool-choice` and `--tool-call-parser`. vLLM loads the parser named by `--tool-call-parser` only when `--enable-auto-tool-choice` is also set. Without a loaded parser, a request with a named `tool_choice` returns HTTP 400. Requests to models in the official Mistral format and to gpt-oss models are not rejected by this check.

The function call is constrained with structured outputs. This should work with most structured outputs backends supported by vLLM. You are guaranteed a validly-parsable function call - not a high-quality one. How far the arguments are held to the tool's parameter schema depends on the parser and on the tool's `strict` field; see [Constrained Decoding Behavior](#constrained-decoding-behavior). On recent Mistral models in the official Mistral format, a call is not guaranteed; see [Mistral Models](#mistral-models-mistral).

For best results, we recommend ensuring that the expected output format / schema is specified in the prompt to ensure that the model's intended generation is aligned with the schema that it's being forced to generate by the structured outputs backend.

To use a named function, you need to define the functions in the `tools` parameter of the chat completion request, and
specify the `name` of one of the tools in the `tool_choice` parameter of the chat completion request.

In the Responses API, `tool_choice={"type": "function", "name": "..."}` can select a function inside a namespace by its full `namespace__function` name or by its local name. Names are matched literally first, so a plain function named `other__add` never stands in for `add`. A local name defined in more than one namespace must be selected by its full name.

The Responses API also accepts tools declared in the `input` list through `additional_tools` items (`{"type": "additional_tools", "role": "developer", "tools": [...]}`), as sent by clients such as Codex. vLLM appends their tools to the request's `tools` in input order, so they are offered to the model exactly like top-level tools.

## Required Function Calling

vLLM supports the `tool_choice='required'` option in the chat completion API. Like named function calling, it uses structured outputs and needs a tool parser, with the same server flags and the same exceptions. Without a loaded parser, a request with `tool_choice='required'` returns HTTP 400.

When tool_choice='required' is set, the model is guaranteed to generate one or more tool calls based on the specified tool list in the `tools` parameter. The number of tool calls depends on the user's query. The output follows the schema defined in the `tools` parameter as described in [Constrained Decoding Behavior](#constrained-decoding-behavior). On recent Mistral models in the official Mistral format, a call is not guaranteed; see [Mistral Models](#mistral-models-mistral).

## None Function Calling

vLLM supports the `tool_choice='none'` option in the chat completion API. When this option is set, the model will not generate any tool calls and will respond with regular text content only, even if tools are defined in the request.

!!! note
    When tools are specified in the request, vLLM includes tool definitions in the prompt by default, regardless of the `tool_choice` setting. To exclude tool definitions when `tool_choice='none'`, use the `--exclude-tools-when-tool-choice-none` option.

## Constrained Decoding Behavior

Structural-tag parsers resolve call obligation, grammar activation, and argument-schema enforcement separately. With structural-tag enforcement enabled:

| `tool_choice` value | Call obligation | Structural-tag activation |
| --- | --- | --- |
| Named function | Call the selected function | Always |
| `"required"` | Produce at least one tool call | Always |
| `"auto"` | Tool calls are optional | When at least one tool sets `strict: true`, or `--tool-strict-level` is `function` or `parameter` |
| `"none"` | Tool calling is disabled | Disabled |

When a structural tag applies, each tool's declared parameter schema is enforced only when that tool sets `strict: true` or the server uses `--tool-strict-level parameter`. Tools with omitted or false `strict` receive broad argument-syntax constraints at levels `auto` and `function`, including for required and named calls.

For parsers using schema-derived JSON constraints, required and named calls continue to enforce the declared parameter schemas.

!!! note
    Responses API custom tools' `format` schema is currently not enforced. Custom tools only receive broad syntax constraints even with strict level `parameter`.

### Strict Mode

Structural-tag constraints have two layers. The tool-call *envelope* (markup and function name) is constrained whenever a structural tag applies: always for `tool_choice="required"` and named function calling, and for `tool_choice="auto"` once at least one tool sets `strict: true` or the server raises the floor. The *argument schema* of an individual tool is pinned only when that tool sets `strict: true` (or under `--tool-strict-level parameter`); a tool that omits `strict` keeps its arguments unconstrained, even when another tool in the same request is strict. The `strict` field is supported across all three API surfaces: Chat Completion, Responses, and Anthropic Messages.

For best compatibility with strict schema enforcement, define tool parameter schemas in the OpenAI strict-schema style:

* Set `additionalProperties` to `false` for each object in `parameters`.
* Mark all fields in `properties` as required.
* Represent optional fields by allowing `null`, for example `{"type": ["string", "null"]}`.

vLLM also provides a global toggle via the `VLLM_ENFORCE_STRICT_TOOL_CALLING` environment variable (defaults to `true`). When set to `false`, vLLM does not attach structural tags for tool calling regardless of the per-tool `strict` field. This environment variable only affects structural-tag based tool calling; it does not change schema-derived structured outputs used by named function calling or `tool_choice="required"`.

```bash
VLLM_ENFORCE_STRICT_TOOL_CALLING=false vllm serve ...
```

### Server-Side Strictness Floor

Most OpenAI-compatible clients and agent frameworks never set `strict` on their tools, so with `tool_choice="auto"` the model generates tool calls without any grammar and malformed markup can leak into the response. The `--tool-strict-level` option lets the server operator raise the floor for every request that carries tools, independently of what the client declares:

| Value | Behavior |
| --- | --- |
| `auto` | Follow the request's tool choice and per-tool strictness. Required/named choices activate structural tags; `tool_choice="auto"` activates them when at least one tool sets `strict: true`. |
| `function` | Constrain the tool-call envelope (markup and the function name) for every request with tools, leaving argument contents free unless the client marked the tool `strict: true`. |
| `parameter` | Additionally pin argument schemas for every tool, as if every tool had `strict: true`. |

```bash
vllm serve ... --tool-strict-level function
```

When the option is unset, the tool parser's default level applies: `function` for `ergo` and `glm47`, `auto` for the other parsers. Passing `--tool-strict-level auto` overrides a parser default.

The floor never relaxes a constraint the request would already receive: tools the client marked `strict: true` keep their schemas at every level. With `tool_choice="auto"`, the grammar does not force a tool call; a plain text response stays valid. `VLLM_ENFORCE_STRICT_TOOL_CALLING=false` disables structural tags entirely and takes precedence over this option.

## Automatic Function Calling

To enable this feature, you should set the following flags:

* `--enable-auto-tool-choice` -- **mandatory** Auto tool choice. It tells vLLM that you want to enable the model to generate its own tool calls when it
deems appropriate. vLLM loads the tool parser selected by `--tool-call-parser` only when this flag is set, so [named](#named-function-calling) and [required](#required-function-calling) function calling also need it.
* `--tool-call-parser` -- select the tool parser to use (listed below). Additional tool parsers
will continue to be added in the future. You can also register your own tool parsers in the `--tool-parser-plugin`.
* `--tool-parser-plugin` -- **optional** tool parser plugin used to register user defined tool parsers into vllm, the registered tool parser name can be specified in `--tool-call-parser`.
* `--chat-template` -- **optional** for auto tool choice. It's the path to the chat template which handles `tool`-role messages and `assistant`-role messages
that contain previously generated tool calls. Hermes, Mistral and Llama models have tool-compatible chat templates in their
`tokenizer_config.json` files, but you can specify a custom template. This argument can be set to `tool_use` if your model has a tool use-specific chat
template configured in the `tokenizer_config.json`. In this case, it will be used per the `transformers` specification. More on this [here](https://huggingface.co/docs/transformers/en/chat_templating#why-do-some-models-have-multiple-templates)
from HuggingFace; and you can find an example of this in a `tokenizer_config.json` [here](https://huggingface.co/NousResearch/Hermes-2-Pro-Llama-3-8B/blob/main/tokenizer_config.json).

If your favorite tool-calling model is not supported, please feel free to contribute a parser & tool use chat template!

When a custom structured-output grammar includes reasoning or tool-call
delimiters, its token constraints must match the configured parser. See
[Custom grammars and parser boundary tokens](structured_outputs.md#custom-grammars-and-parser-boundary-tokens).

### Checkpoint Response Templates (`hf`)

Checkpoints can define a `response_template` in `tokenizer_config.json` to describe their reasoning, content, and tool-call wire format. Select the
`hf` parser to parse output from this metadata instead of a model-specific parser. Like `--tokenizer-mode hf`, it relies on the checkpoint's
Hugging Face metadata rather than model-specific code:

```bash
vllm serve <model> \
    --enable-auto-tool-choice \
    --tool-call-parser hf \
    --reasoning-parser hf
```

Either parser can be selected on its own. Startup fails if the tokenizer has no `response_template`, or if it lacks the field the selected parser
needs: `reasoning_content` (or its legacy alias `thinking`) for reasoning, `tool_calls` for tool calls. The `hf` parser cannot be combined with
other reasoning or tool call parsers.

When streaming, each tool call is emitted whole once its region parses. A call cut off before its closer, for example by a closer that is also a
stop token, is parsed from the text generated so far; a call that does not parse is dropped.

Response templates currently provide parsing, not format-specific constrained decoding. The parser therefore rejects requests for strict tools,
required or named tool choice, or `parallel_tool_calls=false`. A custom server or request chat template is allowed, but the parser still expects the
checkpoint's output format.

!!! note
    With `tool_choice="auto"`, structural-tag constraints require both `VLLM_ENFORCE_STRICT_TOOL_CALLING=true` (the default) and at least one tool with `strict: true`, or a server-side floor set via `--tool-strict-level`. When these conditions are met and the selected parser supports structural tags, vLLM constrains the tool-call envelope and pins the argument schema of each tool that sets `strict: true` (or of every tool under `--tool-strict-level parameter`). Otherwise, vLLM extracts tool calls from raw text, so arguments may occasionally be malformed or violate the function's parameter schema.

### Beam Models (`beam`)

Beam checkpoints describe their output format with `response_template` metadata, so the `beam` parser reads it like the `hf` parser does:

```bash
vllm serve <model> \
    --enable-auto-tool-choice \
    --tool-call-parser beam \
    --reasoning-parser beam
```

Unlike `hf`, the `beam` parser also constrains its output. For strict tools, required or named tool choice, and structured outputs, it derives a
structural-tag grammar from the template. The grammar follows the template's tool call format, pins the arguments of strict tools when their
encoding can be derived, allows a single call with `parallel_tool_calls=false`, and frames a structured output as the answer. Raw string arguments
keep the `format` or `pattern` of their schema, as XGrammar keeps them in JSON strings, unless a match could end the value early. With
`tool_choice="none"`, the grammar allows only reasoning and an answer, so a model that still sees the tools in its prompt cannot call them. When no
grammar can be derived, required and named tool choice are rejected, and strict tools under `tool_choice="auto"` are left unconstrained with a
warning.

It also constrains the output of requests without strict tools, forced tool choice, or structured outputs to the template's format: tool calls with
free arguments or an answer, or just the rest of an answer the prompt already opened. This always-on grammar needs the `xgrammar` structured
outputs backend, the default, and is disabled with `VLLM_BEAM_ALWAYS_CONSTRAIN_OUTPUT=0`. From the message start, every `beam` grammar opens with
reasoning that holds visible text, unless `enable_thinking` is false.

### Readiness checklist for a new tool-calling model

Tool-calling support has historically been added per model as one-off patches, which is a large
part of why a new model can take a long time to become reliable. The steps below are what make a
model ship with tool calling *working*, in the order they are normally done.

1. **Add the parser.** Create `vllm/tool_parsers/<model>_tool_parser.py` and register it under a
   stable `--tool-call-parser` name in `vllm/tool_parsers/__init__.py`. (For an out-of-tree parser,
   see [How to Write a Tool Parser Plugin](#how-to-write-a-tool-parser-plugin) instead.)

2. **Add tests using the shared parser test suite.** Create
   `tests/tool_parsers/test_<model>_tool_parser.py` that subclasses `ToolParserTests` and supplies a
   `ToolParserTestConfig`, rather than hand-writing cases:

    ```python
    import pytest

    from tests.tool_parsers.common_tests import ToolParserTestConfig, ToolParserTests
    from vllm.tokenizers import TokenizerLike, get_tokenizer

    class TestMyModelToolParser(ToolParserTests):
        @pytest.fixture(scope="class")
        def tokenizer(self) -> TokenizerLike:
            return get_tokenizer("org/my-model")

        @pytest.fixture
        def test_config(self) -> ToolParserTestConfig:
            return ToolParserTestConfig(
                parser_name="my_model",
                no_tool_calls_output=...,
                single_tool_call_output=...,
                parallel_tool_calls_output=...,
                various_data_types_output=...,
                empty_arguments_output=...,
                surrounding_text_output=...,
                escaped_strings_output=...,
                malformed_input_outputs=[...],
            )
    ```

    Subclassing gives the model the whole common suite for free — no-tool-call text, single and
    parallel calls, varied argument types, empty arguments, text surrounding a call, escaped
    strings, and malformed input — in both streaming and non-streaming modes. Use the config's
    `xfail_streaming` / `xfail_nonstreaming` fields to record a known gap explicitly rather than
    omitting a case.

3. **Provide a chat template if the tokenizer lacks one.** Tool-role and assistant-tool-call
   messages must render correctly; add `examples/tool_chat_template_<model>.jinja` and reference it
   with `--chat-template` where the model's `tokenizer_config.json` does not already carry one.

4. **Document the model here.** Add a short section below with the model's `--tool-call-parser`
   name, any required `--chat-template`, and known limitations, so operators can find the flags
   without reading the parser source.

5. **Check it end to end.** Serve the model with `--enable-auto-tool-choice --tool-call-parser
   <name>` and confirm a tool-eliciting request returns a well-formed call, including with any
   feature the deployment will run alongside tool calling (for example speculative decoding).

### Hermes Models (`hermes`)

All Nous Research Hermes-series models newer than Hermes 2 Pro should be supported.

* `NousResearch/Hermes-2-Pro-*`
* `NousResearch/Hermes-2-Theta-*`
* `NousResearch/Hermes-3-*`

*Note that the Hermes 2 **Theta** models are known to have degraded tool call quality and capabilities due to the merge
step in their creation*.

Flags: `--tool-call-parser hermes`

### Mistral Models (`mistral`)

Supported models:

* `mistralai/Mistral-7B-Instruct-v0.3` (confirmed)
* Additional Mistral function-calling models are compatible as well.

Known issues:

1. Mistral 7B struggles to generate parallel tool calls correctly.
2. **For Transformers tokenization backend only**: Mistral's `tokenizer_config.json` chat template requires tool call IDs that are exactly 9 digits, which is
   much shorter than what vLLM generates. Since an exception is thrown when this condition
   is not met, the following additional chat templates are provided:

    * [examples/tool_chat_template_mistral.jinja](../../examples/tool_chat_template_mistral.jinja) - this is the "official" Mistral chat template, but tweaked so that
      it works with vLLM's tool call IDs (provided `tool_call_id` fields are truncated to the last 9 digits)
    * [examples/tool_chat_template_mistral_parallel.jinja](../../examples/tool_chat_template_mistral_parallel.jinja) - this is a "better" version that adds a tool-use system prompt
      when tools are provided, that results in much better reliability when working with parallel tool calling.

3. With the official Mistral format (`--tokenizer-mode mistral`) and a Tekken v11+ tokenizer, as in recent models such as Mistral Small 3.2, Ministral 3 and Magistral,
   Chat Completions tool calls are constrained by [mistral-common](https://github.com/mistralai/mistral-common)'s grammar.
   For `tool_choice="required"` and named tool choice, this grammar allows content, including reasoning, before the tool calls, and the model is not told that a call is required.
   A call is therefore not guaranteed: the model can keep answering in text until `max_tokens` (`finish_reason="length"`).
   Tool names are enforced only for a named tool choice or when at least one tool sets `strict: true`, and argument schemas only for tools with `strict: true`.

Recommended flags:

1. To use the official Mistral AI's format:

    `--tool-call-parser mistral`

2. To use the Transformers format when available:

    `--tokenizer-mode hf --config-format hf --load-format hf --tool-call-parser mistral --chat-template examples/tool_chat_template_mistral_parallel.jinja`

!!! note
    Models officially released by Mistral AI have two possible formats:

    1. The official format that is used by default with `auto` or `mistral` arguments:

        `--tokenizer-mode mistral --config-format mistral --load-format mistral`
        This format uses [mistral-common](https://github.com/mistralai/mistral-common), the Mistral AI's tokenizer backend.

    2. The Transformers format, when available, that is used with `hf` arguments:

        `--tokenizer-mode hf --config-format hf --load-format hf --chat-template examples/tool_chat_template_mistral_parallel.jinja`

### Llama Models (`llama3_json`)

Supported models:

All Llama 3.1, 3.2 and 4 models should be supported.

* `meta-llama/Llama-3.1-*`
* `meta-llama/Llama-3.2-*`
* `meta-llama/Llama-4-*`

The tool calling that is supported is the [JSON-based tool calling](https://llama.meta.com/docs/model-cards-and-prompt-formats/llama3_1/#json-based-tool-calling). For [pythonic tool calling](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/text_prompt_format.md#zero-shot-function-calling) introduced by the Llama-3.2 models, see the `pythonic` tool parser below. As for Llama 4 models, it is recommended to use the `llama4_pythonic` tool parser.

Other tool calling formats like the built-in python tool calling or custom tool calling are not supported.

Known issues:

1. Parallel tool calls are not supported for Llama 3, but it is supported in Llama 4 models.
2. The model can generate parameters in an incorrect format, such as generating
   an array serialized as string instead of an array.

VLLM provides two JSON-based chat templates for Llama 3.1 and 3.2:

* [examples/tool_chat_template_llama3.1_json.jinja](../../examples/tool_chat_template_llama3.1_json.jinja) - this is the "official" chat template for the Llama 3.1
models, but tweaked so that it works better with vLLM.
* [examples/tool_chat_template_llama3.2_json.jinja](../../examples/tool_chat_template_llama3.2_json.jinja) - this extends upon the Llama 3.1 chat template by adding support for
images.

Recommended flags: `--tool-call-parser llama3_json --chat-template {see_above}`

VLLM also provides a pythonic and JSON-based chat template for Llama 4, but pythonic tool calling is recommended:

* [examples/tool_chat_template_llama4_pythonic.jinja](../../examples/tool_chat_template_llama4_pythonic.jinja) - this is based on the [official chat template](https://www.llama.com/docs/model-cards-and-prompt-formats/llama4/) for the Llama 4 models.

For Llama 4 model, use `--tool-call-parser llama4_pythonic --chat-template examples/tool_chat_template_llama4_pythonic.jinja`.

### IBM Granite

Supported models:

* `ibm-granite/granite-4.0-h-small` and other Granite 4.0 models

    Recommended flags: `--tool-call-parser granite4`

* `ibm-granite/granite-4.2-8b` and other Granite 4.2 models

    Recommended flags: `--tool-call-parser granite_toolcall_parser`

    Granite 4.2 emits tool calls in an XML format (`<tool_call><function=...><parameter=...>`). The chat template from Hugging Face can be used directly. Parallel function calls are supported.

* `ibm-granite/granite-3.0-8b-instruct`

    Recommended flags: `--tool-call-parser granite --chat-template examples/tool_chat_template_granite.jinja`

    [examples/tool_chat_template_granite.jinja](../../examples/tool_chat_template_granite.jinja): this is a modified chat template from the original on Hugging Face. Parallel function calls are supported.

* `ibm-granite/granite-3.1-8b-instruct`

    Recommended flags: `--tool-call-parser granite`

    The chat template from Huggingface can be used directly. Parallel function calls are supported.

* `ibm-granite/granite-20b-functioncalling`

    Recommended flags: `--tool-call-parser granite-20b-fc --chat-template examples/tool_chat_template_granite_20b_fc.jinja`

    [examples/tool_chat_template_granite_20b_fc.jinja](../../examples/tool_chat_template_granite_20b_fc.jinja): this is a modified chat template from the original on Hugging Face, which is not vLLM-compatible. It blends function description elements from the Hermes template and follows the same system prompt as "Response Generation" mode from [the paper](https://arxiv.org/abs/2407.00121). Parallel function calls are supported.

### InternLM Models (`internlm`)

Supported models:

* `internlm/internlm2_5-7b-chat` (confirmed)
* Additional internlm2.5 function-calling models are compatible as well

Known issues:

* Although this implementation also supports InternLM2, the tool call results are not stable when testing with the `internlm/internlm2-chat-7b` model.

Recommended flags: `--tool-call-parser internlm --chat-template examples/tool_chat_template_internlm2_tool.jinja`

### xLAM Models (`xlam`)

The xLAM tool parser is designed to support models that generate tool calls in various JSON formats. It detects function calls in several different output styles:

1. Direct JSON arrays: Output strings that are JSON arrays starting with `[` and ending with `]`
2. Thinking tags: Using `<think>...</think>` tags containing JSON arrays
3. Code blocks: JSON in code blocks (```json ...```)
4. Tool calls tags: Using `[TOOL_CALLS]` or `<tool_call>...</tool_call>` tags

Parallel function calls are supported, and the parser can effectively separate text content from tool calls.

Supported models:

* Salesforce Llama-xLAM models: `Salesforce/Llama-xLAM-2-8B-fc-r`, `Salesforce/Llama-xLAM-2-70B-fc-r`
* Qwen-xLAM models: `Salesforce/xLAM-1B-fc-r`, `Salesforce/xLAM-3B-fc-r`, `Salesforce/Qwen-xLAM-32B-fc-r`

Flags:

* For Llama-based xLAM models: `--tool-call-parser xlam --chat-template examples/tool_chat_template_xlam_llama.jinja`
* For Qwen-based xLAM models: `--tool-call-parser xlam --chat-template examples/tool_chat_template_xlam_qwen.jinja`

### Qwen Models

For Qwen2.5, the chat template in tokenizer_config.json has already included support for the Hermes-style tool use. Therefore, you can use the `hermes` parser to enable tool calls for Qwen models. For more detailed information, please refer to the official [Qwen documentation](https://qwen.readthedocs.io/en/latest/framework/function_call.html#vllm)

* `Qwen/Qwen2.5-*`
* `Qwen/QwQ-32B`

Flags: `--tool-call-parser hermes`

### DeepSeek-V3 Models (`deepseek_v3`)

Supported models:

* `deepseek-ai/DeepSeek-V3-0324` (use with [examples/tool_chat_template_deepseekv3.jinja](../../examples/tool_chat_template_deepseekv3.jinja))
* `deepseek-ai/DeepSeek-R1-0528` (use with [examples/tool_chat_template_deepseekr1.jinja](../../examples/tool_chat_template_deepseekr1.jinja))

Flags: `--tool-call-parser deepseek_v3 --chat-template {see_above}`

### DeepSeek-V3.1 Models (`deepseek_v31`)

Supported models:

* `deepseek-ai/DeepSeek-V3.1` (use with [examples/tool_chat_template_deepseekv31.jinja](../../examples/tool_chat_template_deepseekv31.jinja))

Flags: `--tool-call-parser deepseek_v31 --chat-template {see_above}`

### DeepSeek-V3.2 Models (`deepseek_v32`)

Supported models:

* `deepseek-ai/DeepSeek-V3.2`

Flags: `--enable-auto-tool-choice --tool-call-parser deepseek_v32 --reasoning-parser deepseek_v3`

### DeepSeek-V4 Models (`deepseek_v4`)

Supported models:

* `deepseek-ai/DeepSeek-V4-Flash`
* `deepseek-ai/DeepSeek-V4-Pro`

Flags: `--enable-auto-tool-choice --tool-call-parser deepseek_v4 --reasoning-parser deepseek_v4`

### DeepSeek-V4.1 Models (`deepseek_v41`)

Supported models:

* `deepseek-ai/DeepSeek-V4.1-Flash`

Flags: `--enable-auto-tool-choice --tool-call-parser deepseek_v41 --reasoning-parser deepseek_v41`

### OpenAI OSS Models (`openai`)

Supported models:

* `openai/gpt-oss-20b`
* `openai/gpt-oss-120b`

Flags: `--tool-call-parser openai`

### Kimi-K2 Models (`kimi_k2`)

Supported models:

* `moonshotai/Kimi-K2-Instruct`

Flags: `--tool-call-parser kimi_k2`

### Kimi-K3 Models (`kimi_k3`)

Supported models:

* `moonshotai/Kimi-K3`

Flags: `--enable-auto-tool-choice --tool-call-parser kimi_k3 --reasoning-parser kimi_k3`

### Kolibri 1 Models (`hf`)

Supported models:

* `Aleph-Alpha/Kolibri-1`
* `Aleph-Alpha/Kolibri-1-BF16`

Flags: `--tool-call-parser hf --reasoning-parser hf --enable-auto-tool-choice`

The `hf` parsers read Kolibri 1's output format from the [checkpoint response template](#checkpoint-response-templates-hf), so the limits of the `hf` parser apply.
Kolibri 1 emits Hermes-style tool calls, so `--tool-call-parser hermes --reasoning-parser qwen3` also works, for example for tool choices the `hf` parser rejects.

### INTELLECT-4 Models (`intellect4`)

INTELLECT-4 has no Jinja chat template: the `intellect4` tokenizer mode renders chat
messages directly to token ids, and the `intellect4` parser splits the output into
reasoning, content and tool calls.
The checkpoints are `DeepseekV4ForCausalLM`, so the mode is not selected automatically.
The tokenizer must be the INTELLECT-4 tokenizer, in which every tag of the format is a
special added token (the renderer checks this at startup), and `<｜return｜>` must be a
stop token (the checkpoint's `generation_config.json` lists it in `eos_token_id`).

Flags: `--tokenizer-mode intellect4 --reasoning-parser intellect4 --tool-call-parser intellect4 --enable-auto-tool-choice`.
Either parser flag selects the same `intellect4` parser, which always separates reasoning from content.
A tool call's arguments are typed by its parameter schema, following local `$ref`s, and
stream when the call closes.

A tag in prompt content encodes as text. In the output, the parser matches tags by token
ID, so a tag spelled out in reasoning, a message or a tool name stays text. Inside a tool
call's arguments it reads text: a value ends at `</｜content｜></｜arg｜>` followed, after
any whitespace, by the next `<｜arg｜>` or the end of the arguments, whether those are
tokens or spelled out. Whitespace around arguments is skipped, and a call cut off by the
length limit or the stop token keeps the arguments it completed.

The reasoning depth budget is `chat_template_kwargs.depth`: `low`, `high` or `max`
(16, 32 or 128), any positive number, or `"none"` for none. Without it, `reasoning_effort`
`low`, `high` or `max` sets the depth; the default is `max`. Other efforts are rejected;
`--reasoning-effort-map` (see [Reasoning Outputs](reasoning_outputs.md)) can map them, for
example `'{"medium": "high", "xhigh": "max"}'`. A `depth`, including a server default from
`--default-chat-template-kwargs`, takes precedence over `reasoning_effort`.

A constrained request keeps this format. With `--reasoning-parser intellect4` the
reasoning stays free, and the grammar starts at the `<｜user｜>` or `<｜tool｜>` token that
ends it; without the flag it starts at the first token. `tool_choice` `required` and named
functions allow only tool blocks, a structured output is the content of a `<｜user｜>`
block, and with both a structured output and `tool_choice` `auto` the model writes one or
the other. A `strict` tool, or `--tool-strict-level parameter`, holds each argument whose
schema has one JSON type, after local `$ref`s, to that schema, in any order. An argument
with a union type or no type is free text, and the grammar does not check that every
required argument is present. Free text and JSON values never spell one of the format's
tags; xgrammar cannot keep them out of a `regex` or `grammar` structured output, so one
that matches a tag can end the message early, and a `choice` that contains a tag is
rejected. A request's own `structural_tag` is passed on unchanged, so it must itself begin
with the `<｜user｜>` or `<｜tool｜>` token. These constraints are xgrammar structural tags:
they need `--structured-outputs-config.backend` `auto` or `xgrammar`, and a structured
output needs a constraint that xgrammar supports.

### Hunyuan Models (`hunyuan_a13b`)

Supported models:

* `tencent/Hunyuan-A13B-Instruct` (The chat template is already included in the Hugging Face model files.)

Flags:

* For non-reasoning: `--tool-call-parser hunyuan_a13b`
* For reasoning: `--tool-call-parser hunyuan_a13b --reasoning-parser hunyuan_a13b`

### Cohere Command (`cohere_command3` / `cohere_command4`)

Supported models:

* [`CohereLabs/command-a-reasoning-08-2025`](https://huggingface.co/CohereLabs/command-a-reasoning-08-2025) (`cohere_command3`)
* [`CohereLabs/command-a-plus-05-2026`](https://huggingface.co/CohereLabs/command-a-plus-05-2026-bf16) and [`CohereLabs/North-Mini-Code-1.0`](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) (`cohere_command4`)

Flags: `--tool-call-parser cohere_command4 --reasoning-parser cohere_command4`.

Note: the Cohere parser requires the `cohere_melody` package, which is not installed by default. Before using this parser please install the [cohere_melody](https://pypi.org/project/cohere-melody/) package.

### LongCat-Flash-Chat Models (`longcat`)

Supported models:

* `meituan-longcat/LongCat-Flash-Chat`
* `meituan-longcat/LongCat-Flash-Chat-FP8`

Flags: `--tool-call-parser longcat`

### GLM-4.5 Models (`glm45`)

Supported models:

* `zai-org/GLM-4.5`
* `zai-org/GLM-4.5-Air`
* `zai-org/GLM-4.6`

Flags: `--tool-call-parser glm45`

### GLM-4.7 and GLM-5 Models (`glm47`)

Supported models:

* `zai-org/GLM-4.7`
* `zai-org/GLM-4.7-Flash`
* `zai-org/GLM-5`
* `zai-org/GLM-5.1`
* `zai-org/GLM-5.2`
* `zai-org/GLM-5.3`
* `zai-org/GLM-5.3-Flash`

Flags: `--enable-auto-tool-choice --tool-call-parser glm47 --reasoning-parser glm47`

### FunctionGemma Models (`functiongemma`)

Google's FunctionGemma is a lightweight (270M parameter) model specifically designed for function calling.
It's built on Gemma 3 and optimized for edge deployment on devices like laptops and phones.

Supported models:

* `google/functiongemma-270m-it`

FunctionGemma uses a unique output format with `<start_function_call>` and `<end_function_call>` tags:

```text
<start_function_call>call:get_weather{location:<escape>London<escape>}<end_function_call>
```

The model is designed to be fine-tuned for specific function-calling tasks for best results.

Flags: `--tool-call-parser functiongemma --chat-template examples/tool_chat_template_functiongemma.jinja`

!!! note
    FunctionGemma is intended to be fine-tuned for your specific function-calling task.
    The base model provides general function calling capabilities, but best results
    are achieved with task-specific fine-tuning. See Google's [FunctionGemma documentation](https://ai.google.dev/gemma/docs/functiongemma) for fine-tuning guides.

### Qwen3-Coder Models (`qwen3_xml`)

Supported models:

* `Qwen/Qwen3-Coder-480B-A35B-Instruct`
* `Qwen/Qwen3-Coder-30B-A3B-Instruct`

Flags: `--tool-call-parser qwen3_xml`

### Qwen4 Models (`qwen4`)

Supported models:

* `Qwen/Qwen4-35B-A3B`
* `Qwen/Qwen4-35B-A3B-FP8`

Qwen4 uses the Qwen3-Coder XML format. Pair it with `--reasoning-parser qwen4`.

Flags: `--enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4`

### MiMo-V2.6 Models (`mimo`)

Supported models:

* `XiaomiMiMo/MiMo-V2.6-Pro-RL`
* `XiaomiMiMo/MiMo-V2.6-Flash-RL`

Use the checkpoint's chat template with `--tool-call-parser mimo --reasoning-parser mimo --enable-auto-tool-choice`.
For schema-constrained tool arguments, set `strict: true` inside each tool's `function`, or use `--tool-strict-level parameter`.
The parser supports `auto`, `required`, named tools, and `parallel_tool_calls=False`, preserving leading/trailing whitespace in string arguments.

### Step-3.5 and Step-3.7 Models (`step3p5`)

Supported models:

* `stepfun-ai/Step-3.5-Flash`
* `stepfun-ai/Step-3.5-Flash-FP8`
* `stepfun-ai/Step-3.7-Flash`

Flags: `--tool-call-parser step3p5 --reasoning-parser step3p5 --enable-auto-tool-choice`

The parser supports `auto`, `required`, and named tools.

### Olmo 3 Models (`olmo3`)

Olmo 3 models output tool calls in a format that is very similar to the one expected by the `pythonic` parser (see below), with a few differences. Each tool call is a pythonic string, but the parallel tool calls are newline-delimited, and the calls are wrapped within XML tags as `<function_calls>..</function_calls>`. In addition, the parser also allows JSON boolean and null literals (`true`, `false`, and `null`) in addition to the pythonic ones (`True`, `False`, and `None`).

Supported models:

* `allenai/Olmo-3-7B-Instruct`
* `allenai/Olmo-3-32B-Think`

Flags: `--tool-call-parser olmo3`

### Gigachat 3 Models (`gigachat3`)

Use chat template from the Hugging Face model files.

Supported models:

* `ai-sage/GigaChat3-702B-A36B-preview`
* `ai-sage/GigaChat3-702B-A36B-preview-bf16`
* `ai-sage/GigaChat3-10B-A1.8B`
* `ai-sage/GigaChat3-10B-A1.8B-bf16`

Flags: `--tool-call-parser gigachat3`

### Apertus Models (`apertus`)

Use the chat template from the examples folder; it fixes several OpenAI compatibility issues: `--chat-template /vllm-workspace/examples/tool_chat_template_apertus.jinja`

Supported models:

* `swiss-ai/Apertus-8B-Instruct-2509`
* `swiss-ai/Apertus-70B-Instruct-2509`

Flags: `--tool-call-parser apertus`

### Muse Models (`muse`)

The Muse parser supports the ATEM tool-call format used by Muse Spark Open.
Enable tool calling with `--enable-auto-tool-choice`,
`--tool-call-parser muse`, and `--reasoning-parser muse`. `musespark` is an
alias for both parsers. The `muse_glimmer` entry points keep their original channel semantics, including
recipient-less tool-parser content.

The parsers route `to=self` and recipient-less messages to reasoning,
`to=user` and `to=commentary` messages to content, and tool recipients to
ATEM tool-call extraction. `to=developer` messages are omitted. Framing
special tokens are preserved for parsing and removed from surfaced content.

The Rust frontend also provides a Muse unified parser under `muse` and
`musespark`, and selects it automatically for Muse Spark model names.
Existing automatic parser selection for Muse Glimmer is unchanged.

Parser availability alone does not enable Muse Spark model execution.

### ZAYA1 Models (`zaya`)

Supported models:

* `Zyphra/ZAYA1-8B`
* `Zyphra/ZAYA1-74B-preview`

ZAYA1 uses the Qwen3-Coder XML format inside `<zyphra_tool_call>` tags. Pair it
with `--reasoning-parser zaya`, which also treats a tool call as the end of
reasoning.

Flags: `--enable-auto-tool-choice --tool-call-parser zaya --reasoning-parser zaya`

`zaya_xml` is an alias of `zaya`.

### Ripple Models (`ripple`)

Supported models:

* `ricursiveAI/Ripple-65B-Preview`
* `ricursiveAI/Ripple-65B-Preview-NVFP4`

Ripple emits Hermes-style JSON tool calls inside `<tool_call>` tags after an
optional `<think>` block. Pair it with `--reasoning-parser ripple`.

Flags: `--enable-auto-tool-choice --tool-call-parser ripple --reasoning-parser ripple`

### Ergo Models (`ergo`)

Supported models:

* `Amazon-FMR/Ergo`
* `Amazon-FMR/Ergo-mxfp8`
* `Amazon-FMR/Ergo-bf16`

The `ergo` parser defaults to `--tool-strict-level function` (see [Server-Side Strictness Floor](#server-side-strictness-floor)).

Flags: `--enable-auto-tool-choice --tool-call-parser ergo --reasoning-parser ergo`

### Models with Pythonic Tool Calls (`pythonic`)

A growing number of models output a python list to represent tool calls instead of using JSON. This has the advantage of inherently supporting parallel tool calls and removing ambiguity around the JSON schema required for tool calls. The `pythonic` tool parser can support such models.

As a concrete example, these models may look up the weather in San Francisco and Seattle by generating:

```python
[get_weather(city='San Francisco', metric='celsius'), get_weather(city='Seattle', metric='celsius')]
```

Limitations:

* The model must not generate both text and tool calls in the same generation. This may not be hard to change for a specific model, but the community currently lacks consensus on which tokens to emit when starting and ending tool calls.  (In particular, the Llama 3.2 models emit no such tokens.)
* Llama's smaller models struggle to use tools effectively.

Example supported models:

* `meta-llama/Llama-3.2-1B-Instruct` ⚠️ (use with [examples/tool_chat_template_llama3.2_pythonic.jinja](../../examples/tool_chat_template_llama3.2_pythonic.jinja))
* `meta-llama/Llama-3.2-3B-Instruct` ⚠️ (use with [examples/tool_chat_template_llama3.2_pythonic.jinja](../../examples/tool_chat_template_llama3.2_pythonic.jinja))
* `Team-ACE/ToolACE-8B` (use with [examples/tool_chat_template_toolace.jinja](../../examples/tool_chat_template_toolace.jinja))
* `fixie-ai/ultravox-v0_4-ToolACE-8B` (use with [examples/tool_chat_template_toolace.jinja](../../examples/tool_chat_template_toolace.jinja))
* `meta-llama/Llama-4-Scout-17B-16E-Instruct` ⚠️ (use with [examples/tool_chat_template_llama4_pythonic.jinja](../../examples/tool_chat_template_llama4_pythonic.jinja))
* `meta-llama/Llama-4-Maverick-17B-128E-Instruct` ⚠️ (use with [examples/tool_chat_template_llama4_pythonic.jinja](../../examples/tool_chat_template_llama4_pythonic.jinja))

Flags: `--tool-call-parser pythonic --chat-template {see_above}`

!!! warning
    Llama's smaller models frequently fail to emit tool calls in the correct format. Results may vary depending on the model.

## Benchmarking Tool-Calling Performance

To measure serving latency and throughput on realistic tool-calling traffic,
use the BFCL (Berkeley Function Calling Leaderboard) dataset with
`vllm bench serve`. See the [BFCL benchmark example](../benchmarking/cli.md#bfcl-tool-calling-benchmark)
for the full server + client commands.

## How to Write a Tool Parser Plugin

A tool parser plugin is a Python file containing one or more ToolParser implementations. You can write a ToolParser similar to the `Hermes2ProToolParser` in [vllm/tool_parsers/hermes_tool_parser.py](../../vllm/tool_parsers/hermes_tool_parser.py).

Here is a summary of a plugin file:

??? code

    ```python

    # import the required packages

    # define a tool parser and register it to vllm
    # the name list in register_module can be used
    # in --tool-call-parser. you can define as many
    # tool parsers as you want here.
    class ExampleToolParser(ToolParser):
        def __init__(self, tokenizer: TokenizerLike):
            super().__init__(tokenizer)

        # adjust request. e.g.: set skip special tokens
        # to False for tool call output.
        def adjust_request(self, request: ChatCompletionRequest | ResponsesRequest) -> ChatCompletionRequest | ResponsesRequest:
            return request

        # implement the tool call parse for stream call
        def extract_tool_calls_streaming(
            self,
            previous_text: str,
            current_text: str,
            delta_text: str,
            previous_token_ids: Sequence[int],
            current_token_ids: Sequence[int],
            delta_token_ids: Sequence[int],
            request: ChatCompletionRequest,
        ) -> DeltaMessage | None:
            return delta

        # implement the tool parse for non-stream call
        def extract_tool_calls(
            self,
            model_output: str,
            request: ChatCompletionRequest,
        ) -> ExtractedToolCallInformation:
            return ExtractedToolCallInformation(tools_called=False,
                                                tool_calls=[],
                                                content=text)
    # register the tool parser to ToolParserManager
    ToolParserManager.register_lazy_module(
        name="example",
        module_path="vllm.tool_parsers.example",
        class_name="ExampleToolParser",
    )

    ```

Then you can use this plugin in the command line like this.

```bash
    --enable-auto-tool-choice \
    --tool-parser-plugin <absolute path of the plugin file>
    --tool-call-parser example \
    --chat-template <your chat template> \
```
