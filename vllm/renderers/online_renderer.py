# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, TypeAlias, cast

import regex
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputItem
from openai.types.responses.tool import Mcp, Tool
from openai_harmony import Message as OpenAIMessage
from openai_harmony import ToolNamespaceConfig

from vllm.config import ModelConfig
from vllm.entrypoints.generate.base.protocol import validate_request_mm_kwargs
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
)
from vllm.entrypoints.openai.parser.harmony_utils import (
    BUILTIN_TOOL_TO_MCP_SERVER_LABEL,
    build_harmony_preamble,
    extract_instructions_from_messages,
    get_user_message,
    has_custom_tools,
    parse_chat_inputs_to_harmony_messages,
    render_for_completion,
)
from vllm.entrypoints.openai.responses.harmony import (
    construct_harmony_previous_input_messages,
    response_input_to_harmony,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import (
    construct_input_messages,
    construct_tool_dicts,
    extract_tool_types,
    has_tool_search_output,
)
from vllm.entrypoints.serve import create_error_response
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMValidationError
from vllm.inputs import (
    EngineInput,
    PromptType,
    SingletonPrompt,
    TokensPrompt,
    mm_input,
    tokens_input,
)
from vllm.logger import init_logger
from vllm.multimodal.inputs import MultiModalKwargsItems
from vllm.parser import Parser, ParserManager
from vllm.renderers import (
    BaseRenderer,
    ChatParams,
    TokenizeParams,
    map_reasoning_effort,
    merge_kwargs,
)
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ChatTemplateContentFormatOption,
    ConversationMessage,
    has_non_text_content,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.chat_template import has_request_chat_template
from vllm.renderers.hf import (
    HfRenderer,
    resolve_chat_template,
    resolve_chat_template_content_format,
)
from vllm.renderers.inputs.preprocess import (
    extract_prompt_components,
    parse_model_prompt,
    prompt_to_seq,
)
from vllm.renderers.metrics import observe_request_render_duration
from vllm.utils.mistral import is_mistral_tokenizer, is_mistral_tool_parser
from vllm.utils.mistral import mt as _mt

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.entrypoints.mcp.tool_server import ToolServer


ResponsesPreviousMessages: TypeAlias = (
    list[ChatCompletionMessageParam] | list[OpenAIMessage]
)


@dataclass(frozen=True, slots=True)
class ResponsesRenderResult:
    messages: ResponsesPreviousMessages
    engine_input: EngineInput


def _extract_allowed_tools_from_mcp_requests(
    tools: list[Tool],
) -> dict[str, list[str] | None]:
    allowed_tools_map: dict[str, list[str] | None] = {}
    for tool in tools:
        if not isinstance(tool, Mcp):
            continue

        allowed_tools = None
        if isinstance(tool.allowed_tools, list):
            allowed_tools = tool.allowed_tools
        elif tool.allowed_tools is not None:
            allowed_tools = tool.allowed_tools.tool_names
        if allowed_tools is not None and "*" in allowed_tools:
            allowed_tools = None
        allowed_tools_map[tool.server_label] = allowed_tools
    return allowed_tools_map


def _reused_prompt_token_ids(
    request: Any, renderer: BaseRenderer, messages: list[Any] | None = None
) -> list[int] | None:
    """Pop prompt token ids forwarded for decode-side reuse, if any.

    Disaggregated serving carries the prefill stage's ids in
    `kv_transfer_params` so the decode stage can skip re-tokenizing. Removing
    the key keeps the id list out of the engine's sampling metadata.

    Returns None when token ids alone are not enough. For example, the
    user may want the rendered prompt back, or may have sent media for
    the model to see. In those cases, conversation is re-rendered instead.
    Otherwise raises VLLMValidationError if the ids are malformed or out of
    vocabulary.
    """
    kv = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv, dict):
        return None
    ids = kv.pop("prompt_token_ids", None)
    if ids is None:
        return None
    if getattr(request, "echo", False):
        logger.debug(
            "Ignoring kv_transfer_params['prompt_token_ids']: "
            "echo is set, so messages are rendered instead."
        )
        return None
    if getattr(request, "return_prompt_text", False):
        logger.debug(
            "Ignoring kv_transfer_params['prompt_token_ids']: "
            "return_prompt_text is set, so messages are rendered instead."
        )
        return None
    if has_non_text_content(messages):
        logger.debug(
            "Ignoring kv_transfer_params['prompt_token_ids']: "
            "messages have non-text content and are rendered instead."
        )
        return None
    # bool is an int subclass, hence the exact type check.
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(x) is not int or x < 0 for x in ids)
    ):
        raise VLLMValidationError(
            "`kv_transfer_params['prompt_token_ids']` must be a non-empty list "
            "of non-negative integers.",
            parameter="kv_transfer_params.prompt_token_ids",
        )
    # The engine checks this too, but only after a streamed response starts.
    renderer.validate_token_ids(ids, parameter="kv_transfer_params.prompt_token_ids")
    return ids


class OnlineRenderer:
    def __init__(
        self,
        model_config: ModelConfig,
        renderer: BaseRenderer,
        *,
        request_logger: RequestLogger | None,
        chat_template: str | None,
        chat_template_content_format: ChatTemplateContentFormatOption,
        trust_request_chat_template: bool = False,
        trust_request_mm_kwargs: bool = False,
        enable_auto_tools: bool = False,
        exclude_tools_when_tool_choice_none: bool = False,
        tool_parser: str | None = None,
        reasoning_parser: str | None = None,
        tool_strict_level: str | None = None,
        default_chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort_map: dict[str, str] | None = None,
        log_error_stack: bool = False,
    ) -> None:
        self.model_config = model_config
        self.renderer = renderer
        self.request_logger = request_logger

        self.enable_auto_tools = enable_auto_tools
        self.exclude_tools_when_tool_choice_none = exclude_tools_when_tool_choice_none
        self.use_harmony = model_config.hf_config.model_type == "gpt_oss"
        self.parser: type[Parser] | None = ParserManager.get_parser(
            tool_parser_name=tool_parser,
            reasoning_parser_name=reasoning_parser,
            enable_auto_tools=enable_auto_tools,
            tool_strict_level=tool_strict_level,
            model_name=model_config.model,
            is_harmony=self.use_harmony,
            tokenizer=renderer.tokenizer,
        )

        self.chat_template = chat_template
        self.chat_template_content_format: ChatTemplateContentFormatOption = (
            chat_template_content_format
        )
        self.default_chat_template_kwargs: dict[str, Any] = (
            default_chat_template_kwargs or {}
        )
        self.reasoning_effort_map: dict[str, str] = reasoning_effort_map or {}
        self.trust_request_chat_template = trust_request_chat_template
        self.trust_request_mm_kwargs = trust_request_mm_kwargs

        self.log_error_stack = log_error_stack
        self.supports_browsing = False
        self.supports_code_interpreter = False

    def warmup(self) -> None:
        self.renderer.warmup(
            ChatParams(
                chat_template=self.chat_template,
                chat_template_content_format=self.chat_template_content_format,
                chat_template_kwargs=self.default_chat_template_kwargs,
            )
        )

    def effective_chat_template_kwargs(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> dict[str, Any]:
        return (
            request.build_chat_params(
                self.chat_template,
                self.chat_template_content_format,
                self.reasoning_effort_map,
            )
            .with_defaults(self.default_chat_template_kwargs)
            .chat_template_kwargs
        )

    async def render_chat(
        self,
        request: ChatCompletionRequest,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], list[EngineInput]] | ErrorResponse:
        """Core preprocessing logic for chat requests (no model/engine check).

        Called directly by render_chat_request and delegated to by
        OpenAIServingChat.render_chat_request after its engine-aware checks.

        Decode-side token reuse (ids forwarded in `kv_transfer_params`) is
        handled deeper, in `preprocess_chat` / `_make_request_with_harmony`,
        so it skips only templating and tokenization while tool-choice
        validation and `adjust_request` still run and the output is
        detokenized (text-out).
        """
        render_start = time.perf_counter()
        tokenizer = self.renderer.tokenizer

        tool_parser = self.parser.tool_parser_cls if self.parser is not None else None

        if is_mistral_tokenizer(tokenizer):
            # because of issues with pydantic we need to potentially
            # re-serialize the tool_calls field of the request
            _mt.maybe_serialize_tool_calls(request)  # type: ignore[arg-type]
            _mt.truncate_tool_call_ids(request)  # type: ignore[arg-type]
            _mt.validate_request_params(request)

        # Check if tool parsing is unavailable (common condition)
        tool_parsing_unavailable = (
            tool_parser is None
            and not is_mistral_tokenizer(tokenizer)
            and not self.use_harmony
        )

        # Validate tool_choice when tool parsing is required but unavailable
        if tool_parsing_unavailable and request.tool_choice not in (
            None,
            "none",
        ):
            if request.tool_choice == "auto" and not self.enable_auto_tools:
                # for hf tokenizers, "auto" tools requires
                # --enable-auto-tool-choice and --tool-call-parser
                return self.create_error_response(
                    '"auto" tool choice requires '
                    "--enable-auto-tool-choice and --tool-call-parser to be set"
                )
            elif request.tool_choice != "auto":
                # "required" or named tool requires tool parser
                if isinstance(request.tool_choice, ChatCompletionNamedToolChoiceParam):
                    tool_choice_desc = f'function "{request.tool_choice.function.name}"'
                else:
                    tool_choice_desc = f'"{request.tool_choice}"'
                return self.create_error_response(
                    f"tool_choice={tool_choice_desc} requires "
                    "--tool-call-parser to be set"
                )

        if request.tools is None or (
            request.tool_choice == "none" and self.exclude_tools_when_tool_choice_none
        ):
            tool_dicts = None
        else:
            tool_dicts = [tool.model_dump() for tool in request.tools]

        if not self.use_harmony:
            # Common case.
            error_check_ret = self.validate_chat_template(
                request_chat_template=request.chat_template,
                chat_template_kwargs=request.chat_template_kwargs,
                trust_request_chat_template=self.trust_request_chat_template,
            )
            if error_check_ret is not None:
                return error_check_ret

            conversation, engine_inputs = await self.preprocess_chat(
                request,
                request.messages,
                default_template=self.chat_template,
                default_template_content_format=self.chat_template_content_format,
                default_template_kwargs=self.default_chat_template_kwargs,
                tool_dicts=tool_dicts,
                parser=self.parser,
                skip_mm_cache=skip_mm_cache,
                tok_params=tok_params,
            )
        else:
            # For GPT-OSS.
            self.adjust_harmony_request(request)
            should_include_tools = tool_dicts is not None
            conversation, engine_inputs = self._make_request_with_harmony(
                request,
                should_include_tools,
                tok_params=tok_params,
            )

        observe_request_render_duration(
            cast(str, self.model_config.served_model_name),
            "chat",
            time.perf_counter() - render_start,
        )
        return conversation, engine_inputs

    async def render_responses(
        self,
        request: ResponsesRequest,
        *,
        previous_messages: ResponsesPreviousMessages | None = None,
        previous_response_outputs: list[ResponseOutputItem] | None = None,
        tool_server: "ToolServer | None" = None,
        skip_mm_cache: bool = False,
    ) -> ResponsesRenderResult | ErrorResponse:
        """Render a Responses request using only explicitly supplied history."""
        template_error = self.validate_chat_template(
            request_chat_template=None,
            chat_template_kwargs=request.chat_template_kwargs,
            trust_request_chat_template=self.trust_request_chat_template,
        )
        if template_error is not None:
            return template_error

        if self.use_harmony:
            return self._render_responses_with_harmony(
                request,
                previous_messages=previous_messages,
                previous_response_outputs=previous_response_outputs,
                tool_server=tool_server,
            )

        if previous_messages is not None and any(
            isinstance(message, OpenAIMessage) for message in previous_messages
        ):
            return self.create_error_response(
                "Non-Harmony Responses history must use chat messages.",
                err_type="invalid_request_error",
                param="previous_response_id",
            )

        tool_dicts = construct_tool_dicts(
            request.template_tools(),
            request.tool_choice,
            exclude_tools_when_tool_choice_none=(
                self.exclude_tools_when_tool_choice_none
            ),
        )
        # Reference only functions the template is given (none when tools are
        # excluded for tool_choice="none").
        tool_reference_names = None
        if (
            tool_dicts
            and has_tool_search_output(request.input)
            and self._renders_tool_reference(tool_dicts)
        ):
            tool_reference_names = frozenset(
                tool["function"]["name"] for tool in tool_dicts
            )
        messages = construct_input_messages(
            request_instructions=request.instructions,
            request_input=request.input,
            tool_reference_names=tool_reference_names,
            prev_msg=list(previous_messages) if previous_messages is not None else None,
            prev_response_output=(
                list(previous_response_outputs)
                if previous_response_outputs is not None
                else None
            ),
        )
        chat_template_kwargs = self.effective_chat_template_kwargs(request)
        _, engine_inputs = await self.preprocess_chat(
            request,
            messages,
            default_template=self.chat_template,
            default_template_content_format=self.chat_template_content_format,
            default_template_kwargs=chat_template_kwargs,
            tool_dicts=tool_dicts,
            parser=self.parser,
            skip_mm_cache=skip_mm_cache,
        )
        return self._responses_render_result(messages, engine_inputs)

    def _renders_tool_reference(self, tool_dicts: list[dict[str, Any]]) -> bool:
        """Whether the chat template renders `tool_reference` content parts.

        Same check as for templates such as GLM-5.3's, which print each
        referenced tool's definition from `tools`. The parts must also reach
        the template: the "string" content format turns them into plain text.
        Renderers that do not apply a Jinja chat template get schema lines.
        """
        renderer = self.renderer
        if not isinstance(renderer, HfRenderer) or renderer.tokenizer is None:
            return False
        chat_template = resolve_chat_template(
            renderer.tokenizer,
            self.chat_template,
            tool_dicts,
            model_config=self.model_config,
        )
        if chat_template is None or "tool_reference" not in chat_template:
            return False
        content_format = resolve_chat_template_content_format(
            self.chat_template,
            tool_dicts,
            self.chat_template_content_format,
            renderer.tokenizer,
            model_config=self.model_config,
        )
        return content_format != "string"

    def _render_responses_with_harmony(
        self,
        request: ResponsesRequest,
        *,
        previous_messages: ResponsesPreviousMessages | None,
        previous_response_outputs: list[ResponseOutputItem] | None,
        tool_server: "ToolServer | None",
    ) -> ResponsesRenderResult | ErrorResponse:
        self.adjust_harmony_request(request)

        if previous_messages is not None and any(
            not isinstance(message, OpenAIMessage) for message in previous_messages
        ):
            return self.create_error_response(
                "Harmony Responses history must use Harmony messages.",
                err_type="invalid_request_error",
                param="previous_response_id",
            )

        messages: list[OpenAIMessage] = []
        request_input = request.input
        if previous_messages is None:
            tool_types = extract_tool_types(request.tools)
            with_custom_tools = has_custom_tools(tool_types)
            instructions = request.instructions
            if instructions is None and isinstance(request_input, list):
                instructions, request_input = extract_instructions_from_messages(
                    request_input
                )
            descriptions = self._get_harmony_builtin_tool_descriptions(
                request.tools,
                tool_types,
                tool_server,
            )
            messages.extend(
                build_harmony_preamble(
                    instructions=instructions,
                    tools=request.tools if with_custom_tools else None,
                    reasoning_effort=map_reasoning_effort(
                        request.reasoning.effort if request.reasoning else None,
                        self.reasoning_effort_map,
                    ),
                    with_custom_tools=with_custom_tools,
                    **descriptions,
                )
            )
            messages.extend(construct_harmony_previous_input_messages(request))
        else:
            messages.extend(previous_messages)

        previous_outputs = list(previous_response_outputs or ())
        try:
            if isinstance(request_input, str):
                if request_input or not request.previous_input_messages:
                    messages.append(get_user_message(request_input))
            else:
                for response_message in request_input:
                    new_message = response_input_to_harmony(
                        response_message,
                        previous_outputs,
                    )
                    if new_message is not None:
                        messages.append(new_message)
                    if isinstance(response_message, ResponseFunctionToolCall):
                        previous_outputs.append(response_message)
        except (ValueError, VLLMValidationError) as exc:
            return self.create_error_response(
                str(exc),
                err_type="invalid_request_error",
                param="input",
            )

        return ResponsesRenderResult(
            messages=messages,
            engine_input=self.render_responses_harmony_messages(
                messages,
                cache_salt=request.cache_salt,
                tok_params=request.build_tok_params(self.model_config),
            ),
        )

    def _get_harmony_builtin_tool_descriptions(
        self,
        tools: list[Tool],
        tool_types: set[str],
        tool_server: "ToolServer | None",
    ) -> dict[str, ToolNamespaceConfig | None]:
        allowed_tools = _extract_allowed_tools_from_mcp_requests(tools)
        descriptions: dict[str, ToolNamespaceConfig | None] = {}
        for server_name, request_name in BUILTIN_TOOL_TO_MCP_SERVER_LABEL.items():
            description = (
                tool_server.get_tool_description(
                    server_name,
                    allowed_tools.get(request_name),
                )
                if request_name in tool_types
                and tool_server is not None
                and tool_server.has_tool(server_name)
                else None
            )
            descriptions[f"{server_name}_description"] = description
        return descriptions

    def render_responses_harmony_messages(
        self,
        messages: list[OpenAIMessage],
        *,
        cache_salt: str | None,
        tok_params: TokenizeParams | None = None,
    ) -> EngineInput:
        arrival_time = time.time()
        prompt = TokensPrompt(prompt_token_ids=render_for_completion(messages))
        if tok_params is not None:
            tok_params.apply_post_tokenization(
                self.renderer.tokenizer,
                prompt,
            )
        engine_input = tokens_input(prompt["prompt_token_ids"], cache_salt=cache_salt)
        engine_input["arrival_time"] = arrival_time
        return engine_input

    def _responses_render_result(
        self,
        messages: list[ChatCompletionMessageParam],
        engine_inputs: list[EngineInput],
    ) -> ResponsesRenderResult | ErrorResponse:
        if len(engine_inputs) != 1:
            return self.create_error_response(
                f"Expected exactly 1 engine prompt, got {len(engine_inputs)}"
            )
        return ResponsesRenderResult(
            messages=messages,
            engine_input=engine_inputs[0],
        )

    def adjust_harmony_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> None:
        """Apply the Harmony parser's `adjust_request` to `request` in place.

        Every Harmony render path must call this before sampling params are
        built from `request`.
        """
        if self.parser is None:
            return
        # HarmonyParser doesn't need chat_template_kwargs
        # TODO: Unify adjust_request() call with non-harmony branch
        self.parser(
            self.renderer.get_tokenizer(),
            request.tools,
            model_config=self.model_config,
        ).adjust_request(request=request)

    def _make_request_with_harmony(
        self,
        request: ChatCompletionRequest,
        should_include_tools: bool = True,
        tok_params: TokenizeParams | None = None,
    ):
        """Build Harmony (GPT-OSS) messages and engine prompt from a chat request."""
        reuse_ids = _reused_prompt_token_ids(request, self.renderer)
        if reuse_ids:
            # Decode-side token reuse: feed the forwarded ids straight to the
            # engine. Harmony has no adjust_request hook to preserve.
            engine_input = tokens_input(reuse_ids, cache_salt=request.cache_salt)
            return [], [engine_input]

        messages: list[OpenAIMessage] = []

        # because of issues with pydantic we need to potentially
        # re-serialize the tool_calls field of the request
        # for more info: see comment in `maybe_serialize_tool_calls`
        _mt.maybe_serialize_tool_calls(request)  # type: ignore[arg-type]

        chat_messages = list(request.messages)
        instructions, chat_messages = extract_instructions_from_messages(chat_messages)

        # Add system message.
        # NOTE: In Chat Completion API, browsing is enabled by default
        # if the model supports it. TODO: Support browsing.
        assert not self.supports_browsing
        assert not self.supports_code_interpreter
        reasoning_effort = map_reasoning_effort(
            request.reasoning_effort, self.reasoning_effort_map
        )
        if reasoning_effort == "none":
            raise VLLMValidationError(
                f"Harmony does not support {reasoning_effort=}",
                parameter="reasoning_effort",
            )
        tools = request.tools if should_include_tools else None
        messages.extend(
            build_harmony_preamble(
                instructions=instructions,
                tools=tools,  # type: ignore[arg-type]
                reasoning_effort=reasoning_effort,
                with_custom_tools=should_include_tools,
            )
        )

        # Add remaining conversation messages.
        messages.extend(parse_chat_inputs_to_harmony_messages(chat_messages))

        # Render prompt token ids.

        prompt = TokensPrompt(prompt_token_ids=render_for_completion(messages))
        if tok_params is not None:
            tok_params.apply_post_tokenization(
                self.renderer.tokenizer,
                prompt,
            )
        engine_input = tokens_input(
            prompt["prompt_token_ids"], cache_salt=request.cache_salt
        )

        return messages, [engine_input]

    async def render_completion(
        self,
        request: CompletionRequest,
        *,
        skip_mm_cache: bool = False,
    ) -> list[EngineInput] | ErrorResponse:
        """Core preprocessing logic for completion requests (no model/engine check).

        Called directly by render_completion_request and delegated to by
        OpenAIServingCompletion.render_completion_request after its engine-aware checks.
        """
        render_start = time.perf_counter()
        prompt_input = request.prompt
        if request.suffix is not None:
            if request.echo:
                return self.create_error_response(
                    "Echo is unsupported with suffix.",
                    param="suffix",
                )

            if request.prompt_embeds is not None:
                return self.create_error_response(
                    "suffix is not supported with prompt_embeds",
                    param="suffix",
                )

            if request.truncate_prompt_tokens is not None:
                return self.create_error_response(
                    "suffix is not supported with truncate_prompt_tokens",
                    param="suffix",
                )

            if isinstance(request.prompt, str):
                rendered_prompt = self.renderer.render_completion_suffix(
                    request.prompt, request.suffix
                )
                if rendered_prompt is None:
                    return self.create_error_response(
                        "suffix is only supported for models with FIM completion "
                        "rendering",
                        param="suffix",
                    )
                prompt_input = rendered_prompt
            elif isinstance(request.prompt, list) and all(
                isinstance(prompt, str) for prompt in request.prompt
            ):
                rendered_prompts = []
                for prompt in cast(list[str], request.prompt):
                    rendered_prompt = self.renderer.render_completion_suffix(
                        prompt, request.suffix
                    )
                    if rendered_prompt is None:
                        return self.create_error_response(
                            "suffix is only supported for models with FIM completion "
                            "rendering",
                            param="suffix",
                        )
                    rendered_prompts.append(rendered_prompt)
                prompt_input = rendered_prompts
            else:
                return self.create_error_response(
                    "suffix requires text prompt input for FIM completion rendering",
                    param="suffix",
                )

        if request.echo and request.prompt_embeds is not None:
            return self.create_error_response("Echo is unsupported with prompt embeds.")

        if request.prompt_logprobs is not None and request.prompt_embeds is not None:
            return self.create_error_response(
                "prompt_logprobs is not compatible with prompt embeds."
            )

        engine_inputs = await self.preprocess_completion(
            request,
            prompt_input=prompt_input,
            prompt_embeds=request.prompt_embeds,
            skip_mm_cache=skip_mm_cache,
        )

        observe_request_render_duration(
            cast(str, self.model_config.served_model_name),
            "completion",
            time.perf_counter() - render_start,
        )
        return engine_inputs

    def create_error_response(
        self,
        message: str | Exception,
        err_type: str = "BadRequestError",
        status_code: HTTPStatus = HTTPStatus.BAD_REQUEST,
        param: str | None = None,
    ) -> ErrorResponse:
        return create_error_response(message, err_type, status_code, param)

    def validate_chat_template(
        self,
        request_chat_template: str | None,
        chat_template_kwargs: dict[str, Any] | None,
        trust_request_chat_template: bool,
    ) -> ErrorResponse | None:
        if not has_request_chat_template(request_chat_template, chat_template_kwargs):
            return None
        if not trust_request_chat_template:
            return self.create_error_response(
                "Chat template is passed with request, but "
                "--trust-request-chat-template is not set. "
                "Refused request with untrusted chat template."
            )
        try:
            self.renderer.validate_request_chat_template()
        except VLLMValidationError as error:
            return self.create_error_response(error)
        return None

    async def preprocess_completion(
        self,
        request: Any,
        prompt_input: str | list[str] | list[int] | list[list[int]] | None,
        prompt_embeds: bytes | list[bytes] | None,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> list[EngineInput]:
        """Copied from GenerateBaseServing._preprocess_completion."""
        prompts = list[SingletonPrompt | bytes]()
        if prompt_embeds is not None:  # embeds take higher priority
            prompts.extend(prompt_to_seq(prompt_embeds))
        if prompt_input is not None:
            prompts.extend(prompt_to_seq(prompt_input))
        return await self.preprocess_cmpl(
            request, prompts, skip_mm_cache=skip_mm_cache, tok_params=tok_params
        )

    async def preprocess_cmpl(
        self,
        request: Any,
        prompts: Sequence[PromptType | bytes],
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> list[EngineInput]:
        """Copied from GenerateBaseServing._preprocess_cmpl."""
        renderer = self.renderer
        model_config = self.model_config
        validate_request_mm_kwargs(
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
            trust_request_mm_kwargs=self.trust_request_mm_kwargs,
        )

        parsed_prompts = [
            (
                prompt
                if isinstance(prompt, bytes)
                else parse_model_prompt(model_config, prompt)
            )
            for prompt in prompts
        ]
        if tok_params is None:
            tok_params = request.build_tok_params(self.model_config)

        return await renderer.render_cmpl_async(
            parsed_prompts,
            tok_params,
            prompt_extras={
                k: v
                for k in ("mm_processor_kwargs", "media_io_kwargs", "cache_salt")
                if (v := getattr(request, k, None)) is not None
            },
            skip_mm_cache=skip_mm_cache,
        )

    async def _assemble_epd_chat(
        self,
        request: ChatCompletionRequest,
        chat_params: ChatParams,
        tok_params: TokenizeParams,
    ) -> tuple[list[ConversationMessage], EngineInput]:
        from vllm.entrypoints.scale_out.token_in_token_out.mm_features import (
            assemble_media_fragments,
            find_image_anchors,
            mm_kwargs_from_features,
            rebuild_mm_placeholders,
        )
        from vllm.entrypoints.scale_out.token_in_token_out.protocol import MediaFragment

        mm_config = self.model_config.multimodal_config
        from_kv = (request.kv_transfer_params or {}).get("do_remote_prefill") is True
        if (
            mm_config is None
            or not mm_config.allow_missing_mm_embeddings
            or self.model_config.is_encoder_decoder
            or not (request.ec_transfer_params or from_kv)
        ):
            raise VLLMValidationError("EPD chat fragments require a consumer worker")

        fragments = [
            MediaFragment.model_validate(fragment)
            for fragment in request.epd_media_fragments or []
        ]
        if not fragments:
            raise VLLMValidationError("EPD chat requires at least one media fragment")
        messages: list[Any] = []
        count = 0
        for message in request.messages:
            content = message.get("content")
            if not isinstance(content, list):
                messages.append(message)
                continue
            parts: list[Any] = []
            for part in content:
                if part.get("type") != "image_url" and "image_url" not in part:
                    if part.get("type") != "text":
                        raise VLLMValidationError(
                            "EPD chat fragments only support images"
                        )
                    parts.append(part)
                    continue
                parts.append({"image_url": None, "uuid": f"epd-image-{count}"})
                count += 1
            messages.append({**message, "content": parts})
        if count != len(fragments):
            raise VLLMValidationError("Expected one EPD fragment per image in messages")

        conversation, prompt = await self.renderer.render_messages_async(
            messages, chat_params
        )
        (tokenized,) = await self.renderer.tokenize_prompts_async([prompt], tok_params)
        skeleton = cast(TokensPrompt, tokenized).get("prompt_token_ids")
        if not skeleton:
            raise VLLMValidationError("No EPD chat prompt skeleton was tokenized")
        tokens, features = assemble_media_fragments(
            skeleton, find_image_anchors(skeleton, fragments), fragments
        )
        engine_input = mm_input(
            prompt_token_ids=tokens,
            mm_kwargs=MultiModalKwargsItems(mm_kwargs_from_features(features)),
            mm_hashes=features.mm_hashes,
            mm_placeholders=rebuild_mm_placeholders(features.mm_placeholders),
            cache_salt=request.cache_salt,
        )
        engine_input["skip_mm_cache"] = True
        if from_kv and not request.ec_transfer_params:
            engine_input["mm_metadata_only"] = features.metadata_only_indices()
        return conversation, engine_input

    async def _render_epd_prompt_layout(
        self,
        messages: list[ChatCompletionMessageParam],
        chat_params: ChatParams,
        tok_params: TokenizeParams,
        anchor: list[int],
    ) -> dict[str, Any] | None:
        """Trace image occurrences through the template without fetching media."""
        tag = f"__epd_{uuid.uuid4().hex}_"
        plain: list[Any] = []
        marked: list[Any] = []
        count = 0
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                plain.append(message)
                marked.append(message)
                continue
            parts: list[Any] = []
            tagged: list[Any] = []
            for part in content:
                if "image_url" not in part:
                    if part.get("type") != "text":
                        return None
                    parts.append(part)
                    tagged.append(part)
                    continue
                image = {"image_url": None, "uuid": str(count)}
                parts.append(image)
                tagged.extend(
                    (
                        {"type": "text", "text": f"{tag}{count}s__"},
                        image,
                        {"type": "text", "text": f"{tag}{count}e__"},
                    )
                )
                count += 1
            plain.append({**message, "content": parts})
            marked.append({**message, "content": tagged})

        renderer = self.renderer
        _, prompt = await renderer.render_messages_async(plain, chat_params)
        _, traced = await renderer.render_messages_async(marked, chat_params)
        raw, trace = prompt.get("prompt"), traced.get("prompt")
        if not isinstance(raw, str) or not isinstance(trace, str):
            return None

        # Reject templates whose output changes when markers are inserted.
        pattern = regex.compile(rf"{tag}(\d+)([se])__")
        positions = {}
        removed = 0
        for match in pattern.finditer(trace):
            key = (int(match[1]), match[2])
            if key in positions:
                return None
            positions[key] = match.start() - removed
            removed += len(match[0])
        if len(positions) != 2 * count or pattern.sub("", trace) != raw:
            return None

        anchor_text = renderer.get_tokenizer().decode(anchor, skip_special_tokens=False)
        if not anchor_text:
            return None
        (tokenized,) = await renderer.tokenize_prompts_async(
            [{"prompt": raw}], replace(tok_params, return_token_offsets=True)
        )
        tokens_prompt = cast(TokensPrompt, tokenized)
        tokens = tokens_prompt.get("prompt_token_ids")
        offsets = tokens_prompt.get("prompt_token_offsets")
        if not tokens or not offsets:
            return None
        starts = {s: i for i, (s, e) in enumerate(offsets) if s < e}
        ends = {e: i + 1 for i, (s, e) in enumerate(offsets) if s < e}
        slots = []
        for i in range(count):
            left, right = positions.get((i, "s")), positions.get((i, "e"))
            if left is None or right is None or left >= right:
                return None
            pos = raw.find(anchor_text, left, right)
            if pos < 0 or raw.find(anchor_text, pos + 1, right) != -1:
                return None
            start, end = starts.get(pos), ends.get(pos + len(anchor_text))
            if start is None or end is None or tokens[start:end] != anchor:
                return None
            slots.append([start, end])
        return {"token_ids": tokens, "slots": slots}

    async def _render_epd_image_shard(
        self, request: ChatCompletionRequest, tok_params: TokenizeParams
    ) -> tuple[list[ConversationMessage], EngineInput] | None:
        indices = request.epd_encode_image_fragments
        if indices is None:
            return None
        if (
            request.stream
            or request.epd_media_fragments is not None
            or (not indices or len(set(indices)) != len(indices) or min(indices) < 0)
        ):
            raise VLLMValidationError("Invalid EPD image fragment request")
        if request.mm_processor_kwargs or request.media_io_kwargs:
            return None
        processor = self.renderer.get_mm_processor()
        anchor = await asyncio.to_thread(lambda: processor.epd_image_anchor)
        if not anchor:
            return None
        conversation, media, uuids = await parse_chat_messages_async(
            request.messages,
            self.model_config,
            content_format="openai",
            media_io_kwargs=self.renderer._get_default_media_io_kwargs(),
        )
        if not media or set(media) != {"image"}:
            raise VLLMValidationError("EPD fragment encoding accepts only raw images")

        prompt = TokensPrompt(
            prompt_token_ids=anchor * len(indices),
            multi_modal_data=media,
        )
        if uuids is not None:
            prompt["multi_modal_uuids"] = uuids
        if request.cache_salt is not None:
            prompt["cache_salt"] = request.cache_salt
        (engine_input,) = await self.renderer.render_cmpl_async(
            [prompt], tok_params, skip_mm_cache=True
        )
        request._epd_image_anchor = anchor
        return conversation, engine_input

    async def preprocess_chat(
        self,
        request: Any,
        messages: list[Any],
        default_template: str | None,
        default_template_content_format: ChatTemplateContentFormatOption,
        default_template_kwargs: dict[str, Any] | None,
        tool_dicts: list[dict[str, Any]] | None = None,
        parser: type[Parser] | None = None,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], list[EngineInput]]:
        """Copied from GenerateBaseServing._preprocess_chat."""
        renderer = self.renderer
        renderer.validate_request_chat_template_kwargs(
            getattr(request, "chat_template_kwargs", None)
        )
        validate_request_mm_kwargs(
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
            trust_request_mm_kwargs=self.trust_request_mm_kwargs,
        )
        default_template_kwargs = merge_kwargs(
            default_template_kwargs,
            dict(
                tools=tool_dicts,
                tokenize=(
                    is_mistral_tokenizer(renderer.tokenizer)
                    or self.model_config.enable_prompt_embeds
                ),
            ),
        )

        if tok_params is None:
            tok_params = request.build_tok_params(self.model_config)
        build_kwargs: dict[str, Any] = {}
        if isinstance(
            request, (ChatCompletionRequest, ResponsesRequest, TokenizeChatRequest)
        ):
            build_kwargs["reasoning_effort_map"] = self.reasoning_effort_map
        chat_params = request.build_chat_params(
            default_template, default_template_content_format, **build_kwargs
        ).with_defaults(
            default_template_kwargs,
            default_mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
        )
        if (
            isinstance(request, ChatCompletionRequest)
            and request.epd_encode_image_fragments is not None
        ):
            shard = await self._render_epd_image_shard(request, tok_params)
            if shard is not None:
                shard_conversation, shard_input = shard
                if (
                    request.epd_layout_messages is not None
                    and request._epd_image_anchor
                ):
                    try:
                        request._epd_prompt_layout = (
                            await self._render_epd_prompt_layout(
                                request.epd_layout_messages,
                                chat_params,
                                tok_params,
                                request._epd_image_anchor,
                            )
                        )
                    except ValueError:
                        logger.debug("EPD template layout unavailable", exc_info=True)
                return shard_conversation, [shard_input]

        reuse_ids = _reused_prompt_token_ids(request, renderer, messages)
        if (
            isinstance(request, ChatCompletionRequest)
            and request.epd_media_fragments is not None
        ):
            conversation, engine_input = await self._assemble_epd_chat(
                request, chat_params, tok_params
            )
        elif reuse_ids:
            # Decode-side token reuse: feed the forwarded ids straight to the
            # engine, skipping templating and tokenization. ``messages`` are not
            # tokenized, so conversation is empty. The adjust_request tail below
            # still runs.
            conversation = []
            engine_input = tokens_input(
                reuse_ids, cache_salt=getattr(request, "cache_salt", None)
            )
        else:
            (conversation,), (engine_input,) = await renderer.render_chat_async(
                [messages],
                chat_params,
                tok_params,
                prompt_extras={
                    k: v
                    for k in ("mm_processor_kwargs", "cache_salt")
                    if (v := getattr(request, k, None)) is not None
                },
                skip_mm_cache=skip_mm_cache,
            )

        # tool parsing is done only if a tool_parser has been set and if
        # tool_choice is not "none" (if tool_choice is "none" but a tool_parser
        # is set, we want to prevent parsing a tool_call hallucinated by the LLM
        #
        # Exception: Mistral grammar-capable tokenizers always call
        # adjust_request — even for tool_choice="none" — so that the grammar
        # factory can prevent special-token leakage.
        if parser is not None:
            tokenizer = renderer.get_tokenizer()
            tool_parser = parser.tool_parser_cls
            tool_choice = getattr(request, "tool_choice", "none")
            is_mistral_grammar_eligible = (
                tool_parser is not None
                and is_mistral_tool_parser(tool_parser)
                and is_mistral_tokenizer(tokenizer)
                and tokenizer.supports_grammar
            )
            should_adjust_request = (
                parser.always_adjust_request
                or parser.reasoning_parser_cls is not None
                or tool_choice != "none"
                or is_mistral_grammar_eligible
            )
            if should_adjust_request:
                if not isinstance(request, ChatCompletionRequest | ResponsesRequest):
                    msg = (
                        "Tool usage is only supported "
                        "for Chat Completions API or Responses API requests, "
                        f"but got {type(request).__name__}"
                    )
                    raise NotImplementedError(msg)
                request_parser = parser(
                    tokenizer,
                    request.tools,
                    model_config=self.model_config,
                    chat_template_kwargs=chat_params.chat_template_kwargs,
                )
                prompt_token_ids = extract_prompt_components(
                    self.model_config, engine_input
                ).token_ids
                if prompt_token_ids is not None:
                    request_parser.set_prompt_token_ids(prompt_token_ids)
                request = request_parser.adjust_request(request=request)

        return conversation, [engine_input]
