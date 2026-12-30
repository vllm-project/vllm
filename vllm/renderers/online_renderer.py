# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Protocol, TypeAlias, cast

from openai.types.responses import ResponseFunctionToolCall, ResponseOutputItem
from openai.types.responses.tool import Mcp, Tool
from openai_harmony import Message as OpenAIMessage
from openai_harmony import ToolNamespaceConfig

from vllm.config import ModelConfig
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
    ChatCompletionToolsParam,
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
from vllm.entrypoints.serve.utils.request_logger import RequestLogger
from vllm.exceptions import VLLMValidationError
from vllm.inputs import (
    EngineInput,
    PromptType,
    SingletonPrompt,
    TokensPrompt,
    tokens_input,
)
from vllm.logger import init_logger
from vllm.parser import Parser, ParserManager
from vllm.renderers import BaseRenderer, ChatParams, RawChatParams, TokenizeParams
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    has_non_text_content,
)
from vllm.renderers.hf import HfRenderer
from vllm.renderers.inputs.preprocess import (
    extract_prompt_components,
    parse_model_prompt,
    prompt_to_seq,
)
from vllm.renderers.message_truncation import fit_messages
from vllm.renderers.metrics import observe_request_render_duration
from vllm.renderers.types import ChatTemplateConfig
from vllm.utils.mistral import is_mistral_tool_parser
from vllm.utils.mistral import mt as _mt

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.entrypoints.mcp.tool_server import ToolServer


class _SupportsChatParams(Protocol):
    def build_chat_params(
        self, *, tools: list[dict[str, Any]] | None = None
    ) -> RawChatParams: ...


class _ChatRequest(_SupportsChatParams, Protocol):
    def build_tok_params(self, model_config: ModelConfig) -> TokenizeParams: ...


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


_OFFLOAD_ONLY_CONNECTORS = frozenset(
    {
        "HiSparseConnector",
        "LMCacheMPConnector",
        "OffloadingConnector",
        "SimpleCPUOffloadConnector",
    }
)


def _has_prompt_token_id_reuse_connector(renderer: BaseRenderer) -> bool:
    config = renderer.config.kv_transfer_config
    if config is None or config.kv_connector is None:
        return False
    if config.kv_connector == "MultiConnector":
        return any(
            (name := child.get("kv_connector")) is not None
            and name not in _OFFLOAD_ONLY_CONNECTORS
            for child in config.kv_connector_extra_config.get("connectors", [])
        )
    return config.kv_connector not in _OFFLOAD_ONLY_CONNECTORS


def _truncates_by_turns(request: Any) -> bool:
    return (
        getattr(request, "truncation_mode", None) == "keep_instructions"
        and request.truncate_prompt_tokens is not None
    )


def _reused_prompt_token_ids(
    request: Any,
    renderer: BaseRenderer,
    messages: list[Any] | None = None,
    *,
    enable_prompt_token_ids: bool = False,
) -> list[int] | None:
    """Pop prompt token ids forwarded for decode-side reuse, if any.

    Disaggregated serving carries the prefill stage's ids in
    `kv_transfer_params` so the decode stage can skip re-tokenizing. Removing
    the key keeps the id list out of the engine's sampling metadata.

    Returns None when token ids alone are not enough. For example, the
    user may want the rendered prompt back, or may have sent media for
    the model to see. In those cases, conversation is re-rendered instead.
    Also returns None when the server has no KV transfer connector and
    direct token-id reuse was not explicitly enabled. Otherwise raises
    VLLMValidationError if the ids are malformed or out of vocabulary.
    """
    kv = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv, dict):
        return None
    ids = kv.pop("prompt_token_ids", None)
    # Forwarded features only have meaning together with the ids. Consume both
    # so a request never retains half of the pre-rendered payload.
    kv.pop("prompt_features", None)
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
    # Without a connector, accepting forwarded ids would skip chat templating,
    # truncate_prompt_tokens, and tokenization on any client-supplied text.
    # Render messages by default so aggregated routers keep working; an explicit
    # server opt-in preserves direct reuse for trusted pre-rendered requests.
    if (
        not _has_prompt_token_id_reuse_connector(renderer)
        and not enable_prompt_token_ids
    ):
        logger.warning_once(
            "Ignoring kv_transfer_params['prompt_token_ids']: "
            "the server has no KV transfer connector configured for prompt id "
            "reuse and --enable-prompt-token-ids is not set, so messages are rendered "
            "instead. Set --enable-prompt-token-ids to keep reusing ids "
            "forwarded by a trusted caller."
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
        enable_prompt_token_ids: bool = False,
        enable_auto_tools: bool = False,
        exclude_tools_when_tool_choice_none: bool = False,
        tool_parser: str | None = None,
        reasoning_parser: str | None = None,
        tool_strict_level: str | None = None,
        log_error_stack: bool = False,
    ) -> None:
        self.model_config = model_config
        self.renderer = renderer
        self.request_logger = request_logger

        self.enable_auto_tools = enable_auto_tools
        self.exclude_tools_when_tool_choice_none = exclude_tools_when_tool_choice_none
        self.use_harmony = model_config.hf_config.model_type == "gpt_oss"
        self.include_reasoning_tokens_details = bool(reasoning_parser)
        self.parser: type[Parser] | None = ParserManager.get_parser(
            tool_parser_name=tool_parser,
            reasoning_parser_name=reasoning_parser,
            enable_auto_tools=enable_auto_tools,
            tool_strict_level=tool_strict_level,
            model_name=model_config.model,
            is_harmony=self.use_harmony,
            tokenizer=renderer.tokenizer,
        )

        self.enable_prompt_token_ids = enable_prompt_token_ids
        self.log_error_stack = log_error_stack
        self.supports_browsing = False
        self.supports_code_interpreter = False

    @property
    def chat_template_config(self) -> ChatTemplateConfig:
        return self.renderer.chat_template_config

    def warmup(self) -> None:
        self.renderer.warmup()

    def effective_chat_params(
        self,
        request: _SupportsChatParams,
        tool_dicts: list[dict[str, Any]] | None = None,
    ) -> ChatParams:
        params = request.build_chat_params(tools=tool_dicts)
        # Parsers receive request tools separately. Role selection still needs
        # to distinguish [] (override server defaults) from None (inherit them).
        if tool_dicts is None and isinstance(request, ChatCompletionRequest):
            tools = self._chat_tools(request)
            if tools is not None:
                params = replace(params, request_has_tools=bool(tools))
        return self.renderer.resolve_chat_params(params)

    def _chat_tools(
        self, request: ChatCompletionRequest
    ) -> list[ChatCompletionToolsParam] | None:
        if request.tool_choice == "none" and self.exclude_tools_when_tool_choice_none:
            return None
        return request.tools

    def get_chat_response_role(
        self,
        request: ChatCompletionRequest | None,
        response_role: str,
        chat_params: ChatParams | None = None,
    ) -> str:
        """Use the last message's role when continuing an existing message."""
        if request is None or not request.messages:
            return response_role

        # Harmony bypasses the chat template and always starts a new assistant turn.
        if self.use_harmony:
            return response_role

        if chat_params is None:
            chat_params = self.effective_chat_params(request)
        if self.renderer.continues_chat_message(request.messages, chat_params):
            return request.messages[-1]["role"]
        return response_role

    def parser_kwargs(self, chat_params: ChatParams | None) -> dict[str, Any]:
        """Harmony renders messages without applying a chat template."""
        if self.use_harmony or chat_params is None:
            return {}
        return chat_params.chat_template_kwargs

    def prepare_parser(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> tuple[Parser | None, ChatParams | None]:
        """Return the parser and the resolved chat parameters used to build it."""
        if self.parser is None:
            return None, None
        chat_params = self.effective_chat_params(request)
        return self.make_parser(request, self.parser_kwargs(chat_params)), chat_params

    def make_parser(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        chat_template_kwargs: dict[str, Any],
    ) -> Parser:
        """Create a fresh parser with the caller's resolved template arguments."""
        assert self.parser is not None
        return self.parser(
            self.renderer.get_tokenizer(),
            request.tools,
            chat_template_kwargs=chat_template_kwargs,
            model_config=self.model_config,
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
        is_mistral = self.renderer.is_mistral_tokenizer

        tool_parser = self.parser.tool_parser_cls if self.parser is not None else None

        if is_mistral:
            # because of issues with pydantic we need to potentially
            # re-serialize the tool_calls field of the request
            _mt.maybe_serialize_tool_calls(request)  # type: ignore[arg-type]
            _mt.truncate_tool_call_ids(request)  # type: ignore[arg-type]
            _mt.validate_request_params(request)

        # Check if tool parsing is unavailable (common condition)
        tool_parsing_unavailable = (
            tool_parser is None and not is_mistral and not self.use_harmony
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

        tools = self._chat_tools(request)
        if not self.use_harmony:
            # Common case.
            error_check_ret = self.validate_chat_template(
                request_chat_template=request.chat_template,
                chat_template_kwargs=request.chat_template_kwargs,
            )
            if error_check_ret is not None:
                return error_check_ret

            tool_dicts = (
                [tool.model_dump() for tool in tools] if tools is not None else None
            )
            conversation, engine_inputs = await self.preprocess_chat(
                request,
                request.messages,
                tool_dicts=tool_dicts,
                skip_mm_cache=skip_mm_cache,
                tok_params=tok_params,
            )
        elif _truncates_by_turns(request):
            return self.create_error_response(
                "`truncation_mode='keep_instructions'` is not supported for Harmony "
                "models."
            )
        else:
            # For GPT-OSS.
            self.adjust_harmony_request(request)
            conversation, engine_inputs = self._make_request_with_harmony(
                request,
                should_include_tools=tools is not None,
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
        chat_params = self._validate_and_resolve_chat_params(request, tool_dicts)
        messages = construct_input_messages(
            request_instructions=request.instructions,
            request_input=request.input,
            tool_reference_names=self._tool_reference_names(chat_params, request.input),
            prev_msg=list(previous_messages) if previous_messages is not None else None,
            prev_response_output=(
                list(previous_response_outputs)
                if previous_response_outputs is not None
                else None
            ),
        )
        _, engine_inputs = await self._preprocess_chat(
            request, messages, chat_params, skip_mm_cache=skip_mm_cache
        )
        return self._responses_render_result(messages, engine_inputs)

    def _tool_reference_names(
        self, params: ChatParams, request_input: str | list[Any]
    ) -> frozenset[str] | None:
        """Only reference functions the template can expand from its tools."""
        tools = params.chat_template_kwargs.get("tools")
        if not isinstance(tools, list) or not tools:
            return None
        renderer = self.renderer
        if (
            not isinstance(renderer, HfRenderer)
            or not has_tool_search_output(request_input)
            or not renderer.supports_tool_reference(params)
        ):
            return None
        names = set()
        for tool in tools:
            match tool:
                case {"function": {"name": str(name)}}:
                    names.add(name)
        return frozenset(names)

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
            reasoning_effort = self.chat_template_config.resolve_reasoning_effort(
                request.reasoning.effort if request.reasoning else None
            )
            messages.extend(
                build_harmony_preamble(
                    instructions=instructions,
                    tools=request.tools if with_custom_tools else None,
                    reasoning_effort=reasoning_effort,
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
        """Apply Harmony adjustments before rendering and building sampling params."""
        if self.parser is not None:
            self.make_parser(request, {}).adjust_request(request=request)

    def _make_request_with_harmony(
        self,
        request: ChatCompletionRequest,
        should_include_tools: bool = True,
        tok_params: TokenizeParams | None = None,
    ):
        """Build Harmony (GPT-OSS) messages and engine prompt from a chat request."""
        reuse_ids = _reused_prompt_token_ids(
            request,
            self.renderer,
            enable_prompt_token_ids=self.enable_prompt_token_ids,
        )
        if reuse_ids:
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
        reasoning_effort = self.chat_template_config.resolve_reasoning_effort(
            request.reasoning_effort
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
    ) -> ErrorResponse | None:
        try:
            self.renderer.validate_chat_template(
                request_chat_template, chat_template_kwargs
            )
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
        renderer.validate_request_mm_kwargs(
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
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

    def _validate_and_resolve_chat_params(
        self, request: _ChatRequest, tool_dicts: list[dict[str, Any]] | None
    ) -> ChatParams:
        self.renderer.validate_request_chat_template_kwargs(
            getattr(request, "chat_template_kwargs", None)
        )
        self.renderer.validate_request_mm_kwargs(
            mm_processor_kwargs=getattr(request, "mm_processor_kwargs", None),
            media_io_kwargs=getattr(request, "media_io_kwargs", None),
        )
        return self.effective_chat_params(request, tool_dicts)

    async def preprocess_chat(
        self,
        request: _ChatRequest,
        messages: list[Any],
        tool_dicts: list[dict[str, Any]] | None = None,
        *,
        skip_mm_cache: bool = False,
        tok_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], list[EngineInput]]:
        chat_params = self._validate_and_resolve_chat_params(request, tool_dicts)
        return await self._preprocess_chat(
            request,
            messages,
            chat_params,
            skip_mm_cache=skip_mm_cache,
            tok_params=tok_params,
        )

    async def _render_chat_by_turns(
        self,
        conversations: list[list[Any]],
        chat_params: ChatParams,
        tok_params: TokenizeParams,
        *,
        prompt_extras: dict[str, Any] | None,
        skip_mm_cache: bool,
    ) -> tuple[list[list[ConversationMessage]], list[EngineInput]]:
        """`render_chat_async` for one conversation, dropping turns to fit."""
        (messages,) = conversations
        max_tokens = tok_params.truncate_prompt_tokens
        if max_tokens is None or max_tokens < 0:
            max_tokens = tok_params.max_truncation_tokens
        assert max_tokens is not None
        full_params = replace(
            tok_params,
            max_total_tokens=None,
            max_output_tokens=None,
            truncate_prompt_tokens=None,
            truncation_side=None,
        )
        text_params = TokenizeParams(max_total_tokens=None, add_special_tokens=False)
        has_media = has_non_text_content(messages)
        fitted, tokens_before, tokens_after = None, 0, 0

        async def count_tokens(messages: list[Any]) -> int:
            nonlocal fitted, tokens_before, tokens_after
            # Media added to the sender cache must reach the engine, so the
            # cache is only read until the messages to send are known.
            rendered = await self.renderer.render_chat_async(
                [messages],
                chat_params,
                full_params,
                prompt_extras=prompt_extras,
                skip_mm_cache=skip_mm_cache,
                count_only=has_media and not skip_mm_cache,
            )
            prompt = extract_prompt_components(self.model_config, rendered[1][0])
            num_tokens = len(prompt.token_ids or ())
            tokens_before = tokens_before or num_tokens
            if num_tokens <= max_tokens:
                fitted, tokens_after = rendered, num_tokens
            return num_tokens

        async def cut_head(text: str, num_tokens: int) -> tuple[str, int]:
            prompt = await self.renderer.tokenize_prompt_async(
                {"prompt": text}, text_params
            )
            token_ids = cast(TokensPrompt, prompt)["prompt_token_ids"]
            rest = await self.renderer.tokenize_prompt_async(
                TokensPrompt(prompt_token_ids=token_ids[num_tokens:]),
                replace(text_params, needs_detokenization=True),
            )
            # Drop what is left of a character split by the cut.
            text = cast(TokensPrompt, rest).get("prompt", "").lstrip("\ufffd")
            return text, min(num_tokens, len(token_ids))

        kept = await fit_messages(messages, max_tokens, count_tokens, cut_head)
        if kept is not messages:
            logger.info(
                "Shortened a chat from %d to %d tokens (dropped %d of %d messages)",
                tokens_before,
                tokens_after,
                len(messages) - len(kept),
                len(messages),
            )
        if has_media and not skip_mm_cache:
            return await self.renderer.render_chat_async(
                [kept], chat_params, full_params, prompt_extras=prompt_extras
            )
        assert fitted is not None
        return fitted

    async def _preprocess_chat(
        self,
        request: _ChatRequest,
        messages: list[Any],
        chat_params: ChatParams,
        *,
        skip_mm_cache: bool,
        tok_params: TokenizeParams | None = None,
    ) -> tuple[list[ConversationMessage], list[EngineInput]]:
        """Render messages and apply parser adjustments to generation requests."""
        renderer = self.renderer
        if tok_params is None:
            tok_params = request.build_tok_params(self.model_config)

        reuse_ids = _reused_prompt_token_ids(
            request,
            renderer,
            messages,
            enable_prompt_token_ids=self.enable_prompt_token_ids,
        )
        cache_salt = getattr(request, "cache_salt", None)
        if reuse_ids:
            # Decode-side token reuse: feed the forwarded ids straight to the
            # engine, skipping templating and tokenization. ``messages`` are not
            # tokenized, so conversation is empty. The adjust_request tail below
            # still runs.
            conversation: list[ConversationMessage] = []
            engine_input = tokens_input(reuse_ids, cache_salt=cache_salt)
        else:
            render = (
                self._render_chat_by_turns
                if _truncates_by_turns(request)
                else renderer.render_chat_async
            )
            (conversation,), (engine_input,) = await render(
                [messages],
                chat_params,
                tok_params,
                prompt_extras=(
                    {"cache_salt": cache_salt} if cache_salt is not None else None
                ),
                skip_mm_cache=skip_mm_cache,
            )

        parser = self.parser
        if parser is not None and isinstance(
            request, ChatCompletionRequest | ResponsesRequest
        ):
            # Mistral's grammar prevents special-token leakage even with no tools.
            tool_parser = parser.tool_parser_cls
            is_mistral_grammar_eligible = (
                tool_parser is not None
                and is_mistral_tool_parser(tool_parser)
                and renderer.is_mistral_tokenizer
                and cast(
                    "_mt.MistralTokenizer", renderer.get_tokenizer()
                ).supports_grammar
            )
            if (
                parser.always_adjust_request
                or parser.reasoning_parser_cls is not None
                or request.tool_choice != "none"
                or is_mistral_grammar_eligible
            ):
                request_parser = self.make_parser(
                    request, chat_params.chat_template_kwargs
                )
                prompt_token_ids = extract_prompt_components(
                    self.model_config, engine_input
                ).token_ids
                if prompt_token_ids is not None:
                    request_parser.set_prompt_token_ids(prompt_token_ids)
                request_parser.adjust_request(request=request)

        return conversation, [engine_input]
