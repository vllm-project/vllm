# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Find out how the chat template renders an earlier output in a follow-up
prompt and pass it to the engine as `SamplingParams.prior_reasoning`.

A follow-up prompt can resume from a cached state only where it repeats the
earlier conversation verbatim. Many templates drop earlier reasoning at each
new user message but keep it after a tool result: the next question then
resumes from the prompt state at the start of the tool loop, which hybrid
prefix caching keeps fresh only when it knows the template does this, and
when it can tell a tool call from a final answer
(`SamplingParams.tool_call_end_token_ids`).
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from typing import TYPE_CHECKING, Any, cast

from vllm.logger import init_logger
from vllm.renderers.params import ChatParams
from vllm.sampling_params import PriorReasoning, SamplingParams

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.inputs.llm import TextPrompt, TokensPrompt
    from vllm.parser.abstract_parser import Parser
    from vllm.renderers.base import BaseRenderer
    from vllm.renderers.chat_utils import ChatCompletionMessageParam

logger = init_logger(__name__)

_REASONING = "trprobe reasoning text"
_ANSWER = "trprobe answer text"
_RESULT = "trprobe tool result"
_QUESTION = "trprobe second question"
PROBE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "trprobe_lookup",
        "description": "Look up a term.",
        "parameters": {
            "type": "object",
            "properties": {"term": {"type": "string"}},
            "required": ["term"],
        },
    },
}
_CALL = {
    "id": "call_trprobe",
    "type": "function",
    "function": {"name": "trprobe_lookup", "arguments": '{"term": "x"}'},
}

Rendered = str | Sequence[int]


def _remainder(
    prompt: Rendered, followup: Rendered, decode: Callable[[Sequence[int]], str]
) -> str | None:
    """The follow-up's text after the prompt, or `None` if the prompt is not
    a prefix of it."""
    if isinstance(prompt, str) and isinstance(followup, str):
        return followup[len(prompt) :] if followup.startswith(prompt) else None
    if isinstance(prompt, str) or isinstance(followup, str):
        return None
    n = len(prompt)
    if list(followup[:n]) != list(prompt):
        return None
    return decode(followup[n:])


def _in_order(text: str, parts: Sequence[str]) -> bool:
    pos = 0
    for part in parts:
        pos = text.find(part, pos)
        if pos < 0:
            return False
        pos += len(part)
    return True


def _output_fields(
    prompt_text: str, markers: tuple[str, str], parses_reasoning: bool
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """The assistant message a client sends back for the output, as the server
    returned it, and the parts a follow-up must repeat."""
    start, end = markers
    tail = prompt_text.rstrip()
    if tail.endswith(end):
        return {"content": _ANSWER}, (_ANSWER,)
    if parses_reasoning:
        # vLLM reads earlier reasoning from `reasoning` only.
        return {"reasoning": _REASONING, "content": _ANSWER}, (_REASONING, _ANSWER)
    if tail.endswith(start):
        return {"content": f"{start}{_REASONING}{end}{_ANSWER}"}, (_REASONING, _ANSWER)
    return {"content": _ANSWER}, (_ANSWER,)


async def classify_template(
    render: Callable[[list[dict[str, Any]]], Awaitable[Rendered]],
    decode: Callable[[Sequence[int]], str],
    markers: tuple[str, str] = ("<think>", "</think>"),
    parses_reasoning: bool = True,
) -> PriorReasoning | None:
    """Render a short conversation and its follow-ups to find out whether the
    template repeats an assistant output verbatim after a user message, only
    after a tool result, or never. `None` if rendering fails."""
    base = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "trprobe first question"},
    ]
    reusable = {"tool": False, "user": False}
    try:
        prompt = await render(base)
        prompt_text = prompt if isinstance(prompt, str) else decode(prompt[-32:])
        fields, parts = _output_fields(prompt_text, markers, parses_reasoning)
        for nxt, marker in (("tool", _RESULT), ("user", _QUESTION)):
            assistant: dict[str, Any] = {"role": "assistant", **fields}
            if nxt == "tool":
                assistant["tool_calls"] = [_CALL]
                message = {
                    "role": "tool",
                    "tool_call_id": _CALL["id"],
                    "content": marker,
                }
            else:
                message = {"role": "user", "content": marker}
            followup = await render([*base, assistant, message])
            rest = _remainder(prompt, followup, decode)
            reusable[nxt] = rest is not None and _in_order(rest, (*parts, marker))
    except Exception as e:
        logger.debug("Chat template check failed: %s", e)
        return None
    if reusable["user"]:
        return "kept"
    if reusable["tool"]:
        return "dropped_at_user"
    return "always_dropped"


class TemplateReasoning:
    """Sets `prior_reasoning` on chat requests from a cached check of the chat
    template, unless the client set it."""

    _MAX_TEMPLATES = 32

    def __init__(self, renderer: "BaseRenderer") -> None:
        self._renderer = renderer
        self._checks: dict[str, asyncio.Task[PriorReasoning | None]] = {}
        self._end_token_ids: list[int] | None = None
        self._end_token_resolved = False

    async def _render(
        self, chat_params: ChatParams, messages: list[dict[str, Any]]
    ) -> Rendered:
        _, rendered = await self._renderer.render_messages_async(
            cast("list[ChatCompletionMessageParam]", messages), chat_params
        )
        token_ids = cast("TokensPrompt", rendered).get("prompt_token_ids")
        return (
            token_ids
            if token_ids is not None
            else cast("TextPrompt", rendered)["prompt"]
        )

    def _end_tokens(self, parser: "Parser | None") -> list[int] | None:
        """The token id that closes a tool call, if the tool parser has an end
        marker that is a single token. Resolved once (the parser is per
        server)."""
        if not self._end_token_resolved and parser is not None:
            token = parser.tool_call_end_token
            token_id = (
                self._renderer.get_tokenizer().get_vocab().get(token) if token else None
            )
            self._end_token_ids = [token_id] if token_id is not None else None
            self._end_token_resolved = True
        return self._end_token_ids

    def tool_call_end_token_ids(
        self, request: "ChatCompletionRequest", parser: "Parser | None"
    ) -> list[int] | None:
        """`[]` if the request cannot call tools; `None` if a call would carry
        no end token (forced calls are plain JSON) or the parser has none."""
        if not request.tools or request.tool_choice == "none":
            return []
        if request.tool_choice not in (None, "auto"):
            return None
        return self._end_tokens(parser)

    def _decode(self, token_ids: Sequence[int]) -> str:
        return self._renderer.get_tokenizer().decode(list(token_ids))

    def _check(
        self, request: "ChatCompletionRequest", parser: "Parser | None"
    ) -> "asyncio.Task[PriorReasoning | None]":
        # Server defaults are fixed, so the request fields that pick the
        # render identify the check.
        key = json.dumps(
            [
                request.chat_template,
                request.chat_template_kwargs,
                request.reasoning_effort,
            ],
            sort_keys=True,
            default=str,
        )
        if (task := self._checks.get(key)) is not None:
            return task
        chat_params = self._renderer.resolve_chat_params(
            request.build_chat_params(), template_kwargs={"tools": [PROBE_TOOL]}
        )
        reasoning_parser = getattr(parser, "reasoning_parser", None)
        source = reasoning_parser or parser
        start = getattr(source, "reasoning_start_str", None)
        end = getattr(source, "reasoning_end_str", None)
        markers = (start, end) if start and end else ("<think>", "</think>")
        if len(self._checks) >= self._MAX_TEMPLATES:
            self._checks.pop(next(iter(self._checks)))
        task = asyncio.ensure_future(
            classify_template(
                lambda messages: self._render(chat_params, messages),
                self._decode,
                markers,
                parses_reasoning=reasoning_parser is not None or bool(start),
            )
        )
        self._checks[key] = task
        return task

    async def apply(
        self,
        request: "ChatCompletionRequest",
        sampling_params: SamplingParams,
        parser: "Parser | None",
    ) -> None:
        if not request.add_generation_prompt or request.continue_final_message:
            return
        if request.prior_reasoning is None:
            # Shielded: the check is shared, so one cancelled request must not
            # end it.
            sampling_params.prior_reasoning = await asyncio.shield(
                self._check(request, parser)
            )
        if (
            sampling_params.prior_reasoning == "dropped_at_user"
            and request.tool_call_end_token_ids is None
        ):
            sampling_params.tool_call_end_token_ids = self.tool_call_end_token_ids(
                request, parser
            )
