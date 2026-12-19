# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM reasoning parser for Apertus models.

Apertus wraps its inner reasoning ("Deliberation") in `<|inner_prefix|>` and
`<|inner_suffix|>` (ids 32/33 in the Apertus 1.5 tokenizer, whose normalizer
also rewrites the text `<think>`/`</think>` to those ids). `<think>` and
`</think>` never delimit reasoning, not even in a tokenizer that has them as
tokens of their own (Apertus 1, at ids 32/33).

Tool calls inside thinking (swiss-ai/apertus-program#1134). Apertus 1.5 calls
tools inside its thinking: a reply that calls a tool ends with
`<|tools_prefix|>[...]<|tools_suffix|>` and has no reasoning-end token. The
text before `<|tools_prefix|>` is reasoning and the call is content, so the
tool parser sees it (problem 4 of the issue). In streaming, `<|tools_prefix|>`
ends the reasoning phase like the end token does.

Forced tool calls. With `tool_choice` "required" or a named tool, vLLM
constrains the output to JSON once reasoning has ended and reads the content
back as JSON, without the tool parser. The model writes `<|tools_prefix|>`
first (that is what ends reasoning here), so for these requests
`extract_reasoning` returns the JSON alone, without
`<|tools_prefix|>`/`<|tools_suffix|>`. Otherwise "required" returns no call
and a named call gets the marker in its arguments. Non-streaming only: the
streaming methods do not get the request, and `adjust_request` runs on another
parser instance (the renderer's), so a streamed named call still carries the
marker in its arguments.

Independent of the chat template. A template may leave the thinking section open
at the end of the prompt (`enable_thinking` in the patched 1.5 template) or not
(the released template). The parser never guesses this from the request; it uses
the prompt token ids, which vLLM hands to reasoning parsers through
`set_prompt_token_ids` (both modes, recent vLLM) and
`adjust_initial_state_from_prompt` (streaming). Where vLLM provides neither,
output without reasoning tokens is content: a thought may then show up as
content, but an answer or a call is never hidden in `reasoning`. So the parser
and the template can be rolled out in either order.

Both serving modes are covered:
  * non-streaming -> `extract_reasoning`
  * streaming     -> `extract_reasoning_streaming` (token-id based, so it is
    unaffected by `skip_special_tokens`)

The non-streaming string split needs the delimiters to survive detokenization;
the tokenizer builder registers them as *non-special* so they do under the
default `skip_special_tokens=true` (apertus-omni-tokenizer #5, fixed via
`mark_tokens_non_special`).

Based on the parser by Imanol Schlag in swiss-ai/apertus-tool-use-thinking-demo.
"""

from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.reasoning.basic_parsers import BaseThinkingReasoningParser

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest

INNER_PREFIX, INNER_SUFFIX = "<|inner_prefix|>", "<|inner_suffix|>"
TOOLS_PREFIX = "<|tools_prefix|>"
TOOLS_SUFFIX = "<|tools_suffix|>"
# A turn boundary after the last reasoning start means the prompt is not inside
# a thinking section (e.g. "<|assistant_start|>" with thinking off).
TURN_MARKERS = (
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|user_end|>",
    "<|system_end|>",
    "<|developer_end|>",
)


def _get(message, key):
    return (
        message.get(key) if isinstance(message, dict) else getattr(message, key, None)
    )


def _forced_tool_call(request) -> bool:
    """`tool_choice` is "required" or names a tool. vLLM then constrains the
    output to JSON and reads the content back as JSON, not through the tool
    parser, so the content must be the JSON alone."""
    choice = _get(request, "tool_choice")
    return choice is not None and choice not in ("auto", "none")


def _call_json(content: str | None) -> str | None:
    """The JSON of a forced call: everything from `<|tools_prefix|>` on,
    without the call markers. Text before the marker is dropped -- vLLM
    discards the content of a forced call anyway, but the arguments must be
    the JSON alone. Marker-free content passes through unchanged."""
    before, marker, after = (content or "").partition(TOOLS_PREFIX)
    text = (after if marker else before).strip()
    if text.endswith(TOOLS_SUFFIX):
        text = text[: -len(TOOLS_SUFFIX)].strip()
    return text or None


def _after_tool(request) -> bool:
    messages = getattr(request, "messages", None) or []
    return bool(messages) and _get(messages[-1], "role") == "tool"


class ApertusReasoningParser(BaseThinkingReasoningParser):
    """Reasoning parser for the Apertus deliberation block, delimited by
    `<|inner_prefix|>`/`<|inner_suffix|>` (chat-template-agnostic, see the
    module docstring)."""

    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(tokenizer, *args, **kwargs)
        self.tools_prefix_id = self.vocab.get(TOOLS_PREFIX)
        self.turn_ids = {self.vocab[t] for t in TURN_MARKERS if t in self.vocab}
        # True only when the prompt token ids show an open thinking section.
        self.open_from_prompt = False
        # Effective chat_template_kwargs (request + server defaults); None = unknown.
        chat_kwargs = kwargs.get("chat_template_kwargs")
        self.thinking_off = chat_kwargs is not None and not chat_kwargs.get(
            "enable_thinking"
        )

    @property
    def start_token(self) -> str:
        """Token that starts reasoning."""
        return INNER_PREFIX

    @property
    def end_token(self) -> str:
        """Token that ends reasoning."""
        return INNER_SUFFIX

    # ---- prompt state (from token ids, never from the request) ----

    def _last_marker(self, input_ids) -> str:
        """'open' (reasoning start), 'closed' (reasoning end) or 'turn' (a turn
        boundary, or no marker at all) -- whichever comes last."""
        for token_id in reversed(input_ids):
            if token_id == self.end_token_id:
                return "closed"
            if token_id == self.start_token_id:
                return "open"
            if token_id in self.turn_ids:
                return "turn"
        return "turn"

    def is_reasoning_end(self, input_ids) -> bool:
        """Reasoning has ended only after a reasoning end token. After a turn
        boundary the reply may still open a thinking section of its own, so the
        stream starts undecided: text is content until a reasoning start appears
        (see `extract_reasoning_streaming`), and `<|tools_prefix|>` hands
        the rest to the tool parser. Exception: when the request has thinking
        off, a turn boundary counts as ended, so structured output
        (`tool_choice` required/named, `response_format`) applies from the
        first token."""
        marker = self._last_marker(input_ids)
        return marker == "closed" or (self.thinking_off and marker == "turn")

    def set_prompt_token_ids(self, prompt_token_ids) -> None:
        # Recent vLLM calls this in both modes before parsing.
        self.open_from_prompt = self._last_marker(prompt_token_ids) == "open"

    def adjust_initial_state_from_prompt(self, prompt_token_ids) -> None:
        # Streaming; called when is_reasoning_end(prompt) is False, which also
        # covers a prompt that ends at a turn boundary.
        self.open_from_prompt = self._last_marker(prompt_token_ids) == "open"

    # ---- non-streaming ----

    def extract_reasoning(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        reasoning, content = self._split(model_output, request)
        if _forced_tool_call(request):
            # The model writes <|tools_prefix|> before the constrained JSON
            # (the constraint starts where reasoning ends); vLLM needs the JSON.
            content = _call_json(content)
        return reasoning, content

    def _split(
        self, model_output: str, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> tuple[str | None, str | None]:
        start, end = self.start_token, self.end_token
        opened_here = start in model_output
        if not opened_here and self.open_from_prompt:
            model_output = start + model_output
        # No deliberation block at all (direct tool call or plain answer) -> all
        # content, so the tool parser sees any call and answers are not swallowed.
        if start not in model_output and end not in model_output:
            return None, model_output
        # A reasoning end without a start: the template opened the section and
        # vLLM did not pass the prompt (older vLLM); text before it is reasoning.
        text = (
            model_output.partition(start)[2] if start in model_output else model_output
        )
        if end in text:
            reasoning, _, content = text.partition(end)
            return reasoning or None, content or None
        index = text.find(TOOLS_PREFIX)
        if index >= 0:
            return text[:index] or None, text[index:]
        # After a tool result the model often answers without closing a section
        # the prompt left open; that text is the answer.
        if _after_tool(request) and not opened_here:
            return None, text or None
        return text or None, None

    # ---- streaming ----

    def is_reasoning_end_streaming(self, input_ids, delta_ids) -> bool:
        return self.end_token_id in delta_ids or (
            self.tools_prefix_id is not None and self.tools_prefix_id in delta_ids
        )

    def extract_content_ids(self, input_ids):
        if self.end_token_id in input_ids:
            return input_ids[input_ids.index(self.end_token_id) + 1 :]
        if self.tools_prefix_id is not None and self.tools_prefix_id in input_ids:
            return input_ids[input_ids.index(self.tools_prefix_id) :]
        return []

    def extract_reasoning_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
    ):
        if len(delta_token_ids) == 1 and delta_token_ids[0] in (
            self.start_token_id,
            self.end_token_id,
        ):
            return None
        in_thinking = (
            self.open_from_prompt
            or self.start_token_id in previous_token_ids
            or self.start_token_id in delta_token_ids
        ) and self.end_token_id not in previous_token_ids
        if (
            in_thinking
            and self.end_token_id not in delta_token_ids
            and TOOLS_PREFIX in delta_text
        ):
            head, _, tail = delta_text.partition(TOOLS_PREFIX)
            head = head.replace(self.start_token, "")
            return DeltaMessage(reasoning=head or None, content=TOOLS_PREFIX + tail)
        if (
            self.open_from_prompt
            and self.start_token_id not in previous_token_ids
            and self.start_token_id not in delta_token_ids
        ):
            if self.end_token_id in delta_token_ids:
                head, _, tail = delta_text.partition(self.end_token)
                return DeltaMessage(reasoning=head or None, content=tail or None)
            if self.end_token_id in previous_token_ids:
                return DeltaMessage(content=delta_text)
            return DeltaMessage(reasoning=delta_text)
        return super().extract_reasoning_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
        )

    def get_streaming_fallback_content(self, previous_text, request):
        """The stream ended inside the reasoning phase: after a tool result, text
        with no reasoning start and no call is the model's answer. vLLM appends
        the returned text to the content, so return it only when it was streamed
        as reasoning (the prompt left thinking open); on a fresh turn it already
        went out as content and would be sent twice."""
        if (
            not self.open_from_prompt
            or not _after_tool(request)
            or self.start_token in previous_text
            or TOOLS_PREFIX in previous_text
        ):
            return None
        return previous_text.replace(self.end_token, "").strip() or None
