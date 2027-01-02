# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility entry point for the Muse Glimmer tool parser."""

import json
import re

from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    ConstStringFormat,
    Format,
    OptionalFormat,
    OrFormat,
    SequenceFormat,
    StarFormat,
    TagFormat,
    TokenFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers.muse_tool_parser import MuseToolParser

_MARKERS = ["<|start|>", "<|eom|>", "<|eot|>", "<|message|>"]


def _call(name: str, parameters: dict, message: TokenFormat) -> Format:
    # The extractor decodes ATEM values, not a JSON arguments object.
    if any(
        key in parameters
        for key in ("$ref", "allOf", "anyOf", "oneOf", "patternProperties")
    ):
        raise ValueError("Glimmer forced tools need explicit top-level properties")
    fields = parameters.get("properties", {})
    required = set(parameters.get("required", []))
    if not required.issubset(fields):
        raise ValueError("Glimmer requires explicit properties for required arguments")
    elements: list[Format] = [
        ConstStringFormat(value=f" to={name}"),
        message,
        ConstStringFormat(
            value=f'<atem:function_calls>\n<atem:invoke name="{name}">\n'
        ),
    ]
    for key in fields:
        if not re.fullmatch(r"[\w.-]+", key):
            raise ValueError("Unsupported Glimmer argument name")
        param: Format = TagFormat(
            begin=f'<atem:parameter name="{key}">',
            content=AnyTextFormat(
                excludes=[*_MARKERS, "<atem:", "</atem:invoke", "</atem:function_calls"]
            ),
            end="</atem:parameter>",
        )
        param = SequenceFormat(elements=[param, ConstStringFormat(value="\n")])
        elements.append(param if key in required else OptionalFormat(content=param))
    elements.append(ConstStringFormat(value="</atem:invoke>\n</atem:function_calls>"))
    return SequenceFormat(elements=elements)


class MuseGlimmerToolParser(MuseToolParser):
    _preserve_string_parameters = False
    _reasoning_recipients = ("self",)
    _content_recipients = (None, "user", "commentary")
    _non_tool_recipients = ("self", "user", "commentary")

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if not isinstance(request, ChatCompletionRequest):
            return request
        choice = request.tool_choice
        named = isinstance(choice, ChatCompletionNamedToolChoiceParam)
        if choice != "required" and not named:
            return request
        if request.extract_structured_outputs() is not None:
            raise ValueError(
                "Cannot combine forced Glimmer calls with structured output"
            )
        if request.continue_final_message or not request.add_generation_prompt:
            raise ValueError("Glimmer forced calls need a fresh assistant turn")

        message = TokenFormat(token=self.vocab["<|message|>"])
        calls: list[Format] = []
        for tool in request.tools or []:
            fn = tool.function
            if (
                isinstance(choice, ChatCompletionNamedToolChoiceParam)
                and fn.name != choice.function.name
            ):
                continue
            if fn.name in self._non_tool_recipients or not re.fullmatch(
                r"[\w.-]+", fn.name, re.ASCII
            ):
                raise ValueError("Invalid Glimmer tool recipient")
            calls.append(_call(fn.name, fn.parameters or {}, message))
        if not calls:
            raise ValueError("No matching Glimmer tool")
        output = calls[0] if len(calls) == 1 else OrFormat(elements=calls)
        self._frame(request, message, output)
        return request

    def _frame(
        self, request: ChatCompletionRequest, message: TokenFormat, output: Format
    ) -> None:
        # The template has already emitted <|start|>assistant. Constrain
        # from token zero so a to=user answer cannot bypass a forced call.
        thinking = SequenceFormat(
            elements=[
                ConstStringFormat(value=" to=self"),
                TagFormat(
                    begin=message,
                    content=AnyTextFormat(excludes=_MARKERS),
                    end=TokenFormat(token=self.vocab["<|eom|>"]),
                ),
                TokenFormat(token=self.vocab["<|start|>"]),
                ConstStringFormat(value="assistant"),
            ]
        )
        tag = StructuralTag(
            format=SequenceFormat(elements=[StarFormat(content=thinking), output])
        )
        request.structured_outputs = StructuredOutputsParams(
            structural_tag=json.dumps(tag.model_dump())
        )
        request._grammar_from_parser = True
