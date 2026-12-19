# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from xgrammar import StructuralTag
from xgrammar.structural_tag import (
    AnyTextFormat,
    Format,
    OrFormat,
    SequenceFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TriggeredTagsFormat,
)

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.engine.registered_adapters import Glm47MoeParserToolAdapter
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel


class Glm47MoeModelToolParser(Glm47MoeParserToolAdapter):  # type: ignore[valid-type, misc]
    supports_required_and_named = False
    structural_tag_model = "glm_4_7"
    # Constrain auto tool calls with the shallow tag by default.
    default_tool_strict_level = ToolStrictLevel.FUNCTION


class HydraToolParser(Glm47MoeModelToolParser):
    """Hydra-1-Flash uses GLM XML but always prefills <think>."""

    structural_tag_model = "hydra_1_flash"
    prefills_reasoning = True

    def get_structural_tag(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
        *,
        reasoning: bool = False,
        strict_level: ToolStrictLevel = ToolStrictLevel.AUTO,
    ) -> StructuralTag | None:
        tag = super().get_structural_tag(
            request, reasoning=reasoning, strict_level=strict_level
        )
        if tag is None:
            return tag

        body = tag.format
        if isinstance(body, SequenceFormat):
            body = body.elements[-1]
        if request.tool_choice == "auto":
            if not isinstance(body, TriggeredTagsFormat):
                return tag
            # Hydra renders text only before the first call.
            body.stop_after_first = True
            if request.parallel_tool_calls is not False:
                rest = TagsWithSeparatorFormat(
                    tags=body.tags, separator="", at_least_one=False
                )
                if isinstance(tag.format, SequenceFormat):
                    tag.format.elements.append(rest)
                else:
                    tag.format = SequenceFormat(elements=[body, rest])
            return tag

        # The template emits assistant content before the first required call.
        # Consume the opening marker once, then dispatch on the tool name.
        if isinstance(body, TagFormat):
            tags = [body]
        elif isinstance(body, (TagsWithSeparatorFormat, TriggeredTagsFormat)):
            tags = body.tags
        else:
            return tag
        marker = "<tool_call>"
        preamble = TagFormat(
            begin="",
            content=AnyTextFormat(
                excludes=[
                    "<think>",
                    "</think>",
                    "</tool_call>",
                    "<arg_key>",
                    "</arg_key>",
                    "<arg_value>",
                    "</arg_value>",
                ]
            ),
            end=marker,
        )
        first = OrFormat(
            elements=[
                t.model_copy(update={"begin": t.begin.removeprefix(marker)})
                for t in tags
            ]
        )
        elements: list[Format] = [preamble, first]
        if (
            request.parallel_tool_calls is not False
            and request.tool_choice == "required"
        ):
            elements.append(
                TagsWithSeparatorFormat(tags=tags, separator="", at_least_one=False)
            )
        suffix = SequenceFormat(elements=elements)
        if isinstance(tag.format, SequenceFormat):
            tag.format.elements[-1] = suffix
        else:
            tag.format = suffix
        return tag
