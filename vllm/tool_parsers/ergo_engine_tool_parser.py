# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import cast

from xgrammar import StructuralTag
from xgrammar.structural_tag import TokenFormat, TokenTriggeredTagsFormat

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.parser.engine.registered_adapters import ErgoParserToolAdapter
from vllm.tokenizers.ergo import (
    FUNCTION_END,
    FUNCTION_START,
    INTERACTION_END,
    REASONING_END,
    ErgoTokenizer,
)
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel


class ErgoEngineToolParser(ErgoParserToolAdapter):  # type: ignore[valid-type, misc]
    structural_tag_model = "ergo"
    # Calls are framed by CONTROL ids, so `auto` holds them to a declared tool
    # even without a strict tool; arguments stay free unless the tool is strict.
    default_tool_strict_level = ToolStrictLevel.FUNCTION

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
            return None
        # ErgoTokenizer's xgrammar vocabulary hides CONTROL pieces from text, and
        # request validation compiles without a vocabulary, so the markers are
        # matched by id. Between calls the turn may only open a call or end, or
        # close reasoning the model kept in content: no other special id.
        tokenizer = cast(ErgoTokenizer, self.model_tokenizer)
        control_ids = tokenizer.control_ids
        start, end = control_ids[FUNCTION_START], control_ids[FUNCTION_END]
        calls = tag.format
        assert isinstance(calls, TokenTriggeredTagsFormat)
        calls.trigger_tokens = [start]
        for call in calls.tags:
            assert isinstance(call.begin, TokenFormat)
            assert isinstance(call.end, TokenFormat)
            call.begin.token, call.end.token = start, end
        allowed = {
            start,
            control_ids[REASONING_END],
            control_ids[INTERACTION_END],
            tokenizer.eos_token_id,
        }
        calls.exclude_tokens = [
            token_id
            for token_id in tokenizer.all_special_ids
            if token_id not in allowed
        ]
        return tag
