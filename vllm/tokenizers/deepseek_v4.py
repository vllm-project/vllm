# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import functools
import json
import uuid
from collections.abc import Callable, Iterator
from typing import Any

import regex as re
import tokenizers
from transformers import TokenizersBackend

from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v4_encoding import encode_messages
from .deepseek_v41 import (
    _ASSISTANT_SPECIAL_TOKENS,
    _ESCAPE_CLOSE,
    _ESCAPE_OPEN,
    _compile_added_tokens_pattern,
    _escape_deep,
    _make_escape,
)
from .deepseek_v41_encoding import parse_tool_call_arguments
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# Message keys the V4 encoder reads that no client may set directly.
_V4_ENCODER_KEYS = ("content_blocks", "wo_eos")


def _normalize_v4_messages(
    messages: list[ChatCompletionMessageParam],
    escape: Callable[[Any], Any],
    escape_assistant: Callable[[Any], Any],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for original_message in messages:
        content = original_message.get("content")
        if isinstance(content, Iterator):
            original_message["content"] = list(content)
        result.append(dict(copy.deepcopy(original_message)))

    for message in result:
        for key in _V4_ENCODER_KEYS:
            message.pop(key, None)
        role = message.get("role")
        # Assistant text keeps the grounding tokens, matching Rust DsDialect::V4.
        text_escape = escape_assistant if role == "assistant" else escape
        if message.get("reasoning") is None and "reasoning_content" in message:
            message["reasoning"] = message["reasoning_content"]
        if "reasoning" in message:
            message["reasoning"] = text_escape(message["reasoning"])

        content = message.get("content")
        if isinstance(content, list):
            if role == "tool":
                escaped_blocks: list[Any] = []
                for block in content:
                    if not isinstance(block, dict):
                        raise ValueError(
                            "DeepSeek V4 expects dict content blocks in tool "
                            f"messages, got {type(block).__name__}"
                        )
                    block_type = block.get("type")
                    if block_type in ("text", "input_text", "output_text"):
                        block["type"] = "text"
                        block["text"] = escape(block.get("text", ""))
                    elif block_type is not None:
                        block["type"] = escape(str(block_type))
                    escaped_blocks.append(block)
                message["content"] = escaped_blocks
            else:
                escaped_blocks = []
                for block in content:
                    if not isinstance(block, dict):
                        escaped_blocks.append(text_escape(str(block)))
                    elif block.get("type") in ("image", "image_url"):
                        escaped_blocks.append(block)
                    elif block.get("type") in ("text", "input_text", "output_text"):
                        block["type"] = "text"
                        block["text"] = text_escape(block.get("text", ""))
                        escaped_blocks.append(block)
                    else:
                        escaped_blocks.append(block)
                message["content"] = escaped_blocks
        elif content is not None:
            message["content"] = text_escape(content)

        # Tool call names and arguments are plain text for every token.
        for tool_call in message.get("tool_calls") or []:
            function = tool_call["function"]
            function["name"] = escape(function.get("name"))
            function["arguments"] = _escape_deep(
                parse_tool_call_arguments(function.get("arguments")), escape
            )

    return result


def get_deepseek_v4_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wraps a tokenizer to use the custom DeepSeek V4 chat template encoding."""
    dsv4_tokenizer = copy.copy(tokenizer)

    added_vocab = tokenizer.get_added_vocab()
    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    assistant_tokens_re = _compile_added_tokens_pattern(
        [t for t in added_vocab if t not in _ASSISTANT_SPECIAL_TOKENS]
    )

    @functools.cache
    def plain_tokenizer() -> tokenizers.Tokenizer:
        # A copy of the backend without the added vocabulary, so reserved
        # tokens in a text are encoded as the ordinary text they spell, as in
        # deepseek-recipe.
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                "DeepSeek V4 needs a tokenizers-backed tokenizer to encode "
                "reserved tokens in text as plain text"
            )
        spec = json.loads(backend.to_str())
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec))

    class _DeepseekV4Tokenizer(tokenizer.__class__):
        def apply_chat_template(
            self,
            messages: list["ChatCompletionMessageParam"],
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            thinking = kwargs.get("thinking")
            enable_thinking = kwargs.get("enable_thinking")
            thinking_enabled = bool(thinking) or bool(enable_thinking)
            if "thinking" not in kwargs and "enable_thinking" not in kwargs:
                thinking_enabled = True
            thinking_mode = "thinking" if thinking_enabled else "chat"

            nonce = uuid.uuid4().hex
            escape = _make_escape(added_tokens_re, nonce, "DeepSeek V4")
            escape_assistant = _make_escape(assistant_tokens_re, nonce, "DeepSeek V4")
            conversation = kwargs.get("conversation", messages)
            normalized = _normalize_v4_messages(conversation, escape, escape_assistant)
            if tools is not None and len(tools) > 0:
                # Match the Rust renderer: request tools attach to the first
                # system message; synthesize one only when none exists.
                system_idx = next(
                    (i for i, m in enumerate(normalized) if m.get("role") == "system"),
                    None,
                )
                if system_idx is None:
                    normalized.insert(0, {"role": "system"})
                    system_idx = 0
                normalized[system_idx]["tools"] = tools  # type: ignore[typeddict-unknown-key]

            # Tool definitions and response format schemas are plain text.
            for message in normalized:
                for key in ("tools", "response_format"):
                    if key in message:
                        message[key] = _escape_deep(message[key], escape)

            reasoning_effort = kwargs.get("reasoning_effort")
            if not isinstance(reasoning_effort, str):
                reasoning_effort = "high" if thinking_enabled else None
            elif reasoning_effort == "none":
                thinking_mode = "chat"
                reasoning_effort = None
            elif reasoning_effort == "max":
                reasoning_effort = "max"
            elif reasoning_effort in ("low", "minimal", "medium"):
                reasoning_effort = "low"
            else:
                reasoning_effort = "high"

            encode_config = dict(
                thinking_mode=thinking_mode,
                drop_thinking=kwargs.get("drop_thinking", True),
                reasoning_effort=reasoning_effort,
            )

            prompt_str = encode_messages(normalized, **encode_config)
            tokenizer_kwargs = {
                k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
            }
            if nonce not in prompt_str:
                if not kwargs.get("tokenize", True):
                    return prompt_str
                return self.encode(
                    prompt_str,
                    add_special_tokens=False,
                    **tokenizer_kwargs,
                )

            sentinel_re = re.compile(
                f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL
            )
            # Tokenizing this text again would make the escaped tokens special.
            if not kwargs.get("tokenize", True):
                return sentinel_re.sub(lambda m: m.group(1), prompt_str)

            # Added tokens outside the sentinels (even split parts) are special;
            # the text between two of them is encoded whole, as in deepseek-recipe.
            assert added_tokens_re is not None
            regions: list[str] = []
            special_ids: list[int] = []
            run: list[str] = []
            for index, part in enumerate(sentinel_re.split(prompt_str)):
                if index % 2:
                    run.append(part)
                    continue
                pos = 0
                for m in added_tokens_re.finditer(part):
                    run.append(part[pos : m.start()])
                    regions.append("".join(run))
                    run.clear()
                    special_ids.append(added_vocab[m.group(0)])
                    pos = m.end()
                run.append(part[pos:])
            regions.append("".join(run))
            encodings = plain_tokenizer().encode_batch_fast(
                regions, add_special_tokens=False
            )
            ids: list[int] = []
            for encoding, special_id in zip(encodings, special_ids):
                ids.extend(encoding.ids)
                ids.append(special_id)
            ids.extend(encodings[-1].ids)
            max_length = tokenizer_kwargs.get("max_length")
            if tokenizer_kwargs.get("truncation") and max_length is not None:
                if getattr(self, "truncation_side", "right") == "left":
                    ids = ids[max(len(ids) - max_length, 0) :]
                else:
                    ids = ids[:max_length]
            return ids

        def num_special_tokens_to_add(self) -> int:
            return len(self.encode(""))

        def get_added_vocab(self) -> dict[str, int]:
            return added_vocab.copy()

        def __reduce__(self):
            return get_deepseek_v4_tokenizer, (tokenizer,)

    _DeepseekV4Tokenizer.__name__ = f"DSV4{tokenizer.__class__.__name__}"

    dsv4_tokenizer.__class__ = _DeepseekV4Tokenizer
    return dsv4_tokenizer


class DeepseekV4Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v4_tokenizer(tokenizer))
