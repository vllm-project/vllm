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
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike

# As in deepseek-recipe, every added token in client text is plain text; images
# come from image parts. Escaped text is wrapped in per-call sentinels.
_ESCAPE_OPEN = "\ue000"
_ESCAPE_CLOSE = "\ue001"
# Below this prompt length, serial HF encoding has lower overhead than splitting
# and dispatching regions to encode_batch_fast.
_PARALLEL_SPLIT_MIN_CHARS = 1024
# Message keys the V4 encoder reads that no client may set directly.
_V4_ENCODER_KEYS = ("content_blocks", "wo_eos")

# As in deepseek-recipe and the Rust renderer (`DsDialect::V4` / `V41`), the
# only special tokens that assistant content and reasoning can contain are the
# grounding tokens; every other added token there is plain text.
_ASSISTANT_SPECIAL_TOKENS = frozenset(
    {
        "<｜ref｜>",
        "<｜/ref｜>",
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
    }
)


def _make_escape(
    added_tokens_re: re.Pattern[str] | None,
    nonce: str,
    dialect: str = "DeepSeek V4",
) -> Callable[[Any], Any]:
    prefix = f"{_ESCAPE_OPEN}{nonce}:"

    def escape(text: Any) -> Any:
        if text is not None and not isinstance(text, str):
            raise ValueError(f"{dialect} expects text, got {type(text).__name__}")
        if added_tokens_re is None or text is None:
            return text
        return added_tokens_re.sub(
            lambda m: f"{prefix}{m.group(0)}{_ESCAPE_CLOSE}", text
        )

    return escape


def _escape_deep(value: Any, escape: Callable[[Any], Any]) -> Any:
    """Escape every key and string of a JSON-like value."""
    if isinstance(value, dict):
        return {
            _escape_deep(k, escape): _escape_deep(v, escape) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_escape_deep(v, escape) for v in value]
    return escape(value) if isinstance(value, str) else value


def _parse_tool_call_arguments(arguments: Any) -> dict[str, Any]:
    """Parse tool call arguments into the dict the encoder renders.

    Tolerates JSON strings, including double-encoded ones, and wraps anything
    that is not an object as ``{"arguments": <original value>}``.
    """
    parsed = arguments
    if not isinstance(parsed, dict):
        for _ in range(2):
            if isinstance(parsed, str):
                try:
                    parsed = json.loads(parsed)
                except Exception:
                    break
            else:
                break
        if not isinstance(parsed, dict):
            parsed = {"arguments": arguments}
    return parsed


def _compile_added_tokens_pattern(tokens: list[str]) -> re.Pattern[str] | None:
    """Match the longest added token at each position using shared prefixes."""
    if not tokens:
        return None

    trie: dict[str, Any] = {}
    for token in tokens:
        if not token:
            continue
        node = trie
        for char in token:
            node = node.setdefault(char, {})
        node[""] = {}  # End of a token, even if the node has children.

    if not trie:
        return None

    def build(node: dict[str, Any]) -> str:
        branches = [
            re.escape(char) + build(child) for char, child in node.items() if char
        ]
        if not branches:
            return ""
        if "" in node:
            # Prefer a longer token before falling back to this prefix.
            return f"(?:{'|'.join(branches)})?"
        return branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"

    return re.compile(build(trie))


def _has_active_normalizer(normalizer: Any) -> bool:
    if normalizer is None:
        return False
    if isinstance(normalizer, dict) and normalizer.get("type") == "Sequence":
        return any(
            _has_active_normalizer(item) for item in normalizer.get("normalizers") or ()
        )
    return True


def _has_position_dependent_pre_tokenizer(pre_tokenizer: Any) -> bool:
    if not isinstance(pre_tokenizer, dict):
        return False
    if pre_tokenizer.get("type") == "Sequence":
        return any(
            _has_position_dependent_pre_tokenizer(item)
            for item in pre_tokenizer.get("pretokenizers") or ()
        )
    return (
        pre_tokenizer.get("type") == "Metaspace"
        and pre_tokenizer.get("prepend_scheme") == "first"
    )


def _make_plain_tokenizer_state(
    tokenizer: HfTokenizer, dialect: str
) -> Callable[[], tuple[tokenizers.Tokenizer, bool]]:
    @functools.cache
    def plain_tokenizer_state() -> tuple[tokenizers.Tokenizer, bool]:
        # A copy of the backend without the added vocabulary, so reserved
        # tokens in a text are encoded as the ordinary text they spell, as in
        # deepseek-recipe.
        backend = getattr(tokenizer, "_tokenizer", None)
        if backend is None:
            raise RuntimeError(
                f"{dialect} needs a tokenizers-backed tokenizer to encode "
                "reserved tokens in text as plain text"
            )
        spec = json.loads(backend.to_str())
        has_normalizer = _has_active_normalizer(spec.get("normalizer"))
        can_split_clean = not _has_position_dependent_pre_tokenizer(
            spec.get("pre_tokenizer")
        ) and not any(
            tok.get("single_word")
            or tok.get("lstrip")
            or tok.get("rstrip")
            or (tok.get("normalized") and has_normalizer)
            for tok in spec.get("added_tokens") or ()
        )
        spec["added_tokens"] = []
        spec["truncation"] = None
        spec["padding"] = None
        return tokenizers.Tokenizer.from_str(json.dumps(spec)), can_split_clean

    return plain_tokenizer_state


def _apply_truncation(
    ids: list[int],
    tokenizer_self: Any,
    tokenizer_kwargs: dict[str, Any],
) -> list[int]:
    truncation = tokenizer_kwargs.get("truncation")
    if not truncation or truncation == "do_not_truncate":
        return ids
    max_length = tokenizer_kwargs.get("max_length")
    if max_length is None:
        model_max = getattr(tokenizer_self, "model_max_length", None)
        if isinstance(model_max, int) and model_max < len(ids):
            max_length = model_max
    if max_length is None:
        return ids
    if getattr(tokenizer_self, "truncation_side", "right") == "left":
        return ids[max(len(ids) - max_length, 0) :]
    return ids[:max_length]


def _encode_split_regions(
    plain_tok: tokenizers.Tokenizer,
    non_empty: list[str],
    items: list[int | None],
    tokenizer_self: Any,
    tokenizer_kwargs: dict[str, Any],
) -> list[int]:
    if not non_empty:
        encoded_iter: Iterator[list[int]] = iter(())
    elif len(non_empty) == 1:
        encoded_iter = iter(
            (plain_tok.encode(non_empty[0], add_special_tokens=False).ids,)
        )
    else:
        encoded_iter = (
            encoding.ids
            for encoding in plain_tok.encode_batch_fast(
                non_empty, add_special_tokens=False
            )
        )
    ids: list[int] = []
    for item in items:
        if item is None:
            ids.extend(next(encoded_iter))
        else:
            ids.append(item)
    return _apply_truncation(ids, tokenizer_self, tokenizer_kwargs)


def _encode_prompt(
    tokenizer_self: Any,
    prompt: str,
    *,
    nonce: str,
    tokenize: bool,
    tokenizer_kwargs: dict[str, Any],
    added_vocab: dict[str, int],
    added_tokens_re: re.Pattern[str] | None,
    plain_tokenizer_state: Callable[[], tuple[tokenizers.Tokenizer, bool]],
    has_rust_backend: bool,
) -> str | list[int]:
    if nonce not in prompt:
        if not tokenize:
            return prompt
        if (
            len(prompt) < _PARALLEL_SPLIT_MIN_CHARS
            or not has_rust_backend
            or added_tokens_re is None
        ):
            return tokenizer_self.encode(
                prompt, add_special_tokens=False, **tokenizer_kwargs
            )
        plain_tok, can_split_clean = plain_tokenizer_state()
        if not can_split_clean:
            return tokenizer_self.encode(
                prompt, add_special_tokens=False, **tokenizer_kwargs
            )
        non_empty: list[str] = []
        items: list[int | None] = []
        pos = 0
        for m in added_tokens_re.finditer(prompt):
            if m.start() > pos:
                non_empty.append(prompt[pos : m.start()])
                items.append(None)
            items.append(added_vocab[m.group(0)])
            pos = m.end()
        if pos < len(prompt):
            non_empty.append(prompt[pos:])
            items.append(None)
        return _encode_split_regions(
            plain_tok, non_empty, items, tokenizer_self, tokenizer_kwargs
        )

    sentinel_re = re.compile(f"{_ESCAPE_OPEN}{nonce}:(.*?){_ESCAPE_CLOSE}", re.DOTALL)
    # Tokenizing this text again would make the escaped tokens special.
    if not tokenize:
        return sentinel_re.sub(lambda m: m.group(1), prompt)

    # Added tokens outside the sentinels (even split parts) are special;
    # the text between two of them is encoded whole, as in deepseek-recipe.
    assert added_tokens_re is not None
    plain_tok, _ = plain_tokenizer_state()
    non_empty = []
    items = []
    run: list[str] = []

    def flush_run() -> None:
        if run:
            text = "".join(run)
            run.clear()
            if text:
                non_empty.append(text)
                items.append(None)

    for index, part in enumerate(sentinel_re.split(prompt)):
        if index % 2:
            if part:
                run.append(part)
            continue
        pos = 0
        for m in added_tokens_re.finditer(part):
            if m.start() > pos:
                run.append(part[pos : m.start()])
            flush_run()
            items.append(added_vocab[m.group(0)])
            pos = m.end()
        if pos < len(part):
            run.append(part[pos:])
    flush_run()
    return _encode_split_regions(
        plain_tok, non_empty, items, tokenizer_self, tokenizer_kwargs
    )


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
                _parse_tool_call_arguments(function.get("arguments")), escape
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
    has_rust_backend = getattr(tokenizer, "_tokenizer", None) is not None
    plain_tokenizer_state = _make_plain_tokenizer_state(tokenizer, "DeepSeek V4")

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
            return _encode_prompt(
                self,
                prompt_str,
                nonce=nonce,
                tokenize=kwargs.get("tokenize", True),
                tokenizer_kwargs=tokenizer_kwargs,
                added_vocab=added_vocab,
                added_tokens_re=added_tokens_re,
                plain_tokenizer_state=plain_tokenizer_state,
                has_rust_backend=has_rust_backend,
            )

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
