# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from typing import Any

import tokenizers
from transformers import TokenizersBackend

from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v4_encoding import encode_messages
from .deepseek_v41 import (
    _can_batch_with_kwargs,
    _compile_added_tokens_pattern,
    _encode_prompt_spans,
    _make_plain_tokenizer,
)
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike


def get_deepseek_v4_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wraps a tokenizer to use the custom DeepSeek V4 chat template encoding."""
    dsv4_tokenizer = copy.copy(tokenizer)

    added_vocab = tokenizer.get_added_vocab()
    added_tokens_re = _compile_added_tokens_pattern(list(added_vocab))
    get_plain_tokenizer = _make_plain_tokenizer(tokenizer)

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

            conversation = kwargs.get("conversation", messages)
            messages = conversation.copy()
            if tools is not None and len(tools) > 0:
                # Match the Rust renderer: request tools attach to the first
                # system message; synthesize one only when none exists.
                system_idx = next(
                    (i for i, m in enumerate(messages) if m.get("role") == "system"),
                    None,
                )
                if system_idx is None:
                    messages.insert(0, {"role": "system"})
                    system_idx = 0
                else:
                    messages[system_idx] = copy.copy(messages[system_idx])
                messages[system_idx]["tools"] = tools  # type: ignore[typeddict-unknown-key]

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

            prompt_str = encode_messages(messages, **encode_config)

            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
                }
                if (
                    added_tokens_re is not None
                    and _can_batch_with_kwargs(tokenizer_kwargs)
                    and isinstance(
                        getattr(tokenizer, "_tokenizer", None), tokenizers.Tokenizer
                    )
                ):
                    plain_backend, can_batch_clean = get_plain_tokenizer()
                    if can_batch_clean:
                        return _encode_prompt_spans(
                            [prompt_str],
                            added_tokens_re,
                            added_vocab,
                            plain_backend,
                            tokenizer_kwargs,
                            getattr(self, "truncation_side", "right"),
                        )
                return self.encode(
                    prompt_str,
                    add_special_tokens=False,
                    **tokenizer_kwargs,
                )

            return prompt_str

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
