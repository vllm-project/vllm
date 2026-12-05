# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from typing import Any

from transformers import TokenizersBackend

from vllm.renderers.chat_utils import ChatCompletionMessageParam

from .deepseek_v32_encoding import encode_messages
from .hf import HfTokenizer, get_cached_tokenizer
from .protocol import TokenizerLike


def get_deepseek_v32_tokenizer(tokenizer: HfTokenizer) -> HfTokenizer:
    """Wraps a tokenizer to use the custom DeepSeek V3.2 chat template encoding."""
    dsv32_tokenizer = copy.copy(tokenizer)

    added_vocab = tokenizer.get_added_vocab()

    class _DeepseekV32Tokenizer(tokenizer.__class__):  # type: ignore
        def apply_chat_template(
            self,
            messages: list["ChatCompletionMessageParam"] | None = None,
            tools: list[dict[str, Any]] | None = None,
            **kwargs,
        ) -> str | list[int]:
            conversation = kwargs.pop("conversation", None)
            if conversation is None:
                conversation = messages
            if conversation is None:
                raise TypeError(
                    "apply_chat_template() missing required argument: 'conversation'"
                )

            if kwargs.get("chat_template") is not None:
                # An explicitly requested chat template takes precedence over the
                # built-in DeepSeek V3.2 encoding. This lets model variants that
                # reuse the DeepSeek V3.2 tokenizer ship their own template (for
                # example one with a different tool-calling format), which is
                # otherwise silently ignored, e.g. `--chat-template`.
                return super().apply_chat_template(conversation, tools=tools, **kwargs)

            thinking = kwargs.get("thinking", False)
            enable_thinking = kwargs.get("enable_thinking", False)
            thinking = thinking or enable_thinking
            thinking_mode = "thinking"
            if not thinking:
                thinking_mode = "chat"
            messages = conversation.copy()
            if tools is not None and len(tools) > 0:
                messages.insert(0, {"role": "system"})
                messages[0]["tools"] = tools  # type: ignore[typeddict-unknown-key]

            # Historical reasoning content is dropped when a new user message
            # is introduced
            add_generation_prompt = kwargs.get("add_generation_prompt", True)
            continue_final_message = kwargs.get("continue_final_message", False)
            drop_thinking = bool(messages and messages[-1]["role"] == "user")

            encode_config = dict(
                thinking_mode=thinking_mode,
                drop_thinking=drop_thinking,
                add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message,
            )

            prompt_str = encode_messages(messages, **encode_config)  # type: ignore

            if kwargs.get("tokenize", True):
                tokenizer_kwargs = {
                    k: kwargs[k] for k in ("truncation", "max_length") if k in kwargs
                }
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
            return get_deepseek_v32_tokenizer, (tokenizer,)

    _DeepseekV32Tokenizer.__name__ = f"DSV32{tokenizer.__class__.__name__}"

    dsv32_tokenizer.__class__ = _DeepseekV32Tokenizer
    return dsv32_tokenizer


class DeepseekV32Tokenizer(TokenizerLike):
    @classmethod
    def from_pretrained(cls, *args, **kwargs) -> HfTokenizer:
        tokenizer = TokenizersBackend.from_pretrained(*args, **kwargs)
        return get_cached_tokenizer(get_deepseek_v32_tokenizer(tokenizer))
