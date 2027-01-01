# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Inkling chat renderer for the Python frontend.

Mirrors the Rust frontend's native Inkling renderer
(`rust/src/chat/src/renderer/inkling/mod.rs`): chat messages are rendered
directly to token ids — Inkling has no Jinja chat template and no faithful
text form.

The encoding logic lives in `inkling_encoding.py` behind a narrow
"OpenAI messages + tools -> token ids" call; see the swap-point comment
in `InklingRenderer._render` for adopting a standalone Inkling
input-processing library (mistral-common style) later.
"""

import contextlib

from transformers import TokenizersBackend

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from .hf import BaseHfRenderer
from .inkling_encoding import (
    CONTENT_MODEL_END_SAMPLING,
    DEFAULT_REASONING_EFFORT,
    OPTIONAL_SPECIAL_TOKENS,
    SPECIAL_TOKEN_SPELLINGS,
    continuation_prefix,
    render_inkling2_messages,
    render_inkling_messages,
)
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

logger = init_logger(__name__)

# Small batches can spend more time dispatching tokenizer threads.
_MIN_BATCH_TEXTS = 8

_NAMED_REASONING_EFFORT = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.7,
    "high": 0.9,
    "xhigh": 0.99,
    "max": 0.99,
}


def _resolve_reasoning_effort(value: object) -> float | int | None:
    if value is None:
        return DEFAULT_REASONING_EFFORT
    if isinstance(value, str):
        return _NAMED_REASONING_EFFORT.get(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _resolve_inkling2_reasoning_effort(value: object) -> float:
    """Like the reference, also accept numeric strings and reject the rest."""
    if isinstance(value, str) and value not in _NAMED_REASONING_EFFORT:
        with contextlib.suppress(ValueError):
            value = float(value)
    effort = _resolve_reasoning_effort(value)
    if effort is None:
        raise ValueError(f"invalid Inkling reasoning_effort: {value!r}")
    return float(effort)


class _HfBackedTmlTokenizer:
    """Adapts an HF tokenizer to the encoding core's tokenizer protocol.

    Special-token ids are resolved from the tokenizer vocab at
    construction (never hardcoded), trying each known spelling — the Inkling
    HF vocab exposes some semantic slots as `<|unused_NNNNNN|>` tokens.
    """

    def __init__(
        self, tokenizer: HfTokenizer, split_special_tokens: bool = False
    ) -> None:
        self._tokenizer = tokenizer
        self._encode_kwargs = (
            {"split_special_tokens": True} if split_special_tokens else {}
        )

        vocab = tokenizer.get_vocab()
        special_ids: dict[str, int] = {}
        missing: list[str] = []
        for token, spellings in SPECIAL_TOKEN_SPELLINGS.items():
            for spelling in spellings:
                token_id = vocab.get(spelling)
                if token_id is not None:
                    special_ids[token] = token_id
                    break
            else:
                if token not in OPTIONAL_SPECIAL_TOKENS:
                    missing.append(token)
        if missing:
            raise ValueError(f"Inkling tokenizer is missing special tokens: {missing}")
        self._special_ids = special_ids

    def encode_text(self, text: str) -> list[int]:
        return self._tokenizer.encode(
            text, add_special_tokens=False, **self._encode_kwargs
        )

    def encode_texts(self, texts: list[str]) -> list[list[int]]:
        if len(texts) < _MIN_BATCH_TEXTS or not isinstance(
            self._tokenizer, TokenizersBackend
        ):
            return [self.encode_text(text) for text in texts]
        return self._tokenizer(
            texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            **self._encode_kwargs,
        )["input_ids"]

    def encode_special(self, token: str) -> int:
        try:
            return self._special_ids[token]
        except KeyError:
            raise ValueError(f"Inkling tokenizer does not define {token}") from None


class _Inkling2TextBatch:
    """Collect one request's payloads without merging across framing tokens."""

    def __init__(self, tokenizer: _HfBackedTmlTokenizer) -> None:
        self._tokenizer = tokenizer
        self._texts: list[str] = []

    def encode_special(self, token: str) -> int:
        return self._tokenizer.encode_special(token)

    def encode_text(self, text: str) -> list[int]:
        self._texts.append(text)
        # Framing IDs are nonnegative. Negative entries index pending payloads.
        return [-len(self._texts)]

    def finish(self, framing: list[int]) -> list[int]:
        encoded = self._tokenizer.encode_texts(self._texts)
        ids: list[int] = []
        for token in framing:
            if token < 0:
                ids.extend(encoded[-token - 1])
            else:
                ids.append(token)
        return ids


class InklingRenderer(BaseHfRenderer[HfTokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: HfTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        # Inkling2 shares the format but has its own reference rendering, and
        # payload text never encodes to framing tokens.
        self._is_inkling2 = getattr(
            self.model_config.hf_config, "model_type", None
        ) in ("inkling2", "inkling2_loop")
        self._inkling_tokenizer = _HfBackedTmlTokenizer(
            self.get_tokenizer(), split_special_tokens=self._is_inkling2
        )
        self._render_async = make_async(self._render, executor=self._executor)

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        # Only vLLM's Inkling2 encoder can leave a text prefix open, including "".
        return (
            self._is_inkling2
            and params.continue_final_message
            and bool(messages)
            and continuation_prefix(messages[-1]) is not None
        )

    def _render(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> list[int]:
        kwargs = params.chat_template_kwargs

        if not self._is_inkling2 and params.continue_final_message:
            raise ValueError("Inkling renderer does not support continue_final_message")

        try:
            # Swap point: to adopt a standalone Inkling input-processing
            # library, replace these calls (and the _HfBackedTmlTokenizer
            # adapter above) with the library's renderer.
            if self._is_inkling2:
                batch = None
                # Plain turns contribute one text each, plus the effort block.
                if len(messages) + 1 >= _MIN_BATCH_TEXTS or any(
                    isinstance(msg.get("content"), list) or msg.get("tool_calls")
                    for msg in messages
                ):
                    batch = _Inkling2TextBatch(self._inkling_tokenizer)
                ids = render_inkling2_messages(
                    messages,
                    batch or self._inkling_tokenizer,
                    tools=kwargs.get("tools"),
                    tool_choice=params.tool_choice,
                    parallel_tool_calls=params.parallel_tool_calls,
                    reasoning_effort=_resolve_inkling2_reasoning_effort(
                        kwargs.get("reasoning_effort")
                    ),
                    continue_final_message=params.continue_final_message,
                )
                return batch.finish(ids) if batch is not None else ids
            return render_inkling_messages(
                messages,
                self._inkling_tokenizer,
                add_generation_prompt=params.add_generation_prompt,
                tools=kwargs.get("tools"),
                reasoning_effort=_resolve_reasoning_effort(
                    kwargs.get("reasoning_effort")
                ),
            )
        except ValueError:
            raise
        except (TypeError, KeyError) as e:
            # Malformed request content; surface as a request error.
            raise ValueError(str(e)) from e
        except Exception as e:
            logger.exception("Error while rendering Inkling chat messages")
            raise ValueError(str(e)) from e

    def get_eos_token_id(self) -> int | None:
        eos_token_id = super().get_eos_token_id()
        if eos_token_id is None:
            return self._inkling_tokenizer.encode_special(CONTENT_MODEL_END_SAMPLING)
        return eos_token_id

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages, params, content_format="string"
        )

        token_ids = self._render(messages, params)

        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await self._parse_chat_messages_async(
            messages, params, content_format="string"
        )

        token_ids = await self._render_async(messages, params)

        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
