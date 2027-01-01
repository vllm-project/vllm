# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native INTELLECT-4 chat renderer.

INTELLECT-4 has no Jinja chat template: chat messages render directly to token
ids (`intellect4_encoding.py`), so a served prompt has exactly the token ids
the model was trained on. The reasoning depth budget comes from
`chat_template_kwargs.depth` (low/high/max or a positive number; `"none"`
renders no depth), else from `reasoning_effort` (low/high/max), else `max`.
"""

from collections.abc import Mapping
from typing import Any

from vllm.config import VllmConfig
from vllm.exceptions import VLLMValidationError
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .intellect4_encoding import (
    DEFAULT_DEPTH,
    DEPTH_ALIASES,
    TAGS,
    Intellect4SpecialTokens,
    render_intellect4_messages,
    resolve_depth,
)
from .params import EMPTY_MM_PARAMS, ChatParams, MMParams

NO_DEPTH = "none"
"""The `chat_template_kwargs.depth` that renders no depth budget. A `None`
value is unset, as it is in any `chat_template_kwargs`."""


def resolve_request_depth(kwargs: dict[str, Any]) -> int | float | None:
    depth = kwargs.get("depth")
    if depth == NO_DEPTH:
        return None
    if depth is not None:
        return resolve_depth(depth)
    effort = kwargs.get("reasoning_effort")
    if effort is None:
        return resolve_depth(DEFAULT_DEPTH)
    if effort not in DEPTH_ALIASES:
        raise ValueError(
            f"INTELLECT-4 does not support reasoning_effort={effort!r}: use one "
            f"of {sorted(DEPTH_ALIASES)}, set chat_template_kwargs.depth, or "
            "map client efforts with --reasoning-effort-map."
        )
    return resolve_depth(effort)


def _without_unset_fields(tool: Mapping[str, Any]) -> dict[str, Any]:
    """A request tool as the format renders it.

    The request models fill a function's omitted fields with `None`; the
    format leaves them out.
    """
    function = tool.get("function")
    if not isinstance(function, Mapping):
        return {key: value for key, value in tool.items() if value is not None}
    return {**tool, "function": _without_unset_fields(function)}


class HfBackedIntellect4Tokenizer:
    """Adapts an HF fast tokenizer to the encoding's tokenizer protocol.

    Text encodes through a private copy of the backend tokenizer that always
    splits special-token spellings, so a literal tag in message content is
    plain text. The flag is set once on the copy, never toggled per call on
    the shared tokenizer. The copy has the backend's own class, so a backend
    that `VLLM_USE_FASTOKENS` swapped in encodes prompts here too.

    Splitting leaves only special tokens as text, so every tag must be a
    special added token.
    """

    def __init__(self, tokenizer: HfTokenizer) -> None:
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("INTELLECT-4 needs a fast (tokenizers-backed) tokenizer.")
        self.tokens = Intellect4SpecialTokens.from_token_lookup(backend.token_to_id)
        special = {
            added.content
            for added in backend.get_added_tokens_decoder().values()
            if added.special
        }
        if not_special := [tag for tag in TAGS if tag not in special]:
            raise ValueError(
                "INTELLECT-4 needs every format tag to be a special added token, "
                f"so a literal tag in content encodes as text: {not_special}."
            )
        self._encoder = type(backend).from_str(backend.to_str())
        self._encoder.encode_special_tokens = True

    def encode_text(self, text: str) -> list[int]:
        return self._encoder.encode(text, add_special_tokens=False).ids


class Intellect4Renderer(BaseRenderer[HfTokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: HfTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._intellect4_tokenizer = HfBackedIntellect4Tokenizer(self.get_tokenizer())
        self._render_async = make_async(self._render, executor=self._executor)

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        # The agent turn is implicit and needs no generation prompt.
        return False

    def _render(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> list[int]:
        kwargs = params.chat_template_kwargs
        if params.continue_final_message:
            raise VLLMValidationError(
                "INTELLECT-4 renderer does not support continue_final_message"
            )
        try:
            tools = kwargs.get("tools")
            return render_intellect4_messages(
                messages,  # preserve training fields and text-part boundaries
                self._intellect4_tokenizer.tokens,
                self._intellect4_tokenizer,
                tools=tools and [_without_unset_fields(tool) for tool in tools],
                depth=resolve_request_depth(kwargs),
            )
        except (ValueError, TypeError, KeyError) as e:
            # Malformed request content; surface as a request error.
            raise VLLMValidationError(str(e)) from e

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        mm_params: MMParams = EMPTY_MM_PARAMS,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, _, _ = self._parse_chat_messages(
            messages, mm_params, content_format="string"
        )
        token_ids = self._render(messages, params)
        return conversation, parse_dec_only_prompt(token_ids)

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
        mm_params: MMParams = EMPTY_MM_PARAMS,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, _, _ = await self._parse_chat_messages_async(
            messages, mm_params, content_format="string"
        )
        token_ids = await self._render_async(messages, params)
        return conversation, parse_dec_only_prompt(token_ids)
