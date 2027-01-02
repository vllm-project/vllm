# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import secrets
from collections.abc import Sequence
from typing import Any, cast

import torch
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

from vllm.config import VllmConfig
from vllm.inputs import TokensPrompt
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
)
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.utils.async_utils import make_async

from .base import SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import (
    _MISSING_PROMPT_TOKEN_IDS_ERROR,
    _TOKENIZE_OVERRIDE_WARNING,
    BaseHfRenderer,
    HfRenderer,
    _get_detokenization_tokens,
    detokenize_prompt,
    detokenize_prompt_async,
)
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

logger = init_logger(__name__)


def safe_apply_chat_template(
    tokenizer: MistralTokenizer,
    messages: list[ChatCompletionMessageParam],
    **kwargs,
) -> str | list[int]:
    from mistral_common.exceptions import MistralCommonException

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    # mistral-common uses assert statements to stop processing of input
    # if input does not comply with the expected format.
    # We convert those assertion errors to ValueErrors so they can be
    # properly caught in the preprocessing_input step
    except (AssertionError, MistralCommonException) as e:
        raise ValueError(str(e)) from e

    # External library exceptions can sometimes occur despite the framework's
    # internal exception management capabilities.
    except Exception as e:
        # Log and report any library-related exceptions for further
        # investigation.
        logger.exception(
            "An error occurred in `mistral_common` while applying chat template"
        )
        raise ValueError(str(e)) from e


def _get_chat_template_kwargs(params: ChatParams) -> dict[str, Any]:
    kwargs = params.get_apply_chat_template_kwargs()
    if params.response_format is not None:
        rf = params.response_format.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
        # mistral-common only accepts JSON objects and JSON schemas.
        if rf["type"] == "json_object" or "schema" in rf.get("json_schema", {}):
            kwargs["response_format"] = rf
    return kwargs


# Tekken splits every digit into its own token, so a digit string has the
# same token ids wherever mistral-common puts it.
_PROMPT_EMBEDS_SENTINEL_DIGITS = 32


def _is_prompt_embeds_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    part_type = part.get("type")
    if part_type is None:
        return "prompt_embeds" in part
    return part_type == "prompt_embeds"


def _replace_prompt_embeds_parts(
    messages: list[ChatCompletionMessageParam],
    num_prompt_embeds: int,
) -> tuple[list[ChatCompletionMessageParam], list[str]]:
    """Replace each `prompt_embeds` part with a random digit sentinel.

    mistral-common has no `prompt_embeds` chunk and its tokenizer cannot add
    special tokens. The sentinels follow the order in which
    `parse_chat_messages` collects the tensors. They are random so that user
    text cannot fake one.
    """
    sentinels: list[str] = []

    def new_sentinel() -> str:
        n = _PROMPT_EMBEDS_SENTINEL_DIGITS
        sentinel = f"{secrets.randbelow(10**n):0{n}d}"
        sentinels.append(sentinel)
        return sentinel

    new_messages: list[ChatCompletionMessageParam] = []
    for message in messages:
        new_message = dict(message)
        # Like `parse_chat_message_content`, only a typed `reasoning` part is
        # read. A matching `reasoning_content` gets the same sentinel.
        reasoning = new_message.get("reasoning")
        if isinstance(reasoning, dict) and reasoning.get("type") == "prompt_embeds":
            new_message["reasoning"] = new_sentinel()
            if new_message.get("reasoning_content") == reasoning:
                new_message["reasoning_content"] = new_message["reasoning"]
        content = new_message.get("content")
        if content is not None and not isinstance(content, str):
            new_message["content"] = [
                {"type": "text", "text": new_sentinel()}
                if _is_prompt_embeds_part(part)
                else part
                for part in content
            ]
        new_messages.append(cast(ChatCompletionMessageParam, new_message))

    if len(sentinels) != num_prompt_embeds:
        raise ValueError(
            f"Expected {num_prompt_embeds} prompt_embeds parts in the "
            f"messages, found {len(sentinels)}."
        )
    return new_messages, sentinels


def _find_sentinel(token_ids: list[int], sentinel_ids: list[int]) -> list[int]:
    n = len(sentinel_ids)
    first = sentinel_ids[0]
    return [
        i
        for i in range(len(token_ids) - n + 1)
        if token_ids[i] == first and token_ids[i : i + n] == sentinel_ids
    ]


def _apply_mistral_prompt_embeds(
    tokenizer: MistralTokenizer,
    prompt: DictPrompt,
    prompt_embeds_tensors: Sequence[torch.Tensor],
    sentinels: list[str],
) -> None:
    """Turn each sentinel into one placeholder token, then splice in the
    embeddings like the HF renderer does.

    Unlike the HF path, a sentinel that is missing is an error: mistral-common
    does not hide content the way some Jinja templates do.
    """
    token_ids = cast(list[int] | None, prompt.get("prompt_token_ids"))
    if token_ids is None:
        raise RuntimeError(_MISSING_PROMPT_TOKEN_IDS_ERROR)

    found: list[tuple[int, int, torch.Tensor]] = []
    for sentinel, tensor in zip(sentinels, prompt_embeds_tensors, strict=True):
        sentinel_ids = tokenizer.instruct.tokenizer.encode(
            sentinel, bos=False, eos=False
        )
        starts = _find_sentinel(token_ids, sentinel_ids)
        if len(starts) != 1:
            raise ValueError(
                f"Expected each prompt_embeds part to appear once in the "
                f"tokenized prompt, found {len(starts)}."
            )
        found.append((starts[0], len(sentinel_ids), tensor))
    found.sort(key=lambda item: item[0])

    # `<unk>` is a control token that text never encodes to.
    placeholder_id = tokenizer.instruct.tokenizer.unk_id
    collapsed: list[int] = []
    cursor = 0
    for start, length, _ in found:
        collapsed.extend(token_ids[cursor:start])
        collapsed.append(placeholder_id)
        cursor = start + length
    collapsed.extend(token_ids[cursor:])

    cast(dict, prompt)["prompt_token_ids"] = collapsed
    HfRenderer._apply_prompt_embeds_to_prompt(
        prompt, [tensor for _, _, tensor in found], placeholder_id
    )


def _split_prompt_embeds(
    mm_data: Any,
) -> tuple[list[torch.Tensor] | None, Any]:
    """Pop `prompt_embeds` tensors out of the parsed multimodal data."""
    if mm_data is None or "prompt_embeds" not in mm_data:
        return None, mm_data
    tensors = list(cast(Sequence[torch.Tensor], mm_data["prompt_embeds"]))
    rest = {k: v for k, v in mm_data.items() if k != "prompt_embeds"}
    if rest:
        raise ValueError(
            "Mixing `prompt_embeds` with other multimodal inputs is not "
            "supported with `--tokenizer-mode mistral` yet."
        )
    return tensors, None


class MistralRenderer(BaseHfRenderer[MistralTokenizer]):
    _server_owned_chat_template_kwargs = SERVER_OWNED_CHAT_TEMPLATE_KWARGS

    def __init__(
        self,
        config: VllmConfig,
        tokenizer: MistralTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def continues_chat_message(
        self, messages: list[ChatCompletionMessageParam], params: ChatParams
    ) -> bool:
        # Standalone derender skips Mistral Common's assistant prefix validation.
        return (
            params.continue_final_message
            and bool(messages)
            and messages[-1]["role"] == "assistant"
        )

    def _detokenize_prompt(self, prompt: TokensPrompt) -> TokensPrompt:
        tokenizer = self.get_tokenizer()
        if not tokenizer.is_tekken and "prompt_special_tokens_mask" in prompt:
            # SentencePiece KEEP returns pieces; decode text prompts natively.
            prompt["prompt"] = tokenizer.tokenizer.decode(
                _get_detokenization_tokens(prompt), SpecialTokenPolicy.IGNORE
            )
            return prompt
        return detokenize_prompt(tokenizer, prompt)

    async def _detokenize_prompt_async(self, prompt: TokensPrompt) -> TokensPrompt:
        tokenizer = self.get_tokenizer()
        if not tokenizer.is_tekken and "prompt_special_tokens_mask" in prompt:
            decode = make_async(tokenizer.tokenizer.decode, executor=self._executor)
            prompt["prompt"] = await decode(
                _get_detokenization_tokens(prompt), SpecialTokenPolicy.IGNORE
            )
            return prompt
        return await detokenize_prompt_async(self._async_tokenizer_decode, prompt)

    def _prepare_prompt_embeds(
        self,
        messages: list[ChatCompletionMessageParam],
        prompt_embeds_tensors: list[torch.Tensor] | None,
        params: ChatParams,
    ) -> tuple[list[ChatCompletionMessageParam], list[str], dict[str, Any]]:
        kwargs = _get_chat_template_kwargs(params)
        if not prompt_embeds_tensors:
            return messages, [], kwargs

        if not self.get_tokenizer().is_tekken:
            # SentencePiece can merge the first digit with a preceding space.
            raise ValueError(
                "`prompt_embeds` content parts with `--tokenizer-mode mistral` "
                "are only supported for Tekken tokenizers."
            )

        messages, sentinels = _replace_prompt_embeds_parts(
            messages, len(prompt_embeds_tensors)
        )
        # prompt_embeds post-processing requires prompt_token_ids.
        if kwargs.get("tokenize") is False:
            logger.warning_once(_TOKENIZE_OVERRIDE_WARNING)
        kwargs["tokenize"] = True
        return messages, sentinels, kwargs

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = self._parse_chat_messages(
            messages, params, content_format="string"
        )

        prompt_embeds_tensors, mm_data = _split_prompt_embeds(mm_data)
        messages, sentinels, kwargs = self._prepare_prompt_embeds(
            messages, prompt_embeds_tensors, params
        )

        prompt_raw = safe_apply_chat_template(tokenizer, messages, **kwargs)

        prompt = parse_dec_only_prompt(prompt_raw)
        if prompt_embeds_tensors:
            _apply_mistral_prompt_embeds(
                tokenizer, prompt, prompt_embeds_tensors, sentinels
            )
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
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = await self._parse_chat_messages_async(
            messages, params, content_format="string"
        )

        prompt_embeds_tensors, mm_data = _split_prompt_embeds(mm_data)
        messages, sentinels, kwargs = self._prepare_prompt_embeds(
            messages, prompt_embeds_tensors, params
        )

        prompt_raw = await self._apply_chat_template_async(
            tokenizer, messages, **kwargs
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if prompt_embeds_tensors:
            _apply_mistral_prompt_embeds(
                tokenizer, prompt, prompt_embeds_tensors, sentinels
            )
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
