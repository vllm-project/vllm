# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any, cast

from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

from vllm.config import VllmConfig
from vllm.inputs import MultiModalDataDict, TokensPrompt
from vllm.logger import init_logger
from vllm.multimodal.utils import encode_audio_url
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.renderers.chat_utils.chat_message import (
    parse_chat_message_content_mm_part,
)
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.utils.async_utils import make_async

from .base import SERVER_OWNED_CHAT_TEMPLATE_KWARGS
from .hf import (
    BaseHfRenderer,
    _get_detokenization_tokens,
    detokenize_prompt,
    detokenize_prompt_async,
)
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

logger = init_logger(__name__)


def _audio_parts_to_decoded_urls(
    messages: list[ChatCompletionMessageParam],
    mm_data: MultiModalDataDict | None,
) -> list[ChatCompletionMessageParam]:
    """Send audio parts as the mono audio `parse_chat_messages` decoded from
    them, so that mistral-common does not decode the original files again."""
    audios = mm_data.get("audio") if mm_data else None
    if not isinstance(audios, list):
        return messages
    decoded = iter(audios)

    def convert(part: Any) -> Any:
        if not isinstance(part, dict):
            return part
        part_type, _ = parse_chat_message_content_mm_part(part)
        if part_type not in ("audio_url", "input_audio"):
            return part
        audio = next(decoded)
        # A part that refers to cached audio by its UUID alone has no data.
        if audio is None:
            return part
        samples, sample_rate = audio
        url = encode_audio_url(samples, int(sample_rate))
        return {"type": "audio_url", "audio_url": {"url": url}}

    converted = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, (list, tuple)):
            message = cast(
                "ChatCompletionMessageParam",
                {**message, "content": [convert(part) for part in content]},
            )
        converted.append(message)
    return converted


def safe_apply_chat_template(
    tokenizer: MistralTokenizer,
    messages: list[ChatCompletionMessageParam],
    mm_data: MultiModalDataDict | None = None,
    **kwargs,
) -> str | list[int]:
    from mistral_common.exceptions import MistralCommonException

    try:
        return tokenizer.apply_chat_template(
            _audio_parts_to_decoded_urls(messages, mm_data), **kwargs
        )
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

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = safe_apply_chat_template(
            tokenizer, messages, mm_data, **_get_chat_template_kwargs(params)
        )

        prompt = parse_dec_only_prompt(prompt_raw)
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
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = await self._apply_chat_template_async(
            tokenizer, messages, mm_data, **_get_chat_template_kwargs(params)
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
