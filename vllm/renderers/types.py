# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.renderers.mm_processor_kwargs import _merge_mm_processor_kwargs
from vllm.renderers.params import (
    ChatParams,
    MMParams,
    map_reasoning_effort,
    validate_reasoning_effort_map,
)

if TYPE_CHECKING:
    from vllm.config.multimodal import MultiModalConfig
    from vllm.renderers.chat_utils.types import ChatTemplateContentFormatOption

logger = init_logger(__name__)


class LiteralChatTemplate(str):
    """Resolved Jinja source that should not be looked up by name."""


@dataclass(init=False, slots=True)
class ChatTemplateConfig:
    # TODO: Support the dict[str, str] format accepted by tokenizer.chat_template.
    chat_template: str | None
    chat_template_content_format: "ChatTemplateContentFormatOption"
    trust_request_chat_template: bool
    default_chat_template_kwargs: dict[str, Any] | None
    reasoning_effort_map: dict[str, str] | None
    raw_chat_template: str | None
    """Text of the template as configured, without newline translation. The
    render fingerprint records it. None means `chat_template`."""

    def __init__(
        self,
        chat_template: Path | str | None = None,
        chat_template_content_format: "ChatTemplateContentFormatOption" = "auto",
        trust_request_chat_template: bool = False,
        default_chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort_map: dict[str, str] | None = None,
        raw_chat_template: str | None = None,
    ) -> None:
        from vllm.renderers.chat_utils.chat_template import (
            load_chat_template,
            validate_chat_template,
        )

        self.chat_template_content_format = chat_template_content_format
        self.trust_request_chat_template = trust_request_chat_template
        self.default_chat_template_kwargs = default_chat_template_kwargs
        self.reasoning_effort_map = reasoning_effort_map
        self.raw_chat_template = raw_chat_template

        if isinstance(chat_template, Path):
            template = load_chat_template(chat_template)
            assert template is not None
            chat_template = LiteralChatTemplate(template)
        validate_chat_template(chat_template, check_path=False)
        self.chat_template = chat_template
        self._validate_content_format(self.chat_template_content_format)

        validate_reasoning_effort_map(reasoning_effort_map)

    @classmethod
    def resolve_offline_chat_template_config(
        cls,
        config: "ChatTemplateConfig | None",
        *,
        legacy_chat_template: Path | str | None = None,
    ) -> "ChatTemplateConfig | None":
        """Resolve the startup template config for `LLM`."""
        if legacy_chat_template is not None:
            if config is None:
                config = cls(chat_template=legacy_chat_template)
            elif config.chat_template is None:
                config = replace(
                    config, chat_template=cls(legacy_chat_template).chat_template
                )

        if config is None:
            return None
        return replace(config, chat_template=config.resolve_offline_template())

    def resolve_offline_template(self) -> str | None:
        """Resolve a startup template source for `LLM`."""
        if isinstance(self.chat_template, LiteralChatTemplate):
            return self.chat_template

        from vllm.renderers.chat_utils.chat_template import load_chat_template

        template = load_chat_template(self.chat_template)
        return LiteralChatTemplate(template) if template is not None else None

    def resolve_content_format(
        self, content_format: "ChatTemplateContentFormatOption"
    ) -> "ChatTemplateContentFormatOption":
        if content_format == "auto":
            content_format = self.chat_template_content_format
        self._validate_content_format(content_format)
        return content_format

    @staticmethod
    def _validate_content_format(
        content_format: "ChatTemplateContentFormatOption",
    ) -> None:
        if content_format not in ("auto", "string", "openai"):
            raise ValueError(
                "chat_template_content_format must be 'auto', 'string', or 'openai'."
            )

    def resolve_reasoning_effort(self, effort: str | None) -> str | None:
        return map_reasoning_effort(effort, self.reasoning_effort_map)

    def to_chat_params(self) -> ChatParams:
        return ChatParams(
            chat_template=self.chat_template,
            chat_template_content_format=self.chat_template_content_format,
            chat_template_kwargs=self.default_chat_template_kwargs or {},
        )


@dataclass(slots=True)
class MultiModalPreprocessingConfig:
    """Renderer trust policy and a shared source of model preprocessing defaults."""

    mm_config: "MultiModalConfig | None"
    trust_request_mm_kwargs: bool = False
    # The render fingerprint records CLI values before model-specific defaults.
    raw_mm_processor_kwargs: dict[str, Any] | None = None
    raw_media_io_kwargs: dict[str, dict[str, Any]] | None = None

    @property
    def media_io_kwargs(self) -> dict[str, dict[str, Any]] | None:
        return self.mm_config.media_io_kwargs if self.mm_config else None

    @property
    def mm_processor_kwargs(self) -> dict[str, object] | None:
        return self.mm_config.mm_processor_kwargs if self.mm_config else None

    def resolve_mm_processor_kwargs(
        self, overrides: Mapping[str, object] | None
    ) -> dict[str, object]:
        if self.mm_config is None:
            return dict(overrides or {})
        overrides = overrides or {}
        merged = _merge_mm_processor_kwargs(
            self.mm_processor_kwargs or {},
            overrides,
        )
        if self.mm_config.mm_device_do_normalize:
            # The model expects raw pixels and normalises on device;
            # overriding these per request would silently double-normalise.
            for key in ("do_normalize", "do_rescale"):
                if overrides.get(key):
                    logger.warning_once(
                        "mm_device_do_normalize is enabled; ignoring "
                        "per-request mm_processor_kwargs[%r].",
                        key,
                    )
                merged[key] = False
        return merged

    def resolve_media_io_kwargs(
        self, overrides: dict[str, dict[str, Any]] | None
    ) -> dict[str, dict[str, Any]] | None:
        return merge_media_io_kwargs(self.media_io_kwargs, overrides)

    def resolve_chat_params(
        self,
        params: ChatParams,
        mm_params: MMParams,
    ) -> ChatParams:
        media = params.media_io_kwargs
        if self.media_io_kwargs:
            media = self.resolve_media_io_kwargs(media)
        if mm_params.media_io_kwargs:
            media = merge_media_io_kwargs(media, mm_params.media_io_kwargs)
        processor = params.mm_processor_kwargs
        if processor is None:
            processor = mm_params.mm_processor_kwargs
        if media is params.media_io_kwargs and processor is params.mm_processor_kwargs:
            return params
        return replace(params, media_io_kwargs=media, mm_processor_kwargs=processor)

    def validate(self, mm_params: MMParams) -> None:
        if self.trust_request_mm_kwargs:
            return

        if mm_params.mm_processor_kwargs:
            raise VLLMValidationError(
                "Per-request mm_processor_kwargs are disabled by default because "
                "they can change multimodal preprocessing resource usage. Start "
                "the server with --trust-request-mm-kwargs only when clients "
                "are trusted.",
                parameter="mm_processor_kwargs",
            )
        if mm_params.media_io_kwargs:
            raise VLLMValidationError(
                "Per-request media_io_kwargs are disabled by default because "
                "they can change multimodal media loading resource usage. Start "
                "the server with --trust-request-mm-kwargs only when clients "
                "are trusted.",
                parameter="media_io_kwargs",
            )
