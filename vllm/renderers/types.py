# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vllm.exceptions import VLLMValidationError
from vllm.renderers.constitution import ConstitutionMode, load_constitution
from vllm.renderers.params import (
    ChatParams,
    RawChatParams,
    map_reasoning_effort,
    validate_chat_template_type,
    validate_reasoning_effort_map,
)

if TYPE_CHECKING:
    from vllm.renderers.chat_utils.types import ChatTemplateContentFormatOption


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
    constitution: str | None
    """Resolved serve-time constitution text; never a file path."""
    constitution_mode: ConstitutionMode

    def __init__(
        self,
        chat_template: Path | str | None = None,
        chat_template_content_format: "ChatTemplateContentFormatOption" = "auto",
        trust_request_chat_template: bool = False,
        default_chat_template_kwargs: dict[str, Any] | None = None,
        reasoning_effort_map: dict[str, str] | None = None,
        raw_chat_template: str | None = None,
        constitution: str | None = None,
        constitution_mode: ConstitutionMode = "auto",
    ) -> None:
        if default_chat_template_kwargs:
            default_chat_template_kwargs = default_chat_template_kwargs.copy()
            nested = default_chat_template_kwargs.pop("chat_template", None)
            if chat_template is None:
                chat_template = nested

        self.chat_template_content_format = chat_template_content_format
        self.trust_request_chat_template = trust_request_chat_template
        self.default_chat_template_kwargs = default_chat_template_kwargs
        self.reasoning_effort_map = reasoning_effort_map
        self.raw_chat_template = raw_chat_template
        if constitution_mode not in ("auto", "prepend"):
            raise ValueError("constitution_mode must be 'auto' or 'prepend'.")
        self.constitution = load_constitution(constitution)
        self.constitution_mode = constitution_mode

        if isinstance(chat_template, Path):
            from vllm.renderers.chat_utils.chat_template import load_chat_template

            template = load_chat_template(chat_template)
            assert template is not None
            chat_template = LiteralChatTemplate(template)
        validate_chat_template_type(chat_template)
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
        return RawChatParams().resolve(self)


@dataclass(slots=True)
class MultiModalRequestPolicy:
    trust_request_mm_kwargs: bool = False

    def validate(
        self,
        *,
        mm_processor_kwargs: dict[str, Any] | None,
        media_io_kwargs: dict[str, dict[str, Any]] | None,
    ) -> None:
        if self.trust_request_mm_kwargs:
            return

        if mm_processor_kwargs:
            raise VLLMValidationError(
                "Per-request mm_processor_kwargs are disabled by default because "
                "they can change multimodal preprocessing resource usage. Start "
                "the server with --trust-request-mm-kwargs only when clients "
                "are trusted.",
                parameter="mm_processor_kwargs",
            )
        if media_io_kwargs:
            raise VLLMValidationError(
                "Per-request media_io_kwargs are disabled by default because "
                "they can change multimodal media loading resource usage. Start "
                "the server with --trust-request-mm-kwargs only when clients "
                "are trusted.",
                parameter="media_io_kwargs",
            )
