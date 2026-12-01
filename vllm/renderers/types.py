# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.renderers.params import ChatParams

if TYPE_CHECKING:
    from vllm.renderers.chat_utils.types import ChatTemplateContentFormatOption


@dataclass(slots=True)
class ChatTemplateConfig:
    chat_template: str | None = None
    chat_template_content_format: "ChatTemplateContentFormatOption" = "auto"
    trust_request_chat_template: bool = False
    default_chat_template_kwargs: dict[str, Any] | None = None
    tool_dicts: list[dict[str, Any]] | None = None
    reasoning_effort_map: dict[str, str] | None = None

    def to_chat_params(self) -> ChatParams:
        return ChatParams(
            chat_template=self.chat_template,
            chat_template_content_format=self.chat_template_content_format,
            chat_template_kwargs=self.default_chat_template_kwargs or {},
        )


@dataclass(slots=True)
class MultiModalRequestPolicy:
    trust_request_mm_kwargs: bool = False
