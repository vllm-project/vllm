# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing_extensions import override

from .chat_utils.types import ChatTemplateContentFormat
from .hf import HfRenderer
from .params import ChatParams


class MiniCPMO5_5Renderer(HfRenderer):
    """Pass inline media markers to the native MiniCPM-o 5.5 template.

    Its structured content branch expects HF to expand videos into frames
    before rendering. vLLM expands the video placeholder after rendering.
    """

    @override
    def _resolve_content_format(self, params: ChatParams) -> ChatTemplateContentFormat:
        if params.chat_template is None:
            given_format = params.chat_template_content_format
            return "string" if given_format == "auto" else given_format
        return super()._resolve_content_format(params)
