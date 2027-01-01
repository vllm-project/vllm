# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Compatibility entry point for the Muse Glimmer tool parser."""

from vllm.tool_parsers.muse_tool_parser import MuseToolParser


class MuseGlimmerToolParser(MuseToolParser):
    # Glimmer keeps legacy decoding: parameter values are JSON-decoded
    # (a JSON-encoded string loses its quotes, a numeric string becomes a
    # number), exactly as the buffered path always did. Streaming string
    # fragments verbatim would silently change what tools receive, so
    # only the tool name streams incrementally; string parameters are
    # buffered until complete and decoded on completion.
    _preserve_string_parameters = False
    _reasoning_recipients = ("self",)
    _content_recipients = (None, "user", "commentary")
    _non_tool_recipients = ("self", "user", "commentary")
