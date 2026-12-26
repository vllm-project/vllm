# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiMo's compact XML parameters contain verbatim string values."""

from vllm.parser.qwen3 import Qwen3Parser


class MiMoParser(Qwen3Parser):
    CONFIG_NAME = "mimo"
    TRIM_NEWLINES = False
