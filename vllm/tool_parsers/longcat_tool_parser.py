# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser


class LongcatFlashToolParser(Hermes2ProToolParser):
    structural_tag_model = "longcat"

    tool_call_start_token = "<longcat_tool_call>"
    tool_call_end_token = "</longcat_tool_call>"
