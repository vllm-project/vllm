# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3 tool definitions must not carry their ``None`` fields into the encoder.

``ChatCompletionFunctionToolParam.model_dump()`` keeps unset fields as
``None``; the K3 checkpoint's encoder renders a missing description as
``"description": null`` instead of omitting it. Schemas under
``parameters`` are tool-author data and must be left as sent.
"""

from vllm.renderers.kimi_k3 import _drop_k3_tool_nulls


def test_tool_nulls_dropped_but_schema_untouched():
    """Dropped at the tool and function level; ``parameters`` untouched."""
    schema = {"type": "object", "properties": {"x": {"default": None}}}
    dumped = [
        {
            "type": "function",
            "function": {"name": "f", "description": None, "parameters": schema},
        }
    ]
    assert _drop_k3_tool_nulls(dumped) == [
        {"type": "function", "function": {"name": "f", "parameters": schema}}
    ]
