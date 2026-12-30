# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rendering of NIXL backend parameter strings, shared by the NIXL-backed tiers."""

from typing import Any


def to_nixl_param(value: Any) -> str:
    """Render a config value as a NIXL backend param string.

    Booleans (and their string spellings) map to the lowercase form NIXL
    expects.
    """
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, str) and value.lower() in ("true", "false"):
        return value.lower()
    return str(value)
