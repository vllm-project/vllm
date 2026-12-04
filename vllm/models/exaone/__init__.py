# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EXAONE model family.

A new generation adds its decoder layer, binds it with `ExaoneModel` and
`ExaoneForCausalLMBase` subclasses, and exports it below. An MTP drafter
subclasses `ExaoneMTPBase` and is listed in `config.MTP_DRAFTERS`.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .exaone4 import Exaone4ForCausalLM
    from .exaone4_5 import Exaone4_5_ForConditionalGeneration
    from .exaone_moe import ExaoneMoeForCausalLM
    from .mtp import Exaone4_5_MTP, ExaoneMoeMTP

# Lazy so that resolving a text model does not import the vision stack.
_EXPORTS = {
    "Exaone4ForCausalLM": "exaone4",
    "Exaone4_5_ForConditionalGeneration": "exaone4_5",
    "ExaoneMoeForCausalLM": "exaone_moe",
    "Exaone4_5_MTP": "mtp",
    "ExaoneMoeMTP": "mtp",
}

__all__ = [
    "Exaone4ForCausalLM",
    "Exaone4_5_ForConditionalGeneration",
    "ExaoneMoeForCausalLM",
    "Exaone4_5_MTP",
    "ExaoneMoeMTP",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value
