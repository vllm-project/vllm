# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .common.dfly import Glm5NextDFlyForCausalLM
    from .common.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration
    from .common.mtp import Glm5NextMTP

__all__ = [
    "Glm5NextDFlyForCausalLM",
    "Glm5NextForCausalLM",
    "Glm5NextForConditionalGeneration",
    "Glm5NextMTP",
]

_MODULES = {
    "Glm5NextForCausalLM": ".common.model",
    "Glm5NextForConditionalGeneration": ".common.model",
    "Glm5NextMTP": ".common.mtp",
    "Glm5NextDFlyForCausalLM": ".common.dfly",
}


def __getattr__(name: str) -> Any:
    """Load model code only when requested, keeping config-only imports light."""
    module_name = _MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    model_cls = getattr(import_module(module_name, __name__), name)
    globals()[name] = model_cls
    return model_cls
