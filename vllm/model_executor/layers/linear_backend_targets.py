# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer linear backends from `kernel_config.linear_backend_targets`.

A layer resolves its pattern once, from its name, when it is built, and keeps
the result in `linear_backend_override`. While its quant method is built and
while its weights are created or processed, `layer_linear_backend_scope` makes
that value the one `_get_linear_backend` returns, ahead of
`linear_backend_per_quant` and `linear_backend`.

Draft model layers are matched under a `draft_model.` prefix, so a pattern can
tell them apart from target layers of the same name.
"""

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar

import torch

DRAFT_MODEL_PREFIX = "draft_model"

_layer_linear_backend: ContextVar[str | None] = ContextVar(
    "layer_linear_backend", default=None
)
_in_draft_model: ContextVar[bool] = ContextVar("in_draft_model", default=False)


@contextmanager
def draft_model_scope() -> Generator[None]:
    """Match the layers built or processed in this scope as draft layers."""
    token = _in_draft_model.set(True)
    try:
        yield
    finally:
        _in_draft_model.reset(token)


def matching_name(prefix: str) -> str:
    """The name `linear_backend_targets` patterns are matched against: the
    layer prefix, under `draft_model.` (once) for draft layers."""
    if not _in_draft_model.get():
        return prefix
    if prefix.startswith(DRAFT_MODEL_PREFIX + "."):
        return prefix
    # An unnamed draft layer is `draft_model.`, which `draft_model.*` matches.
    return f"{DRAFT_MODEL_PREFIX}.{prefix}"


def resolve_layer_linear_backend(prefix: str) -> str | None:
    """The backend `linear_backend_targets` sets for the layer `prefix`, or None
    if no pattern matches it. A fused layer matches by its own name."""
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        is_equal_or_regex_match,
    )

    config = get_current_vllm_config_or_none()
    targets = config.kernel_config.linear_backend_targets if config else None
    if not targets:
        return None
    name = matching_name(prefix)
    matches = [p for p in targets if is_equal_or_regex_match(name, p, use_fnmatch=True)]
    if len(matches) > 1:
        raise ValueError(
            f"Layer {name} matches more than one linear_backend_targets "
            f"pattern: {matches}. Each layer may match at most one."
        )
    return targets[matches[0]] if matches else None


@contextmanager
def linear_backend_scope(backend: str | None) -> Generator[None]:
    """Make `backend` (None: no pattern) the current layer's pattern backend."""
    token = _layer_linear_backend.set(backend)
    try:
        yield
    finally:
        _layer_linear_backend.reset(token)


def layer_linear_backend_scope(
    layer: torch.nn.Module | None,
) -> AbstractContextManager[None]:
    """Make `layer`'s pattern backend (None: no pattern) the current one."""
    return linear_backend_scope(getattr(layer, "linear_backend_override", None))


def current_layer_linear_backend() -> str | None:
    """The pattern backend of the layer in scope, or None."""
    return _layer_linear_backend.get()
