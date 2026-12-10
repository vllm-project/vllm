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

from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from types import MappingProxyType

import torch

DRAFT_MODEL_PREFIX = "draft_model"

_layer_linear_backend: ContextVar[str | None] = ContextVar(
    "layer_linear_backend", default=None
)
_in_draft_model: ContextVar[bool] = ContextVar("in_draft_model", default=False)
_model_packed_modules: ContextVar[Mapping[str, list[str]] | None] = ContextVar(
    "model_packed_modules", default=None
)


@contextmanager
def model_packed_modules_scope(model_class: type) -> Generator[None]:
    """Let quantized fused layers built in this scope match by the shards
    `model_class` declares when their quant config has no packed modules
    mapping, as a draft model's own quant config does not."""
    token = _model_packed_modules.set(
        getattr(model_class, "packed_modules_mapping", None)
    )
    try:
        yield
    finally:
        _model_packed_modules.reset(token)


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


def _shard_mapping(
    packed_modules_mapping: Mapping[str, list[str]] | None,
) -> Mapping[str, list[str]]:
    """The shards of fused layers. An unquantized layer (None) matches by its
    own name only. A quant config without a mapping (a drafter's own) falls
    back to the mapping of the model class being built."""
    if packed_modules_mapping is None:
        return MappingProxyType({})
    return packed_modules_mapping or _model_packed_modules.get() or MappingProxyType({})


def resolve_layer_linear_backend(
    prefix: str,
    packed_modules_mapping: Mapping[str, list[str]] | None = None,
) -> str | None:
    """The backend `linear_backend_targets` sets for the layer `prefix`, or None
    if no pattern matches it.

    As with `quantization_config.targets`, a pattern on a fused layer's name
    wins. Otherwise every shard (from `packed_modules_mapping`, the layer's
    quant config mapping, None for an unquantized layer) must match exactly one
    pattern, and all shards the same backend.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.model_executor.layers.quantization.utils.config_utils import (
        find_matching_patterns,
    )

    config = get_current_vllm_config_or_none()
    targets = config.kernel_config.linear_backend_targets if config else None
    if not targets:
        return None
    name = matching_name(prefix)
    per_shard = find_matching_patterns(
        name,
        targets,
        _shard_mapping(packed_modules_mapping),
        use_fnmatch=True,
    )
    if all(not matches for matches in per_shard):
        return None
    if any(len(matches) > 1 for matches in per_shard):
        raise ValueError(
            f"Layer {name} matches more than one linear_backend_targets "
            f"pattern: {per_shard}. Each layer may match at most one."
        )
    if any(not matches for matches in per_shard):
        raise ValueError(
            f"Only some shards of the fused layer {name} match a "
            f"linear_backend_targets pattern: {per_shard}. Match all of them "
            "or the fused name."
        )
    backends = {targets[next(iter(matches))] for matches in per_shard}
    if len(backends) > 1:
        raise ValueError(
            f"The shards of the fused layer {name} match linear_backend_targets "
            f"patterns with different backends: {per_shard}."
        )
    return backends.pop()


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
