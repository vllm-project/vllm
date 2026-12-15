# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from collections.abc import Callable
from functools import wraps
from typing import Any

import torch

from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.utils.torch_utils import _resolve_layer_name

_fallback_waited_single_connectors: set[tuple[int, int, str]] = set()
_last_fallback_meta_id: int = -1


def _is_capturing_cudagraph() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _active_v1_connector(
    *, require_forward_ctx: bool = True, indexer_only: bool = False
) -> Any | None:
    if (
        not has_kv_transfer_group()
        or not is_v1_kv_transfer_group()
        or (require_forward_ctx and not is_forward_context_available())
        or _is_capturing_cudagraph()
    ):
        return None
    connector = get_kv_transfer_group()
    if not connector.has_connector_metadata():
        return None
    if indexer_only and not connector.supports_indexer_kv_hooks:
        return None
    return connector


def _get_layer_context(
    layer_name: str,
) -> tuple[Any, torch.Tensor | None, torch.Tensor | None]:
    fc = get_forward_context()
    raw_meta = fc.attn_metadata
    meta: Any
    if isinstance(raw_meta, dict):
        meta = raw_meta.get(layer_name)
    elif isinstance(raw_meta, list) and raw_meta and isinstance(raw_meta[0], dict):
        meta = raw_meta[0].get(layer_name)
    else:
        meta = raw_meta
    mod = (fc.no_compile_layers or {}).get(layer_name)
    cache = getattr(mod, "kv_cache", None) if mod is not None else None
    if isinstance(cache, list | tuple):
        cache = cache[0] if cache else None
    slots = (
        fc.slot_mapping.get(layer_name) if isinstance(fc.slot_mapping, dict) else None
    )
    if slots is None and meta is not None:
        slots = getattr(meta, "slot_mapping", None)
    return meta, cache if isinstance(cache, torch.Tensor) else None, slots


def _extract_layer_name(
    args: tuple[Any, ...], kwargs: dict[str, Any], idx: int
) -> str | None:
    raw = args[idx] if idx < len(args) else kwargs.get("layer_name")
    return None if raw is None else _resolve_layer_name(raw)


def _targets_for_hook(connector: Any, *, indexer_only: bool) -> tuple[Any, ...]:
    subs = getattr(connector, "sub_connectors", None)
    if subs is not None and indexer_only:
        return tuple(c for c in subs if c.supports_indexer_kv_hooks)
    return (connector,)


def _fallback_key(connector: Any, layer_name: str) -> tuple[int, int, str]:
    global _last_fallback_meta_id
    meta_id = id(getattr(connector, "_connector_metadata", None))
    if meta_id != _last_fallback_meta_id:
        _fallback_waited_single_connectors.clear()
        _last_fallback_meta_id = meta_id
    return (id(connector), meta_id, layer_name)


def maybe_wait_kv_layer_write(
    layer_name: str,
    *,
    fallback_to_load: bool = False,
    indexer_only: bool = False,
) -> None:
    """Imperative pre-write hook for direct-call / non-custom-op KV writers."""
    connector = _active_v1_connector(indexer_only=indexer_only)
    if connector is None:
        return
    attn_metadata, _, eff_slots = _get_layer_context(layer_name)
    if attn_metadata is None or eff_slots is None:
        return
    for target in _targets_for_hook(connector, indexer_only=indexer_only):
        if target.supports_split_kv_write_hook:
            target.wait_for_layer_write(layer_name)
        elif fallback_to_load:
            key = _fallback_key(target, layer_name)
            if key not in _fallback_waited_single_connectors:
                _fallback_waited_single_connectors.add(key)
                target.wait_for_layer_load(layer_name)


def maybe_save_kv_layer_write(
    layer_name: str,
    kv_cache: torch.Tensor | None = None,
    *,
    indexer_only: bool = False,
) -> None:
    """Imperative post-write hook for direct-call / non-custom-op KV writers."""
    connector = _active_v1_connector(indexer_only=indexer_only)
    if connector is None or not connector.supports_split_kv_write_hook:
        return
    attn_metadata, ctx_cache, eff_slots = _get_layer_context(layer_name)
    cache = kv_cache if kv_cache is not None else ctx_cache
    if (
        attn_metadata is None
        or eff_slots is None
        or cache is None
        or cache.numel() == 0
    ):
        return
    for target in _targets_for_hook(connector, indexer_only=indexer_only):
        if target.supports_split_kv_write_hook:
            target.save_kv_layer_write(layer_name, cache, attn_metadata)


def maybe_wait_kv_layer_load(layer_name: str, *, indexer_only: bool = False) -> None:
    """Imperative pre-attention load wait hook."""
    connector = _active_v1_connector(indexer_only=indexer_only)
    if connector is None:
        return
    attn_metadata, _, _ = _get_layer_context(layer_name)
    if attn_metadata is None:
        return
    for target in _targets_for_hook(connector, indexer_only=indexer_only):
        key = _fallback_key(target, layer_name)
        if key in _fallback_waited_single_connectors:
            _fallback_waited_single_connectors.discard(key)
            continue
        target.wait_for_layer_load(layer_name)


def maybe_save_kv_layer(
    layer_name: str,
    kv_cache: torch.Tensor | None = None,
    *,
    indexer_only: bool = False,
) -> None:
    """Imperative post-attention save hook."""
    connector = _active_v1_connector(indexer_only=indexer_only)
    if connector is None:
        return
    attn_metadata, ctx_cache, _ = _get_layer_context(layer_name)
    cache = kv_cache if kv_cache is not None else ctx_cache
    if attn_metadata is None or cache is None or cache.numel() == 0:
        return
    for target in _targets_for_hook(connector, indexer_only=indexer_only):
        _fallback_waited_single_connectors.discard(_fallback_key(target, layer_name))
        target.save_kv_layer(layer_name, cache, attn_metadata)


def maybe_notify_indexer_topk_ready(
    indexer_layer_name: str,
    topk_indices: torch.Tensor,
    attn_metadata: object | None = None,
) -> None:
    """Imperative notification hook fired when a sparse indexer finishes Top-K."""
    connector = _active_v1_connector(indexer_only=True)
    if connector is None:
        return
    for target in _targets_for_hook(connector, indexer_only=True):
        target.on_indexer_topk_ready(indexer_layer_name, topk_indices, attn_metadata)


def maybe_transfer_kv_write(func: Callable) -> Callable:
    """Fence slot-reuse / partial-tail restores before writing new KV slots and
    trigger early async KV save immediately after write when supported.
    """
    param_names = list(inspect.signature(func).parameters.keys())
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        connector = _active_v1_connector(require_forward_ctx=False)
        if connector is None or not connector.supports_split_kv_write_hook:
            return func(*args, **kwargs)
        layer_name = _extract_layer_name(args, kwargs, layer_name_index)
        if layer_name is None or not is_forward_context_available():
            return func(*args, **kwargs)
        attn_metadata, kv_cache, slot_mapping = _get_layer_context(layer_name)
        if attn_metadata is None or slot_mapping is None:
            return func(*args, **kwargs)
        connector.wait_for_layer_write(layer_name)
        result = func(*args, **kwargs)
        if kv_cache is not None and kv_cache.numel() > 0:
            connector.save_kv_layer_write(layer_name, kv_cache, attn_metadata)
        return result

    return wrapper


def maybe_transfer_kv_layer(func: Callable) -> Callable:
    """Decorator that handles KV layer transfer prior and after execution of
    an attention layer, if enabled. Otherwise, the wrapper is a no-op.
    """
    param_names = list(inspect.signature(func).parameters.keys())
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        connector = _active_v1_connector(require_forward_ctx=False)
        if connector is None:
            return func(*args, **kwargs)
        layer_name = _extract_layer_name(args, kwargs, layer_name_index)
        if layer_name is None or not is_forward_context_available():
            return func(*args, **kwargs)
        attn_metadata, kv_cache, _ = _get_layer_context(layer_name)
        if attn_metadata is None:
            return func(*args, **kwargs)
        connector.wait_for_layer_load(layer_name)
        result = func(*args, **kwargs)
        if kv_cache is not None:
            connector.save_kv_layer(layer_name, kv_cache, attn_metadata)
        return result

    return wrapper
