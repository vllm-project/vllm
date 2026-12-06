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
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    is_forward_context_available,
)
from vllm.utils.torch_utils import _resolve_layer_name


def _is_capturing_cudagraph() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _lookup_layer_attn_metadata(fwd_ctx: ForwardContext, layer_name: str) -> Any:
    attn_metadata = fwd_ctx.attn_metadata
    md_dict: dict[str, Any] | None = None
    if isinstance(attn_metadata, dict):
        md_dict = attn_metadata
    elif (
        isinstance(attn_metadata, list)
        and attn_metadata
        and isinstance(attn_metadata[0], dict)
    ):
        md_dict = attn_metadata[0]
    if md_dict is None:
        return None
    md = md_dict.get(layer_name)
    # Step5SparseSummaryMetadataBuilder.build() intentionally returns None while
    # registering the `.sparse_summary_cache` key in `attn_metadata`; fall back
    # to the parent attention layer's metadata so KV transfer hooks stay active.
    if (
        md is None
        and layer_name.endswith(".sparse_summary_cache")
        and layer_name in md_dict
    ):
        md = md_dict.get(layer_name.removesuffix(".sparse_summary_cache"))
    return md


def _resolve_active_v1_layer_transfer(
    layer_name: str,
) -> tuple[Any, ForwardContext, Any] | None:
    if (
        not has_kv_transfer_group()
        or not is_v1_kv_transfer_group()
        or _is_capturing_cudagraph()
    ):
        return None
    connector = get_kv_transfer_group()
    if not connector.has_connector_metadata() or not is_forward_context_available():
        return None
    fwd_ctx = get_forward_context()
    layer_md = _lookup_layer_attn_metadata(fwd_ctx, layer_name)
    if layer_md is None:
        return None
    return connector, fwd_ctx, layer_md


def _unwrap_layer_kv_cache(
    fwd_ctx: ForwardContext,
    layer_name: str,
    kv_cache: torch.Tensor | None,
) -> torch.Tensor | None:
    if kv_cache is None:
        layer_obj = fwd_ctx.no_compile_layers.get(layer_name)
        if layer_obj is not None:
            kv_cache = getattr(layer_obj, "kv_cache", None)
    if isinstance(kv_cache, list):
        if not kv_cache:
            return None
        ve_idx = int(getattr(fwd_ctx, "virtual_engine", 0))
        if not (0 <= ve_idx < len(kv_cache)):
            return None
        kv_cache = kv_cache[ve_idx]
    if kv_cache is None or kv_cache.numel() == 0:
        return None
    return kv_cache


def maybe_wait_kv_layer_load(layer_name: str) -> None:
    """Wait for a layer's async KV load when a V1 KVConnector is active."""
    resolved = _resolve_active_v1_layer_transfer(layer_name)
    if resolved is None:
        return
    connector, fwd_ctx, _ = resolved
    waited: set[str] | None = getattr(fwd_ctx, "_fallback_waited_kv_layers", None)
    if waited is not None and layer_name in waited:
        waited.discard(layer_name)
        return
    connector.wait_for_layer_load(layer_name)


def maybe_wait_kv_layer_write(
    layer_name: str, *, fallback_to_load: bool = False
) -> None:
    """Fence room reuse / partial boundary before writing `layer_name`'s new KV slots.

    When `fallback_to_load=True` (for fused custom layers such as DeepSeek-V3.2 /
    DeepSeek-V4 / MiniMax-M3/M4), connectors that do not opt into
    `supports_split_kv_write_hook` fall back to `wait_for_layer_load(layer_name)`
    before KV write.
    """
    resolved = _resolve_active_v1_layer_transfer(layer_name)
    if resolved is None:
        return
    connector, fwd_ctx, _ = resolved
    if getattr(connector, "supports_split_kv_write_hook", False):
        connector.wait_for_layer_write(layer_name, fallback_to_load=fallback_to_load)
    elif fallback_to_load:
        waited: set[str] | None = getattr(fwd_ctx, "_fallback_waited_kv_layers", None)
        if waited is None:
            waited = set()
            fwd_ctx._fallback_waited_kv_layers = waited  # type: ignore[attr-defined]
        waited.add(layer_name)
        connector.wait_for_layer_load(layer_name)


def maybe_wait_kv_layer_load_after_write(layer_name: str) -> None:
    """Wait for `layer_name`'s H2D load after write ONLY when split write hooks are
    active.
    """
    resolved = _resolve_active_v1_layer_transfer(layer_name)
    if resolved is None:
        return
    connector, _, _ = resolved
    if not getattr(connector, "supports_split_kv_write_hook", False):
        return
    after_write_fn = getattr(connector, "wait_for_layer_load_after_write", None)
    if callable(after_write_fn):
        after_write_fn(layer_name)
    else:
        connector.wait_for_layer_load(layer_name)


def maybe_save_kv_layer_write(
    layer_name: str,
    kv_cache: torch.Tensor | None = None,
) -> None:
    """Trigger early async KV save right after `layer_name` writes new KV."""
    resolved = _resolve_active_v1_layer_transfer(layer_name)
    if resolved is None:
        return
    connector, fwd_ctx, layer_md = resolved
    resolved_cache = _unwrap_layer_kv_cache(fwd_ctx, layer_name, kv_cache)
    if resolved_cache is None:
        return
    save_fn = getattr(connector, "save_kv_layer_write", None)
    if callable(save_fn):
        save_fn(layer_name, resolved_cache, layer_md)


def maybe_notify_indexer_topk_ready(
    indexer_layer_name: str,
    topk_indices: torch.Tensor | None,
    *,
    head_major: bool = False,
) -> None:
    """Hook ②: notify active V1 connector when a sparse indexer writes `topk_indices`.

    Callers may pass either `shardq_rows` or `hidden_states` row-sliced tensors;
    connectors must truncate against `attn_metadata.prefill.shardq_gather_indices`
    when active.
    """
    if (
        topk_indices is None
        or topk_indices.numel() == 0
        or not has_kv_transfer_group()
        or not is_v1_kv_transfer_group()
        or _is_capturing_cudagraph()
    ):
        return
    connector = get_kv_transfer_group()
    if not connector.has_connector_metadata():
        return
    hook = getattr(connector, "on_indexer_topk_ready", None)
    if not callable(hook):
        return
    layer_md = (
        _lookup_layer_attn_metadata(get_forward_context(), indexer_layer_name)
        if is_forward_context_available()
        else None
    )
    hook(
        indexer_layer_name,
        topk_indices,
        layer_md,
        head_major=head_major,
    )


def maybe_save_kv_layer(
    layer_name: str,
    kv_cache: torch.Tensor | None = None,
) -> None:
    """Trigger async KV save for `layer_name` when a V1 KVConnector is active."""
    resolved = _resolve_active_v1_layer_transfer(layer_name)
    if resolved is None:
        return
    connector, fwd_ctx, layer_md = resolved
    resolved_cache = _unwrap_layer_kv_cache(fwd_ctx, layer_name, kv_cache)
    if resolved_cache is None:
        return
    waited = getattr(fwd_ctx, "_fallback_waited_kv_layers", None)
    if waited is not None:
        waited.discard(layer_name)
    connector.save_kv_layer(layer_name, resolved_cache, layer_md)


def maybe_transfer_kv_write(func: Callable) -> Callable:
    """Decorator fencing slot-reuse/partial writes and launching early D2H around KV
    updates.
    """
    from vllm.model_executor.layers.attention.attention import get_attention_context

    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        if (
            not has_kv_transfer_group()
            or not is_v1_kv_transfer_group()
            or _is_capturing_cudagraph()
        ):
            return func(*args, **kwargs)

        raw_name = (
            args[layer_name_index]
            if layer_name_index < len(args)
            else kwargs["layer_name"]
        )
        layer_name = _resolve_layer_name(raw_name)
        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            layer_name
        )
        connector = get_kv_transfer_group()
        if (
            attn_metadata is None
            or layer_slot_mapping is None
            or not connector.has_connector_metadata()
            or not getattr(connector, "supports_split_kv_write_hook", False)
        ):
            return func(*args, **kwargs)

        wait_fn = getattr(connector, "wait_for_layer_write", None)
        if callable(wait_fn):
            wait_fn(layer_name, fallback_to_load=False)
        result = func(*args, **kwargs)
        save_fn = getattr(connector, "save_kv_layer_write", None)
        if callable(save_fn) and kv_cache is not None and kv_cache.numel() > 0:
            save_fn(layer_name, kv_cache, attn_metadata)
        return result

    return wrapper


def maybe_transfer_kv_layer(func: Callable) -> Callable:
    """Decorator that handles KV layer transfer prior and after execution of
    an attention layer, if enabled. Otherwise, the wrapper is a no-op.

    On entry: waits for the KV layer from the connector.
    On exit: saves the KV layer to the connector.
    """
    # Import at runtime to avoid circular dependency
    from vllm.model_executor.layers.attention.attention import get_attention_context

    # Inspect the signature ONCE when the decorator is applied.
    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())

    # Find the index of 'layer_name' parameter.
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        if (
            not has_kv_transfer_group()
            or not is_v1_kv_transfer_group()
            or _is_capturing_cudagraph()
        ):
            return func(*args, **kwargs)

        raw_layer_name = (
            args[layer_name_index]
            if layer_name_index < len(args)
            else kwargs.get("layer_name")
        )
        if raw_layer_name is None:
            return func(*args, **kwargs)
        layer_name = _resolve_layer_name(raw_layer_name)

        # Extract attention context (metadata, layer, kv_cache, layer_slot_mapping)
        attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
        connector = get_kv_transfer_group()
        if attn_metadata is None or not connector.has_connector_metadata():
            return func(*args, **kwargs)

        # Wait for KV layer on entry unless an outer pre-write fallback already waited
        waited = (
            getattr(get_forward_context(), "_fallback_waited_kv_layers", None)
            if is_forward_context_available()
            else None
        )
        if waited is not None and layer_name in waited:
            waited.discard(layer_name)
        else:
            connector.wait_for_layer_load(layer_name)

        # Execute the function
        result = func(*args, **kwargs)

        # Save KV cache layer on exit
        connector.save_kv_layer(layer_name, kv_cache, attn_metadata)

        return result

    return wrapper
