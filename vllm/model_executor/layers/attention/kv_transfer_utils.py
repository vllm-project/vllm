# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from collections.abc import Callable
from functools import wraps

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsKVSourceTransfer
from vllm.utils.torch_utils import _resolve_layer_name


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
        if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
            return func(*args, **kwargs)

        layer_name = _resolve_layer_name(args[layer_name_index])

        # Extract attention context (metadata, layer, kv_cache, layer_slot_mapping)
        attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
        connector = get_kv_transfer_group()
        if attn_metadata is None or not connector.has_connector_metadata():
            return func(*args, **kwargs)

        # Wait for KV layer on entry
        connector.wait_for_layer_load(layer_name)

        # Execute the function
        result = func(*args, **kwargs)

        # Save KV cache layer on exit
        connector.save_kv_layer(layer_name, kv_cache, attn_metadata)

        return result

    return wrapper


def maybe_transfer_kv_source(layer_name: str, *, save: bool) -> None:
    """Use the V1 interface when the cache is accessed outside an attention op."""
    if not has_kv_transfer_group():
        return
    connector = get_kv_transfer_group()
    # Only opted-in directions may introduce a break. Check step metadata
    # inside the break, since capture itself runs without a live batch.
    if isinstance(connector, SupportsKVSourceTransfer):
        enabled = connector.save_kv_at_source if save else connector.load_kv_at_source
        if enabled:
            _transfer_kv_source(layer_name, save)


@eager_break_during_capture
def _transfer_kv_source(layer_name: str, save: bool) -> None:
    from vllm.model_executor.layers.attention.attention import get_attention_context

    if not is_v1_kv_transfer_group():
        return
    connector = get_kv_transfer_group()
    if not isinstance(connector, SupportsKVSourceTransfer):
        return
    if not connector.has_connector_metadata():
        return
    if not save and connector.load_kv_at_source:
        connector.wait_for_layer_load(layer_name)
    elif save and connector.save_kv_at_source:
        metadata, _, cache, _ = get_attention_context(layer_name)
        if metadata is not None:
            connector.save_kv_layer(layer_name, cache, metadata)
