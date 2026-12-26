# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Maintain committed verifier tail state for the native draft graph."""

from dataclasses import dataclass
from weakref import ref

import torch
from torch.nn import functional as F


@dataclass(frozen=True, eq=False)
class TargetKVStorage:
    keys: torch.Tensor
    values: torch.Tensor


@dataclass(frozen=True, eq=False)
class TargetTailPrefix:
    generation: int
    round_index: int
    length: int
    storage: TargetKVStorage
    states: tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


def _discard(runtime, sequence):
    if sequence.target_tail is not None:
        runtime._driver.decoder.drop_sequence(sequence.decoder_view)
    sequence.target_tail = None
    sequence.target_tail_disabled = True


def discard_if_missing(runtime, sequence):
    """Use the ordinary tap-reconstruction path after a missing shipment."""
    prefix = sequence.target_tail
    if prefix is not None and (
        prefix.generation != sequence.generation
        or prefix.round_index != sequence.round_index
        or prefix.length != sequence.true_taps.shape[1]
    ):
        _discard(runtime, sequence)


@torch.inference_mode()
def accept(
    runtime,
    sequence,
    capacity,
    *,
    committed,
    recurrent,
    conv_history,
    key_delta,
    value_delta,
):
    """Install one verified append after its receive event, on draft control stream."""
    if sequence.closed or sequence.active is not None or sequence.target_tail_disabled:
        return False
    previous = sequence.target_tail
    if previous is not None and previous.round_index == sequence.round_index:
        return False

    decoder = runtime._driver.decoder
    gdn = decoder.layers[0].linear_attn
    attention = decoder.layers[1].self_attn
    start = 0 if previous is None else previous.length
    next_round = 0 if previous is None else previous.round_index + 1
    if (
        type(committed) is not int
        or not start < committed <= capacity
        or sequence.round_index != next_round
        or (previous is not None and previous.generation != sequence.generation)
        or committed != sequence.true_taps.shape[1]
        or sequence.context_ids.shape != (1, committed + 1)
        or (start > 0 and committed - start > 16)
    ):
        _discard(runtime, sequence)
        return False

    kv_shape = (committed - start, attention.kv_heads, attention.dim)
    tensors = (
        (recurrent, (1, gdn.value_heads, gdn.key_dim, gdn.value_dim), torch.float32),
        (
            conv_history,
            (1, gdn.conv1d.in_channels, gdn.conv_kernel - 1),
            torch.bfloat16,
        ),
        (key_delta, kv_shape, torch.bfloat16),
        (value_delta, kv_shape, torch.bfloat16),
    )
    if any(
        not isinstance(tensor, torch.Tensor)
        or tensor.device != runtime.device
        or tensor.shape != shape
        or tensor.dtype != dtype
        or not tensor.is_contiguous()
        for tensor, shape, dtype in tensors
    ):
        _discard(runtime, sequence)
        return False

    if previous is None:
        shape = (capacity, *kv_shape[1:])
        storage = TargetKVStorage(
            key_delta.new_empty(shape), value_delta.new_empty(shape)
        )
    else:
        storage = previous.storage
    storage.keys[start:committed].copy_(key_delta)
    storage.values[start:committed].copy_(value_delta)
    # Both pinned GDN readers retain four samples. Their causal convolution
    # first reads the newest three plus the current row, so the oldest is unused.
    conv = F.pad(conv_history, (1, 0))
    prefix = TargetTailPrefix(
        sequence.generation,
        sequence.round_index,
        committed,
        storage,
        (
            (recurrent.clone(), conv),
            (storage.keys[:committed], storage.values[:committed]),
        ),
    )
    sequence.target_tail = prefix
    decoder._prefixes[id(sequence.decoder_view)] = prefix
    return True


def stage_native_prefix(bridge, snapshot):
    """Append enough K/V to the static graph, including any skipped forecasts."""
    prefix = snapshot.prefix
    if not isinstance(prefix, TargetTailPrefix):
        bridge._staged_target_tail = None
        return False

    source, length = snapshot.source, prefix.length
    if (prefix.generation, prefix.round_index) != (
        source.generation,
        source.round_index,
    ):
        raise RuntimeError("Target-tail state belongs to another native forecast round")
    staged = getattr(bridge, "_staged_target_tail", None)
    start = staged[1] if staged is not None and staged[0]() is prefix.storage else 0
    if not 0 <= start <= length <= bridge.front.hybrid_prefix_key.shape[0]:
        raise RuntimeError("Native target-tail state has an invalid append extent")

    (recurrent, conv), (keys, values) = prefix.states
    for destination, candidate in (
        (bridge.front.hybrid_recurrent, recurrent),
        (bridge.front.hybrid_conv, conv),
        (bridge.front.hybrid_prefix_key[start:length], keys[start:]),
        (bridge.front.hybrid_prefix_value[start:length], values[start:]),
    ):
        if (
            destination.shape != candidate.shape
            or destination.dtype != candidate.dtype
            or destination.device != candidate.device
        ):
            raise ValueError(
                "Target-tail tensors do not match the native graph buffers"
            )
        destination.copy_(candidate)
    if bridge.device.type == "cuda":
        for layer in prefix.states:
            for tensor in layer:
                tensor.record_stream(bridge.stream)
    bridge._staged_target_tail = (ref(prefix.storage), length)
    return True
