# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared byte ranges for short, token-major attention pages."""

from collections.abc import Mapping, Sequence

from vllm.distributed.kv_transfer.kv_connector.utils import coalesce_byte_ranges

# Region, offset, length and physical block-size ratio.
ByteRange = tuple[int, int, int, int]
TransferRange = tuple[int, int, ByteRange, ByteRange]
# Addresses, length, and (region, offset) on each side.
TransferSpan = tuple[int, int, int, tuple[int, int], tuple[int, int]]
TransferSpans = Mapping[tuple[int, int, tuple[int, int], tuple], list[TransferSpan]]


def attention_tail_variants(
    moved: TransferSpans,
    layers: Mapping[tuple[int, int, int], str],
    block_lens: Sequence[int],
    block_size: int,
) -> tuple[dict[int, list[TransferRange]], dict[int, dict[int, list[str]]]]:
    """Shorten eligible pages before coalescing contiguous byte ranges."""
    variants: dict[int, list[TransferRange]] = {}
    groups: dict[int, dict[int, list[str]]] = {}
    if not layers:
        return variants, groups
    for bucket in (128, 256, 512):
        if bucket >= block_size:
            continue
        short_xfers = []
        for (rank, group, (ratio, split), _), spans in moved.items():
            short_spans = []
            for src, dst, length, ours, theirs in spans:
                local, offset = ours
                remote, remote_offset = theirs
                layer = layers.get((remote, local, group))
                if (
                    layer is not None
                    and offset == remote_offset == 0
                    and ratio == split == 1
                    and length == block_lens[local]
                    and length % block_size == 0
                ):
                    length = length // block_size * bucket
                    names = groups.setdefault(rank, {}).setdefault(group, [])
                    if layer not in names:
                        names.append(layer)
                short_spans.append((src, dst, length, ours, theirs))
            short_xfers.extend(
                (rank, group, (*ours, length, ratio), (*theirs, length, split))
                for _, _, length, ours, theirs in coalesce_byte_ranges(short_spans)
            )
        if groups:
            variants[bucket] = short_xfers
    return variants, groups
