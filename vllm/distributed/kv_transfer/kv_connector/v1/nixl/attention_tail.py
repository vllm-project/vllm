# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared byte ranges for short, token-major attention pages."""

from collections.abc import Mapping, Sequence

# Region, offset, length and physical block-size ratio.
ByteRange = tuple[int, int, int, int]
TransferRange = tuple[int, int, ByteRange, ByteRange]


def attention_tail_variants(
    xfers: list[TransferRange],
    layers: Mapping[tuple[int, int, int], str],
    block_lens: Sequence[int],
    block_size: int,
) -> tuple[dict[int, list[TransferRange]], dict[int, dict[int, list[str]]]]:
    """Replace only full single-layer pages with rounded token-prefix ranges."""
    variants: dict[int, list[TransferRange]] = {}
    groups: dict[int, dict[int, list[str]]] = {}
    if not layers:
        return variants, groups
    for bucket in (128, 256, 512):
        if bucket >= block_size:
            continue
        short_xfers = []
        for rank, group, ours, theirs in xfers:
            local, offset, length, ratio = ours
            remote, remote_offset, remote_length, split = theirs
            layer = layers.get((remote, local, group))
            if (
                layer is not None
                and offset == remote_offset == 0
                and ratio == split == 1
                and length == remote_length == block_lens[local]
                and length % block_size == 0
            ):
                size = length // block_size * bucket
                ours, theirs = (local, 0, size, 1), (remote, 0, size, 1)
                names = groups.setdefault(rank, {}).setdefault(group, [])
                if layer not in names:
                    names.append(layer)
            short_xfers.append((rank, group, ours, theirs))
        if short_xfers != xfers:
            variants[bucket] = short_xfers
    return variants, groups
