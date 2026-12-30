# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""What specs and workers need from the canonical mappings of a worker's pages."""

from typing import NamedTuple

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalPageMapping,
)
from vllm.v1.kv_offload.config import OffloadingConfig

logger = init_logger(__name__)


class PageFragment(NamedTuple):
    """Bytes that are contiguous in both a worker's page and the canonical one."""

    local_offset: int
    canonical_offset: int
    size: int


def page_fragments(mapping: CanonicalPageMapping) -> list[PageFragment]:
    """The mapping's runs, one fragment at a time."""
    return [
        PageFragment(
            run.local_offset + i * run.local_stride,
            run.canonical_offset + i * run.canonical_stride,
            run.fragment_size,
        )
        for run in mapping.runs
        for i in range(run.num_fragments)
    ]


def validate_canonical_refs(
    config: OffloadingConfig, kv_caches: CanonicalKVCaches
) -> list[CanonicalPageMapping]:
    """Require a mapping on every ref, and portable mappings if the storage
    namespace is portable. Returns the mappings.

    Fails loudly rather than persist direct-layout bytes under a
    canonical format identity."""
    mappings: list[CanonicalPageMapping] = []
    for refs in kv_caches.group_data_refs:
        for ref in refs:
            if ref.mapping is None:
                raise RuntimeError(
                    "canonical_layout was requested but the KV cache layout "
                    "could not be certified for canonical offload (offload "
                    "workers must be exactly the TP group, and every layer "
                    "must map cleanly to a single contiguous byte span). Remove "
                    "canonical_layout from kv_connector_extra_config."
                )
            mappings.append(ref.mapping)
    all_layers_portable = all(mapping.parallelism_agnostic for mapping in mappings)
    if config.parallel.is_parallelism_agnostic and not all_layers_portable:
        # The scheduler-side storage namespace was already collapsed on
        # the static portability claim; opaque per-topology bytes must
        # not land in it.
        raise RuntimeError(
            "canonical_layout could not certify every layer as "
            "parallelism-agnostic, but the storage namespace is shared "
            "across topologies. Remove canonical_layout from "
            "kv_connector_extra_config."
        )
    logger.info(
        "Canonical KV layout enabled (all_layers_portable=%s)", all_layers_portable
    )
    return mappings


def _canonical_block_sizes(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]], num_tensors: int
) -> list[int]:
    """Canonical bytes per device block for each tensor, taken from the refs'
    mappings. Requires every ref to carry a mapping."""
    canonical_bytes_per_block = [0] * num_tensors
    for layer_refs in layer_refs_per_group:
        for ref in layer_refs:
            assert ref.mapping is not None
            canonical_bytes_per_block[ref.tensor_idx] = max(
                canonical_bytes_per_block[ref.tensor_idx],
                ref.mapping.canonical_page_size_bytes,
            )
    assert all(size > 0 for size in canonical_bytes_per_block)
    return canonical_bytes_per_block


def canonical_tensor_layout(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]],
    num_tensors: int,
    *,
    packed: bool = False,
) -> list[tuple[int, int]]:
    """Per-tensor `(row_offset, canonical_block_bytes)` within a chunk row.

    Non-packed layouts (`packed=False`) place tensors consecutively from byte 0
    in ascending `tensor_idx` order across all groups, keeping row offsets
    contiguous even when groups are disjoint. Packed layouts (`packed=True`)
    have disjoint per-layer tensors per group and reset each group to byte 0 so
    mixed-page-size groups fit within `row_stride`.
    """
    sizes = _canonical_block_sizes(layer_refs_per_group, num_tensors)
    if not packed:
        offset = 0
        result: list[tuple[int, int]] = []
        for size in sizes:
            result.append((offset, size))
            offset += size
        return result

    offsets: list[int | None] = [None] * num_tensors
    for layer_refs in layer_refs_per_group:
        group_offset = 0
        for ref in layer_refs:
            assert offsets[ref.tensor_idx] is None, (
                f"Duplicate canonical tensor {ref.tensor_idx}"
            )
            offsets[ref.tensor_idx] = group_offset
            group_offset += sizes[ref.tensor_idx]

    result = []
    for off, size in zip(offsets, sizes):
        assert off is not None
        result.append((off, size))
    return result
