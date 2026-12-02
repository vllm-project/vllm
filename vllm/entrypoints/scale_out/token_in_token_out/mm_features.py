# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for render-time multimodal feature extraction and generate input."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import cast

import torch

from vllm.entrypoints.generate.base.protocol import MMPayload
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
    encode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    MediaFragment,
    MMTensorReference,
    MultiModalFeatures,
    PlaceholderRangeInfo,
)
from vllm.inputs import (
    EngineInput,
    MultiModalHashes,
    MultiModalInput,
    MultiModalPlaceholders,
)
from vllm.multimodal.inputs import (
    MultiModalKwargsItem,
    MultiModalKwargsOptionalItems,
    PlaceholderRange,
)


def assemble_media_fragments(
    token_ids: Sequence[int],
    anchors: Sequence[tuple[int, int]],
    fragments: Sequence[MediaFragment],
) -> tuple[list[int], MultiModalFeatures]:
    """Replace ordered half-open anchor spans without reprocessing media."""
    by_index = {fragment.media_index: fragment for fragment in fragments}
    if len(fragments) != len(anchors) or by_index.keys() != set(range(len(anchors))):
        raise ValueError("Expected one EPD fragment per media anchor")

    result: list[int] = []
    positions: dict[str, list[PlaceholderRangeInfo]] = {}
    hashes: dict[str, list[str]] = {}
    metadata: dict[str, list[str | None]] = {}
    cursor = 0
    for index, (start, end) in enumerate(anchors):
        if not cursor <= start < end <= len(token_ids):
            raise ValueError("Invalid or overlapping EPD media anchor")
        result.extend(token_ids[cursor:start])
        fragment = by_index[index]
        features = fragment.features
        assert features.mm_metadata is not None
        for modality, ranges in features.mm_placeholders.items():
            positions.setdefault(modality, []).extend(
                p.model_copy(update={"offset": len(result) + p.offset}) for p in ranges
            )
            hashes.setdefault(modality, []).extend(features.mm_hashes[modality])
            metadata.setdefault(modality, []).extend(features.mm_metadata[modality])
        result.extend(fragment.token_ids)
        cursor = end
    result.extend(token_ids[cursor:])
    return result, MultiModalFeatures(
        mm_hashes=hashes, mm_placeholders=positions, mm_metadata=metadata
    )


def find_image_anchors(
    token_ids: list[int], fragments: Sequence[MediaFragment]
) -> list[tuple[int, int]]:
    anchor = fragments[0].anchor_token_ids
    if any(fragment.anchor_token_ids != anchor for fragment in fragments):
        raise ValueError("Encoder shards disagree on the EPD image anchor")
    anchors = []
    i = 0
    while i <= len(token_ids) - len(anchor):
        if token_ids[i] == anchor[0] and token_ids[i : i + len(anchor)] == anchor:
            anchors.append((i, i + len(anchor)))
            i += len(anchor)
        else:
            i += 1
    return anchors


def split_image_fragments(
    engine_input: EngineInput,
    anchor: list[int],
    indices: Sequence[int],
    metadata_fields_for: Callable[[str], Collection[str]],
) -> list[MediaFragment]:
    features = extract_mm_features(
        engine_input, metadata_fields_for=metadata_fields_for, mm_payload="metadata"
    )
    if not features or set(features.mm_hashes) != {"image"}:
        raise ValueError("Expected only EPD image features")
    assert features.mm_metadata is not None
    tokens = cast(MultiModalInput, engine_input)["prompt_token_ids"]
    fragments = []
    cursor = 0
    for index, span, mm_hash, metadata in zip(
        indices,
        features.mm_placeholders["image"],
        features.mm_hashes["image"],
        features.mm_metadata["image"],
        strict=True,
    ):
        end = span.offset + span.length
        if span.offset != cursor or end > len(tokens):
            raise ValueError("Encoder output is not a contiguous image fragment")
        fragments.append(
            MediaFragment(
                media_index=index,
                anchor_token_ids=anchor,
                token_ids=tokens[cursor:end],
                features=MultiModalFeatures(
                    mm_hashes={"image": [mm_hash]},
                    mm_placeholders={"image": [span.model_copy(update={"offset": 0})]},
                    mm_metadata={"image": [metadata]},
                ),
            )
        )
        cursor = end
    if cursor != len(tokens):
        raise ValueError("Encoder returned tokens outside EPD image fragments")
    return fragments


def merge_mm_kwargs_items(
    kwargs_item: MultiModalKwargsItem | None,
    metadata_item: MultiModalKwargsItem | None,
) -> MultiModalKwargsItem | None:
    """Merge full multimodal data with its metadata-only counterpart."""
    if kwargs_item is None:
        return metadata_item
    if metadata_item is None:
        return kwargs_item
    return MultiModalKwargsItem({**kwargs_item, **metadata_item})


def _encode_metadata_items(
    items: Sequence[MultiModalKwargsItem | None],
    *,
    declared: Collection[str],
) -> list[str | None]:
    """Serialize placeholder-metadata and `keep_on_cpu` fields per item."""
    metadata_items: list[str | None] = []
    for item in items:
        if item is None:
            metadata_items.append(None)
            continue

        metadata_item = MultiModalKwargsItem(
            {
                key: elem
                for key, elem in item.items()
                if elem.field.keep_on_cpu or key in declared
            }
        )
        metadata_items.append(
            encode_mm_kwargs_item(metadata_item) if metadata_item else None
        )
    return metadata_items


def _encode_mm_metadata(
    raw_mm_kwargs: MultiModalKwargsOptionalItems,
    *,
    metadata_fields_for: Callable[[str], Collection[str]] | None = None,
) -> dict[str, list[str | None]] | None:
    """Serialize metadata-only subsets, or `None` if a modality has none."""
    metadata_by_modality: dict[str, list[str | None]] = {}

    for modality, items in raw_mm_kwargs.items():
        declared = (
            set(metadata_fields_for(modality))
            if metadata_fields_for is not None
            else set()
        )
        metadata_items = _encode_metadata_items(items, declared=declared)
        if not any(item is not None for item in metadata_items):
            return None
        metadata_by_modality[modality] = metadata_items

    return metadata_by_modality


def mm_kwargs_from_features(
    features: MultiModalFeatures,
    *,
    reference_loader: (
        Callable[[str, MMTensorReference], MultiModalKwargsItem] | None
    ) = None,
) -> dict[str, list[MultiModalKwargsItem | None]]:
    """Deserialize `features` into per-modality kwargs for `mm_input`.

    `reference_loader(modality, reference)` loads each `kwargs_refs` item.
    """
    mm_kwargs: dict[str, list[MultiModalKwargsItem | None]] = {}
    kwargs_data = features.kwargs_data or {}
    kwargs_refs = features.kwargs_refs or {}
    mm_metadata = features.mm_metadata or {}
    for modality, hashes in features.mm_hashes.items():
        n = len(hashes)
        kwargs_items: list[MultiModalKwargsItem | None] = []
        for item, ref in zip(
            kwargs_data.get(modality, [None] * n),
            kwargs_refs.get(modality, [None] * n),
            strict=True,
        ):
            if item is not None:
                kwargs_items.append(decode_mm_kwargs_item(item))
            elif ref is not None:
                if reference_loader is None:
                    raise ValueError("kwargs_refs require a reference loader")
                kwargs_items.append(reference_loader(modality, ref))
            else:
                kwargs_items.append(None)
        metadata_items = [
            decode_mm_kwargs_item(item) if item is not None else None
            for item in mm_metadata.get(modality, [None] * n)
        ]
        # A referenced item was validated against the model as loaded, so
        # metadata may only repeat its fields, and the loaded item is kept
        # as is (element equality doesn't compare field settings).
        refs = kwargs_refs.get(modality, [None] * n)
        for i, (ref, kwargs_item, metadata_item) in enumerate(
            zip(refs, kwargs_items, metadata_items)
        ):
            if ref is None or kwargs_item is None or metadata_item is None:
                continue
            for key, elem in metadata_item.items():
                if kwargs_item.get(key) != elem:
                    raise ValueError(
                        f"mm_metadata field {key!r} of {modality} item {i} "
                        "doesn't match its kwargs_refs object"
                    )
        mm_kwargs[modality] = [
            kwargs_item
            if ref is not None
            else merge_mm_kwargs_items(kwargs_item, metadata_item)
            for ref, kwargs_item, metadata_item in zip(
                refs, kwargs_items, metadata_items, strict=True
            )
        ]
    return mm_kwargs


def rebuild_mm_placeholders(
    mm_placeholders: Mapping[str, list[PlaceholderRangeInfo]],
) -> dict[str, list[PlaceholderRange]]:
    """Inverse of `placeholder_ranges_from_engine_input`."""
    return {
        modality: [
            PlaceholderRange(
                offset=p.offset,
                length=p.length,
                is_embed=None
                if p.is_embed is None
                else torch.tensor(p.is_embed, dtype=torch.bool),
            )
            for p in ranges
        ]
        for modality, ranges in mm_placeholders.items()
    }


def placeholder_ranges_from_engine_input(
    engine_input: EngineInput,
) -> dict[str, list[PlaceholderRangeInfo]] | None:
    """Return per-modality placeholder ranges, or `None` for text-only prompts."""
    if engine_input.get("type") != "multimodal":
        return None

    raw_placeholders: MultiModalPlaceholders = cast(MultiModalInput, engine_input)[
        "mm_placeholders"
    ]
    return {
        modality: [
            PlaceholderRangeInfo(
                offset=p.offset,
                length=p.length,
                is_embed=None if p.is_embed is None else p.is_embed.tolist(),
            )
            for p in ranges
        ]
        for modality, ranges in raw_placeholders.items()
    }


def mm_hashes_from_engine_input(
    engine_input: EngineInput,
) -> dict[str, list[str]] | None:
    """Return per-modality processor cache keys, or `None` for text-only prompts."""
    if engine_input.get("type") != "multimodal":
        return None

    mm_hashes: MultiModalHashes = cast(MultiModalInput, engine_input)["mm_hashes"]
    return {modality: list(hashes) for modality, hashes in mm_hashes.items()}


def extract_mm_features(
    engine_input: EngineInput,
    *,
    metadata_fields_for: Callable[[str], Collection[str]] | None = None,
    mm_payload: MMPayload = "tensors",
) -> MultiModalFeatures | None:
    """Extract multimodal features from a rendered engine prompt.

    Returns `None` for text-only prompts. `mm_metadata` keeps the
    intersection of processed kwargs that prefill needs after EC transfer:
    fields declared as embedding metadata, plus fields marked
    `keep_on_cpu` (for example M-RoPE grid dims). It is `None` if any
    modality has no such fields. `mm_payload="metadata"` omits `kwargs_data`
    and `mm_payload="none"` omits both.
    """
    if engine_input.get("type") != "multimodal":
        return None

    mm_engine_input = cast(MultiModalInput, engine_input)
    mm_hashes: MultiModalHashes = mm_engine_input["mm_hashes"]
    mm_placeholders = placeholder_ranges_from_engine_input(engine_input)
    assert mm_placeholders is not None

    kwargs_data: dict[str, list[str | None]] | None = None
    mm_metadata: dict[str, list[str | None]] | None = None
    raw_mm_kwargs = mm_engine_input.get("mm_kwargs")
    if raw_mm_kwargs and mm_payload != "none":
        mm_metadata = _encode_mm_metadata(
            raw_mm_kwargs,
            metadata_fields_for=metadata_fields_for,
        )
        if mm_payload == "metadata" and mm_metadata is None:
            raise ValueError(
                "mm_payload='metadata' requires metadata for every modality "
                "in the request. Render with mm_payload='tensors' instead."
            )
        if mm_payload == "tensors":
            kwargs_data = {
                modality: [
                    encode_mm_kwargs_item(item) if item is not None else None
                    for item in items
                ]
                for modality, items in raw_mm_kwargs.items()
            }

    return MultiModalFeatures(
        mm_hashes=mm_hashes,
        mm_placeholders=mm_placeholders,
        kwargs_data=kwargs_data,
        mm_metadata=mm_metadata,
    )
