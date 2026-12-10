# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Helpers for render-time multimodal feature extraction and generate input."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.entrypoints.generate.base.protocol import MMPayload
from vllm.entrypoints.scale_out.token_in_token_out.mm_serde import (
    decode_mm_kwargs_item,
    encode_mm_kwargs_item,
)
from vllm.entrypoints.scale_out.token_in_token_out.protocol import (
    MMTensorReference,
    MultiModalFeatures,
    PlaceholderRangeInfo,
)
from vllm.inputs import (
    EngineInput,
    MultiModalHashes,
    MultiModalInput,
    MultiModalPlaceholders,
    mm_input,
)
from vllm.multimodal.inputs import (
    MultiModalKwargsItem,
    MultiModalKwargsItems,
    MultiModalKwargsOptionalItems,
    PlaceholderRange,
)

if TYPE_CHECKING:
    from vllm.multimodal.cache.base import BaseMultiModalProcessorCache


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


def _decode_mm_item(item: str) -> MultiModalKwargsItem:
    """Decode one serialized item, mapping any decode failure to ValueError.

    A payload that is valid base64 and valid MessagePack can still fail
    `MultiModalKwargsItem` reconstruction (e.g. a tensor field carrying a
    non-tensor value raises `KeyError`), and `pybase64` raises
    `binascii.Error` on bad base64. Both callers convert `ValueError` to
    HTTP 400; without this wrapper such payloads would surface as 500s.
    """
    try:
        return decode_mm_kwargs_item(item)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"malformed multimodal item payload: {error}") from error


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
                kwargs_items.append(_decode_mm_item(item))
            elif ref is not None:
                if reference_loader is None:
                    raise ValueError("kwargs_refs require a reference loader")
                kwargs_items.append(reference_loader(modality, ref))
            else:
                kwargs_items.append(None)
        metadata_items = [
            _decode_mm_item(item) if item is not None else None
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


def validate_feature_bounds(
    token_ids: Sequence[int], features: MultiModalFeatures
) -> None:
    """Check placeholder ranges stay within the token-id sequence.

    Shared by the `GenerateRequest` parse-time validator and
    `engine_input_from_features` so the two paths cannot drift.
    """
    prompt_len = len(token_ids)
    for ranges in features.mm_placeholders.values():
        for placeholder in ranges:
            if placeholder.offset + placeholder.length > prompt_len:
                raise ValueError(
                    "mm_placeholders must remain within the token_ids sequence"
                )


def engine_input_from_features(
    token_ids: Sequence[int],
    features: MultiModalFeatures,
    *,
    cache_salt: str | None = None,
    mm_cache: BaseMultiModalProcessorCache | None = None,
    ec_transfer_params: dict[str, Any] | None = None,
    remote_prefill: bool = False,
    kv_consumer: bool = False,
    allow_missing_mm_embeddings: bool = False,
    mm_kwargs: dict[str, list[MultiModalKwargsItem | None]] | None = None,
) -> MultiModalInput:
    """Build a multimodal engine input from forwarded render features.

    Single implementation shared by the generate endpoint and the chat
    reuse path, so the two cannot drift:

    1. Placeholder ranges remain within `token_ids`
       (`validate_feature_bounds`).
    2. Metadata-only items (no inline tensor, no reference) require a
       transfer mechanism: `ec_transfer_params`, or the remote-prefill
       handoff (`kv_transfer_params.do_remote_prefill`) on a multimodal
       KV consumer with `--allow-missing-mm-embeddings` (#70011). The
       accepted set matches the `GenerateRequest` parse-time validator.
    3. Items rebuilt from `features` are marked `skip_mm_cache` (#69392):
       the receiver's processor cache replaces its entry for a hash
       whenever data arrives, so a rebuilt item under a caller-chosen
       hash must not evict or overwrite another image's cached entry.
    4. Deserialized items pass the multimodal processor cache's handle
       authentication when a cache is configured. SHM cache handles are
       untrusted client input (cf. #59357): `address`, `monotonic_id`
       and `signature` must match what this process actually published.

    `mm_kwargs` lets a caller that decodes items itself (the generate
    endpoint's tensor-refs path, with its read slots and reservations)
    pass the decoded items instead of a `reference_loader`; when it is
    None the items are decoded from `kwargs_data` here.

    Raises `ValueError` on the first violation so callers can map it
    to an HTTP 400.
    """
    validate_feature_bounds(token_ids, features)

    # Metadata-only items: same acceptance set as the parse-time gate
    # (_require_transfer_for_metadata_only), plus the engine requirement
    # that a KV consumer with allow_missing_mm_embeddings receives them.
    kv_only_items: dict[str, set[int]] = {}
    if not ec_transfer_params:
        kv_only_items = features.metadata_only_indices()
        if kv_only_items:
            if not remote_prefill:
                raise ValueError(
                    "metadata-only multimodal items require ec_transfer_params "
                    "or kv_transfer_params with do_remote_prefill=true"
                )
            if not (kv_consumer and allow_missing_mm_embeddings):
                raise ValueError(
                    "Metadata-only remote prefill requires a multimodal KV consumer."
                )

    # Deserialize full tensor data and optional metadata-only data.
    if mm_kwargs is None:
        mm_kwargs = mm_kwargs_from_features(features)

    # Items rebuilt from the forwarded payload skip the receiver cache
    # (#69392); a `None` entry keeps the cache lookup.
    kwargs_data = features.kwargs_data or {}
    kwargs_refs = features.kwargs_refs or {}
    for modality, items in mm_kwargs.items():
        full_tensor_items = kwargs_data.get(modality, [None] * len(items))
        tensor_references = kwargs_refs.get(modality, [None] * len(items))
        for item, full_tensor_data, tensor_reference in zip(
            items, full_tensor_items, tensor_references, strict=True
        ):
            if full_tensor_data is None and tensor_reference is None:
                continue
            if item is not None:
                for elem in item.values():
                    elem.skip_mm_cache = True

    if mm_cache is not None:
        for modality, items in mm_kwargs.items():
            for mm_hash, item in zip(features.mm_hashes[modality], items, strict=True):
                if item is not None:
                    mm_cache.validate_input_item(item, mm_hash)

    # Convert PlaceholderRangeInfo -> PlaceholderRange per modality,
    # preserving is_embed through the round-trip.
    mm_placeholders: MultiModalPlaceholders = rebuild_mm_placeholders(
        features.mm_placeholders
    )

    engine_input = mm_input(
        prompt_token_ids=list(token_ids),
        mm_kwargs=MultiModalKwargsItems(mm_kwargs),
        # Copy, not alias: callers (e.g. the generate endpoint's
        # content_parts merge) extend these per modality, and mutating the
        # request's own features in place would surprise later readers.
        mm_hashes={m: list(h) for m, h in features.mm_hashes.items()},
        mm_placeholders=mm_placeholders,
        cache_salt=cache_salt,
    )
    if kv_only_items:
        engine_input["mm_metadata_only"] = kv_only_items
    return engine_input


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
