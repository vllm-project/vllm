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
from vllm.exceptions import VLLMValidationError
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
    from vllm.config.ec_transfer import ECTransferConfig
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.config.multimodal import MultiModalConfig
    from vllm.renderers.base import BaseRenderer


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
    include_empty: bool,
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
            encode_mm_kwargs_item(metadata_item)
            if metadata_item or include_empty
            else None
        )
    return metadata_items


def _encode_mm_metadata(
    raw_mm_kwargs: MultiModalKwargsOptionalItems,
    *,
    metadata_fields_for: Callable[[str], Collection[str]] | None = None,
    include_empty: bool = False,
) -> dict[str, list[str | None]] | None:
    """Serialize metadata-only subsets, or `None` if a modality has none."""
    metadata_by_modality: dict[str, list[str | None]] = {}

    for modality, items in raw_mm_kwargs.items():
        declared = (
            set(metadata_fields_for(modality))
            if metadata_fields_for is not None
            else set()
        )
        metadata_items = _encode_metadata_items(
            items, declared=declared, include_empty=include_empty
        )
        if include_empty and any(item is None for item in metadata_items):
            return None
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
        if any(item is not None and "self" in item for item in mm_kwargs[modality]):
            raise ValueError("Multimodal features must not contain reserved key 'self'")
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
    `prepare_forwarded_mm_items` so the two paths cannot drift.
    """
    prompt_len = len(token_ids)
    for ranges in features.mm_placeholders.values():
        for placeholder in ranges:
            if placeholder.offset + placeholder.length > prompt_len:
                raise ValueError(
                    "mm_placeholders must remain within the token_ids sequence"
                )


def require_metadata_only_consumer(
    features: MultiModalFeatures,
    *,
    ec_transfer_params: dict[str, Any] | None,
    remote_prefill: bool,
    ec_transfer_config: ECTransferConfig | None,
    kv_transfer_config: KVTransferConfig | None,
    mm_config: MultiModalConfig | None,
) -> dict[str, set[int]]:
    """Return the metadata-only item indices, or raise if they are unusable.

    A metadata-only item carries layout metadata but no tensors, so the
    engine must get its embeddings elsewhere: from an EC consumer when
    `ec_transfer_params` is set, otherwise from a multimodal KV consumer
    through the remote-prefill handoff. Either way the server needs
    `--allow-missing-mm-embeddings`. This check reads only request fields
    and server config, so callers run it before rendering or downloading
    anything.
    """
    metadata_only = features.metadata_only_indices()
    if not metadata_only:
        return metadata_only
    if ec_transfer_params:
        is_consumer = (
            ec_transfer_config is not None and ec_transfer_config.is_ec_consumer
        )
        error = "Metadata-only features with EC parameters require an EC consumer."
    else:
        if not remote_prefill:
            raise VLLMValidationError(
                "metadata-only multimodal items require ec_transfer_params "
                "or kv_transfer_params with do_remote_prefill=true"
            )
        is_consumer = (
            kv_transfer_config is not None and kv_transfer_config.is_kv_consumer
        )
        error = "Metadata-only remote prefill requires a multimodal KV consumer."
    if (
        not is_consumer
        or mm_config is None
        or not mm_config.allow_missing_mm_embeddings
    ):
        raise VLLMValidationError(error)
    return metadata_only


def validate_metadata_only_coverage(
    token_ids: Sequence[int],
    features: MultiModalFeatures,
    metadata_only: Mapping[str, Collection[int]],
    kv_transfer_params: Mapping[str, Any] | None,
    *,
    prompt_scoring: bool,
) -> None:
    """Check metadata-only items are covered by the transferred KV.

    With the remote-prefill handoff the decode side never sees these items'
    tensors, so every media embedding token must sit inside the transferred
    KV, and the request must read that KV: prompt scoring (prompt logprobs)
    and skip_reading_prefix_cache recompute the prompt. Decode recomputes at
    least the last token, and connectors may report a shorter prefix when
    the prefiller stops at a state checkpoint (`remote_num_tokens`).
    Raises `ValueError`.
    """
    if prompt_scoring:
        raise ValueError(
            "Metadata-only remote prefill requires reading transferred KV. "
            "Prompt scoring and skip_reading_prefix_cache require media "
            "inputs or an EC consumer."
        )
    covered_tokens = len(token_ids) - 1
    remote_tokens = (kv_transfer_params or {}).get("remote_num_tokens")
    if type(remote_tokens) is int and remote_tokens >= 0:
        covered_tokens = min(covered_tokens, remote_tokens)
    for modality, indices in metadata_only.items():
        for index in indices:
            span = features.mm_placeholders[modality][index]
            start = max(0, covered_tokens - span.offset)
            if start < span.length and (
                span.is_embed is None or any(span.is_embed[start:])
            ):
                raise ValueError(
                    "Metadata-only remote prefill cannot end on a media "
                    "embedding token or leave other media embedding tokens "
                    "outside transferred KV coverage. Decode needs media "
                    "inputs or an EC consumer to recompute those tokens."
                )


def prepare_forwarded_mm_items(
    token_ids: Sequence[int],
    features: MultiModalFeatures,
    *,
    renderer: BaseRenderer,
    metadata_only: Mapping[str, Collection[int]],
    mm_kwargs: dict[str, list[MultiModalKwargsItem | None]] | None = None,
) -> tuple[
    dict[str, list[MultiModalKwargsItem | None]],
    dict[str, list[PlaceholderRange]],
    dict[str, list[str]],
]:
    """Validate forwarded features and return `(mm_kwargs, placeholders, hashes)`.

    Shared by the generate endpoint and the chat reuse path:

    - placeholder ranges must stay within `token_ids`;
    - SHM cache handles must match what this process published (they are
      untrusted client input);
    - every item with tensors is marked `skip_mm_cache`, because the
      receiver's processor cache replaces its entry for a hash whenever
      data arrives, and a rebuilt item under a caller-chosen hash must not
      evict or overwrite another image's entry; metadata-only items keep
      the cache path;
    - each item passes the multimodal processor's preprocessed-input check.

    `mm_kwargs` lets a caller that decodes items itself (the generate
    endpoint's tensor-refs path) pass them in; otherwise they are decoded
    from `kwargs_data` here. The returned dicts are fresh, so callers may
    extend them. Raises `VLLMValidationError` for malformed input and
    `ValueError` for a forged cache handle.
    """
    from vllm.multimodal.cache.shm import ShmObjectStoreSenderCache

    try:
        validate_feature_bounds(token_ids, features)
    except ValueError as exc:
        raise VLLMValidationError(str(exc), parameter="features") from exc
    if mm_kwargs is None:
        try:
            mm_kwargs = mm_kwargs_from_features(features)
        except ValueError as exc:
            raise VLLMValidationError(str(exc), parameter="features") from exc

    cache = renderer.mm_processor_cache
    if cache is not None:
        for modality, items in mm_kwargs.items():
            for mm_hash, item in zip(features.mm_hashes[modality], items, strict=True):
                if item is not None:
                    cache.validate_input_item(item, mm_hash)

    mm_placeholders = rebuild_mm_placeholders(features.mm_placeholders)
    processor = renderer.mm_processor
    if processor is None and any(mm_kwargs.values()):
        raise VLLMValidationError(
            "This server does not accept preprocessed multimodal features",
            parameter="features",
        )
    allow_shm_handles = isinstance(cache, ShmObjectStoreSenderCache)
    for modality, items in mm_kwargs.items():
        metadata_only_indices = metadata_only.get(modality, ())
        for i, (item, placeholder) in enumerate(
            zip(items, mm_placeholders[modality], strict=True)
        ):
            if item is None:
                continue
            is_metadata_only = i in metadata_only_indices
            if not is_metadata_only:
                for elem in item.values():
                    elem.skip_mm_cache = True
            if processor is not None and not (allow_shm_handles and "address" in item):
                try:
                    processor.validate_preprocessed_item(
                        modality,
                        item,
                        placeholder_length=placeholder.length,
                        metadata_only=is_metadata_only,
                        allow_metadata_only=is_metadata_only,
                    )
                except ValueError as exc:
                    raise VLLMValidationError(str(exc), parameter="features") from exc

    mm_hashes = {m: list(h) for m, h in features.mm_hashes.items()}
    return mm_kwargs, mm_placeholders, mm_hashes


def engine_input_from_features(
    token_ids: Sequence[int],
    features: MultiModalFeatures,
    *,
    renderer: BaseRenderer,
    mm_config: MultiModalConfig | None,
    ec_transfer_params: dict[str, Any] | None = None,
    kv_transfer_params: Mapping[str, Any] | None = None,
    prompt_scoring: bool = False,
    cache_salt: str | None = None,
) -> MultiModalInput:
    """Build a multimodal engine input from forwarded render features.

    Runs the same checks as the generate endpoint and its request
    validator: `require_metadata_only_consumer`,
    `validate_metadata_only_coverage` for the remote-prefill handoff, then
    `prepare_forwarded_mm_items`.
    """
    metadata_only: dict[str, set[int]] = {}
    if features.metadata_only_indices():
        config = renderer.config
        metadata_only = require_metadata_only_consumer(
            features,
            ec_transfer_params=ec_transfer_params,
            remote_prefill=(kv_transfer_params or {}).get("do_remote_prefill") is True,
            ec_transfer_config=config.ec_transfer_config,
            kv_transfer_config=config.kv_transfer_config,
            mm_config=mm_config,
        )
    if metadata_only and not ec_transfer_params:
        try:
            validate_metadata_only_coverage(
                token_ids,
                features,
                metadata_only,
                kv_transfer_params,
                prompt_scoring=prompt_scoring,
            )
        except ValueError as exc:
            raise VLLMValidationError(str(exc)) from exc
    mm_kwargs, mm_placeholders, mm_hashes = prepare_forwarded_mm_items(
        token_ids, features, renderer=renderer, metadata_only=metadata_only
    )
    engine_input = mm_input(
        prompt_token_ids=list(token_ids),
        mm_kwargs=MultiModalKwargsItems(mm_kwargs),
        mm_hashes=mm_hashes,
        mm_placeholders=mm_placeholders,
        cache_salt=cache_salt,
    )
    if metadata_only:
        engine_input["mm_metadata_only"] = {m: set(i) for m, i in metadata_only.items()}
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
    include_empty_metadata: bool = False,
) -> MultiModalFeatures | None:
    """Extract multimodal features from a rendered engine prompt.

    Returns `None` for text-only prompts. `mm_metadata` keeps the
    intersection of processed kwargs that prefill needs after EC transfer:
    fields declared as embedding metadata, plus fields marked
    `keep_on_cpu` (for example M-RoPE grid dims). It is `None` if any
    modality has no such fields, unless `include_empty_metadata` represents
    those items as empty maps for an EC handoff. `mm_payload="metadata"`
    omits `kwargs_data` and `mm_payload="none"` omits both.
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
            include_empty=include_empty_metadata,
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
