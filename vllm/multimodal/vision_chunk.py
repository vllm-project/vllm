# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace

import torch

from vllm.config.multimodal import MMHasherAlgorithm
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.inputs import (
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    PlaceholderRange,
)


def hash_chunk(algorithm: MMHasherAlgorithm, mm_hash: str, start: int, end: int) -> str:
    return MultiModalHasher.hash_kwargs(
        algorithm, mm_hash=mm_hash, chunk_start=start, chunk_end=end
    )


def plan_unit_chunks(
    num_units: int, patches_per_unit: int, max_patches_per_chunk: int
) -> list[tuple[int, int]]:
    if num_units <= 1 or patches_per_unit <= 0:
        return []
    units_per_chunk = max(1, max_patches_per_chunk // patches_per_unit)
    if num_units <= units_per_chunk:
        return []
    return [
        (start, min(start + units_per_chunk, num_units))
        for start in range(0, num_units, units_per_chunk)
    ]


def slice_mm_item(
    mm_item: MultiModalKwargsItem,
    *,
    start: int,
    end: int,
    num_units: int,
    sliced_fields: Collection[str],
    overrides: Mapping[str, MultiModalFieldElem] | None = None,
) -> MultiModalKwargsItem:
    sliced_set = set(sliced_fields)
    override_map = overrides or {}
    chunk_elems: dict[str, MultiModalFieldElem] = dict(override_map)
    for key, elem in mm_item.items():
        if key in override_map:
            continue
        if key not in sliced_set:
            chunk_elems[key] = elem
        elif isinstance(elem.data, torch.Tensor):
            stride = elem.data.shape[0] // num_units
            chunk_data = elem.data[start * stride : end * stride].clone()
            field = elem.field
            if isinstance(field, MultiModalFlatField):
                field = replace(field, slices=[slice(0, chunk_data.shape[field.dim])])
            chunk_elems[key] = replace(elem, data=chunk_data, field=field)
        else:
            chunk_elems[key] = replace(elem, data=type(elem.data)(elem.data[start:end]))
    return MultiModalKwargsItem(chunk_elems)


def split_placeholder_by_embeds(
    placeholder: PlaceholderRange, chunk_num_embeds: Sequence[int]
) -> list[PlaceholderRange]:
    if placeholder.is_embed is None:
        result: list[PlaceholderRange] = []
        offset = placeholder.offset
        for num_embeds in chunk_num_embeds:
            result.append(PlaceholderRange(offset, num_embeds))
            offset += num_embeds
        return result

    embed_positions = (
        torch.nonzero(placeholder.is_embed, as_tuple=False).flatten().tolist()
    )
    result = []
    local_start = 0
    embed_cursor = 0
    for idx, num_embeds in enumerate(chunk_num_embeds):
        embed_cursor += num_embeds
        local_end = (
            placeholder.length
            if idx == len(chunk_num_embeds) - 1
            else embed_positions[embed_cursor - 1] + 1
        )
        result.append(
            PlaceholderRange(
                placeholder.offset + local_start,
                local_end - local_start,
                placeholder.is_embed[local_start:local_end],
            )
        )
        local_start = local_end
    return result
