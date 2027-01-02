# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.inputs import MultiModalDataDict


def media_part(part_type: str, value: object, uuid: str | None = None) -> dict:
    """Build a content part, e.g. `media_part("image_url", {"url": url}, "id")`."""
    part = {"type": part_type, part_type: value}
    return part if uuid is None else {**part, "uuid": uuid}


def assert_mm_data_inputs(
    mm_data: MultiModalDataDict, data_count: dict[str, int]
) -> None:
    """Check that `mm_data` has this many items per modality and none is `None`."""
    assert {modality: len(items) for modality, items in mm_data.items()} == data_count
    for items in mm_data.values():
        assert isinstance(items, list)
        assert all(item is not None for item in items)
