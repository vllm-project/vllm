# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch
from PIL import Image

from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.multimodal.utils import (
    argsort_mm_positions,
    encode_image_url,
    group_and_batch_mm_items,
    group_and_batch_mm_kwargs,
)


@pytest.mark.parametrize(
    "case",
    [
        # Single modality
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=3, length=2),
                ]
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=3, length=2),
                    PlaceholderRange(offset=0, length=2),
                ]
            },
            expected_modality_idxs=[
                ("image", 1),
                ("image", 0),
            ],
        ),
        # Two modalities
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=7, length=4),
                    PlaceholderRange(offset=11, length=5),
                ],
                "audio": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=2, length=3),
                ],
            },
            expected_modality_idxs=[
                ("audio", 0),
                ("audio", 1),
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Interleaved, internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=4),
                    PlaceholderRange(offset=8, length=2),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                    PlaceholderRange(offset=11, length=4),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("audio", 0),
                ("image", 1),
                ("audio", 1),
            ],
        ),
        ## Interleaved, internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=8, length=2),
                    PlaceholderRange(offset=0, length=4),
                ],
                "audio": [
                    PlaceholderRange(offset=11, length=4),
                    PlaceholderRange(offset=5, length=2),
                ],
            },
            expected_modality_idxs=[
                ("image", 1),
                ("audio", 1),
                ("image", 0),
                ("audio", 0),
            ],
        ),
        # Three modalities
        ## Internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=15, length=7),
                    PlaceholderRange(offset=22, length=8),
                ],
                "audio": [
                    PlaceholderRange(offset=0, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=3, length=4),
                    PlaceholderRange(offset=7, length=5),
                    PlaceholderRange(offset=12, length=6),
                ],
            },
            expected_modality_idxs=[
                ("audio", 0),
                ("video", 0),
                ("video", 1),
                ("video", 2),
                ("image", 0),
                ("image", 1),
            ],
        ),
        ## Interleaved, internally sorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=2, length=3),
                    PlaceholderRange(offset=20, length=4),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=8, length=5),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 1),
                ("audio", 0),
                ("video", 0),
                ("image", 2),
            ],
        ),
        ## Interleaved, internally unsorted
        dict(
            mm_positions={
                "image": [
                    PlaceholderRange(offset=0, length=2),
                    PlaceholderRange(offset=20, length=4),
                    PlaceholderRange(offset=2, length=3),
                ],
                "audio": [
                    PlaceholderRange(offset=5, length=2),
                ],
                "video": [
                    PlaceholderRange(offset=8, length=5),
                ],
            },
            expected_modality_idxs=[
                ("image", 0),
                ("image", 2),
                ("audio", 0),
                ("video", 0),
                ("image", 1),
            ],
        ),
    ],
)
def test_argsort_mm_positions(case):
    mm_positions = case["mm_positions"]
    expected_modality_idxs = case["expected_modality_idxs"]

    modality_idxs = argsort_mm_positions(mm_positions)

    assert modality_idxs == expected_modality_idxs


def test_group_and_batch_mm_items_split_by_fieldset():
    elem = MultiModalFieldElem(
        data=torch.empty(1, dtype=torch.uint8),
        field=MultiModalBatchedField(),
    )
    item1 = MultiModalKwargsItem({"x": elem, "y": elem})
    item2 = MultiModalKwargsItem({"y": elem, "x": elem})
    item3 = MultiModalKwargsItem({"x": elem, "y": elem, "z": elem})
    item4 = MultiModalKwargsItem({"x": elem})
    item5 = MultiModalKwargsItem({"x": elem, "y": elem})

    res = group_and_batch_mm_items([item1, item2, item3, item4, item5])
    assert [num_items for num_items, _ in res] == [2, 1, 1, 1]


@pytest.mark.cpu_test
@pytest.mark.parametrize("layout", ["stack", "concat", "padded_concat"])
@pytest.mark.parametrize(
    ("left_dtype", "right_dtype"),
    [
        (torch.float16, torch.float32),
        (torch.float16, torch.bfloat16),
        (torch.int32, torch.int64),
        (torch.uint8, torch.bfloat16),
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float32, torch.float32),
    ],
)
def test_group_and_batch_mm_items_promotes_dtype(layout, left_dtype, right_dtype):
    field = (
        MultiModalBatchedField()
        if layout == "stack"
        else MultiModalFlatField(slices=[slice(None)])
    )
    width = 2 if layout == "padded_concat" else 1
    left = torch.ones(1, width, dtype=left_dtype)
    if (left_dtype, right_dtype) == (torch.float16, torch.bfloat16):
        right = torch.tensor([[2.0**-25]], dtype=right_dtype)  # Rounds to zero in FP16.
    elif (left_dtype, right_dtype) == (torch.int32, torch.int64):
        right = torch.tensor([[2**31]], dtype=right_dtype)  # Outside the int32 range.
    elif left_dtype == torch.uint8:
        right = torch.tensor([[127.5]], dtype=right_dtype)
    else:
        # Just above a BF16 midpoint: an intermediate FP16 cast changes rounding.
        right = torch.nextafter(torch.tensor([[1.00390625]]), torch.tensor(torch.inf))
        right = right.to(right_dtype)
    pin = torch.cuda.is_available()
    for tensors in ([left, right], [right, left]):
        items = [
            MultiModalKwargsItem({"x": MultiModalFieldElem(data=t, field=field)})
            for t in tensors
        ]
        [(count, data)] = group_and_batch_mm_items(items, pin_memory=pin)
        if layout == "stack":
            expected = torch.stack(tensors)
        else:
            expected = torch.cat(
                [torch.nn.functional.pad(t, (0, width - t.size(1))) for t in tensors]
            )
        actual = data["x"]
        assert count == 2 and isinstance(actual, torch.Tensor)
        assert actual.is_pinned() == pin
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=False)
        assert actual.dtype == expected.dtype


def test_group_and_batch_mm_items_splits_shared_data_by_dtype():
    elem1 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.int32),
        field=MultiModalSharedField(batch_size=1),
    )
    elem2 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.float32),
        field=MultiModalSharedField(batch_size=1),
    )
    elem3 = MultiModalFieldElem(
        data=[torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.float32)],
        field=MultiModalSharedField(batch_size=1),
    )

    res = group_and_batch_mm_items(
        [
            MultiModalKwargsItem({"x": elem1}),
            MultiModalKwargsItem({"x": elem2}),
            MultiModalKwargsItem({"x": elem3}),
        ]
    )

    assert [num_items for num_items, _ in res] == [1, 1, 1]


def test_encode_image_url_uncommon_format_has_valid_mimetype():
    """A format missing from mimetypes.types_map must still produce a
    well-formed type/subtype media type, not a bare 'image'."""
    # ".tga" is not registered in mimetypes.types_map, so it exercises the
    # fallback path; Pillow can still encode it.
    url = encode_image_url(Image.new("RGB", (2, 2)), format="TGA")
    mimetype = url.removeprefix("data:").split(";", 1)[0]
    assert mimetype == "image/tga"


def test_group_and_batch_mm_items_split_by_shared_data():
    elem1 = MultiModalFieldElem(
        data=torch.zeros(1, dtype=torch.uint8),
        field=MultiModalSharedField(batch_size=1),
    )
    elem2 = MultiModalFieldElem(
        data=torch.zeros(2, dtype=torch.uint8),
        field=MultiModalSharedField(batch_size=1),
    )
    item1 = MultiModalKwargsItem({"x": elem1})
    item2 = MultiModalKwargsItem({"x": elem1})
    item3 = MultiModalKwargsItem({"x": elem2})
    item4 = MultiModalKwargsItem({"x": elem1})
    item5 = MultiModalKwargsItem({"x": elem2})

    res = group_and_batch_mm_items([item1, item2, item3, item4, item5])
    assert [num_items for num_items, _ in res] == [2, 1, 1, 1]


def test_group_and_batch_mm_kwargs_token_and_item_budgets():
    field = MultiModalBatchedField(keep_on_cpu=True)
    items = [
        (
            modality,
            MultiModalKwargsItem(
                {"size": MultiModalFieldElem(torch.tensor(size), field)}
            ),
        )
        for modality, size in [
            ("video", 6),
            ("video", 4),
            ("video", 15),
            ("video", 3),
            ("video", 5),
            ("image", 4),
            ("image", 4),
            ("image", 4),
        ]
    ]
    batches = group_and_batch_mm_kwargs(
        items,
        max_tokens_per_batch=10,
        item_size_fn=lambda modality, item: int(item["size"].data.item()),
        max_items_per_batch=2,
    )
    assert [(modality, num_items) for modality, num_items, _ in batches] == [
        ("video", 2),
        ("video", 1),
        ("video", 2),
        ("image", 2),
        ("image", 1),
    ]
    unsplit_batches = group_and_batch_mm_kwargs(
        items,
        max_tokens_per_batch=10,
        item_size_fn=lambda modality, item: None,
    )
    assert [(modality, num_items) for modality, num_items, _ in unsplit_batches] == [
        ("video", 5),
        ("image", 3),
    ]
