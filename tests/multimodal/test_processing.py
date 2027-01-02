# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections.abc import Sequence
from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace
from typing import TypedDict

import numpy as np
import pytest
import torch
from transformers.feature_extraction_utils import BatchFeature

from vllm.config import ModelConfig, SchedulerConfig
from vllm.config.multimodal import MultiModalConfig
from vllm.exceptions import PromptUpdateMismatchError, VLLMValidationError
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import MultiModalProcessorOnlyCache
from vllm.multimodal.hasher import MultiModalHasher
from vllm.multimodal.inputs import MultiModalFieldConfig, batched_tensors_equal
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing.context import (
    BaseProcessingInfo,
    InputProcessingContext,
    TimingContext,
    _resolve_mm_processor_kwargs,
)
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import (
    BaseMultiModalProcessor,
    PlaceholderFeaturesInfo,
    PromptIndexTargets,
    PromptInsertion,
    PromptReplacement,
    PromptTargetMatch,
    _apply_matches,
    _apply_token_matches_with_placeholders,
    _plan_prompt_updates_with,
    apply_token_matches,
    find_mm_placeholders,
    iter_token_matches,
    replace_token_matches,
)
from vllm.tokenizers import get_tokenizer
from vllm.utils.collection_utils import flatten_2d_lists

from ..models.utils import build_model_context
from .utils import random_image

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    ("token_ids", "match_ids", "expected"),
    [
        ([], [], []),
        ([], [32000], []),
        (
            [32000, 32000, 32000],
            [32000],
            [
                {"start_idx": 0, "end_idx": 1},
                {"start_idx": 1, "end_idx": 2},
                {"start_idx": 2, "end_idx": 3},
            ],
        ),
        (
            [32000, 32000, 32000],
            [32000, 32000],
            [{"start_idx": 0, "end_idx": 2}],
        ),
        (
            [32000, 32000, 32000],
            [32000, 32000, 32000],
            [{"start_idx": 0, "end_idx": 3}],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 32000],
            [
                {"start_idx": 1, "end_idx": 3},
                {"start_idx": 6, "end_idx": 8},
            ],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 32000, 32000, 32000],
            [
                {"start_idx": 1, "end_idx": 5},
            ],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 0, 32000],
            [],
        ),
    ],
)
@pytest.mark.parametrize("start_idx", [0, 4, 8])
def test_iter_token_matches(token_ids, match_ids, expected, start_idx):
    result = list(iter_token_matches(token_ids, match_ids, start_idx=start_idx))

    # Manually constructed results
    assert [item._asdict() for item in result] == [
        item for item in expected if item["start_idx"] >= start_idx
    ]

    # Invariants
    match_lens = [end - start for start, end in result]
    print("match_lens:", match_lens)  # Only displayed on error
    assert all(match_len == len(match_ids) for match_len in match_lens)


@pytest.mark.parametrize(
    ("token_ids", "match_ids", "new_ids", "expected"),
    [
        ([], [], [-1], []),
        ([], [32000], [-1], []),
        (
            [32000, 32000, 32000],
            [32000],
            [-1],
            [-1, -1, -1],
        ),
        (
            [32000, 32000, 32000],
            [32000, 32000],
            [-1],
            [-1, 32000],
        ),
        (
            [32000, 32000, 32000],
            [32000, 32000, 32000],
            [-1],
            [-1],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 32000],
            [-1],
            [9833, -1, 32000, 32000, 9833, -1, 32000, 918],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 32000, 32000, 32000],
            [-1],
            [9833, -1, 9833, 28747, 32000, 32000, 918],
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            [28747, 0, 32000],
            [-1],
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
        ),
    ],
)
def test_replace_token_matches(token_ids, match_ids, new_ids, expected):
    result = replace_token_matches(token_ids, match_ids, new_ids)

    # Manually constructed results
    assert result == expected


@pytest.mark.parametrize(
    ("prompt", "target_by_key", "expected_by_key"),
    [
        (
            [],
            {
                "pattern_1": [],
                "pattern_2": [32000],
                "pattern_3": PromptIndexTargets.start(),
                "pattern_4": PromptIndexTargets.prefix([32000]),
                "pattern_5": PromptIndexTargets.end(),
            },
            {
                "pattern_1": [],
                "pattern_2": [],
                "pattern_3": [
                    {"start_idx": 0, "end_idx": 0},
                ],
                "pattern_4": [],
                "pattern_5": [
                    {"start_idx": 0, "end_idx": 0},
                ],
            },
        ),
        (
            [32000, 32000, 32000, 32000],
            {
                "pattern_1": [32000],
                "pattern_2": [32000, 32000],
                "pattern_3": [32000, 32000, 32000],
                "pattern_4": PromptIndexTargets.start(),
                "pattern_5": PromptIndexTargets.prefix([32000]),
                "pattern_6": PromptIndexTargets.end(),
            },
            {
                "pattern_1": [
                    {"start_idx": 0, "end_idx": 1},
                    {"start_idx": 1, "end_idx": 2},
                    {"start_idx": 2, "end_idx": 3},
                    {"start_idx": 3, "end_idx": 4},
                ],
                "pattern_2": [
                    {"start_idx": 0, "end_idx": 2},
                    {"start_idx": 2, "end_idx": 4},
                ],
                "pattern_3": [
                    {"start_idx": 0, "end_idx": 3},
                ],
                "pattern_4": [
                    {"start_idx": 0, "end_idx": 0},
                ],
                "pattern_5": [
                    {"start_idx": 1, "end_idx": 1},
                ],
                "pattern_6": [
                    {"start_idx": 4, "end_idx": 4},
                ],
            },
        ),
        (
            [9833, 28747, 32000, 32000, 32000, 9833, 28747, 32000, 32000, 918],
            {
                "pattern_1": [28747, 32000],
                "pattern_2": [28747, 32000, 32000, 32000],
                "pattern_3": [28747, 0, 32000],
                "pattern_4": PromptIndexTargets.start(),
                "pattern_5": PromptIndexTargets.prefix([28747, 32000]),
                "pattern_6": PromptIndexTargets.end(),
            },
            {
                "pattern_1": [
                    {"start_idx": 1, "end_idx": 3},
                    {"start_idx": 6, "end_idx": 8},
                ],
                "pattern_2": [
                    {"start_idx": 1, "end_idx": 5},
                ],
                "pattern_3": [],
                "pattern_4": [
                    {"start_idx": 0, "end_idx": 0},
                ],
                "pattern_5": [],
                "pattern_6": [
                    {"start_idx": 10, "end_idx": 10},
                ],
            },
        ),
    ],
)
@pytest.mark.parametrize("update_type", [PromptInsertion, PromptReplacement])
def test_find_token_matches(
    prompt,
    target_by_key,
    expected_by_key,
    update_type,
):
    prompt_updates = {
        key: update_type(key, target, []).resolve(0)
        for key, target in target_by_key.items()
    }
    result = {
        key: list(update.iter_token_matches(prompt))
        for key, update in prompt_updates.items()
    }

    # Only displayed on error
    print("result:", result)

    # Manually constructed results
    assert {
        key: [
            dict(start_idx=item.start_idx, end_idx=item.end_idx)
            for item in result.get(key, [])
        ]
        for key in expected_by_key
    } == expected_by_key


FIND_UPDATE_TOKENS_TEST_CASES = [
    # Tokenized test cases of `test_find_update_text`
    # using the vocab of llava-hf/llava-v1.6-mistral-7b-hf
    (
        [1, 9833, 28747, 32000, 9833, 28747, 32000, 32000, 918],
        {
            # We use `<image>` before `Image:` to test matches that
            # occur out of order
            "pattern_1": [32000],
            "pattern_2": [9833, 28747],
            "pattern_3": [918],
        },
        {
            # Test whether target is confused with replacement
            "pattern_1": [32000, 32000],
            # Test empty replacement
            "pattern_2": [],
            # Test dynamic replacement (beyond the form of `unit * count`)
            "pattern_3": [1550, 918, 1550],
        },
        {
            PromptInsertion: {
                0: [1, 9833, 28747, 32000, 9833, 28747, 32000, 32000, 918],
                1: [
                    1,
                    9833,
                    28747,
                    32000,
                    32000,
                    32000,
                    9833,
                    28747,
                    32000,
                    32000,
                    918,
                    1550,
                    918,
                    1550,
                ],  # noqa: E501
                2: [
                    1,
                    9833,
                    28747,
                    32000,
                    32000,
                    32000,
                    32000,
                    32000,
                    9833,
                    28747,
                    32000,
                    32000,
                    918,
                    1550,
                    918,
                    1550,
                    1550,
                    918,
                    1550,
                ],  # noqa: E501
            },
            PromptReplacement: {
                0: [1, 9833, 28747, 32000, 9833, 28747, 32000, 32000, 918],
                1: [1, 32000, 32000, 9833, 28747, 32000, 32000, 1550, 918, 1550],  # noqa: E501
                2: [1, 32000, 32000, 32000, 32000, 32000, 1550, 918, 1550],
            },
        },
    ),
    # Test index targets
    (
        [],
        {
            "pattern_1": PromptIndexTargets.start(),
            "pattern_2": PromptIndexTargets.prefix([32000]),
            "pattern_3": PromptIndexTargets.end(),
        },
        {
            "pattern_1": [-1],
            "pattern_2": [-2],
            "pattern_3": [-3],
        },
        {
            PromptInsertion: {
                0: [],
                1: [-1, -3],
                2: [-1, -1, -3, -3],
            },
            PromptReplacement: {
                0: [],
                1: [-1, -3],
                2: [-1, -1, -3, -3],
            },
        },
    ),
    (
        [32000],
        {
            "pattern_1": PromptIndexTargets.start(),
            "pattern_2": PromptIndexTargets.prefix([32000]),
            "pattern_3": PromptIndexTargets.end(),
        },
        {
            "pattern_1": [-1],
            "pattern_2": [-2],
            "pattern_3": [-3],
        },
        {
            PromptInsertion: {
                0: [32000],
                1: [-1, 32000, -2, -3],
                2: [-1, -1, 32000, -2, -2, -3, -3],
            },
            PromptReplacement: {
                0: [32000],
                1: [-1, 32000, -2, -3],
                2: [-1, -1, 32000, -2, -2, -3, -3],
            },
        },
    ),
    # Test different replacement per item
    (
        [32000, 32000, 32000],
        {
            "pattern_1": [32000],
        },
        {
            "pattern_1": lambda idx: [-(idx + 1)],
        },
        {
            PromptInsertion: {
                0: [32000, 32000, 32000],
                1: [32000, -1, 32000, 32000],
                2: [32000, -1, -2, 32000, 32000],
            },
            PromptReplacement: {
                0: [32000, 32000, 32000],
                1: [-1, 32000, 32000],
                2: [-1, -2, 32000],
            },
        },
    ),
    (
        [32000, 32000, 32000],
        {
            "pattern_1": PromptIndexTargets.prefix([32000]),
        },
        {
            "pattern_1": lambda idx: [-(idx + 1)],
        },
        {
            PromptInsertion: {
                0: [32000, 32000, 32000],
                1: [32000, -1, 32000, 32000],
                2: [32000, -1, -2, 32000, 32000],
            },
            PromptReplacement: {
                0: [32000, 32000, 32000],
                1: [32000, -1, 32000, 32000],
                2: [32000, -1, -2, 32000, 32000],
            },
        },
    ),
]


def _placeholder(modality, item_idx, start_idx, tokens):
    return PlaceholderFeaturesInfo(
        modality=modality,
        item_idx=item_idx,
        start_idx=start_idx,
        tokens=tokens,
        is_embed=None,
    )


FIND_UPDATE_TOKENS_PLACEHOLDER_EXPECTED = [
    {
        PromptInsertion: {
            0: {},
            1: {
                "pattern_1": [_placeholder("pattern_1", 0, 4, [32000, 32000])],
                "pattern_3": [_placeholder("pattern_3", 0, 11, [1550, 918, 1550])],
            },
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 4, [32000, 32000]),
                    _placeholder("pattern_1", 1, 6, [32000, 32000]),
                ],
                "pattern_3": [
                    _placeholder("pattern_3", 0, 13, [1550, 918, 1550]),
                    _placeholder("pattern_3", 1, 16, [1550, 918, 1550]),
                ],
            },
        },
        PromptReplacement: {
            0: {},
            1: {
                "pattern_1": [_placeholder("pattern_1", 0, 1, [32000, 32000])],
                "pattern_3": [_placeholder("pattern_3", 0, 7, [1550, 918, 1550])],
            },
            2: {},
        },
    },
    {
        PromptInsertion: {0: {}, 1: {}, 2: {}},
        PromptReplacement: {0: {}, 1: {}, 2: {}},
    },
    {
        PromptInsertion: {
            0: {},
            1: {
                "pattern_1": [_placeholder("pattern_1", 0, 0, [-1])],
                "pattern_2": [_placeholder("pattern_2", 0, 2, [-2])],
                "pattern_3": [_placeholder("pattern_3", 0, 3, [-3])],
            },
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 0, [-1]),
                    _placeholder("pattern_1", 1, 1, [-1]),
                ],
                "pattern_2": [
                    _placeholder("pattern_2", 0, 3, [-2]),
                    _placeholder("pattern_2", 1, 4, [-2]),
                ],
                "pattern_3": [
                    _placeholder("pattern_3", 0, 5, [-3]),
                    _placeholder("pattern_3", 1, 6, [-3]),
                ],
            },
        },
        PromptReplacement: {
            0: {},
            1: {
                "pattern_1": [_placeholder("pattern_1", 0, 0, [-1])],
                "pattern_2": [_placeholder("pattern_2", 0, 2, [-2])],
                "pattern_3": [_placeholder("pattern_3", 0, 3, [-3])],
            },
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 0, [-1]),
                    _placeholder("pattern_1", 1, 1, [-1]),
                ],
                "pattern_2": [
                    _placeholder("pattern_2", 0, 3, [-2]),
                    _placeholder("pattern_2", 1, 4, [-2]),
                ],
                "pattern_3": [
                    _placeholder("pattern_3", 0, 5, [-3]),
                    _placeholder("pattern_3", 1, 6, [-3]),
                ],
            },
        },
    },
    {
        PromptInsertion: {
            0: {},
            1: {"pattern_1": [_placeholder("pattern_1", 0, 1, [-1])]},
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 1, [-1]),
                    _placeholder("pattern_1", 1, 2, [-2]),
                ]
            },
        },
        PromptReplacement: {
            0: {},
            1: {"pattern_1": [_placeholder("pattern_1", 0, 0, [-1])]},
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 0, [-1]),
                    _placeholder("pattern_1", 1, 1, [-2]),
                ]
            },
        },
    },
    {
        PromptInsertion: {
            0: {},
            1: {"pattern_1": [_placeholder("pattern_1", 0, 1, [-1])]},
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 1, [-1]),
                    _placeholder("pattern_1", 1, 2, [-2]),
                ]
            },
        },
        PromptReplacement: {
            0: {},
            1: {"pattern_1": [_placeholder("pattern_1", 0, 1, [-1])]},
            2: {
                "pattern_1": [
                    _placeholder("pattern_1", 0, 1, [-1]),
                    _placeholder("pattern_1", 1, 2, [-2]),
                ]
            },
        },
    },
]


@pytest.mark.parametrize(
    ("prompt", "target_by_key", "repl_by_key", "expected_by_update_type_mm_count"),  # noqa: E501
    FIND_UPDATE_TOKENS_TEST_CASES,
)
def test_find_update_tokens(
    prompt,
    target_by_key,
    repl_by_key,
    expected_by_update_type_mm_count,
):
    for (
        update_type,
        expected_by_mm_count,
    ) in expected_by_update_type_mm_count.items():
        for mm_count, expected in expected_by_mm_count.items():
            mm_prompt_updates = {
                key: [
                    [update_type(key, target, repl_by_key[key]).resolve(i)]
                    for i in range(mm_count)
                ]
                for key, target in target_by_key.items()
            }

            new_prompt, result = apply_token_matches(prompt, mm_prompt_updates)

            # Only displayed on error
            print("update_type:", update_type)
            print("mm_count:", mm_count)
            print("mm_prompt_updates:", mm_prompt_updates)
            print("new_prompt:", new_prompt)
            print("result:", result)

            # Manually constructed results
            assert new_prompt == expected


@pytest.mark.parametrize(
    (
        "prompt",
        "target_by_key",
        "repl_by_key",
        "expected_by_update_type_mm_count",
        "expected_placeholders_by_update_type_mm_count",
    ),
    [
        (*case, placeholder_expected)
        for case, placeholder_expected in zip(
            FIND_UPDATE_TOKENS_TEST_CASES,
            FIND_UPDATE_TOKENS_PLACEHOLDER_EXPECTED,
            strict=True,
        )
    ],
)
def test_apply_token_matches_with_placeholders(
    prompt,
    target_by_key,
    repl_by_key,
    expected_by_update_type_mm_count,
    expected_placeholders_by_update_type_mm_count,
):
    for update_type, expected_by_mm_count in expected_by_update_type_mm_count.items():
        for mm_count, expected in expected_by_mm_count.items():
            mm_prompt_updates = {
                key: [
                    [update_type(key, target, repl_by_key[key]).resolve(i)]
                    for i in range(mm_count)
                ]
                for key, target in target_by_key.items()
            }

            new_prompt, result, placeholders = _apply_token_matches_with_placeholders(
                prompt,
                mm_prompt_updates,
            )

            if any(
                update_idx is None
                for update_idxs in result.values()
                for update_idx in update_idxs
            ):
                continue

            expected_placeholders = expected_placeholders_by_update_type_mm_count[
                update_type
            ][mm_count]

            # Only displayed on error
            print("update_type:", update_type)
            print("mm_count:", mm_count)
            print("mm_prompt_updates:", mm_prompt_updates)
            print("new_prompt:", new_prompt)
            print("result:", result)
            print("placeholders:", placeholders)

            assert new_prompt == expected
            assert {
                modality: ph_list
                for modality, ph_list in placeholders.items()
                if ph_list
            } == expected_placeholders


def test_apply_token_matches_with_placeholders_out_of_order_items():
    """Placeholders are indexed by item even if items appear out of order."""
    mm_prompt_updates = {
        "image": [
            [PromptReplacement("image", [10], [-1]).resolve(0)],
            [PromptReplacement("image", [20], [-2, -2]).resolve(1)],
        ]
    }

    new_prompt, result, placeholders = _apply_token_matches_with_placeholders(
        [1, 20, 2, 10, 3],
        mm_prompt_updates,
    )

    assert new_prompt == [1, -2, -2, 2, -1, 3]
    assert result == {"image": [0, 0]}
    assert placeholders == {
        "image": [
            _placeholder("image", 0, 4, [-1]),
            _placeholder("image", 1, 1, [-2, -2]),
        ]
    }


@pytest.mark.parametrize(
    "repl_by_key",
    [
        {
            "pattern_1": [32000, 32000],
            "pattern_2": [],
            "pattern_3": [1550, 918, 1550],
            # Test different modalities having the same tokens (32000)
            "pattern_4": [32000],
        },
    ],
)
@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (
            [1, 9833, 28747, 32000, 9833, 28747, 32000, 32000, 918],
            {
                "pattern_1": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_1",
                        item_idx=0,
                        start_idx=6,
                        tokens=[32000, 32000],
                        is_embed=None,
                    ),
                ],
                "pattern_4": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_4",
                        item_idx=0,
                        start_idx=3,
                        tokens=[32000],
                        is_embed=None,
                    ),
                ],
            },
        ),
        (
            [1, 32000, 32000, 9833, 28747, 32000, 32000, 1550, 918, 1550],
            {
                "pattern_1": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_1",
                        item_idx=0,
                        start_idx=1,
                        tokens=[32000, 32000],
                        is_embed=None,
                    ),
                    PlaceholderFeaturesInfo(
                        modality="pattern_1",
                        item_idx=1,
                        start_idx=5,
                        tokens=[32000, 32000],
                        is_embed=None,
                    ),
                ],
                "pattern_3": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_3",
                        item_idx=0,
                        start_idx=7,
                        tokens=[1550, 918, 1550],
                        is_embed=None,
                    ),
                ],
                # No match for pattern_4 as it has lower priority than pattern_1
            },
        ),
        (
            [1, 32000, 32000, 32000, 32000, 32000, 1550, 918, 1550],
            {
                "pattern_1": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_1",
                        item_idx=0,
                        start_idx=1,
                        tokens=[32000, 32000],
                        is_embed=None,
                    ),
                    PlaceholderFeaturesInfo(
                        modality="pattern_1",
                        item_idx=1,
                        start_idx=3,
                        tokens=[32000, 32000],
                        is_embed=None,
                    ),
                ],
                "pattern_4": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_4",
                        item_idx=0,
                        start_idx=5,
                        tokens=[32000],
                        is_embed=None,
                    ),
                ],
                "pattern_3": [
                    PlaceholderFeaturesInfo(
                        modality="pattern_3",
                        item_idx=0,
                        start_idx=6,
                        tokens=[1550, 918, 1550],
                        is_embed=None,
                    ),
                ],
            },
        ),
    ],
)
@pytest.mark.parametrize("update_type", [PromptInsertion, PromptReplacement])
def test_find_mm_placeholders(
    repl_by_key,
    prompt,
    expected,
    update_type,
):
    mm_prompt_updates = {
        key: [[update_type(key, [], repl).resolve(i)] for i in range(3)]
        for key, repl in repl_by_key.items()
    }

    result = find_mm_placeholders(prompt, mm_prompt_updates)

    # Only displayed on error
    print("result:", result)

    # Manually constructed results
    assert result == expected


@pytest.mark.parametrize("model_id", ["llava-hf/llava-v1.6-mistral-7b-hf"])
@pytest.mark.parametrize(
    ("num_images", "limit", "is_valid"),
    [
        (0, 0, True),
        (0, 1, True),
        (1, 0, False),
        (1, 1, True),
        (1, 2, True),
        (2, 1, False),
        (2, 2, True),
    ],
)
def test_limit_mm_per_prompt_apply(model_id, num_images, limit, is_valid):
    limit_mm_per_prompt = {"image": limit}

    model_config = ModelConfig(
        model=model_id,
        limit_mm_per_prompt=limit_mm_per_prompt,
    )

    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    rng = np.random.RandomState(0)
    image = random_image(rng, min_wh=128, max_wh=256)
    if num_images == 0:
        mm_data = {}
    elif num_images == 1:
        mm_data = {"image": image}
    else:
        mm_data = {"image": [image] * num_images}

    exc_ctx = (
        nullcontext()
        if is_valid
        else pytest.raises(VLLMValidationError, match="At most")
    )

    with exc_ctx:
        processor(
            "<image>" * num_images,
            mm_items=processor.info.parse_mm_data(mm_data),
            hf_processor_mm_kwargs={},
        )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2.5-VL-3B-Instruct"])
@pytest.mark.parametrize("mm_device_do_normalize", [None, True, False])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
@pytest.mark.parametrize("modality", ["image", "video"])
def test_device_normalize_rejects_non_uint8_pixels(
    model_id, mm_device_do_normalize, dtype, modality
):
    model_config = ModelConfig(
        model=model_id, mm_device_do_normalize=mm_device_do_normalize
    )
    processor = MULTIMODAL_REGISTRY.create_processor(model_config)

    pixels = np.zeros((2, 28, 28, 3), dtype=dtype)
    mm_data = (
        {"video": (torch.from_numpy(pixels), {"fps": 1.0})}
        if modality == "video"
        else {"image": pixels[0]}
    )

    exc_ctx = (
        pytest.raises(VLLMValidationError, match="--no-mm-device-do-normalize")
        if mm_device_do_normalize is not False and dtype is np.float32
        else nullcontext()
    )

    with exc_ctx:
        processor.info.parse_mm_data(mm_data)


@pytest.mark.parametrize("model_id", ["llava-hf/llava-v1.6-mistral-7b-hf"])
@pytest.mark.parametrize(
    ("user_limit", "supported_limit"),
    [
        (0, 0),
        (0, 1),
        (1, 0),  # user wants 1, model supports 0 → capped to 0
        (1, 1),
        (1, 2),
        (2, 1),  # user wants 2, model supports 1 → capped to 1
        (2, 2),
        (5, 1),  # large user limit, low model support → capped to 1
        (1, 5),
        (10, 0),  # large user limit, no model support → capped to 0
    ],
)
def test_budget_caps_prevent_dummy_input_validation_failure(
    model_id, user_limit, supported_limit, monkeypatch
):
    limit_mm_per_prompt = {"image": user_limit}

    model_config = ModelConfig(
        model=model_id,
        limit_mm_per_prompt=limit_mm_per_prompt,
    )

    processor = MULTIMODAL_REGISTRY.create_processor(model_config)
    monkeypatch.setattr(
        processor.info, "get_supported_mm_limits", lambda: {"image": supported_limit}
    )

    # This is what budget.py uses to derive mm_counts
    allowed = processor.info.allowed_mm_limits

    assert allowed["image"] <= supported_limit, (
        f"allowed_mm_limits['image']={allowed['image']} exceeds "
        f"supported_limit={supported_limit}"
    )

    assert allowed["image"] <= user_limit, (
        f"allowed_mm_limits['image']={allowed['image']} exceeds user_limit={user_limit}"
    )

    assert allowed["image"] == min(user_limit, supported_limit)


class DummyProcessor:
    def __init__(self, a: int = 0, b: int = 0) -> None:
        super().__init__()

        self.a = a
        self.b = b

    def __call__(
        self,
        a: int = 0,
        c: int = 0,
        return_tensors: str | None = None,
    ) -> dict[str, int]:
        return dict(a=a, c=c)


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])  # Dummy
@pytest.mark.parametrize(
    ("config_kwargs", "inference_kwargs", "expected_kwargs"),
    [
        ({"a": 1}, {}, {"a": 1, "b": 0}),
        ({}, {"a": 1}, {"a": 1, "b": 0}),
        # inference_kwargs should take precedence
        ({"a": 1}, {"a": 2}, {"a": 2, "b": 0}),
        # Should ignore extra kwargs
        ({"a": 1, "c": 1}, {}, {"a": 1, "b": 0}),
        ({"b": 1, "c": 1}, {}, {"a": 0, "b": 1}),
    ],
)
def test_hf_processor_init_kwargs(
    model_id,
    config_kwargs,
    inference_kwargs,
    expected_kwargs,
):
    ctx = InputProcessingContext(
        model_config=ModelConfig(model_id, mm_processor_kwargs=config_kwargs),
        tokenizer=None,
    )

    processor = ctx.get_hf_processor(
        DummyProcessor,
        **inference_kwargs,
    )
    assert processor.a == expected_kwargs["a"]
    assert processor.b == expected_kwargs["b"]


@pytest.mark.parametrize("model_id", ["Qwen/Qwen2-VL-2B-Instruct"])  # Dummy
@pytest.mark.parametrize(
    ("config_kwargs", "inference_kwargs", "expected_kwargs"),
    [
        ({"a": 1}, {}, {"a": 1, "c": 0}),
        ({}, {"a": 1}, {"a": 1, "c": 0}),
        # inference_kwargs should take precedence
        ({"a": 1}, {"a": 2}, {"a": 2, "c": 0}),
        # Should ignore extra kwargs
        ({"a": 1, "c": 1}, {}, {"a": 1, "c": 1}),
        ({"b": 1, "c": 1}, {}, {"a": 0, "c": 1}),
    ],
)
def test_hf_processor_call_kwargs(
    model_id,
    config_kwargs,
    inference_kwargs,
    expected_kwargs,
):
    ctx = InputProcessingContext(
        model_config=ModelConfig(model_id, mm_processor_kwargs=config_kwargs),
        tokenizer=None,
    )

    processor = ctx.get_hf_processor(DummyProcessor)

    result = ctx.call_hf_processor(processor, {}, inference_kwargs)
    assert result == expected_kwargs


def test_apply_matches_no_match_exits_quickly():
    """Test that _apply_matches exits quickly when no matches are found.

    Previously, _apply_matches had O(n²) behavior when no match was found
    because it would increment start_idx by 1 each iteration while
    re-scanning the entire prompt from prev_end_idx=0.

    With the fix, it should exit immediately when no match is found.
    """
    # Create a long prompt with no placeholder
    long_prompt = [1] * 10000

    # Create update looking for a placeholder that doesn't exist
    mm_prompt_updates = {"image": [[PromptReplacement("image", [0], [-1]).resolve(0)]]}

    start = time.perf_counter()
    result, _ = _apply_matches(long_prompt, mm_prompt_updates)
    elapsed = time.perf_counter() - start

    # Should complete in < 100ms (was taking seconds before the fix)
    assert elapsed < 0.1, f"_apply_matches took {elapsed:.2f}s, expected < 0.1s"
    assert flatten_2d_lists(result) == long_prompt


def test_apply_matches_many_shared_targets_scales_linearly():
    """Shared replacement targets must not trigger per-item rescanning."""
    replacement = [1] * 50
    update = PromptReplacement("image", [0], replacement)

    def measure(item_count: int) -> float:
        mm_prompt_updates = {
            "image": [[update.resolve(item_idx)] for item_idx in range(item_count)]
        }
        prompt = [0] * item_count

        start = time.perf_counter()
        result, match_result = apply_token_matches(prompt, mm_prompt_updates)
        elapsed = time.perf_counter() - start

        assert len(result) == item_count * len(replacement)
        assert all(token_id == 1 for token_id in result)
        assert match_result == {"image": [0] * item_count}

        return elapsed

    measure(100)
    small_time = measure(1_000)
    large_time = measure(4_000)

    time_ratio = large_time / small_time
    assert time_ratio < 8, f"Expected linear scaling, got {time_ratio:.1f}x"


def test_iter_token_matches_rejects_negative_start_idx():
    with pytest.raises(ValueError, match="non-negative"):
        list(iter_token_matches([1, 2, 3], [2], start_idx=-1))


def test_find_mm_placeholders_avoids_quadratic_false_prefixes():
    """Test that placeholder scanning stays linear under adversarial candidates.

    The fast-forward scan must not rescan the prompt tail per position when
    one candidate's first token never occurs (forcing a full search) while
    another's occurs at every position (forcing single-step advances).
    """
    prompt = [1] * 30_000
    mm_prompt_updates = {
        "absent": [[PromptReplacement("absent", [0], [999, 0]).resolve(0)]],
        "frequent_false_prefix": [
            [PromptReplacement("frequent_false_prefix", [0], [1, 2]).resolve(0)]
        ],
    }

    start = time.perf_counter()
    result = find_mm_placeholders(prompt, mm_prompt_updates)
    elapsed = time.perf_counter() - start

    assert result == {}
    assert elapsed < 0.5, f"find_mm_placeholders took {elapsed:.2f}s, expected < 0.5s"


@pytest.mark.parametrize(
    "prompt",
    [
        # Empty prompt: the scan loop is never entered
        [],
        # Non-empty prompt: the scan runs but never finds the first item,
        # so the second item must stay unresolved
        [1, 2, 3, 4, 5],
    ],
)
def test_find_mm_placeholders_stops_at_missing_item(prompt):
    """Test that the scan returns no placeholders once it fails to find
    an item's placeholder, leaving later items unresolved.
    """
    result = find_mm_placeholders(
        prompt,
        {
            "image": [
                [PromptReplacement("image", [0], [999]).resolve(0)],
                [PromptReplacement("image", [0], [998]).resolve(1)],
            ]
        },
    )

    assert result == {}


def test_apply_matches_many_distinct_targets_preserve_order_and_scale():
    """Distinct targets must resolve in prompt order regardless of item order
    and avoid quadratic rescanning across queues.
    """
    num_items = 256
    prompt = [42] * 4096
    step = len(prompt) // (num_items + 1)
    updates: list[Sequence] = []
    expected_tokens: list[int] = []
    prev_end = 0

    for item_idx in range(num_items):
        pos = (item_idx + 1) * step
        target_tok = 100_000 + item_idx
        prompt[pos] = target_tok

    # Assign updates in reverse order so planning must reorder matches by
    # prompt position rather than item priority.
    repl_by_pos_idx: dict[int, list[int]] = {}
    for list_idx, item_idx in enumerate(reversed(range(num_items))):
        pos = (item_idx + 1) * step
        target_tok = 100_000 + item_idx
        repl = [200_000 + list_idx, 300_000 + list_idx]
        repl_by_pos_idx[item_idx] = repl
        updates.append(
            [PromptReplacement("image", [target_tok], repl).resolve(list_idx)]
        )

    for item_idx in range(num_items):
        pos = (item_idx + 1) * step
        expected_tokens.extend(prompt[prev_end:pos])
        expected_tokens.extend(repl_by_pos_idx[item_idx])
        prev_end = pos + 1
    expected_tokens.extend(prompt[prev_end:])

    # Also include an absent target to ensure missing queues are ignored.
    updates.append(
        [PromptReplacement("image", [999_999], [888_888]).resolve(num_items)]
    )
    mm_prompt_updates = {"image": updates}

    start = time.perf_counter()
    new_tokens, match_result = apply_token_matches(prompt, mm_prompt_updates)
    elapsed = time.perf_counter() - start

    assert new_tokens == expected_tokens
    assert match_result["image"][:-1] == [0] * num_items
    assert match_result["image"][-1] is None
    assert elapsed < 0.5, f"apply_token_matches took {elapsed:.2f}s, expected < 0.5s"


def test_plan_prompt_updates_with_text_and_index_targets():
    """Verify `_plan_prompt_updates_with` handles mixed REPLACE/INSERT modes
    and `PromptIndexTargets` including `start()` rewinding `prev_end_idx`.
    """
    # 64 distinct text targets (above the multi-target indexing threshold)
    prompt_text = "x" * 2000
    items = []
    for idx in range(64):
        pos = (idx + 1) * 30
        tag = f"<{idx:02d}>"
        prompt_text = prompt_text[:pos] + tag + prompt_text[pos + len(tag) :]
        items.append(
            [PromptReplacement("image", [500 + idx], [900 + idx]).resolve(idx)]
        )
    tag_by_tok = {500 + i: f"<{i:02d}>" for i in range(64)}

    def iter_text_matches(update, start_idx: int):
        tag = tag_by_tok[update.target[0]]
        pos = prompt_text.find(tag, start_idx)
        while pos != -1:
            yield PromptTargetMatch(pos, pos + len(tag))
            pos = prompt_text.find(tag, pos + len(tag))

    planned, result = _plan_prompt_updates_with({"image": items}, iter_text_matches)
    assert result == {"image": [0] * 64}
    assert [m.match.start_idx for m in planned] == [(i + 1) * 30 for i in range(64)]

    # PromptIndexTargets.end() advances prev_end_idx, then start() rewinds to 0.
    short_prompt = [1, 2, 3]
    index_updates = {
        "image": [
            [PromptReplacement("image", [1], [10]).resolve(0)],
            [PromptReplacement("image", PromptIndexTargets.end(), [20]).resolve(1)],
            [PromptInsertion("image", PromptIndexTargets.start(), [30]).resolve(2)],
            [PromptReplacement("image", [2], [40]).resolve(3)],
        ]
    }
    new_tokens, match_result = apply_token_matches(short_prompt, index_updates)
    # [1] -> [10] leaves [10, 2, 3]; end() appends [20] -> [10, 2, 3, 20];
    # start() inserts [30] at 0 and rewinds prev_end_idx to 0; then [2] -> [40].
    assert new_tokens == [10, 2, 3, 20, 30, 1, 40, 3]
    assert match_result == {"image": [0, 0, 0, 0]}


def test_find_mm_placeholders_interleaved_modalities_and_absent_modality():
    """Interleaved modalities must match strictly left-to-right without
    overlapping, and absent modalities must not degrade scanning performance.
    """
    prompt = [
        10,
        99,
        10,
        20,  # m0 matches [10, 20] at [2, 4), beating m1 at [2, 3)
        10,
        30,
        30,  # m1 matches [10, 30, 30] at [4, 7)
        20,
        30,  # m0 item 1 matches [20, 30] at [7, 9)
        10,  # m1 item 1 matches [10] at [9, 10)
    ]
    mm_prompt_updates = {
        "m0": [
            [PromptReplacement("m0", [0], [10, 20]).resolve(0)],
            [PromptReplacement("m0", [0], [20, 30]).resolve(1)],
        ],
        "m1": [
            [PromptReplacement("m1", [0], [10]).resolve(0)],
            [PromptReplacement("m1", [0], [10, 30, 30]).resolve(1)],
            [PromptReplacement("m1", [0], [10]).resolve(2)],
        ],
        "empty_modality": [],
    }

    placeholders = find_mm_placeholders(prompt, mm_prompt_updates)
    assert [(p.item_idx, p.start_idx, p.tokens) for p in placeholders["m0"]] == [
        (0, 2, [10, 20]),
        (1, 7, [20, 30]),
    ]
    assert [(p.item_idx, p.start_idx, p.tokens) for p in placeholders["m1"]] == [
        (0, 0, [10]),
        (1, 4, [10, 30, 30]),
        (2, 9, [10]),
    ]
    assert "empty_modality" not in placeholders

    # Ensure a present modality with many items + an absent modality stays fast.
    long_prompt = [1] * 30_000
    video_updates = []
    for idx in range(500):
        pos = idx * 60 + 10
        long_prompt[pos : pos + 3] = [50, 51, 52]
        video_updates.append(
            [PromptReplacement("video", [0], [50, 51, 52]).resolve(idx)]
        )
    mixed_updates = {
        "video": video_updates,
        "absent_audio": [
            [PromptReplacement("absent_audio", [0], [999_999, 0]).resolve(0)]
        ],
    }

    start = time.perf_counter()
    found = find_mm_placeholders(long_prompt, mixed_updates)
    elapsed = time.perf_counter() - start

    assert len(found["video"]) == 500
    assert "absent_audio" not in found
    assert elapsed < 0.5, f"find_mm_placeholders took {elapsed:.2f}s, expected < 0.5s"


@pytest.mark.parametrize(
    ("token_ids", "match_ids", "start_idx", "expected"),
    [
        ([1, 2, 0, 1, 2, 3, 1, 2, 3], [1, 2, 3], 0, [(3, 6), (6, 9)]),
        ([1, 2, 1, 2], [1, 2], 0, [(0, 2), (2, 4)]),
        ([1, 1, 1], [1], 1, [(1, 2), (2, 3)]),
        ([1, 2], [1, 2, 3], 0, []),
    ],
)
def test_iter_token_matches_boundary_and_false_prefix_cases(
    token_ids, match_ids, start_idx, expected
):
    matches = list(iter_token_matches(token_ids, match_ids, start_idx=start_idx))
    assert [(m.start_idx, m.end_idx) for m in matches] == expected


class _FakeTokenizer:
    """Character-level tokenizer where "foo" merges into one token differently
    depending on whether it is followed by "d", like BPE merging "foo" in
    "food" across the search-text boundary.
    """

    _MERGES = {"food": (1000,), "foo": (101, 111, 111)}
    _INVERSE = {ids: text for text, ids in _MERGES.items()}

    def encode(self, text: str, **kwargs) -> list[int]:
        token_ids = list[int]()
        pos = 0
        while pos < len(text):
            for length in (4, 3):
                word = text[pos : pos + length]
                if word in self._MERGES:
                    token_ids.extend(self._MERGES[word])
                    pos += length
                    break
            else:
                token_ids.append(ord(text[pos]))
                pos += 1
        return token_ids

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def decode(self, token_ids: list[int], **kwargs) -> str:
        chars = list[str]()
        pos = 0
        while pos < len(token_ids):
            for length in (3, 1):
                key = tuple(token_ids[pos : pos + length])
                if key in self._INVERSE:
                    chars.append(self._INVERSE[key])
                    pos += length
                    break
            else:
                chars.append(chr(token_ids[pos]))
                pos += 1
        return "".join(chars)


class _FakeProcessingInfo:
    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer

    def get_tokenizer(self):
        return self._tokenizer


class _TextFallbackProcessor(BaseMultiModalProcessor):
    """Only `self.info.get_tokenizer()` is needed by the text fallback."""

    def __init__(self, tokenizer: _FakeTokenizer) -> None:
        self.info = _FakeProcessingInfo(tokenizer)

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        raise NotImplementedError

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        raise NotImplementedError


def _text_fallback_processor() -> BaseMultiModalProcessor:
    return _TextFallbackProcessor(_FakeTokenizer())


def test_apply_prompt_updates_falls_back_to_text_matching():
    """Test that the fallback in `_apply_prompt_updates` finds targets that
    tokenize differently inside the prompt ("foo" in "food").
    """
    processor = _text_fallback_processor()

    new_token_ids, placeholders = processor._apply_prompt_updates(
        [1000],  # "food"
        {
            "image": [
                [PromptReplacement("image", [101, 111, 111], [200, 201]).resolve(0)]
            ]
        },
    )

    assert new_token_ids == [200, 201, ord("d")]
    assert [p.to_range().offset for p in placeholders["image"]] == [0]
    assert [p.tokens for p in placeholders["image"]] == [[200, 201]]


def test_apply_prompt_updates_falls_back_with_prefix_target():
    """Test that `PromptIndexTargets.prefix` targets are resolved against the
    decoded text in the fallback path of `_apply_prompt_updates`.
    """
    processor = _text_fallback_processor()

    new_token_ids, placeholders = processor._apply_prompt_updates(
        [1000],  # "food"
        {
            "image": [
                [
                    PromptInsertion(
                        "image",
                        PromptIndexTargets.prefix([101, 111, 111]),
                        [9],
                    ).resolve(0)
                ]
            ]
        },
    )

    assert new_token_ids == [101, 111, 111, 9, ord("d")]
    assert [p.tokens for p in placeholders["image"]] == [[9]]


def test_apply_prompt_updates_falls_back_with_index_targets():
    """Test that the text resolvers of `PromptIndexTargets.start`/`end`
    match against the decoded text when another item forces the
    fallback in `_apply_prompt_updates`.
    """
    processor = _text_fallback_processor()

    new_token_ids, placeholders = processor._apply_prompt_updates(
        [1000],  # "food"
        {
            "image": [
                [PromptReplacement("image", [101, 111, 111], [200, 201]).resolve(0)],
                [PromptInsertion("image", PromptIndexTargets.end(), [9]).resolve(1)],
            ]
        },
    )

    assert new_token_ids == [200, 201, ord("d"), 9]
    assert [p.tokens for p in placeholders["image"]] == [[200, 201], [9]]


def test_text_fallback_does_not_turn_text_into_special_tokens():
    """A prompt missing its placeholder (e.g. after truncation) must not be
    fixed up by re-encoding the text spelling of special tokens.
    """
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct", limit_mm_per_prompt={"image": 1}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    prompt = [
        token_id
        for char in "<|vision_start|><|image_pad|><|vision_end|><|im_end|>"
        for token_id in tokenizer.encode(char, add_special_tokens=False)
    ]
    image = random_image(np.random.RandomState(0), min_wh=56, max_wh=57)
    inputs = ProcessorInputs(
        prompt=prompt,
        mm_data_items=processor.info.parse_mm_data({"image": image}),
    )

    with pytest.raises(PromptUpdateMismatchError, match="prompt replacement"):
        processor.apply(inputs, TimingContext(enabled=False))


def test_text_fallback_keeps_prompt_with_lossy_decode():
    """InternLM2's slow tokenizer pads special tokens with spaces when
    decoding, which must not leak into the re-encoded prompt.
    """
    ctx = build_model_context(
        "OpenGVLab/InternVL2-2B", limit_mm_per_prompt={"image": 1}
    )
    processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    tokenizer = processor.info.get_tokenizer()
    text = "<|im_start|>user\n<image>\nDescribe this image.<|im_end|>\n"
    image = random_image(np.random.RandomState(0), min_wh=448, max_wh=449)
    inputs = ProcessorInputs(
        prompt=tokenizer.encode(text, add_special_tokens=False),
        mm_data_items=processor.info.parse_mm_data({"image": image}),
    )

    token_ids = processor.apply(inputs, TimingContext(enabled=False))[
        "prompt_token_ids"
    ]

    num_patches = token_ids.count(tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"))
    image_text = "<img>" + "<IMG_CONTEXT>" * num_patches + "</img>"
    expected = tokenizer.encode(
        text.replace("<image>", image_text), add_special_tokens=False
    )
    assert token_ids == expected


class _FakeSpecialTokenizer(_FakeTokenizer):
    """Also has "<s>" as the added token 7."""

    _MERGES = {**_FakeTokenizer._MERGES, "<s>": (7,)}
    _INVERSE = {ids: text for text, ids in _MERGES.items()}

    def get_added_vocab(self) -> dict[str, int]:
        return {"<s>": 7}


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ([ord(c) for c in "<s>"], [7, 201, 100, 200]),
        ([ord("<")], [7, 201, 100, 200, ord("s"), ord(">")]),
    ],
)
def test_text_fallback_skips_occurrences_with_special_tokens(target, expected):
    """A target spelled with regular tokens matches the later text spelling,
    not the real `<s>` (or part of it) that decodes to the same text.
    """
    processor = _TextFallbackProcessor(_FakeSpecialTokenizer())

    new_token_ids, _ = processor._apply_prompt_updates(
        [7, 1000, *map(ord, "<s>")],  # "<s>food<s>", only the first is special
        {
            "image": [
                [PromptReplacement("image", target, [200]).resolve(0)],
                [PromptReplacement("image", [101, 111, 111], [201]).resolve(1)],
            ]
        },
    )

    assert new_token_ids == expected


def test_text_fallback_keeps_untouched_token_ids():
    """Tokens outside the match keep their IDs, so a text spelling of `<s>`
    elsewhere in the prompt stays plain text.
    """
    processor = _TextFallbackProcessor(_FakeSpecialTokenizer())
    spelled = [ord(c) for c in "<s>"]

    new_token_ids, _ = processor._apply_prompt_updates(
        [*spelled, 7, 1000],  # "<s><s>food", only the second is special
        {"image": [[PromptReplacement("image", [101, 111, 111], [200]).resolve(0)]]},
    )

    assert new_token_ids == [*spelled, 7, 200, ord("d")]


def test_text_fallback_keeps_whole_tokens_of_a_cut_run():
    """Only the token a match cuts is encoded again, so a text spelling of
    `<s>` in the same run stays plain text.
    """
    processor = _TextFallbackProcessor(_FakeSpecialTokenizer())
    spelled = [ord(c) for c in "<s>"]

    new_token_ids, _ = processor._apply_prompt_updates(
        [*spelled, 1000],  # "<s>food" without special tokens
        {"image": [[PromptReplacement("image", [101, 111, 111], [200]).resolve(0)]]},
    )

    assert new_token_ids == [*spelled, 200, ord("d")]


@pytest.mark.parametrize(
    ("model", "before", "spelled", "after", "placeholder"),
    [
        (
            "Qwen/Qwen2-VL-2B-Instruct",
            "𝄞𝄞𝄞𝄞𝄞",
            ["<", "|", "im", "_end", "|", ">"],
            "",
            "<|image_pad|>",
        ),
        ("llava-hf/llava-1.5-7b-hf", "", ["▁</", "s", ">"], " 𝄞𝄞𝄞", "<image>"),
    ],
)
def test_text_fallback_keeps_whole_tokens_after_split_characters(
    model, before, spelled, after, placeholder
):
    """Token boundaries inside a UTF-8 character must not stop the search for
    the whole tokens of a cut run, which also has a text spelling of a special
    token.
    """
    tokenizer = get_tokenizer(model)
    processor = _TextFallbackProcessor(tokenizer)
    kept = [
        *tokenizer.encode(before, add_special_tokens=False),
        *tokenizer.convert_tokens_to_ids(spelled),
        *tokenizer.encode(after, add_special_tokens=False),
    ]

    new_token_ids, _ = processor._apply_prompt_updates(
        [*kept, *tokenizer.encode(" seafoods", add_special_tokens=False)],
        {
            "image": [
                [
                    PromptReplacement(
                        "image",
                        tokenizer.encode("food", add_special_tokens=False),
                        [tokenizer.convert_tokens_to_ids(placeholder)],
                    ).resolve(0)
                ]
            ]
        },
    )

    assert new_token_ids[: len(kept)] == kept


@pytest.mark.parametrize(
    ("spelled", "text", "target", "content", "expected"),
    [
        ([], "seafoods", "od", "X", "seafoXs"),
        ([], "seafoods", "od", "b", "seafobs"),
        (["▁</", "s", ">"], " seafoods", "o", "X", "</s>  seafXods"),
    ],
)
def test_text_fallback_does_not_add_space_to_cut_text(
    spelled, text, target, content, expected
):
    """Text cut out of a token must not gain the leading space that
    sentencepiece adds when encoding it alone, even if it merges with the token
    before it, and a text spelling of `</s>` in the same run stays plain text.
    """
    tokenizer = get_tokenizer("llava-hf/llava-1.5-7b-hf")
    processor = _TextFallbackProcessor(tokenizer)
    kept = tokenizer.convert_tokens_to_ids(spelled)
    content = tokenizer.convert_tokens_to_ids([content])

    new_token_ids, placeholders = processor._apply_prompt_updates(
        [*kept, *tokenizer.encode(text, add_special_tokens=False)],
        {
            "image": [
                [
                    PromptReplacement(
                        "image",
                        tokenizer.encode(target, add_special_tokens=False),
                        content,
                    ).resolve(0)
                ]
            ]
        },
    )

    assert new_token_ids[: len(kept)] == kept
    assert tokenizer.decode(new_token_ids) == expected
    assert [p.tokens for p in placeholders["image"]] == [content]


class _TextProcessorKwargs(TypedDict, total=False):
    padding: bool


class _AudioProcessorKwargs(TypedDict, total=False):
    sampling_rate: int


class _ProcessorKwargs(TypedDict, total=False):
    text_kwargs: _TextProcessorKwargs
    audio_kwargs: _AudioProcessorKwargs


class _ImageProcessorKwargs(TypedDict, total=False):
    size: dict[str, int]
    min_pixels: int


class _VideoProcessorKwargs(TypedDict, total=False):
    size: dict[str, int]
    fps: float


@pytest.mark.parametrize(
    ("supported_mm_limits", "processor", "expected"),
    [
        (
            {"image": None, "video": None},
            SimpleNamespace(
                valid_processor_kwargs=_ProcessorKwargs,
                image_processor=SimpleNamespace(valid_kwargs=_ImageProcessorKwargs),
                video_processor=SimpleNamespace(valid_kwargs=_VideoProcessorKwargs),
            ),
            {
                "text_kwargs": {"padding"},
                "images_kwargs": {"size", "min_pixels"},
                "videos_kwargs": {"size", "fps"},
            },
        ),
        (
            {"image": None},
            SimpleNamespace(
                valid_processor_kwargs=_ProcessorKwargs,
                image_processor=SimpleNamespace(valid_kwargs=_ImageProcessorKwargs),
            ),
            {
                "text_kwargs": {"padding"},
                "images_kwargs": {"size", "min_pixels"},
            },
        ),
        (
            {"audio": None},
            SimpleNamespace(valid_processor_kwargs=_ProcessorKwargs),
            {
                "text_kwargs": {"padding"},
                "audio_kwargs": {"sampling_rate"},
            },
        ),
    ],
)
def test_get_supported_mm_processor_kwargs_uses_supported_modalities(
    monkeypatch: pytest.MonkeyPatch,
    supported_mm_limits: dict[str, int | None],
    processor: SimpleNamespace,
    expected: dict[str, set[str]],
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    info.__dict__["supported_mm_limits"] = supported_mm_limits
    monkeypatch.setattr(info, "get_hf_processor", lambda **_: processor)

    assert info.get_supported_mm_processor_kwargs() == expected


def test_supported_mm_processor_kwargs_is_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    expected = {"images_kwargs": {"size"}}
    calls = 0

    def get_supported_mm_processor_kwargs() -> dict[str, set[str]]:
        nonlocal calls
        calls += 1
        return expected

    monkeypatch.setattr(
        info,
        "get_supported_mm_processor_kwargs",
        get_supported_mm_processor_kwargs,
    )

    first = info.supported_mm_processor_kwargs
    second = info.supported_mm_processor_kwargs

    assert first is expected
    assert second is first
    assert calls == 1


def test_effective_mm_processor_kwargs_fill_in_processor_defaults():
    ctx = build_model_context(
        "Qwen/Qwen2-VL-2B-Instruct",
        mm_processor_kwargs={"videos_kwargs": {"fps": 1.0}},
    )
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info
    hf_processor = info.get_hf_processor()

    effective = info._get_effective_mm_processor_kwargs({})
    merged = info._merge_and_resolve_mm_processor_kwargs({})

    assert effective["videos_kwargs"]["fps"] == 1.0
    assert (
        effective["videos_kwargs"]["temporal_patch_size"]
        == hf_processor.video_processor.temporal_patch_size
    )
    assert (
        effective["images_kwargs"]["merge_size"]
        == hf_processor.image_processor.merge_size
    )
    assert "temporal_patch_size" not in merged["videos_kwargs"]


def test_effective_mm_processor_kwargs_apply_processor_level_defaults():
    ctx = build_model_context("OpenGVLab/InternVL3-1B-hf")
    info = MULTIMODAL_REGISTRY.create_processor(ctx.model_config).info

    effective = info._get_effective_mm_processor_kwargs({})

    assert info.get_hf_processor().image_processor.crop_to_patches is False
    assert effective["images_kwargs"]["crop_to_patches"] is True


def test_video_frame_limits_read_the_hf_video_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    info.__dict__["supported_mm_limits"] = {"video": None}
    monkeypatch.setattr(
        info,
        "get_hf_processor",
        lambda **_: SimpleNamespace(
            video_processor=SimpleNamespace(max_frames=384, min_frames=4)
        ),
    )

    assert info.get_video_frame_limits() == {"max_frames": 384, "min_frames": 4}


def test_video_frame_limits_skip_the_hf_processor_without_video(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    info = BaseProcessingInfo(SimpleNamespace())
    info.__dict__["supported_mm_limits"] = {"audio": None}
    calls = 0

    def get_hf_processor(**_):
        nonlocal calls
        calls += 1
        return SimpleNamespace()

    monkeypatch.setattr(info, "get_hf_processor", get_hf_processor)

    assert info.get_video_frame_limits() == {}
    assert calls == 0


def test_resolve_mm_processor_kwargs_routes_supported_flat_kwargs():
    kwargs = {
        "size": {"shortest_edge": 64},
        "padding": True,
        "sampling_rate": 16000,
        "unknown": "keep",
        "images_kwargs": {
            "size": {"longest_edge": 1024},
            "custom_image_kwarg": "keep",
        },
    }
    kwargs_before = deepcopy(kwargs)

    resolved = _resolve_mm_processor_kwargs(
        kwargs,
        supported_mm_processor_kwargs={
            "text_kwargs": {"padding"},
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
            "audio_kwargs": {"sampling_rate"},
        },
    )

    assert resolved == {
        "unknown": "keep",
        "text_kwargs": {"padding": True},
        "images_kwargs": {
            "size": {
                "shortest_edge": 64,
                "longest_edge": 1024,
            },
            "custom_image_kwarg": "keep",
        },
        "videos_kwargs": {
            "size": {"shortest_edge": 64},
        },
        "audio_kwargs": {"sampling_rate": 16000},
    }
    assert kwargs == kwargs_before

    video_kwargs = resolved["videos_kwargs"]
    image_kwargs = resolved["images_kwargs"]
    assert isinstance(video_kwargs, dict)
    assert isinstance(image_kwargs, dict)
    video_size = video_kwargs["size"]
    image_size = image_kwargs["size"]
    assert isinstance(video_size, dict)
    assert isinstance(image_size, dict)
    video_size["shortest_edge"] = 999

    assert image_size["shortest_edge"] == 64
    assert kwargs == kwargs_before


def test_resolve_mm_processor_kwargs_rejects_non_mapping_destination_scope():
    with pytest.raises(TypeError, match="images_kwargs"):
        _resolve_mm_processor_kwargs(
            {
                "size": {"shortest_edge": 64},
                "images_kwargs": 123,
            },
            supported_mm_processor_kwargs={
                "images_kwargs": {"size"},
            },
        )


def test_resolve_mm_processor_kwargs_without_schema_deduplicates_existing_scopes():
    kwargs = {
        "size": {"shortest_edge": 64},
        "num_frames": 16,
        "fps": 4,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
        "videos_kwargs": {
            "num_frames": 8,
        },
        "audio_kwargs": 123,
        "common_kwargs": {
            "fps": 2,
        },
    }
    kwargs_before = deepcopy(kwargs)

    resolved = _resolve_mm_processor_kwargs(kwargs)

    assert resolved == {
        "fps": 4,
        "images_kwargs": {
            "size": {"longest_edge": 1024},
        },
        "videos_kwargs": {
            "num_frames": 8,
        },
        "audio_kwargs": 123,
        "common_kwargs": {
            "fps": 2,
        },
    }
    assert kwargs == kwargs_before
    assert "text_kwargs" not in resolved


@pytest.mark.parametrize(
    "inference_kwargs",
    [
        {"size": {"shortest_edge": 128}},
        {"size": {"shortest_edge": 128}, "images_kwargs": None},
        {"size": {"shortest_edge": 128}, "images_kwargs": {}},
    ],
)
def test_get_merged_mm_kwargs_treats_empty_scopes_as_absent_before_routing(
    inference_kwargs: dict[str, object],
):
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 64,
                "longest_edge": 512,
            },
            "images_kwargs": {
                "size": {"longest_edge": 1024},
            },
        },
        mm_device_do_normalize=False,
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)

    merged = ctx.get_merged_mm_kwargs(
        inference_kwargs,
        supported_mm_processor_kwargs={
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
        },
    )

    assert merged == {
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 1024,
            },
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 512,
            },
        },
    }


def test_get_merged_mm_kwargs_merges_before_routing():
    mm_config = MultiModalConfig(
        mm_processor_kwargs={
            "size": {
                "shortest_edge": 64,
                "longest_edge": 512,
            },
            "images_kwargs": {
                "size": {"longest_edge": 1024},
            },
        },
        mm_device_do_normalize=False,
    )
    model_config = SimpleNamespace(get_multimodal_config=lambda: mm_config)
    ctx = InputProcessingContext(model_config, tokenizer=None)

    merged = ctx.get_merged_mm_kwargs(
        {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 768,
            },
            "images_kwargs": {
                "size": {"longest_edge": 2048},
            },
        },
        supported_mm_processor_kwargs={
            "images_kwargs": {"size"},
            "videos_kwargs": {"size"},
        },
    )

    assert merged == {
        "images_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 2048,
            },
        },
        "videos_kwargs": {
            "size": {
                "shortest_edge": 128,
                "longest_edge": 768,
            },
        },
    }


class _VisionChunkProcessor(BaseMultiModalProcessor):
    """A processor whose media parser has already converted videos to chunks."""

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        self.received_kwargs = dict(hf_kwargs)
        return BatchFeature({"chunk_values": torch.tensor([hf_kwargs["chunk_sizes"]])})

    modality = "vision_chunk"

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {"chunk_values": MultiModalFieldConfig.batched(self.modality)}

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        return [PromptReplacement(self.modality, [1], [1, 2])]


def test_epd_partition_passthrough_preserves_vision_chunk_processing():
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_cache_gb=1,
    )
    qwen_processor = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    processor = _VisionChunkProcessor(qwen_processor.info, qwen_processor.dummy_inputs)
    items = MultiModalDataParser().parse_mm_data({"vision_chunk": [{"video": "chunk"}]})
    kwargs = {
        "chunk_sizes": [3, 5],
        "images_kwargs": {"num_frames": [8, 16]},
        "audio_kwargs": {"fps": [2.0, 4.0]},
    }

    def run(hf_kwargs):
        return processor(
            [1],
            mm_items=items,
            hf_processor_mm_kwargs=hf_kwargs,
            cache=MultiModalProcessorOnlyCache(ctx.model_config),
        )

    direct = run(kwargs)
    direct_kwargs = processor.received_kwargs
    encoder = run({**kwargs, "_epd_video_partition": [1, 2]})
    assert direct_kwargs == processor.received_kwargs == kwargs
    for key in ("prompt_token_ids", "mm_hashes", "mm_placeholders"):
        assert direct[key] == encoder[key]
    assert batched_tensors_equal(
        direct["mm_kwargs"].get_data(), encoder["mm_kwargs"].get_data()
    )

    with pytest.raises(VLLMValidationError, match="does not support.*fps"):
        run({**kwargs, "fps": [2.0, 4.0], "_epd_video_partition": [1, 2]})
    with pytest.raises(VLLMValidationError, match="Invalid EPD video position"):
        run({**kwargs, "_epd_video_partition": [2, 2]})


class _DeclaredVideoProcessor(_VisionChunkProcessor):
    modality = "video"
    per_video_kwargs = {"num_frames": "video_or_flat", "fps": "video_or_flat"}

    def _apply_hf_processor_main(self, mm_items, hf_kwargs):
        self.received_kwargs = dict(hf_kwargs)
        return self.info.ctx.call_hf_processor(
            self._sample, {"videos": mm_items.get("video", [])}, hf_kwargs
        )

    @staticmethod
    def _sample(videos, **kwargs):
        options = kwargs.get("videos_kwargs", kwargs)
        frames = options["num_frames"]
        fps = options.get("fps", [1] * len(frames))
        values = [frames[i] * fps[i] for i in range(len(videos))]
        return BatchFeature({"chunk_values": torch.tensor(values).reshape(-1, 1)})


@pytest.mark.parametrize(
    ("scoped", "configured_video_kwargs"),
    [
        (False, None),
        (True, None),
        (False, {"num_frames": [8, 16]}),
        (False, {"num_frames": [8, 16], "fps": [1, 2]}),
    ],
)
def test_epd_video_declaration_enables_partition_and_cache_keys(
    scoped, configured_video_kwargs
):
    ctx = build_model_context(
        "Qwen/Qwen2.5-VL-3B-Instruct",
        mm_processor_cache_gb=1,
        limit_mm_per_prompt={"video": 2},
        mm_processor_kwargs=(
            {"videos_kwargs": configured_video_kwargs}
            if configured_video_kwargs
            else None
        ),
    )
    qwen = MULTIMODAL_REGISTRY.create_processor(ctx.model_config)
    processor = _DeclaredVideoProcessor(qwen.info, qwen.dummy_inputs)
    frames = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    metadata = {
        "fps": 2.0,
        "duration": 1.0,
        "total_num_frames": 2,
        "frames_indices": [0, 1],
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    video = (frames, metadata)
    cache = MultiModalProcessorOnlyCache(ctx.model_config)

    def options(values):
        kwargs = {"num_frames": values}
        return {"videos_kwargs": kwargs} if scoped else kwargs

    def run(indices, values, *, position=None, cache=None):
        kwargs = options(values)
        if position is not None:
            kwargs["_epd_video_partition"] = position
        return processor(
            [1] * len(indices),
            processor.info.parse_mm_data({"video": [video] * len(indices)}),
            mm_uuid_items={"video": [f"video-{i}" for i in indices]},
            hf_processor_mm_kwargs=kwargs,
            cache=cache,
        )

    # A request's flat num_frames wins over configured scoped num_frames.
    values = [32, 64] if configured_video_kwargs else [8, 16]
    inherited_fps = (configured_video_kwargs or {}).get("fps", [1, 1])
    expected = [[value * fps] for value, fps in zip(values, inherited_fps, strict=True)]
    direct = run([0, 1], values)
    assert direct["mm_kwargs"].get_data()["chunk_values"].tolist() == expected

    child = run([1], values, position=[1, 2], cache=cache)
    assert child["mm_kwargs"].get_data()["chunk_values"].tolist() == expected[1:]
    assert child["mm_hashes"]["video"] == direct["mm_hashes"]["video"][1:]
    parent = run([0, 1], values, cache=cache)
    assert parent["mm_hashes"] == direct["mm_hashes"]
    assert parent["mm_kwargs"].get_data()["chunk_values"].tolist() == expected
    applied = ctx.get_merged_mm_kwargs(processor.received_kwargs)
    applied_video = applied.get("videos_kwargs", applied)
    assert applied_video["num_frames"] == values[:1]
    if "fps" in (configured_video_kwargs or {}):
        assert applied_video["fps"] == inherited_fps[:1]
        algorithm = ctx.get_mm_config().mm_hasher_algorithm
        expected_child_key = MultiModalHasher.hash_kwargs(
            algorithm,
            mm_hash="uuid:video-1",
            num_frames=values[1],
            fps=inherited_fps[1],
        )
        assert child["mm_hashes"]["video"] == [expected_child_key]

    changed = run([0, 1], [values[0] + 8, values[1]])
    assert changed["mm_hashes"]["video"][0] != parent["mm_hashes"]["video"][0]
    assert changed["mm_hashes"]["video"][1] == parent["mm_hashes"]["video"][1]


def test_processor_inputs_hashes_partial_uuids():
    rng = np.random.RandomState(0)
    images = [random_image(rng, min_wh=8, max_wh=9) for _ in range(2)]
    inputs = ProcessorInputs(
        prompt=[],
        mm_data_items=MultiModalDataParser().parse_mm_data({"image": images}),
        mm_uuid_items={"image": ["image-uuid", None]},
    )

    assert inputs.get_mm_hashes("test-model", "blake3") == {
        "image": [
            "uuid:image-uuid",
            "content:"
            + MultiModalHasher.hash_kwargs(
                "blake3", model_id="test-model", image=images[1]
            ),
        ]
    }


def test_processor_inputs_hashes_separate_content_and_uuid_domains():
    """A caller-chosen uuid must never alias a content-addressed digest.

    Regression test for #66422: `get_mm_hashes()` used to emit content
    digests and verbatim caller uuids into the same untagged string keyspace,
    so a caller could poison the multimodal cache for later callers by
    setting `uuid` to the content digest of a target media item.
    """
    image = random_image(np.random.RandomState(0), min_wh=8, max_wh=9)
    mm_data_items = MultiModalDataParser().parse_mm_data({"image": [image]})

    content_key = ProcessorInputs(
        prompt=[],
        mm_data_items=mm_data_items,
    ).get_mm_hashes("test-model", "blake3")["image"][0]
    assert content_key.startswith("content:")

    raw_digest = MultiModalHasher.hash_kwargs(
        "blake3", model_id="test-model", image=image
    )
    assert content_key == f"content:{raw_digest}"

    # A caller sets `uuid` to the predictable content digest of the target.
    uuid_key = ProcessorInputs(
        prompt=[],
        mm_data_items=mm_data_items,
        mm_uuid_items={"image": [raw_digest]},
    ).get_mm_hashes("test-model", "blake3")["image"][0]
    assert uuid_key == f"uuid:{raw_digest}"
    assert uuid_key != content_key

    # A caller sets `uuid` to the full content-addressed key.
    aliased_key = ProcessorInputs(
        prompt=[],
        mm_data_items=mm_data_items,
        mm_uuid_items={"image": [content_key]},
    ).get_mm_hashes("test-model", "blake3")["image"][0]
    assert aliased_key != content_key


def test_processor_inputs_hashes_scope_kwargs_by_modality():
    """Changing one modality's options must not invalidate another item."""
    rng = np.random.RandomState(0)
    mm_data_items = MultiModalDataParser().parse_mm_data(
        {
            "image": [random_image(rng, min_wh=8, max_wh=9)],
            "video": [np.zeros((2, 8, 8, 3), dtype=np.uint8)],
        }
    )
    mm_uuid_items: dict[str, Sequence[str | None]] = {
        "image": ["image-uuid"],
        "video": ["video-uuid"],
    }

    def get_hashes(video_frames: int, image_size: int, video_size: int):
        return ProcessorInputs(
            prompt=[],
            mm_data_items=mm_data_items,
            mm_uuid_items=mm_uuid_items,
            media_io_kwargs={"video": {"num_frames": video_frames}},
            hf_processor_mm_kwargs={
                "images_kwargs": {"size": {"longest_edge": image_size}},
                "videos_kwargs": {"size": {"longest_edge": video_size}},
            },
        ).get_mm_hashes("test-model", "blake3")

    base = get_hashes(video_frames=4, image_size=224, video_size=224)
    changed_video = get_hashes(video_frames=16, image_size=224, video_size=448)
    changed_image = get_hashes(video_frames=4, image_size=448, video_size=224)

    assert changed_video["image"] == base["image"]
    assert changed_video["video"] != base["video"]
    assert changed_image["image"] != base["image"]
    assert changed_image["video"] == base["video"]


def test_processor_inputs_hashes_ignore_unrelated_kwargs():
    """An image-only request ignores video-only processing configuration."""
    image = random_image(np.random.RandomState(0), min_wh=8, max_wh=9)
    inputs = ProcessorInputs(
        prompt=[],
        mm_data_items=MultiModalDataParser().parse_mm_data({"image": [image]}),
        mm_uuid_items={"image": ["image-uuid"]},
        media_io_kwargs={"video": {"num_frames": 16}},
        hf_processor_mm_kwargs={"videos_kwargs": {"size": {"longest_edge": 448}}},
    )

    assert inputs.get_mm_hashes("test-model", "blake3") == {
        "image": ["uuid:image-uuid"]
    }


@pytest.mark.parametrize("video_uuid", [None, "video-uuid"], ids=["no-uuid", "uuid"])
@pytest.mark.parametrize(
    "video_media_io_kwargs",
    [{}, {"num_frames": 16}],
    ids=["no-video-kwargs", "video-kwargs"],
)
def test_processor_inputs_video_hashes_include_image_media_io_kwargs(
    video_uuid, video_media_io_kwargs
):
    """`video/jpeg` frames are decoded with `media_io_kwargs["image"]`, so
    those options must reach the video hash, also when a uuid is given."""
    mm_data_items = MultiModalDataParser().parse_mm_data(
        {"video": [np.zeros((2, 8, 8, 3), dtype=np.uint8)]}
    )

    def video_hash(background: list[int]) -> str:
        media_io_kwargs = {"image": {"rgba_background_color": background}}
        if video_media_io_kwargs:
            media_io_kwargs["video"] = video_media_io_kwargs
        return ProcessorInputs(
            prompt=[],
            mm_data_items=mm_data_items,
            mm_uuid_items={"video": [video_uuid]},
            media_io_kwargs=media_io_kwargs,
        ).get_mm_hashes("test-model", "blake3")["video"][0]

    white = video_hash([255, 255, 255])
    assert white != video_hash([0, 0, 0])


@pytest.mark.parametrize(
    ("left", "right"),
    [
        # Shifting the key/value boundary: both flatten to the dotted key
        # "mm_processor_kwargs.abc" followed by no value bytes.
        ({"ab": "c"}, {"a": "bc"}),
        # A nested mapping and a caller-supplied dotted key flatten alike.
        ({"size": {"shortest_edge": 224}}, {"size.shortest_edge": 224}),
        # A sequence and a mapping keyed by stringified indices flatten alike.
        ({"fps": [2, 4]}, {"fps": {"0": 2, "1": 4}}),
        # None contributes the key alone, which a zero-byte value also does.
        ({"video_pruning_rate": None}, {"video_pruning_rate": ""}),
        # An empty container contributes nothing, as does omitting the key.
        ({"size": {}}, {}),
    ],
)
def test_processor_inputs_hashes_distinguish_kwargs_shapes(left, right):
    """Distinct processor kwargs must not share a multi-modal hash.

    `hf_processor_mm_kwargs` is per-request input, so both the keys and the
    values here are caller-controlled. The hash is the identity of the
    processor cache entry and is mixed into the prefix-cache block key, so two
    requests sharing one is a cross-request cache hit.
    """
    image = random_image(np.random.RandomState(0), min_wh=8, max_wh=9)
    mm_data_items = MultiModalDataParser().parse_mm_data({"image": [image]})

    def hash_with(hf_processor_mm_kwargs):
        return ProcessorInputs(
            prompt=[],
            mm_data_items=mm_data_items,
            hf_processor_mm_kwargs=hf_processor_mm_kwargs,
        ).get_mm_hashes("test-model", "blake3")["image"][0]

    assert hash_with(left) != hash_with(right)


@pytest.mark.parametrize(
    ("chunked_prefill", "max_model_len", "expected_seq_len"),
    [(None, 491520, 491520), (True, 491520, 8192), (True, 128, 128), (False, 128, 128)],
)
def test_dummy_inputs_scheduler_budget(
    chunked_prefill, max_model_len, expected_seq_len, monkeypatch
):
    ctx = build_model_context(
        "llava-hf/llava-v1.6-mistral-7b-hf",
        mm_processor_kwargs=None,
        limit_mm_per_prompt={"image": 1},
    )
    ctx.model_config.max_model_len = max_model_len

    processor = MULTIMODAL_REGISTRY.create_processor(
        ctx.model_config,
        tokenizer=ctx.tokenizer,
    )
    scheduler_config = None
    if chunked_prefill is not None:
        scheduler_config = SchedulerConfig(
            max_model_len=max_model_len,
            is_encoder_decoder=False,
            max_num_batched_tokens=8192,
            max_num_seqs=1,
            enable_chunked_prefill=chunked_prefill,
        )

    monkeypatch.setattr(
        processor, "apply", lambda *args, **kwargs: {"prompt_token_ids": [7]}
    )
    result = processor.get_dummy_mm_inputs(
        {"image": 1}, scheduler_config=scheduler_config
    )
    assert len(result["prompt_token_ids"]) == expected_seq_len
