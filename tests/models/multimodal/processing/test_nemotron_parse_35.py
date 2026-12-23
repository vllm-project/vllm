# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Processing tests for Nemotron Parse 3.5."""

from types import SimpleNamespace

import pytest
from transformers import BatchFeature

from vllm.model_executor.models.nemotron_parse3_5 import (
    NemotronParseProcessingInfo,
    RadioMBartPrefixMultiModalProcessor,
)
from vllm.multimodal.processing import BaseProcessingInfo


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("navit_packing", False),
        ("navit_coordinate_frame", "canvas"),
        ("navit_padding_mode", "center"),
        ("do_normalize", False),
    ],
)
def test_causal_prefix_rejects_incompatible_processor_settings(
    monkeypatch: pytest.MonkeyPatch, setting: str, value: object
) -> None:
    image_processor = SimpleNamespace(
        navit_packing=True,
        navit_coordinate_frame="content_normalized",
        navit_padding_mode="top_left_white",
        do_normalize=True,
    )
    setattr(image_processor, setting, value)
    monkeypatch.setattr(
        BaseProcessingInfo,
        "get_hf_processor",
        lambda self, **kwargs: SimpleNamespace(image_processor=image_processor),
    )
    info = NemotronParseProcessingInfo.__new__(NemotronParseProcessingInfo)
    monkeypatch.setattr(
        info,
        "get_hf_config",
        lambda: SimpleNamespace(navit_packing=True),
    )

    with pytest.raises(ValueError, match=f"requires {setting}="):
        info.get_hf_processor()


def test_causal_prefix_fields_config_handles_empty_cached_hf_inputs() -> None:
    processor = RadioMBartPrefixMultiModalProcessor.__new__(
        RadioMBartPrefixMultiModalProcessor
    )
    processor.info = SimpleNamespace(
        get_hf_config=lambda: SimpleNamespace(encoder=SimpleNamespace(patch_size=16))
    )

    fields = processor._get_mm_fields_config(BatchFeature(), {})

    assert getattr(fields["pixel_values"].field, "slices") == []  # noqa: B009
