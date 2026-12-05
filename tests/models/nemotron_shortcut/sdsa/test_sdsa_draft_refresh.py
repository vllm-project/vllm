# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SDSA builders refresh draft decode metadata in place only where the KV
cache layout keeps the block table's slots: under a block-outer layout the
later draft steps would write at the first step's slots. CPU only."""

import pytest

from vllm.config import VllmConfig
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
    in_place_draft_refresh_supported,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


@pytest.mark.parametrize("layout", list(KVCacheLayout), ids=lambda layout: layout.name)
def test_in_place_refresh_only_without_block_outer_layout(layout) -> None:
    config = VllmConfig()
    config.cache_config.kv_cache_layout = layout.name  # as the engine resolves it
    assert in_place_draft_refresh_supported(config) is not layout.is_block_outermost


def test_unresolved_layout_keeps_in_place_refresh() -> None:
    """Without an engine the layout is unresolved: the default layer-compact."""
    assert in_place_draft_refresh_supported(VllmConfig()) is True


def test_block_outer_layouts_exist() -> None:
    """The guard has a layout to guard against."""
    assert any(layout.is_block_outermost for layout in KVCacheLayout)
