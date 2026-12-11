# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the kpool indexer's kernel block selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if current_platform.is_xpu():
    pytest.skip(
        "GLM-5.3-Flash does not currently support XPU.", allow_module_level=True
    )

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.models.glm5next.common.attention import Glm5NextIndexerCache
from vllm.v1.attention.backends.mla import indexer as indexer_mod
from vllm.v1.attention.backends.mla.indexer import Glm5NextIndexerBackend
from vllm.v1.kv_cache_interface import MLAAttentionSpec
from vllm.v1.worker.utils import select_common_block_size

pytestmark = pytest.mark.cpu_test

# ``index_kpool`` of zai-org/GLM-5.3-Flash: one indexer state pools 4
# compressed states (hence a kernel block is page * 4 tokens).
INDEX_KPOOL = 4

# The hybrid KDA/mamba manager floors at TP8..TP1; 640 is the geometry of the
# original report ("the 640-token block table").
TP_FLOOR_MANAGER_BLOCKS = [640, 1152, 2176, 4352]


def _mock_rocm_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    # Platform predicates are mutually exclusive in production. Override both
    # so these ROCm policy tests do not inherit CUDA capabilities from the CI
    # host running them (same approach as test_deepseek_v4_rocm_adaptive).
    monkeypatch.setattr(indexer_mod.current_platform, "is_cuda", lambda: False)
    monkeypatch.setattr(indexer_mod.current_platform, "is_rocm", lambda: True)


def _kpool_storage_spec(manager_block: int) -> MLAAttentionSpec:
    """Real Glm5NextIndexerCache spec for the given cache block size."""
    with set_current_vllm_config(VllmConfig()):
        cache = Glm5NextIndexerCache(
            head_dim=128,
            dtype=torch.bfloat16,
            prefix="model.layers.0.indexer.k_cache_probe",
            cache_config=SimpleNamespace(block_size=manager_block),
            index_kpool=INDEX_KPOOL,
        )
        spec = cache.get_kv_cache_config(VllmConfig()).spec
    assert isinstance(spec, MLAAttentionSpec)
    return spec


@pytest.mark.parametrize("manager_block", TP_FLOOR_MANAGER_BLOCKS)
def test_kpool_group_maps_pool_pages(
    monkeypatch: pytest.MonkeyPatch, manager_block: int
):
    """The bug: on ROCm, kpool groups must get 128/256 - not the 640-4352
    manager block - as their kernel block size.

    Manager-granular selection is what made the block table address manager
    blocks while the kpool writer and the index-cache gather read pool pages,
    aliasing every cache column past the request's row.
    """
    _mock_rocm_platform(monkeypatch)
    spec = _kpool_storage_spec(manager_block)
    expected = 256 if manager_block % 256 == 0 else 128

    # The kpool group's AttentionGroup selects its kernel block this way.
    selected = [
        # indexer backend has no impl class
        select_common_block_size(manager_block, [Glm5NextIndexerBackend], [spec])  # type: ignore[type-abstract]
    ]
    assert selected == [expected]
    assert selected != [manager_block]
    # The hybrid block-table split stays integral.
    assert manager_block % selected[0] == 0
