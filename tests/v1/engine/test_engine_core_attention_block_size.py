# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression for the engine-core cache-manager imports.

A real EngineCore init reads the scheduler's KV cache managers to derive
``cache_config.effective_attention_block_size``
(``EngineCore._initialize_effective_attention_block_size``), and the external
``get_kv_cache_group_metadata`` API classifies them with
``get_kv_cache_kind``. Both symbols live in
``vllm.v1.core.single_type_kv_cache_manager`` and must be imported by
``vllm.v1.engine.core``; mock-based engine tests never reach the engine-init
path, so the missing import is caught here on the CPU host.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.kv_connector.unit.utils import make_kv_cache_group
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.engine import core as engine_core
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _bare_full_attention_manager(block_size: int) -> FullAttentionManager:
    """An isinstance-real FullAttentionManager without building a real pool."""
    manager = object.__new__(FullAttentionManager)
    manager.block_size = block_size
    return manager


def test_engine_core_imports_the_cache_manager_symbols():
    """The module attributes exist (the import block was dropped once)."""
    assert engine_core.FullAttentionManager is FullAttentionManager
    assert callable(engine_core.get_kv_cache_kind)


def test_initialize_effective_attention_block_size_reads_full_attention_managers():
    """The init helper filters the scheduler's managers with the real class."""
    cache_config = SimpleNamespace(effective_attention_block_size=None)
    engine = SimpleNamespace(
        vllm_config=SimpleNamespace(cache_config=cache_config),
        scheduler=SimpleNamespace(
            kv_cache_manager=SimpleNamespace(
                coordinator=SimpleNamespace(
                    single_type_managers=[
                        SimpleNamespace(block_size=64),  # not full attention
                        _bare_full_attention_manager(32),
                    ]
                )
            )
        ),
    )
    engine_core.EngineCore._initialize_effective_attention_block_size(engine)
    assert cache_config.effective_attention_block_size == 32


def test_get_kv_cache_group_metadata_classifies_managers():
    """The external metadata API resolves kinds with get_kv_cache_kind."""
    block_size = 16
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    group = make_kv_cache_group(["layer"], spec)
    kv_cache_config = SimpleNamespace(kv_cache_groups=[group])
    engine = SimpleNamespace(
        scheduler=SimpleNamespace(
            kv_cache_config=kv_cache_config,
            kv_cache_manager=SimpleNamespace(
                coordinator=SimpleNamespace(
                    single_type_managers=[_bare_full_attention_manager(block_size)]
                )
            ),
        )
    )
    metadata = engine_core.EngineCore.get_kv_cache_group_metadata(engine)
    assert len(metadata) == 1
    assert metadata[0]["block_size"] == block_size
    assert metadata[0]["kind"]
