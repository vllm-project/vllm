# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys

import pytest

from vllm.v1.core.kv_cache_manager import KVCacheManager, create_kv_cache_manager

from .kv_cache_test_utils import make_kv_cache_config


@pytest.mark.cpu_test
def test_kv_cache_manager_without_native_extension(monkeypatch):
    adapter = "vllm.v1.core.rust_kv_cache_manager"
    extension = "vllm._rust_kv_cache"
    monkeypatch.delitem(sys.modules, adapter, raising=False)
    monkeypatch.setitem(sys.modules, extension, None)
    kwargs = dict(
        kv_cache_config=make_kv_cache_config(16, 32),
        max_model_len=256,
        scheduler_block_size=16,
        hash_block_size=16,
    )

    monkeypatch.delenv("VLLM_USE_RUST_KV_CACHE_MANAGER", raising=False)
    assert type(create_kv_cache_manager(**kwargs)) is KVCacheManager
    assert adapter not in sys.modules

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "auto")
    assert type(create_kv_cache_manager(**kwargs)) is KVCacheManager

    monkeypatch.setenv("VLLM_USE_RUST_KV_CACHE_MANAGER", "1")
    with pytest.raises(ModuleNotFoundError) as exc:
        create_kv_cache_manager(**kwargs)
    assert exc.value.name == extension
