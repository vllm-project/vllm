# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial

import pytest


@pytest.fixture(params=["python", "rust"])
def make_manager(request):
    """Run shared KV cache behavior against both backends without fallback."""
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    from .kv_cache_test_utils import _make_manager

    if request.param == "python":
        return partial(_make_manager, KVCacheManager)

    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager

    return partial(_make_manager, RustKVCacheManager)
