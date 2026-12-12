# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from pydantic import ValidationError

from vllm.config import CacheConfig


@pytest.mark.parametrize("kv_cache_memory_bytes", [0, -1])
def test_non_positive_kv_cache_memory_bytes_is_rejected(kv_cache_memory_bytes):
    """A budget that is not a positive number of bytes reserves nothing and
    has no meaning; None (the default) remains the way to request automatic
    sizing."""
    with pytest.raises(ValidationError, match="greater than 0"):
        CacheConfig(kv_cache_memory_bytes=kv_cache_memory_bytes)


def test_unset_and_positive_kv_cache_memory_bytes_are_valid():
    assert CacheConfig().kv_cache_memory_bytes is None
    assert CacheConfig(kv_cache_memory_bytes=None).kv_cache_memory_bytes is None
    assert CacheConfig(kv_cache_memory_bytes=1 << 30).kv_cache_memory_bytes == 1 << 30
