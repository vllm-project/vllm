# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.utils.torch_utils import (
    create_kv_caches_with_random,
    create_kv_caches_with_random_flash,
)


@pytest.fixture()
def kv_cache_factory():
    return create_kv_caches_with_random


@pytest.fixture()
def kv_cache_factory_flashinfer():
    return create_kv_caches_with_random_flash


@pytest.fixture(autouse=True)
def _restore_torch_defaults():
    """Undo `torch.set_default_dtype` / `set_default_device` calls in a test.

    Several tests here set process-wide defaults without restoring them, and
    the leaked bfloat16 default breaks later tests that build fp32 tensors
    with `torch.ones(...)` / `torch.randn(...)`.
    """
    dtype, device = torch.get_default_dtype(), torch.get_default_device()
    try:
        yield
    finally:
        torch.set_default_dtype(dtype)
        torch.set_default_device(device)
