# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.parallel_state import cleanup_dist_env_and_memory
from vllm.platforms import current_platform


@pytest.mark.parametrize("available", [True, False])
def test_accelerator_caches_need_an_accelerator(
    monkeypatch: pytest.MonkeyPatch, available: bool
):
    """An out-of-tree platform can run on a host without a torch accelerator,
    where emptying the accelerator caches raises."""
    empty_cache, empty_host_cache = Mock(), Mock()
    monkeypatch.setattr(type(current_platform), "is_cpu", lambda self: False)
    monkeypatch.setattr("vllm.triton_utils.HAS_TRITON", False)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: available)
    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)
    monkeypatch.setattr(torch.accelerator, "empty_host_cache", empty_host_cache)

    cleanup_dist_env_and_memory()

    assert empty_cache.call_count == int(available)
    assert empty_host_cache.call_count == int(available)
