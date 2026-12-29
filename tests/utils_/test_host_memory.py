# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils import host_memory

from ..utils import create_new_process_for_each_test


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="CUDA/ROCm only")
@create_new_process_for_each_test("spawn")
def test_failed_registration_does_not_fail_next_kernel():
    """A failed (un)registration must not leave its error pending for the next
    kernel launch check to raise."""
    tensor = torch.empty(1 << 20, dtype=torch.uint8)
    host_memory.pin_tensor(tensor)
    try:
        # Registering the same range again fails on CUDA and ROCm.
        with pytest.raises(RuntimeError, match="Host memory registration failed"):
            host_memory.pin_tensor(tensor)
        x = torch.arange(1024, device="cuda", dtype=torch.float32)
        assert (x * 2).sum().item() == 1023 * 1024
    finally:
        host_memory.unpin_tensor(tensor)
    with pytest.raises(RuntimeError, match="Host memory unregistration failed"):
        host_memory.unpin_tensor(tensor)
    assert torch.ones(8, device="cuda").sum().item() == 8
