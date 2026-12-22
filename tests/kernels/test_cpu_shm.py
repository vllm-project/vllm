# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import uuid

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

current_platform.import_kernels()

if not hasattr(torch.ops._C, "shm_all_gather"):
    pytest.skip("SHM ops are not built for this CPU", allow_module_level=True)


@pytest.fixture(scope="module")
def shm_handle():
    """A single-rank SHM group, which has no peers to join."""
    name = f"test-cpu-shm-{uuid.uuid4().hex}"
    return torch.ops._C.init_shm_manager(name, 1, 0, 1)


def test_shm_all_gather_rejects_empty_input():
    """Validation precedes the handle lookup, so no SHM group is needed."""
    with pytest.raises(RuntimeError, match="input must not be empty"):
        torch.ops._C.shm_all_gather(0, torch.empty(0), torch.empty(0))


@pytest.mark.parametrize("dst", [-1, 1])
def test_shm_send_rejects_invalid_dst(shm_handle, dst):
    with pytest.raises(RuntimeError, match="invalid dst rank"):
        torch.ops._C.shm_send_tensor_list(shm_handle, [torch.ones(1)], dst)


@pytest.mark.parametrize("src", [-1, 1])
def test_shm_recv_rejects_invalid_src(shm_handle, src):
    with pytest.raises(RuntimeError, match="invalid src rank"):
        torch.ops._C.shm_recv_tensor_list(shm_handle, src)
