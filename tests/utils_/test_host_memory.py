# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils import host_memory
from vllm.utils.host_memory import empty_pinned
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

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


requires_cuda_alike = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not is_pin_memory_available(),
    reason="needs pinned memory on CUDA/ROCm",
)

# torch's caching host allocator would pin 128 MiB for this.
JUST_OVER_A_POWER_OF_TWO = (64 << 20) + 4096


def _caching_allocator_bytes() -> int:
    return torch.cuda.host_memory_stats().get("active_bytes.current", 0)


@requires_cuda_alike
def test_pins_outside_the_caching_allocator():
    before = _caching_allocator_bytes()
    host = empty_pinned(JUST_OVER_A_POWER_OF_TWO, torch.uint8)

    assert host.is_pinned()
    assert host.untyped_storage().nbytes() == JUST_OVER_A_POWER_OF_TWO
    assert _caching_allocator_bytes() == before


@requires_cuda_alike
@pytest.mark.parametrize(
    ("size", "stride"),
    [((7,), None), ((3, 5), None), ((4, 6), (1, 4)), ((0, 4), None)],
    ids=["vector", "matrix", "column-major", "empty"],
)
def test_round_trips_through_the_device(size, stride):
    dtype = torch.bfloat16
    host = empty_pinned(size, dtype, stride=stride)
    assert host.shape == size
    if stride is not None:
        assert host.stride() == stride

    device = current_platform.device_type
    source = torch.randint(-100, 100, size, device=device).to(dtype)
    host.copy_(source, non_blocking=True)
    torch.accelerator.synchronize()
    assert torch.equal(host.to(device), source)


@requires_cuda_alike
@pytest.mark.parametrize("stride", [(-1,), (1 << 62,)], ids=["negative", "past-size_t"])
def test_refuses_a_span_it_cannot_allocate(stride):
    with pytest.raises(ValueError, match="cannot pin"):
        empty_pinned(4, torch.float32, stride=stride)


@requires_cuda_alike
def test_the_device_sees_the_same_memory_through_uva():
    host = empty_pinned(1024, torch.int32)
    host.copy_(torch.arange(1024, dtype=torch.int32))
    view = get_accelerator_view_from_cpu_tensor(host)
    assert torch.equal(view.cpu(), host)

    host[0] = -1
    assert view[0].item() == -1


@requires_cuda_alike
def test_memory_outlives_the_tensor_while_a_view_remains(monkeypatch):
    gc.collect()  # free earlier tests' buffers, so an address is counted once
    cudart = host_memory._cudart()
    free_host = cudart.cudaFreeHost
    freed: list[int] = []

    def counting_free(ptr: int) -> int:
        freed.append(ptr)
        return free_host(ptr)

    monkeypatch.setattr(cudart, "cudaFreeHost", counting_free)
    host = empty_pinned(256, torch.int32)
    ptr = host.data_ptr()
    host.copy_(torch.arange(256, dtype=torch.int32))
    tail = host[128:]
    del host
    gc.collect()

    assert torch.equal(tail, torch.arange(128, 256, dtype=torch.int32))
    assert ptr not in freed

    del tail
    gc.collect()
    assert freed.count(ptr) == 1
