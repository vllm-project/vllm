# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys

import pytest
import torch

import vllm._custom_ops as ops

# CUDA cudaDeviceAttr enum values:
# https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__TYPES.html
CUDA_DEV_ATTR_WARP_SIZE = 10
CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT = 16
CUDA_DEV_ATTR_PCI_BUS_ID = 33
CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR = 75
CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR = 76

requires_nvidia_cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA device",
)


@requires_nvidia_cuda
def test_get_device_attribute_across_attributes():
    """Querying different attributes in one process must not return stale values."""
    props = torch.cuda.get_device_properties(0)

    max_smem = ops.get_max_shared_memory_per_block_device_attribute(0)
    sm_count = ops.get_device_attribute(CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, 0)
    cc_major = ops.get_device_attribute(CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, 0)
    cc_minor = ops.get_device_attribute(CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, 0)
    warp_size = ops.get_device_attribute(CUDA_DEV_ATTR_WARP_SIZE, 0)

    assert max_smem == props.shared_memory_per_block_optin > 0
    assert sm_count == props.multi_processor_count
    assert cc_major == props.major
    assert cc_minor == props.minor
    assert warp_size == props.warp_size


@requires_nvidia_cuda
@pytest.mark.parametrize("mode", ["smem_first", "sm_count_first", "cc_major_first"])
def test_get_device_attribute_call_order_independent(mode: str):
    """Verify in fresh subprocesses that call order does not poison later calls."""
    script = f"""
import torch
import vllm._custom_ops as ops

props = torch.cuda.get_device_properties(0)
mode = {mode!r}

if mode == "smem_first":
    max_smem = ops.get_max_shared_memory_per_block_device_attribute(0)
    sm_count = ops.get_device_attribute({CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT}, 0)
    cc_major = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR}, 0)
    cc_minor = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR}, 0)
elif mode == "sm_count_first":
    sm_count = ops.get_device_attribute({CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT}, 0)
    max_smem = ops.get_max_shared_memory_per_block_device_attribute(0)
    cc_major = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR}, 0)
    cc_minor = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR}, 0)
elif mode == "cc_major_first":
    cc_major = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR}, 0)
    cc_minor = ops.get_device_attribute({CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR}, 0)
    max_smem = ops.get_max_shared_memory_per_block_device_attribute(0)
    sm_count = ops.get_device_attribute({CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT}, 0)

assert max_smem == props.shared_memory_per_block_optin > 0
assert sm_count == props.multi_processor_count
assert cc_major == props.major
assert cc_minor == props.minor
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@requires_nvidia_cuda
def test_get_device_attribute_current_and_all_devices():
    """Verify explicit device IDs and device_id=-1 across all available GPUs."""
    num_devices = torch.accelerator.device_count()
    original_device = torch.accelerator.current_device_index()
    try:
        for dev in range(num_devices):
            torch.accelerator.set_device_index(dev)
            other = (dev + 1) % num_devices

            for device_arg, expected_dev in ((-1, dev), (other, other)):
                props = torch.cuda.get_device_properties(expected_dev)
                assert (
                    ops.get_device_attribute(CUDA_DEV_ATTR_PCI_BUS_ID, device_arg)
                    == props.pci_bus_id
                )
                assert (
                    ops.get_device_attribute(
                        CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, device_arg
                    )
                    == props.multi_processor_count
                )
                assert (
                    ops.get_device_attribute(
                        CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, device_arg
                    )
                    == props.major
                )
                assert (
                    ops.get_device_attribute(
                        CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, device_arg
                    )
                    == props.minor
                )
                assert (
                    ops.get_max_shared_memory_per_block_device_attribute(device_arg)
                    == props.shared_memory_per_block_optin
                    > 0
                )
    finally:
        torch.accelerator.set_device_index(original_device)
