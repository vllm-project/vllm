# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side path switch of the Ergo XPU Triton kernels.

Every kernel has a tensor-descriptor path and a pointer path (RFC
https://github.com/vllm-project/vllm/issues/42545) that compute the same
values in the same order. The descriptor path is taken where
`use_tensor_descriptor()` holds (`VLLM_TRITON_USE_TD`; unset = on for XPU)
and the operands can back a descriptor.
"""


def use_kernel_td(*tensors) -> bool:
    """Whether a launch takes its tensor-descriptor path for these operands
    (`None` entries are ignored)."""
    from vllm.triton_utils import tensor_descriptor_compatible, use_tensor_descriptor

    return use_tensor_descriptor() and tensor_descriptor_compatible(*tensors)
