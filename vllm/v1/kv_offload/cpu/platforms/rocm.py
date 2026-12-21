# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm overrides for the CUDA-API implementation.

ROCm exposes the same `torch.cuda` and `CudaRTLibrary` (HIP) surface, so only
the differences live here: ROCm host mappings are not dereferenceable by the
Triton kernel, and neither the shared mmap region nor deferred host setup is
used.
"""

from collections.abc import Sequence

from vllm import _custom_ops as ops
from vllm.v1.kv_offload.cpu.platforms.base import RuntimeCapabilities
from vllm.v1.kv_offload.cpu.platforms.cuda import CopySelection, CudaRuntime


class RocmRuntime(CudaRuntime):
    """Platform services for ROCm GPUs."""

    # Deferred host setup, the only caller of capture relaxation, is off.
    capabilities = RuntimeCapabilities(cpu_offload=True)

    def _select_copy(
        self,
        device_to_cpu: bool,
        host_memory_is_pinned: bool,
        page_sizes: Sequence[int],
    ) -> CopySelection:
        # ops.swap_blocks_batch does not pass hipMemcpyFlagExtPreferCE, so
        # HIP 7.16+ can execute hipMemcpyBatchAsync as a blit kernel on CUs
        # (see simple_kv_offload/cuda_mem_ops.py).
        return CopySelection(ops.swap_blocks_batch, may_use_compute_units=True)
