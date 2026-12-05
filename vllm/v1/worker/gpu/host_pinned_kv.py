# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory backing for CacheConfig.kv_cache_host_pinned on integrated GPUs.

The NIC can register this memory for RDMA, and the iGPU caches it in L2 on
parts with sysmem full coherency (CUDA for Tegra application note). Memory from
cudaHostAlloc is not cached in L2, which slows prefill attention and decode
over shared prefixes, since both re-read the same KV blocks.
"""

import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import pin_tensor
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

logger = init_logger(__name__)


def _unregister(address: int) -> None:
    # Like cudaFreeHost: wait for GPU work on the memory, then drop the
    # registration, or a later mapping at the same address cannot register.
    try:
        torch.accelerator.synchronize()
        torch.cuda.cudart().cudaHostUnregister(address)
    except Exception as e:  # e.g. CUDA already torn down at exit
        logger.debug("cudaHostUnregister of the KV cache failed: %s", e)


def alloc_registered_host_tensor(nbytes: int) -> torch.Tensor:
    """Zeroed int8 CUDA view of `nbytes` of THP-backed system memory registered
    with cudaHostRegister. The view keeps the host mapping alive, and the
    registration is dropped when the mapping is released."""
    logger.info_once("KV cache host-pinned: THP-backed memory, cudaHostRegister.")
    host = alloc_host_buffer(
        nbytes, transparent_hugepages=True, on_release=_unregister
    )[:nbytes]
    pin_tensor(host)
    return get_accelerator_view_from_cpu_tensor(host)
