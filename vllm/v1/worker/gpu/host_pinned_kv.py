# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host memory backing for CacheConfig.kv_cache_host_pinned on integrated GPUs.

The NIC can register this memory for RDMA, and the iGPU caches it in L2 on
parts with sysmem full coherency (CUDA for Tegra application note). Memory from
cudaHostAlloc is not cached in L2, which slows prefill attention and decode
over shared prefixes, since both re-read the same KV blocks.
"""

import functools
import mmap
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump, pin_tensor
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


class _ReleasingMmap(mmap.mmap):
    """Runs `on_release` while still mapped, right before unmapping."""

    on_release: Callable[[], None] | None = None

    def __del__(self) -> None:
        if self.on_release is not None:
            self.on_release()


def _map_host_memory(nbytes: int) -> tuple[_ReleasingMmap, torch.Tensor]:
    """Anonymous THP-backed mapping of whole pages and an int8 CPU tensor on it.
    Not populated here: cudaHostRegister faults in every page it pins."""
    buf = _ReleasingMmap(
        -1,
        round_up(max(nbytes, 1), mmap.PAGESIZE),
        flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
    )
    # Keep the pinned pages out of fork() children and of core dumps.
    buf.madvise(mmap.MADV_DONTFORK)
    exclude_from_core_dump(buf)
    try:
        buf.madvise(mmap.MADV_HUGEPAGE)
    except OSError as e:
        logger.warning("MADV_HUGEPAGE failed: %s", e)
    return buf, torch.frombuffer(buf, dtype=torch.int8)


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
    buf, host = _map_host_memory(nbytes)
    host = host[:nbytes]
    pin_tensor(host)
    # Only a registered mapping is unregistered on release.
    buf.on_release = functools.partial(_unregister, host.data_ptr())
    return get_accelerator_view_from_cpu_tensor(host)
