# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from multiprocessing import shared_memory
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.custom_all_reduce import _all_ranks_true
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import pin_tensor, unpin_tensor
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


class PinnedHostAllReduce:
    """All-reduce of small messages for two GPUs on one node without peer access.

    Without peer access the custom all-reduce cannot start and NCCL stages every
    all-reduce through host memory. Here both ranks map one shared-memory segment
    as pinned, device-mapped memory and exchange their inputs through it in a
    single kernel with no host synchronization, so calls can be captured in CUDA
    graphs. Both ranks add in float32 and round once, which is NCCL's two-rank
    sum, so results match NCCL bitwise. Larger messages stay on NCCL.

    All calls on an instance must be stream-ordered: eager calls and graphs on
    the model stream are, and `graph_capture()` orders its capture stream after
    the model stream on entry and before it on exit.
    """

    _SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
    # One block exchanges the whole message. On RTX 3080 pairs (PCIe Gen4) this
    # beats NCCL up to here: 16 decode tokens at hidden size 2048 in bfloat16.
    MAX_SIZE = 64 * 1024
    # The two flags; must match kDataOffset in csrc/pinned_host_all_reduce.cu.
    _DATA_OFFSET = 4096

    def __init__(self, group: ProcessGroup, device: torch.device) -> None:
        """Collective over `group`, a CPU group of two ranks. A failure on
        either rank disables the backend on both."""
        self.disabled = True
        self._shm: shared_memory.SharedMemory | None = None
        self._host: torch.Tensor | None = None
        self._buffer: torch.Tensor | None = None
        self._pinned = False
        if not current_platform.is_cuda() or dist.get_world_size(group) != 2:
            return
        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.warning(
                "Pinned-host all-reduce is disabled because the two ranks are "
                "not on the same node."
            )
            return

        self.rank = dist.get_rank(group)
        size = self._DATA_OFFSET + 4 * self.MAX_SIZE
        name: list[str | None] = [None]
        if self.rank == 0:
            try:
                self._shm = shared_memory.SharedMemory(create=True, size=size)
                name[0] = self._shm.name
            except OSError as e:
                logger.warning("Pinned-host all-reduce is disabled: %s", e)
        try:
            dist.broadcast_object_list(
                name, src=dist.get_global_rank(group, 0), group=group
            )
            mapped = name[0] is not None and self._map(name[0], size, device)
            # Also a barrier: the segment can be unlinked once both ranks mapped it.
            ok = _all_ranks_true(group, mapped)
        finally:
            if self.rank == 0 and self._shm is not None:
                self._shm.unlink()
        if not ok:
            self.close()
            return
        self.disabled = False
        logger.info_once("Pinned-host all-reduce is enabled.", scope="local")

    def _map(self, name: str, size: int, device: torch.device) -> bool:
        try:
            if self._shm is None:
                # Python tracks shared memory it did not create; see shm_broadcast.
                with patch(
                    "multiprocessing.resource_tracker.register",
                    lambda *args, **kwargs: None,
                ):
                    self._shm = shared_memory.SharedMemory(name=name)
            self._host = torch.frombuffer(self._shm.buf, dtype=torch.uint8, count=size)
            with torch.accelerator.device_index(device.index):
                pin_tensor(self._host)
                self._pinned = True
                # Unpinned, the view would be a private copy.
                if not self._host.is_pinned():
                    raise RuntimeError("cudaHostRegister did not pin the buffer")
                self._buffer = get_accelerator_view_from_cpu_tensor(self._host)
            self._seq = torch.zeros(1, dtype=torch.int64, device=device)
            return True
        except Exception as e:
            logger.warning("Pinned-host all-reduce is disabled: %s", e)
            return False

    def should_use(self, inp: torch.Tensor) -> bool:
        # Must not depend on the address: both ranks have to take the same path.
        nbytes = inp.numel() * inp.element_size()
        return (
            not self.disabled
            and inp.dtype in self._SUPPORTED_DTYPES
            and inp.is_contiguous()
            and 0 < nbytes <= self.MAX_SIZE
            and nbytes % 16 == 0
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        # The kernel needs 16-byte aligned tensors; only offset views are copied.
        if inp.data_ptr() % 16:
            inp = inp.clone()
        out = torch.empty_like(inp)
        ops.pinned_host_all_reduce(inp, out, self._buffer, self._seq, self.rank)
        return out

    def close(self) -> None:
        self.disabled = True
        self._buffer = None
        if self._pinned:
            unpin_tensor(self._host)
            self._pinned = False
        self._host = None
        if self._shm is not None:
            self._shm.close()
            self._shm = None
