# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-staged all-reduce for tensor-parallel groups on GPUs without peer access.

Without peer access the custom all-reduce is off, and NCCL stages large
all-reduces through host memory in small proxy-driven steps. This backend does
a reduce-scatter plus all-gather through one pinned, shared host segment with
the copy engines instead, for the 2-64 MiB all-reduces of prefill.

Enabled with `VLLM_ALLREDUCE_USE_HOST_STAGED=1` and used only when all ranks
are on one node, no rank has peer access to another GPU, and the group has at
least `min_world_size` ranks. A tensor takes this path when it is contiguous
fp16/bf16/fp32, `min_bytes` to `max_bytes` large, its numel divides by the
world size, and no CUDA graph is being captured: the path synchronizes the
host, so captured decode all-reduces stay on NCCL. The decision depends only on
shape and dtype, so all ranks take the same path.
"""

import mmap
import os
import uuid

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

_HDR = 4096
_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MiB = 1024 * 1024


def _all_ranks_true(group: ProcessGroup, value: bool) -> bool:
    flag = torch.tensor([int(value)], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
    return bool(flag.item())


class HostStagedAllReduce:
    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        min_world_size: int = 8,
        min_bytes: int = 2 * _MiB,
        max_bytes: int = 64 * _MiB,
    ):
        """Set up the shared host segment, or stay disabled.

        Args:
            group: CPU (gloo) group of the tensor-parallel ranks.
            device: CUDA device of this rank.
            min_world_size: Smallest group that uses this path.
            min_bytes: Smallest tensor that uses this path.
            max_bytes: Largest tensor that uses this path, and the size of each
                rank's host slot.

        """
        from vllm.distributed.parallel_state import in_the_same_node_as

        self.disabled = True
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.min_bytes = min_bytes
        self.max_bytes = max_bytes
        self.seq = 0
        if self.world_size < min_world_size:
            return
        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.info("Host-staged all-reduce disabled: the group spans nodes.")
            return
        # Peer access is directed, so the ranks agree on one answer before any
        # of them allocates.
        index = device.index if device.index is not None else 0
        no_peer = not any(
            torch.cuda.can_device_access_peer(index, j)
            for j in range(torch.accelerator.device_count())
            if j != index
        )
        if not _all_ranks_true(group, no_peer):
            logger.info(
                "Host-staged all-reduce disabled: GPU peer access is available."
            )
            return

        # One slot per rank for its input, plus one for the reduced result.
        size = _HDR + (self.world_size + 1) * max_bytes
        names = [f"/dev/shm/vllm_host_staged_ar_{uuid.uuid4().hex}"]
        dist.broadcast_object_list(
            names, src=dist.get_global_rank(group, 0), group=group
        )
        if self.rank == 0:
            with open(names[0], "wb") as f:
                f.truncate(size)
        dist.barrier(group=group)
        fd = os.open(names[0], os.O_RDWR)
        try:
            self._mm = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(names[0])
        self._host = torch.frombuffer(self._mm, dtype=torch.uint8)
        err = torch.cuda.cudart().cudaHostRegister(
            self._host.data_ptr(), self._host.numel(), 0
        )
        if not _all_ranks_true(group, err == 0):
            if err == 0:
                torch.cuda.cudart().cudaHostUnregister(self._host.data_ptr())
            logger.warning(
                "Host-staged all-reduce disabled: cudaHostRegister failed (%d).",
                int(err),
            )
            return
        self._flags = np.frombuffer(self._mm, dtype=np.int64, count=_HDR // 8)
        self.disabled = False
        logger.info(
            "Host-staged all-reduce enabled for %d ranks (%d-%d bytes).",
            self.world_size,
            min_bytes,
            max_bytes,
        )

    def should_use(self, x: torch.Tensor) -> bool:
        if self.disabled:
            return False
        nbytes = x.numel() * x.element_size()
        return (
            self.min_bytes <= nbytes <= self.max_bytes
            and x.dtype in _DTYPES
            and x.is_contiguous()
            and x.numel() % self.world_size == 0
            and not torch.cuda.is_current_stream_capturing()
        )

    def _wait(self, phase: int) -> None:
        base = phase * self.world_size
        while int(self._flags[base : base + self.world_size].min()) < self.seq:
            pass

    def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
        """Out-of-place sum over the group, accumulated in fp32 and rounded once."""
        self.seq += 1
        w, r, n = self.world_size, self.rank, x.numel()
        nbytes, shard = n * x.element_size(), n // w
        mb = self.max_bytes
        slots = self._host[_HDR : _HDR + w * mb].view(w, mb)[:, :nbytes].view(x.dtype)
        result = self._host[_HDR + w * mb : _HDR + w * mb + nbytes].view(x.dtype)
        stream = torch.cuda.current_stream()
        # 1. Each rank copies its whole tensor into its slot.
        slots[r].copy_(x.view(-1), non_blocking=True)
        stream.synchronize()
        self._flags[r] = self.seq
        self._wait(0)
        # 2. Reduce-scatter: rank r sums shard r of every slot. One contiguous
        # copy per slot; a strided host view would be packed on the CPU first.
        part = torch.empty(w, shard, dtype=x.dtype, device=x.device)
        for j in range(w):
            part[j].copy_(slots[j, r * shard : (r + 1) * shard], non_blocking=True)
        reduced = part.sum(0, dtype=torch.float32).to(x.dtype)
        result[r * shard : (r + 1) * shard].copy_(reduced, non_blocking=True)
        stream.synchronize()
        self._flags[w + r] = self.seq
        self._wait(1)
        # 3. All-gather: each rank reads the full result.
        out = torch.empty_like(x)
        out.view(-1).copy_(result, non_blocking=True)
        stream.synchronize()
        # No rank may overwrite its slot before every rank has read the result.
        self._flags[2 * w + r] = self.seq
        self._wait(2)
        return out

    def close(self) -> None:
        if not self.disabled:
            self.disabled = True
            torch.cuda.cudart().cudaHostUnregister(self._host.data_ptr())
