# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import uuid

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm import _custom_ops as ops
from vllm.distributed.utils import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class HostShmAllreduce:
    """Host-mapped POSIX shared-memory all-reduce fallback for non-XGMI /
    non-P2P ROCm multi-GPU topologies.

    Designed for small latency-bound decode collectives (<= 256 KB) when
    direct GPU P2P / XGMI backends (QUICK_REDUCE, AITER_CUSTOM, CUSTOM) are
    unavailable. Uses system-scope non-temporal loads/stores and atomics over
    crash-safe immediately-unlinked /dev/shm memory, with canonical rank-order
    FP32 accumulation (bitwise identical across ranks) and GPU-side
    self-incrementing step counters for native HIP Graph capture without
    register_graph_buffers.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int | None = None,
    ) -> None:
        self._ptr: int = 0
        self.group = group
        self.disabled = True
        self.max_size = 0

        if not current_platform.is_rocm():
            return

        if not hasattr(torch.ops._C_custom_ar, "host_shm_ar_init"):
            logger.debug(
                "HostShmAllreduce disabled: _C_custom_ar.host_shm_ar_init is "
                "not compiled in this build."
            )
            return

        self.world_size = dist.get_world_size(group=self.group)
        self.rank = dist.get_rank(group=self.group)
        if self.world_size not in (2, 4, 8):
            return

        if not all(in_the_same_node_as(group, source_rank=0)):
            logger.info_once(
                "HostShmAllreduce disabled because ranks are not on the same node."
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        self.device = device

        hw_max_size = int(ops.host_shm_ar_max_size())
        self.max_size = (
            min(int(max_size), hw_max_size) if max_size is not None else hw_max_size
        )

        # Broadcast a unique POSIX SHM segment name from rank 0.
        shm_name_list = (
            [f"/vllm_host_shm_ar_{os.getpid()}_{uuid.uuid4().hex[:8]}"]
            if self.rank == 0
            else [None]
        )
        dist.broadcast_object_list(shm_name_list, src=0, group=self.group)
        shm_name = shm_name_list[0]
        assert isinstance(shm_name, str)

        try:
            with torch.cuda.device(self.device):
                if self.rank == 0:
                    self._ptr = ops.host_shm_ar_init(
                        shm_name, self.rank, self.world_size, True
                    )
                dist.barrier(group=self.group)
                if self.rank != 0:
                    self._ptr = ops.host_shm_ar_init(
                        shm_name, self.rank, self.world_size, False
                    )
                dist.barrier(group=self.group)
                if self.rank == 0:
                    # Immediately unlink so crashed workers never leak /dev/shm.
                    ops.host_shm_ar_unlink(shm_name)
        except Exception as e:
            logger.warning(
                "HostShmAllreduce initialization failed, falling back to "
                "PyNccl: %s",
                e,
            )
            if self.rank == 0:
                try:
                    ops.host_shm_ar_unlink(shm_name)
                except Exception:
                    pass
            self.close()
            return

        if not self._run_self_test():
            logger.warning(
                "HostShmAllreduce startup coherency self-test failed; "
                "disabling and falling back to PyNccl."
            )
            self.close()
            return

        self.disabled = False
        logger.info_once(
            "HostShmAllreduce enabled for ROCm non-P2P small-message fallback "
            "(world_size=%d, max_size=%d KB).",
            self.world_size,
            self.max_size // 1024,
            scope="global",
        )

    def _run_self_test(self) -> bool:
        """Fast (<1 ms) startup coherency and bitwise-determinism self-test."""
        ok = True
        try:
            with torch.cuda.device(self.device):
                gen = torch.Generator(device="cpu").manual_seed(1337 + self.rank)
                x = torch.randn((256,), generator=gen, dtype=torch.bfloat16).to(
                    self.device
                )
                ref_cpu = x.detach().cpu().float()
                dist.all_reduce(ref_cpu, group=self.group)
                ref = ref_cpu.to(dtype=torch.bfloat16)

                out = torch.empty_like(x)
                ops.host_shm_ar_all_reduce(self._ptr, x, out)
                torch.cuda.synchronize(self.device)

                out_cpu = out.cpu()
                if not torch.allclose(out_cpu, ref, atol=2e-2, rtol=2e-2):
                    ok = False
                gathered = [torch.empty_like(out_cpu) for _ in range(self.world_size)]
                dist.all_gather(gathered, out_cpu, group=self.group)
                if not all(torch.equal(gathered[0], g) for g in gathered[1:]):
                    ok = False
        except Exception as e:
            logger.warning("HostShmAllreduce self-test exception: %s", e)
            ok = False

        status = torch.tensor([1 if ok else 0], dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MIN, group=self.group)
        return bool(status.item() == 1)

    def should_host_shm_ar(self, inp: torch.Tensor) -> bool:
        if self.disabled:
            return False
        if inp.dtype not in _SUPPORTED_DTYPES:
            return False
        if not inp.is_contiguous():
            return False
        nbytes = inp.numel() * inp.element_size()
        return 0 < nbytes <= self.max_size

    def host_shm_all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(inp)
        ops.host_shm_ar_all_reduce(self._ptr, inp, out)
        return out

    def close(self) -> None:
        if self._ptr:
            ops.host_shm_ar_destroy(self._ptr)
            self._ptr = 0
        self.disabled = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
