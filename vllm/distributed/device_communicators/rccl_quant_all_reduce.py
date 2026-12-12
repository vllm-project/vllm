# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""fp16 all-reduce sent as int8 or int6 over RCCL (csrc/rocm/rccl_quant_ar.cu).

The QuickReduce two-shot scheme, with the bytes moved by RCCL instead of
kernel stores into uncached peer memory: each rank quantizes its input per
segment, an all_to_all hands every segment to its owner, the owner adds its
own fp16 segment to the dequantized ones and requantizes the sum, and an
all_gather hands the result back to every rank. Every rank dequantizes the
same gathered bytes, so all ranks see the same output.

On a TP4 box with each GPU on its own EPYC root complex, uncached peer writes
from all ranks at once collapse to ~1/4 of the link, while RCCL keeps it: a
20 MB all-reduce takes 1.54 ms here against 2.53 ms for the RCCL all-reduce.
"""

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.logger import init_logger

logger = init_logger(__name__)


class RcclQuantAllReduce:
    _GROUP = 32

    def __init__(
        self, cpu_group: ProcessGroup, pynccl_comm: PyNcclCommunicator
    ) -> None:
        import vllm._rocm_C  # noqa: F401  registers torch.ops._rocm_rccl_quant_ar

        self.ops = torch.ops._rocm_rccl_quant_ar
        self.pynccl = pynccl_comm
        self.rank = dist.get_rank(cpu_group)
        self.world = dist.get_world_size(cpu_group)
        self.min_bytes = envs.VLLM_ROCM_RCCL_QUANT_AR_MIN_KB * 1024
        self.bits = envs.VLLM_ROCM_RCCL_QUANT_AR_BITS
        if self.bits not in (6, 8):
            raise ValueError(
                f"VLLM_ROCM_RCCL_QUANT_AR_BITS must be 6 or 8, not {self.bits}"
            )
        self.feedback = envs.VLLM_ROCM_RCCL_QUANT_AR_FEEDBACK
        if self.feedback and self.bits != 6:
            raise ValueError("VLLM_ROCM_RCCL_QUANT_AR_FEEDBACK needs 6 bits")
        self._carry_ctx: object = None
        self._carry_send: torch.Tensor | None = None
        self._carry_own: torch.Tensor | None = None

    def should_use(self, inp: torch.Tensor) -> bool:
        return (
            not self.pynccl.disabled
            and inp.dtype == torch.float16
            and inp.is_contiguous()
            and inp.numel() * 2 >= self.min_bytes
            and inp.numel() % (self.world * self._GROUP) == 0
            and not torch.cuda.is_current_stream_capturing()
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if self.bits == 6:
            return self._all_reduce_int6(inp)
        w, r = self.world, self.rank
        cb = self.ops.int8_chunk_bytes(inp.numel() // w)
        send = torch.empty(w * cb, dtype=torch.uint8, device=inp.device)
        recv = torch.empty_like(send)
        seg = torch.empty(cb, dtype=torch.uint8, device=inp.device)
        out = torch.empty_like(inp)
        self.ops.int8_quant(inp, send, w)
        self._a2a(send, recv, cb)
        self.ops.int8_reduce(inp, recv, seg, r, w)
        self.pynccl.all_gather(send, seg)
        self.ops.int8_dequant(send, out, w)
        return out

    def _a2a(self, send: torch.Tensor, recv: torch.Tensor, cb: int) -> None:
        self.pynccl.group_start()
        for p in range(self.world):
            if p != self.rank:
                self.pynccl.send(send[p * cb : (p + 1) * cb], p)
                self.pynccl.recv(recv[p * cb : (p + 1) * cb], p)
        self.pynccl.group_end()

    def _all_reduce_int6(self, inp: torch.Tensor) -> torch.Tensor:
        """With feedback, each rank carries its quantization error into the
        next all-reduce of the same forward. The carries belong to the tokens
        of one forward, so they start over on a new forward or a new shape."""
        from vllm.forward_context import (
            get_forward_context,
            is_forward_context_available,
        )

        w, r = self.world, self.rank
        n = inp.numel()
        ctx = get_forward_context() if is_forward_context_available() else None
        read_carry = (
            self.feedback
            and ctx is not None
            and ctx is self._carry_ctx
            and self._carry_send is not None
            and self._carry_send.numel() == n
        )
        if not read_carry:
            self._carry_ctx = ctx
            if self._carry_send is None or self._carry_send.numel() != n:
                self._carry_send = torch.empty(
                    n, dtype=torch.float16, device=inp.device
                )
                self._carry_own = torch.empty(
                    n // w, dtype=torch.float16, device=inp.device
                )
        cb = self.ops.int6_chunk_bytes(n // w)
        send = torch.empty(w * cb, dtype=torch.uint8, device=inp.device)
        recv = torch.empty_like(send)
        seg = torch.empty(cb, dtype=torch.uint8, device=inp.device)
        out = torch.empty_like(inp)
        self.ops.int6_quant(inp, send, self._carry_send, read_carry, r, w)
        self._a2a(send, recv, cb)
        self.ops.int6_reduce(inp, recv, seg, self._carry_own, read_carry, r, w)
        self.pynccl.all_gather(send, seg)
        self.ops.int6_dequant(send, out, w)
        return out


def maybe_create_rccl_quant_all_reduce(
    cpu_group: ProcessGroup, pynccl_comm: PyNcclCommunicator | None, world_size: int
) -> RcclQuantAllReduce | None:
    """Create it on every rank or on none: a failure anywhere disables it."""
    if not envs.VLLM_ROCM_RCCL_QUANT_AR or pynccl_comm is None or world_size < 2:
        return None
    comm, err = None, None
    try:
        comm = RcclQuantAllReduce(cpu_group, pynccl_comm)
    except Exception as e:  # noqa: BLE001
        err = repr(e)
    errs: list = [None] * world_size
    dist.all_gather_object(errs, err, group=cpu_group)
    if any(errs):
        logger.warning(
            "RCCL quantized all-reduce disabled, failed on some rank: %s", errs
        )
        return None
    assert comm is not None
    logger.info(
        "RCCL quantized all-reduce active (int%d%s) for fp16 inputs >= %d KB "
        "outside graph capture",
        comm.bits,
        ", error feedback" if comm.feedback else "",
        envs.VLLM_ROCM_RCCL_QUANT_AR_MIN_KB,
    )
    return comm
