# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lossless BF16 hierarchical PCIe butterfly communicator for multi-switch PCIe.

On 4-GPU and 8-GPU PCIe servers without NVLink (e.g., 4x PCIe Gen5 switches
spanning dual CPU NUMA sockets), large prefill collectives (>= 8 MiB) often
fall back to low-efficiency NCCL RING_LL paths across inter-NUMA host links.

When `VLLM_PCIE_BUTTERFLY_ENABLE=1`, `PcieButterflyCommunicator` decomposes
large contiguous BF16 TP collectives into topology-aligned 2-rank pairwise
exchanges with FP32 intermediate accumulation and static scratch buffers:
  - `world_size == 8` (TP8): 3-stage `[1, 2, 4]` ReduceScatter + `[4, 2, 1]`
    AllGather (intra-switch P2P -> intra-NUMA -> cross-NUMA), reducing
    cross-NUMA payload volume to 1/8 of tensor size.
  - `world_size == 4` (TP4): 2-stage `[1, 2]` AllReduce plus natural-order
    dim-0 Sequence-Parallel `ReduceScatter` and `AllGather`, cutting
    cross-switch traffic by 3x compared to a 4-rank ring.

Payloads below `min_bytes` or inside CUDA stream capture fall through to the
standard `CudaCommunicator` dispatch chain.
"""

from __future__ import annotations

import ctypes
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.distributed.device_communicators.pynccl import (
        PyNcclCommunicator,
    )
    from vllm.distributed.utils import StatelessProcessGroup

logger = init_logger(__name__)

_TRITON_BF16_ADD_KERNEL: Any = None


def butterfly_allreduce_math(
    rank_tensors: list[torch.Tensor],
    masks: list[int],
) -> list[torch.Tensor]:
    """Reference multi-stage butterfly AllReduce across ranks."""
    world = len(rank_tensors)
    cur = [t.clone().reshape(-1) for t in rank_tensors]
    for mask in masks:
        nxt: list[torch.Tensor] = [torch.empty(0) for _ in range(world)]
        for r in range(world):
            peer = r ^ mask
            n2 = cur[r].numel() // 2
            if (r & mask) == 0:
                my_h, peer_h = cur[r][:n2], cur[peer][:n2]
            else:
                my_h, peer_h = cur[r][n2:], cur[peer][n2:]
            nxt[r] = (my_h.float() + peer_h.float()).to(torch.bfloat16)
        cur = nxt
    for mask in reversed(masks):
        nxt = [torch.empty(0) for _ in range(world)]
        for r in range(world):
            peer = r ^ mask
            pair = (
                [cur[r], cur[peer]]
                if (r & mask) == 0
                else [cur[peer], cur[r]]
            )
            nxt[r] = torch.cat(pair, dim=0)
        cur = nxt
    return [cur[r].view_as(rank_tensors[r]) for r in range(world)]


def butterfly_tp4_reduce_scatter_math(
    rank_tensors: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Reference 2-stage natural-order TP4 dim-0 ReduceScatter."""
    if len(rank_tensors) != 4:
        raise ValueError("TP4 butterfly ReduceScatter requires 4 ranks")
    orig_shape = rank_tensors[0].shape
    if orig_shape[0] % 4 != 0:
        raise ValueError("Leading dimension must be divisible by 4")
    chunk = orig_shape[0] // 4
    rest = orig_shape[1:]

    views = [t.reshape(2, 2, chunk, *rest) for t in rank_tensors]
    stage1: list[torch.Tensor] = []
    for r in range(4):
        peer = r ^ 1
        col = 0 if (r & 1) == 0 else 1
        my_p = views[r][:, col].contiguous().reshape(-1)
        peer_p = views[peer][:, col].contiguous().reshape(-1)
        stage1.append((my_p.float() + peer_p.float()).to(torch.bfloat16))

    out: list[torch.Tensor] = []
    for r in range(4):
        peer = r ^ 2
        n2 = stage1[r].numel() // 2
        if (r & 2) == 0:
            my_h, peer_h = stage1[r][:n2], stage1[peer][:n2]
        else:
            my_h, peer_h = stage1[r][n2:], stage1[peer][n2:]
        reduced = (my_h.float() + peer_h.float()).to(torch.bfloat16)
        out.append(reduced.reshape(chunk, *rest))
    return out


def butterfly_tp4_all_gather_math(
    rank_shards: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Reference 2-stage natural-order TP4 dim-0 AllGather."""
    if len(rank_shards) != 4:
        raise ValueError("TP4 butterfly AllGather requires 4 ranks")
    chunk = rank_shards[0].shape[0]
    rest = rank_shards[0].shape[1:]

    stage1: list[torch.Tensor] = []
    for r in range(4):
        peer = r ^ 2
        pair = (
            [rank_shards[r].reshape(-1), rank_shards[peer].reshape(-1)]
            if (r & 2) == 0
            else [rank_shards[peer].reshape(-1), rank_shards[r].reshape(-1)]
        )
        stage1.append(torch.cat(pair, dim=0))

    out: list[torch.Tensor] = []
    for r in range(4):
        peer = r ^ 1
        pair = (
            [stage1[r], stage1[peer]]
            if (r & 1) == 0
            else [stage1[peer], stage1[r]]
        )
        cat_t = torch.cat(pair, dim=0)
        nat = (
            cat_t.reshape(2, 2, chunk, *rest)
            .transpose(0, 1)
            .contiguous()
            .reshape(4 * chunk, *rest)
        )
        out.append(nat)
    return out


def _add_bf16_fp32_into(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Elementwise FP32-accumulated BF16 sum into pre-allocated `out`."""
    global _TRITON_BF16_ADD_KERNEL
    if _TRITON_BF16_ADD_KERNEL is None:
        try:
            from vllm.triton_utils import tl, triton

            @triton.jit
            def _bf16_add_fp32_kernel(
                a_ptr,
                b_ptr,
                out_ptr,
                n_elements,
                BLOCK: tl.constexpr,
            ):
                pid = tl.program_id(0)
                offs = pid * BLOCK + tl.arange(0, BLOCK)
                mask = offs < n_elements
                va = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                vb = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(out_ptr + offs, (va + vb).to(tl.bfloat16), mask=mask)

            _TRITON_BF16_ADD_KERNEL = _bf16_add_fp32_kernel
        except Exception:
            _TRITON_BF16_ADD_KERNEL = False

    numel = lhs.numel()
    if _TRITON_BF16_ADD_KERNEL:
        grid = ((numel + 1023) // 1024,)
        _TRITON_BF16_ADD_KERNEL[grid](
            lhs, rhs, out, numel, BLOCK=1024, num_warps=8
        )
    else:
        torch.add(lhs, rhs, out=out)


class PcieButterflyCommunicator:
    """Static-buffer hierarchical PCIe butterfly collective communicator."""

    def __init__(
        self,
        *,
        group: ProcessGroup | StatelessProcessGroup,
        pynccl_comm: PyNcclCommunicator,
        device: torch.device,
        rank_in_group: int,
        world_size: int,
        min_bytes: int = 8388608,
        enable_tp4_ag_rs: bool = True,
    ) -> None:
        from vllm.distributed.device_communicators.pynccl import (
            PyNcclCommunicator as _PyNcclComm,
        )
        from vllm.distributed.device_communicators.pynccl_wrapper import (
            NCCL_UNIQUE_ID_BYTES,
            buffer_type,
            cudaStream_t,
            ncclDataTypeEnum,
        )
        from vllm.distributed.utils import StatelessProcessGroup

        self.disabled = True
        self.device = device
        self.rank = rank_in_group
        self.world_size = world_size
        self.min_bytes = max(4096, int(min_bytes))
        self.enable_tp4_ag_rs = enable_tp4_ag_rs
        self._buffer_type = buffer_type
        self._cuda_stream_t = cudaStream_t
        self._bf16_enum = ncclDataTypeEnum.from_torch(torch.bfloat16)

        if world_size == 4:
            self.masks = [1, 2]
        elif world_size == 8:
            self.masks = [1, 2, 4]
        else:
            return

        pairs: list[tuple[int, int, int]] = []
        for mask in self.masks:
            for lower in range(world_size):
                if lower & mask:
                    continue
                pairs.append((mask, lower, lower | mask))

        uid_len = NCCL_UNIQUE_ID_BYTES
        if rank_in_group == 0:
            raw_bytes = bytearray()
            for _ in pairs:
                uid = pynccl_comm.nccl.ncclGetUniqueId()
                raw_bytes.extend(
                    ctypes.string_at(ctypes.addressof(uid.internal), uid_len)
                )
            uid_tensor = torch.tensor(list(raw_bytes), dtype=torch.uint8)
        else:
            uid_tensor = torch.zeros(len(pairs) * uid_len, dtype=torch.uint8)

        if isinstance(group, StatelessProcessGroup):
            payload = bytes(uid_tensor.tolist()) if rank_in_group == 0 else b""
            bcast_bytes = group.broadcast_obj(payload, src=0)
        else:
            group_ranks = dist.get_process_group_ranks(group)
            dist.broadcast(uid_tensor, src=group_ranks[0], group=group)
            bcast_bytes = bytes(uid_tensor.tolist())

        self.pair_comms: dict[int, tuple[_PyNcclComm, int]] = {}
        for idx, (mask, lower, upper) in enumerate(pairs):
            if rank_in_group not in (lower, upper):
                continue
            uid_slice = bcast_bytes[idx * uid_len : (idx + 1) * uid_len]
            pair_rank = 0 if rank_in_group == lower else 1
            sub_comm = _PyNcclComm.from_unique_id_bytes(
                uid_slice,
                rank=pair_rank,
                world_size=2,
                device=device,
            )
            self.pair_comms[mask] = (sub_comm, pair_rank)

        init_elems = 8192 * 7168
        self._peer_buf = torch.empty(
            init_elems // 2, dtype=torch.bfloat16, device=device
        )
        self._work_a = torch.empty(
            init_elems, dtype=torch.bfloat16, device=device
        )
        self._work_b = torch.empty(
            init_elems, dtype=torch.bfloat16, device=device
        )
        self.disabled = False
        logger.info_once(
            "Enabled PcieButterflyCommunicator (world_size=%d, min_bytes=%d, "
            "tp4_ag_rs=%s).",
            world_size,
            self.min_bytes,
            self.enable_tp4_ag_rs,
        )

    def _ensure_capacity(self, numel: int) -> None:
        if numel > self._work_a.numel():
            self._work_a = torch.empty(
                numel, dtype=torch.bfloat16, device=self.device
            )
            self._work_b = torch.empty(
                numel, dtype=torch.bfloat16, device=self.device
            )
        if (numel // 2) > self._peer_buf.numel():
            self._peer_buf = torch.empty(
                numel // 2, dtype=torch.bfloat16, device=self.device
            )

    def _exchange_and_sum_halves(
        self,
        src_flat: torch.Tensor,
        dst_half: torch.Tensor,
        mask: int,
        stream_ptr: Any,
    ) -> torch.Tensor:
        sub_comm, pair_rank = self.pair_comms[mask]
        n2 = src_flat.numel() // 2
        if pair_rank == 0:
            my_half = src_flat[:n2]
            send_half = src_flat[n2 : 2 * n2]
            peer_id = 1
        else:
            my_half = src_flat[n2 : 2 * n2]
            send_half = src_flat[:n2]
            peer_id = 0
        peer_recv = self._peer_buf[:n2]
        nccl = sub_comm.nccl
        nccl.ncclGroupStart()
        nccl.ncclSend(
            self._buffer_type(send_half.data_ptr()),
            n2,
            self._bf16_enum,
            peer_id,
            sub_comm.comm,
            stream_ptr,
        )
        nccl.ncclRecv(
            self._buffer_type(peer_recv.data_ptr()),
            n2,
            self._bf16_enum,
            peer_id,
            sub_comm.comm,
            stream_ptr,
        )
        nccl.ncclGroupEnd()
        _add_bf16_fp32_into(my_half, peer_recv, dst_half)
        return dst_half

    def should_all_reduce(self, inp: torch.Tensor) -> bool:
        return (
            not self.disabled
            and inp.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and inp.device == self.device
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and inp.numel() % self.world_size == 0
            and (inp.numel() * 2) >= self.min_bytes
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        from vllm.utils.torch_utils import current_stream

        numel = inp.numel()
        self._ensure_capacity(numel)
        stream = current_stream()
        s_ptr = self._cuda_stream_t(stream.cuda_stream)

        cur = inp.view(-1)
        use_a = True
        for mask in self.masks:
            n2 = cur.numel() // 2
            dst = self._work_a[:n2] if use_a else self._work_b[:n2]
            cur = self._exchange_and_sum_halves(cur, dst, mask, s_ptr)
            use_a = not use_a

        out_final = torch.empty_like(inp)
        rev_masks = list(reversed(self.masks))
        for idx, mask in enumerate(rev_masks):
            sub_comm, _ = self.pair_comms[mask]
            m2 = cur.numel() * 2
            if idx == len(rev_masks) - 1:
                dst = out_final.view(-1)
            else:
                dst = self._work_a[:m2] if use_a else self._work_b[:m2]
                use_a = not use_a
            sub_comm.all_gather(dst, cur, stream=stream)
            cur = dst
        return out_final

    def should_tp4_reduce_scatter(self, inp: torch.Tensor, dim: int) -> bool:
        if dim < 0:
            dim += inp.dim()
        return (
            not self.disabled
            and self.enable_tp4_ag_rs
            and self.world_size == 4
            and dim == 0
            and inp.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and inp.device == self.device
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and inp.shape[0] % 4 == 0
            and (inp.numel() * 2) >= self.min_bytes
        )

    def tp4_reduce_scatter_dim0(self, inp: torch.Tensor) -> torch.Tensor:
        from vllm.utils.torch_utils import current_stream

        numel = inp.numel()
        self._ensure_capacity(numel)
        stream = current_stream()
        s_ptr = self._cuda_stream_t(stream.cuda_stream)

        chunk = inp.shape[0] // 4
        rest = inp.shape[1:]
        view4 = inp.view(2, 2, chunk, *rest)
        n2 = numel // 2

        sub1, pair1 = self.pair_comms[1]
        my_col = 0 if pair1 == 0 else 1
        send_col = 1 - my_col
        peer_id = 1 - pair1

        my_packed = self._work_a[:n2]
        send_packed = self._work_b[:n2]
        my_packed.copy_(view4[:, my_col].reshape(-1))
        send_packed.copy_(view4[:, send_col].reshape(-1))
        peer_recv = self._peer_buf[:n2]

        nccl1 = sub1.nccl
        nccl1.ncclGroupStart()
        nccl1.ncclSend(
            self._buffer_type(send_packed.data_ptr()),
            n2,
            self._bf16_enum,
            peer_id,
            sub1.comm,
            s_ptr,
        )
        nccl1.ncclRecv(
            self._buffer_type(peer_recv.data_ptr()),
            n2,
            self._bf16_enum,
            peer_id,
            sub1.comm,
            s_ptr,
        )
        nccl1.ncclGroupEnd()

        stage1_out = self._work_b[:n2]
        _add_bf16_fp32_into(my_packed, peer_recv, stage1_out)

        out = torch.empty(
            (chunk, *rest), dtype=torch.bfloat16, device=self.device
        )
        self._exchange_and_sum_halves(stage1_out, out.view(-1), 2, s_ptr)
        return out

    def should_tp4_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        if dim < 0:
            dim += inp.dim()
        return (
            not self.disabled
            and self.enable_tp4_ag_rs
            and self.world_size == 4
            and dim == 0
            and inp.is_cuda
            and not torch.cuda.is_current_stream_capturing()
            and inp.device == self.device
            and inp.dtype == torch.bfloat16
            and inp.is_contiguous()
            and (inp.numel() * 2 * 4) >= self.min_bytes
        )

    def tp4_all_gather_dim0(self, inp: torch.Tensor) -> torch.Tensor:
        from vllm.utils.torch_utils import current_stream

        shard_elems = inp.numel()
        self._ensure_capacity(shard_elems * 4)
        stream = current_stream()

        chunk = inp.shape[0]
        rest = inp.shape[1:]

        sub2, _ = self.pair_comms[2]
        stage1 = self._work_a[: 2 * shard_elems]
        sub2.all_gather(stage1, inp.view(-1), stream=stream)

        sub1, _ = self.pair_comms[1]
        stage2 = self._work_b[: 4 * shard_elems]
        sub1.all_gather(stage2, stage1, stream=stream)

        return (
            stage2.view(2, 2, chunk, *rest)
            .transpose(0, 1)
            .contiguous()
            .view(4 * chunk, *rest)
        )
