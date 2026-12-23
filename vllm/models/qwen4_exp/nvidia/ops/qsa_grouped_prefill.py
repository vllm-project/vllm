# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import GroupCoordinator
from vllm.triton_utils import tl, triton

from .qsa import qsa_sparse_paged_attention


# Each CTA targets one of the TP ranks sharing a KV head. The forward
# writes Q and gate directly in grouped-attention order. The return writes
# the final output to the owner of each head. Offsets fit in the TP scratch.
@triton.jit(do_not_specialize=["rows", "local_rank"])
def _qsa_peer_exchange(
    data,
    gate,
    peers,
    rows,
    local_rank,
    WIDTH: tl.constexpr,
    RETURN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    replicas: tl.constexpr = len(peers)
    dest = pid % replicas
    out = peers[0]
    for peer in tl.static_range(1, replicas):
        if dest == peer:
            out = peers[peer]
    partition = local_rank if RETURN else dest
    start = (rows // replicas) * partition + tl.minimum(rows % replicas, partition)
    count = rows // replicas + (partition < rows % replicas).to(tl.int32)
    lane = (pid // replicas) * BLOCK + tl.arange(0, BLOCK)
    valid = lane < count * WIDTH
    linear = start * WIDTH + lane
    rank = dest if RETURN else local_rank
    grouped = (lane // WIDTH * replicas + rank) * WIDTH + lane % WIDTH
    if RETURN:
        val = tl.load(data + grouped, mask=valid)
        tl.store(out + linear, val, mask=valid)
    else:
        q = tl.load(data + linear, mask=valid)
        g = tl.load(gate + linear, mask=valid)
        tl.store(out + grouped, q, mask=valid)
        tl.store(out + replicas * count * WIDTH + grouped, g, mask=valid)


class _QSAPeerExchange:
    """Reuse the TP all-reduce workspace on the same, non-overlapped stream."""

    def __init__(self, tp_group: GroupCoordinator, width: int) -> None:
        import torch.distributed._symmetric_memory as symm

        comm = getattr(tp_group.device_communicator, "symm_mem_comm", None)
        assert comm is not None and not comm.disabled
        buf = comm.buffer
        # Q and gate from each of two or four peers, rounded to whole rows.
        replicas = tp_group.world_size // 2
        self.max_rows = replicas * (buf.numel() // (2 * replicas * width))
        self.width = width
        self.handle = symm.rendezvous(buf, comm.symm_mem_group.group_name)
        base, self.rank = divmod(tp_group.rank_in_group, replicas)
        self.peers = tuple(
            self.handle.get_buffer(i, buf.size(), buf.dtype)
            for i in range(replicas * base, replicas * (base + 1))
        )

    def _launch(self, data: torch.Tensor, gate: torch.Tensor | None, rows: int) -> None:
        block = 2048
        replicas = len(self.peers)
        programs = triton.cdiv(triton.cdiv(rows, replicas) * self.width, block)
        _qsa_peer_exchange[(replicas * max(1, programs),)](
            data,
            gate,
            self.peers,
            rows,
            self.rank,
            self.width,
            gate is None,
            block,
        )

    def warmup(self) -> None:
        # Zero valid rows compile both directions without any remote access.
        dst = self.peers[self.rank]
        self._launch(dst, dst, 0)
        self._launch(dst, None, 0)

    def exchange(
        self,
        data: torch.Tensor,
        gate: torch.Tensor | None,
        rows: int,
        output: torch.Tensor,
    ) -> None:
        assert rows <= self.max_rows
        assert data.dtype == torch.bfloat16 and output.dtype == torch.bfloat16
        self.handle.barrier(channel=0)
        self._launch(
            data.contiguous(), gate.contiguous() if gate is not None else None, rows
        )
        self.handle.barrier(channel=1)
        # Release the TP scratch before the next collective can borrow it.
        output.copy_(self.peers[self.rank][: output.numel()].view_as(output))


@dataclass
class QSAInputExchange:
    """Keep both NCCL buffers alive until the receive is ready to consume."""

    packed: torch.Tensor | None
    received: torch.Tensor | None
    send_splits: list[int]
    receive_splits: list[int]
    work: dist.Work | None

    def wait(self) -> None:
        if self.work is not None:
            self.work.wait()
            self.work = None

    def take_received(self) -> torch.Tensor:
        self.wait()
        received = self.received
        assert received is not None
        self.packed = None
        self.received = None
        return received


class QSAKVGroupPrefill:
    """Exchange query rows among the TP ranks that share one KV head."""

    def __init__(
        self,
        tp_group: GroupCoordinator,
        replicas: int,
        *,
        peer_width: int | None = None,
    ) -> None:
        self.group = tp_group.device_group
        self.world_size = tp_group.world_size
        self.rank = tp_group.rank_in_group
        self.replicas = replicas
        self.peer = None
        self.max_rows = 0
        if peer_width is not None:
            assert replicas in (2, 4) and self.world_size == 2 * replicas
            self.peer = _QSAPeerExchange(tp_group, peer_width)
            self.max_rows = self.peer.max_rows

    def launch_query_exchange(
        self,
        query: torch.Tensor,
        output_gate: torch.Tensor,
        *,
        async_op: bool = True,
    ) -> QSAInputExchange:
        if self.peer is not None and query.shape[0] > self.max_rows:
            # Balance the pieces so the last exchange isn't a tiny tail.
            parts = triton.cdiv(query.shape[0], self.max_rows)
            count = triton.cdiv(query.shape[0], parts)
            query = query[:count]
            output_gate = output_gate[:count]
        rows_per_rank, remainder = divmod(query.shape[0], self.replicas)
        group_start = self.rank // self.replicas * self.replicas
        group_ranks = slice(group_start, group_start + self.replicas)
        group_splits = [rows_per_rank + (i < remainder) for i in range(self.replicas)]
        local_rows = group_splits[self.rank - group_start]
        send_splits = [0] * self.world_size
        send_splits[group_ranks] = group_splits
        receive_splits = [0] * self.world_size
        receive_splits[group_ranks] = [local_rows] * self.replicas

        if self.peer is not None:
            rows, heads, dim = query.shape
            grouped = query.new_empty((2, local_rows, self.replicas * heads, dim))
            self.peer.exchange(query, output_gate, rows, grouped)
            return QSAInputExchange(None, grouped, send_splits, receive_splits, None)

        # Each destination receives the same token rows from all head owners in
        # its KV group. Ship the gate too to preserve the fused BF16 epilogue.
        packed = torch.cat((query, output_gate.view_as(query)), dim=-1)
        received = packed.new_empty((local_rows * self.replicas, *packed.shape[1:]))
        work = dist.all_to_all_single(
            received,
            packed,
            receive_splits,
            send_splits,
            group=self.group,
            async_op=async_op,
        )
        return QSAInputExchange(packed, received, send_splits, receive_splits, work)

    def run(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        positions: torch.Tensor,
        compress_ratio: int,
        *,
        exchange: QSAInputExchange | None = None,
    ) -> None:
        rows, heads, head_dim = query.shape
        offset = 0
        if exchange is None:
            exchange = self.launch_query_exchange(query, output_gate, async_op=False)
        while True:
            rows_per_rank = exchange.receive_splits[self.rank]
            first_row = offset + sum(exchange.send_splits[: self.rank])
            local_rows = slice(first_row, first_row + rows_per_rank)
            received = exchange.take_received()
            if self.peer is not None:
                grouped = received
            else:
                grouped = (
                    received.view(self.replicas, rows_per_rank, heads, 2, head_dim)
                    .permute(3, 1, 0, 2, 4)
                    .contiguous()
                    .view(2, rows_per_rank, self.replicas * heads, head_dim)
                )
            del received
            grouped_output = qsa_sparse_paged_attention(
                grouped[0],
                key_cache,
                value_cache,
                indices[local_rows],
                block_table,
                token_to_req[local_rows],
                True,
                output_gate=grouped[1],
                positions=positions[local_rows],
                compress_ratio=compress_ratio,
                unsharded_rows=query.shape[0],
            )
            if self.peer is None:
                break
            count = sum(exchange.send_splits)
            target = output if count == rows else output[offset : offset + count]
            self.peer.exchange(grouped_output, None, count, target)
            offset += count
            if offset == rows:
                return
            del grouped, grouped_output
            exchange = self.launch_query_exchange(
                query[offset:], output_gate[offset:], async_op=False
            )
        per_head_owner = (
            grouped_output.view(rows_per_rank, self.replicas, heads, head_dim)
            .transpose(0, 1)
            .contiguous()
            .view(-1, heads, head_dim)
        )
        dist.all_to_all_single(
            output,
            per_head_owner,
            exchange.send_splits,
            exchange.receive_splits,
            group=self.group,
        )
