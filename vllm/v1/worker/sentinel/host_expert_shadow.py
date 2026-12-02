# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned host-RAM expert shadow for zero-disk-reload FT scale_down recovery."""

from __future__ import annotations

import pickle
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from vllm.logger import init_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = init_logger(__name__)


@dataclass
class HostShadowRestoreStats:
    """Telemetry returned by `HostExpertShadow.restore_reassigned_experts`."""

    requested_pairs: int
    restored_local_h2d: int
    restored_peer_p2p: int
    uncovered_disk_fallback: int
    bytes_restored_local: int
    elapsed_ms: float


def partner_rank_for(ep_rank: int, ep_world_size: int) -> int:
    """Cross-half partner rank maximizing tray/node failure-domain separation."""
    if ep_world_size <= 1:
        return ep_rank
    return (ep_rank + ep_world_size // 2) % ep_world_size


def compute_local_reassigned_slots(
    physical_to_logical_map: torch.Tensor,
    reassignments: set[tuple[int, int]],
    ep_rank: int,
    num_local_experts: int,
) -> list[tuple[int, int, int]]:
    """Map global `(layer_idx, logical_id)` reassignments to this rank's
    `(layer_idx, local_slot, logical_id)` destination slots."""
    if not reassignments:
        return []
    by_layer: dict[int, set[int]] = defaultdict(set)
    for layer_idx, logical_id in reassignments:
        by_layer[layer_idx].add(logical_id)

    start = ep_rank * num_local_experts
    end = start + num_local_experts
    targets: list[tuple[int, int, int]] = []
    for layer_idx in sorted(by_layer):
        want = by_layer[layer_idx]
        local_p2l = physical_to_logical_map[layer_idx, start:end].cpu().tolist()
        for local_slot, logical_id in enumerate(local_p2l):
            if logical_id in want:
                targets.append((layer_idx, local_slot, int(logical_id)))
    return targets


def _pg_allgather_objects(pg: dist.ProcessGroup, obj: object, world_size: int) -> list:
    """Stateless-ProcessGroup-safe all_gather_object compatible with
    `WorkerSentinel._reinit_cpu_group`."""
    raw = pickle.dumps(obj)
    n_t = torch.tensor([len(raw)], dtype=torch.int64)
    lens = [torch.empty((1,), dtype=torch.int64) for _ in range(world_size)]
    pg.allgather([lens], [n_t]).wait()
    max_len = max(1, max(int(x.item()) for x in lens))
    buf = torch.zeros((max_len,), dtype=torch.uint8)
    if raw:
        buf[: len(raw)] = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    outs = [torch.empty((max_len,), dtype=torch.uint8) for _ in range(world_size)]
    pg.allgather([outs], [buf]).wait()
    return [
        pickle.loads(bytes(outs[i][: int(lens[i].item())].tolist()))
        for i in range(world_size)
    ]


class HostExpertShadow:
    """Pinned host-RAM shadow of finalized `model.expert_weights` tensors.

    Each rank mirrors its cross-half partner's finalized runtime expert tensors
    into pinned host RAM once at startup (`0.0 GiB` steady-state GPU HBM). On
    `scale_down`, surviving ranks restore only reassigned slots via H2D DMA and
    a temporary surviving-only `NCCLLibrary` communicator (or CPU Gloo fallback)
    without reading checkpoints from disk or re-running weight finalization.
    Uncovered `(layer_idx, logical_id)` pairs are returned for disk fallback.
    """

    def __init__(
        self,
        ep_rank: int,
        ep_world_size: int,
        pin_memory: bool = True,
        max_bytes_per_worker: int | None = None,
    ) -> None:
        self.ep_rank = ep_rank
        self.ep_world_size = ep_world_size
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.max_bytes_per_worker = max_bytes_per_worker
        self.partner_rank = partner_rank_for(ep_rank, ep_world_size)

        self._shadow: dict[int, dict[int, list[torch.Tensor]]] = defaultdict(dict)
        self._total_bytes: int = 0
        self._captured: bool = False
        self._capture_ms: float = 0.0

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def clear(self) -> None:
        self._shadow.clear()
        self._total_bytes = 0
        self._captured = False

    def _alloc_host_copy(
        self, gpu_tensor: torch.Tensor, stream: torch.cuda.Stream | None
    ) -> torch.Tensor:
        contig = gpu_tensor.contiguous()
        if self.pin_memory and contig.is_cuda:
            dst = torch.empty(
                contig.shape, dtype=contig.dtype, device="cpu", pin_memory=True
            )
            if stream is not None:
                with torch.cuda.stream(stream):
                    dst.copy_(contig, non_blocking=True)
            else:
                dst.copy_(contig, non_blocking=True)
            return dst
        return contig.detach().to("cpu").clone()

    def _store_layer_slices(
        self,
        layer_idx: int,
        layer_tensors: Sequence[torch.Tensor],
        p2l_slice: Sequence[int],
        stream: torch.cuda.Stream | None,
    ) -> int:
        num_local = layer_tensors[0].shape[0]
        expert_bytes = sum(
            (t.numel() // t.shape[0]) * t.element_size() for t in layer_tensors
        )
        need_slots: list[tuple[int, int]] = []
        for local_slot, logical_id in enumerate(p2l_slice):
            if logical_id < 0 or logical_id in self._shadow[layer_idx]:
                continue
            if (
                self.max_bytes_per_worker is not None
                and (self._total_bytes + expert_bytes) > self.max_bytes_per_worker
            ):
                continue
            need_slots.append((local_slot, int(logical_id)))
            self._total_bytes += expert_bytes

        if not need_slots:
            return 0
        if len(need_slots) == num_local:
            host_bufs = [self._alloc_host_copy(t, stream) for t in layer_tensors]
            for local_slot, lid in need_slots:
                self._shadow[layer_idx][lid] = [hb[local_slot] for hb in host_bufs]
        else:
            idx_t = torch.tensor(
                [s for s, _ in need_slots],
                dtype=torch.long,
                device=layer_tensors[0].device,
            )
            host_bufs = [
                self._alloc_host_copy(t.index_select(0, idx_t), stream)
                for t in layer_tensors
            ]
            for out_i, (_, lid) in enumerate(need_slots):
                self._shadow[layer_idx][lid] = [hb[out_i] for hb in host_bufs]
        return len(need_slots)

    def capture_local_experts(
        self,
        expert_weights: Sequence[Sequence[torch.Tensor]],
        physical_to_logical_map: torch.Tensor,
        source_ep_rank: int | None = None,
    ) -> int:
        """Capture finalized `expert_weights` directly from a local tensor sequence."""
        t0 = time.perf_counter()
        rank_for_map = self.ep_rank if source_ep_rank is None else source_ep_rank
        num_local = expert_weights[0][0].shape[0]
        start = rank_for_map * num_local
        end = start + num_local

        stream = (
            torch.cuda.Stream()
            if (self.pin_memory and torch.cuda.is_available())
            else None
        )
        if stream is not None:
            stream.wait_stream(torch.cuda.current_stream())

        captured = 0
        for layer_idx, layer_tensors in enumerate(expert_weights):
            p2l_slice = physical_to_logical_map[layer_idx, start:end].cpu().tolist()
            captured += self._store_layer_slices(
                layer_idx, layer_tensors, p2l_slice, stream
            )

        if stream is not None:
            stream.synchronize()
        self._captured = True
        self._capture_ms = (time.perf_counter() - t0) * 1000.0
        return captured

    def capture_partner_shadow(
        self,
        expert_weights: Sequence[Sequence[torch.Tensor]],
        physical_to_logical_map: torch.Tensor,
        ep_device_group: dist.ProcessGroup,
    ) -> int:
        """Exchange finalized `expert_weights` layer-by-layer with `partner_rank`
        into pinned host RAM using one transient layer of GPU scratch."""
        t0 = time.perf_counter()
        if self.ep_world_size <= 1:
            return self.capture_local_experts(expert_weights, physical_to_logical_map)

        num_local = expert_weights[0][0].shape[0]
        partner = self.partner_rank
        p_start = partner * num_local
        p_end = p_start + num_local

        d2h_stream = (
            torch.cuda.Stream()
            if (self.pin_memory and torch.cuda.is_available())
            else None
        )
        if d2h_stream is not None:
            d2h_stream.wait_stream(torch.cuda.current_stream())

        captured = 0
        recv_scratch = [torch.empty_like(t) for t in expert_weights[0]]
        for layer_idx, layer_tensors in enumerate(expert_weights):
            ops = []
            send_contigs = []
            layer_recvs = []
            for t, r_buf in zip(layer_tensors, recv_scratch):
                s_c = t.contiguous()
                send_contigs.append(s_c)
                if r_buf.shape != s_c.shape or r_buf.dtype != s_c.dtype:
                    r_buf = torch.empty_like(s_c)
                layer_recvs.append(r_buf)
                ops.append(
                    dist.P2POp(
                        dist.isend, s_c, group=ep_device_group, group_peer=partner
                    )
                )
                ops.append(
                    dist.P2POp(
                        dist.irecv, r_buf, group=ep_device_group, group_peer=partner
                    )
                )
            for req in dist.batch_isend_irecv(ops):
                req.wait()
            if d2h_stream is not None:
                d2h_stream.wait_stream(torch.cuda.current_stream())

            partner_p2l = (
                physical_to_logical_map[layer_idx, p_start:p_end].cpu().tolist()
            )
            captured += self._store_layer_slices(
                layer_idx, layer_recvs, partner_p2l, d2h_stream
            )
            if d2h_stream is not None:
                d2h_stream.synchronize()
            del send_contigs, layer_recvs

        del recv_scratch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._captured = True
        self._capture_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "[FT][HostExpertShadow] Captured %d slices (%.2f GiB host RAM, "
            "0.0 GiB GPU HBM) from partner EP rank %d in %.1f ms.",
            captured,
            self._total_bytes / (1024**3),
            partner,
            self._capture_ms,
        )
        return captured

    def _restore_peer_transfers(
        self,
        expert_weights: Sequence[Sequence[torch.Tensor]],
        transfers_by_layer: dict[int, list[tuple[int, int, int, int]]],
        surviving_ep_cpu_group: dist.ProcessGroup,
        my_surv_idx: int,
        n_alive: int,
    ) -> tuple[int, int]:
        """Execute cross-rank restores from surviving peers' host shadows."""
        dev = expert_weights[0][0].device
        restored_peer = 0
        bytes_recv = 0
        if not any(transfers_by_layer.values()):
            return 0, 0

        if dev.type == "cuda" and n_alive > 1:
            from vllm.distributed.device_communicators.pynccl_wrapper import (
                NCCLLibrary,
                buffer_type,
                cudaStream_t,
                ncclDataTypeEnum,
            )

            nccl = NCCLLibrary()
            if my_surv_idx == 0:
                uid_t = torch.tensor(
                    list(bytes(nccl.ncclGetUniqueId().internal)), dtype=torch.uint8
                )
            else:
                uid_t = torch.empty((128,), dtype=torch.uint8)
            surviving_ep_cpu_group.broadcast(uid_t, 0).wait()
            comm = nccl.ncclCommInitRank(
                n_alive,
                nccl.unique_id_from_bytes(bytes(uid_t.tolist())),
                my_surv_idx,
            )
            stream = torch.cuda.Stream(device=dev)
            try:
                for layer_idx in sorted(transfers_by_layer):
                    gpu_layer = expert_weights[layer_idx]
                    staged_sends: list[torch.Tensor] = []
                    staged_recvs: list[tuple[int, int, torch.Tensor]] = []
                    send_meta: list[tuple[torch.Tensor, int]] = []
                    recv_meta: list[tuple[torch.Tensor, int]] = []
                    for owner, dst_idx, local_slot, lid in transfers_by_layer[
                        layer_idx
                    ]:
                        if owner == my_surv_idx:
                            for src_h in self._shadow[layer_idx][lid]:
                                s_gpu = src_h.to(dev, non_blocking=True).contiguous()
                                staged_sends.append(s_gpu)
                                send_meta.append((s_gpu, dst_idx))
                        elif dst_idx == my_surv_idx:
                            for t_idx, dst_w in enumerate(gpu_layer):
                                r_gpu = torch.empty_like(dst_w[local_slot]).contiguous()
                                staged_recvs.append((local_slot, t_idx, r_gpu))
                                recv_meta.append((r_gpu, owner))
                            restored_peer += 1
                    if not (send_meta or recv_meta):
                        continue
                    stream.wait_stream(torch.cuda.current_stream(dev))
                    s_ptr = cudaStream_t(stream.cuda_stream)
                    with torch.cuda.stream(stream):
                        nccl.ncclGroupStart()
                        for s_gpu, dst_idx in send_meta:
                            nccl.ncclSend(
                                buffer_type(s_gpu.data_ptr()),
                                s_gpu.numel() * s_gpu.element_size(),
                                ncclDataTypeEnum.ncclUint8,
                                dst_idx,
                                comm,
                                s_ptr,
                            )
                        for r_gpu, owner in recv_meta:
                            nccl.ncclRecv(
                                buffer_type(r_gpu.data_ptr()),
                                r_gpu.numel() * r_gpu.element_size(),
                                ncclDataTypeEnum.ncclUint8,
                                owner,
                                comm,
                                s_ptr,
                            )
                        nccl.ncclGroupEnd()
                    torch.cuda.current_stream(dev).wait_stream(stream)
                    for local_slot, t_idx, r_gpu in staged_recvs:
                        gpu_layer[t_idx][local_slot].copy_(r_gpu)
                        bytes_recv += r_gpu.numel() * r_gpu.element_size()
            finally:
                torch.cuda.synchronize(dev)
                nccl.ncclCommDestroy(comm)
            return restored_peer, bytes_recv

        # CPU Gloo fallback (for CPU-only unit tests / non-CUDA backends).
        for layer_idx in sorted(transfers_by_layer):
            gpu_layer = expert_weights[layer_idx]
            for owner, dst_idx, local_slot, lid in transfers_by_layer[layer_idx]:
                for t_idx, dst_w in enumerate(gpu_layer):
                    if owner == my_surv_idx:
                        buf = self._shadow[layer_idx][lid][t_idx].contiguous()
                        surviving_ep_cpu_group.send([buf], dst_idx, 0).wait()
                    elif dst_idx == my_surv_idx:
                        buf = torch.empty(
                            dst_w[local_slot].shape, dtype=dst_w.dtype, device="cpu"
                        )
                        surviving_ep_cpu_group.recv([buf], owner, 0).wait()
                        dst_w[local_slot].copy_(buf.to(dev))
                        bytes_recv += buf.numel() * buf.element_size()
                if dst_idx == my_surv_idx:
                    restored_peer += 1
        return restored_peer, bytes_recv

    def restore_reassigned_experts(
        self,
        expert_weights: Sequence[Sequence[torch.Tensor]],
        physical_to_logical_map: torch.Tensor,
        reassignments: set[tuple[int, int]],
        surviving_ep_cpu_group: dist.ProcessGroup | None = None,
        alive_ep_ranks: Sequence[int] | None = None,
    ) -> tuple[set[tuple[int, int]], HostShadowRestoreStats]:
        """Restore reassigned experts from pinned host RAM; return uncovered pairs."""
        t0 = time.perf_counter()
        if not reassignments:
            return set(), HostShadowRestoreStats(0, 0, 0, 0, 0, 0.0)

        num_local = expert_weights[0][0].shape[0]
        local_targets = compute_local_reassigned_slots(
            physical_to_logical_map, reassignments, self.ep_rank, num_local
        )
        h2d_stream = (
            torch.cuda.Stream()
            if (torch.cuda.is_available() and expert_weights[0][0].is_cuda)
            else None
        )
        restored_local = 0
        restored_peer = 0
        bytes_local = 0
        still_needed: list[tuple[int, int, int]] = []

        for layer_idx, local_slot, lid in local_targets:
            host_slices = self._shadow.get(layer_idx, {}).get(lid)
            if host_slices is None:
                still_needed.append((layer_idx, local_slot, lid))
                continue
            gpu_layer = expert_weights[layer_idx]
            if h2d_stream is not None:
                with torch.cuda.stream(h2d_stream):
                    for dst_w, src_h in zip(gpu_layer, host_slices):
                        dst_w[local_slot].copy_(src_h, non_blocking=True)
                        bytes_local += src_h.numel() * src_h.element_size()
            else:
                for dst_w, src_h in zip(gpu_layer, host_slices):
                    dst_w[local_slot].copy_(src_h)
                    bytes_local += src_h.numel() * src_h.element_size()
            restored_local += 1

        if h2d_stream is not None:
            torch.cuda.current_stream().wait_stream(h2d_stream)
            h2d_stream.synchronize()

        uncovered_local: set[tuple[int, int]] = set()
        if surviving_ep_cpu_group is not None and alive_ep_ranks is not None:
            my_surv_idx = list(alive_ep_ranks).index(self.ep_rank)
            n_alive = len(alive_ep_ranks)
            my_cov = {
                (layer_idx, lid)
                for layer_idx, d in self._shadow.items()
                for lid in d
                if (layer_idx, lid) in reassignments
            }
            all_needs: list[list[tuple[int, int, int]]] = _pg_allgather_objects(
                surviving_ep_cpu_group, still_needed, n_alive
            )
            all_covs: list[set[tuple[int, int]]] = _pg_allgather_objects(
                surviving_ep_cpu_group, my_cov, n_alive
            )
            pair_owner: dict[tuple[int, int], int] = {}
            for s_idx, cov_set in enumerate(all_covs):
                for pair in cov_set:
                    pair_owner.setdefault(pair, s_idx)

            transfers_by_layer: dict[int, list[tuple[int, int, int, int]]] = (
                defaultdict(list)
            )
            for dst_idx, reqs in enumerate(all_needs):
                for layer_idx, local_slot, lid in reqs:
                    owner = pair_owner.get((layer_idx, lid))
                    if owner is None:
                        if dst_idx == my_surv_idx:
                            uncovered_local.add((layer_idx, lid))
                    else:
                        transfers_by_layer[layer_idx].append(
                            (owner, dst_idx, local_slot, lid)
                        )

            restored_peer, peer_bytes = self._restore_peer_transfers(
                expert_weights,
                transfers_by_layer,
                surviving_ep_cpu_group,
                my_surv_idx,
                n_alive,
            )
            bytes_local += peer_bytes
            all_uncov: list[set[tuple[int, int]]] = _pg_allgather_objects(
                surviving_ep_cpu_group, uncovered_local, n_alive
            )
            uncovered = set().union(*all_uncov)
        else:
            uncovered = {(li, lid) for li, _, lid in still_needed}

        if torch.cuda.is_available() and expert_weights[0][0].is_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = HostShadowRestoreStats(
            requested_pairs=len(reassignments),
            restored_local_h2d=restored_local,
            restored_peer_p2p=restored_peer,
            uncovered_disk_fallback=len(uncovered),
            bytes_restored_local=bytes_local,
            elapsed_ms=round(elapsed_ms, 2),
        )
        logger.info(
            "[FT][HostExpertShadow] Restore complete in %.2f ms: local_h2d=%d, "
            "peer_p2p=%d, uncovered_disk_fallback=%d (%.2f MiB DMA).",
            stats.elapsed_ms,
            stats.restored_local_h2d,
            stats.restored_peer_p2p,
            stats.uncovered_disk_fallback,
            stats.bytes_restored_local / (1024**2),
        )
        return uncovered, stats
