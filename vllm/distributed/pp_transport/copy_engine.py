# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP transport on CUDA copy engines, synchronized on the GPU (one NVLink
domain).

Each rank shares one buffer holding its flags and a receive region
laid out like its persistent intermediate tensors. Per stage boundary, step N:

- sender: once the previous peer copy is done, pack the outputs into a local
  send buffer; on a side stream, wait `empty >= N - 1`, peer-copy into the
  receiver's region and write `full = N`.
- receiver: wait `full >= N`, copy the region into the persistent tensors
  and write `empty = N`.

Each flag lives on the GPU that waits on it and the peer writes it with stream
memory ops, so neither SMs nor the CPU wait on the transfer. Metadata goes over
the CPU group.

The waits omit CU_STREAM_WAIT_VALUE_FLUSH, which x86 hosts do not support. As
in NCCL's zero-SM copy-engine path, this relies on NVLink delivering the peer
copy before the flag write that follows it, so all PP GPUs must be NVLink peers.

With TP or PCP > 1, each (PCP, TP) position's PP chain is its own transport,
sending to the same position in the next stage: a stage's TP ranks hold the
same outputs and each sends all of them, and each PCP rank sends its own
tokens.

The platform's flag ops and peer copy come from `_CudaCopyEngines`, or on ROCm
(gfx950) from `rocm_sdma.SdmaCopyEngines`, which uses HIP's stream memory ops
and SDMA engines.

A chain on one node shares its receive buffers through CUDA (or HIP) IPC. A
chain that spans nodes (multi-node NVLink, e.g. GB200/GB300 NVL72; CUDA only)
shares them through FABRIC handles, which need an IMEX channel; mapping a peer's
FABRIC memory only succeeds within its NVLink domain. Stream memory ops cannot
write another node's memory, so there a flag is written to local staging and
peer-copied, after the data on the same stream.

A transport on CUDA copy engines also carries the last stage's broadcasts to
the other stages (`CopyEngineBroadcast`).
"""

import contextlib
import ctypes
import math
from collections import deque
from collections.abc import Callable
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

from vllm.distributed.pp_transport import (
    BroadcastSpec,
    PPBroadcast,
    PPTransport,
    check_intermediate_tensors,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.parallel_state import GroupCoordinator
    from vllm.distributed.pp_transport.rocm_sdma import SdmaCopyEngines

# Flags at bytes 0 (full) and 8 (empty) of each shared buffer, and at 16 the
# local staging for the flag this rank writes to its previous stage's empty when
# that stage is on another node; the copy engines' own words from
# _ENGINE_OFFSET, data from _DATA_OFFSET.
_ENGINE_OFFSET = 64
_DATA_OFFSET = 256


def _check(result) -> Any:
    err, *rest = result if isinstance(result, tuple) else (result,)
    if int(err) != 0:
        raise RuntimeError(f"CUDA call failed: {err}")
    return rest[0] if len(rest) == 1 else rest


class _Region(NamedTuple):
    """One tensor's region in a send or receive buffer."""

    offset: int
    row_bytes: int
    max_rows: int
    dtype: torch.dtype
    row_shape: tuple[int, ...]


def _layout(persistent: dict[str, torch.Tensor]) -> dict[str, _Region]:
    layout, offset = {}, 0
    for key, t in persistent.items():
        row_bytes = t[0].numel() * t.element_size()
        layout[key] = _Region(
            offset, row_bytes, t.shape[0], t.dtype, tuple(t.shape[1:])
        )
        offset += (t.shape[0] * row_bytes + 255) // 256 * 256
    return layout


def _nbytes(layout: dict[str, _Region]) -> int:
    return max(
        (r.offset + r.max_rows * r.row_bytes for r in layout.values()), default=0
    )


def _views(
    buf: torch.Tensor, layout: dict[str, _Region], rows: dict[str, int]
) -> dict[str, torch.Tensor]:
    """The first `rows[key]` rows of each key's region of `buf`."""
    out = {}
    for key, n in rows.items():
        r = layout[key]
        region = buf[r.offset : r.offset + n * r.row_bytes]
        out[key] = region.view(r.dtype).view(n, *r.row_shape)
    return out


def _device_bytes(ptr: int, nbytes: int) -> torch.Tensor:
    cai = dict(shape=(nbytes,), typestr="|u1", data=(ptr, False), version=3)
    return torch.as_tensor(SimpleNamespace(__cuda_array_interface__=cai), device="cuda")


class CopyEngineUnavailable(RuntimeError):
    """Copy engines are not usable. Raised on every rank alike."""


def _close_peer(ptr: int) -> None:
    # CudaRTLibrary calls HIP's IPC close on ROCm.
    from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    CudaRTLibrary().cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))


class _CudaCopyEngines:
    """CUDA's flag ops (stream memory ops) and, for a sender, its peer copy to
    the next stage (memcpys on copy engines)."""

    @staticmethod
    def check_device(device: int) -> None:
        import cuda.bindings.driver as cu

        attr = cu.CUdevice_attribute
        memops = attr.CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS
        dev = _check(cu.cuDeviceGet(device))
        if not _check(cu.cuDeviceGetAttribute(memops, dev)):
            raise RuntimeError(f"GPU {device} lacks 64-bit stream memory ops")

    @staticmethod
    def wait_flag(stream: torch.cuda.Stream, addr: int, at_least: int) -> None:
        from cuda.bindings import driver as cu

        result = cu.cuStreamWaitValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(at_least),
            int(cu.CUstreamWaitValue_flags.CU_STREAM_WAIT_VALUE_GEQ),
        )
        _check(result)

    @staticmethod
    def write_flag(stream: torch.cuda.Stream, addr: int, value: int) -> None:
        from cuda.bindings import driver as cu

        # Default flags: a system-scope fence orders the stream's earlier writes
        # (the peer copies) before this one.
        result = cu.cuStreamWriteValue64(
            cu.CUstream(stream.cuda_stream),
            cu.CUdeviceptr(addr),
            cu.cuuint64_t(value),
            0,
        )
        _check(result)

    @classmethod
    def write_remote_flag(
        cls, stream: torch.cuda.Stream, addr: int, value: int, staging: int
    ) -> None:
        """As `write_flag`, for `addr` on another node, which stream memory ops
        cannot write: through `staging` (local) and a peer copy."""
        from cuda.bindings import runtime as cudart

        cls.write_flag(stream, staging, value)
        kind = cudart.cudaMemcpyKind.cudaMemcpyDefault
        _check(cudart.cudaMemcpyAsync(addr, staging, 8, kind, stream.cuda_stream))

    def __init__(
        self,
        send_buf: int,
        peer_recv_buf: int,
        peer_full: int,
        words: int,
        peer_pci: tuple[int, int, int],
        cross_node: bool,
    ) -> None:
        """`words`: this rank's shared-buffer bytes for the staging of `full`
        when the peer is on another node (`cross_node`); `peer_pci` is for SDMA
        and unused here."""
        self.send_buf = send_buf
        self.peer_recv_buf = peer_recv_buf
        self.peer_full = peer_full
        self.staging = words if cross_node else None

    def copy(
        self, stream: torch.cuda.Stream, layout: dict, rows: dict, seq: int
    ) -> None:
        """Queue on `stream` the copy of each key's first `rows` rows into the
        peer's receive region, then the write of `full = seq`."""
        from cuda.bindings import runtime as cudart

        for key, n in rows.items():
            r = layout[key]
            if n:
                result = cudart.cudaMemcpyAsync(
                    self.peer_recv_buf + r.offset,
                    self.send_buf + r.offset,
                    n * r.row_bytes,
                    cudart.cudaMemcpyKind.cudaMemcpyDefault,
                    stream.cuda_stream,
                )
                _check(result)
        if self.staging is None:
            self.write_flag(stream, self.peer_full, seq)
        else:
            self.write_remote_flag(stream, self.peer_full, seq, self.staging)


def _ipc_share(nbytes: int) -> tuple[int, Any, Callable[[], None]]:
    """A zeroed buffer on this GPU: its pointer, the handle a peer opens it
    with, and its release."""
    from vllm import _custom_ops as ops

    ptr, handle = ops.allocate_shared_buffer_and_handle(nbytes)
    return ptr, handle, lambda: ops.free_shared_buffer(ptr)


def _ipc_open(handle: Any, nbytes: int) -> tuple[int, Callable[[], None]]:
    from vllm import _custom_ops as ops

    ptr = ops.open_mem_handle(handle)
    return ptr, lambda: _close_peer(ptr)


def _fabric_map(handle: Any, size: int) -> int:
    """Map a cuMem allocation for this GPU to a new address."""
    from cuda.bindings import driver as cu

    ptr = int(_check(cu.cuMemAddressReserve(size, 0, 0, 0)))
    try:
        _check(cu.cuMemMap(ptr, size, 0, handle, 0))
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = torch.accelerator.current_device_index()
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _check(cu.cuMemSetAccess(ptr, size, [access], 1))
    except Exception:
        _fabric_unmap(ptr, size)
        raise
    return ptr


def _fabric_unmap(ptr: int, size: int) -> None:
    from cuda.bindings import driver as cu

    # Not checked: also undoes a partial `_fabric_map`.
    cu.cuMemUnmap(ptr, size)
    cu.cuMemAddressFree(ptr, size)


def _fabric_share(nbytes: int) -> tuple[int, Any, Callable[[], None]]:
    """As `_ipc_share`, through a FABRIC handle."""
    from cuda.bindings import driver as cu

    from vllm.utils.vmm_driver import imex_channel_available

    if not imex_channel_available():
        raise RuntimeError("no IMEX channel for FABRIC handles")
    fabric = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = torch.accelerator.current_device_index()
    prop.requestedHandleTypes = fabric
    granularity = _check(cu.cuMemGetAllocationGranularity(prop, 0))
    size = -(-nbytes // granularity) * granularity
    handle = _check(cu.cuMemCreate(size, prop, 0))
    try:
        ptr = _fabric_map(handle, size)
    except Exception:
        cu.cuMemRelease(handle)
        raise

    def release() -> None:
        _fabric_unmap(ptr, size)
        _check(cu.cuMemRelease(handle))

    try:
        exported = _check(cu.cuMemExportToShareableHandle(handle, fabric, 0))
        _check(cu.cuMemsetD8(ptr, 0, size))
        torch.accelerator.synchronize()
    except Exception:
        release()
        raise
    return ptr, (bytes(exported.data), size), release


def _fabric_open(handle: Any, nbytes: int) -> tuple[int, Callable[[], None]]:
    """As `_ipc_open`, for a buffer from `_fabric_share`."""
    from cuda.bindings import driver as cu

    exported, size = handle
    fabric = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
    imported = _check(cu.cuMemImportFromShareableHandle(exported, fabric))
    try:
        ptr = _fabric_map(imported, size)
    finally:
        # The mapping keeps the memory alive.
        cu.cuMemRelease(imported)
    return ptr, lambda: _fabric_unmap(ptr, size)


class _ChainSetup:
    """Collective setup of buffers shared over a PP chain.

    Anything that can differ between ranks runs inside `step`, and the ranks
    share its outcome before going on, so they all agree. That includes the
    other chains over TP (a stage's TP ranks must all use copy engines or none,
    since NCCL's receive all-gathers over TP) and PCP, so every rank makes the
    same choice."""

    def __init__(self, pp_group: "GroupCoordinator") -> None:
        from vllm.distributed.parallel_state import (
            get_pcp_group,
            get_tp_group,
            in_the_same_node_as,
        )

        self.pp_group = pp_group
        self.other_chains = [
            g for g in (get_tp_group(), get_pcp_group()) if g.world_size > 1
        ]
        self.one_node = all(in_the_same_node_as(pp_group.cpu_group, source_rank=0))
        self.share, self.open_peer = _ipc_share, _ipc_open
        if not self.one_node:
            self.share, self.open_peer = _fabric_share, _fabric_open
        # Releases this rank's buffers and peer mappings, in setup order.
        self.releases: list[Callable[[], None]] = []

    def step(self, fn: Callable[[], Any]) -> list[Any]:
        """Every PP rank's result of `fn`. Raises `CopyEngineUnavailable` on
        every rank alike, after releasing everything, if `fn` raised on any
        rank of any chain."""
        out = error = None
        try:
            out = fn()
        except Exception as e:
            error = repr(e)
        gathered: list[Any] = [None] * self.pp_group.world_size
        torch.distributed.all_gather_object(
            gathered, (out, error), group=self.pp_group.cpu_group
        )
        errors = [e for _, e in gathered if e]
        # In turn over TP then PCP, so each rank sees every chain's errors.
        for group in self.other_chains:
            group_errors: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(
                group_errors, errors[0] if errors else None, group=group.cpu_group
            )
            errors = errors or [e for e in group_errors if e]
        if errors:
            # Best effort: every rank must still raise the same error.
            for release in reversed(self.releases):
                with contextlib.suppress(Exception):
                    release()
            raise CopyEngineUnavailable(f"PP copy engines are not usable: {errors[0]}")
        return [o for o, _ in gathered]

    def allocate(self, nbytes: int) -> tuple[int, Any]:
        """A zeroed buffer on this GPU to share: its pointer and handle."""
        ptr, handle, release = self.share(nbytes)
        self.releases.append(release)
        return ptr, handle

    def open(self, handle: Any, nbytes: int) -> int:
        """Map a peer's shared buffer."""
        ptr, release = self.open_peer(handle, nbytes)
        self.releases.append(release)
        return ptr

    def check_connected(self, physical_devices: list[int]) -> None:
        # Across nodes, only GPUs in one NVLink domain map each other's FABRIC
        # memory, so mapping it checks the same.
        if self.one_node and not current_platform.is_fully_connected(physical_devices):
            raise RuntimeError("PP GPUs are not all directly connected")


def _device_info() -> tuple[int, tuple[int, int, int]]:
    """This GPU's physical id and PCI address."""
    device = torch.accelerator.current_device_index()
    phys = current_platform.visible_device_id_to_physical_device_id(device)
    props = torch.cuda.get_device_properties(device)
    return phys, (props.pci_domain_id, props.pci_bus_id, props.pci_device_id)


class CopyEngineTransport(PPTransport):
    def __init__(
        self,
        vllm_config: "VllmConfig",
        pp_group: "GroupCoordinator",
        persistent: dict[str, torch.Tensor] | None,
        broadcast_specs: dict[str, dict[str, BroadcastSpec]] | None = None,
    ) -> None:
        """Collective over the PP, TP and PCP groups. Raises `CopyEngineUnavailable`
        on every rank alike, with nothing left allocated, if copy engines are
        not usable on some rank."""
        # The same on every rank, so this raises before any collective.
        engines: type[_CudaCopyEngines] | type[SdmaCopyEngines]
        if current_platform.is_cuda():
            engines = _CudaCopyEngines
        elif current_platform.is_rocm():
            from vllm.distributed.pp_transport import rocm_sdma

            engines = rocm_sdma.SdmaCopyEngines
        else:
            raise CopyEngineUnavailable("PP copy engines need CUDA or ROCm")
        self.engines = engines

        setup = _ChainSetup(pp_group)
        rank = pp_group.rank_in_group

        def allocate_recv() -> tuple[Any, ...]:
            if not setup.one_node and engines is not _CudaCopyEngines:
                raise RuntimeError("PP SDMA copies need one node")
            layout = _layout(persistent) if persistent is not None else {}
            engines.check_device(torch.accelerator.current_device_index())
            # Zeroed before the handle is shared.
            ptr, handle = setup.allocate(_DATA_OFFSET + _nbytes(layout))
            return ptr, handle, layout, *_device_info()

        ranks = setup.step(allocate_recv)
        ptr, _, layout, _, _ = ranks[rank]

        def open_rank(r: int) -> int:
            return setup.open(ranks[r][1], _DATA_OFFSET + _nbytes(ranks[r][2]))

        def connect() -> tuple[Any, ...]:
            setup.check_connected([r[3] for r in ranks])
            prev_ptr = next_ptr = send_ptr = None
            copier: _CudaCopyEngines | SdmaCopyEngines | None = None
            if not pp_group.is_first_rank:
                prev_ptr = open_rank(rank - 1)
            if not pp_group.is_last_rank:
                next_ptr = open_rank(rank + 1)
                # Outside the torch allocator, so memory profiling counts it.
                send_ptr, _, release = _ipc_share(_nbytes(ranks[rank + 1][2]))
                setup.releases.append(release)
                copier = engines(
                    send_ptr,
                    next_ptr + _DATA_OFFSET,
                    next_ptr,
                    ptr + _ENGINE_OFFSET,
                    ranks[rank + 1][4],
                    not setup.one_node,
                )
            return prev_ptr, send_ptr, copier

        prev_ptr, send_ptr, self.copier = setup.step(connect)[rank]
        # TODO: broadcasts on SDMA engines; until then ROCm keeps them on NCCL.
        self.broadcasts: dict[str, PPBroadcast] = {}
        if engines is _CudaCopyEngines:
            self.broadcasts = {
                name: CopyEngineBroadcast(setup, specs)
                for name, specs in (broadcast_specs or {}).items()
            }

        # Local staging for the empty flag written to another node.
        self.stage_empty = None if setup.one_node else ptr + 16
        if not pp_group.is_first_rank:
            assert persistent is not None and prev_ptr is not None
            self.src = rank - 1
            self.persistent = persistent
            self.recv_layout = layout
            self.recv_buf = _device_bytes(ptr + _DATA_OFFSET, _nbytes(layout))
            self.full = ptr
            self.peer_empty = prev_ptr + 8
        if not pp_group.is_last_rank:
            assert send_ptr is not None and self.copier is not None
            self.dst = rank + 1
            self.send_layout = ranks[rank + 1][2]
            self.send_specs = {
                k: (r.dtype, r.row_shape) for k, r in self.send_layout.items()
            }
            self.send_buf = _device_bytes(send_ptr, _nbytes(self.send_layout))
            self.empty = ptr + 8
            self.stream = torch.cuda.Stream()
            self.seq = 0
            # The send buffer's last peer copy.
            self.peer_done: torch.cuda.Event | None = None
            # Metadata sends with their step's peer_done.
            self.pending: deque[tuple[Any, torch.cuda.Event]] = deque()

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        """This step's tensors, as views of the persistent tensors. The wait
        for the previous stage and the copy are queued on the current stream
        when `.tensors` is first read, so GPU work queued before then (input
        preparation) overlaps the transfer, as with NCCL."""
        from vllm.v1.worker.gpu_worker import AsyncIntermediateTensors

        meta = pp_group.recv_object(src=self.src)
        src = _views(self.recv_buf, self.recv_layout, meta["rows"])
        out = {k: self.persistent[k][: v.shape[0]] for k, v in src.items()}

        def copy_in() -> None:
            stream = torch.cuda.current_stream()
            self.engines.wait_flag(stream, self.full, meta["seq"])
            for key, view in src.items():
                out[key].copy_(view)
            if self.stage_empty is None:
                self.engines.write_flag(stream, self.peer_empty, meta["seq"])
            else:
                _CudaCopyEngines.write_remote_flag(
                    stream, self.peer_empty, meta["seq"], self.stage_empty
                )

        return AsyncIntermediateTensors(out, comm_postprocess=[copy_in])

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        check_intermediate_tensors(tensors, self.send_specs)
        rows = {k: t.shape[0] for k, t in tensors.items()}
        self.seq += 1
        meta_work = pp_group.isend_object(dict(seq=self.seq, rows=rows), dst=self.dst)

        # Main stream: pack once the previous peer copy is done.
        main = torch.cuda.current_stream()
        if self.peer_done is not None:
            main.wait_event(self.peer_done)
        for key, dst in _views(self.send_buf, self.send_layout, rows).items():
            dst.copy_(tensors[key])
        packed = torch.cuda.Event()
        packed.record(main)

        # Side stream: peer copy once the receive region is empty, then publish.
        self.stream.wait_event(packed)
        self.engines.wait_flag(self.stream, self.empty, self.seq - 1)
        self.copier.copy(self.stream, self.send_layout, rows, self.seq)
        self.peer_done = torch.cuda.Event()
        self.peer_done.record(self.stream)

        # gloo sends complete only in wait(), which blocks until the peer
        # receives. Step k+1's copy waited for empty >= k, so k was received.
        self.pending.append((meta_work, self.peer_done))
        while len(self.pending) > 1 and self.pending[1][1].query():
            self.pending.popleft()[0].wait()


class CopyEngineBroadcast(PPBroadcast):
    """`PPBroadcast` on CUDA copy engines.

    Each receiver shares a buffer with its `full` flag and a receive region;
    the last rank shares one with an `empty` flag per receiver. Step N:

    - last rank: pack the tensors into its send buffer; per receiver, wait
      `empty >= N - 1`, peer-copy into its region and write its `full = N`.
    - receiver: wait `full >= N`, copy the region out and write `empty = N`.

    Receivers enqueue the wait at step N, well before the last rank samples
    that step; as a stream memory op it occupies no SM, unlike an NCCL receive
    kernel.
    """

    def __init__(self, setup: _ChainSetup, specs: dict[str, BroadcastSpec]) -> None:
        """Part of a `CopyEngineTransport`'s collective setup."""
        rank, last = setup.pp_group.rank_in_group, setup.pp_group.world_size - 1
        self.is_last_rank = rank == last
        self.layout = _layout(
            {k: torch.empty(n, dtype=d, device="meta") for k, (d, n) in specs.items()}
        )
        recv_nbytes = _DATA_OFFSET + _nbytes(self.layout)
        last_nbytes = _DATA_OFFSET + 8 * last

        def allocate() -> tuple[Any, ...]:
            _CudaCopyEngines.check_device(torch.accelerator.current_device_index())
            # Zeroed before the handle is shared.
            ptr, handle = setup.allocate(
                last_nbytes if self.is_last_rank else recv_nbytes
            )
            return ptr, handle, *_device_info()

        ranks = setup.step(allocate)
        ptr = ranks[rank][0]

        def connect() -> tuple[Any, ...]:
            setup.check_connected([r[2] for r in ranks])
            if not self.is_last_rank:
                return setup.open(ranks[last][1], last_nbytes), None, []
            # Outside the torch allocator, so memory profiling counts it.
            send_ptr, _, release = _ipc_share(_nbytes(self.layout))
            setup.releases.append(release)
            copiers = []
            for r in range(last):
                peer = setup.open(ranks[r][1], recv_nbytes)
                copiers.append(
                    _CudaCopyEngines(
                        send_ptr,
                        peer + _DATA_OFFSET,
                        peer,
                        ptr + _ENGINE_OFFSET,
                        ranks[r][3],
                        not setup.one_node,
                    )
                )
            return None, send_ptr, copiers

        last_ptr, send_ptr, self.copiers = setup.step(connect)[rank]
        self.seq = 0
        if self.is_last_rank:
            self.send_buf = _device_bytes(send_ptr, _nbytes(self.layout))
            self.empty = [ptr + _DATA_OFFSET + 8 * r for r in range(last)]
        else:
            self.recv_buf = _device_bytes(ptr + _DATA_OFFSET, _nbytes(self.layout))
            self.full = ptr
            self.peer_empty = last_ptr + _DATA_OFFSET + 8 * rank
            # Local staging for the empty flag written to another node.
            self.stage_empty = None if setup.one_node else ptr + 16

    def send(self, tensors: dict[str, torch.Tensor]) -> None:
        stream = torch.cuda.current_stream()
        self.seq += 1
        numel = {k: t.numel() for k, t in tensors.items()}
        # Packing is stream-ordered after the previous step's peer copies.
        for key, dst in _views(self.send_buf, self.layout, numel).items():
            dst.copy_(tensors[key].reshape(-1))
        for empty, copier in zip(self.empty, self.copiers):
            _CudaCopyEngines.wait_flag(stream, empty, self.seq - 1)
            copier.copy(stream, self.layout, numel, self.seq)

    def recv(self, shapes: dict[str, tuple[int, ...]]) -> dict[str, torch.Tensor]:
        stream = torch.cuda.current_stream()
        self.seq += 1
        _CudaCopyEngines.wait_flag(stream, self.full, self.seq)
        numel = {k: math.prod(shape) for k, shape in shapes.items()}
        out = {
            k: view.clone().view(shapes[k])
            for k, view in _views(self.recv_buf, self.layout, numel).items()
        }
        if self.stage_empty is None:
            _CudaCopyEngines.write_flag(stream, self.peer_empty, self.seq)
        else:
            _CudaCopyEngines.write_remote_flag(
                stream, self.peer_empty, self.seq, self.stage_empty
            )
        return out
