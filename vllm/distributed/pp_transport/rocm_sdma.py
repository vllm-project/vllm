# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The flag ops and peer copy of `copy_engine.CopyEngineTransport` on ROCm
(gfx950): HIP stream memory ops and SDMA engines.

On HIP 7.16 a HIP peer copy runs as a blit kernel on the sender's CUs
(`hipMemcpyFlagExtPreferCE` does not apply to device-to-device copies, and
`hipMemcpyDeviceToDeviceNoCU` picks engines whose peer copy fails on MI355X
while returning success). The copies therefore go through ROCr's
`hsa_amd_memory_async_copy_on_engine` on explicit engines, kept in order with
the side stream by HSA signals. Per step N:

- the host queues the data copies behind a dependency signal, which the side
  stream opens (writes 0) after the transport's `empty >= N - 1` wait;
- two 8-byte copies of N, queued behind the data copies, publish `full = N` to
  the receiver and `sent = N` to this rank;
- the side stream waits for `sent >= N`, so the transport's event recorded on
  it covers the copies, as on CUDA.

The copies sit on their engines' queues, blocked on the dependency signal, until
the side stream opens it. ROCr gives each engine one queue per process, so only
other SDMA peer copies from this GPU on the same engines would wait behind them:
host copies run on engines 0 and 1, and HIP peer copies on blit kernels.

The shared buffers come from `allocate_shared_buffer_and_handle`, which on ROCm
allocates uncached memory, so a stream wait never reads a stale L2 line.
"""

import ctypes
import functools
import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

# The copier's words in the shared buffer: `sent`, then the ring of 8-byte
# sources of the published step numbers.
_SEQ_SOURCES = 8
# Steps whose signals may be in flight; an entry is reused _RING steps later.
_RING = 16
# Two even xGMI engines fill one link direction; odd engines hang on MI355X.
_ENGINES = (1 << 2, 1 << 4)
_ALIGN = 256

_HSA_DEVICE_TYPE_GPU = 1
_HSA_AGENT_INFO_DEVICE = 17
_HSA_AMD_AGENT_INFO_BDFID = 0xA006
_HSA_AMD_AGENT_INFO_DOMAIN = 0xA00F
# GPU_ONLY signals have a value pointer, which a stream can write.
_HSA_AMD_SIGNAL_AMD_GPU_ONLY = 1
_HSA_SIGNAL_CONDITION_LT = 2
_HSA_WAIT_STATE_ACTIVE = 1
_HIP_STREAM_WAIT_VALUE_GTE = 0


class _Agent(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class _Signal(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]


class _Hsa:
    """The ROCr calls of an SDMA copy, over ctypes."""

    def __init__(self) -> None:
        lib = ctypes.CDLL("libhsa-runtime64.so.1")
        self._visit_type = ctypes.CFUNCTYPE(ctypes.c_int, _Agent, ctypes.c_void_p)
        lib.hsa_iterate_agents.argtypes = [self._visit_type, ctypes.c_void_p]
        lib.hsa_agent_get_info.argtypes = [_Agent, ctypes.c_int, ctypes.c_void_p]
        lib.hsa_amd_signal_create.argtypes = [
            ctypes.c_int64,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.POINTER(_Signal),
        ]
        lib.hsa_amd_signal_value_pointer.argtypes = [
            _Signal,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.hsa_amd_memory_copy_engine_status.argtypes = [
            _Agent,
            _Agent,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.hsa_signal_store_relaxed.argtypes = [_Signal, ctypes.c_int64]
        lib.hsa_signal_wait_scacquire.argtypes = [
            _Signal,
            ctypes.c_int,
            ctypes.c_int64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.hsa_signal_wait_scacquire.restype = ctypes.c_int64
        lib.hsa_amd_memory_async_copy_on_engine.argtypes = [
            ctypes.c_void_p,
            _Agent,
            ctypes.c_void_p,
            _Agent,
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.POINTER(_Signal),
            _Signal,
            ctypes.c_uint32,
            ctypes.c_bool,
        ]
        if lib.hsa_init():
            raise RuntimeError("hsa_init failed")
        self.lib = lib
        self.agents: dict[tuple[int, int], _Agent] = {}

        def visit(agent, _) -> int:
            kind = ctypes.c_uint32()
            lib.hsa_agent_get_info(agent, _HSA_AGENT_INFO_DEVICE, ctypes.byref(kind))
            if kind.value == _HSA_DEVICE_TYPE_GPU:
                domain, bdf = ctypes.c_uint32(), ctypes.c_uint32()
                for attr, out in (
                    (_HSA_AMD_AGENT_INFO_DOMAIN, domain),
                    (_HSA_AMD_AGENT_INFO_BDFID, bdf),
                ):
                    lib.hsa_agent_get_info(agent, attr, ctypes.byref(out))
                key = (domain.value, bdf.value & ~0x7)
                self.agents[key] = _Agent(agent.handle)
            return 0

        lib.hsa_iterate_agents(self._visit_type(visit), None)

    def agent(self, domain: int, bdf: int) -> _Agent:
        if (domain, bdf) not in self.agents:
            raise RuntimeError(f"no HSA GPU agent at PCI {domain:#x}:{bdf:#x}")
        return self.agents[(domain, bdf)]

    def free_engines(self, dst: _Agent, src: _Agent) -> int:
        """The mask of SDMA engines free for copies from `src` to `dst`."""
        mask = ctypes.c_uint32()
        if self.lib.hsa_amd_memory_copy_engine_status(dst, src, ctypes.byref(mask)):
            return 0
        return mask.value

    def signal(self) -> _Signal:
        s = _Signal()
        if self.lib.hsa_amd_signal_create(
            1, 0, None, _HSA_AMD_SIGNAL_AMD_GPU_ONLY, ctypes.byref(s)
        ):
            raise RuntimeError("hsa_amd_signal_create failed")
        return s

    def value_pointer(self, signal: _Signal) -> int:
        p = ctypes.c_void_p()
        if self.lib.hsa_amd_signal_value_pointer(signal, ctypes.byref(p)):
            raise RuntimeError("hsa_amd_signal_value_pointer failed")
        assert p.value is not None
        return p.value

    def store(self, signal: _Signal, value: int) -> None:
        self.lib.hsa_signal_store_relaxed(signal, value)

    def wait_zero(self, signal: _Signal) -> None:
        while (
            self.lib.hsa_signal_wait_scacquire(
                signal, _HSA_SIGNAL_CONDITION_LT, 1, 1 << 40, _HSA_WAIT_STATE_ACTIVE
            )
            > 0
        ):
            pass

    def copy(
        self,
        dst: int,
        dst_agent: _Agent,
        src: int,
        src_agent: _Agent,
        size: int,
        deps: list[_Signal],
        done: _Signal,
        engine: int,
    ) -> None:
        """Queue a copy on `engine` that starts once every signal in `deps` is
        0 and decrements `done` when it finishes."""
        dep_array = (_Signal * len(deps))(*deps)
        if self.lib.hsa_amd_memory_async_copy_on_engine(
            dst,
            dst_agent,
            src,
            src_agent,
            size,
            len(deps),
            dep_array,
            done,
            engine,
            True,
        ):
            raise RuntimeError("hsa_amd_memory_async_copy_on_engine failed")


@functools.cache
def _hip() -> ctypes.CDLL:
    lib = ctypes.CDLL("libamdhip64.so")
    lib.hipStreamWaitValue64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint,
        ctypes.c_uint64,
    ]
    lib.hipStreamWriteValue64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint,
    ]
    return lib


@functools.cache
def _hsa() -> _Hsa:
    return _Hsa()


def _agent(pci: tuple[int, int, int]) -> _Agent:
    """The HSA agent at PCI (domain, bus, device)."""
    domain, bus, device = pci
    return _hsa().agent(domain, (bus << 8) | (device << 3))


class _StepSignals(NamedTuple):
    dep: _Signal  # Opened by the side stream.
    data: tuple[_Signal, ...]  # One per engine, counts its data copies.
    full: _Signal  # The copy of the step number into the receiver's `full`.
    sent: _Signal  # The copy of the step number into this rank's `sent`.


class SdmaCopyEngines:
    """ROCm's flag ops and, for a sender, its peer copy to the next stage."""

    @staticmethod
    def check_device(device: int) -> None:
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            raise RuntimeError("PP SDMA copies need gfx950 (MI355X)")

    @staticmethod
    def wait_flag(stream: torch.cuda.Stream, addr: int, at_least: int) -> None:
        mask = 0xFFFF_FFFF_FFFF_FFFF
        gte = _HIP_STREAM_WAIT_VALUE_GTE
        if err := _hip().hipStreamWaitValue64(
            stream.cuda_stream, addr, at_least, gte, mask
        ):
            raise RuntimeError(f"hipStreamWaitValue64 failed: {err}")

    @staticmethod
    def write_flag(stream: torch.cuda.Stream, addr: int, value: int) -> None:
        if err := _hip().hipStreamWriteValue64(stream.cuda_stream, addr, value, 0):
            raise RuntimeError(f"hipStreamWriteValue64 failed: {err}")

    def __init__(
        self,
        send_buf: int,
        peer_recv_buf: int,
        peer_full: int,
        words: int,
        peer_pci: tuple[int, int, int],
        cross_node: bool,
    ) -> None:
        """`words`: this rank's uncached shared-buffer bytes for `sent` and
        the step-number sources; `peer_pci`: the next stage's PCI address.
        The peer must be on this node (`cross_node` false)."""
        assert not cross_node, "PP SDMA copies need one node"
        props = torch.cuda.get_device_properties(
            torch.accelerator.current_device_index()
        )
        self.agent = _agent(
            (props.pci_domain_id, props.pci_bus_id, props.pci_device_id)
        )
        self.peer_agent = _agent(peer_pci)
        hsa = _hsa()
        free = hsa.free_engines(self.peer_agent, self.agent)
        if any(e & ~free for e in _ENGINES):
            raise RuntimeError(
                f"SDMA engines {[e.bit_length() - 1 for e in _ENGINES]} are not "
                f"free for xGMI copies to the next stage (free mask {free:#x})"
            )
        self.send_buf = send_buf
        self.peer_recv_buf = peer_recv_buf
        self.peer_full = peer_full
        self.sent, self.seq_sources = words, words + _SEQ_SOURCES
        self.ring = [
            _StepSignals(
                hsa.signal(),
                tuple(hsa.signal() for _ in _ENGINES),
                hsa.signal(),
                hsa.signal(),
            )
            for _ in range(_RING)
        ]

    def copy(
        self, stream: torch.cuda.Stream, layout: dict, rows: dict, seq: int
    ) -> None:
        """Queue, behind `stream`'s work, the copy of each key's first `rows`
        rows into the peer's receive region and the publish of `full = seq`,
        and make `stream` wait for them."""
        hsa = _hsa()
        i = seq % _RING
        sig = self.ring[i]
        if seq > _RING:
            # Resetting a signal that a queued copy still uses deadlocks it.
            # `sent` is the entry's last copy, queued after `full` on the same
            # engine. This blocks only if the host is _RING steps ahead of the
            # GPU, more than vLLM keeps batches in flight.
            hsa.wait_zero(sig.sent)

        # Each key's rows split across the engines, in 256-byte pieces.
        copies: list[list[tuple[int, int]]] = [[] for _ in _ENGINES]
        for key, n in rows.items():
            r = layout[key]
            size = n * r.row_bytes
            piece = -(-size // len(_ENGINES) // _ALIGN) * _ALIGN
            for e in range(len(_ENGINES)):
                lo = e * piece
                if lo < size:
                    copies[e].append((r.offset + lo, min(piece, size - lo)))

        hsa.store(sig.dep, 1)
        for done, engine_copies in zip(sig.data, copies):
            hsa.store(done, len(engine_copies))
        hsa.store(sig.full, 1)
        hsa.store(sig.sent, 1)
        for engine, done, engine_copies in zip(_ENGINES, sig.data, copies):
            for offset, size in engine_copies:
                hsa.copy(
                    self.peer_recv_buf + offset,
                    self.peer_agent,
                    self.send_buf + offset,
                    self.agent,
                    size,
                    [sig.dep],
                    done,
                    engine,
                )
        # Behind `dep` too: with no rows the data signals start at 0.
        seq_source = self.seq_sources + 8 * i
        after_data = [sig.dep, *sig.data]
        for dst, agent, done in (
            (self.peer_full, self.peer_agent, sig.full),
            (self.sent, self.agent, sig.sent),
        ):
            hsa.copy(
                dst, agent, seq_source, self.agent, 8, after_data, done, _ENGINES[0]
            )

        self.write_flag(stream, seq_source, seq)
        self.write_flag(stream, hsa.value_pointer(sig.dep), 0)
        self.wait_flag(stream, self.sent, seq)


# `SdmaAllGather`: one even xGMI engine per peer (7 at TP8).
_GATHER_ENGINES = tuple(1 << e for e in range(2, 16, 2))
# Exchanges whose signals may be in flight; an entry is reused that many
# exchanges later.
_GATHER_RING = 64
# The epochs an arrival word takes, 1 .. _GATHER_EPOCHS - 1 (0: never written).
_GATHER_EPOCHS = 1 << 31


@triton.jit
def _gather_chunk_kernel(
    slots_ptr,
    words_ptr,
    dst_ptr,
    dst_stride,
    row0,
    rows,
    max_rows,
    width,
    epoch,
    word0,
    rank,
    WORLD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """dst[r, s * width ..] = slots[s, row0 + r, ..] once rank s's arrival
    word `word0 + s` holds `epoch`. Scalar polls past the caches; the loads
    below follow them by control dependency."""
    for s in tl.static_range(WORLD):
        if s != rank:
            w = tl.load(words_ptr + word0 + s, volatile=True, cache_modifier=".cv")
            while w != epoch:
                w = tl.load(words_ptr + word0 + s, volatile=True, cache_modifier=".cv")
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_W)
    m = (r[:, None] < rows) & (cols[None, :] < width)
    for s in tl.static_range(WORLD):
        src = (s * max_rows + row0 + r[:, None]).to(tl.int64) * width + cols[None, :]
        x = tl.load(slots_ptr + src, mask=m, cache_modifier=".cv")
        dst = r[:, None].to(tl.int64) * dst_stride + s * width + cols[None, :]
        tl.store(dst_ptr + dst, x, mask=m)


class _GatherSignals(NamedTuple):
    starts: tuple[_Signal, ...]  # one a chunk, opened by the stream
    data: tuple[_Signal, ...]  # one a (chunk, peer), counts its tensor copies
    words: tuple[_Signal, ...]  # one a (chunk, peer), its arrival-word copy


class SdmaAllGather:
    """All-gather of row blocks over the ranks of `group` on one node
    (gfx950), on the SDMA engines: no compute units and no RCCL.

    Every rank shares one uncached buffer holding, per tensor, every rank's
    slot `[world, max_rows, width]` bytes, and one arrival word per (chunk,
    source rank). An exchange (`begin`) moves the rows chunk by chunk:
    `push` writes this rank's rows of each tensor into its slot and has one
    engine per peer copy them into the same slot of the peer's buffer, then
    the exchange's epoch into the peer's arrival word of (chunk, this rank).
    The copies wait on a signal the current stream opens after the slot is
    written: no host wait, and no HIP event or stream after them. `gather`
    launches on the current stream the kernel that waits for a chunk's
    arrival words and interleaves every rank's rows into
    `[rows, world * width]`.

    The buffer has no handshake between exchanges: every rank's next `push`
    must follow every rank's `gather` of the previous exchange (e.g. through a
    collective in between). Raises `CopyEngineUnavailable` on every rank
    alike when any rank cannot set it up."""

    def __init__(
        self,
        group: "GroupCoordinator",
        max_rows: int,
        widths: Sequence[int],
        max_chunks: int,
    ) -> None:
        from vllm.distributed.pp_transport.copy_engine import (
            CopyEngineUnavailable,
            _device_bytes,
            _ipc_open,
            _ipc_share,
        )

        self.rank, self.world = group.rank_in_group, group.world_size
        self.max_rows, self.widths, self.max_chunks = (
            max_rows,
            tuple(widths),
            max_chunks,
        )
        self.peers = [(self.rank + i) % self.world for i in range(1, self.world)]
        self.offsets, at = [], 0
        for w in self.widths:
            self.offsets.append(at)
            at += -(-self.world * max_rows * w // _ALIGN) * _ALIGN
        # the stream-written epoch sources (one a ring entry), the arrival words
        self.sources, self.words_at = at, at + 8 * _GATHER_RING
        size = self.words_at + 8 * max_chunks * self.world
        self._close: list = []
        self.base: dict[int, int] = {}
        self.agents: list[_Agent] = []
        self.engines: dict[int, int] = {}

        def agree(step):
            out, error = None, None
            try:
                out = step()
            except Exception as e:
                error = f"rank {self.rank}: {e!r}"
            gathered: list = [None] * self.world
            torch.distributed.all_gather_object(
                gathered, (out, error), group=group.cpu_group
            )
            if errors := [e for _, e in gathered if e]:
                self.close()
                raise CopyEngineUnavailable(f"SDMA all-gather unusable: {errors[0]}")
            return [o for o, _ in gathered]

        def share():
            SdmaCopyEngines.check_device(torch.accelerator.current_device_index())
            if len(self.peers) > len(_GATHER_ENGINES):
                raise RuntimeError(f"{self.world} ranks: one engine a peer")
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            ptr, handle, release = _ipc_share(size)
            self._close.append(release)
            self.base[self.rank] = ptr
            return (props.pci_domain_id, props.pci_bus_id, props.pci_device_id), handle

        shared = agree(share)
        hsa = _hsa()

        def open_peers():
            self.agents[:] = [_agent(pci) for pci, _ in shared]
            own = self.agents[self.rank]
            for p, engine in zip(self.peers, _GATHER_ENGINES):
                if not hsa.free_engines(self.agents[p], own) & engine:
                    raise RuntimeError(f"SDMA engine {engine.bit_length() - 1} busy")
                self.engines[p] = engine
                ptr, close = _ipc_open(shared[p][1], size)
                self._close.append(close)
                self.base[p] = ptr

        agree(open_peers)
        buf = _device_bytes(self.base[self.rank], size)
        self.slots = [
            buf[o : o + self.world * max_rows * w].view(self.world, max_rows, w)
            for o, w in zip(self.offsets, self.widths)
        ]
        self.words = buf[self.words_at :].view(torch.int64)
        n = max_chunks * len(self.peers)
        self.ring = [
            _GatherSignals(
                tuple(hsa.signal() for _ in range(max_chunks)),
                tuple(hsa.signal() for _ in range(n)),
                tuple(hsa.signal() for _ in range(n)),
            )
            for _ in range(_GATHER_RING)
        ]
        for entry in self.ring:
            for sig in itertools.chain(*entry):
                hsa.store(sig, 0)
        self.sig, self.source = self.ring[0], 0
        self.exchanges = self.epoch = 0
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group.cpu_group)

    def begin(self) -> None:
        """Start an exchange."""
        hsa = _hsa()
        i = self.exchanges % _GATHER_RING
        self.sig = self.ring[i]
        self.source = self.base[self.rank] + self.sources + 8 * i
        self.exchanges += 1
        # A signal that a queued copy still depends on must not be re-armed.
        # This blocks only if the host is _GATHER_RING exchanges ahead.
        for sig in itertools.chain(*self.sig):
            hsa.wait_zero(sig)
        self.epoch = self.epoch % (_GATHER_EPOCHS - 1) + 1

    def push(self, chunk: int, row0: int, tensors: Sequence[torch.Tensor]) -> None:
        """This rank's rows `row0 ..` of chunk `chunk`, one `[rows, width]`
        tensor (any dtype, `width` bytes a row) per width, to every rank."""
        hsa, stream = _hsa(), torch.cuda.current_stream()
        rows = tensors[0].shape[0]
        for slot, t in zip(self.slots, tensors):
            slot[self.rank, row0 : row0 + rows].copy_(t.view(torch.uint8))
        start = self.sig.starts[chunk]
        hsa.store(start, 1)
        own, at_word = self.agents[self.rank], 8 * (chunk * self.world + self.rank)
        for j, p in enumerate(self.peers):
            data = self.sig.data[chunk * len(self.peers) + j]
            word = self.sig.words[chunk * len(self.peers) + j]
            hsa.store(data, len(tensors))
            hsa.store(word, 1)
            for o, w in zip(self.offsets, self.widths):
                at = o + (self.rank * self.max_rows + row0) * w
                hsa.copy(
                    self.base[p] + at, self.agents[p], self.base[self.rank] + at,
                    own, rows * w, [start], data, self.engines[p],
                )  # fmt: skip
            hsa.copy(
                self.base[p] + self.words_at + at_word, self.agents[p], self.source,
                own, 8, [data], word, self.engines[p],
            )  # fmt: skip
        SdmaCopyEngines.write_flag(stream, self.source, self.epoch)
        SdmaCopyEngines.write_flag(stream, hsa.value_pointer(start), 0)

    def gather(
        self,
        chunk: int,
        row0: int,
        rows: int,
        out: Sequence[torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Every rank's rows `row0 .. row0 + rows` of chunk `chunk`, one
        `[rows, world * width]` uint8 tensor per width: `out`'s (contiguous
        within a row) if given, else new ones."""
        if out is None:
            out = [
                s.new_empty(rows, self.world * w)
                for s, w in zip(self.slots, self.widths)
            ]
        for slot, w, dst in zip(self.slots, self.widths, out):
            block_r = max(1, min(16, 8192 // w))
            _gather_chunk_kernel[(triton.cdiv(rows, block_r),)](
                slot, self.words, dst, dst.stride(0), row0, rows, self.max_rows, w,
                self.epoch, chunk * self.world, self.rank, WORLD=self.world,
                BLOCK_R=block_r, BLOCK_W=triton.next_power_of_2(w), num_warps=4,
            )  # fmt: skip
        return list(out)

    def close(self) -> None:
        for close in reversed(self._close):
            close()
        self._close.clear()
