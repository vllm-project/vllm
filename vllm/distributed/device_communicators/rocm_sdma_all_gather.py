# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All-gather of row blocks between the ranks of one node on the SDMA engines
of ROCm gfx950 (`SdmaAllGather`)."""

import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm.distributed.pp_transport.rocm_sdma import (
    SdmaCopyEngines,
    gpu_agent,
    hsa_runtime,
)
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

_ALIGN = 256
# One even xGMI engine per peer (7 at TP8).
_GATHER_ENGINES = tuple(1 << e for e in range(2, 16, 2))
# The epochs an arrival word takes, 1 .. _GATHER_EPOCHS - 1 (0: never written).
_GATHER_EPOCHS = 1 << 31


@triton.jit
def _await_arrivals(words_ptr, epoch, word0, rank, WORLD: tl.constexpr):
    """Returns once every other rank's arrival word `word0 + s` holds `epoch`:
    uniform polls past the caches."""
    for s in tl.static_range(WORLD):
        if s != rank:
            w = tl.load(words_ptr + word0 + s, volatile=True, cache_modifier=".cv")
            while w != epoch:
                w = tl.load(words_ptr + word0 + s, volatile=True, cache_modifier=".cv")


# The row window, epoch and arrival word change from step to step; specializing
# on their values would compile new variants while serving.
@triton.jit(do_not_specialize=["row0", "rows", "epoch", "word0"])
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
    """dst[r, s * width ..] = slots[s, row0 + r, ..] (8-byte words) once rank
    s's arrival word `word0 + s` holds `epoch`; the loads below follow the
    polls by control dependency."""
    _await_arrivals(words_ptr, epoch, word0, rank, WORLD)
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_W)
    m = (r[:, None] < rows) & (cols[None, :] < width)
    for s in tl.static_range(WORLD):
        src = (s * max_rows + row0 + r[:, None]).to(tl.int64) * width + cols[None, :]
        x = tl.load(slots_ptr + src, mask=m, cache_modifier=".cv")
        dst = r[:, None].to(tl.int64) * dst_stride + s * width + cols[None, :]
        tl.store(dst_ptr + dst, x, mask=m)


@triton.jit(do_not_specialize=["epoch", "word0"])
def _arrival_wait_kernel(words_ptr, epoch, word0, rank, WORLD: tl.constexpr):
    _await_arrivals(words_ptr, epoch, word0, rank, WORLD)


class _GatherSignals(NamedTuple):
    starts: tuple  # one a chunk, opened by the stream
    data: tuple  # one a (chunk, peer), counts its tensor copies
    words: tuple  # one a (chunk, peer), its arrival-word copy
    # built once: each start's value address and each signal as a one-entry
    # dependency list of the copies that wait on it
    start_ptrs: tuple
    start_deps: tuple
    data_deps: tuple
    # the signals armed since the entry's last `begin`, the only ones it waits on
    armed: list


class SdmaAllGather:
    """All-gather of row blocks over the ranks of `group` on one node
    (gfx950): the transfers between GPUs run on the SDMA engines, not on RCCL
    or compute units; the copy into this rank's slot and the interleave run on
    the current stream.

    Every rank shares one uncached buffer holding, per tensor, every rank's
    slot `[world, max_rows, width]` bytes (`width` a multiple of 8), and one
    arrival word per (chunk, source rank). An exchange (`begin`) moves the
    rows chunk by chunk: `push` copies this rank's rows of each tensor into
    its slot and has one engine per peer copy them into the same slot of the
    peer's buffer, then the exchange's epoch into the peer's arrival word of
    (chunk, this rank). The engine copies wait on a signal the current stream
    opens after the slot is written, with no HIP event or stream after them.
    `gather` launches on the current stream the kernel that waits for a
    chunk's arrival words and interleaves every rank's rows into
    `[rows, world * width]`.

    The buffer has no handshake between exchanges: every rank's next `push`
    must follow every rank's `gather` of the previous exchange, or its last
    read of the slots after `wait` (e.g. through a collective in between).
    `begin` re-arms the signals of the exchange `ring` before it, waiting on
    the host until that exchange's copies are done. Raises
    `CopyEngineUnavailable` on every rank alike when any rank cannot set it
    up."""

    def __init__(
        self,
        group: "GroupCoordinator",
        max_rows: int,
        widths: Sequence[int],
        max_chunks: int,
        ring: int,
    ) -> None:
        from vllm.distributed.pp_transport.copy_engine import (
            CopyEngineUnavailable,
            device_bytes,
            ipc_open,
            ipc_share,
        )

        if any(w % 8 for w in widths):
            raise ValueError(f"row widths {widths} not multiples of 8 bytes")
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
        self.sources, self.words_at = at, at + 8 * ring
        size = self.words_at + 8 * max_chunks * self.world
        self._close: list = []
        self.base: dict[int, int] = {}
        self.agents: list = []
        self.engines: dict[int, int] = {}
        self.ring: list[_GatherSignals] = []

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
            hsa_runtime()
            if len(self.peers) > len(_GATHER_ENGINES):
                raise RuntimeError(f"{self.world} ranks: one engine a peer")
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            ptr, handle, release = ipc_share(size)
            self._close.append(release)
            self.base[self.rank] = ptr
            return (props.pci_domain_id, props.pci_bus_id, props.pci_device_id), handle

        shared = agree(share)
        hsa = hsa_runtime()

        def open_peers():
            self.agents[:] = [gpu_agent(pci) for pci, _ in shared]
            own = self.agents[self.rank]
            for p, engine in zip(self.peers, _GATHER_ENGINES):
                if not hsa.free_engines(self.agents[p], own) & engine:
                    raise RuntimeError(f"SDMA engine {engine.bit_length() - 1} busy")
                self.engines[p] = engine
                ptr, close = ipc_open(shared[p][1], size)
                self._close.append(close)
                self.base[p] = ptr
            n = max_chunks * len(self.peers)
            self.ring[:] = []
            for _ in range(ring):
                starts = tuple(hsa.signal() for _ in range(max_chunks))
                data = tuple(hsa.signal() for _ in range(n))
                words = tuple(hsa.signal() for _ in range(n))
                for sig in itertools.chain(starts, data, words):
                    hsa.store(sig, 0)
                self.ring.append(
                    _GatherSignals(
                        starts, data, words,
                        tuple(hsa.value_pointer(s) for s in starts),
                        tuple(hsa.deps([s]) for s in starts),
                        tuple(hsa.deps([s]) for s in data),
                        [],
                    )
                )  # fmt: skip

        agree(open_peers)
        buf = device_bytes(self.base[self.rank], size)
        self.slots = [
            buf[o : o + self.world * max_rows * w].view(self.world, max_rows, w)
            for o, w in zip(self.offsets, self.widths)
        ]
        self.words = buf[self.words_at :].view(torch.int64)
        self.sig, self.source = self.ring[0], 0
        self.exchanges = self.epoch = 0
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group.cpu_group)

    def begin(self) -> None:
        """Start an exchange."""
        hsa = hsa_runtime()
        i = self.exchanges % len(self.ring)
        self.sig = self.ring[i]
        self.source = self.base[self.rank] + self.sources + 8 * i
        self.exchanges += 1
        # A signal that a queued copy still depends on must not be re-armed.
        for sig in self.sig.armed:
            hsa.wait_zero(sig)
        self.sig.armed.clear()
        self.epoch = self.epoch % (_GATHER_EPOCHS - 1) + 1

    def push(self, chunk: int, row0: int, tensors: Sequence[torch.Tensor]) -> None:
        """This rank's rows `row0 ..` of chunk `chunk`, one `[rows, width]`
        tensor (any dtype, `width` bytes a row) per width, to every rank."""
        hsa, stream = hsa_runtime(), torch.cuda.current_stream()
        rows = tensors[0].shape[0]
        self._check(chunk, row0, rows)
        assert len(tensors) == len(self.widths)
        for slot, t, w in zip(self.slots, tensors, self.widths):
            assert t.view(torch.uint8).shape == (rows, w), (t.shape, w)
            slot[self.rank, row0 : row0 + rows].copy_(t.view(torch.uint8))
        sig, armed = self.sig, self.sig.armed
        start = sig.starts[chunk]
        hsa.store(start, 1)
        armed.append(start)
        own, at_word = self.agents[self.rank], 8 * (chunk * self.world + self.rank)
        own_base, start_dep = self.base[self.rank], sig.start_deps[chunk]
        n_tensors = len(tensors)
        spans = [
            (o + (self.rank * self.max_rows + row0) * w, rows * w)
            for o, w in zip(self.offsets, self.widths)
        ]
        for j, p in enumerate(self.peers):
            k = chunk * len(self.peers) + j
            data, word = sig.data[k], sig.words[k]
            hsa.store(data, n_tensors)
            hsa.store(word, 1)
            armed += (data, word)
            peer_base, peer, engine = self.base[p], self.agents[p], self.engines[p]
            for at, size in spans:
                hsa.copy(
                    peer_base + at, peer, own_base + at, own, size, start_dep, data,
                    engine,
                )  # fmt: skip
            hsa.copy(
                peer_base + self.words_at + at_word, peer, self.source, own, 8,
                sig.data_deps[k], word, engine,
            )  # fmt: skip
        SdmaCopyEngines.write_flag(stream, self.source, self.epoch)
        SdmaCopyEngines.write_flag(stream, sig.start_ptrs[chunk], 0)

    def wait(self, chunk: int) -> None:
        """Hold the current stream until every rank's rows of chunk `chunk`
        are in `slots` (`[world, max_rows, width]` per width), for a consumer
        that reads them there in place of `gather`, past the caches."""
        _arrival_wait_kernel[(1,)](
            self.words, self.epoch, chunk * self.world, self.rank, WORLD=self.world
        )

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
        self._check(chunk, row0, rows)
        if out is None:
            out = [
                s.new_empty(rows, self.world * w)
                for s, w in zip(self.slots, self.widths)
            ]
        assert len(out) == len(self.widths)
        for slot, w, dst in zip(self.slots, self.widths, out):
            assert dst.dtype == torch.uint8 and dst.shape == (rows, self.world * w)
            # as 8-byte words, so the cache-bypassing loads compile to wide loads
            dst, w = dst.view(torch.int64), w // 8
            block_r = max(1, 1024 // triton.next_power_of_2(w))
            _gather_chunk_kernel[(triton.cdiv(rows, block_r),)](
                slot.view(torch.int64), self.words, dst, dst.stride(0), row0, rows,
                self.max_rows, w, self.epoch, chunk * self.world, self.rank,
                WORLD=self.world, BLOCK_R=block_r, BLOCK_W=triton.next_power_of_2(w),
                num_warps=4,
            )  # fmt: skip
        return list(out)

    def _check(self, chunk: int, row0: int, rows: int) -> None:
        ok = 0 <= chunk < self.max_chunks and 0 <= row0 <= row0 + rows <= self.max_rows
        assert ok, (chunk, row0, rows, self.max_rows)

    def close(self) -> None:
        for close in reversed(self._close):
            close()
        self._close.clear()
