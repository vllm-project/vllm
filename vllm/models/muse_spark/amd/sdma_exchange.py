# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy-engine (SDMA) pushes between the GPUs of the TP group, for the Ulysses
prefill exchanges (`ulysses_ce`).

Each rank owns an IPC-shared receive buffer per exchange, followed by int32 flag
slots. A push copies a block of this rank's send buffer into a peer's receive
buffer, then the exchange's epoch number into the peer's flag slot for (chunk,
source rank), on the SDMA engine dedicated to that peer. The receiving kernel
polls the flag (`fp8_a2a.EpochWait`), so no stream waits for a transfer.

The copies go through ROCr's `hsa_amd_memory_async_copy_on_engine` on explicit
even engines, as in `pp_transport.rocm_sdma` (whose header explains why HIP's own
peer copies are not used). They are queued behind a start signal that the current
stream opens (`gate`) once the block is written, so the transfers put no packet on
a compute queue. A peer copy's engine is not shared with any other peer.
"""

import itertools
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm import envs
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.distributed.pp_transport.copy_engine import (
    CopyEngineUnavailable,
    device_bytes,
)
from vllm.distributed.pp_transport.rocm_sdma import (
    SdmaCopyEngines,
    Signal,
    agent_at,
    get_hsa,
)

# Even xGMI engines from 2 (host copies use 0 and 1; odd ones hang on MI355X).
_ENGINES = tuple(range(2, 16, 2))
_FLAG_BYTES = 256
_MAX_CHUNKS = 2
# Exchanges of one kind whose signals may be in flight; a slot is reused this many
# exchanges later, after its copies are done.
_RING = 128
_EPOCHS = 1 << 16


def _step(cpu_group: Any, world: int, fn: Callable[[], Any]) -> list[Any]:
    """Every rank's result of `fn`; raises `CopyEngineUnavailable` on every rank
    alike if `fn` raised on any, so no rank waits in a later collective."""
    out = error = None
    try:
        out = fn()
    except Exception as e:
        error = repr(e)
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, (out, error), group=cpu_group)
    if errors := [e for _, e in gathered if e]:
        raise CopyEngineUnavailable(f"Ulysses copy engines are not usable: {errors[0]}")
    return [o for o, _ in gathered]


class SdmaLinks:
    """This rank's HSA agents and, per peer of the group, its copy engine."""

    def __init__(self, group: GroupCoordinator) -> None:
        self.rank, self.world = group.rank_in_group, group.world_size
        self.cpu_group = group.cpu_group
        self.peers = [(self.rank + i) % self.world for i in range(1, self.world)]
        self.engines: dict[int, int] = {}
        self.agents: list[Any] = []

        def pci() -> tuple[int, int, int]:
            props = torch.cuda.get_device_properties(
                torch.accelerator.current_device_index()
            )
            return props.pci_domain_id, props.pci_bus_id, props.pci_device_id

        pcis = self.step(pci)

        def pick() -> None:
            if envs.VLLM_ROCM_MUSE_ULYSSES_FORCE_RCCL:
                raise RuntimeError("copy engines unavailable (test hook)")
            self.agents[:] = [agent_at(p) for p in pcis]
            hsa, own = get_hsa(), self.agents[self.rank]
            for p in self.peers:
                free = hsa.free_engines(self.agents[p], own)
                used = self.engines.values()
                picked = [e for e in _ENGINES if free >> e & 1 and 1 << e not in used]
                if not picked:
                    raise RuntimeError(
                        f"no free SDMA engine for copies from rank {self.rank} to "
                        f"rank {p} (free mask {free:#x})"
                    )
                self.engines[p] = 1 << picked[0]

        self.step(pick)

    def step(self, fn: Callable[[], Any]) -> list[Any]:
        return _step(self.cpu_group, self.world, fn)


class _Slot:
    """The signals of one exchange in the ring."""

    def __init__(self, peers: Sequence[int]):
        hsa = get_hsa()
        self.starts = [hsa.signal() for _ in range(_MAX_CHUNKS)]
        self.start_words = [hsa.value_pointer(s) for s in self.starts]
        keys = list(itertools.product(peers, range(_MAX_CHUNKS)))
        self.data = {k: hsa.signal() for k in keys}
        self.flags = {k: hsa.signal() for k in keys}
        self.gates = 0
        self.pending: list[Signal] = []


class SdmaExchange:
    """Pushes into the other ranks' receive buffers of one exchange kind, each
    followed by its epoch flag. Use per exchange: `begin`, `gate` once each block
    to push is written, `push` per block; the receivers wait for `flags`."""

    def __init__(self, links: SdmaLinks, capacity: int) -> None:
        self.links, self.capacity = links, capacity
        self.rank, self.world, self.peers = links.rank, links.world, links.peers
        assert _MAX_CHUNKS * self.world * 4 <= _FLAG_BYTES
        base: list[int] = []
        self.peer_base: dict[int, int] = {}
        self.ring: list[_Slot] = []
        self.epoch_values: torch.Tensor

        def share() -> Any:
            ptr, handle = ops.allocate_shared_buffer_and_handle(capacity + _FLAG_BYTES)
            base.append(ptr)
            return handle

        handles = links.step(share)

        def connect() -> None:
            self.peer_base.update(
                (p, ops.open_mem_handle(handles[p])) for p in self.peers
            )
            self.ring[:] = [_Slot(self.peers) for _ in range(_RING)]
            # The sources of the flag copies: epoch_values[e] == e.
            self.epoch_values = torch.arange(_EPOCHS, dtype=torch.int32, device="cuda")

        links.step(connect)
        self.buffer = device_bytes(base[0], capacity)
        self.flags = device_bytes(base[0] + capacity, _FLAG_BYTES).view(torch.int32)
        self.calls = 0
        self.epoch = 0
        self.slot = self.ring[0]

    def begin(self) -> None:
        """Start an exchange. Epochs cycle through `1 .. _EPOCHS - 1`: a peer
        cannot be a full cycle ahead, since every rank consumes each exchange
        before its next collective."""
        hsa = get_hsa()
        self.slot = slot = self.ring[self.calls % _RING]
        self.calls += 1
        # A signal must not be re-armed while a queued copy still depends on it.
        for signal in slot.pending:
            hsa.wait_zero(signal)
        slot.pending, slot.gates = [], 0
        self.epoch = self.epoch % (_EPOCHS - 1) + 1

    def gate(self) -> Signal:
        """A start signal that the current stream opens when it reaches its work
        queued so far."""
        slot, hsa = self.slot, get_hsa()
        i = slot.gates
        slot.gates += 1
        signal = slot.starts[i]
        hsa.store(signal, 1)
        slot.pending.append(signal)
        stream = torch.cuda.current_stream()
        SdmaCopyEngines.write_flag(stream, slot.start_words[i], 0)
        return signal

    def push(
        self,
        peer: int,
        block: torch.Tensor,
        offset: int,
        gate: Signal,
        chunk: int = 0,
    ) -> None:
        """Copy the contiguous `block` into `peer`'s receive buffer at byte
        `offset` once `gate` opens, then set the peer's flag of (`chunk`, this
        rank) to this exchange's epoch."""
        nbytes = block.numel() * block.element_size()
        assert block.is_contiguous() and nbytes > 0 and chunk < _MAX_CHUNKS
        if offset + nbytes > self.capacity:
            raise ValueError(f"SDMA push of {nbytes} bytes at {offset} does not fit")
        hsa, links, slot = get_hsa(), self.links, self.slot
        src_agent, dst_agent = links.agents[self.rank], links.agents[peer]
        engine = links.engines[peer]
        data, flag = slot.data[(peer, chunk)], slot.flags[(peer, chunk)]
        hsa.store(data, 1)
        hsa.copy(
            self.peer_base[peer] + offset,
            dst_agent,
            block.data_ptr(),
            src_agent,
            nbytes,
            [gate],
            data,
            engine,
        )
        hsa.store(flag, 1)
        hsa.copy(
            self.peer_base[peer] + self.capacity + 4 * (chunk * self.world + self.rank),
            dst_agent,
            self.epoch_values.data_ptr() + 4 * self.epoch,
            src_agent,
            4,
            [data],
            flag,
            engine,
        )
        slot.pending.append(flag)
