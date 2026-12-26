# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""An inline W=1 gather for one DCP group spanning two GB300 trays.

Registration is collective. Never reselect a transport locally on a request:
that could strand another rank in a peer wait. No process-global GPU storage.
"""

from __future__ import annotations

import hashlib
import math
import socket
import threading
from dataclasses import replace
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

from . import dcp_pair_exchange as pair

logger = init_logger(__name__)

_SIZE = 8
_K = 4
_STRIDES = {1280: 21_897_216, 1408: 23_924_736}
_FLAGS = 2 * 3 * _SIZE * 8


def _payload(table):
    return 2 * _K * table.block_size * 24 * (576 + 128 + 4)


def _agree(group, value):
    values = [None] * _SIZE
    dist.all_gather_object(values, value, group=group)
    return values


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _gather_table(table):
    """Keep NIXL region order intact and use index-first scratch segments."""
    arrays = table.arrays
    # PP4 can advertise MLA before the indexer in each layer. Only rotate
    # complete triples. _layout still checks every physical offset and width.
    if len(arrays) == 72 and all(
        arrays[i].kind == pair.PairArrayKind.ROW for i in range(0, 72, 3)
    ):
        return replace(
            table,
            arrays=tuple(
                arrays[i + j] for i in range(0, 72, 3) for j in (1, 2, 0)
            ),
        )
    return table


def _layout(table):
    """Match all physical arrays, not only the sum of their row widths."""
    _require(
        table.block_size in _STRIDES
        and table.block_stride == _STRIDES[table.block_size]
        and table.base_addr > 0
        and table.base_addr % 16 == 0,
        "block geometry",
    )
    arrays = [
        (
            a.kind.value,
            a.page_offset,
            a.page_len,
            a.width,
            a.rows_per_subpage,
            a.subpage_stride,
            a.offset,
        )
        for a in table.arrays
    ]
    # The released model creates the indexer before MLA. BLHNC packs
    # layers by spec, but NIXL walks regions in numeric layer/name order.
    rows = table.block_size
    index_bytes, latent_bytes = rows * 132, rows * 576
    expected = []
    for j in range(24):
        index = j * index_bytes
        latent = 24 * index_bytes + j * latent_bytes
        expected.extend(
            [
                ("index_value", index, index_bytes, 128, 64, 8448, 0),
                ("index_scale", index, index_bytes, 4, 64, 8448, 8192),
                ("row", latent, latent_bytes, 576, rows, latent_bytes, 0),
            ]
        )
    _require(arrays == expected, "row layout or transfer order")
    names = [a.layer_name for a in table.arrays]
    return hashlib.sha256(repr((names, arrays)).encode()).digest()


def _eligible(x, rank):
    from vllm.utils.vmm_driver import imex_channel_available

    d = x.first.device
    _require(x.dcp_rank == rank and x.dcp_size == _SIZE, "DCP rank")
    _require(
        set(x.stages) == {4, 2, 1}
        and all(
            s.device == d
            and s.table is x.table
            and s.chunk_units == _K
            and s.layout.group_size == _SIZE
            and s.layout.dcp_rank == rank
            and s.layout.stride == k
            for k, s in x.stages.items()
        ),
        "stage geometry",
    )
    sig = _layout(_gather_table(x.table))
    _require(
        d.type == "cuda"
        and d.index in (None, torch.accelerator.current_device_index()),
        "current device",
    )
    _require(not torch.cuda.is_current_stream_capturing(), "capturing")
    props = torch.cuda.get_device_properties(d)
    _require(
        "GB300" in props.name
        and props.multi_processor_count == 152
        and torch.cuda.get_device_capability(d) == (10, 3),
        "GPU",
    )
    _require(imex_channel_available(), "no IMEX")
    _require(
        torch.accelerator.get_memory_info(d)[0] > _payload(x.table) + 4096 + (1 << 30),
        "free memory",
    )
    identity = str(props.uuid)
    _require(identity not in ("", "None"), "missing UUID")
    return socket.gethostname(), hashlib.sha256(identity.encode()).digest(), sig


def _topology(rows):
    hosts, devices, signatures = zip(*rows)
    return (
        len(set(hosts)) == 2
        and len(set(hosts[:4])) == len(set(hosts[4:])) == 1
        and len(set(devices)) == _SIZE
        and len(set(signatures)) == 1
    )


class Binding:
    """Keep the local VMM owner and all seven imports until collective drain."""

    def __init__(self, group, device, rank):
        self.group, self.rank = group, rank
        self.device = torch.device("cuda", torch.accelerator.current_device_index())
        self.stream = None
        self.gather = self.flags_here = self.owner = None
        self.imports = []
        self.receipt: dict[str, Any] = {}
        self.closed = False
        self._lock = threading.Lock()

    def exchange(self, units):
        with self._lock:
            if self.closed or self.gather is None:
                raise RuntimeError("DCP gather is not live")
            if torch.accelerator.current_device_index() != self.device.index:
                raise RuntimeError("DCP gather device changed")
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("DCP exchange must be eager")
            current = torch.cuda.current_stream(self.device)
            if self.stream is None:
                self.stream = current
            elif current != self.stream:
                # Reuse of the same send slots/sequence across caller streams.
                current.wait_stream(self.stream)
                self.stream = current
            self.gather.exchange(units)

    def close(self):
        # Only on a graceful, collective shutdown, never from __del__. An
        # interrupted barrier is fatal. Keep ownership until process teardown.
        with self._lock:
            if self.closed:
                return
            self.closed = True
            with torch.accelerator.device_index(self.device.index):
                torch.accelerator.synchronize(self.device)
                self._barrier()
                self.gather = self.flags_here = None
                for release in reversed(self.imports):
                    release()
                self.imports.clear()
                self._barrier()
                if self.owner is not None:
                    self.owner()
                    self.owner = None

    def _barrier(self):
        dist.monitored_barrier(group=self.group, timeout=timedelta(seconds=90))


def _vote(group, label, operation):
    """Collect one independent setup result, before any peer may wait."""
    local: tuple[str | None, Any]
    try:
        value = operation()
        local = (None, value)
    except Exception as exc:
        logger.info(
            "DCP FABRIC %s rejected locally (%s): %s", label, type(exc).__name__, exc
        )
        local = (type(exc).__name__, None)
    results = _agree(group, local)
    failed = [i for i, (error, _) in enumerate(results) if error is not None]
    if failed:
        logger.info("DCP FABRIC %s veto on ranks %s, retaining NCCL", label, failed)
        return None
    return [value for _, value in results]


def try_install(x, group, transport, automatic):
    """Return a verified binding or None for an agreed startup fallback."""
    if dist.get_world_size(group) != _SIZE:
        raise RuntimeError("Inconsistent DCP CPU group")
    mode = (transport, automatic, x.fabric is not None, x.gather is not None)
    if any(m != mode for m in _agree(group, mode)) or any(mode[2:]):
        raise RuntimeError("Inconsistent or repeated DCP exchange registration")
    if not automatic:
        return None
    _require(transport == "nccl", "invalid implicit transport")
    rank = dist.get_rank(group)
    rows = _vote(group, "eligibility", lambda: _eligible(x, rank))
    if rows is None or not _topology(rows):
        logger.info("DCP FABRIC ineligible for this group, retaining NCCL")
        return None

    data_bytes = _payload(x.table)
    allocation_bytes = data_bytes + 4096
    state = Binding(group, x.first.device, rank)
    device = state.device
    ptrs = [0] * _SIZE

    def allocate():
        from vllm.distributed.pp_transport import copy_engine

        ptrs[rank], handle, state.owner = copy_engine._fabric_share(allocation_bytes)
        _require(
            ptrs[rank] and len(handle[0]) and handle[1] >= allocation_bytes,
            "allocation",
        )
        return handle

    handles = _vote(group, "allocation", allocate)
    if handles is None:
        state.close()
        return None

    def open_peers():
        from vllm.distributed.pp_transport import copy_engine

        for peer, handle in enumerate(handles):
            if peer != rank:
                ptrs[peer], release = copy_engine._fabric_open(handle, allocation_bytes)
                state.imports.append(release)
        _require(all(ptrs) and len(set(ptrs)) == _SIZE, "distinct mappings")

    if _vote(group, "import", open_peers) is None:
        state.close()
        return None

    flags = [p + data_bytes for p in ptrs]
    can = [f + _FLAGS for f in flags]
    others = [i for i in range(_SIZE) if i != rank]

    def alias(ptr, length):
        tensor = torch.as_tensor(pair._I64Buffer(ptr, length), device=device)
        _require(tensor.data_ptr() == ptr, "unexpected VMM copy")
        return tensor

    seen: torch.Tensor
    signal: torch.Tensor
    wait: torch.Tensor

    def prepare():
        nonlocal seen, signal, wait
        state.flags_here = alias(flags[rank], _FLAGS // 8)
        _require(not state.flags_here.any().item(), "dirty flags")
        seen = alias(can[rank], 2 * _SIZE)
        seen[:_SIZE].fill_(64)
        seen[_SIZE:].zero_()
        signal = torch.tensor(
            [can[i] + (_SIZE + rank) * 8 for i in others],
            device=device,
            dtype=torch.int64,
        )
        wait = torch.tensor(
            [can[rank] + i * 8 for i in others], device=device, dtype=torch.int64
        )
        torch.accelerator.synchronize(device)

    if _vote(group, "canary preparation", prepare) is None:
        state.close()
        return None

    # Writes use system-scope atomics on real peer addresses. The waits are
    # private and already satisfied. There is no remote spin on an untested link.
    def signal_peers():
        pair._gather_sync_kernel[(1,)](
            signal,
            wait,
            0,
            signal,
            wait,
            rank + 1,
            NPEERS=_SIZE - 1,
            DO_CONSUMED=False,
            DO_PACKED=True,
            num_warps=1,
        )
        torch.accelerator.synchronize(device)

    if _vote(group, "canary launch", signal_peers) is None:
        state.close()
        return None

    def prepare_gather():
        assert state.flags_here is not None
        observed = seen[_SIZE:].tolist()
        _require(
            observed == [0 if i == rank else i + 1 for i in range(_SIZE)],
            "peer visibility",
        )
        _require(not state.flags_here.any().item(), "overlapping flags")
        state.gather = pair.SmPeerGather(
            _gather_table(x.table),
            rank,
            _SIZE,
            ptrs,
            flags,
            device,
            chunk_units=_K,
            num_buffers=2,
        )
        buf = state.gather._send
        _require(
            buf.data_ptr() == ptrs[rank] and buf.numel() * 4 == data_bytes,
            "send mapping",
        )
        torch.accelerator.synchronize(device)
        return observed

    observed = _vote(group, "canary read and prepare", prepare_gather)
    if observed is None:
        state.close()
        return None

    # From here on errors are fatal. No rank may fall back after entering
    # peer waits. The scratch round trip covers both buffers and every stage.
    assert state.gather is not None
    ms = state.gather.check_round_trip()
    torch.accelerator.synchronize(device)
    ok = ms > 0 and math.isfinite(ms)
    if not all(_agree(group, ok)):
        raise RuntimeError("DCP FABRIC scratch round trip failed")
    state.receipt = dict(
        data_bytes=data_bytes,
        flags_bytes=_FLAGS,
        allocated=int(handles[rank][1]),
        owner_flags=observed[rank],
        num_buffers=2,
        mapped=len(state.imports),
        round_trip_ms=ms,
    )
    logger.info(
        "DCP FABRIC gather ready for W=1 on DCP rank %d: %s", rank, state.receipt
    )
    return state
