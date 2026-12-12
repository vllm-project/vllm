# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PP transport over MoRI-IO on ROCm (`VLLM_PP_TRANSPORT=mori_io`).

Each non-first rank registers `NUM_SLOTS` receive slots with a MoRI
`IOEngine`, each sized for its persistent intermediate tensors (aux hidden
states included); each non-last rank registers as many send slots of the next
stage's slot size. Per step N, in slot `N % num_slots`:

- sender: pack the outputs into the send slot on the current stream. A
  background thread waits for the pack and for a free receive slot (a credit),
  writes the packed bytes into the next stage's slot with one MoRI-IO write,
  then sends `(N, slot, rows)` over ZMQ: the XGMI backend has no
  receiver-side completion, so that message signals it.
- receiver: wait for the message, copy the slot into the persistent tensors on
  the current stream, and return the slot (credit) once that copy is done.

Each rank connects to its previous and next stage only. A chain on one node
uses MoRI's XGMI backend, one that spans nodes its RDMA backend.
"""

import json
import math
import queue
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

import torch

from vllm.distributed.pp_transport import (
    AsyncIntermediateTensors,
    IntermediateTensorSpec,
    PPTransport,
    check_intermediate_tensors,
)
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors

if TYPE_CHECKING:
    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)

# Receive slots per boundary (and as many send slots): a stage may run two steps
# ahead of the next one.
NUM_SLOTS = 3
_ALIGN = 256
# How long a stage waits for its neighbor before reporting it hung.
_TIMEOUT_S = 600


def row_bytes(specs: Mapping[str, IntermediateTensorSpec]) -> dict[str, int]:
    return {k: s.dtype.itemsize * math.prod(s.row_shape) for k, s in specs.items()}


def pack_offsets(
    sizes: dict[str, int], rows: dict[str, int]
) -> tuple[dict[str, int], int]:
    """Each key's byte offset in a slot holding `rows[key]` rows of
    `sizes[key]` bytes, and the bytes the step uses."""
    offsets, end = {}, 0
    for key, n in rows.items():
        offsets[key] = end
        end += -(-n * sizes[key] // _ALIGN) * _ALIGN
    return offsets, end


def check_available() -> None:
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import has_mori

    if not current_platform.is_rocm():
        raise RuntimeError("VLLM_PP_TRANSPORT=mori_io needs ROCm")
    if not has_mori():
        raise RuntimeError(
            "VLLM_PP_TRANSPORT=mori_io needs MoRI (https://github.com/ROCm/mori)"
        )


class _DeviceJobThread:
    """A daemon thread on one GPU running jobs in submission order, so that
    waiting on events and peers never blocks the model's thread. Each ZMQ socket
    is used by one thread only."""

    def __init__(self, name: str, device: int) -> None:
        self.jobs: queue.SimpleQueue = queue.SimpleQueue()
        self.device = device
        threading.Thread(target=self._run, name=name, daemon=True).start()

    def submit(self, fn: Callable[..., None], *args: Any) -> Future:
        future: Future = Future()
        self.jobs.put((future, fn, args))
        return future

    def _run(self) -> None:
        torch.accelerator.set_device_index(self.device)
        while True:
            future, fn, args = self.jobs.get()
            try:
                future.set_result(fn(*args))
            except BaseException as e:
                future.set_exception(e)


def _setup_on_all_ranks(
    pp_group: "GroupCoordinator", fn: Callable[[], Any]
) -> list[Any]:
    """Run one setup step `fn` on every rank and return the PP group's results.
    If it raised on any rank of any chain (over TP and PCP), every rank raises,
    as with `copy_engine`."""
    from vllm.distributed.parallel_state import get_pcp_group, get_tp_group

    out = error = None
    try:
        out = fn()
    except Exception as e:
        error = repr(e)
    gathered: list[Any] = [None] * pp_group.world_size
    torch.distributed.all_gather_object(
        gathered, (out, error), group=pp_group.cpu_group
    )
    errors = [e for _, e in gathered if e]
    for group in (get_tp_group(), get_pcp_group()):
        if group.world_size > 1:
            group_errors: list[Any] = [None] * group.world_size
            torch.distributed.all_gather_object(
                group_errors, errors[0] if errors else None, group=group.cpu_group
            )
            errors = errors or [e for e in group_errors if e]
    if errors:
        raise RuntimeError(f"MoRI-IO PP transport setup failed: {errors[0]}")
    return [o for o, _ in gathered]


class MoriIOTransport(PPTransport):
    # Set in the setup steps: the receiving side on non-first ranks, the sending
    # side on non-last ones.
    engine: Any
    session: Any
    persistent: dict[str, torch.Tensor]
    recv_buf: torch.Tensor
    recv_slot_bytes: int
    recv_row_bytes: dict[str, int]
    meta_pull: Any
    ack_push: Any
    send_buf: torch.Tensor
    send_slot_bytes: int
    send_specs: dict[str, IntermediateTensorSpec]
    send_row_bytes: dict[str, int]
    meta_push: Any
    ack_pull: Any

    def __init__(
        self,
        pp_group: "GroupCoordinator",
        persistent: IntermediateTensors | None,
        recv_specs: dict[str, IntermediateTensorSpec],
    ) -> None:
        """Collective over PP, TP and PCP. Raises on every rank alike if some
        rank cannot set up."""
        _setup_on_all_ranks(pp_group, check_available)
        import mori.io as mori
        import zmq

        from vllm.distributed.parallel_state import in_the_same_node_as
        from vllm.utils.network_utils import (
            get_ip,
            get_open_port,
            make_zmq_path,
            make_zmq_socket,
        )

        rank = pp_group.rank_in_group
        first, last = pp_group.is_first_rank, pp_group.is_last_rank
        one_node = all(in_the_same_node_as(pp_group.cpu_group, source_rank=0))
        self.num_slots = NUM_SLOTS
        device = torch.accelerator.current_device_index()
        ctx = zmq.Context.instance()
        ip = get_ip()

        def listen() -> tuple[Any, str]:
            path = make_zmq_path("tcp", ip, get_open_port())
            return make_zmq_socket(ctx, path, zmq.PULL, bind=True), path

        def register() -> dict[str, Any]:
            key = f"vllm-pp{rank}-{uuid.uuid4().hex[:8]}"
            self.engine = mori.IOEngine(key, mori.IOEngineConfig(ip, get_open_port()))
            if one_node:
                self.engine.create_backend(
                    mori.BackendType.XGMI, mori.XgmiBackendConfig()
                )
            else:
                # Completion is signaled over ZMQ.
                config = mori.RdmaBackendConfig(enable_notification=False)
                self.engine.create_backend(mori.BackendType.RDMA, config)
            info: dict[str, Any] = {"engine": self.engine.get_engine_desc().pack()}
            if not first:
                assert persistent is not None
                self.persistent = persistent.tensors
                self.recv_row_bytes = row_bytes(recv_specs)
                # The step that fills every persistent intermediate tensor.
                max_rows = {k: t.shape[0] for k, t in persistent.items()}
                self.recv_slot_bytes = pack_offsets(self.recv_row_bytes, max_rows)[1]
                self.recv_buf = torch.empty(
                    self.num_slots * self.recv_slot_bytes,
                    dtype=torch.uint8,
                    device=device,
                )
                recv_md = self.engine.register_torch_tensor(self.recv_buf)
                self.meta_pull, info["meta"] = listen()
                info["recv_md"] = recv_md.pack()
                info["slot_bytes"] = self.recv_slot_bytes
                info["specs"] = recv_specs
            if not last:
                self.ack_pull, info["ack"] = listen()
            return info

        infos = _setup_on_all_ranks(pp_group, register)

        def connect() -> None:
            for peer in {rank - 1, rank + 1} & set(range(len(infos))):
                desc = mori.EngineDesc.unpack(infos[peer]["engine"])
                self.engine.register_remote_engine(desc)
            if not first:
                self.ack_push = make_zmq_socket(
                    ctx, infos[rank - 1]["ack"], zmq.PUSH, bind=False
                )
            if not last:
                next_info = infos[rank + 1]
                self.send_slot_bytes = next_info["slot_bytes"]
                self.send_specs = next_info["specs"]
                self.send_row_bytes = row_bytes(self.send_specs)
                self.send_buf = torch.empty(
                    self.num_slots * self.send_slot_bytes,
                    dtype=torch.uint8,
                    device=device,
                )
                send_md = self.engine.register_torch_tensor(self.send_buf)
                remote_md = mori.MemoryDesc.unpack(next_info["recv_md"])
                self.session = self.engine.create_session(send_md, remote_md)
                if self.session is None:
                    raise RuntimeError(f"no MoRI-IO session to PP rank {rank + 1}")
                self.meta_push = make_zmq_socket(
                    ctx, next_info["meta"], zmq.PUSH, bind=False
                )

        _setup_on_all_ranks(pp_group, connect)

        self.num_sent = self.num_received = 0
        if not first:
            self.ack_thread = _DeviceJobThread("mori-pp-ack", device)
            self.acks: list[Future] = []
        if not last:
            self.send_thread = _DeviceJobThread("mori-pp-send", device)
            self.writes: list[Future | None] = [None] * self.num_slots
            # Free receive slots on the next stage.
            self.credits = self.num_slots
        logger.info(
            "MoRI-IO PP transport on PP rank %d: %s backend, %d slots, "
            "receive slot %.1f MiB, send slot %.1f MiB",
            rank,
            "XGMI" if one_node else "RDMA",
            self.num_slots,
            getattr(self, "recv_slot_bytes", 0) / 2**20,
            getattr(self, "send_slot_bytes", 0) / 2**20,
        )

    def send(self, tensors: dict, pp_group: "GroupCoordinator") -> None:
        check_intermediate_tensors(tensors, self.send_specs)
        rows = {k: t.shape[0] for k, t in tensors.items()}
        offsets, size = pack_offsets(self.send_row_bytes, rows)
        if size > self.send_slot_bytes:
            raise RuntimeError(
                f"A {size / 2**20:.1f} MiB PP step exceeds the "
                f"{self.send_slot_bytes / 2**20:.1f} MiB MoRI-IO slot sized for "
                "the next stage's persistent intermediate tensors."
            )
        slot = self.num_sent % self.num_slots
        if (previous := self.writes[slot]) is not None:
            previous.result()
        base = slot * self.send_slot_bytes
        for key, t in tensors.items():
            if nbytes := t.numel() * t.element_size():
                start = base + offsets[key]
                dst = self.send_buf[start : start + nbytes].view(t.dtype).view(t.shape)
                dst.copy_(t)
        packed = torch.cuda.Event()
        packed.record()
        meta = json.dumps([self.num_sent, slot, rows]).encode()
        self.writes[slot] = self.send_thread.submit(
            self._write, packed, base, size, meta
        )
        self.num_sent += 1

    def _write(
        self, packed: torch.cuda.Event, base: int, size: int, meta: bytes
    ) -> None:
        packed.synchronize()
        if self.credits:
            self.credits -= 1
        elif self.ack_pull.poll(_TIMEOUT_S * 1000):
            self.ack_pull.recv()
        else:
            raise TimeoutError(f"The next PP stage freed no slot in {_TIMEOUT_S} s")
        if size:
            uid = self.session.allocate_transfer_uid()
            status = self.session.write(base, base, size, uid)
            deadline = time.monotonic() + _TIMEOUT_S
            while not (status.Succeeded() or status.Failed()):
                if time.monotonic() > deadline:
                    raise TimeoutError("MoRI-IO PP write did not complete")
                time.sleep(0)
            if status.Failed():
                raise RuntimeError(f"MoRI-IO PP write failed: {status.Message()}")
        self.meta_push.send(meta)

    def recv(self, pp_group: "GroupCoordinator") -> IntermediateTensors:
        """This step's tensors, as views of the persistent tensors, copied in
        from the slot when `.tensors` is first read."""
        while self.acks and self.acks[0].done():
            self.acks.pop(0).result()
        if not self.meta_pull.poll(_TIMEOUT_S * 1000):
            raise TimeoutError(
                f"No PP tensors from the previous stage in {_TIMEOUT_S} s"
            )
        seq, slot, rows = json.loads(self.meta_pull.recv())
        if seq != self.num_received:
            raise RuntimeError(f"Got PP step {seq}, expected {self.num_received}")
        self.num_received += 1
        for key, n in rows.items():
            if not 0 <= n <= self.persistent[key].shape[0]:
                raise RuntimeError(f"PP tensor {key} has invalid row count {n}")
        offsets, _ = pack_offsets(self.recv_row_bytes, rows)
        base = slot * self.recv_slot_bytes
        out = {k: self.persistent[k][:n] for k, n in rows.items()}

        def copy_in() -> None:
            for key, dst in out.items():
                start = base + offsets[key]
                src = self.recv_buf[start : start + dst.numel() * dst.element_size()]
                dst.copy_(src.view(dst.dtype).view(dst.shape))
            copied = torch.cuda.Event()
            copied.record()
            self.acks.append(self.ack_thread.submit(self._ack, copied))

        return AsyncIntermediateTensors(out, comm_postprocess=[copy_in])

    def _ack(self, copied: torch.cuda.Event) -> None:
        copied.synchronize()
        self.ack_push.send(b"")
