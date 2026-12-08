# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded NIXL weight transfer engine (trainer side).

The NIXL transport of `sharded_trainer`: every trainer rank runs its server
in its own process, as threads that serve the workers' pulls over NIXL.
"""

import contextlib
import json
import queue
import threading
import uuid
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.distributed.weight_transfer.base import TrainerInitInfo
from vllm.distributed.weight_transfer.sharded_nixl_engine import (
    ShardedNIXLWeightTransferInitInfo,
    ShardedNIXLWeightTransferUpdateInfo,
    _NIXLAgent,
    blob_to_text,
    text_to_blob,
    wire_buckets,
)
from vllm.distributed.weight_transfer.sharded_trainer import (
    ShardedTrainerInitInfo,
    ShardedTrainerWeightTransferEngine,
    _TrainerServer,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class ShardedNIXLTrainerInitInfo(ShardedTrainerInitInfo, TrainerInitInfo):
    """Trainer init info for the sharded-NIXL backend; the same on every rank
    except `rank` (rank 0 is the sender)."""

    backend: ClassVar[str] = "sharded_nixl"


class _NIXLTrainerServer(_TrainerServer):
    """One trainer rank's server on NIXL, in the rank's process, with its own
    NIXL agent, which its arena is registered with."""

    backend_label = "Sharded NIXL"
    backend_tag = "nixl"

    def __init__(self, *, name: str, pull_threads: int, **settings: Any) -> None:
        super().__init__(**settings)
        self._name = name
        self._agent: _NIXLAgent | None = None
        self._pinned: Any = None
        self._others: list[str] = []  # the other ranks' trainer servers
        # A pull waits for its unit and arena room, so each runs on a thread
        # of its own; daemons, so a trainer exiting without shutdown() is not held.
        self._issues: queue.SimpleQueue = queue.SimpleQueue()
        self._pull_threads = pull_threads
        for _ in range(pull_threads):
            threading.Thread(target=self._pull_loop, name="pull", daemon=True).start()

    def warmup_nixl(self) -> bytes:
        """Create the NIXL agent and register the arena with it, while the
        rank's GPU is idle; return the blob a worker reaches this server by."""
        device = torch.device("cuda", self._device_index)
        return self._serve(
            torch.empty(self._arena_bytes, dtype=torch.uint8, device=device)
        )

    def _serve(self, arena: torch.Tensor) -> bytes:
        self._arena = arena
        self._agent = _NIXLAgent(self._name, self._on_message)
        self._pinned = self._agent.pin(arena)  # before the blob names it
        return self._agent.blob

    def _on_message(
        self, sender: str, kind: str, fields: list[int], body: bytes
    ) -> None:
        if kind == "issue":
            self._issues.put((sender, *fields))
        elif kind == "release":
            self.release(fields[0], fields[1])
        elif kind == "abort":
            self.set_gather_error(body.decode(), fields[0])
        elif kind == "register":
            self._take_registration(fields[0], json.loads(body))
        else:
            raise ValueError(f"Sharded NIXL: unknown message {kind!r} from {sender}")

    def meet_servers(self, blobs: list[str]) -> None:
        """Load the other ranks' trainer servers, to tell them of a failed
        sync."""
        assert self._agent is not None
        self._others = [self._agent.add_peer(text_to_blob(text)) for text in blobs]

    def fail_sync(self, message: str, sync_idx: int) -> None:
        """Fail sync `sync_idx` here, and tell every other trainer server."""
        self.set_gather_error(message, sync_idx)
        for peer in self._others:
            try:
                assert self._agent is not None
                self._agent.send(peer, "abort", sync_idx, body=message.encode())
            except Exception:
                logger.exception(
                    "Sharded NIXL: %s was not told that sync %d failed", peer, sync_idx
                )

    def _take_registration(self, consumer_id: int, request: dict) -> None:
        """Load the worker from the blob its registration carries, record its
        buckets, and answer it: registered, or why it is refused."""
        assert self._agent is not None
        peer = self._agent.add_peer(text_to_blob(request["blob"]))
        try:
            self.register_consumer(consumer_id, wire_buckets(request.get("buckets")))
        except ValueError as e:
            self._agent.send(peer, "refused", consumer_id, body=str(e).encode())
            return
        self._agent.send(peer, "registered", consumer_id)

    def _pull_loop(self) -> None:
        while (issue := self._issues.get()) is not None:
            self._serve_pull(*issue)

    def _serve_pull(self, peer: str, consumer_id: int, seq: int, sync_idx: int) -> None:
        """Pack one bucket and tell its reader where it is, or why not."""
        assert self._agent is not None and self._arena is not None
        try:
            try:
                (flat,) = self.bucket(consumer_id, seq, sync_idx)
            except Exception as e:
                self._agent.send(peer, "failed", seq, sync_idx, body=repr(e).encode())
                return
            self._agent.send(
                peer,
                "ready",
                seq,
                sync_idx,
                flat.data_ptr(),
                flat.numel(),
                flat.device.index or 0,
                flat.data_ptr() - self._arena.data_ptr(),
            )
        except Exception:
            logger.exception("Sharded NIXL: a pull's answer was not sent")

    def publish_unit(self, unit: int, entries: tuple) -> None:
        """Make the rank's gathered tensors servable; never blocks."""
        tensors, self._ready[unit], keep = entries
        signature = tuple((n, t.data_ptr(), t.stride()) for n, t in tensors.items())
        bases = {t.untyped_storage().data_ptr(): t for t in tensors.values()}
        self._publish(unit, tensors, signature, bases, keep=keep)

    def _track_free(self, flat: torch.Tensor, offset: int, sync_idx: int) -> None:
        """Nothing to arrange: the worker's read carries the release, which
        comes back as a message."""

    def begin_sync(self, live_consumer_ids: list[int], sync_idx: int) -> None:
        if self._agent is not None:
            self._agent.check()  # a dead reader thread would stall the sync
        super().begin_sync(live_consumer_ids, sync_idx)
        if self._agent is not None:
            self._agent.set_in_sync(True)

    def end_sync(self) -> list[int]:
        try:
            return super().end_sync()
        finally:
            if self._agent is not None:
                self._agent.set_in_sync(False)

    def set_gather_error(self, message: str, sync_idx: int | None = None) -> None:
        # a failed sync gets no end_sync; poll at the idle pace again
        if self._agent is not None and (sync_idx is None or sync_idx >= self._sync_idx):
            self._agent.set_in_sync(False)
        super().set_gather_error(message, sync_idx)

    def shutdown(self) -> None:
        self.set_gather_error("the trainer server shut down")  # wake waiting pulls
        for _ in range(self._pull_threads):
            self._issues.put(None)
        if self._agent is not None:
            with contextlib.suppress(Exception):
                self._agent.unpin(self._pinned)
            self._agent.close()
            self._agent = None
        self._arena = None


class ShardedNIXLTrainerWeightTransferEngine(
    ShardedTrainerWeightTransferEngine[ShardedNIXLTrainerInitInfo]
):
    """Trainer-side engine for the sharded-NIXL backend, on every trainer rank."""

    init_info_cls = ShardedNIXLTrainerInitInfo
    backend_label = "Sharded NIXL"
    backend_tag = "nixl"
    worker_init_info_cls = ShardedNIXLWeightTransferInitInfo
    worker_update_info_cls = ShardedNIXLWeightTransferUpdateInfo

    def _reach(self) -> dict:
        return dict(trainer_blobs=self._server_names)

    def _spawn_server(self) -> None:
        self._server = _NIXLTrainerServer(
            name=f"vllm_nixl_producer_{uuid.uuid4().hex[:12]}_rk{self.rank}",
            # every pull in flight may wait in the server for its unit
            pull_threads=max(1, len(self._pullers()) * self._init_info.num_buffers),
            **self._server_settings(),
        )
        try:
            # what a worker reaches this server by: on NIXL, its blob as text
            self._server_name = blob_to_text(self._server.warmup_nixl())
        except BaseException:
            self.shutdown()
            raise

    def _export(
        self, unit: int, names: list[str], tensors: list[torch.Tensor]
    ) -> tuple[tuple, dict[str, torch.Tensor], Any]:
        """Hand the tensors over as they are: the server shares this process."""
        refs: dict[str, torch.Tensor] = {}
        for name, tensor in zip(names, tensors):
            tensor = tensor.detach()
            refs[name] = tensor = tensor if tensor.is_cuda else tensor.cuda()
            ust = tensor.untyped_storage()
            self._exported[ust.data_ptr()] = StorageWeakRef(ust)
        keep = frozenset(
            sid
            for sid in {t.untyped_storage().data_ptr() for t in refs.values()}
            if self._exported_before(sid)
        )
        ready = None
        if refs:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(next(iter(refs.values())).device))
        return (refs, ready, keep), refs, ready

    def _all_gather_server_names(self, world: int, rank: int) -> list[str]:
        names = super()._all_gather_server_names(world, rank)
        self._meet_servers(names)
        return names

    def _meet_servers(self, names: list[str]) -> None:
        """Hand this rank's server the other ranks' servers, by their blobs,
        so that it can tell them of a failed sync."""
        self._server.meet_servers([n for r, n in enumerate(names) if r != self.rank])

    def _fail_producers(self, message: str) -> None:
        """Fail this sync on every producer: this rank's server is told, and
        it tells the others."""
        with contextlib.suppress(Exception):
            self._server.fail_sync(message, self._sync_idx)

    def shutdown(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server = None
        self._inflight.clear()
