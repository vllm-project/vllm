# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded weight transfer engine (consumer side): the logic every transport
shares.

Each worker pulls only the boxes of each checkpoint tensor that its load plan
names, from the trainer ranks that own them, and writes them where the plan
says. A transport supplies how a pull travels (`ConsumerAPI`). The
protocol is described in `sharded_common`.
"""

import itertools
import math
import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.device_allocator.alloc_conf import non_expandable_allocations
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    TInitInfo,
    TUpdateInfo,
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_BUFFER_BYTES,
    DEFAULT_NUM_BUFFERS,
    DEFAULT_STALL_TIMEOUT_S,
    FROM_TRAINER,
    PIECE_ALIGNMENT,
    Box,
    FlatPiece,
    ServerAPI,
    ShardedRouter,
    WireBucket,
    box_shape,
    flat_layout,
    flat_view,
    gather_units,
    meta_nbytes,
    piece_nbytes,
    validate_int,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.model_loader.reload import LoadPlan

logger = init_logger(__name__)


@dataclass
class ShardedWeightTransferInitInfo(WeightTransferInitInfo):
    """What the trainer tells every worker at startup, whatever the
    transport. A transport adds how its trainer servers are reached."""

    names: list[str] = field(default_factory=list)
    """Every checkpoint tensor name, in the trainer's gather order."""

    dtype_names: list[str] = field(default_factory=list)
    """Dtype name (e.g. 'bfloat16') for each entry of `names`."""

    shapes: list[list[int]] = field(default_factory=list)
    """Full shape for each entry of `names`."""

    owner_sets: list[list[int]] = field(default_factory=list)
    """The distinct sets of trainer ranks that hold a name. Empty means every
    rank holds every name."""

    name_owner_class: list[int] = field(default_factory=list)
    """Per name, its index into `owner_sets`."""

    num_consumers: int = 0
    """Workers across the fleet; 0 infers it from the parallel config."""

    buffer_bytes: int = DEFAULT_BUFFER_BYTES
    """Most bytes one pull moves, and the size of a gather unit."""

    num_buffers: int = DEFAULT_NUM_BUFFERS
    """Pulls each worker keeps in flight."""

    workers_per_replica: int = 0
    """Workers per inference deployment, from the trainer; 0 means one."""

    replica_rank: int = 0
    """This inference deployment's index in a fleet of independent ones,
    whose worker indices each restart at 0; set per deployment."""

    num_replicas: int = 1
    """Independent inference deployments in the fleet (uniform); must match
    the trainer's `workers_per_replica`."""

    retransmit: bool = False
    """Whether a sync may send a deployment to pull from another one
    (inference re-transmit), from the trainer."""

    stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S
    """Seconds without a word from a source before a worker that waits on
    it fails the sync; the trainer's own value."""


@dataclass
class ShardedWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """What a sync tells every worker, whatever the transport."""

    sync_idx: int = 0
    """The trainer's count of this sync; producers serve a pull only in the
    sync it names."""

    route: list[int] | None = None
    """Per inference deployment, whom its workers pull from in this sync:
    `FROM_TRAINER`, or the index of the deployment to pull from (the same
    worker of it). `None` means every deployment pulls from the trainer."""


@dataclass(eq=False, slots=True)
class _Staging:
    """A fallback's whole tensor `name`, allocated when its first piece lands
    and loaded through `load_weights` (then freed) once all `count` have."""

    name: str
    box: Box
    count: int = 0
    landed: int = 0
    tensor: torch.Tensor | None = None


# A piece: (name, box, sent dtype, destinations), a destination being a
# model tensor shaped like the box or the staging of a fallback.
_Piece = tuple[str, Box, torch.dtype, list[Any]]


@dataclass(slots=True)
class _Bucket:
    """One pull: the pieces one producer serves to this worker, and where
    they go. It lands as one flat byte tensor (pieces at `flat_layout`) in a
    slot of the receive arena."""

    producer: int
    seq: int
    unit: int
    pieces: list[tuple[str, Box]]
    nbytes: int
    index: int = -1  # in this worker's pull order
    # The copy-out, built once by `prepare`.
    layout: list[FlatPiece] = field(default_factory=list)
    byte_dsts: list[torch.Tensor] = field(default_factory=list)
    byte_srcs: list[tuple[int, int]] = field(default_factory=list)
    typed: list[tuple[int, torch.Tensor]] = field(default_factory=list)
    typed_dsts: list[torch.Tensor] = field(default_factory=list)
    staged: list[tuple[int, _Staging, tuple[slice, ...]]] = field(default_factory=list)
    # Per receive slot, built when the arena is: where the bucket lands, and
    # the source views of its copy-out.
    targets: list[torch.Tensor] = field(default_factory=list)
    srcs: list[tuple] = field(default_factory=list)

    def _add_byte_copy(self, src: tuple[int, int], dest: torch.Tensor) -> None:
        """Copy bucket bytes `src` (offset, nbytes) into `dest`, extending
        the last copy when both continue where it ends."""
        offset, nbytes = src
        if self.byte_dsts:
            last, (last_offset, last_nbytes) = self.byte_dsts[-1], self.byte_srcs[-1]
            if (
                last_offset + last_nbytes == offset
                and last.untyped_storage().data_ptr()
                == dest.untyped_storage().data_ptr()
                and last.data_ptr() + last_nbytes == dest.data_ptr()
            ):
                self.byte_dsts[-1] = last.as_strided((last_nbytes + nbytes,), (1,))
                self.byte_srcs[-1] = (last_offset, last_nbytes + nbytes)
                return
        self.byte_dsts.append(dest.reshape(-1).view(torch.uint8))
        self.byte_srcs.append(src)

    def wire(self) -> WireBucket:
        return list(self.pieces)

    def prepare(self, dtypes: list[torch.dtype], copies: list[list[Any]]) -> None:
        """Build the copy-out from each piece's sent dtype and destinations."""
        self.layout = flat_layout([box for _, box in self.pieces], dtypes)
        for i, ((_, box), dests, dtype) in enumerate(
            zip(self.pieces, copies, dtypes, strict=True)
        ):
            for dest in dests:
                if isinstance(dest, _Staging):
                    rows = tuple(
                        slice(a - o, b - o) for (a, b), (o, _) in zip(box, dest.box)
                    )
                    self.staged.append((i, dest, rows))
                elif dest.is_contiguous() and dest.dtype == dtype:
                    self._add_byte_copy(self.layout[i][:2], dest)
                else:
                    self.typed.append((i, dest))
                    self.typed_dsts.append(dest)


class ConsumerAPI(ABC):
    """The transport of a worker: how it reaches the producers and how one
    pull travels. The engine holds one and knows nothing else about it."""

    @abstractmethod
    def connect(self, init_info: Any, consumer_id: int) -> None:
        """Reach every producer `init_info` names, as worker `consumer_id`.

        Raises:
            RuntimeError: a producer cannot be found.
            ValueError: what the transport needs is missing or too old.

        """

    @abstractmethod
    def num_producers(self, init_info: Any) -> int:
        """How many producers `init_info` names, without reaching them."""

    @abstractmethod
    def close(self) -> None:
        """Undo `connect`: let go of the producers."""

    @abstractmethod
    def pin(self, arena: torch.Tensor) -> None:
        """Register the receive arena with the transport."""

    @abstractmethod
    def unpin(self, arena: torch.Tensor) -> None:
        """Drop the registration `pin` took."""

    @abstractmethod
    def register(
        self, per_producer: list[list[WireBucket]], wire: list[WireBucket] | None
    ) -> None:
        """Send each producer (by index) this worker's buckets; wait for all.
        With re-transmit, also send `wire` (all of them, in pull order) to
        each worker the producers introduce; otherwise `wire` is `None`."""

    @abstractmethod
    def issue(
        self, bucket: _Bucket, sync_idx: int, target: torch.Tensor, source: int | None
    ) -> Any:
        """Issue a pull of `bucket` in sync `sync_idx`, to land in `target`;
        return its handle. `source`: `None`, or the worker to pull from."""

    @abstractmethod
    def wait(self, handles: list[Any]) -> list[Any]:
        """Block until at least one handle is ready; return every ready one."""

    @abstractmethod
    def get(self, handles: list[Any], targets: list[torch.Tensor]) -> None:
        """Fetch ready handles into their targets (the same order); raise if
        one did not land there."""


class _WorkerServer(ServerAPI):
    """A worker's receive places and, for inference re-transmit, its serve
    surface: it serves each bucket to the same worker of other deployments
    from the place it landed in, which stays held until every reader of the
    sync lets go. With no reader a place is free again once its bucket landed.
    """

    # How a backend names itself in messages; each backend sets it.
    backend_label: str

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._wire: list | None = None  # this worker's buckets, in pull order
        self._readers: set[int] = set()
        self._sync_idx = -1
        self._expect = 0  # readers of each bucket in this sync
        self._free: list[int] = []
        self._landed: set[int] = set()  # this sync's landed buckets, by index
        self._places: dict[int, torch.Tensor] = {}  # of those, the ones still held
        # per held place, by its offset in the arena: [slot, readers left, index]
        self._holds: dict[int, list[int]] = {}
        self._pulled: set[tuple[int, int]] = set()  # (reader, index) served
        self._error: BaseException | None = None
        # a sync that failed on a worker this one met, before this one began it
        self._failed: tuple[int, BaseException] | None = None
        # seconds this worker waits for a reader, and a reader for a bucket
        # to land here; the engine sets the trainer's value
        self.stall_timeout_s = DEFAULT_STALL_TIMEOUT_S

    # ---------------- engine-facing ----------------

    def plan(self, wire: list[WireBucket]) -> None:
        """This worker cut its buckets anew: its readers register again."""
        with self._cond:
            self._wire = _plain(wire)
            self._readers.clear()

    def begin_sync(self, sync_idx: int, readers: int, slots: int) -> None:
        """Open sync `sync_idx`, each bucket of which `readers` workers pull
        from here; drop what an earlier sync left held."""
        with self._cond:
            failed, self._failed = self._failed, None
            self._sync_idx, self._expect = sync_idx, readers
            self._error = failed[1] if failed and failed[0] == sync_idx else None
            self._free = list(range(slots))
            self._landed, self._places, self._holds = set(), {}, {}
            self._pulled = set()
            self._cond.notify_all()

    def try_take(self) -> int | None:
        """A free place, if there is one."""
        with self._lock:
            return self._free.pop() if self._free else None

    def wait_free(self) -> None:
        """Block until a reader lets go of a place.

        Raises:
            RuntimeError: none did for the stall time, or the sync failed on
                a worker this one met, whose readers let go of nothing more.

        """
        if not self._wait(lambda: bool(self._free) or self._error is not None):
            raise RuntimeError(
                f"{self.backend_label}: every receive place is held for a "
                f"reader and none let go for {self.stall_timeout_s:.0f}s; a "
                "worker that pulls from this one most likely died mid-sync"
            )
        with self._lock:
            if not self._free:
                raise RuntimeError(
                    f"{self.backend_label}: the sync failed on a worker this "
                    f"one met: {self._error!r}"
                )

    def _wait(self, done: Callable[[], bool]) -> bool:
        """Block the worker until `done()`, which reads this server's state
        under its lock; False once the stall time passed."""
        with self._cond:
            return self._cond.wait_for(done, self.stall_timeout_s)

    def landed(self, index: int, slot: int, target: torch.Tensor) -> None:
        """Bucket `index` of this sync is in place `slot`: serve it from
        there, and keep the place until its readers let go."""
        with self._cond:
            self._landed.add(index)
            if not self._expect:
                self._free.append(slot)
            else:
                # the arena is a whole storage, so a place's offset is its own
                self._holds[target.storage_offset()] = [slot, self._expect, index]
                self._places[index] = target
            self._cond.notify_all()

    def fail(self, error: BaseException, sync_idx: int | None = None) -> None:
        """Sync `sync_idx` failed, this worker's own by default or one a
        worker it met left, and with it the pulls of this worker's readers. A
        sync this worker has not begun is kept for when it begins."""
        with self._cond:
            if sync_idx is None or sync_idx == self._sync_idx:
                self._error = error
            elif sync_idx > self._sync_idx:
                self._failed = (sync_idx, error)
            self._cond.notify_all()

    # ---------------- consumer-facing ----------------

    def register_consumer(
        self, consumer_id: int, buckets: list[WireBucket], address: Any = None
    ) -> list[tuple[int, Any]]:
        """Take `consumer_id` as a reader: the same worker of another
        deployment, which must have cut the same buckets.

        Raises:
            ValueError: its buckets differ from this worker's.

        """
        with self._cond:
            if self._wire is None or _plain(buckets) != self._wire:
                raise ValueError(
                    f"consumer {consumer_id} registered other buckets than the "
                    "worker it pulls from: deployments must be identical"
                )
            self._readers.add(consumer_id)
        return []

    def bucket(self, consumer_id: int, seq: int, sync_idx: int) -> list[torch.Tensor]:
        """Serve bucket `seq` (its index in pull order) of sync `sync_idx`
        once it has landed here, from the place it landed in.

        Raises:
            ValueError: an unregistered reader, a second pull of the bucket,
                a sync this worker left, or a bucket no longer held.
            RuntimeError: this worker's sync failed, or the bucket did not
                land for the stall time.

        """
        with self._cond:
            if consumer_id not in self._readers:
                raise ValueError(
                    f"consumer {consumer_id} pulled bucket {seq} from a worker "
                    "it never registered with"
                )

            def settled() -> bool:
                if self._sync_idx > sync_idx:
                    return True
                return self._sync_idx == sync_idx and (
                    self._error is not None or seq in self._landed
                )

            if not self._cond.wait_for(settled, self.stall_timeout_s):
                raise RuntimeError(
                    f"{self.backend_label}: bucket {seq} of sync {sync_idx} did "
                    f"not land for {self.stall_timeout_s:.0f}s on the worker "
                    f"consumer {consumer_id} pulls from"
                )
            if self._sync_idx != sync_idx:
                raise ValueError(f"pull for sync {sync_idx}, now {self._sync_idx}")
            if self._error is not None:
                raise RuntimeError(
                    f"{self.backend_label}: the worker consumer {consumer_id} "
                    f"pulls from failed its sync: {self._error!r}"
                )
            if (consumer_id, seq) in self._pulled:
                raise ValueError(
                    f"consumer {consumer_id} pulled bucket {seq} twice in sync "
                    f"{sync_idx}"
                )
            target = self._places.get(seq)
            if target is None:
                raise ValueError(
                    f"bucket {seq} of sync {sync_idx} is not held for consumer "
                    f"{consumer_id}: the route does not send it here"
                )
            self._pulled.add((consumer_id, seq))
        return [target]

    def release(self, offset: int, sync_idx: int) -> None:
        """A reader is done with its copy of the bucket held at `offset` in
        sync `sync_idx`."""
        with self._cond:
            hold = self._holds.get(offset) if sync_idx == self._sync_idx else None
            if hold is None:
                return  # of a sync this worker left
            hold[1] -= 1
            if not hold[1]:
                del self._holds[offset]
                self._places.pop(hold[2], None)
                self._free.append(hold[0])
                self._cond.notify_all()


def _plain(wire: list) -> list:
    """A bucket list as plain nested lists, to compare two of them however
    each one travelled."""
    return [
        [[name, [list(span) for span in box]] for name, box in bucket]
        for bucket in wire
    ]


class ShardedWeightTransferEngine(WeightTransferEngine[TInitInfo, TUpdateInfo]):
    """Pull-based backend that moves only the boxes each worker's load plan
    needs, over the transport it is given (`api`). Requires direct reload
    (`VLLM_RELOAD_MODE` auto or direct).

    Every inference deployment must call `start_weight_update` before any
    calls `update_weights`: the first one plans and registers with the
    trainer, which frees a gathered unit only once every live worker has.
    """

    # The plan belongs to one model's tensors.
    supports_draft_weight_update = False
    # How a backend names itself in messages; each backend sets it.
    backend_label: str

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
        *,
        api: ConsumerAPI,
        server: _WorkerServer,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self._api = api
        # Keeps this worker's receive places, and serves them to other workers.
        self._server = server
        self._retransmit = False  # whether the run allows it; from the trainer
        self._metas: list[ParamMeta] | None = None
        self._units: dict[str, int] = {}
        self._router: ShardedRouter | None = None
        self._consumer_id = 0
        # this worker's deployment, the workers of one, and how many there are
        self._replica, self._per_replica, self._num_replicas = 0, 1, 1
        self._buffer_bytes = DEFAULT_BUFFER_BYTES
        self._num_buffers = DEFAULT_NUM_BUFFERS
        self._num_producers = 0
        # Built at the first start_weight_update after an init.
        self._planned = False
        self._buckets: list[_Bucket] = []
        self._written: list[str] = []  # parameters the direct copies write
        # Receive arena: `num_buffers` slots of the largest bucket of at most
        # `buffer_bytes`, pinned with NIXL from planning until the plan is
        # dropped.
        self._arena: torch.Tensor | None = None
        self._slot_bytes = 0

    def init_transfer_engine(self, init_info: Any) -> None:
        """Check the configuration and bind the producers. Touches no model
        state; the plan is built at the next `start_weight_update`.

        Raises:
            ValueError: invalid settings or metadata.
            RuntimeError: the model cannot be planned (`check_plannable`:
                e.g. the model does not reload directly), or a producer
                cannot be found.

        """
        from vllm.model_executor.model_loader.reload import check_plannable

        validate_int("buffer_bytes", init_info.buffer_bytes, minimum=1)
        validate_int("num_buffers", init_info.num_buffers, minimum=1)
        validate_int("num_consumers", init_info.num_consumers, minimum=0)
        retransmit = bool(init_info.retransmit)
        try:
            check_plannable(self.model)
        except RuntimeError as e:
            raise RuntimeError(
                f"The {self.config.backend!r} weight transfer backend cannot plan "
                f"this model: {e}"
            ) from e
        metas = _metas(init_info, self.backend_label)
        num_consumers = init_info.num_consumers or (
            self.parallel_config.world_size_across_dp
        )
        per_replica = init_info.workers_per_replica or num_consumers
        if init_info.num_replicas > 1 and (
            per_replica * init_info.num_replicas != num_consumers
        ):
            raise ValueError(
                f"{self.backend_label}: num_replicas={init_info.num_replicas}, but "
                f"the trainer splits {num_consumers} workers {per_replica} per "
                "deployment; set the trainer's workers_per_replica"
            )
        if len(init_info.name_owner_class) not in (0, len(metas)):
            raise ValueError(
                f"{len(init_info.name_owner_class)} owner classes for "
                f"{len(metas)} names"
            )
        # distinct per worker of the fleet: deployment, DP index, rank in TP*PP
        pc = self.parallel_config
        local = pc.data_parallel_index * pc.world_size + pc.rank
        consumer_id = init_info.replica_rank * per_replica + local
        if (
            init_info.replica_rank < 0
            or local >= per_replica
            or consumer_id >= num_consumers
        ):
            raise ValueError(
                f"{self.backend_label}: this worker is worker {local} of "
                f"deployment {init_info.replica_rank}, but the trainer expects "
                f"{num_consumers} workers, {per_replica} per deployment; check "
                "num_consumers, workers_per_replica and replica_rank"
            )
        num_producers = self._api.num_producers(init_info)
        router = ShardedRouter(
            num_producers,
            num_consumers,
            init_info.owner_sets or None,
            init_info.name_owner_class or None,
            [m.name for m in metas],
            workers_per_replica=per_replica,
        )
        self._api.connect(init_info, consumer_id)

        self._drop_plan()
        self._metas = metas
        nbytes = [meta_nbytes(m) for m in metas]
        self._units = {
            m.name: u
            for m, u in zip(metas, gather_units(nbytes, init_info.buffer_bytes))
        }
        self._router = router
        self._consumer_id = consumer_id
        self._replica = init_info.replica_rank
        self._per_replica = per_replica
        self._num_replicas = num_consumers // per_replica
        self._buffer_bytes = init_info.buffer_bytes
        self._num_buffers = init_info.num_buffers
        self._retransmit = retransmit
        self._server.stall_timeout_s = float(init_info.stall_timeout_s)
        self._num_producers = num_producers
        logger.info(
            "%s engine: consumer %d of %d, %d producers, %d names",
            self.backend_label,
            self._consumer_id,
            num_consumers,
            num_producers,
            len(metas),
        )

    def start_weight_update(self) -> None:
        """Begin a direct reload; the first one after an init also plans and
        sends each producer its buckets.

        Raises:
            RuntimeError: not initialized.

        """
        from vllm.model_executor.model_loader.reload import plan_loads, start_reload

        if self._metas is None:
            raise RuntimeError(
                f"{self.backend_label} engine not initialized; call "
                "init_transfer_engine()."
            )
        start_reload(self.model)
        if self._planned:
            return
        # Trace the real tensors `start_reload` just viewed back, so every
        # destination is the one direct reload restores.
        try:
            t0 = time.perf_counter()
            plan = plan_loads(self.model, self._metas)
            buckets = self._build_buckets(plan)
            self._written = sorted(
                f"{w.module}.{w.tensor}" if w.module else w.tensor
                for e in plan.entries.values()
                for w in e.writes or ()
            )
            # pinned first: a registration may tell others where to read
            self._pin_arena(buckets)
            self._send_buckets(buckets)
        except Exception as e:
            self._drop_plan()
            e.add_note(
                f"{self.backend_label}: planning failed after start_reload, so "
                "the model is mid-reload; the next start_weight_update plans again"
            )
            raise
        self._planned, self._buckets = True, buckets
        logger.info(
            "%s plan: %d buckets, %d pieces (%d loaded in full), "
            "%.1f MiB, receive arena %.1f MiB, in %.2f s",
            self.backend_label,
            len(buckets),
            sum(len(b.pieces) for b in buckets),
            sum(len(b.staged) for b in buckets),
            sum(b.nbytes for b in buckets) / (1 << 20),
            self._arena.numel() / (1 << 20) if self._arena is not None else 0.0,
            time.perf_counter() - t0,
        )

    def _build_buckets(self, plan: "LoadPlan") -> list[_Bucket]:
        """Route, split and order this worker's pieces into pulls."""
        from vllm.model_executor.model_loader.reload import LoadPlan

        assert isinstance(plan, LoadPlan) and self._metas is not None
        router = self._router
        assert router is not None
        groups: dict[tuple[int, int], list[_Piece]] = defaultdict(list)
        for meta in self._metas:
            boxes = plan.get_boxes(meta.name)
            if boxes is None:
                continue
            unit = self._units[meta.name]
            key = (router.producer_for(self._consumer_id, meta.name, unit), unit)
            dest = plan.get_dest(meta.name)
            if dest is None:
                (box,) = boxes
                staging = _Staging(meta.name, box)
                groups[key].append((meta.name, box, meta.dtype, [staging]))
                continue
            by_box: dict[Box, list[torch.Tensor]] = defaultdict(list)
            for box, tensor in dest:
                if box not in boxes:
                    raise RuntimeError(
                        f"{self.backend_label}: {meta.name!r} writes box {box}, "
                        f"which is not one of its plan boxes {boxes}"
                    )
                by_box[box].append(tensor)
            for box in boxes:
                groups[key].append((meta.name, box, meta.dtype, by_box[box]))

        components = router.components()
        unit_rank = _component_unit_rank(self._metas, self._units, router, components)
        # Pieces adjacent in one storage (a fused tensor's slices, e.g.
        # per-expert weights) go next to each other in the bucket and land
        # with one copy. Storages rank by first use, not address, so every
        # replica builds the same buckets.
        storages: dict[int, int] = {}
        for pieces in groups.values():
            pieces.sort(key=lambda piece: _by_destination(piece, storages))
        cap = self._bucket_cap(groups)
        buckets: list[_Bucket] = []
        for (producer, unit), pieces in groups.items():
            pieces = [
                seg for piece in pieces for seg in _rows(piece, cap, self.backend_label)
            ]
            for chunk in _cut(pieces, cap):
                bucket = _Bucket(
                    producer=producer,
                    seq=-1,
                    unit=unit,
                    pieces=[(name, box) for name, box, *_ in chunk],
                    nbytes=sum(piece_nbytes(box, dt) for _, box, dt, _ in chunk),
                )
                bucket.prepare([dt for _, _, dt, _ in chunk], [d for *_, d in chunk])
                buckets.append(bucket)

        def order(b: _Bucket) -> tuple:
            comp = components[b.producer]
            return (unit_rank[comp][b.unit], comp, b.unit, b.producer)

        buckets.sort(key=order)
        seqs: dict[int, int] = defaultdict(int)
        for index, b in enumerate(buckets):
            b.index = index
            b.seq = seqs[b.producer]
            seqs[b.producer] += 1
            for _, staging, _ in b.staged:
                staging.count += 1
        return buckets

    def _bucket_cap(self, groups: dict[tuple[int, int], list[_Piece]]) -> int:
        """The size every bucket is cut to: the largest bucket the pieces
        within `buffer_bytes` make, raised to hold one row of every larger one.

        Raises:
            RuntimeError: one row of a piece is over `buffer_bytes`.

        """
        limit = self._buffer_bytes
        regular = [
            [p for p in ps if piece_nbytes(p[1], p[2]) <= limit]
            for ps in groups.values()
        ]
        cap = max(
            (
                sum(piece_nbytes(box, dt) for _, box, dt, _ in chunk)
                for pieces in regular
                for chunk in _cut(pieces, limit)
            ),
            default=limit,
        )
        for pieces in groups.values():
            for name, box, dtype, _ in pieces:
                if piece_nbytes(box, dtype) <= limit:
                    continue
                row = piece_nbytes(((0, 1), *box[1:]), dtype)
                if row > limit:
                    raise RuntimeError(
                        f"{self.backend_label}: one row of {name!r} (box {box}) "
                        f"is {row} B, over buffer_bytes={limit}; raise buffer_bytes"
                    )
                cap = max(cap, row)
        return cap

    def _send_buckets(self, buckets: list[_Bucket]) -> None:
        """Tell every producer, including those this worker pulls nothing
        from, which buckets it will pull: a producer releases a unit only
        once every live worker has registered."""
        per_producer: list[list[WireBucket]] = [[] for _ in range(self._num_producers)]
        for b in buckets:
            per_producer[b.producer].append(b.wire())
        wire = None
        if self._retransmit:
            # ready to be read from before any worker is introduced to this one
            wire = [b.wire() for b in buckets]
            self._server.plan(wire)
        self._api.register(per_producer, wire)

    def _pin_arena(self, buckets: list[_Bucket]) -> None:
        """Allocate and register the receive arena: per pull in flight, one
        slot of the largest bucket (at most `buffer_bytes`), plus one with
        re-transmit. Each bucket lands at the start of a slot, so its
        targets and copy-out sources are views built here, once."""
        self._slot_bytes = slot = max((b.nbytes for b in buckets), default=0)
        if not slot:
            return
        places = self._num_buffers + int(self._retransmit)
        # UCX's ROCm transports do not support `expandable_segments:True` yet,
        # they only take plain HSA pointers, so a VMM pointer reads as host
        # memory and `rocm_cpy` fails with `NIXL_ERR_BACKEND`.
        # TODO: drop it once https://github.com/openucx/ucx/pull/12140 is released.
        with (
            non_expandable_allocations()
            if current_platform.is_rocm()
            else nullcontext()
        ):
            arena = torch.empty(places * slot, dtype=torch.uint8, device=self.device)
        self._api.pin(arena)
        self._arena = arena
        for b in buckets:
            b.targets = [arena[i * slot : i * slot + b.nbytes] for i in range(places)]
            b.srcs = [self._source_views(b, target) for target in b.targets]

    def receive_weights(self, update_info: Any) -> None:
        """Pull every bucket of the plan, `num_buffers` in flight, and apply
        each as it lands.

        Raises:
            RuntimeError: no plan (call `start_weight_update` first).

        """
        from vllm.model_executor.model_loader.reload.direct import (
            direct_reload_active,
            mark_loaded,
        )

        validate_int("sync_idx", update_info.sync_idx, minimum=0)
        if not self._planned or not direct_reload_active(self.model):
            raise RuntimeError(
                f"{self.backend_label}: no load plan; call start_weight_update() first."
            )
        api, server, sync_idx = self._api, self._server, update_info.sync_idx
        source = self._source(update_info.route)
        readers = self._readers(update_info.route)
        if readers and not self._retransmit:
            raise ValueError(
                f"{self.backend_label}: the route sends {readers} deployment(s) "
                f"to pull from deployment {self._replica}, but this run does not "
                "allow re-transmit"
            )
        for bucket in self._buckets:  # a failed sync may have left some partial
            for _, staging, _ in bucket.staged:
                staging.landed, staging.tensor = 0, None
        buckets, places = self._buckets, self._num_buffers + int(self._retransmit)
        server.begin_sync(sync_idx, readers, places)
        # handle -> (bucket, slot); per slot, an event recorded after its
        # copy-out, and whether it is pending
        inflight: dict[Any, tuple[_Bucket, int]] = {}
        cuda = self.device.type == "cuda"
        copied = [torch.cuda.Event() for _ in range(places)] if cuda else []
        pending = [False] * places
        issued = 0

        def refill() -> None:
            nonlocal issued
            while issued < len(buckets) and len(inflight) < self._num_buffers:
                slot = server.try_take()
                if slot is None:
                    return
                bucket = buckets[issued]
                issued += 1
                handle = api.issue(bucket, sync_idx, bucket.targets[slot], source)
                inflight[handle] = (bucket, slot)

        # seconds spent waiting for producers, fetching, and applying
        spent = [0.0, 0.0, 0.0]

        def land(ready: list[Any]) -> None:
            # NIXL writes a slot during `get`, so the copy-out that last read
            # it must be done by then; issuing a pull into it may go ahead.
            for _, slot in (inflight[h] for h in ready):
                if pending[slot]:
                    copied[slot].synchronize()
                    pending[slot] = False
            t0 = time.perf_counter()
            landed = [inflight.pop(handle) for handle in ready]
            api.get(ready, [bucket.targets[slot] for bucket, slot in landed])
            t1 = time.perf_counter()
            # drop the handles (frees the producers' blocks) and issue the next
            # pulls before copying out
            ready.clear()
            for bucket, slot in landed:
                # free again at once, or once the readers it has let go
                server.landed(bucket.index, slot, bucket.targets[slot])
            refill()
            t2 = time.perf_counter()
            for bucket, slot in landed:
                self._apply(bucket, slot)
                if cuda:
                    copied[slot].record()
                    pending[slot] = True
            spent[1] += t1 - t0
            spent[2] += time.perf_counter() - t2

        t_start = time.perf_counter()
        try:
            refill()
            while inflight or issued < len(buckets):
                t0 = time.perf_counter()
                if inflight:
                    ready = api.wait(list(inflight))
                    spent[0] += time.perf_counter() - t0
                    land(ready)
                else:
                    # every place is held for a reader: wait for one to let go
                    server.wait_free()
                    spent[0] += time.perf_counter() - t0
                    refill()
        except BaseException as e:
            server.fail(e)
            raise
        for name in self._written:  # for direct reload's completeness check
            mark_loaded(self.model, name)
        logger.info(
            "%s sync %d: %d pulls, %.1f MiB, %d fallbacks, in %.2f s "
            "(waiting %.2f s, fetching %.2f s, applying %.2f s)",
            self.backend_label,
            sync_idx,
            len(self._buckets),
            sum(b.nbytes for b in self._buckets) / (1 << 20),
            len({id(st) for b in self._buckets for _, st, _ in b.staged}),
            time.perf_counter() - t_start,
            *spent,
        )

    def _source(self, route: list[int] | None) -> int | None:
        """Whom this worker pulls from under `route`: `None` for the trainer,
        else the consumer id of the same worker of the source deployment.

        Raises:
            ValueError: `route` does not hold one valid entry per deployment,
                or sends this deployment to itself.

        """
        if route is None:
            return None
        if not isinstance(route, list):
            raise ValueError(f"{self.backend_label}: the route is not a list")
        if len(route) != self._num_replicas:
            raise ValueError(
                f"{self.backend_label}: the route has {len(route)} entries for "
                f"{self._num_replicas} deployments"
            )
        for entry in route:
            validate_int("route entry", entry, minimum=FROM_TRAINER)
        src = route[self._replica]
        if src == FROM_TRAINER:
            return None
        if src >= self._num_replicas or src == self._replica:
            raise ValueError(
                f"{self.backend_label}: deployment {self._replica} cannot pull "
                f"from deployment {src} of {self._num_replicas}"
            )
        return src * self._per_replica + self._consumer_id % self._per_replica

    def _readers(self, route: list[int] | None) -> int:
        """How many deployments `route` sends to pull from this one."""
        return 0 if route is None else sum(src == self._replica for src in route)

    def _apply(self, bucket: _Bucket, slot: int) -> None:
        """Copy a bucket landed in receive slot `slot` into its destinations,
        the contiguous ones with one fused byte copy, and load its
        fallbacks."""
        byte_srcs, typed_srcs, staged_srcs = bucket.srcs[slot]
        if byte_srcs:
            torch._foreach_copy_(bucket.byte_dsts, byte_srcs)
        if typed_srcs:
            torch._foreach_copy_(bucket.typed_dsts, typed_srcs)
        loads = []
        for (_, staging, rows), src in zip(bucket.staged, staged_srcs):
            if staging.tensor is None:
                staging.tensor = torch.empty(
                    box_shape(staging.box), dtype=src.dtype, device=src.device
                )
            staging.tensor[rows].copy_(src)
            staging.landed += 1
            if staging.landed == staging.count:
                loads.append((staging.name, staging.tensor))
                staging.tensor, staging.landed = None, 0
        if loads:
            self.model.load_weights(loads)

    @staticmethod
    def _source_views(bucket: _Bucket, flat: torch.Tensor) -> tuple:
        """Where each copy of `bucket` reads in `flat`."""
        layout = bucket.layout
        return (
            [flat[offset : offset + nbytes] for offset, nbytes in bucket.byte_srcs],
            [
                flat_view(flat, layout[i]).reshape(dest.shape)
                for i, dest in bucket.typed
            ],
            [flat_view(flat, layout[i]) for i, *_ in bucket.staged],
        )

    def finish_weight_update(self) -> None:
        """Rerun post-load processing on the received weights."""
        from vllm.model_executor.model_loader.reload import finish_reload

        finish_reload(self.model, self.model_config, self.device)

    def _drop_plan(self) -> None:
        self._planned = False
        self._buckets, self._written = [], []
        if self._arena is not None:
            self._api.unpin(self._arena)
            self._arena = None

    def shutdown(self) -> None:
        self._drop_plan()
        self._api.close()
        self._metas = None
        self._num_producers = 0
        self._router = None


def _metas(init_info: Any, label: str) -> list[ParamMeta]:
    names, dtypes, shapes = init_info.names, init_info.dtype_names, init_info.shapes
    if not len(names) == len(dtypes) == len(shapes):
        raise ValueError(
            f"{label} init info: {len(names)} names, {len(dtypes)} dtypes, "
            f"{len(shapes)} shapes"
        )
    metas = []
    for name, dtype_name, shape in zip(names, dtypes, shapes):
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"{name!r}: unknown dtype {dtype_name!r}")
        metas.append(ParamMeta(name, dtype, tuple(shape)))
    return metas


def _by_destination(piece: _Piece, storages: dict[int, int]) -> tuple[int, int, int]:
    """Sort key: a piece with one contiguous destination of its dtype by its
    storage's first-use rank and byte offset; every other piece after them,
    in plan order."""
    _, _, dtype, dests = piece
    if len(dests) == 1:
        (dest,) = dests
        if (
            isinstance(dest, torch.Tensor)
            and dest.is_contiguous()
            and dest.dtype == dtype
        ):
            rank = storages.setdefault(dest.untyped_storage().data_ptr(), len(storages))
            return (0, rank, dest.storage_offset() * dest.element_size())
    return (1, 0, 0)


def _rows(
    piece: _Piece, cap: int, label: str = "Sharded weight transfer"
) -> list[_Piece]:
    """A piece over `cap` cut along dim 0 into segments of whole rows that
    fit `cap`, each a view on both sides.

    Raises:
        RuntimeError: a destination's rows are not rows of the box.

    """
    name, box, dtype, dests = piece
    if piece_nbytes(box, dtype) <= cap:
        return [piece]
    shape = box_shape(box)
    rows = (cap - cap % PIECE_ALIGNMENT) // (math.prod(shape[1:]) * dtype.itemsize)
    assert rows, f"{name!r}: the cap {cap} B holds no row"
    by_rows = []
    for dest in dests:
        if isinstance(dest, torch.Tensor) and tuple(dest.shape) != shape:
            if not dest.is_contiguous():
                raise RuntimeError(
                    f"{label}: {name!r} (box {box}) is over the {cap} B "
                    "bucket cap and its destination is not laid out by rows "
                    "of it; raise buffer_bytes"
                )
            dest = dest.view(shape)
        by_rows.append(dest)
    (start, stop), rest = box[0], box[1:]
    return [
        (
            name,
            ((start + r, min(start + r + rows, stop)), *rest),
            dtype,
            [d[r : r + rows] if isinstance(d, torch.Tensor) else d for d in by_rows],
        )
        for r in range(0, stop - start, rows)
    ]


def _cut(pieces: list[_Piece], budget: int) -> list[list[_Piece]]:
    """Consecutive runs of at most `budget` bytes; a larger piece goes alone."""
    units = gather_units([piece_nbytes(p[1], p[2]) for p in pieces], budget)
    return [
        [piece for _, piece in run]
        for _, run in itertools.groupby(zip(units, pieces), key=lambda x: x[0])
    ]


def _component_unit_rank(
    metas: list[ParamMeta],
    units: dict[str, int],
    router: ShardedRouter,
    components: list[int],
) -> dict[int, dict[int, int]]:
    """Per coupling component, each unit's index in its ranks' gather order,
    so pulls follow the gathers and independent stages pull side by side."""
    rank: dict[int, dict[int, int]] = defaultdict(dict)
    for meta in metas:
        comp = components[router.owners(meta.name)[0]]
        seen = rank[comp]
        seen.setdefault(units[meta.name], len(seen))
    return rank
