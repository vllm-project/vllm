# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trainer side of the sharded-RDT (pull-based NIXL) backend.

The RDT transport of `sharded_trainer`: every trainer rank's producer server
is an internal Ray actor that shares the rank's GPU over CUDA IPC, and the
workers pull from it through Ray Direct Transport.
"""

import contextlib
import os
import uuid
import warnings
import weakref
from dataclasses import asdict, dataclass
from typing import Any, ClassVar

import ray
import torch
from torch.multiprocessing.reductions import (
    StorageWeakRef,
    rebuild_cuda_tensor,
    reduce_tensor,
)

from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_BUFFER_BYTES,
    DEFAULT_NUM_BUFFERS,
    PIECE_ALIGNMENT,
    validate_int,
)
from vllm.distributed.weight_transfer.sharded_rdt_engine import (
    check_ray_rdt_version,
    deregister_nixl_memory,
    register_nixl_memory,
)
from vllm.distributed.weight_transfer.sharded_trainer import (
    DEFAULT_GATHER_LOOKAHEAD,
    DEFAULT_STALL_TIMEOUT_S,
    ShardedTrainerWeightTransferEngine,
    _TrainerServer,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import round_up

logger = init_logger(__name__)

# Storages at most this large share one export slot and CUDA-IPC handle.
_EXPORT_RING_MAX_BYTES = 64 << 20


@dataclass
class ShardedRDTTrainerInitInfo(TrainerInitInfo):
    """Trainer init info for the sharded-RDT backend; the same on every rank
    except `rank` (rank 0 is the sender)."""

    backend: ClassVar[str] = "sharded_rdt"

    num_consumers: int
    """Inference workers across the whole fleet."""
    workers_per_replica: int = 0
    """Inference workers per deployment, for the M:N routing; 0 means one
    deployment."""
    trainer_actor_namespace: str | None = None
    """Ray namespace of the producer actors; the workers resolve them there."""
    buffer_bytes: int = DEFAULT_BUFFER_BYTES
    """Most bytes one pull moves, and the size of a gather unit."""
    num_buffers: int = DEFAULT_NUM_BUFFERS
    """Pulls each worker keeps in flight."""
    gather_lookahead: int = DEFAULT_GATHER_LOOKAHEAD
    """Units the gather loop runs ahead of the consumers."""
    stall_timeout_s: float = DEFAULT_STALL_TIMEOUT_S
    """Seconds without progress before a producer fails the sync; the first
    sync's planning on the workers counts too."""
    num_rdt_buffers: int | None = None
    """Deprecated and ignored: use `num_buffers`."""
    buffer_presize_gb: float | None = None
    """Deprecated and ignored: the arena is sized from `buffer_bytes`."""

    def __post_init__(self) -> None:
        if self.num_rdt_buffers is not None:
            warnings.warn(
                "num_rdt_buffers is deprecated and ignored; use num_buffers.",
                DeprecationWarning,
                stacklevel=3,
            )
        if self.buffer_presize_gb is not None:
            warnings.warn(
                "buffer_presize_gb is deprecated and ignored.",
                DeprecationWarning,
                stacklevel=3,
            )
        validate_int("buffer_bytes", self.buffer_bytes, minimum=1)
        validate_int("num_buffers", self.num_buffers, minimum=1)
        validate_int("num_consumers", self.num_consumers, minimum=1)


def _reduce_storage(ust: torch.UntypedStorage, device: torch.device) -> tuple:
    """CUDA-IPC reduce args for the whole storage `ust`."""
    base = torch.empty(0, dtype=torch.uint8, device=device)
    base.set_(ust, 0, (ust.nbytes(),))
    return reduce_tensor(base)[1]


class _RDTProducerServer(_TrainerServer):
    """One trainer rank's serve surface: an internal Ray actor on the rank's
    GPU. The engine publishes gathered units into it over CUDA IPC; workers
    register their buckets and pull them.

    A plain class; the engine wraps it with `ray.remote` at spawn.
    """

    backend_label = "Sharded RDT"
    backend_tag = "rdt"

    def warmup_nixl(self) -> None:  # unref: ignore[unused-method]
        """Create the NIXL agent and register the arena now, while the rank's
        GPU is idle and before any rank enters a collective: creating the
        agent lazily deadlocks on EFA-class fabrics."""
        device = torch.device("cuda", self._device_index)
        arena = torch.empty(self._arena_bytes, dtype=torch.uint8, device=device)
        register_nixl_memory(arena)
        self._arena = arena

    def publish_unit(self, unit: int, entries: tuple) -> None:
        """Rebuild one gathered unit's CUDA-IPC tensors and make them
        servable; never blocks. `entries` is `(storages, views, event, keep)`,
        as `_export` returns them.

        Raises:
            ValueError: a tensor does not match its metadata.

        """
        storages, views, event, keep = entries
        self._ready[unit] = (
            torch.cuda.Event.from_ipc_handle(
                torch.device("cuda", self._device_index), event
            )
            if event is not None
            else None
        )
        # where the tensors are: allocation, size and offset of each storage
        signature = (
            tuple((sid, args[7], args[8], args[9]) for sid, args in storages.items()),
            views,
        )
        bases: dict[Any, torch.Tensor] = {}
        for sid, reduce_args in storages.items():
            cached = self._base_cache.get(reduce_args)
            if cached is None:
                args = list(reduce_args)
                args[6] = self._device_index  # the exporter's device index
                # packs wait on the unit's ready event; torch's export event would
                # make freeing the import wait on a gather that may need rank 0
                args[14] = False  # event_sync_required
                cached = self._base_cache[reduce_args] = rebuild_cuda_tensor(*args)
            bases[sid] = cached
        rebuilt: dict[str, torch.Tensor] = {}
        for name, (sid, wire_dtype, shape, stride, offset) in views.items():
            dtype = getattr(torch, wire_dtype)
            rebuilt[name] = torch.as_strided(
                bases[sid].view(dtype), shape, stride, offset
            )
        self._publish(unit, rebuilt, signature, bases, storages, frozenset(keep))

    @ray.method(tensor_transport="nixl")
    def bucket(self, consumer_id: int, seq: int, sync_idx: int) -> list[torch.Tensor]:
        return super().bucket(consumer_id, seq, sync_idx)

    def _track_free(self, flat: torch.Tensor, offset: int) -> None:
        """Release this copy of the block at `offset` once Ray drops its last
        reference to `flat` (the consumer's read is done)."""
        weakref.finalize(flat, self.release, offset)

    def shutdown(self) -> None:
        if self._arena is not None and self._arena.is_cuda:
            with contextlib.suppress(Exception):
                deregister_nixl_memory(self._arena)
            self._arena = None


class ShardedRDTTrainerWeightTransferEngine(
    ShardedTrainerWeightTransferEngine[ShardedRDTTrainerInitInfo]
):
    """Trainer-side engine for the sharded-RDT backend, on every trainer rank."""

    init_info_cls = ShardedRDTTrainerInitInfo
    backend_label = "Sharded RDT"
    backend_tag = "rdt"

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool = True,
        init_info: ShardedRDTTrainerInitInfo,
    ) -> None:
        super().__init__(
            client=client, source=source, is_sender=is_sender, init_info=init_info
        )
        # In `_inflight`: the gathered tensors shared with the server and the
        # event that orders the server's reads after them. A CUDA-IPC export
        # must outlive its import, so they stay until released.
        # Reusable export slots for small tensors, one per resident unit; kept
        # across syncs, since reallocating them each sync fragments the
        # caching allocator.
        self._export_ring: list[torch.Tensor | None] = []
        self._export_ring_args: list[tuple | None] = []
        self._slot_of_unit: dict[int, int] = {}
        # last sync's exported storages: one still alive is not a temporary
        self._last_exported: dict[int, StorageWeakRef] = {}
        # data_ptr -> (storage weakref, reduce args), this sync only; the
        # weakref catches an address reused by a new allocation.
        self._handle_cache: dict[int, tuple] = {}

    def _remote(self, method: str, *args: Any) -> Any:
        """Call a server method; return its ref. The seam tests replace."""
        return getattr(self._server, method).remote(*args)

    def _rpc(self, method: str, *args: Any) -> Any:
        return ray.get(self._remote(method, *args))

    def _wait(self, handle: Any) -> Any:
        return ray.get(handle)

    def get_worker_init_payload(self) -> dict:
        """The worker-side init payload, from retained state; no collective,
        so a restarted inference engine can rejoin between syncs.

        Raises:
            RuntimeError: before `trainer_init` gathered the server names.

        """
        if self._server_names is None:
            raise RuntimeError("get_worker_init_payload needs trainer_init first.")
        from vllm.distributed.weight_transfer.sharded_rdt_engine import (
            ShardedRDTWeightTransferInitInfo,
        )

        ii = self._init_info
        return asdict(
            ShardedRDTWeightTransferInitInfo(
                trainer_actor_names=self._server_names,
                trainer_actor_namespace=ii.trainer_actor_namespace,
                names=[m.name for m in self._meta],
                dtype_names=[dtype_name(m.dtype) for m in self._meta],
                shapes=[list(m.shape) for m in self._meta],
                owner_sets=self._owner_sets,
                name_owner_class=self._name_owner_class,
                num_consumers=ii.num_consumers,
                workers_per_replica=ii.workers_per_replica,
                buffer_bytes=ii.buffer_bytes,
                num_buffers=ii.num_buffers,
            )
        )

    def _spawn_server(self) -> None:
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        ii = self._init_info
        if "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""):
            logger.warning(
                "Sharded-RDT trainer: PYTORCH_CUDA_ALLOC_CONF enables "
                "expandable_segments, which makes CUDA-IPC publishing several "
                "times slower; disable it around weight sync."
            )
        # The trainer is often a separate install from the workers.
        check_ray_rdt_version()
        self._server_name = f"vllm_rdt_producer_{uuid.uuid4().hex[:12]}_rk{ii.rank}"
        # The server is the rank's twin process: same library env, pinned to
        # the rank's physical GPU (num_gpus=0 so Ray does not hand it a
        # second one) for CUDA IPC.
        env_vars = {
            k: os.environ[k]
            for k in (
                "LD_LIBRARY_PATH",
                "LD_PRELOAD",
                "NCCL_CUMEM_ENABLE",
                "VLLM_NCCL_SO_PATH",
                "PATH",
            )
            if k in os.environ
        }
        gpu_ids = ray.get_gpu_ids()
        if gpu_ids:
            env_vars["RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES"] = "1"
            env_vars["CUDA_VISIBLE_DEVICES"] = str(gpu_ids[0])
        served = {
            m.name: (dtype_name(m.dtype), tuple(m.shape))
            for m in self._meta
            if m.name in self._owned_names
        }
        units = {
            m.name: u
            for m, u in zip(self._meta, self._units)
            if m.name in self._owned_names
        }
        server_cls = ray.remote(_RDTProducerServer).options(
            name=self._server_name,
            namespace=ii.trainer_actor_namespace,
            num_cpus=0,
            num_gpus=0,
            # every in-flight pull may wait in `bucket` for its unit, plus
            # control calls; a smaller pool would queue a publish behind them
            max_concurrency=len(self._pullers()) * ii.num_buffers + 8,
            enable_tensor_transport=True,
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                node_id=ray.get_runtime_context().get_node_id(), soft=False
            ),
            runtime_env={"env_vars": env_vars} if env_vars else {},
        )
        self._server = server_cls.remote(
            served=served,
            units=units,
            arena_bytes=self._arena_bytes(),
            bucket_bytes=ii.buffer_bytes,
            stall_timeout_s=ii.stall_timeout_s,
            workers_per_replica=ii.workers_per_replica,
        )
        self._rpc("warmup_nixl")

    def _update_payload(self) -> dict:
        from vllm.distributed.weight_transfer.sharded_rdt_engine import (
            ShardedRDTWeightTransferUpdateInfo,
        )

        return asdict(ShardedRDTWeightTransferUpdateInfo(sync_idx=self._sync_idx))

    def _fail_producers(self, message: str) -> None:
        """Fail this sync on every producer."""
        for name in self._server_names or []:
            with contextlib.suppress(Exception):
                actor = ray.get_actor(
                    name, namespace=self._init_info.trainer_actor_namespace
                )
                actor.set_gather_error.remote(message, self._sync_idx)

    def _begin_gather(self, nslots: int) -> None:
        if len(self._export_ring) != nslots:
            self._export_ring = [None] * nslots
            self._export_ring_args = [None] * nslots
        self._slot_of_unit = {}
        self._handle_cache = {}

    def _publish_unit(
        self, unit: int, names: list[str], tensors: list[torch.Tensor]
    ) -> Any:
        entries, refs, ready = self._export(unit, names, tensors, self._handle_cache)
        tensors.clear()
        self._inflight[unit] = (refs, ready)
        return self._remote("publish_unit", unit, entries)

    def _end_gather(self) -> None:
        # the server's IPC base cache is per sync, so the handles are too
        self._export_ring_args = [None] * len(self._export_ring)
        self._last_exported = {sid: ref for sid, (ref, _) in self._handle_cache.items()}

    def _drop_inflight(self, released: list) -> None:
        """Drop released units' tensors and return their export slots."""
        super()._drop_inflight(released)
        for unit in released:
            self._slot_of_unit.pop(int(unit), None)

    def _export(
        self,
        unit: int,
        names: list[str],
        tensors: list[torch.Tensor],
        handle_cache: dict[int, tuple],
    ) -> tuple[tuple, dict[str, torch.Tensor], Any]:
        """Share one unit's tensors over CUDA IPC: each large storage once,
        the small ones packed into an export slot. Returns the entries for
        `publish_unit`, the tensors to keep alive, and the event that marks
        them written."""
        storages: dict[int, tuple] = {}
        views: dict[str, tuple] = {}
        refs: dict[str, torch.Tensor] = {}
        small: list = []
        slot_sid = None
        for name, tensor in zip(names, tensors):
            tensor = tensor.detach()
            if not tensor.is_cuda:
                tensor = tensor.cuda()
            # by storage: many small views of one large buffer are not small
            if tensor.untyped_storage().nbytes() <= _EXPORT_RING_MAX_BYTES:
                small.append((name, tensor))
                continue
            tensor = tensor.contiguous()
            refs[name] = tensor
            ust = tensor.untyped_storage()
            sid = ust.data_ptr()
            if sid not in storages:
                cached = handle_cache.get(sid)
                if cached is not None and not cached[0].expired():
                    reduce_args = cached[1]
                else:
                    reduce_args = _reduce_storage(ust, tensor.device)
                    handle_cache[sid] = (StorageWeakRef(ust), reduce_args)
                storages[sid] = reduce_args
            views[name] = (
                sid,
                dtype_name(tensor.dtype),
                list(tensor.shape),
                list(tensor.stride()),
                tensor.storage_offset(),
            )
        if small:
            # the credit gate leaves at most `gather_lookahead` units holding one
            taken = set(self._slot_of_unit.values())
            free = [i for i in range(len(self._export_ring)) if i not in taken]
            assert free, "no free export slot past the credit gate"
            # the same slot each sync, so the producer's cached sources fit
            want = self._unit_ordinal[unit] % len(self._export_ring)
            slot = self._slot_of_unit[unit] = want if want in free else free[0]
            st, vw, rf = self._pack_for_export(small, slot)
            ((slot_sid, reduce_args),) = st.items()
            ust = next(iter(rf.values())).untyped_storage()
            handle_cache[slot_sid] = (StorageWeakRef(ust), reduce_args)
            storages.update(st)
            views.update(vw)
            refs.update(rf)
        # The server reads these from another process, which nothing orders
        # after the gather's and the packing's kernels: an interprocess event
        # it waits for on its own stream, instead of a device sync here.
        ready = handle = None
        device = next((t.device for t in refs.values() if t.is_cuda), None)
        if device is not None:
            ready = torch.cuda.Event(interprocess=True)
            ready.record(torch.cuda.current_stream(device))
            handle = ready.ipc_handle()
        # Storages exported last sync too (parameters, export slots) stay
        # imported; only temporaries are dropped, so the trainer can reuse them.
        # Export slots are reused within a sync, so they are always kept.
        keep = tuple(
            sid
            for sid in storages
            if sid == slot_sid
            or (
                (last := self._last_exported.get(sid)) is not None
                and not last.expired()
                and last == handle_cache[sid][0]
            )
        )
        return (storages, views, handle, keep), refs, ready

    def _pack_for_export(self, held: list, slot_idx: int) -> tuple:
        """Copy `held` into export slot `slot_idx` and describe them as views
        of its one storage, the way `publish_unit` rebuilds them. A slot is
        handed back only when its unit is released (`_drop_inflight`)."""
        offsets: list[int] = []
        cur = 0
        for _, t in held:
            cur = round_up(cur, PIECE_ALIGNMENT)
            offsets.append(cur)
            cur += t.numel() * t.element_size()
        need = max(PIECE_ALIGNMENT, round_up(cur, PIECE_ALIGNMENT))
        slot = self._export_ring[slot_idx]
        device = held[0][1].device
        if slot is None or slot.numel() < need or slot.device != device:
            self._export_ring[slot_idx] = self._export_ring_args[slot_idx] = None
            slot = torch.empty(need, dtype=torch.uint8, device=device)
            self._export_ring[slot_idx] = slot
        ust = slot.untyped_storage()
        sid = ust.data_ptr()
        reduce_args = self._export_ring_args[slot_idx]
        if reduce_args is None:
            reduce_args = _reduce_storage(ust, device)
            self._export_ring_args[slot_idx] = reduce_args
        views: dict[str, tuple] = {}
        refs: dict[str, torch.Tensor] = {}
        for (name, t), off in zip(held, offsets):
            ref = slot[off : off + t.nbytes].view(t.dtype).view(t.shape)
            refs[name] = ref
            views[name] = (
                sid,
                dtype_name(t.dtype),
                list(ref.shape),
                list(ref.stride()),
                ref.storage_offset(),
            )
        # ordered before the server's reads by the unit's event (`_export`)
        torch._foreach_copy_(list(refs.values()), [t for _, t in held])
        return {sid: reduce_args}, views, refs

    def shutdown(self) -> None:
        if self._server is None:
            return
        with contextlib.suppress(Exception):
            ray.get(self._server.shutdown.remote())
            ray.kill(self._server)
        self._server = None
        self._inflight.clear()
