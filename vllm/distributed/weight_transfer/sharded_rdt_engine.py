# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded Ray Direct Transport (RDT) weight transfer engine (consumer side).

The RDT transport of `sharded_engine`: each pull is a Ray actor call that
lands, over NIXL, in a slot of the worker's receive arena.
"""

import weakref
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_STALL_TIMEOUT_S,
    TREE_CHILDREN,
    WireBucket,
)
from vllm.distributed.weight_transfer.sharded_engine import (
    ConsumerAPI,
    ShardedWeightTransferEngine,
    ShardedWeightTransferInitInfo,
    ShardedWeightTransferUpdateInfo,
    _Bucket,
    _WorkerServer,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

# `register_nixl_memory`, `set_target_for_ref` and concurrent `ray.get` on
# lists, all in Ray 2.56.
RDT_MIN_RAY_VERSION = "2.56.0"
# Before 2.58 a worker that serves others can fault in Ray's RDT manager.
RDT_RETRANSMIT_MIN_RAY_VERSION = "2.58.0"


def check_ray_rdt_version(minimum: str = RDT_MIN_RAY_VERSION) -> None:
    """Refuse an installed Ray older than `minimum`, which would otherwise
    fail deep in a pull.

    Raises:
        ValueError: the installed Ray is too old.

    """
    import importlib.metadata

    from packaging import version

    current = version.parse(importlib.metadata.version("ray"))
    if current < version.parse(minimum):
        raise ValueError(
            f"The 'sharded_rdt' weight transfer backend requires Ray >= "
            f"{minimum}; found {current}. "
            f"Run `pip install -U 'ray>={minimum}'`."
        )


def _ray_experimental() -> Any:
    from vllm.distributed.nixl_utils import alias_nixl_for_ray

    alias_nixl_for_ray()
    import ray.experimental

    return ray.experimental


def register_nixl_memory(tensor: torch.Tensor) -> None:
    """Register `tensor`'s whole storage with NIXL (reference counted)."""
    _ray_experimental().register_nixl_memory(tensor)


def deregister_nixl_memory(tensor: torch.Tensor) -> None:
    """Drop one registration `register_nixl_memory` took on `tensor`'s storage."""
    _ray_experimental().deregister_nixl_memory(tensor)


@dataclass
class ShardedRDTWeightTransferInitInfo(ShardedWeightTransferInitInfo):
    """Initialization info for the sharded RDT backend, built by the trainer
    (`ShardedRDTTrainerWeightTransferEngine`)."""

    trainer_actor_names: list[str] = field(default_factory=list)
    """Producer actor names, ordered by trainer rank."""

    trainer_actor_namespace: str | None = None
    """Ray namespace the producer actors live in."""


@dataclass
class ShardedRDTWeightTransferUpdateInfo(ShardedWeightTransferUpdateInfo):
    """Update info for the sharded RDT backend."""


class RDTConsumerAPI(ConsumerAPI):
    """A worker's pulls as Ray actor calls that land, over NIXL, in a slot of
    its receive arena."""

    def __init__(self, server: _WorkerServer) -> None:
        self._consumer_id = 0
        self._producers: list[Any] = []
        # this worker's own serve surface, and the same worker of the other
        # deployments it met at registration, by consumer id
        self._server = server
        self._peers: dict[int, Any] = {}
        self._stall_s = DEFAULT_STALL_TIMEOUT_S  # the wait for a worker to meet

    def connect(self, init_info: Any, consumer_id: int) -> None:
        check_ray_rdt_version(
            RDT_RETRANSMIT_MIN_RAY_VERSION
            if init_info.retransmit
            else RDT_MIN_RAY_VERSION
        )
        self._producers = _resolve_producers(init_info)
        self._consumer_id = consumer_id
        self._stall_s = float(init_info.stall_timeout_s)

    def num_producers(self, init_info: Any) -> int:
        return len(init_info.trainer_actor_names)

    def close(self) -> None:
        """Drop the producers' and the other workers' actor handles."""
        self._producers, self._peers = [], {}

    def pin(self, arena: torch.Tensor) -> None:
        register_nixl_memory(arena)

    def unpin(self, arena: torch.Tensor) -> None:
        deregister_nixl_memory(arena)

    def register(
        self, per_producer: list[list[WireBucket]], wire: list[WireBucket] | None
    ) -> None:
        import ray

        address = None
        if wire is not None:
            address = _own_address()
            if address is None:
                raise RuntimeError(
                    "Sharded RDT: retransmit needs each worker to be a named Ray "
                    "actor, for other workers to reach it"
                )
        answers = ray.get(
            [
                actor.register_consumer.remote(self._consumer_id, buckets, address)
                for actor, buckets in zip(self._producers, per_producer)
            ]
        )
        if wire is None:
            return
        # every producer introduces the same workers: meet each one once
        met = {consumer: where for answer in answers for consumer, where in answer}
        for consumer, where in met.items():
            name, namespace = where
            try:
                peer = _resolve_actor(name, namespace, "worker")
                ray.get(
                    peer.register_weight_consumer.remote(
                        self._consumer_id, wire, address
                    ),
                    timeout=self._stall_s,
                )
            except (
                RuntimeError,
                ray.exceptions.RayActorError,
                ray.exceptions.GetTimeoutError,
            ):
                # gone since it registered; a route leaves a dead deployment out
                logger.warning(
                    "Sharded RDT: consumer %d cannot reach consumer %d and "
                    "does not meet it",
                    self._consumer_id,
                    consumer,
                    exc_info=True,
                )
                continue
            self._peers[consumer] = peer
            # it cut the same buckets, or a trainer server refused this one
            self._server.register_consumer(consumer, wire)

    def take_reader(
        self, consumer_id: int, buckets: list[WireBucket], address: Any
    ) -> None:
        """The same worker of another deployment registers with this one: it
        may pull from here, and this worker from it.

        Raises:
            ValueError: it cut other buckets than this worker.

        """
        self._server.register_consumer(consumer_id, buckets)
        name, namespace = address
        self._peers[consumer_id] = _resolve_actor(name, namespace, "worker")

    def issue(
        self, bucket: _Bucket, sync_idx: int, target: torch.Tensor, source: int | None
    ) -> Any:
        from ray.experimental import set_target_for_ref

        if source is None:
            ref = self._producers[bucket.producer].bucket.remote(
                self._consumer_id, bucket.seq, sync_idx
            )
        else:
            peer = self._peers.get(source)
            if peer is None:
                raise RuntimeError(
                    f"Sharded RDT: consumer {self._consumer_id} is sent to pull "
                    f"from consumer {source}, which it never met"
                )
            ref = peer.serve_weight_bucket.remote(
                self._consumer_id, bucket.index, sync_idx
            )
        # A slice of the pinned arena, so Ray registers nothing per pull.
        # Ray limitation: it holds a target only weakly; the plan keeps
        # every target alive.
        set_target_for_ref(ref, [target])
        return ref

    def wait(self, handles: list[Any]) -> list[Any]:
        import ray

        # a pull lands in its slot only in `get`
        ready, rest = ray.wait(handles, num_returns=1, fetch_local=False)
        if rest:
            ready += ray.wait(
                rest, num_returns=len(rest), timeout=0, fetch_local=False
            )[0]
        return ready

    def get(self, handles: list[Any], targets: list[torch.Tensor]) -> None:
        import ray

        for tensors, target in zip(ray.get(handles), targets, strict=True):
            # Ray limitation: it receives into a buffer of its own,
            # silently, when it cannot use the target.
            if len(tensors) != 1 or tensors[0].data_ptr() != target.data_ptr():
                raise RuntimeError(
                    "Sharded RDT: a pull did not land in its receive slot"
                )


class _RDTWorkerServer(_WorkerServer):
    """A worker's serve surface on RDT: Ray carries the calls to it through
    the worker's actor, and reports a release by dropping the served view."""

    backend_label = "Sharded RDT"

    def bucket(self, consumer_id: int, seq: int, sync_idx: int) -> list[torch.Tensor]:
        """Serve a bucket; Ray dropping its last reference to it (the reader's
        read is done) releases this copy of its place."""
        (flat,) = super().bucket(consumer_id, seq, sync_idx)
        served = flat.view(flat.shape)  # its own object, for its own release
        weakref.finalize(served, self.release, flat.storage_offset(), sync_idx)
        return [served]


# The thread group of a worker's serving calls, apart from the executor's own.
_SERVE_GROUP = "weight_serve"
# A serving call waits until its bucket has landed, so every pull a reader
# keeps in flight needs a thread. The actor is made before the trainer's
# settings arrive, so the pulls of a reader get a ceiling here.
_MAX_READER_BUFFERS = 8
_SERVE_THREADS = TREE_CHILDREN * _MAX_READER_BUFFERS


def _engine(proc: Any) -> "ShardedRDTWeightTransferEngine":
    """The engine of worker process `proc`, which serves other workers."""
    engine = proc.worker.worker.weight_transfer_engine
    if not isinstance(engine, ShardedRDTWeightTransferEngine):
        raise RuntimeError(
            "Sharded RDT: this worker has no weight transfer engine that serves "
            "buckets to other workers"
        )
    return engine


def _serving_worker_cls(worker_cls: type) -> type:
    """`worker_cls` with the two calls another deployment's worker makes on it."""
    import ray

    class _ServingWorker(worker_cls):  # type: ignore[misc, valid-type]
        @ray.method(tensor_transport="nixl", concurrency_group=_SERVE_GROUP)
        def serve_weight_bucket(
            self, consumer_id: int, seq: int, sync_idx: int
        ) -> list[torch.Tensor]:
            return _engine(self)._server.bucket(consumer_id, seq, sync_idx)

        @ray.method(concurrency_group=_SERVE_GROUP)
        def register_weight_consumer(
            self, consumer_id: int, buckets: list[WireBucket], address: Any
        ) -> None:
            _engine(self)._api.take_reader(consumer_id, buckets, address)

    # Ray names the actor after its class: keep the name the logs know.
    _ServingWorker.__name__ = _ServingWorker.__qualname__ = worker_cls.__name__
    return _ServingWorker


def _own_address() -> tuple[str, str] | None:
    """Where other workers reach this one: its Ray actor name and namespace."""
    import ray

    context = ray.get_runtime_context()
    name = context.get_actor_name()
    return (name, context.namespace) if name else None


def _resolve_actor(name: str, namespace: str | None, what: str) -> Any:
    """The handle of actor `name`, a producer or a worker, to pull from."""
    import ray

    try:
        actor = ray.get_actor(name, namespace=namespace)
    except ValueError as e:
        raise RuntimeError(
            f"Sharded RDT: no {what} actor {name!r} in namespace {namespace!r}."
        ) from e
    # A handle resolved by name does not carry the class metadata that
    # enables tensor transport, so Ray would refuse the pull.
    actor._ray_enable_tensor_transport = True
    return actor


def serving_worker(worker_cls: type) -> Any:
    """`worker_cls` as a Ray actor class whose workers can also serve buckets
    to other deployments, on threads apart from the executor's own."""
    import ray

    return ray.remote(concurrency_groups={_SERVE_GROUP: _SERVE_THREADS})(
        _serving_worker_cls(worker_cls)
    )


class ShardedRDTWeightTransferEngine(
    ShardedWeightTransferEngine[
        ShardedRDTWeightTransferInitInfo,
        ShardedRDTWeightTransferUpdateInfo,
    ]
):
    """Pull-based RDT/NIXL backend that moves only the boxes each worker's
    load plan needs. Requires direct reload (`VLLM_RELOAD_MODE` auto or direct),
    `distributed_executor_backend="ray"` and `nixl`.
    """

    init_info_cls = ShardedRDTWeightTransferInitInfo
    update_info_cls = ShardedRDTWeightTransferUpdateInfo
    backend_label = "Sharded RDT"
    _api: RDTConsumerAPI

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        server = _RDTWorkerServer()
        super().__init__(
            config,
            vllm_config,
            device,
            model,
            api=RDTConsumerAPI(server),
            server=server,
        )
        backend = vllm_config.parallel_config.distributed_executor_backend
        # A custom Executor subclass is a deliberate override we cannot judge.
        if isinstance(backend, str) and backend != "ray":
            raise ValueError(
                "The 'sharded_rdt' weight transfer backend requires "
                f"distributed_executor_backend='ray', got {backend!r}: the "
                "workers must be Ray actors with tensor transport."
            )

    def init_transfer_engine(self, init_info: ShardedRDTWeightTransferInitInfo) -> None:
        super().init_transfer_engine(init_info)
        if self._retransmit and self._num_buffers > _MAX_READER_BUFFERS:
            raise ValueError(
                f"Sharded RDT: with inference re-transmit a worker serves at "
                f"most {_MAX_READER_BUFFERS} pulls in flight per reader, got "
                f"num_buffers={self._num_buffers}."
            )


def _resolve_producers(init_info: ShardedRDTWeightTransferInitInfo) -> list[Any]:
    """Producer actor handles, by trainer rank."""
    try:
        import ray  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "The 'sharded_rdt' weight transfer backend requires Ray."
        ) from e
    if not init_info.trainer_actor_names:
        raise RuntimeError("Sharded RDT: init_info.trainer_actor_names is empty.")
    return [
        _resolve_actor(name, init_info.trainer_actor_namespace, "producer")
        for name in init_info.trainer_actor_names
    ]
