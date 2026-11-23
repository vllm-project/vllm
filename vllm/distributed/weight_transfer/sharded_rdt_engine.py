# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sharded Ray Direct Transport (RDT) weight transfer engine (consumer side).

The RDT transport of `sharded_engine`: each pull is a Ray actor call that
lands, over NIXL, in a slot of the worker's receive arena.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_BUFFER_BYTES,
    DEFAULT_NUM_BUFFERS,
    WireBucket,
)
from vllm.distributed.weight_transfer.sharded_engine import (
    ShardedWeightTransferEngine,
    _Bucket,
    _PullHooks,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# `register_nixl_memory`, `set_target_for_ref` and concurrent `ray.get` on
# lists, all in Ray 2.56.
RDT_MIN_RAY_VERSION = "2.56.0"


def check_ray_rdt_version() -> None:
    """Refuse an installed Ray older than `RDT_MIN_RAY_VERSION`, which would
    otherwise fail deep in the first pull.

    Raises:
        ValueError: the installed Ray is too old.

    """
    import importlib.metadata

    from packaging import version

    current = version.parse(importlib.metadata.version("ray"))
    if current < version.parse(RDT_MIN_RAY_VERSION):
        raise ValueError(
            f"The 'sharded_rdt' weight transfer backend requires Ray >= "
            f"{RDT_MIN_RAY_VERSION}; found {current}. "
            f"Run `pip install -U 'ray>={RDT_MIN_RAY_VERSION}'`."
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
class ShardedRDTWeightTransferInitInfo(WeightTransferInitInfo):
    """Initialization info for the sharded RDT backend, built by the trainer
    (`ShardedRDTTrainerWeightTransferEngine`)."""

    trainer_actor_names: list[str] = field(default_factory=list)
    """Producer actor names, ordered by trainer rank."""

    trainer_actor_namespace: str | None = None
    """Ray namespace the producer actors live in."""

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


@dataclass
class ShardedRDTWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Update info for the sharded RDT backend."""

    sync_idx: int = 0
    """The trainer's count of this sync; producers serve a pull only in the
    sync it names."""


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

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        backend = vllm_config.parallel_config.distributed_executor_backend
        # A custom Executor subclass is a deliberate override we cannot judge.
        if isinstance(backend, str) and backend != "ray":
            raise ValueError(
                "The 'sharded_rdt' weight transfer backend requires "
                f"distributed_executor_backend='ray', got {backend!r}: the "
                "workers must be Ray actors with tensor transport."
            )

    def _check_transport(self) -> None:
        check_ray_rdt_version()

    def _num_producers(self, init_info: ShardedRDTWeightTransferInitInfo) -> int:
        return len(init_info.trainer_actor_names)

    def _connect(self, init_info: ShardedRDTWeightTransferInitInfo) -> list[Any]:
        return _resolve_producers(init_info)

    def _pull_hooks(self) -> _PullHooks:
        return self._ray_hooks()

    def _pin(self, arena: torch.Tensor) -> None:
        register_nixl_memory(arena)

    def _unpin(self, arena: torch.Tensor) -> None:
        deregister_nixl_memory(arena)

    def _ray_hooks(self) -> _PullHooks:
        import ray
        from ray.experimental import set_target_for_ref

        consumer_id, producers = self._consumer_id, self._producers

        def issue(bucket: _Bucket, sync_idx: int, target: torch.Tensor) -> Any:
            ref = producers[bucket.producer].bucket.remote(
                consumer_id, bucket.seq, sync_idx
            )
            # A slice of the pinned arena, so Ray registers nothing per pull.
            # Ray limitation: it holds a target only weakly; the plan keeps
            # every target alive.
            set_target_for_ref(ref, [target])
            return ref

        def wait(refs: list[Any]) -> list[Any]:
            # a pull lands in its slot only in `get`
            ready, rest = ray.wait(refs, num_returns=1, fetch_local=False)
            if rest:
                ready += ray.wait(
                    rest, num_returns=len(rest), timeout=0, fetch_local=False
                )[0]
            return ready

        def get(refs: list[Any], targets: list[torch.Tensor]) -> None:
            for tensors, target in zip(ray.get(refs), targets, strict=True):
                # Ray limitation: it receives into a buffer of its own,
                # silently, when it cannot use the target.
                if len(tensors) != 1 or tensors[0].data_ptr() != target.data_ptr():
                    raise RuntimeError(
                        "Sharded RDT: a pull did not land in its receive slot"
                    )

        def register(per_producer: list[list[WireBucket]]) -> None:
            ray.get(
                [
                    actor.register_consumer.remote(consumer_id, buckets)
                    for actor, buckets in zip(producers, per_producer)
                ]
            )

        return _PullHooks(issue=issue, wait=wait, get=get, register=register)


def _resolve_producers(init_info: ShardedRDTWeightTransferInitInfo) -> list[Any]:
    """Producer actor handles, by trainer rank."""
    try:
        import ray
    except ImportError as e:
        raise RuntimeError(
            "The 'sharded_rdt' weight transfer backend requires Ray."
        ) from e
    if not init_info.trainer_actor_names:
        raise RuntimeError("Sharded RDT: init_info.trainer_actor_names is empty.")
    actors = []
    for name in init_info.trainer_actor_names:
        try:
            actor = ray.get_actor(name, namespace=init_info.trainer_actor_namespace)
        except ValueError as e:
            raise RuntimeError(
                f"Sharded RDT: no producer actor {name!r} in namespace "
                f"{init_info.trainer_actor_namespace!r}."
            ) from e
        # A handle resolved by name does not carry the class metadata that
        # enables tensor transport, so Ray would refuse the pull; the producer
        # is always created with it (see the trainer's `_spawn_server`).
        actor._ray_enable_tensor_transport = True
        actors.append(actor)
    return actors
