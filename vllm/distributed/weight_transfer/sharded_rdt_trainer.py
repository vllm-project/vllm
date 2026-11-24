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

from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
)
from vllm.distributed.weight_transfer.packed_tensor import dtype_name
from vllm.distributed.weight_transfer.sharded_common import (
    DEFAULT_BUFFER_BYTES,
    DEFAULT_NUM_BUFFERS,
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

logger = init_logger(__name__)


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

    def shutdown(self) -> None:
        if self._server is None:
            return
        with contextlib.suppress(Exception):
            ray.get(self._server.shutdown.remote())
            ray.kill(self._server)
        self._server = None
        self._inflight.clear()
