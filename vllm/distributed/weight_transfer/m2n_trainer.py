# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Trainer-side weight transfer engine for the NCCL M2N backend.

Symmetric to `M2NWeightTransferEngine` but in the training process. Every
trainer rank joins the shared communicator and runs every reshard, sending its
own local shard; only rank 0 touches the inference control plane.

Workers join the communicator during init and run reshard from inside
`update_weights`, so those two RPCs overlap with work on this side. Both run on
a helper thread and are joined afterwards, which keeps that overlap inside the
engine -- where the `TrainerWeightTransferEngine` contract puts it -- rather than
in every caller.
"""

import socket
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import torch

from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
)
from vllm.distributed.weight_transfer.m2n_common import (
    M2N_WIRE_SCHEMA_VERSION,
    M2NMesh,
    M2NParamMeta,
    M2NTransferRoute,
    M2NWireParam,
    Placements,
    agree_destination_placements,
    build_m2n_transfer_routes,
    candidate_placements,
    check_communicator_init_agreement,
    check_complete_plan_agreement,
    check_data_plane_agreement,
    check_multi_communicator_launch_order,
    check_runtime_ready_agreement,
    check_source_plan_agreement,
    check_transferable,
    create_m2n_communicator,
    expected_local_shape,
    import_m2n,
    m2n_param_meta,
    prepare_m2n_local_runtime,
    resolve_layout,
    source_plan_digest,
    to_mesh,
    to_placements,
)
from vllm.distributed.weight_transfer.nccl_common import (
    decode_nccl_unique_id,
    stateless_init_metadata_group,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.distributed.utils import StatelessProcessGroup

logger = init_logger(__name__)

__all__ = ["M2NTrainerInitInfo", "M2NTrainerWeightTransferEngine"]


@dataclass(kw_only=True)
class M2NTrainerInitInfo(TrainerInitInfo):
    """Trainer-side init info for nccl_m2n.

    `rank` (from `TrainerInitInfo`) is this trainer process's global metadata
    rank. Each transfer route maps participating trainer ranks into its own
    communicator-local source order. Rank 0 drives the control plane.
    """

    backend: ClassVar[str] = "nccl_m2n"

    master_address: str
    master_port: int
    world_size: int
    """Trainer ranks + all inference workers."""
    num_trainer_ranks: int = 1
    dst_mesh_dims: tuple[int, int] | None = None
    """Inference mesh (axis 0 replicates, axis 1 shards), common to every
    parameter; defaults to `(num_workers, 1)`."""
    nccl_unique_id_b64: str | None = field(default=None, repr=False)
    """Optional UID for the NCCL data plane; TCP remains the metadata plane."""
    nccl_unique_ids_b64: list[str] | None = field(default=None, repr=False)
    """Optional UIDs in canonical transfer-route order."""
    max_cta: int | None = None
    listen_socket: socket.socket | None = field(default=None, repr=False, compare=False)
    """Optional rank-zero TCPStore reservation; never sent to workers."""

    @property
    def destination_mesh_dims(self) -> tuple[int, int]:
        """`dst_mesh_dims`, or a flat mesh over every inference worker."""
        if self.dst_mesh_dims is not None:
            return cast(tuple[int, int], tuple(self.dst_mesh_dims))
        return (self.world_size - self.num_trainer_ranks, 1)

    def __post_init__(self) -> None:
        """Reject rank counts or destination meshes that cannot form a group."""
        if not isinstance(self.master_address, str) or not self.master_address:
            raise ValueError("`master_address` must name the metadata rendezvous")
        if (
            not isinstance(self.master_port, int)
            or isinstance(self.master_port, bool)
            or not 0 < self.master_port < 65536
        ):
            raise ValueError("`master_port` must be a valid metadata port")
        if not 0 < self.num_trainer_ranks < self.world_size:
            raise ValueError(
                f"`num_trainer_ranks` ({self.num_trainer_ranks}) must leave at "
                f"least one worker in world_size {self.world_size}"
            )
        num_workers = self.world_size - self.num_trainer_ranks
        if self.dst_mesh_dims is not None:
            dims = tuple(self.dst_mesh_dims)
            try:
                mesh = M2NMesh(cast(tuple[int, int], dims), self.num_trainer_ranks)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid `dst_mesh_dims` {dims}: {exc}") from exc
            if mesh.size != num_workers:
                raise ValueError(
                    f"`dst_mesh_dims` {dims} must be two dims covering the "
                    f"{num_workers} inference workers"
                )
        if not 0 <= self.rank < self.num_trainer_ranks:
            raise ValueError(
                f"trainer `rank` ({self.rank}) must be below "
                f"`num_trainer_ranks` ({self.num_trainer_ranks})"
            )
        if self.listen_socket is not None:
            if self.rank != 0:
                raise ValueError("only trainer rank zero may reserve the TCPStore")
            if not isinstance(self.listen_socket, socket.socket):
                raise TypeError("listen_socket must be a socket.socket")
            if self.listen_socket.fileno() < 0:
                raise ValueError("listen_socket is already closed")
        if self.nccl_unique_id_b64 is not None and self.nccl_unique_ids_b64 is not None:
            raise ValueError(
                "pass `nccl_unique_id_b64` or `nccl_unique_ids_b64`, not both"
            )
        if self.nccl_unique_ids_b64 is not None:
            if (
                not isinstance(self.nccl_unique_ids_b64, list)
                or not self.nccl_unique_ids_b64
            ):
                raise ValueError("`nccl_unique_ids_b64` must be a non-empty list")
            if any(
                not isinstance(value, str) or not value
                for value in self.nccl_unique_ids_b64
            ):
                raise ValueError(
                    "every entry in `nccl_unique_ids_b64` must be a non-empty string"
                )

    @property
    def nccl_unique_id_bytes(self) -> bytes | None:
        if self.nccl_unique_id_b64 is None:
            return None
        return decode_nccl_unique_id(
            master_address=None,
            master_port=None,
            nccl_unique_id_b64=self.nccl_unique_id_b64,
            ctx="M2NTrainerInitInfo data plane",
        )

    def data_plane_unique_ids(self, num_routes: int) -> tuple[bytes | None, ...]:
        """Decode one optional pre-shared NCCL UID per canonical route."""
        if (
            not isinstance(num_routes, int)
            or isinstance(num_routes, bool)
            or num_routes <= 0
        ):
            raise ValueError("nccl_m2n needs at least one transfer route")
        if self.nccl_unique_ids_b64 is not None:
            if len(self.nccl_unique_ids_b64) != num_routes:
                raise ValueError(
                    f"`nccl_unique_ids_b64` has {len(self.nccl_unique_ids_b64)} "
                    f"entries, expected {num_routes} transfer routes"
                )
            return tuple(
                decode_nccl_unique_id(
                    master_address=None,
                    master_port=None,
                    nccl_unique_id_b64=value,
                    ctx=f"M2NTrainerInitInfo data plane route {route_index}",
                )
                for route_index, value in enumerate(self.nccl_unique_ids_b64)
            )
        unique_id = self.nccl_unique_id_bytes
        if unique_id is not None:
            if num_routes != 1:
                raise ValueError(
                    "singular `nccl_unique_id_b64` is valid only for one transfer "
                    "route; pass `nccl_unique_ids_b64` for pipeline groups"
                )
            return (unique_id,)
        return (None,) * num_routes


class M2NTrainerWeightTransferEngine(TrainerWeightTransferEngine[M2NTrainerInitInfo]):
    """Trainer-side engine: sends every rank's local shard, once per parameter.

    Called on every trainer rank. Each rank joins its owning route; only
    rank 0 touches the control plane. The source's `iter_local()`
    supplies each rank's owned shards in metadata order. Disjoint owner groups
    use independent transfer routes.
    """

    init_info_cls = M2NTrainerInitInfo

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource,
        is_sender: bool,
        rank: int = 0,
    ) -> None:
        """Hold the client and source; `trainer_init` fills in the group."""
        super().__init__(client=client, source=source, is_sender=is_sender, rank=rank)
        self._routes: tuple[M2NTransferRoute, ...] = ()
        self._route_communicators: dict[int, Any] = {}
        self._route_streams: dict[int, torch.cuda.Stream] = {}
        self._trainer_rank = rank
        self.group: Any = None
        self._m2n: Any = None
        self._handle: Any = None
        self._metas: list[M2NParamMeta] = []
        self._wire_params: list[M2NWireParam] = []
        self._source_digest = ""
        self._dst_mesh: M2NMesh | None = None
        self._dst_placements: list[Placements | None] | None = None
        self._metadata_group: StatelessProcessGroup | None = None
        self._num_trainer_ranks = 0

    @classmethod
    def trainer_init(
        cls,
        init_info: M2NTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        """Build the engine on every trainer rank, rendezvous with the workers,
        and run the initial sync that agrees destination placements. Rank 0 also
        drives the worker control plane."""
        if source is None:
            raise ValueError(
                "nccl_m2n trainer weight transfer requires a WeightSource."
            )
        engine = cls(
            client=client,
            source=source,
            is_sender=init_info.is_sender,
            rank=init_info.rank,
        )
        engine._initialize(init_info, source)
        try:
            engine.send_weights()
        except BaseException:
            try:
                engine.shutdown()
            except BaseException:
                logger.exception("failed to clean up nccl_m2n after initial sync")
            raise
        return engine

    def _initialize(
        self,
        init_info: M2NTrainerInitInfo,
        source: WeightSource,
    ) -> None:
        """Run source validation, metadata agreement, and NCCL rendezvous."""
        self._num_trainer_ranks = init_info.num_trainer_ranks
        self._trainer_rank = init_info.rank
        local_source_error: str | None = None
        try:
            if not source.implements_iter_local():
                raise TypeError(
                    "nccl_m2n sends each rank's local shard, but "
                    f"{type(source).__name__} does not implement iter_local()"
                )
            self._m2n = import_m2n()
            self._prepare_source_plan(source, init_info.num_trainer_ranks)
        except Exception as exc:
            local_source_error = f"{type(exc).__name__}: {exc}"
            self._metas = []
            self._wire_params = []
            self._source_digest = source_plan_digest([])

        executor: ThreadPoolExecutor | None = None
        init_future: Future[None] | None = None
        if self.is_sender:
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="m2n-weight-sync"
            )
            init_future = executor.submit(
                self.client.init_weight_transfer_engine,
                self._worker_init_info(init_info),
            )
        metadata_group: StatelessProcessGroup | None = None
        handle = None
        route_communicators: dict[int, Any] = {}
        route_streams: dict[int, torch.cuda.Stream] = {}
        try:
            reservation = init_info.listen_socket
            try:
                metadata_group = stateless_init_metadata_group(
                    init_info.master_address,
                    init_info.master_port,
                    init_info.rank,
                    init_info.world_size,
                    listen_socket=reservation,
                )
            finally:
                init_info.listen_socket = None
                if reservation is not None:
                    reservation.close()
            plan_digest = check_source_plan_agreement(
                metadata_group,
                self._wire_params,
                expected_digest=self._source_digest,
                local_error=local_source_error,
            )

            self._dst_mesh = M2NMesh(
                init_info.destination_mesh_dims, init_info.num_trainer_ranks
            )
            self._routes = build_m2n_transfer_routes(
                self._wire_params,
                num_trainer_ranks=init_info.num_trainer_ranks,
                world_size=init_info.world_size,
                dst_mesh_dims=init_info.destination_mesh_dims,
            )
            unique_ids: tuple[bytes | None, ...] = (None,) * len(self._routes)
            data_plane_error: str | None = None
            try:
                unique_ids = init_info.data_plane_unique_ids(len(self._routes))
                check_multi_communicator_launch_order(len(self._routes))
            except Exception as exc:
                data_plane_error = f"{type(exc).__name__}: {exc}"
            check_data_plane_agreement(
                metadata_group,
                unique_ids,
                data_plane_error,
                routes=self._routes,
            )

            participates = any(
                init_info.rank in route.source_ranks for route in self._routes
            )
            runtime_error: str | None = None
            nccl = None
            device = None
            if participates:
                try:
                    nccl, device, handle = prepare_m2n_local_runtime(
                        self._m2n, init_info.max_cta
                    )
                except Exception as exc:
                    runtime_error = f"{type(exc).__name__}: {exc}"
            check_runtime_ready_agreement(metadata_group, runtime_error)
            if participates:
                assert nccl is not None and device is not None and handle is not None

            # Every metadata rank bootstraps the fixed communicator list in
            # canonical order. Members initialize each communicator, then all
            # ranks report the complete ordered result once below.
            communicator_errors: list[str | None] = []
            for route_index, (route, unique_id) in enumerate(
                zip(self._routes, unique_ids, strict=True)
            ):
                route_error: str | None = None
                communicator = None
                try:
                    communicator = create_m2n_communicator(
                        nccl,
                        metadata_group,
                        unique_id,
                        members=route.members,
                    )
                    participates = metadata_group.rank in route.members
                    if participates != (communicator is not None):
                        raise RuntimeError(
                            f"transfer route {route_index} communicator membership "
                            "does not match its agreed rank list"
                        )
                    if communicator is not None:
                        assert device is not None
                        route_communicators[route_index] = communicator
                        route_streams[route_index] = torch.cuda.Stream(device=device)
                except Exception as exc:
                    route_error = f"{type(exc).__name__}: {exc}"
                communicator_errors.append(route_error)
            check_communicator_init_agreement(
                metadata_group,
                communicator_errors,
            )

            self._sync_trainer_init_outcome(metadata_group, init_future)
            logger.info(
                "nccl_m2n trainer ready: %d parameters, %d transfer routes, "
                "trainer ranks [0, %d), inference ranks [%d, %d)",
                len(self._metas),
                len(self._routes),
                init_info.num_trainer_ranks,
                init_info.num_trainer_ranks,
                init_info.world_size,
            )
            logger.info("nccl_m2n source plan digest: %s", plan_digest)
        except BaseException:
            self._metadata_group = None
            self._dst_placements = None
            self._dst_mesh = None
            self._routes = ()
            self._route_streams = {}
            for communicator in reversed(tuple(route_communicators.values())):
                try:
                    communicator.abort()
                except BaseException:
                    logger.exception(
                        "failed to abort partially initialized nccl_m2n communicator"
                    )
            route_communicators.clear()
            if handle is not None:
                try:
                    handle.destroy()
                except BaseException:
                    logger.exception(
                        "failed to destroy partially initialized nccl_m2n handle"
                    )
            raise
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)

        self._metadata_group = metadata_group
        self._handle = handle
        self._route_communicators = route_communicators
        self._route_streams = route_streams
        # Compatibility alias for the legacy single-communicator surface.
        self.group = next(iter(route_communicators.values()), None)

    def _sync_trainer_init_outcome(
        self,
        metadata_group: "StatelessProcessGroup",
        init_future: Future[None] | None,
    ) -> None:
        """Require every trainer to observe rank zero's worker-init result."""
        self._metadata_group = metadata_group
        if not self.is_sender:
            error, _, _ = self._receive_outcome()
            if error is not None:
                raise RuntimeError(
                    "nccl_m2n worker initialization failed on trainer rank zero: "
                    + error
                )
            return
        assert init_future is not None
        try:
            init_future.result()
        except BaseException as exc:
            self._publish_outcome(exc, requires_reinit=True)
            raise
        self._publish_outcome(None)

    def _worker_init_info(self, init_info: M2NTrainerInitInfo) -> dict[str, Any]:
        """Handshake payload: rendezvous, both meshes, and the transfer plan."""
        payload: dict[str, Any] = {
            "schema_version": M2N_WIRE_SCHEMA_VERSION,
            "master_address": init_info.master_address,
            "master_port": init_info.master_port,
            "nccl_unique_id_b64": init_info.nccl_unique_id_b64,
            "nccl_unique_ids_b64": init_info.nccl_unique_ids_b64,
            "rank_offset": init_info.num_trainer_ranks,
            "world_size": init_info.world_size,
            "dst_mesh_dims": list(init_info.destination_mesh_dims),
            "source_digest": self._source_digest,
            "params": [param.to_dict() for param in self._wire_params],
            "max_cta": init_info.max_cta,
        }
        return {key: value for key, value in payload.items() if value is not None}

    def _prepare_source_plan(
        self, source: WeightSource, num_trainer_ranks: int
    ) -> None:
        """Build and validate this rank's immutable source plan."""
        self._metas = [
            m2n_param_meta(meta, num_trainer_ranks) for meta in source.metadata
        ]
        names: set[str] = set()
        for meta in self._metas:
            if meta.name in names:
                raise ValueError(
                    "nccl_m2n source metadata contains duplicate parameter "
                    f"'{meta.name}'"
                )
            names.add(meta.name)
            check_transferable(meta.name, meta.dtype, meta.shape)
            expected_local_shape(meta)
        self._wire_params = [
            M2NWireParam(
                name=meta.name,
                dtype_name=str(meta.dtype).split(".")[-1],
                shape=meta.shape,
                src_mesh_dims=meta.source_layout.mesh.dims,
                src_placements=meta.source_layout.placements,
                owners=(
                    None
                    if source_meta.owners == tuple(range(num_trainer_ranks))
                    else source_meta.owners
                ),
            )
            for meta, source_meta in zip(self._metas, source.metadata)
        ]
        self._source_digest = source_plan_digest(self._wire_params)

    def send_weights(self) -> None:
        """Drive one update, replaying it once after a finish failure."""
        participates = any(
            self._trainer_rank in route.source_ranks for route in self._routes
        )
        if not self._routes or (participates and self._handle is None):
            raise RuntimeError("nccl_m2n trainer engine is not initialized")
        if self._send_weight_round(retry_finish=True):
            self._send_weight_round(retry_finish=False)

    def _send_weight_round(self, *, retry_finish: bool) -> bool:
        """Run one complete update attempt; return whether to replay it."""
        if not self.is_sender:
            return self._follow_weight_round()
        peers = range(1, self._num_trainer_ranks)
        dispatched = transferred = False
        reported: set[int] = set()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="m2n-sync")
        try:
            self.client.start_weight_update()
            update = executor.submit(
                self.client.update_weights, {"names": [m.name for m in self._metas]}
            )
            # Surface an immediate worker-side rejection before trainers send.
            if update.done():
                update.result()
            dispatched = True
            self._publish(None)
            self._send()
            # Learn about other trainers' failures before waiting on workers,
            # which a failed route can block.
            for rank in peers:
                error = self._recv(rank)
                reported.add(rank)
                if error is not None:
                    raise RuntimeError(f"trainer rank {rank} failed to send: {error}")
            update.result()
            transferred = True
            self.client.finish_weight_update()
        except BaseException as exc:
            requires_reinit = dispatched and not transferred
            retry = transferred and retry_finish
            if requires_reinit:
                self._abort_data_plane()
            try:
                if not dispatched:
                    self._publish(exc)
                else:
                    # Consume pending send results so the next round stays aligned.
                    for rank in set(peers) - reported:
                        self._recv(rank)
                self._publish_outcome(exc, requires_reinit, retry)
            except BaseException:
                self._abort_data_plane()
                retry = False
                logger.exception("failed to publish nccl_m2n round failure")
            if retry:
                return True
            raise
        else:
            self._publish_outcome(None)
            return False
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _follow_weight_round(self) -> bool:
        """Non-sender side of `_send_weight_round`."""
        failure: BaseException | None = None
        try:
            dispatch_error = self._recv(0)
            if dispatch_error is None:
                try:
                    self._send()
                except BaseException as exc:
                    failure = exc
                self._send_obj(
                    None if failure is None else f"{type(failure).__name__}: {failure}"
                )
            error, requires_reinit, retry = self._receive_outcome()
        except BaseException as exc:
            self._abort_data_plane()
            if failure is None:
                raise
            raise failure from exc
        if requires_reinit:
            self._abort_data_plane()
        if failure is not None:
            raise failure
        if error is not None and not retry:
            raise RuntimeError(f"nccl_m2n update failed on trainer rank zero: {error}")
        return retry

    def _publish(self, message: Any) -> None:
        """Send one rank-zero message to every other trainer."""
        if isinstance(message, BaseException):
            message = f"{type(message).__name__}: {message}"
        assert self._metadata_group is not None
        for rank in range(1, self._num_trainer_ranks):
            self._metadata_group.send_obj(message, rank)

    def _publish_outcome(
        self,
        failure: BaseException | None,
        requires_reinit: bool = False,
        retry: bool = False,
    ) -> None:
        """Publish a round or init outcome and wait until every trainer read it,
        which keeps rank zero's TCPStore alive."""
        if self._num_trainer_ranks <= 1:
            return
        error = None if failure is None else f"{type(failure).__name__}: {failure}"
        self._publish((error, requires_reinit, retry))
        for rank in range(1, self._num_trainer_ranks):
            if self._recv(rank) != "outcome_ack":
                raise RuntimeError(f"trainer rank {rank} sent an invalid outcome ack")

    def _receive_outcome(self) -> tuple[str | None, bool, bool]:
        """Receive and acknowledge rank zero's `(error, requires_reinit, retry)`."""
        outcome = self._recv(0)
        self._send_obj("outcome_ack")
        return outcome

    def _send_obj(self, message: Any) -> None:
        assert self._metadata_group is not None
        self._metadata_group.send_obj(message, 0)

    def _recv(self, rank: int) -> Any:
        assert self._metadata_group is not None
        return self._metadata_group.recv_obj(rank)

    def _agree_destination_plan(self) -> list[Placements | None]:
        """Join the workers' first-update placement and complete-plan agreement."""
        assert self._metadata_group is not None and self._dst_mesh is not None
        candidates = [
            candidate_placements(meta, self._dst_mesh) for meta in self._metas
        ]
        placements = agree_destination_placements(
            self._metadata_group, self._metas, self._dst_mesh, candidates
        )
        check_complete_plan_agreement(
            self._metadata_group, self._source_digest, self._dst_mesh, placements
        )
        return placements

    def _send(self) -> None:
        """Consume this trainer's owned shards on its canonical route stream."""
        assert self.source is not None
        if self._dst_placements is None:
            self._dst_placements = self._agree_destination_plan()
        route_index = next(
            (
                index
                for index, route in enumerate(self._routes)
                if self._trainer_rank in route.source_ranks
            ),
            None,
        )
        if route_index is None:
            return
        route = self._routes[route_index]
        m2n = self._m2n
        try:
            communicator = self._route_communicators[route_index]
            stream = self._route_streams[route_index]
            # Optimizer work may have used another stream.
            torch.accelerator.synchronize(torch.accelerator.current_device_index())
            with torch.cuda.stream(stream):
                iterator = iter(self.source.iter_local())
                for index in route.param_indices:
                    meta = self._metas[index]
                    try:
                        name, shard = next(iterator)
                    except StopIteration as exc:
                        raise RuntimeError(
                            "weight source yielded too few parameters: "
                            f"parameter {meta.name!r} is missing"
                        ) from exc
                    if name != meta.name:
                        raise RuntimeError(
                            f"weight source yielded {name!r}, expected {meta.name!r}"
                        )
                    local_shape = expected_local_shape(meta)
                    if shard.dtype != meta.dtype or tuple(shard.shape) != local_shape:
                        raise ValueError(
                            f"parameter {name!r} source returned {shard.dtype} "
                            f"{tuple(shard.shape)}, expected "
                            f"{meta.dtype} {local_shape}"
                        )
                    src_mesh, src_placements = resolve_layout(
                        meta.source_layout.mesh, meta.source_layout.placements
                    )
                    dst_mesh, dst_placements = resolve_layout(
                        route.dst_mesh, self._dst_placements[index]
                    )
                    m2n.reshard(
                        shard,
                        None,
                        communicator,
                        stream,
                        src_mesh=to_mesh(m2n, src_mesh),
                        src_placements=to_placements(m2n, src_placements),
                        dst_mesh=to_mesh(m2n, dst_mesh),
                        dst_placements=to_placements(m2n, dst_placements),
                        handle=self._handle,
                    )
                    shard.record_stream(stream)
                try:
                    name, _ = next(iterator)
                except StopIteration:
                    pass
                else:
                    raise RuntimeError(f"source yielded more parameters: {name!r}")
            stream.synchronize()
        except BaseException:
            self._abort_data_plane()
            raise

    def _abort_data_plane(self) -> None:
        """Abort every local communicator without waiting on CUDA streams."""
        handle, self._handle = self._handle, None
        legacy_group, self.group = self.group, None
        communicators = list(self._route_communicators.values())
        if legacy_group is not None and all(
            legacy_group is not communicator for communicator in communicators
        ):
            communicators.append(legacy_group)
        self._route_communicators = {}
        streams, self._route_streams = self._route_streams, {}
        self._routes = ()

        for communicator in reversed(communicators):
            try:
                communicator.abort()
            except BaseException:
                logger.exception("failed to abort nccl_m2n communicator")
        if handle is not None:
            try:
                handle.destroy()
            except BaseException:
                logger.exception("failed to destroy nccl_m2n handle")
        self._dst_placements = None
        self._dst_mesh = None
        self._m2n = None
        # Keep stream wrappers alive until communicator abort and handle
        # destruction have completed.
        del streams

    def shutdown(self) -> None:
        """Finish pending GPU work and release M2N communication state."""
        handle, self._handle = self._handle, None
        legacy_group, self.group = self.group, None
        communicators = list(self._route_communicators.values())
        if legacy_group is not None and all(
            legacy_group is not communicator for communicator in communicators
        ):
            communicators.append(legacy_group)
        self._route_communicators = {}
        streams, self._route_streams = self._route_streams, {}
        self._routes = ()
        self._metadata_group = None
        self._dst_placements = None
        self._dst_mesh = None
        self._m2n = None

        first_error: BaseException | None = None

        def attempt(action: Any, message: str) -> None:
            nonlocal first_error
            try:
                action()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                logger.exception(message)

        if handle is not None or communicators:
            attempt(torch.accelerator.synchronize, "failed to synchronize nccl_m2n")
        if handle is not None:
            attempt(handle.destroy, "failed to destroy nccl_m2n handle")
        for communicator in reversed(communicators):
            attempt(
                communicator.abort,
                "failed to abort nccl_m2n communicator",
            )
        # Keep stream wrappers alive through communicator cleanup.
        del streams
        if first_error is not None:
            raise first_error
