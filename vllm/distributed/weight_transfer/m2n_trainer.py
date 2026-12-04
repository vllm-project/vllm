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
from collections.abc import Mapping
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
    M2NTransferWave,
    M2NWireParam,
    Placements,
    agree_destination_placements,
    agree_m2n_transfer_waves,
    build_m2n_param_routes,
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

_FINISH_RETRY_LIMIT = 1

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
        self._param_routes: tuple[int, ...] = ()
        self._transfer_waves: tuple[M2NTransferWave, ...] = ()
        self._route_communicators: dict[int, Any] = {}
        self._route_streams: dict[int, torch.cuda.Stream] = {}
        self._trainer_rank = rank
        self._round_id = 0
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
            self._param_routes = build_m2n_param_routes(self._routes, len(self._metas))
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
            self._param_routes = ()
            self._transfer_waves = ()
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
        if self.is_sender:
            if init_future is None:
                raise RuntimeError("trainer rank zero is missing its worker-init RPC")
            failure: BaseException | None = None
            try:
                init_future.result()
            except BaseException as exc:
                failure = exc
            self._publish_round_control(
                "trainer_init_outcome",
                failure,
                requires_reinit=failure is not None,
                retry_update=False,
            )
            if failure is not None:
                raise failure
            return

        error, _, _ = self._receive_round_control("trainer_init_outcome")
        if error is not None:
            raise RuntimeError(
                "nccl_m2n worker initialization failed on trainer rank zero: " + error
            )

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
        """Drive one update, replaying it once after a reset finish failure."""
        participates = any(
            self._trainer_rank in route.source_ranks for route in self._routes
        )
        if not self._routes or (participates and self._handle is None):
            raise RuntimeError("nccl_m2n trainer engine is not initialized")

        for attempt in range(_FINISH_RETRY_LIMIT + 1):
            if not self._send_weight_round(retry_finish=attempt < _FINISH_RETRY_LIMIT):
                return
        raise AssertionError("unreachable nccl_m2n finish retry state")

    def _send_weight_round(self, *, retry_finish: bool) -> bool:
        """Run one complete update attempt; return whether to replay it."""
        if not self.is_sender:
            failure: BaseException | None = None
            retry_update = False
            try:
                error, requires_reinit = self._receive_round_dispatch()
            except BaseException as exc:
                failure = exc
                self._abort_data_plane()
            else:
                if requires_reinit:
                    self._abort_data_plane()
                if error is not None:
                    failure = RuntimeError(
                        "nccl_m2n worker update was not dispatched: " + error
                    )
            if failure is None:
                try:
                    self._send()
                except BaseException as exc:
                    failure = exc
                try:
                    self._send_round_reply(
                        "round_send",
                        None
                        if failure is None
                        else f"{type(failure).__name__}: {failure}",
                    )
                except BaseException as exc:
                    self._abort_data_plane()
                    if failure is None:
                        failure = exc
            try:
                error, requires_reinit, retry_update = self._receive_round_outcome()
            except BaseException as exc:
                self._abort_data_plane()
                if failure is None:
                    failure = exc
                else:
                    logger.exception(
                        "failed to consume nccl_m2n round outcome after local failure"
                    )
            else:
                if requires_reinit:
                    self._abort_data_plane()
                if error is not None and failure is None and not retry_update:
                    failure = RuntimeError(
                        "nccl_m2n worker update failed on trainer rank zero: " + error
                    )
            finally:
                self._round_id += 1
            if failure is not None:
                raise failure
            return retry_update

        executor: ThreadPoolExecutor | None = None
        dispatch_attempted = False
        transfer_completed = False
        try:
            self.client.start_weight_update()
            executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="m2n-weight-sync"
            )
            update = executor.submit(
                self.client.update_weights,
                {"names": [m.name for m in self._metas]},
            )
            # Surface an immediate worker-side rejection before trainers
            # enter the collective sequence.
            if update.done():
                update.result()
            dispatch_attempted = True
            self._publish_round_dispatch(None)
            self._send()
            update.result()
            try:
                self._check_trainer_send_results()
            except BaseException:
                # Workers received the full manifest and still have an open reload.
                try:
                    self.client.finish_weight_update()
                except BaseException:
                    logger.exception("failed to finish nccl_m2n after trainer error")
                raise
            transfer_completed = True
            self.client.finish_weight_update()
        except BaseException as exc:
            requires_reinit = dispatch_attempted and not transfer_completed
            retry_update = transfer_completed and retry_finish
            if requires_reinit:
                self._abort_data_plane()
            if not dispatch_attempted:
                try:
                    dispatch_attempted = True
                    self._publish_round_dispatch(exc, requires_reinit=False)
                except BaseException:
                    self._abort_data_plane()
                    requires_reinit = True
                    logger.exception(
                        "failed to publish nccl_m2n round dispatch failure"
                    )
            try:
                self._publish_round_outcome(
                    exc,
                    requires_reinit=requires_reinit,
                    retry_update=retry_update,
                )
            except BaseException:
                self._abort_data_plane()
                retry_update = False
                logger.exception("failed to publish nccl_m2n round failure")
            if retry_update:
                return True
            raise
        else:
            try:
                self._publish_round_outcome(None)
            except BaseException:
                self._abort_data_plane()
                raise
            return False
        finally:
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            self._round_id += 1

    def _publish_round_dispatch(
        self,
        failure: BaseException | None,
        *,
        requires_reinit: bool = False,
    ) -> None:
        """Release non-senders only after rank zero dispatched worker receive."""
        self._publish_round_control(
            "round_dispatch",
            failure,
            requires_reinit=requires_reinit,
            retry_update=False,
        )

    def _receive_round_dispatch(self) -> tuple[str | None, bool]:
        """Wait for rank zero before entering any source-side M2N collective."""
        error, requires_reinit, retry_update = self._receive_round_control(
            "round_dispatch"
        )
        assert not retry_update
        return error, requires_reinit

    def _publish_round_outcome(
        self,
        failure: BaseException | None,
        *,
        requires_reinit: bool = False,
        retry_update: bool = False,
    ) -> None:
        """Tell non-sender trainer ranks whether worker finalization passed."""
        self._publish_round_control(
            "round_outcome",
            failure,
            requires_reinit=requires_reinit,
            retry_update=retry_update,
        )

    def _publish_round_control(
        self,
        phase: str,
        failure: BaseException | None,
        *,
        requires_reinit: bool,
        retry_update: bool,
    ) -> None:
        """Publish one fixed-count trainer-only control message and await ACKs."""
        if self._num_trainer_ranks <= 1:
            return
        if self._metadata_group is None:
            raise RuntimeError("nccl_m2n metadata group is unavailable")
        envelope = {
            "phase": phase,
            "round_id": self._round_id,
            "ok": failure is None,
            "error": (
                None if failure is None else f"{type(failure).__name__}: {failure}"
            ),
            "requires_reinit": requires_reinit,
            "retry_update": retry_update,
        }
        for rank in range(1, self._num_trainer_ranks):
            self._metadata_group.send_obj(envelope, rank)
        for rank in range(1, self._num_trainer_ranks):
            reply = self._metadata_group.recv_obj(rank)
            if (
                phase == "round_outcome"
                and isinstance(reply, Mapping)
                and reply.get("phase") == "round_send"
            ):
                # A failed round may publish its outcome before reading send results.
                self._round_reply_error(reply, "round_send", rank)
                reply = self._metadata_group.recv_obj(rank)
            error = self._round_reply_error(reply, f"{phase}_consumed", rank)
            if error is not None:
                raise RuntimeError(f"trainer rank {rank} rejected {phase}: {error}")

    def _check_trainer_send_results(self) -> None:
        if self._num_trainer_ranks <= 1:
            return
        assert self._metadata_group is not None
        for rank in range(1, self._num_trainer_ranks):
            reply = self._metadata_group.recv_obj(rank)
            error = self._round_reply_error(reply, "round_send", rank)
            if error is not None:
                raise RuntimeError(
                    f"trainer rank {rank} failed to send weights: {error}"
                )

    def _round_reply_error(self, reply: Any, phase: str, rank: int) -> str | None:
        if (
            not isinstance(reply, Mapping)
            or set(reply) != {"phase", "round_id", "rank", "error"}
            or reply["phase"] != phase
            or reply["round_id"] != self._round_id
            or reply["rank"] != rank
            or (
                reply["error"] is not None
                and (not isinstance(reply["error"], str) or not reply["error"])
            )
        ):
            raise RuntimeError(f"trainer rank {rank} sent an invalid {phase} reply")
        return reply["error"]

    def _send_round_reply(self, phase: str, error: str | None) -> None:
        assert self._metadata_group is not None
        self._metadata_group.send_obj(
            {
                "phase": phase,
                "round_id": self._round_id,
                "rank": self._trainer_rank,
                "error": error,
            },
            0,
        )

    def _receive_round_outcome(self) -> tuple[str | None, bool, bool]:
        """Wait until trainer rank zero observed every worker's finish RPC."""
        return self._receive_round_control("round_outcome")

    def _receive_round_control(self, phase: str) -> tuple[str | None, bool, bool]:
        """Receive and acknowledge one rank-zero control message for this round."""
        if self._metadata_group is None:
            raise RuntimeError("nccl_m2n metadata group is unavailable")
        message = self._metadata_group.recv_obj(0)
        validation_error: str | None = None
        remote_error: str | None = None
        requires_reinit = False
        retry_update = False
        try:
            expected_fields = {
                "phase",
                "round_id",
                "ok",
                "error",
                "requires_reinit",
                "retry_update",
            }
            if not isinstance(message, Mapping) or set(message) != expected_fields:
                raise RuntimeError(f"trainer rank zero sent an invalid {phase}")
            if message["phase"] != phase or message["round_id"] != self._round_id:
                raise RuntimeError(f"trainer rank zero sent an out-of-order {phase}")
            ok = message["ok"]
            remote_error = message["error"]
            requires_reinit = message["requires_reinit"]
            retry_update = message["retry_update"]
            if not isinstance(ok, bool) or ok != (remote_error is None):
                raise RuntimeError(f"trainer rank zero sent an invalid {phase}")
            if not isinstance(requires_reinit, bool) or (ok and requires_reinit):
                raise RuntimeError(f"trainer rank zero sent an invalid {phase}")
            if (
                not isinstance(retry_update, bool)
                or (ok and retry_update)
                or (requires_reinit and retry_update)
                or (phase != "round_outcome" and retry_update)
            ):
                raise RuntimeError(f"trainer rank zero sent an invalid {phase}")
            if not ok and (not isinstance(remote_error, str) or not remote_error):
                raise RuntimeError(f"trainer rank zero sent an invalid {phase} error")
        except RuntimeError as exc:
            validation_error = str(exc)
        self._send_round_reply(f"{phase}_consumed", validation_error)
        if validation_error is not None:
            raise RuntimeError(validation_error)
        return remote_error, requires_reinit, retry_update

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
        self._transfer_waves = agree_m2n_transfer_waves(
            self._metadata_group, self._routes, self._dst_mesh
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
                for wave in self._transfer_waves:
                    for index in wave.issue_indices:
                        if self._param_routes[index] != route_index:
                            continue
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
                                f"weight source yielded {name!r}, "
                                f"expected {meta.name!r}"
                            )
                        local_shape = expected_local_shape(meta)
                        if (
                            shard.dtype != meta.dtype
                            or tuple(shard.shape) != local_shape
                        ):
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
        self._param_routes = ()
        self._transfer_waves = ()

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
        self._param_routes = ()
        self._transfer_waves = ()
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
