# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-side weight transfer engine built on NCCL M2N (`nccl_m2n`).

The trainer and the inference workers share one NCCL communicator: trainer ranks
occupy `[0, T)`, workers `[T, T + N)`. Each parameter is moved with a single
`nccl.m2n.reshard`, which redistributes it from the trainer's layout (FSDP / EP
/ arbitrary DTensor sharding) to the inference layout. The transport uses local
shards without requiring a trainer-side gather; a WeightSource may still gather
internally.

Destinations come from the shared load plan: each name receives directly into
live memory, into a staging box, or as a full tensor for `load_weights`.

Both meshes participate in every reshard, in the same order, so this backend has
the same concurrency shape as the broadcast NCCL backend: the worker must be
inside `receive_weights` while the trainer is sending. Driving that from the
trainer is the trainer engine's job.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, Any, cast

import torch

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    WeightTransferEngine,
    WeightTransferInitInfo,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.m2n_common import (
    M2N_WIRE_SCHEMA_VERSION,
    MESH_NDIMS,
    M2NAgreementRejected,
    M2NLayout,
    M2NMesh,
    M2NParamMeta,
    M2NWireParam,
    Placements,
    agree_destination_placements,
    candidate_placements,
    check_complete_plan_agreement,
    check_data_plane_agreement,
    check_runtime_ready_agreement,
    check_source_plan_agreement,
    check_transferable,
    create_m2n_communicator,
    expected_local_shape,
    import_m2n,
    prepare_m2n_local_runtime,
    resolve_layout,
    source_plan_digest,
    to_mesh,
    to_placements,
)
from vllm.distributed.weight_transfer.m2n_layout import (
    M2NDestination,
    accepted_placements,
    plan_destination,
)
from vllm.distributed.weight_transfer.nccl_common import (
    NCCLWeightTransferInitInfo,
    decode_nccl_unique_id,
    worker_init_metadata_group,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.utils import StatelessProcessGroup
    from vllm.model_executor.model_loader.reload import LoadPlan

logger = init_logger(__name__)

__all__ = [
    "M2NWeightTransferInitInfo",
    "M2NWeightTransferUpdateInfo",
    "M2NWeightTransferEngine",
]


# ---------------------------------------------------------------------------
# Wire types
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class M2NWeightTransferInitInfo(WeightTransferInitInfo):
    """Worker-side init info: the rendezvous plus the full transfer plan.

    Layouts are static for the whole run, so they ride the one-time init
    handshake and the per-round update info stays a list of names. Everything is
    plain JSON so the HTTP control plane carries it unchanged.
    """

    schema_version: int
    master_address: str
    master_port: int
    rank_offset: int
    """First worker rank, i.e. the number of trainer ranks."""
    world_size: int
    """Trainer ranks + all inference workers."""
    dst_mesh_dims: list[int]
    """The session-wide inference mesh, starting at `rank_offset`."""
    source_digest: str
    """SHA-256 of the ordered, versioned source parameter plan."""
    params: list[dict[str, Any]]
    """Ordered per-parameter source metadata and layouts."""
    nccl_unique_id_b64: str | None = field(default=None, repr=False)
    max_cta: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.master_address, str) or not self.master_address:
            raise ValueError("`master_address` must name the metadata rendezvous")
        if (
            not isinstance(self.master_port, int)
            or isinstance(self.master_port, bool)
            or not 0 < self.master_port < 65536
        ):
            raise ValueError("`master_port` must be a valid metadata port")
        if (
            not isinstance(self.rank_offset, int)
            or isinstance(self.rank_offset, bool)
            or not isinstance(self.world_size, int)
            or isinstance(self.world_size, bool)
            or self.rank_offset < 1
            or self.rank_offset >= self.world_size
        ):
            raise ValueError(
                f"`rank_offset` ({self.rank_offset}) must leave at least one "
                f"trainer rank and one worker in world_size {self.world_size}"
            )
        num_workers = self.world_size - self.rank_offset
        dst = tuple(self.dst_mesh_dims)
        try:
            dst_mesh = M2NMesh(cast(tuple[int, int], dst), self.rank_offset)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid `dst_mesh_dims` {dst}: {exc}") from exc
        if dst_mesh.size != num_workers:
            raise ValueError(
                f"`dst_mesh_dims` {dst} must be {MESH_NDIMS} dims covering the "
                f"{num_workers} inference workers"
            )

    def parse_wire_params(self) -> tuple[M2NWireParam, ...]:
        """Parse and authenticate the ordered source plan."""
        if self.schema_version != M2N_WIRE_SCHEMA_VERSION:
            raise ValueError(
                "unsupported nccl_m2n init schema version "
                f"{self.schema_version}; expected {M2N_WIRE_SCHEMA_VERSION}"
            )
        if not isinstance(self.params, list):
            raise TypeError("`params` must be a list of wire parameter mappings")
        if not isinstance(self.source_digest, str) or not self.source_digest:
            raise ValueError("`source_digest` must be a non-empty string")
        wire_params: list[M2NWireParam] = []
        names: set[str] = set()
        for index, value in enumerate(self.params):
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"`params[{index}]` must be a mapping, got {type(value).__name__}"
                )
            param = M2NWireParam.from_dict(value)
            if param.name in names:
                raise ValueError(
                    f"nccl_m2n init params contain duplicate parameter '{param.name}'"
                )
            names.add(param.name)
            wire_params.append(param)
        parsed = tuple(wire_params)
        computed_digest = source_plan_digest(parsed)
        if self.source_digest != computed_digest:
            raise ValueError(
                "nccl_m2n init source digest does not match params: "
                f"computed {computed_digest}, declared {self.source_digest}"
            )
        return parsed

    @property
    def nccl_unique_id_bytes(self) -> bytes | None:
        if self.nccl_unique_id_b64 is None:
            return None
        return decode_nccl_unique_id(
            master_address=None,
            master_port=None,
            nccl_unique_id_b64=self.nccl_unique_id_b64,
            ctx="M2NWeightTransferInitInfo data plane",
        )


@dataclass
class M2NWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Per-round update info: which parameters this chunk carries, in order.

    Shapes, dtypes and layouts were fixed at init, so a round only needs to say
    what is coming and in what order — both sides must issue their reshards in
    exactly that order.
    """

    names: list[str]


# ---------------------------------------------------------------------------
# Worker engine
# ---------------------------------------------------------------------------


class M2NWeightTransferEngine(
    WeightTransferEngine[M2NWeightTransferInitInfo, M2NWeightTransferUpdateInfo]
):
    """Inference-side engine: receives each parameter with one reshard.

    The shared load plan determines direct writes, staged copies and loader
    fallbacks. Every update uses the shared direct-reload lifecycle.
    """

    init_info_cls = M2NWeightTransferInitInfo
    update_info_cls = M2NWeightTransferUpdateInfo
    # The destination plan is resolved against the model this engine was built
    # for, so it cannot be retargeted at a draft model mid-flight.
    supports_draft_weight_update = False

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self.model_update_group: Any = None
        self._m2n: Any = None
        self._handle: Any = None
        self._metas: list[M2NParamMeta] = []
        self._dst_mesh: M2NMesh | None = None
        self._candidates: list[list[Placements | None]] = []
        self._parameter_destinations: list[M2NDestination] = []
        self._index: dict[str, int] = {}
        self._metadata_group: StatelessProcessGroup | None = None
        self._source_digest = ""
        self._plan: LoadPlan | None = None
        self._staging: torch.Tensor | None = None
        self._staging_bytes = 0

    def init_transfer_engine(self, init_info: M2NWeightTransferInitInfo) -> None:
        """Agree on source and local readiness before constructing NCCL.

        The model is untouched; destinations are planned by the first update.
        """
        from vllm.model_executor.model_loader.reload import check_plannable

        if self._handle is not None or self.model_update_group is not None:
            raise RuntimeError(
                "nccl_m2n weight transfer is already initialized; call "
                "shutdown_weight_transfer_engine() before initializing again"
            )
        rendezvous_info = NCCLWeightTransferInitInfo(
            master_address=init_info.master_address,
            master_port=init_info.master_port,
            rank_offset=init_info.rank_offset,
            world_size=init_info.world_size,
        )
        metadata_group = worker_init_metadata_group(
            rendezvous_info, self.parallel_config
        )

        wire_params: tuple[M2NWireParam, ...] = ()
        handle = None
        group = None
        try:
            source_error: str | None = None
            try:
                self._m2n = import_m2n()
                wire_params = init_info.parse_wire_params()
                self._prepare_source_plan(wire_params, init_info.rank_offset)
                # Refuse configuration errors before any update starts a reload.
                if self.parallel_config.pipeline_parallel_size != 1:
                    raise ValueError(
                        "nccl_m2n load plans require pipeline_parallel_size=1"
                    )
                check_plannable(self.model)
                self._dst_mesh = M2NMesh(
                    cast(tuple[int, int], tuple(init_info.dst_mesh_dims)),
                    init_info.rank_offset,
                )
                self._candidates = [
                    candidate_placements(meta, self._dst_mesh) for meta in self._metas
                ]
                for meta, options in zip(self._metas, self._candidates):
                    if not options:
                        raise ValueError(
                            f"nccl_m2n: no placement of '{meta.name}' on "
                            f"destination mesh {self._dst_mesh.dims} fits the "
                            "M2N limits"
                        )
            except Exception as exc:
                source_error = f"{type(exc).__name__}: {exc}"
            check_source_plan_agreement(
                metadata_group,
                wire_params,
                expected_digest=init_info.source_digest,
                local_error=source_error,
            )

            unique_id_bytes: bytes | None = None
            data_plane_error: str | None = None
            try:
                unique_id_bytes = init_info.nccl_unique_id_bytes
            except Exception as exc:
                data_plane_error = f"{type(exc).__name__}: {exc}"
            check_data_plane_agreement(
                metadata_group,
                unique_id_bytes,
                data_plane_error,
            )

            runtime_error: str | None = None
            nccl = None
            device = None
            try:
                nccl, device, handle = prepare_m2n_local_runtime(
                    self._m2n, init_info.max_cta
                )
            except Exception as exc:
                runtime_error = f"{type(exc).__name__}: {exc}"
            check_runtime_ready_agreement(metadata_group, runtime_error)
            assert nccl is not None and device is not None and handle is not None
            group = create_m2n_communicator(nccl, metadata_group, unique_id_bytes)

        except BaseException:
            self._metas = []
            self._index = {}
            self._dst_mesh = None
            self._candidates = []
            if group is not None:
                try:
                    # Transport cleanup only; reload validity belongs to the
                    # model-update lifecycle, not this backend.
                    group.abort()
                except BaseException:
                    logger.exception(
                        "failed to abort partially initialized nccl_m2n communicator"
                    )
            if handle is not None:
                try:
                    handle.destroy()
                except BaseException:
                    logger.exception(
                        "failed to destroy partially initialized nccl_m2n handle"
                    )
            raise

        self._source_digest = init_info.source_digest
        self._metadata_group = metadata_group
        self._handle = handle
        self.model_update_group = group

    def _prepare_source_plan(
        self,
        wire_params: tuple[M2NWireParam, ...],
        num_trainer_ranks: int,
    ) -> None:
        """Validate worker-visible source metadata without constructing NCCL."""
        self._metas = []
        for param in wire_params:
            dtype = getattr(torch, param.dtype_name, None)
            if not isinstance(dtype, torch.dtype):
                raise ValueError(
                    f"parameter '{param.name}' has invalid dtype name "
                    f"'{param.dtype_name}'; expected the name of a torch.dtype"
                )
            check_transferable(param.name, dtype, param.shape)
            layout = M2NLayout(M2NMesh(param.src_mesh_dims, 0), param.src_placements)
            if layout.mesh.size != num_trainer_ranks:
                raise ValueError(
                    f"parameter '{param.name}' source mesh covers "
                    f"{layout.mesh.size} ranks, but there are "
                    f"{num_trainer_ranks} trainer ranks"
                )
            meta = M2NParamMeta(param.name, dtype, param.shape, layout)
            expected_local_shape(meta)
            self._metas.append(meta)
        self._index = {meta.name: i for i, meta in enumerate(self._metas)}

    def _requested_indices(
        self, update_info: M2NWeightTransferUpdateInfo
    ) -> list[tuple[str, int]]:
        """Resolve the update's names to their declared order."""
        if not isinstance(update_info.names, list) or any(
            not isinstance(name, str) for name in update_info.names
        ):
            raise TypeError("nccl_m2n update names must be a list of strings")
        requested = []
        for name in update_info.names:
            index = self._index.get(name)
            if index is None:
                raise ValueError(
                    f"parameter '{name}' was not declared at init; the "
                    "trainer must send the same parameter set it announced"
                )
            requested.append((name, index))
        return requested

    def _agree_destination_plan(self, local_error: str | None = None) -> None:
        """Plan destinations against the reloading model and agree them with
        every participant; state is committed only once all ranks accept."""
        from vllm.model_executor.model_loader.reload import plan_loads

        group, mesh = self._metadata_group, self._dst_mesh
        assert group is not None and mesh is not None
        worker = group.rank - mesh.start_rank
        plan = None
        masks = None
        error = local_error
        if error is None:
            try:
                plan = plan_loads(self.model, self._metas)
                masks = [
                    accepted_placements(
                        plan.get_boxes(meta.name), meta, mesh, options, worker
                    )
                    for meta, options in zip(self._metas, self._candidates)
                ]
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        placements = agree_destination_placements(
            group, self._metas, mesh, self._candidates, masks, error
        )
        destinations: list[M2NDestination] = []
        staging_bytes = 0
        error = None
        try:
            assert plan is not None
            for meta, placement in zip(self._metas, placements):
                dst = plan_destination(
                    placement, plan.get_dest(meta.name), meta, mesh, worker
                )
                dst.loaded = tuple(
                    f"{write.module}.{write.tensor}" if write.module else write.tensor
                    for write in plan.entries[meta.name].writes or ()
                )
                destinations.append(dst)
            staging_bytes = max(
                (
                    prod(dst.shape) * meta.dtype.itemsize
                    for meta, dst in zip(self._metas, destinations)
                    if dst.kind == "staged"
                ),
                default=0,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        check_complete_plan_agreement(
            group, self._source_digest, mesh, placements, error
        )
        self._plan = plan
        self._parameter_destinations = destinations
        self._staging_bytes = staging_bytes
        self._metadata_group = None

    def start_weight_update(self) -> None:
        """Reset checkpoint views and completeness for every full update."""
        from vllm.model_executor.model_loader.reload import start_reload

        start_reload(self.model)

    def finish_weight_update(self) -> None:
        """Finish the reload and release the staging buffer."""
        from vllm.model_executor.model_loader.reload import finish_reload

        try:
            finish_reload(self.model, self.model_config, self.device)
        finally:
            self._staging = None

    def abort_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import abort_reload

        abort_reload(self.model)

    def receive_weights(self, update_info: M2NWeightTransferUpdateInfo) -> None:
        """Stream the agreed destinations, yielding only fallbacks to the loader."""
        if self._handle is None or self.model_update_group is None:
            raise RuntimeError(
                "nccl_m2n weight transfer not initialized. "
                "Call init_transfer_engine() first."
            )
        requested: list[tuple[str, int]] = []
        preflight_error: str | None = None
        try:
            requested = self._requested_indices(update_info)
        except Exception as exc:
            if self._plan is not None:
                raise
            preflight_error = f"{type(exc).__name__}: {exc}"

        from vllm.model_executor.model_loader.reload.direct import mark_loaded

        if self._plan is None:
            # The first update plans against the model `start_weight_update`
            # put in reload; the trainer's first `_send` joins this agreement.
            if self._metadata_group is None:
                raise RuntimeError(
                    "nccl_m2n destination agreement failed on the transport; "
                    "call shutdown_weight_transfer_engine() and re-initialize"
                )
            try:
                self._agree_destination_plan(preflight_error)
            except M2NAgreementRejected:
                # Every rank saw this rejection and the trainer releases its
                # side too, so a retry needs only a fresh init.
                try:
                    self.shutdown()
                except BaseException:
                    logger.exception("failed to release nccl_m2n after agreement")
                raise
            except BaseException:
                # A local transport failure leaves the group's counters out
                # of step; refuse later agreements instead of reusing it.
                self._metadata_group = None
                raise
        assert self._plan is not None
        stream = torch.cuda.current_stream()
        if self._staging_bytes and self._staging is None:
            self._staging = torch.empty(
                self._staging_bytes, dtype=torch.uint8, device=self.device
            )

        def reshard_requested_weights() -> Iterator[tuple[str, torch.Tensor]]:
            for name, index in requested:
                meta = self._metas[index]
                destination = self._parameter_destinations[index]
                buffer = destination.tensor
                if destination.kind == "staged":
                    assert self._staging is not None
                    nbytes = prod(destination.shape) * meta.dtype.itemsize
                    buffer = (
                        self._staging[:nbytes].view(meta.dtype).view(destination.shape)
                    )
                elif destination.kind == "fallback":
                    buffer = torch.empty(
                        meta.shape, dtype=meta.dtype, device=self.device
                    )
                assert buffer is not None
                self._reshard(
                    self.model_update_group,
                    stream,
                    meta,
                    destination.placements,
                    buffer,
                )
                for slices, tensor in destination.copies:
                    tensor.copy_(buffer[slices].reshape(tensor.shape))
                if destination.kind == "fallback":
                    stream.synchronize()
                    yield name, buffer
                else:
                    for target in destination.loaded:
                        mark_loaded(self.model, target)

        has_fallback = any(
            self._parameter_destinations[index].kind == "fallback"
            for _, index in requested
        )
        received_weights = reshard_requested_weights()
        if has_fallback:
            # Some model loaders keep invocation-local state to combine
            # related checkpoint tensors, so preserve one iterable scope.
            self.model.load_weights(received_weights)
        else:
            # The iterator performs the reshards. With nothing to yield to
            # `load_weights`, exhaust it here to execute direct transfers.
            for _ in received_weights:
                pass

    def _reshard(
        self,
        comm: Any,
        stream: torch.cuda.Stream,
        src_meta: M2NParamMeta,
        dst_placements: Placements | None,
        dst_buffer: torch.Tensor,
    ) -> None:
        """Reshard one parameter from its trainer layout into a worker buffer.

        `dst_placements` describes the buffer's logical placement over the
        worker mesh; `dst_buffer` is this rank's physical storage.
        """
        assert self._dst_mesh is not None
        m2n = self._m2n
        src_mesh, resolved_src_placements = resolve_layout(
            src_meta.source_layout.mesh, src_meta.source_layout.placements
        )
        dst_mesh, resolved_dst_placements = resolve_layout(
            self._dst_mesh, dst_placements
        )
        m2n.reshard(
            None,
            dst_buffer,
            comm,
            stream,
            src_mesh=to_mesh(m2n, src_mesh),
            src_placements=to_placements(m2n, resolved_src_placements),
            dst_mesh=to_mesh(m2n, dst_mesh),
            dst_placements=to_placements(m2n, resolved_dst_placements),
            handle=self._handle,
        )

    def shutdown(self) -> None:
        """Finish pending GPU work and release M2N communication state."""
        handle, self._handle = self._handle, None
        group, self.model_update_group = self.model_update_group, None
        self._m2n = None
        self._metas = []
        self._dst_mesh = None
        self._candidates = []
        self._metadata_group = None
        self._parameter_destinations = []
        self._index = {}
        self._plan = None
        staging, self._staging = self._staging, None
        self._staging_bytes = 0

        first_error: BaseException | None = None

        def attempt(action: Any, message: str) -> None:
            nonlocal first_error
            try:
                action()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
                logger.exception(message)

        if handle is not None or group is not None:
            # M2N does not synchronize caller streams on finalize.
            attempt(torch.accelerator.synchronize, "failed to synchronize nccl_m2n")
        if handle is not None:
            attempt(handle.destroy, "failed to destroy nccl_m2n handle")
        if group is not None:
            attempt(group.abort, "failed to abort nccl_m2n communicator")
        # Retain receive storage through synchronization and transport cleanup.
        del staging
        if first_error is not None:
            raise first_error
