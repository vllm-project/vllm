# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse NCCL weight transfer engine.

Sparse patches use checkpoint names, shapes, and flat indices. The model's native
weight loader maps them to rank-local runtime parameters, including TP shards and
packed parameters.
"""

import math
import traceback
from collections.abc import Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.model_executor.model_loader.reload.plan import (
        SparseFilterPlan,
        SparsePlan,
    )

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    ParamMeta,
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.nccl_common import (
    Manifest,
    NCCLWeightTransferInitInfo,
    build_manifest,
    build_worker_init_payload,
    check_manifest,
    metadata_payload,
    parse_metadata,
    run_trainer_rendezvous,
    worker_init_process_group,
)
from vllm.distributed.weight_transfer.nccl_common import (
    trainer_init as open_trainer_endpoint,
)
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    load_checkpoint_weight_patches,
    validate_sparse_batch,
)

__all__ = [
    "SparseWeightPatch",
    "SparseNCCLTrainerInitInfo",
    "SparseNCCLWeightTransferUpdateInfo",
    "SparseNCCLWeightTransferEngine",
    "SparseNCCLTrainerWeightTransferEngine",
]

_WIRE_BATCH_BYTES = 512 << 20


@dataclass
class SparseWeightPatch:
    """A sparse patch in checkpoint coordinates."""

    name: str
    indices: torch.Tensor
    values: torch.Tensor
    full_shape: tuple[int, ...]
    """Full checkpoint shape."""


@dataclass
class SparseNCCLTrainerInitInfo(TrainerInitInfo):
    """Trainer-side init info for the sparse NCCL weight transfer backend.

    Same rendezvous shape as the dense NCCL backend (the sender opens its
    endpoint as NCCL rank 0), but with no packed wire params: each update carries
    its own batch size. `backend` is the factory dispatch key."""

    backend: ClassVar[str] = "sparse_nccl"

    master_address: str
    master_port: int
    world_size: int
    use_load_plan: bool = False
    """Use `metadata` to plan sparse updates. Scatter directly on direct-reload
    models, or filter checkpoint coordinates before native loading on compatible
    layerwise models."""
    metadata: Sequence[ParamMeta] | None = None
    """Checkpoint parameter metadata `(name, dtype, shape)` sent to the workers
    at init when `use_load_plan` is enabled."""


@dataclass
class SparseNCCLWeightTransferUpdateInfo(WeightTransferUpdateInfo):
    """Update info for the sparse NCCL weight transfer backend."""

    names: list[str]
    dtype_names: list[str]
    shapes: list[list[int]]
    num_updates_list: list[int]
    """Number of sparse entries to receive for each parameter in `names`."""
    wire_batch_bytes: int
    """Set by the trainer, so both ends cut the update at the same patches."""

    def __post_init__(self) -> None:
        num_params = len(self.names)
        if len(self.dtype_names) != num_params:
            raise ValueError(
                f"`dtype_names` should be of the same size as `names`: "
                f"got {len(self.dtype_names)} and {len(self.names)}"
            )
        if len(self.shapes) != num_params:
            raise ValueError(
                f"`shapes` should be of the same size as `names`: "
                f"got {len(self.shapes)} and {len(self.names)}"
            )
        if len(self.num_updates_list) == 0:
            raise ValueError("`num_updates_list` cannot be empty for sparse updates")
        if len(self.num_updates_list) != num_params:
            raise ValueError(
                f"`num_updates_list` should be of the same size as `names`: "
                f"got {len(self.num_updates_list)} and {len(self.names)}"
            )
        if any(num_updates < 0 for num_updates in self.num_updates_list):
            raise ValueError("Sparse `num_updates_list` entries must be non-negative")

    def batches(self) -> Iterator[slice]:
        """Split the patches into consecutive batches of at most `wire_batch_bytes`.

        A patch larger than the limit is a batch by itself.
        """
        start = 0
        batch_bytes = 0
        for i, (dtype_name, num_updates) in enumerate(
            zip(self.dtype_names, self.num_updates_list, strict=True)
        ):
            patch_bytes = num_updates * (
                torch.int32.itemsize + getattr(torch, dtype_name).itemsize
            )
            if i > start and batch_bytes + patch_bytes > self.wire_batch_bytes:
                yield slice(start, i)
                start = i
                batch_bytes = 0
            batch_bytes += patch_bytes
        yield slice(start, len(self.names))


class SparseNCCLWeightTransferEngine(
    WeightTransferEngine[NCCLWeightTransferInitInfo, SparseNCCLWeightTransferUpdateInfo]
):
    """Sparse weight transfer engine using NCCL.

    Receives checkpoint-coordinate patches broadcast from the trainer and applies
    them through the model's native weight loader. Sparse updates modify initialized
    model tensors in place, so the layerwise reload lifecycle is not used.
    """

    init_info_cls = NCCLWeightTransferInitInfo
    update_info_cls = SparseNCCLWeightTransferUpdateInfo
    supports_draft_weight_update = False

    def __init__(
        self,
        config: WeightTransferConfig,
        vllm_config: "VllmConfig",
        device: torch.device,
        model: torch.nn.Module,
    ) -> None:
        super().__init__(config, vllm_config, device, model)
        self.model_update_group: PyNcclCommunicator | None = None
        # With `use_load_plan`: the trainer's metadata from init, and the plan
        # built from it at the first update.
        self._plan_manifest: Manifest | None = None
        self._plan_metadata: list[ParamMeta] | None = None
        self._plan: SparsePlan | SparseFilterPlan | None = None

    def _init_process_group(self, init_info: NCCLWeightTransferInitInfo) -> Any:
        return worker_init_process_group(init_info, self.parallel_config)

    def init_transfer_engine(self, init_info: NCCLWeightTransferInitInfo) -> None:
        """Initialize the NCCL process group with the trainer."""
        from vllm.model_executor.model_loader.reload import check_sparse_plannable
        from vllm.model_executor.model_loader.reload.direct import (
            direct_reload_refusal,
            reloads_directly,
        )

        self.shutdown()
        self.model_update_group = self._init_process_group(init_info)
        # After the group forms, so these errors reach the trainer; destroy the
        # group on refusal, so a retry starts clean.
        if init_info.use_load_plan:
            try:
                if not init_info.metadata:
                    raise ValueError(
                        "Sparse NCCL weight transfer: use_load_plan needs the "
                        "trainer's metadata in the init info"
                    )
                if not reloads_directly(self._default_model):
                    if self.parallel_config.enable_elastic_ep:
                        raise RuntimeError("sparse filter plan: unsupported elastic EP")
                    if self.parallel_config.enable_eplb:
                        raise RuntimeError("sparse filter plan: unsupported EPLB")
                    if self.vllm_config.lora_config is not None:
                        raise RuntimeError("sparse filter plan: unsupported LoRA")
                    if self.vllm_config.quant_config is not None:
                        raise RuntimeError(
                            "sparse filter plan: unsupported quantization"
                        )
                    if reason := direct_reload_refusal(self.vllm_config):
                        raise RuntimeError(f"sparse load plan: unsupported {reason}")
                    fmt = self.vllm_config.load_config.load_format
                    if fmt in ("ipc_cache", "model_share"):
                        raise RuntimeError(
                            f"sparse load plan: {fmt} can load pre-processed weights"
                        )
                check_sparse_plannable(self._default_model, allow_layerwise=True)
                self._plan_metadata = parse_metadata(init_info.metadata)
            except Exception:
                self.shutdown()
                raise
            self._plan_manifest = build_manifest(self._plan_metadata)

    def start_weight_update(self) -> None:
        """Plan on the first target update; sparse patches change live tensors
        in place, so no reload lifecycle starts."""
        from vllm.model_executor.model_loader.reload import maybe_unwrap_lora

        maybe_unwrap_lora(self.model)
        if (
            self._plan_metadata is not None
            and self._plan is None
            and self.model is self._default_model
        ):
            from vllm.model_executor.model_loader.reload.direct import reloads_directly
            from vllm.model_executor.model_loader.reload.plan import (
                SparseFilterPlan,
                SparsePlan,
                plan_loads,
            )

            try:
                if reloads_directly(self.model):
                    plan = plan_loads(self.model, self._plan_metadata, in_place=True)
                    self._plan = SparsePlan(plan)
                else:
                    self._plan = SparseFilterPlan(self.model, self._plan_metadata)
            except Exception as e:
                self._plan_metadata = self._plan_manifest = None
                e.add_note(
                    "Sparse NCCL: planning disabled on this worker until re-init. "
                    "Other workers may still have active updates. Restore a known "
                    "model state before resuming service."
                )
                raise

    def finish_weight_update(self) -> None:
        """No layerwise reload; rebuild model-level derived state once."""
        from vllm.model_executor.model_loader.reload import maybe_rewrap_lora
        from vllm.model_executor.model_loader.weight_utils import (
            finalize_model_weights,
        )

        finalize_model_weights(self.model)
        maybe_rewrap_lora(self.model)

    def receive_weights(self, update_info: SparseNCCLWeightTransferUpdateInfo) -> None:
        """Receive sparse flat-index patches from the trainer and apply them."""
        if self.model_update_group is None:
            raise RuntimeError(
                "NCCL weight transfer not initialized. "
                "Call init_transfer_engine() first."
            )

        plan = self._plan if self.model is self._default_model else None
        if plan is not None:
            assert self._plan_manifest is not None
            # Like the dense engine, before receiving: a trainer driving the
            # engine out of band with an undeclared name is not drained.
            check_manifest(
                self._plan_manifest,
                (
                    (name, getattr(torch, dtype_name), shape)
                    for name, dtype_name, shape in zip(
                        update_info.names,
                        update_info.dtype_names,
                        update_info.shapes,
                        strict=True,
                    )
                ),
            )

        failure: Exception | None = None
        # Receive on the communicator's device rather than relying on the
        # ambient current device in the RPC thread.
        device = self.model_update_group.device
        with torch.accelerator.device_index(device.index):
            stream = torch.accelerator.current_stream(device)
            for batch in update_info.batches():
                dtypes = [
                    getattr(torch, name) for name in update_info.dtype_names[batch]
                ]
                counts = update_info.num_updates_list[batch]
                indices = torch.empty(sum(counts), dtype=torch.int32, device=device)
                self.model_update_group.broadcast(indices, src=0, stream=stream)
                # One run of values per dtype, in order of first appearance.
                values_by_dtype: dict[torch.dtype, Iterator[torch.Tensor]] = {}
                received: list[torch.Tensor] = []
                for dtype in dict.fromkeys(dtypes):
                    sizes = [
                        count
                        for count, patch_dtype in zip(counts, dtypes, strict=True)
                        if patch_dtype == dtype
                    ]
                    values = torch.empty(sum(sizes), dtype=dtype, device=device)
                    self.model_update_group.broadcast(values, src=0, stream=stream)
                    values_by_dtype[dtype] = iter(values.split(sizes))
                    received.append(values)
                # After a failure, keep receiving so every broadcast is matched.
                if failure is not None:
                    del indices, values, values_by_dtype, received
                    continue
                try:
                    patches = [
                        CheckpointWeightPatch(
                            name=name,
                            shape=tuple(shape),
                            dtype=dtype,
                            values=next(values_by_dtype[dtype]),
                            indices=patch_indices,
                        )
                        for name, shape, dtype, patch_indices in zip(
                            update_info.names[batch],
                            update_info.shapes[batch],
                            dtypes,
                            indices.split(counts),
                            strict=True,
                        )
                    ]
                    if plan is None:
                        load_checkpoint_weight_patches(self.model, patches)
                    else:
                        from vllm.model_executor.model_loader.reload.plan import (
                            SparseFilterPlan,
                        )

                        # The filter plan validates through the native loader.
                        if not isinstance(plan, SparseFilterPlan):
                            numels = [math.prod(p.shape) for p in patches]
                            validate_sparse_batch(indices, received, counts, numels)
                        plan.apply(self.model, patches)
                except Exception as e:
                    # Otherwise the traceback keeps the batch's tensors alive.
                    traceback.clear_frames(e.__traceback__)
                    failure = e
                finally:
                    # Drop the batch's views before the next broadcast allocates.
                    patches = []
                    del indices, values, values_by_dtype, received
        if failure is not None:
            raise failure

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            self.model_update_group.destroy()
            self.model_update_group = None
        self._plan = self._plan_metadata = self._plan_manifest = None


class SparseNCCLTrainerWeightTransferEngine(
    TrainerWeightTransferEngine[SparseNCCLTrainerInitInfo]
):
    """Trainer-side sparse NCCL weight transfer engine.

    Broadcasts flat-index (indices, values) patches from NCCL rank 0 while the
    inference-side `update_weights` runs concurrently on a side thread (the
    worker's recvs rendezvous inside the same NCCL broadcasts). `send_weights`
    owns a complete one-shot lifecycle. RL infrastructure that owns the generic
    client lifecycle can call `send_weight_chunk` between one start and finish.

    Sparse patches differ every round, so they are not a stable `WeightSource`:
    the engine takes no `source`, and patches are passed directly to the send
    methods. An empty patch list is a no-op.

    Only the designated trainer sender joins the transfer group; other trainer
    ranks skip sparse sends.
    """

    init_info_cls = SparseNCCLTrainerInitInfo

    def __init__(
        self,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
        is_sender: bool = True,
    ) -> None:
        # Sparse is a delta backend: it takes per-round patches via
        # send_weights, so a `source` would silently never be sent. The
        # parameter exists only to match the base/factory signature.
        if source is not None:
            raise ValueError(
                "Sparse NCCL weight transfer takes no WeightSource; pass each "
                "round's patches to send_weights(patches) instead."
            )
        super().__init__(client=client, source=source, is_sender=is_sender)
        self.model_update_group: PyNcclCommunicator | None = None
        # With `use_load_plan`: the metadata the workers plan from, sent at init.
        self._plan_manifest: Manifest | None = None

    @classmethod
    def _build_worker_init_payload(cls, init_info: SparseNCCLTrainerInitInfo) -> dict:
        if not init_info.use_load_plan:
            return build_worker_init_payload(init_info)
        assert init_info.metadata is not None
        return build_worker_init_payload(
            init_info,
            use_load_plan=True,
            metadata=metadata_payload(init_info.metadata),
        )

    @staticmethod
    def _open_trainer_endpoint(init_info: SparseNCCLTrainerInitInfo) -> Any:
        return open_trainer_endpoint(init_info)

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseNCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        if init_info.use_load_plan and not init_info.metadata:
            raise ValueError(
                "Sparse NCCL weight transfer: use_load_plan requires metadata "
                "on SparseNCCLTrainerInitInfo"
            )
        engine = cls(client=client, source=source, is_sender=init_info.is_sender)
        engine._apply_pause_config(init_info)
        if init_info.use_load_plan:
            assert init_info.metadata is not None
            engine._plan_manifest = build_manifest(init_info.metadata)
        if not engine.is_sender:
            return engine

        payload = cls._build_worker_init_payload(init_info)
        try:
            with engine._pause_for_init():
                run_trainer_rendezvous(
                    init_worker=lambda: engine.client.init_weight_transfer_engine(
                        payload
                    ),
                    init_trainer=lambda: setattr(
                        engine,
                        "model_update_group",
                        cls._open_trainer_endpoint(init_info),
                    ),
                )
        except BaseException:
            engine.shutdown()  # init failed (e.g. the workers refused): free the group
            raise

        return engine

    def send_weights(self, patches: Iterable[SparseWeightPatch] | None = None) -> None:
        """Broadcast one sparse update through a one-shot lifecycle."""
        patches = self._prepare_patches(patches)
        if not patches:
            return

        with self._pause_for_update():
            self.client.start_weight_update()
            self._broadcast_chunk(patches)
            self.client.finish_weight_update()

    def send_weight_chunk(
        self, patches: Iterable[SparseWeightPatch] | None = None
    ) -> None:
        """Broadcast one chunk inside a caller-owned weight update lifecycle."""
        patches = self._prepare_patches(patches)
        if not patches:
            return
        self._broadcast_chunk(patches)

    def _prepare_patches(
        self, patches: Iterable[SparseWeightPatch] | None
    ) -> list[SparseWeightPatch]:
        if not self.is_sender:
            return []

        prepared = list(patches) if patches is not None else []
        if not prepared:
            return []
        if self.model_update_group is None:
            raise RuntimeError("trainer_init() must be called before sending weights.")
        for patch in prepared:
            self._validate_patch(patch)
        if self._plan_manifest is not None:
            check_manifest(
                self._plan_manifest,
                (
                    (patch.name, patch.values.dtype, patch.full_shape)
                    for patch in prepared
                ),
            )
        return prepared

    def _broadcast_chunk(self, patches: list[SparseWeightPatch]) -> None:
        assert self.model_update_group is not None
        device = self.model_update_group.device
        device_context = (
            torch.accelerator.device_index(device.index)
            if device.type != "cpu"
            else nullcontext()
        )
        with device_context:
            update_info = SparseNCCLWeightTransferUpdateInfo(
                names=[patch.name for patch in patches],
                dtype_names=[
                    str(patch.values.dtype).split(".")[-1] for patch in patches
                ],
                shapes=[list(patch.full_shape) for patch in patches],
                num_updates_list=[patch.indices.numel() for patch in patches],
                wire_batch_bytes=_WIRE_BATCH_BYTES,
            )

            # update_weights (workers receive) must run concurrently with the
            # trainer-side broadcasts — both rendezvous inside the same NCCL calls.
            executor = ThreadPoolExecutor(max_workers=1)
            try:
                future = executor.submit(
                    self.client.update_weights, asdict(update_info)
                )
                # Surface an RPC that failed before the worker entered NCCL rather
                # than broadcasting to a peer that will never receive.
                if future.done():
                    future.result()
                stream = torch.accelerator.current_stream()
                for batch in update_info.batches():
                    self.model_update_group.broadcast(
                        torch.cat([patch.indices for patch in patches[batch]]),
                        src=0,
                        stream=stream,
                    )
                    dtypes = (patch.values.dtype for patch in patches[batch])
                    for dtype in dict.fromkeys(dtypes):
                        self.model_update_group.broadcast(
                            torch.cat(
                                [
                                    patch.values
                                    for patch in patches[batch]
                                    if patch.values.dtype == dtype
                                ]
                            ),
                            src=0,
                            stream=stream,
                        )
                future.result()  # surface inference-side errors
            finally:
                # A failed broadcast can leave the RPC blocked in the matching
                # receive. Waiting for that thread would hide the original error.
                executor.shutdown(wait=False, cancel_futures=True)
            self._post_send_sync()

    @staticmethod
    def _validate_patch(patch: SparseWeightPatch) -> None:
        """Reject a malformed patch before starting the NCCL transfer."""
        if patch.full_shape is None:
            raise ValueError(f"Sparse patch requires full_shape: {patch.name}")
        if patch.indices.dtype != torch.int32:
            raise ValueError(
                f"Sparse weight updates require int32 indices: {patch.name}"
            )
        if patch.indices.ndim != 1 or patch.values.ndim != 1:
            raise ValueError(
                f"Sparse weight patches must be 1D flattened updates: {patch.name}"
            )
        if patch.indices.numel() != patch.values.numel():
            raise ValueError(
                f"`indices` and `values` must have matching lengths for {patch.name}"
            )

    def _post_send_sync(self) -> None:
        """Wait for the broadcasts to land before returning, so a caller may
        rebuild or free the patch tensors as soon as a send method returns rather
        than relying on same-stream ordering. See
        `NCCLTrainerWeightTransferEngine._post_send_sync` for why there is no
        cross-rank barrier."""
        if torch.accelerator.is_available():
            torch.accelerator.current_stream().synchronize()

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            self.model_update_group.destroy()
            self.model_update_group = None
