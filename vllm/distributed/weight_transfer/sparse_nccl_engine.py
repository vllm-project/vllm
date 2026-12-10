# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse NCCL weight transfer engine.

Sparse patches use checkpoint names, shapes, and flat indices. The model's native
weight loader maps them to rank-local runtime parameters, including TP shards and
packed parameters.
"""

import traceback
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

from vllm.config.weight_transfer import WeightTransferConfig
from vllm.distributed.weight_transfer.base import (
    TrainerInitInfo,
    TrainerWeightTransferEngine,
    VLLMWeightSyncClient,
    WeightSource,
    WeightTransferEngine,
    WeightTransferUpdateInfo,
)
from vllm.distributed.weight_transfer.nccl_common import (
    NCCLWeightTransferInitInfo,
    build_worker_init_payload,
    run_trainer_rendezvous,
    worker_init_process_group,
)
from vllm.distributed.weight_transfer.nccl_common import (
    trainer_init as open_trainer_endpoint,
)
from vllm.model_executor.model_loader.checkpoint_weight_patch import (
    CheckpointWeightPatch,
    load_checkpoint_weight_patches,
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

    def _init_process_group(self, init_info: NCCLWeightTransferInitInfo) -> Any:
        return worker_init_process_group(init_info, self.parallel_config)

    def _current_stream(self, device: torch.device) -> Any:
        return torch.cuda.current_stream(device=device)

    def init_transfer_engine(self, init_info: NCCLWeightTransferInitInfo) -> None:
        """Initialize the NCCL process group with the trainer."""
        # The previous group's peer may be gone: destroy could hang, abort is bounded.
        self.abort()
        self.model_update_group = self._init_process_group(init_info)
        # after the group forms, so the error reaches the trainer; destroy the
        # group, so a retry starts clean
        if init_info.use_load_plan:
            self.shutdown()
            raise ValueError("use_load_plan is supported by the dense NCCL backend")

    def start_weight_update(self) -> None:
        """No-op: sparse patches are applied in place, no layerwise reload."""
        pass

    def finish_weight_update(self) -> None:
        """No layerwise reload; rebuild model-level derived state once."""
        from vllm.model_executor.model_loader.weight_utils import (
            finalize_model_weights,
        )

        finalize_model_weights(self.model)

    def _recv(self, tensor: torch.Tensor, stream: Any) -> None:
        assert self.model_update_group is not None
        try:
            self.model_update_group.broadcast(tensor, src=0, stream=stream)
        except BaseException:
            # A failed broadcast leaves the group out of step with the trainer.
            self.abort()
            raise

    def receive_weights(self, update_info: SparseNCCLWeightTransferUpdateInfo) -> None:
        """Receive sparse flat-index patches from the trainer and apply them."""
        if self.model_update_group is None:
            raise RuntimeError(
                "NCCL weight transfer not initialized. "
                "Call init_transfer_engine() first."
            )

        failure: Exception | None = None
        # Receive on the communicator's device rather than relying on the
        # ambient current device in the RPC thread.
        device = self.model_update_group.device
        with torch.accelerator.device_index(device.index):
            stream = self._current_stream(device)
            for batch in update_info.batches():
                dtypes = [
                    getattr(torch, name) for name in update_info.dtype_names[batch]
                ]
                counts = update_info.num_updates_list[batch]
                indices = torch.empty(sum(counts), dtype=torch.int32, device=device)
                self._recv(indices, stream)
                # One run of values per dtype, in order of first appearance.
                values_by_dtype: dict[torch.dtype, Iterator[torch.Tensor]] = {}
                for dtype in dict.fromkeys(dtypes):
                    sizes = [
                        count
                        for count, patch_dtype in zip(counts, dtypes, strict=True)
                        if patch_dtype == dtype
                    ]
                    values = torch.empty(sum(sizes), dtype=dtype, device=device)
                    self._recv(values, stream)
                    values_by_dtype[dtype] = iter(values.split(sizes))
                # After a failure, keep receiving so every broadcast is matched.
                if failure is not None:
                    continue
                try:
                    load_checkpoint_weight_patches(
                        self.model,
                        [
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
                        ],
                    )
                except Exception as e:
                    # Otherwise the traceback keeps the batch's tensors alive.
                    traceback.clear_frames(e.__traceback__)
                    failure = e
        if failure is not None:
            raise failure

    def shutdown(self) -> None:
        if self.model_update_group is not None:
            self.model_update_group.destroy()
            self.model_update_group = None

    def abort(self, timeout: float | None = None) -> bool:
        """Free the transfer group without its peers, bounded (see
        `PyNcclCommunicator.abort`). A later init starts clean."""
        group, self.model_update_group = self.model_update_group, None
        return True if group is None else group.abort(timeout)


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

    @classmethod
    def _build_worker_init_payload(cls, init_info: SparseNCCLTrainerInitInfo) -> dict:
        return build_worker_init_payload(init_info)

    @staticmethod
    def _open_trainer_endpoint(init_info: SparseNCCLTrainerInitInfo) -> Any:
        return open_trainer_endpoint(init_info)

    def _current_stream(self) -> Any:
        return torch.cuda.current_stream()

    @classmethod
    def trainer_init(
        cls,
        init_info: SparseNCCLTrainerInitInfo,
        *,
        client: VLLMWeightSyncClient,
        source: WeightSource | None = None,
    ) -> Self:
        engine = cls(client=client, source=source, is_sender=init_info.is_sender)
        if not engine.is_sender:
            return engine

        payload = cls._build_worker_init_payload(init_info)
        try:
            run_trainer_rendezvous(
                init_worker=lambda: engine.client.init_weight_transfer_engine(payload),
                init_trainer=lambda: setattr(
                    engine, "model_update_group", cls._open_trainer_endpoint(init_info)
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
            sent = False
            try:
                future = executor.submit(
                    self.client.update_weights, asdict(update_info)
                )
                # Surface an RPC that failed before the worker entered NCCL rather
                # than broadcasting to a peer that will never receive.
                if future.done():
                    future.result()
                sent = True
                stream = self._current_stream()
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
            except BaseException:
                if sent:  # the transfer started: the group is unusable
                    self.abort()
                raise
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

    def abort(self, timeout: float | None = None) -> bool:
        """Free the transfer group without its peers, bounded (see
        `PyNcclCommunicator.abort`). A later init starts clean."""
        group, self.model_update_group = self.model_update_group, None
        return True if group is None else group.abort(timeout)
