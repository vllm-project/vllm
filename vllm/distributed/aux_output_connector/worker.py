# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side auxiliary-output data plane."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxObject,
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
    object_put_timeout_s,
    retained_objects,
)
from vllm.distributed.aux_output_connector.fields import (
    AuxFieldCapturer,
    FieldCaptureContext,
    select_rows,
)
from vllm.distributed.aux_output_connector.object_store import (
    AuxObjects,
    AuxObjectWriter,
    create_aux_object_store,
)
from vllm.distributed.aux_output_connector.routed_experts import (
    RoutedExpertsBuffer,
    materialize_routed_experts,
    publish_routed_experts,
    routed_experts_keys,
)
from vllm.distributed.aux_output_connector.store import (
    BackgroundBlockObjectStore,
    BlockObjectStore,
)
from vllm.distributed.parallel_state import get_pcp_group, get_pp_group, get_tp_group
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_pin_memory_available

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.pcp_manager import PCPManager


_DEFAULT_ARRAY_POOL_MAX_BYTES = max(
    0, int(os.environ.get("VLLM_AUX_OUTPUT_HOST_POOL_BYTES", str(256 * 1024 * 1024)))
)


class _HostArrayPool:
    """Bounded pool of pre-faulted NumPy host arrays to avoid repeated 4 KiB
    page faults on per-block auxiliary-output copies."""

    def __init__(self, max_bytes: int = _DEFAULT_ARRAY_POOL_MAX_BYTES) -> None:
        self._max_bytes = max_bytes
        self._lock = Lock()
        self._free: dict[tuple[tuple[int, ...], np.dtype[Any]], deque[np.ndarray]] = {}
        self._cached_bytes = 0

    def acquire(self, shape: tuple[int, ...], dtype: np.dtype[Any]) -> np.ndarray:
        dt = np.dtype(dtype)
        with self._lock:
            if bucket := self._free.get((shape, dt)):
                arr = bucket.pop()
                self._cached_bytes -= arr.nbytes
                return arr
        return np.empty(shape, dtype=dt)

    def release(self, arrays: Iterable[np.ndarray]) -> None:
        with self._lock:
            for arr in arrays:
                if arr.base is not None or not arr.flags["C_CONTIGUOUS"]:
                    continue
                if self._cached_bytes + arr.nbytes > self._max_bytes:
                    continue
                self._free.setdefault((arr.shape, arr.dtype), deque()).append(arr)
                self._cached_bytes += arr.nbytes

    def clear(self) -> None:
        with self._lock:
            self._free.clear()
            self._cached_bytes = 0


@dataclass(slots=True)
class _ObjectRun:
    """Rows a request computed since it was last scheduled, with the token id
    each row was computed for, by KV block, and the objects still to write
    from them. Positions computed again, after a failed KV load, go to copies
    of their blocks: the writer may still read objects taken from them."""

    block_size: int
    array_pool: _HostArrayPool | None = None
    end: int = -1
    blocks: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    writes: list[AuxObject] = field(default_factory=list)
    extra_metadata: dict[str, str] = field(default_factory=dict)
    window_start: int = 0
    window_end: int | None = None

    def add(
        self,
        token_start: int,
        fields: dict[str, np.ndarray],
        *,
        extra_metadata: dict[str, str] | None = None,
        row_start: int = 0,
        num_rows: int | None = None,
    ) -> None:
        if extra_metadata:
            self.extra_metadata.update(extra_metadata)
        num_rows = len(fields["token_ids"]) if num_rows is None else num_rows
        if 0 <= self.end < token_start:
            # A step scheduled while drafts were in flight starts after the
            # ones rejected: its rows follow those kept.
            token_start = self.end
        end = token_start + num_rows
        start = max(token_start, self.window_start)
        stop = min(end, self.window_end) if self.window_end is not None else end
        previous_end, self.end = self.end, end
        if stop <= start:
            return
        fields = {
            k: v[start - token_start - row_start : stop - token_start - row_start]
            for k, v in fields.items()
        }
        assert fields and all(len(v) == stop - start for v in fields.values())
        token_start, num_rows = start, stop - start
        size = self.block_size
        if token_start < previous_end:
            for block in range(token_start // size, cdiv(previous_end, size)):
                if (buffer := self.blocks.get(block)) is not None:
                    self.blocks[block] = {k: v.copy() for k, v in buffer.items()}
        position = token_start
        end = token_start + num_rows
        pool = self.array_pool
        while position < end:
            block, offset = divmod(position, size)
            stop = min(end, position - offset + size)
            parts = {
                name: array[position - token_start : stop - token_start]
                for name, array in fields.items()
            }
            count = stop - position
            position = stop
            if count == size:
                if pool is not None:
                    block_dict: dict[str, np.ndarray] = {}
                    for name, part in parts.items():
                        dst = pool.acquire(part.shape, part.dtype)
                        np.copyto(dst, part)
                        block_dict[name] = dst
                    self.blocks[block] = block_dict
                else:
                    self.blocks[block] = {
                        name: part.copy() for name, part in parts.items()
                    }
                continue
            if (buffer := self.blocks.get(block)) is None:
                buffer = self.blocks[block] = {
                    name: (
                        pool.acquire((size, *part.shape[1:]), part.dtype)
                        if pool is not None
                        else np.empty((size, *part.shape[1:]), part.dtype)
                    )
                    for name, part in parts.items()
                }
            for name, part in parts.items():
                buffer[name][offset : offset + count] = part

    def take_ready(self, *, recyclable: list[np.ndarray] | None = None) -> AuxObjects:
        """Objects whose rows are all here. Later writes start at or after
        the start of the last one, so earlier blocks are dropped."""
        if not self.writes:
            return []
        ready = [write for write in self.writes if write[2] <= self.end]
        if not ready:
            return []
        self.writes = [write for write in self.writes if write[2] > self.end]
        size = self.block_size
        objects = [
            (
                key,
                self._fields(start, end),
                {"start": str(start), **self.extra_metadata},
            )
            for key, start, end in ready
        ]
        keep = min(
            (start for _, start, _ in self.writes),
            default=max(start for _, start, _ in ready),
        )
        done = (
            not self.writes
            and self.window_end is not None
            and max(end for _, _, end in ready) >= self.window_end
        )
        evict_blocks = (
            list(self.blocks)
            if done
            else [block for block in self.blocks if block < keep // size]
        )
        for block in evict_blocks:
            evicted = self.blocks.pop(block)
            if recyclable is not None and self.array_pool is not None:
                recyclable.extend(evicted.values())
        return objects

    def _fields(self, start: int, end: int) -> dict[str, np.ndarray]:
        size = self.block_size
        first, offset = divmod(start, size)
        if offset + end - start <= size:
            block = self.blocks[first]
            return {
                name: rows[offset : offset + end - start]
                for name, rows in block.items()
            }
        blocks = [self.blocks[block] for block in range(first, cdiv(end, size))]
        return {
            name: np.concatenate([b[name] for b in blocks])[
                offset : offset + end - start
            ]
            for name in blocks[0]
        }


@dataclass(slots=True)
class _WorkerRequestState:
    aux_output_keys: list[str] = field(default_factory=list)
    # Blocks not in the store: without a key yet, or missing their first rows.
    pending_blocks: list[tuple[int, np.ndarray]] = field(default_factory=list)
    capture_cursor: int | None = None
    scheduled_cursor: int = 0
    emit_cursor: int = 0
    pending_outputs: int = 0
    # Terminal event received; teardown waits for in-flight step outputs.
    finished: bool = False


@dataclass(slots=True)
class PendingAuxOutput:
    """Own one step's R3 snapshot until its asynchronous copy is consumed."""

    connector: AuxOutputWorkerConnector
    request_ids: list[str]
    token_starts: np.ndarray
    query_start_loc: np.ndarray
    # GPU snapshots taken on the main stream.
    routed_experts_gpu: torch.Tensor | None = None
    field_tensors_gpu: dict[str, torch.Tensor] = field(default_factory=dict)
    extra_metadata: dict[str, str] = field(default_factory=dict)
    input_ids_gpu: torch.Tensor | None = None
    # Filled by enqueue_cpu_copy on the output copy stream.
    routed_experts: np.ndarray | None = None
    field_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    input_ids: np.ndarray | None = None
    num_sampled: np.ndarray | None = None
    num_rejected: np.ndarray | None = None
    # Object delivery: the run each request's rows go to.
    runs: dict[str, _ObjectRun] = field(default_factory=dict)
    copy_slices: list[slice] | None = None

    def enqueue_cpu_copy(
        self, num_sampled: np.ndarray, num_rejected: np.ndarray
    ) -> None:
        """Enqueue asynchronous D2H copies; call on the output copy stream."""
        self.num_sampled = num_sampled
        self.num_rejected = num_rejected
        if self.copy_slices == []:
            return
        slot = self.connector._next_d2h_slot()
        if self.routed_experts_gpu is not None:
            self.routed_experts = self.connector._copy_to_pinned_cpu(
                self.routed_experts_gpu, "routed_experts", slot
            )
        for name, tensor in self.field_tensors_gpu.items():
            self.field_arrays[name] = self.connector._copy_to_pinned_cpu(
                tensor, name, slot
            )
        if self.input_ids_gpu is not None:
            self.input_ids = self.connector._copy_to_pinned_cpu(
                self.input_ids_gpu, "input_ids", slot
            )

    def process_output(self) -> dict[str, AuxRequestOutput]:
        return self.connector.process_output(self)

    def take_dropped_objects(self) -> list[str] | None:
        return self.connector.take_dropped_objects()

    def kept_rows(self) -> Iterator[tuple[str, int, int, int, np.ndarray]]:
        """Each request's first position and numbers of scheduled and sampled
        tokens, and the rows of the tokens it kept."""
        routed_experts = self.routed_experts
        assert routed_experts is not None, "auxiliary output CPU copy was not enqueued"
        for request_id, token_start, num_tokens, sampled, kept in self.kept_slices():
            yield request_id, token_start, num_tokens, sampled, routed_experts[kept]

    def kept_slices(self) -> Iterator[tuple[str, int, int, int, slice]]:
        """Each request's first position, scheduled and sampled token counts,
        and row slice in the step batch for the tokens it kept."""
        num_sampled = self.num_sampled
        num_rejected = self.num_rejected
        assert num_sampled is not None and num_rejected is not None, (
            "auxiliary output CPU copy was not enqueued"
        )
        # Use the ModelRunner's actual batch boundaries rather than rebuilding them.
        query_start_loc = self.query_start_loc.tolist()
        for request_id, token_start, start, end, sampled, rejected in zip(
            self.request_ids,
            self.token_starts.tolist(),
            query_start_loc[:-1],
            query_start_loc[1:],
            num_sampled.tolist(),
            num_rejected.tolist(),
            strict=True,
        ):
            request_num_tokens = end - start
            assert request_num_tokens > 0, (
                "auxiliary output request token count must be positive"
            )
            # Capture precedes speculative acceptance, so discard the rejected
            # suffix. Batch boundaries still span the full executed range.
            assert 0 <= rejected <= request_num_tokens, (
                "auxiliary output rejected-token count is invalid"
            )
            yield (
                request_id,
                token_start,
                request_num_tokens,
                sampled,
                slice(start, end - rejected),
            )


class AuxOutputWorkerConnector(ABC):
    """Own capture and backend resources on the output worker. An instance
    delivers every request's rows one way, chosen at construction by
    `get_aux_output_connector`."""

    # Class-level defaults keep unit tests constructing subclasses via
    # `object.__new__` safe without duplicating internal ring state.
    _d2h_slot_cursor: int = 0
    _pinned_slabs: dict[tuple[str, int], torch.Tensor] | None = None
    _max_num_batched_tokens: int = 0
    _field_capturer: AuxFieldCapturer | None = None
    _uses_aux_hidden_states: bool = False
    _pcp_manager: PCPManager | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        pcp_manager: PCPManager | None = None,
    ) -> None:
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        aux_cfg = vllm_config.aux_output_config
        self._model = model
        self._pcp_manager = pcp_manager
        self._capturer: RoutedExpertsCapturer | None = None
        if aux_cfg.enable_return_routed_experts:
            capturer = RoutedExpertsCapturer(
                max_num_batched_tokens=max_num_batched_tokens, vllm_config=vllm_config
            )
            layer_ids = bind_routed_experts_capturer(model, capturer)
            if aux_cfg.compact_layers:
                capturer.set_capture_layers(layer_ids)
            self._capturer = capturer
        tap_layers = getattr(aux_cfg, "intermediate_hidden_state_layers", ())
        if tap_layers:
            hf_text_cfg = getattr(
                getattr(vllm_config, "model_config", None), "hf_text_config", None
            )
            configure_hidden_state_layers(
                model,
                tap_layers,
                num_hidden_layers=getattr(hf_text_cfg, "num_hidden_layers", None),
                spec_config=getattr(vllm_config, "speculative_config", None),
            )
            self._uses_aux_hidden_states = True
        # Field binders are bound on the owning output rank in
        # `initialize_output_storage` so non-last PP / non-zero TP ranks stay
        # free of capture hooks.
        self._field_capturer = None
        self._vllm_config = vllm_config
        self._generation = 0
        self._step_metadata: AuxOutputConnectorMetadata | None = None
        # Steps whose asynchronous copy has not been consumed yet. The engine
        # consumes step outputs in order, so at most max_concurrent_batches
        # are outstanding; guarded by _lock against the output thread.
        self._pending_outputs: list[PendingAuxOutput] = []
        self._lock = Lock()
        self._max_concurrent_batches = vllm_config.max_concurrent_batches
        self._max_num_batched_tokens = max_num_batched_tokens
        # Ring buffer of pinned host slabs for asynchronous device-to-host copies.
        self._d2h_slot_cursor = 0
        self._pinned_slabs = {}

    @property
    def uses_aux_hidden_states(self) -> bool:
        """Whether the model forward must return auxiliary hidden states."""
        return self._uses_aux_hidden_states

    def _next_d2h_slot(self) -> int:
        slot = self._d2h_slot_cursor
        self._d2h_slot_cursor = (slot + 1) % max(self._max_concurrent_batches, 1)
        return slot

    def _copy_to_pinned_cpu(
        self, src: torch.Tensor, field_name: str, slot: int
    ) -> np.ndarray:
        slabs = self._pinned_slabs
        if slabs is None:
            slabs = self._pinned_slabs = {}
        pin_memory = src.device.type != "cpu" and is_pin_memory_available()
        key = (field_name, slot)
        slab = slabs.get(key)
        need_rows = src.shape[0]
        trailing = src.shape[1:]
        if (
            slab is None
            or slab.dtype != src.dtype
            or slab.shape[1:] != trailing
            or slab.shape[0] < need_rows
            or (pin_memory and not slab.is_pinned())
        ):
            alloc_rows = max(need_rows, slab.shape[0] * 2 if slab is not None else 0)
            if self._max_num_batched_tokens > 0:
                alloc_rows = min(
                    alloc_rows, max(need_rows, self._max_num_batched_tokens)
                )
            slab = torch.empty(
                (alloc_rows, *trailing),
                dtype=src.dtype,
                device="cpu",
                pin_memory=pin_memory,
            )
            slabs[key] = slab
        dst = slab[:need_rows]
        dst.copy_(src, non_blocking=pin_memory)
        if pin_memory:
            src.record_stream(torch.accelerator.current_stream(src.device))
        return dst.numpy()

    @abstractmethod
    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Create the output data plane once the KV cache layout is resolved."""

    @abstractmethod
    def _owns_output(self) -> bool:
        """Whether this rank owns the output data plane."""

    @abstractmethod
    def _track_output(self, pending: PendingAuxOutput) -> None:
        """Record a new step output of the requests it covers."""

    @abstractmethod
    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Commit one consumed R3 snapshot and build request outputs."""

    @abstractmethod
    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> Any:
        """Apply one scheduler step's metadata, under `_lock`."""

    @abstractmethod
    def _close_output_storage(self) -> Callable[[], None] | None: ...

    def _capture_slices(self, input_batch: InputBatch) -> list[slice] | None:
        return None

    def prepare_output(
        self,
        input_batch: InputBatch,
        capture_ctx: FieldCaptureContext | None = None,
    ) -> PendingAuxOutput | None:
        """Snapshot one step's auxiliary tensors for asynchronous CPU transfer.

        Called on every TP rank of the output PP stage so collective field
        binders (such as vocab-parallel `topk_logprobs`) run in lockstep;
        non-owning TP ranks drop their local results and return `None`.
        """
        if self._step_metadata is None:
            return None
        self._restore_pcp_rows()
        if not self._owns_output() and self._field_capturer is None:
            return None

        request_ids = list(input_batch.req_ids)
        query_start_loc = input_batch.query_start_loc_np[: len(request_ids) + 1]
        num_rows = int(query_start_loc[-1])
        slices = self._capture_slices(input_batch)
        capture_ctx = replace(capture_ctx or FieldCaptureContext(), row_slices=slices)
        field_tensors_gpu: dict[str, torch.Tensor] = {}
        extra_metadata: dict[str, str] = {}
        if self._field_capturer is not None and slices != []:
            field_tensors_gpu, extra_metadata = self._field_capturer.snapshot(
                num_rows, capture_ctx
            )
        if not self._owns_output():
            return None
        routed_experts_gpu = (
            select_rows(self._capturer.snapshot_routing_data(num_rows), slices)
            if self._capturer is not None and slices != []
            else None
        )
        pending_output = PendingAuxOutput(
            connector=self,
            request_ids=request_ids,
            token_starts=input_batch.num_computed_tokens_np,
            query_start_loc=query_start_loc,
            routed_experts_gpu=routed_experts_gpu,
            field_tensors_gpu=field_tensors_gpu,
            extra_metadata=extra_metadata,
            copy_slices=slices,
        )
        with self._lock:
            assert len(self._pending_outputs) < self._max_concurrent_batches, (
                "auxiliary output step outputs are not consumed in order"
            )
            self._pending_outputs.append(pending_output)
            self._track_output(pending_output)
        if pending_output.runs and pending_output.copy_slices != []:
            # The next step overwrites the input buffer in stream order after
            # this copy.
            ids = input_batch.input_ids[:num_rows]
            pending_output.input_ids_gpu = (
                ids.clone() if slices is None else select_rows(ids, slices)
            )
        return pending_output

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        return None

    def flush(self, timeout_s: float | None = None) -> None:  # noqa: B027
        """Wait for all queued auxiliary-output writes to finish."""

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        """Apply one scheduler step's request and block-hash updates.

        While an unconsumed step covers a finished request, its teardown is
        deferred to that step's process_output.
        """
        self._step_metadata = metadata
        if not self._owns_output() or metadata is None:
            return
        assert not metadata.requests.keys() & metadata.finished_requests, (
            "auxiliary output request cannot run and finish in one step"
        )
        assert metadata.generation >= self._generation, (
            "auxiliary output metadata generation moved backwards"
        )
        with self._lock:
            deferred = self._apply_metadata(metadata)
        if deferred is not None:
            self._flush_deferred_put(deferred)

    def _flush_deferred_put(self, deferred: Any) -> None:  # noqa: B027
        pass

    @staticmethod
    def _is_output_rank() -> bool:
        return get_tp_group().is_first_rank and get_pcp_group().is_first_rank

    def _restore_pcp_rows(self) -> None:
        """Restore the step's PCP-sharded rows on the output TP rank's group."""
        # Each PCP group has a fixed TP rank. Only the TP0 group has an output
        # owner, and all PCP ranks in that group must contribute their rows.
        if (
            self._pcp_manager is None
            or self._capturer is None
            or not get_tp_group().is_first_rank
        ):
            return
        self._pcp_manager.restore_buffer(self._capturer.device_buffer)

    def close(self) -> None:
        with self._lock:
            self._pending_outputs.clear()
            if self._pinned_slabs is not None:
                self._pinned_slabs.clear()
            cleanup = self._close_output_storage()
        if cleanup is not None:
            cleanup()


class InlineAuxOutputWorkerConnector(AuxOutputWorkerConnector):
    """Return rows inline: keep them per KV block and hand each request's
    accepted rows to the scheduler."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        pcp_manager: PCPManager | None = None,
    ) -> None:
        super().__init__(vllm_config=vllm_config, model=model, pcp_manager=pcp_manager)
        self._store: BackgroundBlockObjectStore | None = None
        self._buffer: RoutedExpertsBuffer | None = None
        self._requests: dict[str, _WorkerRequestState] = {}

    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Create the output data plane once the KV cache layout is resolved."""
        # Every TP and PCP rank participates in capture collectives, but only
        # the executor output rank owns the auxiliary output data plane.
        if not self._is_output_rank():
            return

        vllm_config = self._vllm_config
        assert self._capturer is not None
        shape_per_token = self._capturer.shape_per_token
        dtype: np.dtype[Any] = np.dtype(self._capturer.output_dtype_name)
        num_objects, hash_block_size = retained_objects(vllm_config, kv_cache_config)
        block_nbytes = hash_block_size * int(np.prod(shape_per_token)) * dtype.itemsize
        max_bytes = num_objects * block_nbytes
        self._store = BackgroundBlockObjectStore(
            BlockObjectStore(max_bytes=max_bytes, object_nbytes=block_nbytes),
            max_pending_batches=2 * vllm_config.scheduler_config.max_num_seqs,
        )
        self._buffer = RoutedExpertsBuffer(
            dtype,
            shape_per_token,
            hash_block_size,
            vllm_config.scheduler_config.max_num_seqs,
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.max_concurrent_batches,
        )

    def _owns_output(self) -> bool:
        return self._buffer is not None

    def _track_output(self, pending: PendingAuxOutput) -> None:
        for request_id in pending.request_ids:
            self._requests[request_id].pending_outputs += 1

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Commit one consumed R3 snapshot and build request outputs.

        Request teardown deferred by begin_step is completed here once no
        in-flight step covers the request.
        """
        with self._lock:
            if (
                self._buffer is None
                or self._store is None
                or pending not in self._pending_outputs
            ):
                return {}
            teardown = []
            release_keys: list[str] = []
            try:
                outputs = self._commit_output(pending)
            finally:
                self._pending_outputs.remove(pending)
                for request_id in pending.request_ids:
                    state = self._requests[request_id]
                    state.pending_outputs -= 1
                    if state.pending_outputs == 0 and state.finished:
                        teardown.append(request_id)
                        release_keys.extend(reversed(state.aux_output_keys))
            if teardown:
                self._publish_blocks([], release_keys=release_keys)
                self._teardown(teardown)
            return outputs

    def _commit_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        buffer = self._buffer
        store = self._store
        assert buffer is not None and store is not None

        # Publish the whole batch before materializing any consumer output.
        materialize_outputs: list[tuple[str, int, int]] = []
        block_batches = []
        outputs: dict[str, AuxRequestOutput] = {}

        for request_id, token_start, num_tokens, sampled, rows in pending.kept_rows():
            state = self._requests[request_id]
            capture_start = token_start
            capture_cursor = state.capture_cursor
            if capture_cursor is None:
                capture_cursor = capture_start

            assert capture_start >= capture_cursor, (
                "auxiliary output capture moved backwards"
            )
            if capture_start > capture_cursor:
                # Reattach after an optimistically scheduled suffix was rejected.
                assert capture_cursor < state.scheduled_cursor, (
                    "auxiliary output capture has an unbacked token gap"
                )
                capture_start = capture_cursor

            emit_start = state.emit_cursor
            # Complete blocks without keys remain pending until a hash update.
            completed = buffer.capture(request_id, capture_start, rows)
            token_end = capture_start + len(rows)
            state.capture_cursor = token_end
            state.scheduled_cursor = token_start + num_tokens
            block_batches.append((state, completed))

            if sampled > 0 and emit_start <= token_end:
                if emit_start >= capture_start:
                    # Detach from the reusable pinned D2H ring slab before the
                    # next step overwrites it.
                    outputs[request_id] = AuxRequestOutput(
                        emit_start, rows[emit_start - capture_start :].copy()
                    )
                    state.emit_cursor = token_end
                else:
                    materialize_outputs.append((request_id, emit_start, token_end))

        # A consumer may reuse a block produced earlier in the same batch.
        self._publish_blocks(block_batches)

        for request_id, emit_start, token_end in materialize_outputs:
            rows = self._read_rows(request_id, emit_start, token_end)
            outputs[request_id] = AuxRequestOutput(emit_start, rows)
            self._requests[request_id].emit_cursor = token_end
        return outputs

    def _read_rows(self, request_id: str, position: int, token_end: int) -> np.ndarray:
        """Copy rows from the blocks the request holds, the others from the store."""
        store, buffer = self._store, self._buffer
        assert store is not None and buffer is not None
        block_size = buffer.block_size
        state = self._requests[request_id]
        held = state.pending_blocks + buffer.tail(request_id)
        parts = []
        for start, rows in (*held, (token_end, None)):
            if position < start:
                first, last = position // block_size, cdiv(start, block_size)
                assert last <= len(state.aux_output_keys), (
                    "auxiliary output range is unavailable: "
                    f"request={request_id}, range=[{position}, {start})"
                )
                stored = materialize_routed_experts(
                    store,
                    state.aux_output_keys[first:last],
                    shape_per_token=buffer.shape_per_token,
                    dtype=buffer.dtype,
                )
                offset = first * block_size
                parts.append(stored[position - offset : start - offset])
                position = start
            if rows is not None and position < start + len(rows):
                parts.append(rows[position - start :].copy())
                position = start + len(rows)
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    def _publish_blocks(
        self,
        batches: list[tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]],
        retain_keys: Sequence[str] = (),
        release_keys: Sequence[str] = (),
    ) -> None:
        store = self._store
        buffer = self._buffer
        assert store is not None and buffer is not None
        ready_batches = []
        for state, completed in batches:
            keyed_end = len(state.aux_output_keys) * buffer.block_size
            ready, pending = [], []
            for start, rows in state.pending_blocks + completed:
                # Shorter if KV was loaded up to mid-block: only for this request.
                full = len(rows) == buffer.block_size
                if full and start < keyed_end:
                    ready.append((start, rows))
                elif full or start + len(rows) > state.emit_cursor:
                    pending.append((start, buffer.retain_block(rows)))
                else:
                    buffer.release_block(rows)
            state.pending_blocks = pending
            if ready:
                ready_batches.append((state.aux_output_keys, ready))
        if ready_batches or retain_keys or release_keys:
            publish_routed_experts(
                store,
                batches=ready_batches,
                block_size=buffer.block_size,
                retain_keys=retain_keys,
                release_keys=release_keys,
            )
        for _, blocks in ready_batches:
            for _, rows in blocks:
                buffer.release_block(rows)

    def _teardown(self, request_ids: Iterable[str]) -> None:
        """Drop finished requests' temporary state after publishing key releases."""
        buffer = self._buffer
        assert buffer is not None
        for request_id in request_ids:
            state = self._requests.pop(request_id)
            for _, rows in state.pending_blocks:
                buffer.release_block(rows)
            buffer.discard(request_id)

    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> None:
        assert self._buffer is not None
        namespace = str(self._generation)
        hashes = metadata.retained_block_hashes or ()
        retained_keys = routed_experts_keys(hashes, namespace)
        hashes = metadata.released_block_hashes or ()
        release_keys = routed_experts_keys(hashes, namespace)
        if metadata.generation > self._generation:
            # A generation change follows a prefix-cache reset, which the
            # scheduler only performs once all model output is consumed.
            assert not self._pending_outputs, (
                "auxiliary output generation changed with output in flight"
            )
            release_keys.extend(
                key
                for state in self._requests.values()
                for key in reversed(state.aux_output_keys)
            )
            self._buffer.reset()
            self._requests.clear()
            self._generation = metadata.generation
        for request_id, emit_start in metadata.requests.items():
            state = self._requests.setdefault(
                request_id, _WorkerRequestState(emit_cursor=emit_start)
            )
            if state.pending_outputs == 0:
                # In-flight steps leave the worker cursor behind the
                # scheduler's optimistic view; only check settled requests.
                assert emit_start <= state.emit_cursor, (
                    "auxiliary output Scheduler emit cursor moved ahead"
                )
        block_batches: list[
            tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]
        ] = []
        for request_id, block_hashes in metadata.block_hashes.items():
            state = self._requests[request_id]
            keys = routed_experts_keys(block_hashes, str(self._generation))
            state.aux_output_keys.extend(keys)
            retained_keys.extend(keys)
            block_batches.append((state, []))
        finished_now: list[str] = []
        for request_id in metadata.finished_requests:
            state = self._requests[request_id]
            state.finished = True
            if state.pending_outputs:
                continue
            finished_now.append(request_id)
            release_keys.extend(reversed(state.aux_output_keys))
        self._publish_blocks(block_batches, retained_keys, release_keys)
        self._teardown(finished_now)

    def _close_output_storage(self) -> None:
        if self._store is not None:
            try:
                self._store.close()
            finally:
                self._store = None


class ObjectAuxOutputWorkerConnector(AuxOutputWorkerConnector):
    """Deliver rows as objects: keep each request's rows in its run and hand
    the objects the scheduler names to the writer."""

    _array_pool: _HostArrayPool | None = None

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        pcp_manager: PCPManager | None = None,
    ) -> None:
        super().__init__(vllm_config=vllm_config, model=model, pcp_manager=pcp_manager)
        self._writer: AuxObjectWriter | None = None
        self._runs: dict[str, _ObjectRun] = {}
        # Finite windows only; the rows of other requests are all captured.
        self._capture_windows: dict[str, tuple[int, int]] = {}
        self._window_generation = -1
        speculative = getattr(vllm_config, "speculative_config", None)
        self._position_slack = (
            self._max_concurrent_batches * speculative.num_speculative_tokens
            if speculative is not None
            else 0
        )
        self._array_pool = _HostArrayPool()
        self._submit_lock = Lock()
        self._submit_queue: deque[
            tuple[AuxObjectWriter, AuxObjects, list[np.ndarray]]
        ] = deque()

    def _drain_submit_queue(self) -> None:
        # Drain under _submit_lock so writer.put() preserves take_ready() FIFO order.
        pool = self._array_pool
        with self._submit_lock:
            while True:
                with self._lock:
                    if not self._submit_queue:
                        return
                    writer, objects, recyclable = self._submit_queue.popleft()
                if recyclable and pool is not None:
                    writer.put(objects, on_done=lambda a=recyclable: pool.release(a))
                else:
                    writer.put(objects)

    def initialize_output_storage(self, kv_cache_config: KVCacheConfig) -> None:
        """Connect the object store once the KV cache layout is resolved."""
        # Non-last PP stages never hold LM-head inputs or write objects.
        if not get_pp_group().is_last_rank:
            return
        is_output_rank = self._is_output_rank()
        config = self._vllm_config.aux_output_config
        if config.aux_fields:
            capturer = AuxFieldCapturer(
                self._model, self._vllm_config, is_output_rank=is_output_rank
            )
            if capturer.has_fields:
                self._field_capturer = capturer
        # Every TP and PCP rank participates in capture collectives, but only
        # the executor output rank (TP0, PCP0 on last PP stage) writes objects.
        if not is_output_rank:
            return
        self._writer = AuxObjectWriter(
            create_aux_object_store(
                config.object_store, config.object_store_extra_config
            ),
            timeout_s=object_put_timeout_s(),
        )

    def _owns_output(self) -> bool:
        return self._writer is not None

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        # All TP ranks need identical row selections for collective field binders.
        if metadata is not None:
            if metadata.generation > self._window_generation:
                self._capture_windows.clear()
                self._window_generation = metadata.generation
            for request_id in metadata.finished_requests:
                self._capture_windows.pop(request_id, None)
            self._capture_windows.update(metadata.object_windows or {})
        super().begin_step(metadata)

    def _capture_slices(self, input_batch: InputBatch) -> list[slice] | None:
        if not self._capture_windows:
            return None
        selected: list[slice] = []
        for i, request_id in enumerate(input_batch.req_ids):
            lo, hi = map(int, input_batch.query_start_loc_np[i : i + 2])
            if (window := self._capture_windows.get(request_id)) is not None:
                if window[1] <= window[0]:
                    continue
                upper = int(input_batch.num_computed_tokens_np[i])
                # Unresolved draft rejections can lower the position by the slack.
                lower = max(0, upper - self._position_slack)
                lo, hi = lo + max(0, window[0] - upper), min(hi, lo + window[1] - lower)
            if lo < hi:
                if selected and selected[-1].stop == lo:
                    selected[-1] = slice(selected[-1].start, hi)
                else:
                    selected.append(slice(lo, hi))
        num_rows = int(input_batch.query_start_loc_np[len(input_batch.req_ids)])
        return None if selected == [slice(0, num_rows)] else selected

    def _track_output(self, pending: PendingAuxOutput) -> None:
        pending.runs = {
            request_id: self._runs[request_id] for request_id in pending.request_ids
        }

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Add one consumed R3 snapshot to the runs it covers and write the
        objects whose rows are all there. Returns no rows."""
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        has_submit = False
        with self._lock:
            try:
                if self._writer is None or pending not in self._pending_outputs:
                    return {}
                # Empty if no request of the step collects any of its rows.
                arrays: dict[str, np.ndarray] = {}
                if pending.input_ids is not None:
                    arrays["token_ids"] = pending.input_ids
                if pending.routed_experts is not None:
                    arrays["routed_experts"] = pending.routed_experts
                arrays.update(pending.field_arrays)
                # The batch row of each captured one, if only some were.
                captured = None
                if spans := pending.copy_slices:
                    captured = np.concatenate(
                        [np.arange(s.start, s.stop) for s in spans]
                    )
                for request_id, token_start, _, _, kept in pending.kept_slices():
                    run = pending.runs[request_id]
                    selected, row_start = kept, 0
                    if captured is not None:
                        lo = int(np.searchsorted(captured, kept.start))
                        hi = int(np.searchsorted(captured, kept.stop))
                        selected = slice(lo, hi)
                        row_start = int(captured[lo]) - kept.start if lo < hi else 0
                    run.add(
                        token_start,
                        {name: rows[selected] for name, rows in arrays.items()},
                        extra_metadata=pending.extra_metadata,
                        row_start=row_start,
                        num_rows=kept.stop - kept.start,
                    )
                    objects.extend(run.take_ready(recyclable=recyclable))
                if objects and self._writer is not None:
                    self._submit_queue.append((self._writer, objects, recyclable))
                    has_submit = True
            finally:
                if pending in self._pending_outputs:
                    self._pending_outputs.remove(pending)
                pending.routed_experts_gpu = None
                pending.field_tensors_gpu.clear()
                pending.input_ids_gpu = None
        if has_submit:
            self._drain_submit_queue()
        return {}

    def take_dropped_objects(self) -> list[str] | None:
        """Keys of the objects the writer dropped since the last call."""
        writer = self._writer
        return (writer.take_dropped() or None) if writer is not None else None

    def flush(self, timeout_s: float | None = None) -> None:
        """Wait for all queued asynchronous object-store writes to complete."""
        if hasattr(self, "_submit_lock"):
            self._drain_submit_queue()
        writer = self._writer
        if writer is not None:
            writer.flush(timeout_s=timeout_s)

    def _flush_deferred_put(self, deferred: bool) -> None:
        if deferred:
            self._drain_submit_queue()

    def _apply_metadata(self, metadata: AuxOutputConnectorMetadata) -> bool | None:
        objects: AuxObjects = []
        recyclable: list[np.ndarray] = []
        for request_id, writes in (metadata.object_writes or {}).items():
            run = self._runs[request_id]
            run.writes.extend(writes)
            objects.extend(run.take_ready(recyclable=recyclable))
        if metadata.generation > self._generation:
            # A generation change follows a prefix-cache reset, which the
            # scheduler only performs once all model output is consumed.
            assert not self._pending_outputs, (
                "auxiliary output generation changed with output in flight"
            )
            self._runs.clear()
            self._generation = metadata.generation
        # Step outputs in flight keep the runs they cover; blocks still
        # referenced by queued writer batches are released naturally via GC.
        for request_id in metadata.finished_requests:
            self._runs.pop(request_id)
        pool = self._array_pool
        for request_id in metadata.object_runs or ():
            start, end = (metadata.object_windows or {}).get(request_id, (0, None))
            self._runs[request_id] = _ObjectRun(
                metadata.object_block_size,
                array_pool=pool,
                window_start=start,
                window_end=end,
            )
        if objects and self._writer is not None:
            self._submit_queue.append((self._writer, objects, recyclable))
            return True
        return None

    def _close_output_storage(self) -> Callable[[], None]:
        writer, self._writer = self._writer, None
        self._submit_queue.clear()
        array_pool = self._array_pool

        def _cleanup() -> None:
            try:
                if writer is not None:
                    writer.close()
            finally:
                if array_pool is not None:
                    array_pool.clear()

        return _cleanup


def configure_hidden_state_layers(
    model: torch.nn.Module,
    layers: tuple[int, ...],
    *,
    num_hidden_layers: int | None = None,
    spec_config: Any = None,
) -> None:
    """Configure model layer taps without overriding an active drafter layout."""
    from vllm.model_executor.models.interfaces import (
        get_eagle_decoder,
        supports_eagle3,
    )

    if not supports_eagle3(model):
        raise ValueError("Nonnegative hidden_state_layer_ids require SupportsEagle3.")
    decoder = get_eagle_decoder(model)
    end_layer = getattr(decoder, "end_layer", None)
    limit = end_layer if isinstance(end_layer, int) else num_hidden_layers
    if isinstance(limit, int) and layers[-1] > limit:
        raise ValueError("hidden_state_layer_ids exceed the model's layer count.")
    if spec_config is not None and spec_config.uses_aux_hidden_states:
        from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
            get_eagle3_aux_layers_from_config,
        )

        drafter_layers = (
            getattr(decoder, "aux_hidden_state_layers", None)
            or get_eagle3_aux_layers_from_config(spec_config)
            or model.get_eagle3_default_aux_hidden_state_layers()
        )
        if layers != tuple(drafter_layers):
            raise ValueError(
                "hidden_state_layer_ids must match the drafter's auxiliary layers."
            )
    else:
        model.set_aux_hidden_state_layers(layers)


def get_aux_output_connector(
    model: torch.nn.Module,
    vllm_config: VllmConfig,
    pcp_manager: PCPManager | None = None,
) -> AuxOutputWorkerConnector:
    """The worker connector of the instance's delivery: objects when
    `AuxOutputConfig.object_key_prefix` is set, else inline rows."""
    if vllm_config.aux_output_config.object_key_prefix is not None:
        cls: type[AuxOutputWorkerConnector] = ObjectAuxOutputWorkerConnector
    else:
        cls = InlineAuxOutputWorkerConnector
    return cls(model=model, vllm_config=vllm_config, pcp_manager=pcp_manager)


def attach_aux_output_connector(runner: Any) -> AuxOutputWorkerConnector | None:
    """Create and bind the runner's AuxOutput connector once enabled."""
    connector = runner.aux_output_connector
    if connector is None and runner.vllm_config.aux_output_config.enabled:
        connector = get_aux_output_connector(
            runner.model, runner.vllm_config, getattr(runner, "pcp_manager", None)
        )
        runner.aux_output_connector = connector
        if connector.uses_aux_hidden_states:
            runner.use_aux_hidden_state_outputs = True
    return connector
