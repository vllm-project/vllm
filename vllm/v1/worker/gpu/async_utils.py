# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import ctypes
import functools
from collections import deque
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.platforms import current_platform
from vllm.utils.inflight_d2h import has_inflight_d2h
from vllm.utils.platform_utils import is_uva_available
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
from vllm.v1.outputs import (
    AsyncModelRunnerOutput,
    KVConnectorOutput,
    LogprobsTensors,
    ModelRunnerOutput,
    PoolerOutput,
)
from vllm.v1.worker.gpu.sample.output import SamplerOutput, SamplingMaskTensors
from vllm.v1.worker.utils import raise_if_nan_logits

if TYPE_CHECKING:
    from vllm.distributed.aux_output_connector.worker import PendingAuxOutput
    from vllm.distributed.kv_transfer.kv_checksum.worker import PendingKVChecksums
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass(frozen=True, slots=True)
class StepTimingSample:
    forward_ms: float
    drafter_ms: float
    num_target_tokens: int
    num_reqs: int
    full_cudagraph: bool
    # KV tokens the step's attention reads: context plus scheduled tokens.
    num_kv_tokens: int = 0


def _timing_event() -> torch.Event:
    return torch.Event(enable_timing=True)


@dataclass(slots=True)
class StepTimingEvents:
    forward_start: torch.Event = field(default_factory=_timing_event)
    forward_end: torch.Event = field(default_factory=_timing_event)
    drafter_start: torch.Event = field(default_factory=_timing_event)
    drafter_end: torch.Event = field(default_factory=_timing_event)


class StepTimingCollector:
    """Times the steps run inside `collect`; record calls no-op outside it.

    Every step gets its own events, so the steps queue back-to-back and the
    block resolves them all behind one sync on the way out.
    """

    def __init__(self):
        self._collecting = False
        self._step: StepTimingEvents | None = None
        self._batch = (False, 0, 0, 0)
        self._timed: list[tuple[StepTimingEvents, tuple[bool, int, int, int]]] = []

    @contextlib.contextmanager
    def collect(self) -> Generator[list[StepTimingSample]]:
        """Time every step run in this block.

        The yielded list holds one sample per timed step once the block exits;
        it stays empty inside the block, where the timings are still on device.
        """
        samples: list[StepTimingSample] = []
        self._collecting = True
        try:
            yield samples
        finally:
            self._collecting = False
            timed, self._timed, self._step = self._timed, [], None
        if not timed:
            return
        # Same stream, issue order: once the last step is done, so are the rest.
        timed[-1][0].drafter_end.synchronize()
        samples.extend(
            StepTimingSample(
                events.forward_start.elapsed_time(events.forward_end),
                events.drafter_start.elapsed_time(events.drafter_end),
                num_target_tokens,
                num_reqs,
                full_cudagraph,
                num_kv_tokens,
            )
            for events, (
                full_cudagraph,
                num_target_tokens,
                num_reqs,
                num_kv_tokens,
            ) in timed
        )

    def record_batch(self, input_batch: "InputBatch", full_cudagraph: bool) -> None:
        """Costs from different execution modes must not share a cost curve."""
        if not self._collecting:
            return
        num_reqs = input_batch.num_reqs
        num_kv_tokens = int(input_batch.num_computed_tokens_np[:num_reqs].sum())
        self._batch = (
            full_cudagraph,
            input_batch.num_tokens,
            num_reqs,
            num_kv_tokens + input_batch.num_tokens,
        )

    def forward_start(self) -> None:
        if self._collecting:
            self._step = StepTimingEvents()
            self._step.forward_start.record()

    def forward_end(self) -> None:
        if self._step is not None:
            self._step.forward_end.record()

    def drafter_start(self) -> None:
        if self._step is not None:
            self._step.drafter_start.record()

    def drafter_end(self) -> None:
        """Ends the step: only steps that reach here have a draft cost."""
        if self._step is not None:
            self._step.drafter_end.record()
            self._timed.append((self._step, self._batch))
            self._step = None


class AsyncOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        sampler_output: SamplerOutput,
        num_sampled_tokens: torch.Tensor,
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
        check_ep_fault: bool,
        pending_aux_output: "PendingAuxOutput | None",
        num_drafted_tokens_per_req: torch.Tensor | None = None,
        num_verified_tokens_per_req: torch.Tensor | None = None,
        take_kv_transfer_results: Callable[[ModelRunnerOutput], None] | None = None,
    ):
        self.take_kv_transfer_results = take_kv_transfer_results
        # NOTE(woosuk): We must retain references to the GPU tensors,
        # as the copy operations are performed on a different CUDA stream than
        # the one where the tensors were created.
        self.model_runner_output = model_runner_output
        self.sampler_output = sampler_output
        self.copy_stream = copy_stream
        self.num_sampled_tokens = num_sampled_tokens
        self.pending_aux_output = pending_aux_output
        self.num_drafted_tokens_per_req = num_drafted_tokens_per_req
        self.num_verified_tokens_per_req = num_verified_tokens_per_req
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)
        self._has_fault: np.ndarray | None = None
        self._has_fault_gpu: torch.Tensor | None = None
        if check_ep_fault:
            # Computed on the main stream: the copy stream only carries copies.
            self._has_fault_gpu = get_ep_all2all_manager().query_fault()

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)

            self.sampled_token_ids = async_copy_to_np(sampler_output.sampled_token_ids)
            self.logprobs_tensors: LogprobsTensors | None = None
            if sampler_output.logprobs_tensors is not None:
                self.logprobs_tensors = (
                    sampler_output.logprobs_tensors.to_cpu_nonblocking()
                )
            self.num_nans: np.ndarray | None = None
            if sampler_output.num_nans is not None:
                self.num_nans = async_copy_to_np(sampler_output.num_nans)
            self.num_sampled_tokens_np = async_copy_to_np(num_sampled_tokens)
            self.num_drafted_tokens_per_req_np = (
                async_copy_to_np(num_drafted_tokens_per_req)
                if num_drafted_tokens_per_req is not None
                else None
            )
            self.num_verified_tokens_per_req_np = (
                async_copy_to_np(num_verified_tokens_per_req)
                if num_verified_tokens_per_req is not None
                else None
            )
            self.sampling_mask_tensors: SamplingMaskTensors | None = None
            if sampler_output.sampling_mask_tensors is not None:
                self.sampling_mask_tensors = (
                    sampler_output.sampling_mask_tensors.to_cpu_nonblocking()
                )
            self.prompt_logprobs_dict = {
                k: v.to_cpu_nonblocking() if v is not None else None
                for k, v in self.model_runner_output.prompt_logprobs_dict.items()
            }
            token_id_logprobs = self.model_runner_output.prompt_token_id_logprobs_dict
            self.prompt_token_id_logprobs_dict = {
                k: v.to("cpu", non_blocking=True) for k, v in token_id_logprobs.items()
            }
            if self.pending_aux_output is not None:
                self.pending_aux_output.enqueue_cpu_copy(
                    num_sampled=self.num_sampled_tokens_np,
                    num_rejected=async_copy_to_np(sampler_output.num_rejected),
                )
            if self._has_fault_gpu is not None:
                self._has_fault = async_copy_to_np(self._has_fault_gpu)
            self.copy_event.record(copy_stream)

    def wait_for_stream(self, main_stream: torch.Stream) -> None:
        """Delay output readiness until work queued on main_stream completes."""
        self.copy_stream.wait_stream(main_stream)
        self.copy_event.record(self.copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        try:
            self.copy_event.synchronize()
        finally:
            if self.take_kv_transfer_results is not None:
                # Include transfers that finished while the GPU ran this step.
                # On failure, they are reported with the step's KV output.
                self.take_kv_transfer_results(self.model_runner_output)

        # NOTE(woosuk): The following code is to ensure compatibility with
        # the existing model runner.
        # Going forward, we should keep the data structures as NumPy arrays
        # rather than Python lists.
        sampled_token_ids: list[list[int]] = self.sampled_token_ids.tolist()
        num_sampled_tokens: list[int] = self.num_sampled_tokens_np.tolist()
        for token_ids, num_tokens in zip(sampled_token_ids, num_sampled_tokens):
            del token_ids[num_tokens:]
        self.model_runner_output.sampled_token_ids = sampled_token_ids
        if self.num_drafted_tokens_per_req_np is not None:
            assert self.num_verified_tokens_per_req_np is not None
            num_drafted = self.num_drafted_tokens_per_req_np.tolist()
            num_verified = self.num_verified_tokens_per_req_np.tolist()
            self.model_runner_output.num_drafted_tokens_per_req = num_drafted
            self.model_runner_output.num_verified_tokens_per_req = num_verified

        if self.sampling_mask_tensors is not None:
            self.model_runner_output.sampling_masks = (
                self.sampling_mask_tensors.tolists(self.num_sampled_tokens_np)
            )

        if self.num_nans is not None:
            self.model_runner_output.num_nans_in_logits = dict(
                zip(self.model_runner_output.req_ids, self.num_nans.tolist())
            )
            if envs.VLLM_RAISE_ON_LOGIT_NANS:
                raise_if_nan_logits(self.model_runner_output.num_nans_in_logits)

        if self.logprobs_tensors is not None:
            self.model_runner_output.logprobs = self.logprobs_tensors.tolists()
        self.model_runner_output.prompt_logprobs_dict = self.prompt_logprobs_dict
        self.model_runner_output.prompt_token_id_logprobs_dict = (
            self.prompt_token_id_logprobs_dict
        )
        if self.pending_aux_output is not None:
            self.model_runner_output.aux_output_connector_output = (
                self.pending_aux_output.process_output()
            )
            self.model_runner_output.aux_dropped_objects = (
                self.pending_aux_output.take_dropped_objects()
            )

        if self._has_fault is not None and self._has_fault.item():
            mask = get_ep_all2all_manager().query_active_mask()
            raise RuntimeError(
                "Fault detected in EP all2all communication: "
                "one or more ranks timed out during dispatch/combine. "
                f"Mask: {mask.cpu().tolist()}"
            )

        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class AsyncPoolingOutput(AsyncModelRunnerOutput):
    def __init__(
        self,
        model_runner_output: ModelRunnerOutput,
        pooler_output: PoolerOutput,
        finished_mask: list[bool],
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        self.model_runner_output = model_runner_output
        self.pooler_output = pooler_output
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)

        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            if isinstance(self.pooler_output, torch.Tensor) and all(finished_mask):
                self.pooler_output_cpu: PoolerOutput = self.pooler_output.to(
                    "cpu", non_blocking=True
                )
            else:
                outputs = (
                    self.pooler_output.unbind()
                    if isinstance(self.pooler_output, torch.Tensor)
                    else self.pooler_output
                )
                self.pooler_output_cpu = [
                    None
                    if output is None or not is_finished
                    else output.to("cpu", non_blocking=True)
                    for output, is_finished in zip(outputs, finished_mask, strict=True)
                ]
            self.copy_event.record(copy_stream)

    def get_output(self) -> ModelRunnerOutput:
        if isinstance(self.pooler_output_cpu, torch.Tensor):
            pooler_output = list(self.pooler_output_cpu.unbind(dim=0))
        else:
            pooler_output = self.pooler_output_cpu
        self.copy_event.synchronize()
        self.model_runner_output.pooler_output = pooler_output
        return self.model_runner_output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        """Get the KV connector output for this async output."""
        return self.model_runner_output.kv_connector_output


class KVChecksumCopy:
    """A step's KV checksums on their way to host memory."""

    def __init__(
        self,
        pending: "PendingKVChecksums",
        main_stream: torch.Stream,
        copy_stream: torch.Stream,
    ):
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)
        with stream(copy_stream, main_stream):
            copy_stream.wait_stream(main_stream)
            self.record = pending.enqueue_async_cpu_copy()
            self.copy_event.record(copy_stream)


class AsyncKVChecksumOutput(AsyncModelRunnerOutput):
    """An output carrying the record of `kv_checksums`, which are copied to host
    memory on their own event so that the output's own copy need not wait for
    them."""

    def __init__(
        self,
        output: ModelRunnerOutput | AsyncModelRunnerOutput,
        kv_checksums: KVChecksumCopy,
    ):
        self.output = output
        self.kv_checksums = kv_checksums

    def get_output(self) -> ModelRunnerOutput:
        try:
            if isinstance(self.output, AsyncModelRunnerOutput):
                return self.output.get_output()
            return self.output
        finally:
            # Also on failure, as the KV output is then salvaged.
            self.kv_checksums.copy_event.synchronize()

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self.output.get_kv_connector_output()


# Small D2H control payloads (<= 64 KiB) are routed through UVA-mapped pinned
# host memory via an SM elementwise kernel (PCIe posted writes) while a bulk
# D2H DMA transfer (e.g. KV-cache offload) is in flight. When no bulk D2H is
# active, `async_copy_to_np` stays on `.to("cpu", non_blocking=True, copy=True)`
# so idle steps incur zero extra host overhead.
_UVA_D2H_MAX_BYTES = 64 * 1024
_UVA_D2H_SMALL_BUCKET = 4 * 1024
_UVA_D2H_MED_BUCKET = 16 * 1024
_UVA_D2H_MAX_SLOTS_PER_BUCKET = 64

_NP_INT64 = np.dtype(np.int64)
_NP_INT32 = np.dtype(np.int32)
_TORCH_TO_NP_DTYPE: dict[torch.dtype, np.dtype[Any]] = {
    torch.bool: np.dtype(np.bool_),
    torch.uint8: np.dtype(np.uint8),
    torch.int8: np.dtype(np.int8),
    torch.int16: np.dtype(np.int16),
    torch.int32: _NP_INT32,
    torch.int64: _NP_INT64,
    torch.float16: np.dtype(np.float16),
    torch.float32: np.dtype(np.float32),
    torch.float64: np.dtype(np.float64),
}


class _UvaD2HSlot:
    __slots__ = (
        "cpu_u8",
        "uva_u8",
        "uva_i32",
        "uva_i64",
        "ready_event",
        "data_ptr",
    )

    def __init__(self, size_bytes: int):
        self.cpu_u8 = torch.empty(
            size_bytes, dtype=torch.uint8, device="cpu", pin_memory=True
        )
        self.uva_u8 = get_accelerator_view_from_cpu_tensor(self.cpu_u8)
        # Pre-build typed UVA views once per slot to avoid per-call `.view()`
        # overhead on the hot `int32`/`int64` control-plane paths.
        self.uva_i32 = self.uva_u8.view(torch.int32)
        self.uva_i64 = self.uva_u8.view(torch.int64)
        self.ready_event = torch.Event(blocking=False)
        self.data_ptr = self.cpu_u8.data_ptr()


@functools.cache
def _make_lease_buf_cls(bucket_bytes: int) -> Any:
    base: Any = ctypes.c_uint8 * bucket_bytes

    class _UvaD2HLeaseBuf(base):
        __slots__ = ("_slot", "_pool")

        def __del__(self) -> None:
            slot = getattr(self, "_slot", None)
            pool = getattr(self, "_pool", None)
            if slot is not None and pool is not None:
                self._slot = None
                self._pool = None
                pool.release(slot)

    return _UvaD2HLeaseBuf


class _UvaD2HPool:
    """Per-(device, bucket) pool of UVA-mapped host slots with view-tracked
    lifetimes.

    Each returned NumPy array (and any slice/view derived from it) holds a
    buffer reference to a lightweight lease object; the slot returns to the
    free queue only once all NumPy views drop to refcount 0, and is reused
    only after its previous GPU write event has retired.
    """

    def __init__(self, bucket_bytes: int):
        self.bucket_bytes = bucket_bytes
        self._free: deque[_UvaD2HSlot] = deque()
        self._allocated = 0
        self._lease_cls = _make_lease_buf_cls(bucket_bytes)

    def acquire(self) -> _UvaD2HSlot | None:
        # Prefer a freed slot whose prior GPU write has already retired.
        for _ in range(len(self._free)):
            try:
                slot = self._free.popleft()
            except IndexError:
                break
            if slot.ready_event.query():
                return slot
            self._free.append(slot)

        if self._allocated < _UVA_D2H_MAX_SLOTS_PER_BUCKET:
            slot = _UvaD2HSlot(self.bucket_bytes)
            self._allocated += 1
            return slot

        # At pool cap: order the current stream after the oldest freed slot
        # without blocking the host runner thread.
        try:
            slot = self._free.popleft()
        except IndexError:
            return None
        torch.accelerator.current_stream().wait_event(slot.ready_event)
        return slot

    def release(self, slot: _UvaD2HSlot) -> None:
        self._free.append(slot)

    def make_view(
        self,
        slot: _UvaD2HSlot,
        shape: tuple[int, ...],
        np_dtype: np.dtype[Any],
        count: int,
    ) -> np.ndarray:
        lease = self._lease_cls.from_address(slot.data_ptr)
        lease._slot = slot
        lease._pool = self
        arr = np.frombuffer(lease, dtype=np_dtype, count=count)
        return arr if len(shape) == 1 else arr.reshape(shape)


_UVA_D2H_POOLS: dict[tuple[int, int], _UvaD2HPool] = {}
_UVA_D2H_UNSUPPORTED_DEVICES: set[int] = set()
_DEFAULT_4K_DEV_IDX: int | None = None
_DEFAULT_4K_POOL: _UvaD2HPool | None = None


def _get_uva_d2h_pool(dev_idx: int, nbytes: int) -> _UvaD2HPool:
    global _DEFAULT_4K_DEV_IDX, _DEFAULT_4K_POOL
    if nbytes <= _UVA_D2H_SMALL_BUCKET:
        if dev_idx == _DEFAULT_4K_DEV_IDX and _DEFAULT_4K_POOL is not None:
            return _DEFAULT_4K_POOL
        bucket_bytes = _UVA_D2H_SMALL_BUCKET
    elif nbytes <= _UVA_D2H_MED_BUCKET:
        bucket_bytes = _UVA_D2H_MED_BUCKET
    else:
        bucket_bytes = _UVA_D2H_MAX_BYTES

    key = (dev_idx, bucket_bytes)
    pool = _UVA_D2H_POOLS.get(key)
    if pool is None:
        pool = _UvaD2HPool(bucket_bytes)
        _UVA_D2H_POOLS[key] = pool
    if bucket_bytes == _UVA_D2H_SMALL_BUCKET and _DEFAULT_4K_POOL is None:
        _DEFAULT_4K_DEV_IDX = dev_idx
        _DEFAULT_4K_POOL = pool
    return pool


def _sm_write_slot(x: torch.Tensor, slot: _UvaD2HSlot, nbytes: int) -> None:
    # Fast path for contiguous int64/int32 control tensors (sampled_token_ids,
    # num_sampled, num_drafted, num_verified, num_nans, num_rejected, drafts):
    # uses pre-built typed UVA views and skips `.view(uint8)` / alignment checks.
    # An SM elementwise op (`torch.add` / `torch.bitwise_or`) is used instead
    # of `.copy_()`, because PyTorch dispatches `.copy_()` on UVA buffers to
    # `cudaMemcpyAsync`, which still stalls behind bulk D2H DMA transfers.
    dtype = x.dtype
    if x.is_contiguous():
        if dtype is torch.int64:
            src = x if x.ndim == 1 else x.reshape(-1)
            torch.add(src, 0, out=slot.uva_i64[: src.numel()])
            return
        if dtype is torch.int32:
            src = x if x.ndim == 1 else x.reshape(-1)
            torch.add(src, 0, out=slot.uva_i32[: src.numel()])
            return
        src = x
    else:
        src = x.contiguous()

    src_1d = src.reshape(-1)
    if src_1d.stride(0) != 1:
        # Singleton slices (e.g., `(1, 2)[:, 0]`) report `is_contiguous() == True`
        # while retaining a non-unit stride, which `.view(torch.uint8)` rejects.
        src_1d = (
            src_1d.as_strided((1,), (1,))
            if src_1d.numel() == 1
            else src_1d.contiguous()
        )
    src_u8 = src_1d.view(torch.uint8)
    if nbytes % 8 == 0 and (src_u8.data_ptr() & 7) == 0:
        torch.bitwise_or(src_u8.view(torch.int64), 0, out=slot.uva_i64[: nbytes >> 3])
    elif nbytes % 4 == 0 and (src_u8.data_ptr() & 3) == 0:
        torch.bitwise_or(src_u8.view(torch.int32), 0, out=slot.uva_i32[: nbytes >> 2])
    else:
        torch.bitwise_or(src_u8, 0, out=slot.uva_u8[:nbytes])


def _try_uva_sm_copy_to_np(
    x: torch.Tensor, nbytes: int, np_dtype: np.dtype[Any]
) -> np.ndarray | None:
    cur_dev = torch.accelerator.current_device_index()
    dev_idx = x.device.index if x.device.index is not None else cur_dev
    if dev_idx in _UVA_D2H_UNSUPPORTED_DEVICES:
        return None

    if dev_idx == cur_dev:
        if torch.cuda.is_current_stream_capturing():
            return None
        pool = _get_uva_d2h_pool(dev_idx, nbytes)
        try:
            slot = pool.acquire()
        except (RuntimeError, ValueError, NotImplementedError):
            _UVA_D2H_UNSUPPORTED_DEVICES.add(dev_idx)
            return None
        if slot is None:
            return None
        _sm_write_slot(x, slot, nbytes)
        slot.ready_event.record()
    else:
        with torch.accelerator.device_index(dev_idx):
            if torch.cuda.is_current_stream_capturing():
                return None
            pool = _get_uva_d2h_pool(dev_idx, nbytes)
            try:
                slot = pool.acquire()
            except (RuntimeError, ValueError, NotImplementedError):
                _UVA_D2H_UNSUPPORTED_DEVICES.add(dev_idx)
                return None
            if slot is None:
                return None
            _sm_write_slot(x, slot, nbytes)
            slot.ready_event.record()

    return pool.make_view(slot, tuple(x.shape), np_dtype, x.numel())


def async_copy_to_np(x: torch.Tensor) -> np.ndarray:
    if (
        has_inflight_d2h()
        and x.is_cuda
        and current_platform.is_cuda()
        and is_uva_available()
    ):
        np_dtype = _TORCH_TO_NP_DTYPE.get(x.dtype)
        if np_dtype is not None:
            nbytes = x.nbytes
            if nbytes == 0:
                return np.empty(x.shape, dtype=np_dtype)
            if nbytes <= _UVA_D2H_MAX_BYTES:
                arr = _try_uva_sm_copy_to_np(x, nbytes, np_dtype)
                if arr is not None:
                    return arr
    return x.to("cpu", non_blocking=True, copy=True).numpy()


def new_d2h_stream(device: torch.device | int | None = None) -> torch.Stream:
    """Create a stream for non_blocking D2H copies.

    It must only carry copies: compute anything it copies on the producer stream
    first (see `conf_compute_utils.new_external_d2h_stream()`).
    """
    if not current_platform.is_confidential_compute():
        return torch.Stream(device)
    from vllm.v1.conf_compute_utils import new_external_d2h_stream

    return new_external_d2h_stream(device)


@contextlib.contextmanager
def stream(to_stream: torch.Stream, from_stream: torch.Stream):
    """Lightweight accelerator stream context manager which
    avoids current_stream and device lookups.
    """
    try:
        torch.accelerator.set_stream(to_stream)
        yield
    finally:
        torch.accelerator.set_stream(from_stream)
