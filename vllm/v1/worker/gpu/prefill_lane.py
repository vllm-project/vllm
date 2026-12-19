# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill lane: long prompts prefill on a side thread while decode keeps going.

A step that carries a prefill chunk takes as long as the chunk, so every
running request stalls behind a long prompt. Decode is memory-bound and
prefill compute-bound, so both fit on the GPU at once: the lane runs the bulk
of a long prompt through a second model runner on its own thread, CU-masked
stream and TP communicator, while the main runner keeps stepping.

The scheduler sees the lane as an async KV load (PrefillLaneConnector): the
request waits in WAITING_FOR_REMOTE_KVS with its blocks reserved until the
lane reports it done, and its last token then goes through the normal path,
which samples it.
"""

import ctypes
import queue
import threading
from dataclasses import dataclass

import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import (
    get_tp_group,
    init_tp_lane_group,
    use_tp_lane,
)
from vllm.forward_context import use_thread_local_forward_context
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import use_thread_aux_stream
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.worker.gpu.attn_utils import init_attn_backend
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
from vllm.v1.worker.gpu.kv_connector import NO_OP_KV_CONNECTOR
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.workspace import WorkspaceManager, use_thread_workspace_manager

logger = init_logger(__name__)

# Chunks at or below this many tokens take the decode attention kernels, whose
# scratch buffers live on the layers and are shared with the main runner.
_MIN_CHUNK_TOKENS = 256


@dataclass
class PrefillJob:
    """Prefill tokens [new_req.num_computed_tokens, end) of one request."""

    new_req: NewRequestData
    end: int
    zero_block_ids: list[int]


class PrefillLaneRunner(GPUModelRunner):
    """Model runner for the lane.

    Shares the main runner's model, drafter weights and KV cache, keeps its
    own request state, input buffers and attention metadata builders, and
    never runs CUDA graphs.
    """

    def __init__(self, main: GPUModelRunner):
        self.main = main
        super().__init__(main.vllm_config, main.device)
        self.load_model()
        self._init_kv_cache()

    def load_model(self, *args, **kwargs) -> None:
        main = self.main
        if self.speculator is not None:
            assert isinstance(main.speculator, DraftModelSpeculator)
            assert isinstance(self.speculator, DraftModelSpeculator)
            draft_model = main.speculator.model
            self.speculator.load_draft_model = lambda *_: draft_model  # type: ignore[method-assign]
            # The main runner already freed what the drafter never reads.
            self.speculator.free_unused_weights = lambda *_: None  # type: ignore[method-assign]
        super().load_model(model=main.model)
        if self.speculator is not None:
            # Derived at load by diffing the layers before and after loading the
            # drafter, which the main runner already did.
            assert isinstance(main.speculator, DraftModelSpeculator)
            assert isinstance(self.speculator, DraftModelSpeculator)
            self.speculator.draft_attn_layer_names = (
                main.speculator.draft_attn_layer_names
            )

    def _init_kv_cache(self) -> None:
        main = self.main
        self.kv_cache_config = main.kv_cache_config
        self.cp_interleave = main.cp_interleave
        self.extensible_kv_cache = main.extensible_kv_cache
        draft_layer_names = None
        no_attn_metadata_layer_names: set[str] = set()
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_layer_names = self.speculator.draft_attn_layer_names
            if self.speculator.speculative_config.prefill_context_kv_only:
                no_attn_metadata_layer_names = draft_layer_names
        self.attn_groups, _, self.kernel_block_sizes = init_attn_backend(
            self.kv_cache_config,
            self.vllm_config,
            self.device,
            draft_layer_names=draft_layer_names,
            no_attn_metadata_layer_names=no_attn_metadata_layer_names,
        )
        self.block_tables = BlockTables(device=self.device, **main.block_table_kwargs)
        if self.pcp_manager is not None:
            self.pcp_manager.set_block_tables(self.block_tables)
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            CUDAGraphMode.NONE,
            decode_query_lens=self.vllm_config.get_decode_cudagraph_query_lens(
                self.decode_query_len
            ),
        )
        if isinstance(self.speculator, DraftModelSpeculator):
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
                self.kernel_block_sizes,
            )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
            self.speculator.init_cudagraph_manager(CUDAGraphMode.NONE)
        self.kv_caches = main.kv_caches
        self.kv_connector = NO_OP_KV_CONNECTOR
        if self.kv_cache_config.needs_kv_cache_zeroing:
            self._init_kv_zero_meta()

    def prefill(self, job: PrefillJob, chunk_tokens: int) -> None:
        req_id = job.new_req.req_id
        start = job.new_req.num_computed_tokens
        chunks = split_chunks(start, job.end, chunk_tokens, self.max_num_tokens)
        for i, (lo, hi) in enumerate(chunks):
            out = SchedulerOutput.make_empty()
            if i == 0:
                out.scheduled_new_reqs = [job.new_req]
                out.new_block_ids_to_zero = job.zero_block_ids or None
            else:
                out.scheduled_cached_reqs = CachedRequestData(
                    req_ids=[req_id],
                    new_token_ids=[[]],
                    new_block_ids=[None],
                    num_computed_tokens=[lo],
                    num_output_tokens=[0],
                )
            out.num_scheduled_tokens = {req_id: hi - lo}
            out.total_num_scheduled_tokens = hi - lo
            self.execute_model(out)
            self.sample_tokens(None)
        self._remove_request(req_id)


def split_chunks(
    start: int, end: int, chunk_tokens: int, max_tokens: int
) -> list[tuple[int, int]]:
    """Boundaries on multiples of chunk_tokens, where the scheduler's
    Mamba-aligned split caches state; a short first or last segment is merged
    into its neighbour. Like the scheduler with blocks larger than its budget,
    a segment longer than max_tokens is cut into equal pieces that fit the
    runner's buffers and compiled ranges."""
    bounds = [start]
    nxt = (start // chunk_tokens + 1) * chunk_tokens
    while nxt < end:
        bounds.append(nxt)
        nxt += chunk_tokens
    bounds.append(end)
    if len(bounds) > 2 and bounds[-1] - bounds[-2] <= _MIN_CHUNK_TOKENS:
        del bounds[-2]
    if len(bounds) > 2 and bounds[1] - bounds[0] <= _MIN_CHUNK_TOKENS:
        del bounds[1]
    chunks: list[tuple[int, int]] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        n = -(-(hi - lo) // max_tokens)
        edges = [lo + (hi - lo) * i // n for i in range(n + 1)]
        chunks += zip(edges[:-1], edges[1:])
    return chunks


def _cu_masked_stream(device: torch.device, units: range) -> torch.cuda.Stream:
    """A stream restricted to the given compute units (ROCm)."""
    hip = ctypes.CDLL("libamdhip64.so")
    total = torch.cuda.get_device_properties(device).multi_processor_count
    mask = (ctypes.c_uint32 * ((total + 31) // 32))()
    for unit in units:
        mask[unit // 32] |= 1 << (unit % 32)
    handle = ctypes.c_void_p()
    err = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), len(mask), mask)
    if err != 0:
        raise RuntimeError(f"hipExtStreamCreateWithCUMask failed: {err}")
    return torch.cuda.ExternalStream(handle.value, device=device)


def _reserve_queue_scratch(group, stream: torch.cuda.Stream) -> None:
    """Run the group's RCCL collectives once on `stream`.

    A CU-masked stream is a hardware queue of its own, and ROCr reserves its
    scratch the first time a kernel there needs it. RCCL's kernels do, so
    without this the reservation happens when the lane first runs, after the
    KV cache and activations have taken the memory, and the queue aborts with
    HSA_STATUS_ERROR_OUT_OF_RESOURCES. Set HSA_NO_SCRATCH_RECLAIM=1 so ROCr
    keeps it afterwards.
    """
    pynccl = getattr(group.device_communicator, "pynccl_comm", None)
    if pynccl is None or pynccl.disabled:
        return
    free_before = torch.accelerator.get_memory_info()[0]
    reserved_before = torch.accelerator.memory_reserved()
    for numel in (1 << 10, 1 << 16, 1 << 22):
        x = torch.zeros(numel, dtype=torch.float16, device=stream.device)
        out = x.new_empty(numel * group.world_size)
        stream.wait_stream(torch.cuda.current_stream())
        pynccl.all_reduce(x, stream=stream)
        pynccl.all_gather(out, x, stream=stream)
        stream.synchronize()
    used = free_before - torch.accelerator.get_memory_info()[0]
    used -= torch.accelerator.memory_reserved() - reserved_before
    logger.info(
        "Reserved queue scratch for %s: %.1f MiB", group.unique_name, used / (1 << 20)
    )


class PrefillLane:
    """Runs prefill jobs in submission order on a side thread.

    Every TP rank gets the same jobs in the same order, so the lane's
    collectives line up across ranks without extra coordination.
    """

    def __init__(self, main: GPUModelRunner, chunk_tokens: int, num_units: int):
        self.chunk_tokens = chunk_tokens
        self.device = main.device
        lane_group = init_tp_lane_group()
        total = torch.cuda.get_device_properties(self.device).multi_processor_count
        if current_platform.is_rocm() and 0 < num_units < total:
            self.stream = _cu_masked_stream(
                self.device, range(total - num_units, total)
            )
            # The main thread's eager collectives keep off the lane's units.
            comm = get_tp_group().device_communicator
            if isinstance(comm, CudaCommunicator):
                comm.eager_comm_stream = _cu_masked_stream(
                    self.device, range(total - num_units)
                )
                _reserve_queue_scratch(get_tp_group(), comm.eager_comm_stream)
            _reserve_queue_scratch(lane_group, self.stream)
            logger.info(
                "Prefill lane stream on %d of %d compute units", num_units, total
            )
        else:
            self.stream = torch.cuda.Stream(self.device)
        # On the global aux stream the lane's work would queue behind the main
        # thread's, in an order that differs between ranks, and a main-step
        # collective waiting on a lagging rank could hold back the lane's.
        self.aux_stream = self.stream
        with torch.cuda.stream(self.stream):
            self.runner = PrefillLaneRunner(main)
        self.jobs: queue.Queue[tuple[PrefillJob, torch.cuda.Event]] = queue.Queue()
        self.num_pending = 0
        self.done: list[str] = []
        self.failed: list[str] = []
        self.cond = threading.Condition()
        self.thread = threading.Thread(
            target=self._loop, name="prefill-lane", daemon=True
        )
        self.thread.start()

    def submit(self, job: PrefillJob) -> None:
        logger.debug(
            "Prefill lane: %s tokens [%d, %d)",
            job.new_req.req_id,
            job.new_req.num_computed_tokens,
            job.end,
        )
        # The main stream zeroed the step's new blocks and filled the
        # copy-on-write block of a sub-block hit; the lane starts after that.
        ready = torch.cuda.Event()
        ready.record()
        with self.cond:
            self.num_pending += 1
        self.jobs.put((job, ready))

    def take_finished(self, wait_s: float = 0.0) -> tuple[set[str], set[str]]:
        """Return the jobs finished so far and the subset that failed; with
        wait_s, wait that long for one if none has finished and some are still
        running."""
        with self.cond:
            if wait_s and not self.done and self.num_pending:
                self.cond.wait(wait_s)
            done, self.done = self.done, []
            failed, self.failed = self.failed, []
        return set(done), set(failed)

    def _loop(self) -> None:
        torch.accelerator.set_device_index(self.device)
        use_thread_local_forward_context()
        # The main runner's scratch is in use by its own forward; the lane runs
        # eager, so its manager may grow as it goes, without the device-wide
        # sync of releasing the old buffer: the lane holds the GIL through it
        # while the main thread waits to launch the collectives that sync needs.
        workspace = WorkspaceManager(self.device, release_on_grow=False)
        with (
            use_tp_lane(),
            use_thread_workspace_manager(workspace),
            use_thread_aux_stream(self.aux_stream),
            torch.cuda.stream(self.stream),
            torch.inference_mode(),
        ):
            while True:
                job, ready = self.jobs.get()
                req_id = job.new_req.req_id
                failed = False
                try:
                    self.stream.wait_event(ready)
                    self.runner.prefill(job, self.chunk_tokens)
                    self.stream.synchronize()
                except Exception:
                    # Report the job as a failed load so the scheduler recomputes
                    # it on the normal path instead of waiting on it forever.
                    logger.exception("Prefill lane failed on %s", req_id)
                    failed = True
                with self.cond:
                    self.num_pending -= 1
                    self.done.append(req_id)
                    if failed:
                        self.failed.append(req_id)
                    self.cond.notify_all()
