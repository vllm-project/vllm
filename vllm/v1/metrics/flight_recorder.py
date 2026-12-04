# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step and per-request engine telemetry for load-test diagnosis.

Off unless ``VLLM_FLIGHT_RECORDER=1``. When on, the engine thread appends one
row per engine step and one row per finished request to in-memory lists, and
the model runner records CUDA events around each step's phases (`CudaEvents`,
driver calls that keep the GIL). Events are read back without blocking at each
drain. Nothing on the engine thread synchronizes the GPU, writes to disk or
takes a lock, and every row carries the time the recorder itself spent.

``drain()`` returns and clears what was gathered since the last call. A server
in dev mode serves it at ``POST /collective_rpc
{"method": "drain_flight_recorder"}``.

Hardware and per-thread CPU readings come from ``flight_sidecar.py``, a separate
process the recorder starts, and py-spy can sample the engine's Python stacks
without pausing it (``profile_python``). Both write under
``VLLM_FLIGHT_RECORDER_DIR``.

The recorder assumes the scheduler and the model runner share one process, as
with the single-GPU ``UniProcExecutor``: the model runner finds a step's row by
the identity of its ``SchedulerOutput``. In other executors the model runner
hooks find no row and record nothing.
"""

import gc
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

FORMAT_VERSION = 1

STEP_COLUMNS = (
    # Step index and its schedule time (engine monotonic seconds).
    "step",
    "t",
    # Engine-thread CPU time (µs). The wait is for this step's output; part of
    # it went to handling new requests and aborts that arrived meanwhile.
    "cpu_schedule_us",
    "cpu_execute_us",
    "cpu_sample_us",
    "cpu_wait_us",
    "cpu_wait_inputs_us",
    "wait_inputs",
    "cpu_update_us",
    # Cyclic-GC pause time, in any thread, since the previous step was
    # scheduled (µs). A pause inside `schedule()` also counts in
    # `cpu_schedule_us`. Step 0 also counts collections since the recorder
    # started, such as the startup heap freeze.
    "gc_us",
    # Batch makeup. Kinds: warm-up (prefill only), short (max_tokens == 1,
    # safety decisions), reply (the rest).
    "reqs",
    "tokens",
    "padded_tokens",
    "cg_mode",
    "prefill_reqs",
    "prefill_tokens",
    "decode_reqs",
    "decode_tokens",
    "spec_tokens",
    "reply_reqs",
    "reply_tokens",
    "warmup_reqs",
    "warmup_tokens",
    "short_reqs",
    "short_tokens",
    # Scheduler state after scheduling.
    "running",
    "waiting",
    "waiting_replies",
    "preempted",
    # Waiting requests passed over this step, by reason, and what ended the
    # waiting pass ("" when the queues ran out).
    "skip_blocked",
    "skip_rf_slots",
    "skip_rf_holdback",
    "skip_other",
    "held_running_warmups",
    "stop_reason",
    "budget_left",
    "reply_work",
    # Budgets in force this step (`vllm.v1.core.sched.budgets`).
    "rf_warmup_slots",
    "rf_holdback_s",
    "rf_warmup_tokens",
    "token_budget",
    # KV cache: free blocks after scheduling, blocks evicted per KV cache
    # group during scheduling, usage from the scheduler stats.
    "kv_free_blocks",
    "kv_evicted",
    # Blocks of rewritten prompt tails dropped since the previous step (see
    # `vllm.v1.core.sched.dead_branches`).
    "kv_dead_dropped",
    "kv_usage",
    # Speculative decoding results processed with this step's output.
    "spec_drafts",
    "spec_draft_tokens",
    "spec_accepted",
    # How the model runner sampled: "allowed_rows", "top_k_first", "sampler",
    # "rejection", or "" when it sampled nothing.
    "sample_path",
    # Rows the last layer's tail ran on when last-layer skip is active (0 on a
    # zero-output step, R on a skipped step), or None when the whole layer ran.
    "last_layer_rows",
    # Unread rows skipped or masked by the Gemma 4 Q-only drafter when
    # draft-row skip is active (0 on decode-only steps, k on skipped/marked
    # steps), or None when draft-row skip is off or unsupported.
    "draft_skipped_rows",
    # GPU time per phase from CUDA events (µs). The gap runs from the end of
    # the previous timed step to the start of this one.
    "gpu_prep_us",
    "gpu_forward_us",
    "gpu_sample_us",
    "gpu_draft_us",
    "gpu_gap_us",
    "gpu",
    # Engine-thread time spent in recorder code since the previous step (µs).
    "self_us",
)

REQUEST_COLUMNS = (
    "request_id",
    "session_id",
    "kind",
    "status",
    "prompt_tokens",
    "output_tokens",
    "max_tokens",
    # From the first admission: tokens found in the GPU prefix cache, in the
    # CPU tier, and left to compute.
    "local_cached_tokens",
    "external_cached_tokens",
    "computed_tokens",
    "preemptions",
    # `arrival_time` is the frontend's wall clock; the `t_*` columns are engine
    # monotonic seconds (see `clock` in `drain()`).
    "arrival_time",
    "t_added",
    "t_first_scheduled",
    "t_finished",
    "scheduled_steps",
    "prefill_steps",
    "computed_at_finish",
    "skip_blocked",
    "skip_rf_slots",
    "skip_rf_holdback",
    "skip_other",
)

COPY_COLUMNS = ("t", "store", "blocks", "gpu_us")

_S = {name: i for i, name in enumerate(STEP_COLUMNS)}
_NUM_STEP_COLUMNS = len(STEP_COLUMNS)
_GPU_TIME_COLUMNS = (
    "gpu_prep_us",
    "gpu_forward_us",
    "gpu_sample_us",
    "gpu_draft_us",
    "gpu_gap_us",
)

# Values of the "gpu" column.
GPU_NONE = "none"  # no forward pass this step
GPU_PENDING = "pending"
GPU_TIMED = "timed"
GPU_SKIPPED = "skipped"  # timing unavailable (no free events, or cancelled)

# Skip reasons, in the order of the per-step and per-request counters.
SKIP_BLOCKED = 0  # waiting on a KV load, grammar or other blocked status
SKIP_RF_SLOTS = 1  # reply-first: all warm-up slots taken
SKIP_RF_HOLDBACK = 2  # reply-first: warm-up younger than the holdback
SKIP_OTHER = 3

# Per-request state while the request is live.
_R_ADDED, _R_FIRST, _R_STEPS, _R_PREFILL_STEPS = 0, 1, 2, 3
_R_SKIPS = 4  # four skip counters
_R_LOCAL, _R_EXTERNAL = 8, 9

# Where the recorder's own engine-thread time goes, reported by `drain()`.
COST_CATEGORIES = ("schedule", "update", "wrappers", "gpu", "skip", "request", "drain")
_COST_SCHEDULE, _COST_UPDATE, _COST_WRAPPERS, _COST_GPU = 0, 1, 2, 3
_COST_SKIP, _COST_REQUEST, _COST_DRAIN = 4, 5, 6

_MAX_ROWS = 500_000
_PENDING_GPU_TIMEOUT_S = 30.0
_SUMMARY_INTERVAL_S = 10.0


def _new_request_state(t_added: float = -1.0) -> list[Any]:
    return [t_added, -1.0, 0, 0, 0, 0, 0, 0, -1, -1]


def _request_kind(request: "Request") -> str:
    if request.prefill_only:
        return "warmup"
    return "short" if request.max_tokens == 1 else "reply"


class CudaEvents:
    """CUDA timing events through the driver API, called with the GIL held.

    PyTorch releases the GIL around every event call. Taking it back after
    another thread ran costs the engine thread far more than the call itself,
    and more so under gVisor. ctypes' `PyDLL` keeps the GIL through the call.
    Handles are the driver's `CUevent` and `CUstream`, the same values as the
    runtime's `cudaEvent_t` and `cudaStream_t` (`torch.cuda.Stream.cuda_stream`).
    The calling thread needs the device's context current, as any thread that
    has run CUDA work through PyTorch has.
    """

    _NOT_READY = 600  # CUDA_ERROR_NOT_READY

    def __init__(self) -> None:
        import ctypes

        lib = ctypes.PyDLL("libcuda.so.1")
        handle, status = ctypes.c_void_p, ctypes.c_int
        self._create = lib.cuEventCreate
        self._create.argtypes = [ctypes.POINTER(handle), ctypes.c_uint]
        self._create.restype = status
        self._record = lib.cuEventRecord
        self._record.argtypes = [handle, handle]
        self._record.restype = status
        self._query = lib.cuEventQuery
        self._query.argtypes = [handle]
        self._query.restype = status
        self._elapsed = lib.cuEventElapsedTime
        self._elapsed.argtypes = [ctypes.POINTER(ctypes.c_float), handle, handle]
        self._elapsed.restype = status
        self._ms = ctypes.c_float()
        self._byref = ctypes.byref
        self._handle = handle

    def create(self) -> int:
        event = self._handle()
        if status := self._create(self._byref(event), 0):
            raise RuntimeError(f"cuEventCreate failed with CUresult {status}")
        return event.value

    def record(self, event: int, stream: int) -> None:
        if status := self._record(event, stream):
            raise RuntimeError(f"cuEventRecord failed with CUresult {status}")

    def done(self, event: int) -> bool:
        status = self._query(event)
        if status == self._NOT_READY:
            return False
        if status:
            raise RuntimeError(f"cuEventQuery failed with CUresult {status}")
        return True

    def elapsed_us(self, start: int, end: int) -> float:
        if status := self._elapsed(self._byref(self._ms), start, end):
            raise RuntimeError(f"cuEventElapsedTime failed with CUresult {status}")
        return self._ms.value * 1000


class FlightRecorder:
    """Collects step, request and CPU-tier copy rows; see the module doc."""

    def __init__(self) -> None:
        self.active = True
        self._scheduler: Any = None
        self.info: dict[str, Any] = {}
        self.hooks: dict[str, int] = {}
        self._step = 0
        self._pending: dict[int, list[Any]] = {}
        self._rows: deque[list[Any]] = deque()
        self._requests: list[list[Any]] = []
        self._req_state: dict[str, list[Any]] = {}
        self._copies: deque[tuple[float, bool, int, list[int] | float]] = deque()
        self._dropped = 0
        self._self_ns = 0
        self._cost_ns = [0] * len(COST_CATEGORIES)
        template: list[Any] = [0] * _NUM_STEP_COLUMNS
        template[_S["cg_mode"]] = ""
        template[_S["sample_path"]] = ""
        template[_S["gpu"]] = GPU_NONE
        for name in (
            *_GPU_TIME_COLUMNS,
            "kv_usage",
            "last_layer_rows",
            "draft_skipped_rows",
        ):
            template[_S[name]] = None
        self._row_template = template

        # Counters for the step being scheduled.
        self.skips = [0, 0, 0, 0]
        self.held_running_warmups = 0
        self.stop_reason = ""
        self._preempted = 0
        # Indexed by the last byte of a block hash's group id; sized for any
        # byte so the eviction hook can't index out of range.
        self.evictions = [0] * 256
        self._num_kv_groups = 1
        self._dead_dropped = 0
        # Total GC pause time, written by `_on_gc` in whichever thread collects.
        self._gc_start_ns = 0
        self._gc_ns = 0
        self._gc_ns_seen = 0

        # Engine-thread accumulators between a step's wait and its update.
        self._in_wait = False
        self._wait_ns = 0
        self._wait_inputs_ns = 0
        self._wait_inputs = 0
        self._last_exec_row: list[Any] | None = None

        # GPU timing state. Step events are used on the engine thread only; copy
        # event pairs move between the copy thread and drains through a deque.
        self._torch: Any = None
        self._cuda: CudaEvents | None = None
        self._free_events: list[list[int]] = []
        self._gpu_pending: deque[tuple[list[Any], list[int]]] = deque()
        self._gpu_prev: list[int] | None = None
        self._copy_free: deque[list[int]] = deque()
        self._cur: tuple[list[Any], list[int]] | None = None
        self._stream = 0

        self._last_summary = time.monotonic()

        self._dir = ""
        self._sidecar: subprocess.Popen | None = None
        self._sidecar_path = ""
        self._sidecar_offset = 0
        self._pyspy: list[tuple[subprocess.Popen, str]] = []
        self._window: list[list[Any]] = []

    # ------------------------------------------------------------------ setup

    def _count(self, hook: str) -> None:
        self.hooks[hook] = self.hooks.get(hook, 0) + 1

    def _fail(self, where: str) -> None:
        """Turn the recorder off after an error in its own code."""
        self.active = False
        self._time_gc(False)
        logger.exception("Flight recorder failed in %s; recording stopped", where)

    def set_active(self, active: bool) -> None:
        """Pause or resume recording."""
        if not active:
            self.gpu_cancel()
        self.active = active
        self._time_gc(active)

    def _time_gc(self, on: bool) -> None:
        """Add or remove the `gc.callbacks` entry that times collections."""
        self._gc_start_ns = 0
        registered = self._on_gc in gc.callbacks
        if on:
            self._gc_ns_seen = self._gc_ns
            if not registered:
                gc.callbacks.append(self._on_gc)
        elif registered:
            gc.callbacks.remove(self._on_gc)

    def _on_gc(self, phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            self._gc_start_ns = perf_counter_ns()
        elif phase == "stop" and self._gc_start_ns:
            self._gc_ns += perf_counter_ns() - self._gc_start_ns
            self._gc_start_ns = 0

    def attach_engine(self, engine: Any) -> None:
        """Wrap the engine core's step entry points with timers."""
        scheduler = self._scheduler = engine.scheduler
        config = engine.vllm_config
        kv_groups = []
        for group in scheduler.kv_cache_config.kv_cache_groups:
            spec = group.kv_cache_spec
            kv_groups.append(
                {
                    "spec": type(spec).__name__,
                    "sliding_window": getattr(spec, "sliding_window", None),
                    "block_size": getattr(spec, "block_size", None),
                    "layers": len(group.layer_names),
                }
            )
        self._num_kv_groups = max(1, len(kv_groups))
        block_pool = scheduler.kv_cache_manager.block_pool
        self.info = {
            "pid": os.getpid(),
            "max_num_seqs": config.scheduler_config.max_num_seqs,
            "max_num_batched_tokens": config.scheduler_config.max_num_batched_tokens,
            "async_scheduling": config.scheduler_config.async_scheduling,
            "num_gpu_blocks": block_pool.num_gpu_blocks,
            "kv_groups": kv_groups,
            "reply_first": bool(getattr(scheduler, "reply_first", False)),
            "reply_first_warmup_slots": getattr(
                scheduler, "reply_first_prefill_slots", None
            ),
            "reply_first_holdback_s": getattr(
                scheduler, "reply_first_holdback_s", None
            ),
            "reply_first_warmup_tokens": getattr(
                scheduler, "reply_first_warmup_tokens", None
            ),
        }
        block_pool.flight_evictions = self.evictions
        self._wrap(scheduler, "schedule", self._timed_schedule)
        self._wrap(scheduler, "update_from_output", self._timed_update)
        self._wrap(scheduler, "add_request", self._timed_add_request)
        self._wrap(scheduler, "_preempt_request", self._counted_preempt)
        self._wrap(engine.model_executor, "execute_model", self._timed_execute)
        self._wrap(engine.model_executor, "sample_tokens", self._timed_sample)
        self._wrap(engine, "_wait_for_output", self._timed_wait)
        self._wrap(engine, "_handle_client_request", self._timed_client_request)
        self._time_gc(self.active)
        logger.info("Flight recorder on: %s", self.info)
        self._start_sidecar()

    def _start_sidecar(self) -> None:
        import vllm.envs as envs

        self._dir = envs.VLLM_FLIGHT_RECORDER_DIR
        os.makedirs(self._dir, exist_ok=True)
        self._sidecar_path = os.path.join(self._dir, f"sidecar-{os.getpid()}.jsonl")
        script = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "flight_sidecar.py"
        )
        command = [sys.executable, "-I", script, "--out", self._sidecar_path]
        command += ["--pid", str(os.getpid()), "--pid", str(os.getppid())]
        try:
            self._sidecar = subprocess.Popen(command, stdin=subprocess.DEVNULL)
        except OSError:
            logger.exception("Flight recorder: the sidecar did not start")

    def _read_sidecar(self) -> list[dict[str, Any]]:
        """The sidecar's complete lines since the last read."""
        if not self._sidecar_path:
            return []
        try:
            with open(self._sidecar_path, "rb") as sidecar:
                sidecar.seek(self._sidecar_offset)
                data = sidecar.read()
        except OSError:
            return []
        complete = data[: data.rfind(b"\n") + 1]
        self._sidecar_offset += len(complete)
        return [json.loads(line) for line in complete.splitlines() if line]

    def profile_python(self, seconds: float, rate: int = 50) -> dict[str, Any]:
        """Sample the engine process's Python stacks with py-spy for `seconds`.

        py-spy reads the process's memory from outside (``--nonblocking``), so
        the engine never pauses. ``--idle`` keeps the samples of threads that
        wait, such as the engine thread waiting for the GPU.
        """
        executable = shutil.which("py-spy")
        if executable is None:
            return {"error": "py-spy is not installed"}
        _allow_any_tracer()
        path = os.path.join(self._dir, f"pyspy-{os.getpid()}-{int(time.time())}.json")
        command = [
            executable, "record", "--pid", str(os.getpid()), "--nonblocking",
            "--idle", "--threads", "--rate", str(rate), "--duration",
            str(max(1, round(seconds))), "--format", "speedscope", "--output", path,
        ]  # fmt: skip
        with open(path + ".log", "w") as log:
            process = subprocess.Popen(
                command, stdin=subprocess.DEVNULL, stdout=log, stderr=log
            )
        self._pyspy.append((process, path))
        return {"path": path, "pid": process.pid}

    def _pyspy_status(self) -> list[dict[str, Any]]:
        status = []
        for process, path in self._pyspy:
            entry: dict[str, Any] = {"path": path, "returncode": process.poll()}
            if entry["returncode"] is not None:
                entry["bytes"] = os.path.getsize(path) if os.path.exists(path) else 0
                with open(path + ".log", errors="replace") as log:
                    entry["log_tail"] = log.read()[-2000:]
            status.append(entry)
        return status

    @staticmethod
    def _wrap(obj: Any, name: str, make: Callable[[Callable], Callable]) -> None:
        setattr(obj, name, make(getattr(obj, name)))

    # ------------------------------------------------- engine-thread wrappers

    def _timed_schedule(self, schedule: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            if not self.active:
                return schedule(*args, **kwargs)
            self.skips[:] = (0, 0, 0, 0)
            self.held_running_warmups = 0
            self.stop_reason = ""
            self._preempted = 0
            start = perf_counter_ns()
            scheduler_output = schedule(*args, **kwargs)
            end = perf_counter_ns()
            try:
                self._on_scheduled(args, scheduler_output, end - start)
            except Exception:
                self._fail("schedule")
            spent = perf_counter_ns() - end
            self._self_ns += spent
            self._cost_ns[_COST_SCHEDULE] += spent
            return scheduler_output

        return wrapper

    def _on_scheduled(
        self, args: tuple, scheduler_output: "SchedulerOutput", schedule_ns: int
    ) -> None:
        self._count("schedule")
        row = self._row_template.copy()
        now = time.monotonic()
        row[_S["step"]] = self._step
        self._step += 1
        row[_S["t"]] = now
        row[_S["cpu_schedule_us"]] = schedule_ns / 1000
        gc_ns = self._gc_ns
        row[_S["gc_us"]] = (gc_ns - self._gc_ns_seen) / 1000
        self._gc_ns_seen = gc_ns

        scheduler = self._scheduler
        requests = scheduler.requests
        req_state = self._req_state
        num_reqs = tokens = 0
        prefill_reqs = prefill_tokens = decode_reqs = decode_tokens = 0
        warmup_reqs = warmup_tokens = short_reqs = short_tokens = 0
        for req_id, num in scheduler_output.num_scheduled_tokens.items():
            request = requests.get(req_id)
            if request is None:
                continue
            num_reqs += 1
            tokens += num
            state = req_state.get(req_id)
            if state is None:
                state = req_state[req_id] = _new_request_state()
            state[_R_STEPS] += 1
            if state[_R_FIRST] < 0:
                state[_R_FIRST] = now
                prefill_stats = request.prefill_stats
                if prefill_stats is not None:
                    state[_R_LOCAL] = prefill_stats.num_local_cached_tokens
                    state[_R_EXTERNAL] = prefill_stats.num_external_cached_tokens
            # `_update_after_schedule` already advanced num_computed_tokens.
            if request.num_computed_tokens - num < request.num_prompt_tokens:
                prefill_reqs += 1
                prefill_tokens += num
                state[_R_PREFILL_STEPS] += 1
            else:
                decode_reqs += 1
                decode_tokens += num
            if request.prefill_only:
                warmup_reqs += 1
                warmup_tokens += num
            elif request.max_tokens == 1:
                short_reqs += 1
                short_tokens += num
        row[_S["reqs"]] = num_reqs
        row[_S["tokens"]] = tokens
        row[_S["prefill_reqs"]] = prefill_reqs
        row[_S["prefill_tokens"]] = prefill_tokens
        row[_S["decode_reqs"]] = decode_reqs
        row[_S["decode_tokens"]] = decode_tokens
        row[_S["spec_tokens"]] = sum(
            len(ids) for ids in scheduler_output.scheduled_spec_decode_tokens.values()
        )
        row[_S["warmup_reqs"]] = warmup_reqs
        row[_S["warmup_tokens"]] = warmup_tokens
        row[_S["short_reqs"]] = short_reqs
        row[_S["short_tokens"]] = short_tokens
        row[_S["reply_reqs"]] = num_reqs - warmup_reqs - short_reqs
        row[_S["reply_tokens"]] = tokens - warmup_tokens - short_tokens

        num_running, num_waiting = scheduler.get_request_counts()
        row[_S["running"]] = num_running
        row[_S["waiting"]] = num_waiting
        waiting_replies = 0
        for queue in (
            scheduler.waiting,
            scheduler.kv_holding_waiting,
            scheduler.async_kv_waiting,
        ):
            for request in queue:
                if not request.prefill_only:
                    waiting_replies += 1
        row[_S["waiting_replies"]] = waiting_replies
        row[_S["preempted"]] = self._preempted
        skips = self.skips
        row[_S["skip_blocked"]] = skips[SKIP_BLOCKED]
        row[_S["skip_rf_slots"]] = skips[SKIP_RF_SLOTS]
        row[_S["skip_rf_holdback"]] = skips[SKIP_RF_HOLDBACK]
        row[_S["skip_other"]] = skips[SKIP_OTHER]
        row[_S["held_running_warmups"]] = self.held_running_warmups
        row[_S["stop_reason"]] = self.stop_reason
        row[_S["budget_left"]] = (
            scheduler.max_num_scheduled_tokens
            - scheduler_output.total_num_scheduled_tokens
        )
        row[_S["reply_work"]] = int(
            bool(scheduler.reply_first)
            and (
                waiting_replies > 0
                or any(not request.prefill_only for request in scheduler.running)
            )
        )
        row[_S["rf_warmup_slots"]] = scheduler.reply_first_prefill_slots
        row[_S["rf_holdback_s"]] = scheduler.reply_first_holdback_s
        row[_S["rf_warmup_tokens"]] = scheduler.reply_first_warmup_tokens
        row[_S["token_budget"]] = scheduler.max_num_scheduled_tokens
        row[_S["kv_free_blocks"]] = (
            scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
        )
        dead = getattr(scheduler, "dead_branches", None)
        dropped = dead.dropped_blocks if dead is not None else 0
        row[_S["kv_dead_dropped"]] = dropped - self._dead_dropped
        self._dead_dropped = dropped
        evictions = self.evictions
        num_groups = self._num_kv_groups
        row[_S["kv_evicted"]] = evictions[:num_groups]
        for i in range(num_groups):
            evictions[i] = 0

        self._pending[id(scheduler_output)] = row

    def _timed_update(self, update_from_output: Callable) -> Callable:
        def wrapper(scheduler_output, model_runner_output):
            if not self.active:
                return update_from_output(scheduler_output, model_runner_output)
            start = perf_counter_ns()
            outputs = update_from_output(scheduler_output, model_runner_output)
            end = perf_counter_ns()
            try:
                self._on_updated(scheduler_output, outputs, end - start)
            except Exception:
                self._fail("update_from_output")
            spent = perf_counter_ns() - end
            self._self_ns += spent
            self._cost_ns[_COST_UPDATE] += spent
            return outputs

        return wrapper

    def _on_updated(
        self, scheduler_output: "SchedulerOutput", outputs: Any, update_ns: int
    ) -> None:
        self._count("update")
        row = self._pending.pop(id(scheduler_output), None)
        wait_ns, inputs_ns, inputs = (
            self._wait_ns,
            self._wait_inputs_ns,
            self._wait_inputs,
        )
        self._wait_ns = self._wait_inputs_ns = self._wait_inputs = 0
        if row is None:
            return
        row[_S["cpu_update_us"]] = update_ns / 1000
        row[_S["cpu_wait_us"]] = wait_ns / 1000
        row[_S["cpu_wait_inputs_us"]] = inputs_ns / 1000
        row[_S["wait_inputs"]] = inputs
        for engine_outputs in (outputs or {}).values():
            stats = engine_outputs.scheduler_stats
            if stats is None:
                continue
            row[_S["kv_usage"]] = stats.kv_cache_usage
            spec = stats.spec_decoding_stats
            if spec is not None:
                row[_S["spec_drafts"]] = spec.num_drafts
                row[_S["spec_draft_tokens"]] = spec.num_draft_tokens
                row[_S["spec_accepted"]] = spec.num_accepted_tokens
            break
        row[_S["self_us"]] = self._self_ns / 1000
        self._self_ns = 0
        self._append_row(row)

    def _append_row(self, row: list[Any]) -> None:
        if len(self._rows) >= _MAX_ROWS:
            self._rows.popleft()
            self._dropped += 1
        self._rows.append(row)
        self._window.append(row)
        if row[_S["t"]] - self._last_summary >= _SUMMARY_INTERVAL_S:
            self._log_summary(row[_S["t"]])

    def _timed_add_request(self, add_request: Callable) -> Callable:
        def wrapper(request, *args, **kwargs):
            if self.active:
                self._req_state[request.request_id] = _new_request_state(
                    time.monotonic()
                )
            return add_request(request, *args, **kwargs)

        return wrapper

    def _counted_preempt(self, preempt_request: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            self._preempted += 1
            return preempt_request(*args, **kwargs)

        return wrapper

    def _timed_execute(self, execute_model: Callable) -> Callable:
        def wrapper(scheduler_output, *args, **kwargs):
            if not self.active:
                return execute_model(scheduler_output, *args, **kwargs)
            start = perf_counter_ns()
            result = execute_model(scheduler_output, *args, **kwargs)
            end = perf_counter_ns()
            row = self._pending.get(id(scheduler_output))
            if row is not None:
                row[_S["cpu_execute_us"]] = (end - start) / 1000
            self._last_exec_row = row
            spent = perf_counter_ns() - end
            self._self_ns += spent
            self._cost_ns[_COST_WRAPPERS] += spent
            return result

        return wrapper

    def _timed_sample(self, sample_tokens: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            if not self.active:
                return sample_tokens(*args, **kwargs)
            start = perf_counter_ns()
            result = sample_tokens(*args, **kwargs)
            end = perf_counter_ns()
            row = self._last_exec_row
            if row is not None:
                row[_S["cpu_sample_us"]] = (end - start) / 1000
            spent = perf_counter_ns() - end
            self._self_ns += spent
            self._cost_ns[_COST_WRAPPERS] += spent
            return result

        return wrapper

    def _timed_wait(self, wait_for_output: Callable) -> Callable:
        def wrapper(future):
            if not self.active:
                return wait_for_output(future)
            self._in_wait = True
            start = perf_counter_ns()
            try:
                return wait_for_output(future)
            finally:
                self._wait_ns += perf_counter_ns() - start
                self._in_wait = False

        return wrapper

    def _timed_client_request(self, handle_client_request: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            if not self._in_wait:
                return handle_client_request(*args, **kwargs)
            start = perf_counter_ns()
            try:
                return handle_client_request(*args, **kwargs)
            finally:
                self._wait_inputs_ns += perf_counter_ns() - start
                self._wait_inputs += 1

        return wrapper

    # ------------------------------------------------------- scheduler hooks

    def on_skip(self, request: "Request", reason: int) -> None:
        """A waiting request was passed over this step."""
        start = perf_counter_ns()
        self.skips[reason] += 1
        state = self._req_state.get(request.request_id)
        if state is None:
            state = self._req_state[request.request_id] = _new_request_state()
        state[_R_SKIPS + reason] += 1
        spent = perf_counter_ns() - start
        self._self_ns += spent
        self._cost_ns[_COST_SKIP] += spent

    def on_request_freed(self, request: "Request") -> None:
        """Write the request's row as it leaves the scheduler."""
        start = perf_counter_ns()
        try:
            self._count("request")
            state = self._req_state.pop(request.request_id, None)
            if state is None:
                state = _new_request_state()
            local, external = state[_R_LOCAL], state[_R_EXTERNAL]
            computed = (
                request.num_prompt_tokens - local - external
                if local >= 0 and external >= 0
                else -1
            )
            self._requests.append(
                [
                    request.request_id,
                    request.session_id,
                    _request_kind(request),
                    request.status.name,
                    request.num_prompt_tokens,
                    request.num_output_tokens,
                    request.max_tokens,
                    local,
                    external,
                    computed,
                    request.num_preemptions,
                    request.arrival_time,
                    state[_R_ADDED],
                    state[_R_FIRST],
                    time.monotonic(),
                    state[_R_STEPS],
                    state[_R_PREFILL_STEPS],
                    request.num_computed_tokens,
                    *state[_R_SKIPS : _R_SKIPS + 4],
                ]
            )
            if len(self._requests) > _MAX_ROWS:
                del self._requests[0]
                self._dropped += 1
        except Exception:
            self._fail("on_request_freed")
        spent = perf_counter_ns() - start
        self._self_ns += spent
        self._cost_ns[_COST_REQUEST] += spent

    # ---------------------------------------------------- model-runner hooks

    def _init_gpu(
        self,
        cuda: "CudaEvents | None" = None,
        torch_module: Any = None,
        event_sets: int = 512,
        copy_pairs: int = 256,
    ) -> None:
        """Create the event pools on first use, on the engine thread."""
        if torch_module is None:
            import torch as torch_module
        self._torch = torch_module
        self._cuda = cuda if cuda is not None else CudaEvents()
        create = self._cuda.create
        self._free_events = [[create() for _ in range(5)] for _ in range(event_sets)]
        self._copy_free.extend([create(), create()] for _ in range(copy_pairs))

    def gpu_begin(self, scheduler_output: "SchedulerOutput") -> None:
        """Start timing a step, before its input preparation."""
        if not self.active:
            return
        start = perf_counter_ns()
        try:
            if self._cuda is None:
                self._init_gpu()
            if self._cur is not None:
                self.gpu_cancel()
            row = self._pending.get(id(scheduler_output))
            if row is not None and not self._free_events:
                # Steps are read back at drains; reclaim early without one.
                self._harvest()
            if row is None:
                pass
            elif not self._free_events:
                row[_S["gpu"]] = GPU_SKIPPED
                self._count("gpu_no_free_events")
            else:
                events = self._free_events.pop()
                self._stream = self._torch.cuda.current_stream().cuda_stream
                self._cuda.record(events[0], self._stream)
                row[_S["gpu"]] = GPU_PENDING
                self._cur = (row, events)
        except Exception:
            self._fail("gpu_begin")
        self._gpu_spent(start)

    def _gpu_spent(self, start: int) -> None:
        spent = perf_counter_ns() - start
        self._self_ns += spent
        self._cost_ns[_COST_GPU] += spent

    def gpu_cancel(self) -> None:
        """Drop the current step's timing (no forward pass after all)."""
        if self._cur is None:
            return
        row, events = self._cur
        self._cur = None
        row[_S["gpu"]] = GPU_NONE
        self._free_events.append(events)

    def gpu_forward_start(self, cg_mode: Any, num_tokens_padded: int) -> None:
        if self._cur is None:
            return
        start = perf_counter_ns()
        row, events = self._cur
        self._cuda.record(events[1], self._stream)
        row[_S["cg_mode"]] = getattr(cg_mode, "name", str(cg_mode))
        row[_S["padded_tokens"]] = num_tokens_padded
        self._gpu_spent(start)

    def gpu_forward_end(self, last_layer_rows: int | None = None) -> None:
        if self._cur is not None:
            start = perf_counter_ns()
            self._cuda.record(self._cur[1][2], self._stream)
            self._cur[0][_S["last_layer_rows"]] = last_layer_rows
            self._gpu_spent(start)

    def gpu_sample_end(self, sample_path: str = "") -> None:
        if self._cur is not None:
            start = perf_counter_ns()
            self._cuda.record(self._cur[1][3], self._stream)
            self._cur[0][_S["sample_path"]] = sample_path
            self._gpu_spent(start)

    def gpu_end(self, draft_skipped_rows: int | None = None) -> None:
        """End the step's timing, after its drafts were proposed."""
        if self._cur is None:
            return
        start = perf_counter_ns()
        row, events = self._cur
        self._cur = None
        row[_S["draft_skipped_rows"]] = draft_skipped_rows
        self._cuda.record(events[4], self._stream)
        self._gpu_pending.append((row, events))
        self._count("gpu_step")
        self._gpu_spent(start)

    def _harvest(self) -> None:
        """Read the GPU times of finished steps, without blocking."""
        cuda, pending = self._cuda, self._gpu_pending
        while pending:
            row, events = pending[0]
            if not cuda.done(events[4]):
                return
            pending.popleft()
            row[_S["gpu_prep_us"]] = cuda.elapsed_us(events[0], events[1])
            row[_S["gpu_forward_us"]] = cuda.elapsed_us(events[1], events[2])
            row[_S["gpu_sample_us"]] = cuda.elapsed_us(events[2], events[3])
            row[_S["gpu_draft_us"]] = cuda.elapsed_us(events[3], events[4])
            previous = self._gpu_prev
            if previous is not None:
                row[_S["gpu_gap_us"]] = cuda.elapsed_us(previous[4], events[0])
                # Held until now: its end event was the gap's start.
                self._free_events.append(previous)
            self._gpu_prev = events
            row[_S["gpu"]] = GPU_TIMED

    # ---------------------------------------------------- CPU-tier copy hooks

    def copy_start(self, stream: int) -> list[int] | None:
        """On the copy thread: mark a copy's start on `stream`.

        Returns the event pair to pass to `copy_end`, or None when timing is off
        or no pair is free.
        """
        if not self.active or self._cuda is None:
            return None
        try:
            pair = self._copy_free.popleft()
        except IndexError:
            return None
        self._cuda.record(pair[0], stream)
        return pair

    def copy_end(
        self, pair: list[int], stream: int, is_store: bool, num_blocks: int
    ) -> None:
        """On the copy thread: mark the copy's end."""
        self._cuda.record(pair[1], stream)
        self._copies.append((time.monotonic(), is_store, num_blocks, pair))

    def record_copy(self, is_store: bool, num_blocks: int, wall_us: float) -> None:
        """Record an already-timed copy (e.g. Rust DiskBackend wall time)."""
        if not self.active:
            return
        self._copies.append((time.monotonic(), is_store, num_blocks, wall_us))

    # ------------------------------------------------------------------ output

    @property
    def next_step(self) -> int:
        """The `step` of the next row recorded."""
        return self._step

    def drain(self) -> dict[str, Any]:
        """Return and clear the rows gathered since the last drain."""
        start = perf_counter_ns()
        if self._cuda is not None:
            self._harvest()
        now = time.monotonic()
        steps = []
        rows = self._rows
        while rows:
            row = rows[0]
            if row[_S["gpu"]] == GPU_PENDING:
                if now - row[_S["t"]] < _PENDING_GPU_TIMEOUT_S:
                    break
                row[_S["gpu"]] = GPU_SKIPPED
            steps.append(rows.popleft())
        requests, self._requests = self._requests, []
        copies = []
        pending_copies: deque[tuple] = deque()
        while self._copies:
            item = self._copies.popleft()
            t, is_store, num_blocks, timing = item
            if isinstance(timing, list):
                if self._cuda.done(timing[1]):
                    gpu_us = self._cuda.elapsed_us(timing[0], timing[1])
                    copies.append([t, int(is_store), num_blocks, gpu_us])
                    self._copy_free.append(timing)
                elif now - t < _PENDING_GPU_TIMEOUT_S:
                    pending_copies.append(item)
            else:
                copies.append([t, int(is_store), num_blocks, timing])
        self._copies.extendleft(reversed(pending_copies))
        self._count("drain")
        self._cost_ns[_COST_DRAIN] += perf_counter_ns() - start
        return {
            "version": FORMAT_VERSION,
            "clock": {"wall": time.time(), "monotonic": now},
            "active": self.active,
            "info": self.info,
            "hooks": dict(self.hooks),
            # Cumulative engine-thread time in recorder code, by category (ns).
            "cost_ns": dict(zip(COST_CATEGORIES, self._cost_ns)),
            "dropped": self._dropped,
            "step_columns": STEP_COLUMNS,
            "steps": steps,
            "request_columns": REQUEST_COLUMNS,
            "requests": requests,
            "copy_columns": COPY_COLUMNS,
            "copies": copies,
            "sidecar_running": self._sidecar is not None
            and self._sidecar.poll() is None,
            "sidecar": self._read_sidecar(),
            "pyspy": self._pyspy_status(),
        }

    def _log_summary(self, now: float) -> None:
        if self._cuda is not None:
            self._harvest()
        window, self._window = self._window, []
        elapsed = now - self._last_summary
        self._last_summary = now

        def median(name: str) -> float | None:
            values = [row[_S[name]] for row in window if row[_S[name]] is not None]
            return round(statistics.median(values), 1) if values else None

        busy = [row for row in window if row[_S["tokens"]]]
        logger.info(
            "[FLIGHT] steps=%d busy=%d steps/s=%.1f tokens/step=%s "
            "gpu_forward_us=%s gpu_draft_us=%s gpu_gap_us=%s cpu_wait_us=%s "
            "self_us=%s self_us_max=%s",
            len(window),
            len(busy),
            len(window) / elapsed if elapsed > 0 else 0.0,
            median("tokens"),
            median("gpu_forward_us"),
            median("gpu_draft_us"),
            median("gpu_gap_us"),
            median("cpu_wait_us"),
            median("self_us"),
            max((row[_S["self_us"]] for row in window), default=None),
        )


def _allow_any_tracer() -> None:
    """Let py-spy, a child of this process, read it.

    With Yama's `ptrace_scope=1` (Modal's gVisor sets it), a process can only be
    traced by its ancestors unless it names a tracer with `PR_SET_PTRACER`.
    """
    import ctypes

    pr_set_ptracer, pr_set_ptracer_any = 0x59616D61, ctypes.c_ulong(2**64 - 1)
    try:
        ctypes.CDLL(None, use_errno=True).prctl(
            pr_set_ptracer, pr_set_ptracer_any, 0, 0, 0
        )
    except (OSError, AttributeError):
        logger.warning("Flight recorder: prctl(PR_SET_PTRACER) is unavailable")


_recorder: FlightRecorder | None = None
_checked = False


def get() -> FlightRecorder | None:
    """The process's recorder, or None when ``VLLM_FLIGHT_RECORDER`` is off."""
    global _recorder, _checked
    if not _checked:
        import vllm.envs as envs

        _checked = True
        if envs.VLLM_FLIGHT_RECORDER:
            _recorder = FlightRecorder()
    return _recorder


def attach_engine(engine: Any) -> None:
    recorder = get()
    if recorder is not None:
        recorder.attach_engine(engine)


def drain() -> dict[str, Any] | None:
    recorder = get()
    return recorder.drain() if recorder is not None else None


def profile_python(seconds: float, rate: int = 50) -> dict[str, Any] | None:
    recorder = get()
    return recorder.profile_python(seconds, rate) if recorder is not None else None


def set_active(active: bool) -> bool | None:
    """Pause or resume recording; returns the new state, or None when off."""
    recorder = get()
    if recorder is None:
        return None
    recorder.set_active(active)
    return active
