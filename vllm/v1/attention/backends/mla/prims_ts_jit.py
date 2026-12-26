# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cold-start compile parallelism for FlashInfer's prims_ts sparse MLA plans
(startup only: the same kernels, the same artifacts, the same plans).

A prims_ts plan compiles its schedule's CuTe-DSL kernel on first use (7-34 s
each, ~23 s typical on Grace). A measured server starts with an empty per-run
FlashInfer cache, so every start compiles them: 9 kernels for the DEP32
prefill geometry (33 row buckets), 137 s of the official HT1 prefill start,
because one rank per node compiled 6 of them back to back while its peers
waited on the per-kernel lock (the small-row buckets, where most schedules
change, sit at the start of rank 0's rotation only).

Two parts, both off with ``VLLM_FI_CUTE_DSL_PARALLEL_JIT=0``:

1. ``enable_parallel_jit`` patches ``JitSpecCuteDsl.build_and_load``: the
   compile runs under a per-kernel file lock (FlashInfer holds one lock per op
   family for the whole compile) via FlashInfer's own ``compile_and_persist``.
   Inside ``nonblocking()`` a kernel whose lock another process holds raises
   ``KernelBusy`` instead of waiting, so a planner skips that row bucket, plans
   the others and comes back to it later: the node's planners spread over
   distinct kernels instead of queueing behind one.
2. ``start_precompile`` (``VLLM_PRIMS_TS_PRECOMPILE``, default ``auto``) starts
   helper processes when the first prims_ts attention layer is constructed,
   i.e. before the weights load, which plan every row bucket of that geometry
   on the rank's GPU with (1) and exit. The ~2 min weight load hides the
   compiles; the rank's own planning (profile run) waits for its helpers and
   then loads every kernel from the cache. Helpers hold a CUDA context only
   while they compile and are gone before the KV-cache memory profile.

This module imports nothing from vLLM at module level: helpers run it as a
script (``runpy``) with only torch, FlashInfer and filelock.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time

logger = logging.getLogger("vllm.prims_ts_jit")

_tls = threading.local()


class KernelBusy(Exception):
    """Another process holds the per-kernel compile lock (nonblocking mode)."""


class nonblocking:
    """Within this context a kernel being compiled elsewhere raises KernelBusy."""

    def __enter__(self):
        self._prev = getattr(_tls, "nonblocking", False)
        _tls.nonblocking = True
        return self

    def __exit__(self, *exc):
        _tls.nonblocking = self._prev
        return False


def parallel_enabled() -> bool:
    return os.environ.get("VLLM_FI_CUTE_DSL_PARALLEL_JIT", "1") == "1"


def enable_parallel_jit(log: logging.Logger | None = None) -> bool:
    """Install the per-kernel-lock build (idempotent). False if unavailable."""
    if not parallel_enabled():
        return False
    try:
        from filelock import FileLock, Timeout
        from flashinfer.jit import cute_dsl_core
    except Exception:  # noqa: BLE001 -- older FlashInfer: keep its behaviour
        return False
    cls = cute_dsl_core.JitSpecCuteDsl
    if getattr(cls, "_vllm_parallel_jit", False):
        return True
    if not hasattr(cls, "compile_and_persist"):
        return False
    original = cls.build_and_load
    say = log or logger

    def build_and_load(self):
        if os.environ.get("FLASHINFER_DISABLE_JIT"):
            return original(self)
        cached = self.try_load()
        if cached is not None:
            return cached
        lock = FileLock(
            f"{self.lock_path}.{self.kernel_name[-64:]}.klock", thread_local=False
        )
        try:
            lock.acquire(timeout=0 if getattr(_tls, "nonblocking", False) else -1)
        except Timeout:
            raise KernelBusy(self.name) from None
        try:
            cached = self.try_load()
            if cached is not None:
                return cached
            say.info("Compiling CuTe-DSL kernel %s (per-kernel lock)", self.name)
            self.compile_and_persist()
            return self.load()
        finally:
            lock.release()

    cls.build_and_load = build_and_load
    cls._vllm_parallel_jit = True
    return True


def plan_kwargs(torch, max_topk: int, kv_cache_format: str, return_lse: bool):
    """The plan arguments of vLLM's prims_ts plans (`_PrimsTSPlans.get`)."""
    return dict(
        max_topk=max_topk,
        max_q_len=1,
        packed_query=True,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        kv_cache_format=kv_cache_format,
        return_lse=return_lse,
    )


def rotate(seq, slot: int, nslots: int):
    seq = list(seq)
    if not seq or nslots <= 1:
        return seq
    k = (slot % nslots) * len(seq) // nslots
    return seq[k:] + seq[:k]


def plan_all(make_plan, rows_list, log=None):
    """Plan every entry of rows_list: first pass skips kernels another process is
    compiling, later passes wait for them (by then usually cached). Returns
    ({rows: plan}, stats)."""
    plans, stats = {}, {"busy": 0, "passes": 0}
    pending = list(rows_list)
    blocking = not parallel_enabled()
    while pending:
        stats["passes"] += 1
        retry = []
        for rows in pending:
            try:
                if blocking:
                    plans[rows] = make_plan(rows)
                else:
                    with nonblocking():
                        plans[rows] = make_plan(rows)
            except KernelBusy:
                stats["busy"] += 1
                retry.append(rows)
        if retry and len(retry) == len(pending):
            # Nothing progressed this pass: every remaining kernel is being
            # compiled elsewhere. Wait on the locks (one at a time).
            blocking = True
        pending = retry
    return plans, stats


# ---------------------------------------------------------------- helpers

_state: dict = {"procs": [], "started": None, "geoms": set(), "waited": False}
_state_lock = threading.Lock()


def node_gpu_slot() -> tuple[int, int]:
    """(this process's GPU index on the node, GPUs on the node). Counts the
    node's GPUs with NVML when available, so a worker that sees only its own GPU
    (CUDA_VISIBLE_DEVICES=<one id>) still sizes the per-node helper pool and
    gets a distinct slot."""
    import torch

    dev = torch.accelerator.current_device_index()
    n = max(torch.cuda.device_count(), 1)
    try:
        try:
            import pynvml
        except ImportError:
            from vllm.third_party import pynvml

        pynvml.nvmlInit()
        n = max(n, int(pynvml.nvmlDeviceGetCount()))
    except Exception:  # noqa: BLE001
        pass
    cvd = [x.strip() for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    if cvd and all(x.isdigit() for x in cvd) and dev < len(cvd):
        dev = int(cvd[dev])
    return dev % n, n


def _helpers_per_rank() -> int:
    v = os.environ.get("VLLM_PRIMS_TS_PRECOMPILE", "auto").strip().lower()
    if v in ("0", "off", "false", "no", ""):
        return 0
    if v == "auto":
        try:
            n = node_gpu_slot()[1]
        except Exception:  # noqa: BLE001
            n = 4
        return max(1, -(-12 // n))  # ~12 helpers per node
    return max(0, int(v))


def _local_rank_info() -> tuple[int, int]:
    return node_gpu_slot()


def start_precompile(
    buckets, heads: int, kv_cache_format: str, max_topk: int, return_lse: bool
) -> bool:
    """Start the helpers for one geometry (once per geometry per process)."""
    if not parallel_enabled():
        return False
    per_rank = _helpers_per_rank()
    if per_rank <= 0 or not buckets:
        return False
    geom = (tuple(int(b) for b in buckets), int(heads), str(kv_cache_format),
            int(max_topk), bool(return_lse))
    with _state_lock:
        if geom in _state["geoms"]:
            return False
        _state["geoms"].add(geom)
        try:
            import torch

            device = torch.accelerator.current_device_index()
            local, nlocal = _local_rank_info()
        except Exception as e:  # noqa: BLE001
            logger.warning("prims_ts precompile: no device (%s); skipped", e)
            return False
        log_dir = os.environ.get("VLLM_PRIMS_TS_LOG_DIR") or os.environ.get(
            "VLLM_CUTE_CC_LOG") or "/tmp"
        try:
            os.makedirs(log_dir, exist_ok=True)
        except OSError:
            log_dir = "/tmp"
        nslots = per_rank * nlocal
        code = (
            "import runpy; "
            f"runpy.run_path({os.path.abspath(__file__)!r}, run_name='__main__')"
        )
        for i in range(per_rank):
            slot = local * per_rank + i
            cfg = {
                "device": device,
                "buckets": list(geom[0]),
                "heads": geom[1],
                "format": geom[2],
                "max_topk": geom[3],
                "return_lse": geom[4],
                "slot": slot,
                "nslots": nslots,
            }
            path = os.path.join(
                log_dir, f"prims_ts_helper.{os.getpid()}.{len(_state['procs'])}.log"
            )
            try:
                out = open(path, "w")
                p = subprocess.Popen(
                    [sys.executable, "-c", code, json.dumps(cfg)],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                    cwd="/", env=dict(os.environ), close_fds=True,
                )
                out.close()
            except Exception as e:  # noqa: BLE001
                logger.warning("prims_ts precompile: helper start failed (%s)", e)
                break
            _state["procs"].append((p, path))
        if _state["started"] is None:
            _state["started"] = time.monotonic()
        n = len(_state["procs"])
    logger.info(
        "prims_ts precompile: %d helper(s) on device %d for %d row buckets "
        "(heads %d, %s, topk %d, lse %s; %d helper slots on this node)",
        per_rank, device, len(geom[0]), heads, kv_cache_format, max_topk,
        return_lse, nslots,
    )
    return n > 0


def wait_precompile(timeout_s: float | None = None) -> dict:
    """Wait for this process's helpers (before planning). Returns a summary."""
    with _state_lock:
        procs = list(_state["procs"])
        _state["procs"] = []
    if not procs:
        return {}
    if timeout_s is None:
        timeout_s = float(os.environ.get("VLLM_PRIMS_TS_PRECOMPILE_WAIT_S", "300"))
    t0 = time.monotonic()
    summary = {"helpers": len(procs), "compiled": 0, "busy": 0, "loaded": 0,
               "failed": 0, "killed": 0}
    for p, path in procs:
        left = max(0.0, timeout_s - (time.monotonic() - t0))
        try:
            p.wait(timeout=left)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            summary["killed"] += 1
        try:
            with open(path) as f:
                lines = [ln for ln in f if ln.startswith("PRIMS_TS_HELPER ")]
            rec = json.loads(lines[-1].split(" ", 1)[1]) if lines else {}
        except (OSError, ValueError):
            rec = {}
        if p.returncode != 0 or not rec.get("ok"):
            summary["failed"] += 1
        for k in ("compiled", "busy", "loaded"):
            summary[k] += int(rec.get(k, 0))
    waited = time.monotonic() - t0
    since = time.monotonic() - (_state["started"] or t0)
    summary.update(waited_s=round(waited, 1), since_start_s=round(since, 1))
    logger.info(
        "prims_ts precompile: %d helper(s) done %.1f s after start; waited %.1f s "
        "(compiled %d, loaded %d, busy-skipped %d, failed %d, killed %d)",
        summary["helpers"], since, waited, summary["compiled"], summary["loaded"],
        summary["busy"], summary["failed"], summary["killed"],
    )
    return summary


def _helper_main(cfg: dict) -> dict:
    import torch

    t0 = time.monotonic()
    device = torch.device("cuda", int(cfg["device"]))
    torch.cuda.set_device(device)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rec = {"ok": False, "compiled": 0, "busy": 0, "loaded": 0}
    if not enable_parallel_jit():
        rec["error"] = "parallel jit unavailable"
        return rec
    from flashinfer.attention.prims_ts import (
        BatchSparseMLADecodePagedTSWrapper,
        get_prims_ts_sparse_mla_decode_workspace_size,
    )
    from flashinfer.jit import cute_dsl_core

    # Count compiles: compile_and_persist runs only on a miss we own.
    original = cute_dsl_core.JitSpecCuteDsl.compile_and_persist

    def counted(self):
        rec["compiled"] += 1
        return original(self)

    cute_dsl_core.JitSpecCuteDsl.compile_and_persist = counted
    rec["import_s"] = round(time.monotonic() - t0, 1)
    heads = int(cfg["heads"])
    kwargs = plan_kwargs(torch, int(cfg["max_topk"]), cfg["format"],
                         bool(cfg["return_lse"]))
    buckets = [int(b) for b in cfg["buckets"]]
    size = max(
        get_prims_ts_sparse_mla_decode_workspace_size(device, rows, heads, **kwargs)
        for rows in buckets
    )
    workspace = torch.empty(size, dtype=torch.uint8, device=device)
    for rows in rotate(buckets, int(cfg["slot"]), int(cfg["nslots"])):
        try:
            with nonblocking():
                BatchSparseMLADecodePagedTSWrapper(workspace).plan(
                    device, rows, heads, **kwargs
                )
            rec["loaded"] += 1
        except KernelBusy:
            # Someone else compiles that kernel; the rank waits for it later.
            rec["busy"] += 1
    torch.cuda.synchronize(device)
    rec["loaded"] -= rec["compiled"]
    rec["ok"] = True
    rec["seconds"] = round(time.monotonic() - t0, 1)
    return rec


if __name__ == "__main__":
    _cfg = json.loads(sys.argv[1])
    try:
        _rec = _helper_main(_cfg)
    except Exception as _e:  # noqa: BLE001 -- the rank compiles what is missing
        import traceback

        traceback.print_exc()
        _rec = {"ok": False, "error": repr(_e)}
    print("PRIMS_TS_HELPER " + json.dumps(_rec), flush=True)
    sys.exit(0 if _rec.get("ok") else 1)
