# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NIXL offloading worker — device<->file transfers via a NIXL storage backend."""

import contextlib
import glob
import itertools
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any

import torch
from packaging.version import Version

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils import nixl as nixl_utils
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    IOCompletion,
    KVCacheAccess,
    LoadStoreSpec,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.worker import (
    AbandonedIOError,
    FileOp,
    FSOffloadingWorker,
    new_temp_path,
    publish_temp_file,
    remove_if_short,
    remove_temp_file,
)

logger = init_logger(__name__)

# Files per NIXL transfer, so open files stay bounded and a large job's I/O
# overlaps the preparation of its next transfer.
_FILES_PER_XFER = 32
# Sleep between polls of in-flight transfers, doubled while none finishes.
_MIN_POLL_S = 20e-6
_MAX_POLL_S = 200e-6
# Default time after which an in-flight transfer is given up as stuck.
_STUCK_S = 60
# Sleep between polls of abandoned transfers for their release.
_REAPER_POLL_S = 1.0
# NIXL states of a transfer that may still read or write its memory.
_IN_FLIGHT = ("PROC", "PEND")


class _Xfer:
    """One NIXL transfer: up to _FILES_PER_XFER files of one submit_io call."""

    __slots__ = (
        "file_ops",
        "is_store",
        "ready_event",
        "future",
        "n_files",
        "publish",
        "reg",
        "handle",
        "posted_at",
        "error",
    )

    def __init__(
        self,
        file_ops: list[tuple[str, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ):
        self.file_ops = file_ops
        self.is_store = is_store
        self.ready_event = ready_event
        self.future: Future[None] = Future()
        # Files registered with NIXL, which holds each one open until the
        # registration is released.
        self.n_files = 0
        # (temp path, final path) of each stored file.
        self.publish: list[tuple[str, str]] = []
        self.reg: Any = None
        self.handle: Any = None
        self.posted_at = 0.0
        self.error: Exception | None = None

    def ready(self) -> bool:
        try:
            return self.ready_event.query()
        except Exception:
            # Let _post's synchronize() raise and fail this transfer.
            return True


@dataclass(slots=True)
class _KeptResources:
    """What abandoned transfers may still use. It outlives the worker, and is
    released once NIXL reports all of its transfers finished."""

    agent: Any
    kv_tensors: list[torch.Tensor]
    vram_reg: Any
    xfers: list[_Xfer]


_KEPT_ALIVE: list[_KeptResources] = []
_KEPT_LOCK = threading.Lock()


def _keep_alive(kept: _KeptResources) -> None:
    with _KEPT_LOCK:
        _KEPT_ALIVE.append(kept)
        if len(_KEPT_ALIVE) == 1:
            threading.Thread(target=_reap, name="nixl-fs-reaper", daemon=True).start()


def _release_if_finished(agent: Any, x: _Xfer) -> bool:
    try:
        if x.handle is not None:
            if agent.check_xfer_state(x.handle) in _IN_FLIGHT:
                return False
            agent.release_xfer_handle(x.handle)
            x.handle = None
        if x.reg is not None:
            agent.deregister_memory(x.reg)
            x.reg = None
    except Exception as e:
        logger.warning("Cannot release an abandoned NIXL transfer yet: %s", e)
        return False
    return True


def _reap() -> None:
    """Release the kept resources of finished transfers; ends when none are
    left."""
    while True:
        time.sleep(_REAPER_POLL_S)
        with _KEPT_LOCK:
            for kept in list(_KEPT_ALIVE):
                kept.xfers = [
                    x for x in kept.xfers if not _release_if_finished(kept.agent, x)
                ]
                if kept.xfers:
                    continue
                try:
                    kept.agent.deregister_memory(kept.vram_reg)
                except Exception as e:
                    logger.warning("Failed to deregister KV cache memory: %s", e)
                _KEPT_ALIVE.remove(kept)
                logger.info("Released the NIXL resources of abandoned transfers")
            if not _KEPT_ALIVE:
                return


def _check_gds_batch_supported() -> None:
    # NIXL's GDS (batch) backend before 1.6 reports failed and short I/O as
    # successful. Fail closed if the installed version is unknown.
    installed = nixl_utils.get_nixl_version()
    if installed is None or Version(installed) < Version("1.6.0"):
        raise RuntimeError(
            "nixl_backend 'GDS' requires NIXL >= 1.6.0: the GDS backend of "
            "older NIXL reports failed and short I/O as successful. Use "
            "nixl_backend 'GDS_MT' instead."
        )


class NIXLOffloadingWorker(FSOffloadingWorker):
    """Device<->file transfers through a NIXL storage backend (GDS_MT by
    default), which owns the I/O parallelism: each transfer covers up to
    _FILES_PER_XFER files of a job.

    One dispatcher thread makes every NIXL call after init: it waits for a
    transfer's ready_event, registers its files (NIXL opens them), posts it,
    polls it, and releases it only once it is no longer in flight. Stores write temp
    files that are renamed into place only after their transfer succeeds, so
    readers never see a partial block.
    """

    extra_config_keys = frozenset(
        {
            "nixl_backend",
            "nixl_backend_params",
            "nixl_max_inflight_files",
            "nixl_xfer_timeout_s",
        }
    )

    @classmethod
    def supports_sleep_mode(cls, extra_config: Mapping[str, Any]) -> bool:
        # The KV cache stays registered with NIXL, so it cannot be remapped.
        return False

    @classmethod
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        # NIXL registers the KV cache with cuFile, which needs each segment
        # backed by one physical allocation, and keeps it registered.
        return KVCacheAccess.REGISTERS_PINNED

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: Mapping[str, Any],
    ):
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            kv_caches=kv_caches,
        )
        nixl_agent = nixl_utils.NixlWrapper
        if nixl_agent is None:
            raise RuntimeError("fs_backend 'nixl' requires the nixl package.")
        # 1.5.2 opens registered files itself (path mode).
        nixl_utils.check_nixl_version("1.5.2")
        backend = extra_config.get("nixl_backend", "GDS_MT")
        if backend == "GDS":
            _check_gds_batch_supported()
        params = extra_config.get("nixl_backend_params") or {}
        if not isinstance(params, Mapping):
            raise ValueError("nixl_backend_params must be a mapping")
        params = {
            k: str(v).lower() if isinstance(v, bool) else str(v)
            for k, v in params.items()
            if v is not None
        }
        self._max_files = int(extra_config.get("nixl_max_inflight_files", 128))
        if self._max_files < _FILES_PER_XFER:
            raise ValueError(
                f"nixl_max_inflight_files must be at least {_FILES_PER_XFER}"
            )
        self._stuck_s = float(extra_config.get("nixl_xfer_timeout_s", _STUCK_S))
        if self._stuck_s <= 0:
            raise ValueError("nixl_xfer_timeout_s must be positive")
        self._device = device
        self._can_write = OffloadAccessMode.from_config(
            extra_config.get("access_mode")
        ).can_write
        self._queue: deque[_Xfer] = deque()
        self._cv = threading.Condition()
        self._closing = False
        # Owned by the dispatcher thread.
        self._pending: deque[_Xfer] = deque()
        self._inflight: list[_Xfer] = []
        # Path-mode registrations need a unique devId per file. If NIXL cannot
        # parse the path it uses devId as an fd, so start far above real fds.
        self._file_ids = itertools.count(1 << 30)
        self._thread: threading.Thread | None = None
        self._vram_reg: Any = None
        self._kv_tensors = [t.tensor for t in kv_caches.tensors]
        # A transfer was given up while it may still use the KV cache and NIXL.
        self._abandoned = False
        self._abandoned_xfers: list[_Xfer] = []
        # A transfer's files could not be released: post no more transfers.
        self._stopped = False
        self._name = f"vllm-fs-{uuid.uuid4().hex}"
        self._agent: Any = nixl_agent(
            self._name,
            nixl_utils.nixl_agent_config(backends=[], enable_prog_thread=False),
        )
        try:
            try:
                self._agent.create_backend(backend, params)
            except Exception as e:
                plugins = None
                with contextlib.suppress(Exception):
                    plugins = self._agent.get_plugin_list()
                raise RuntimeError(
                    f"Cannot create NIXL backend {backend!r} (plugins: {plugins}): {e}"
                ) from e
            # Register each allocation once, from its first to its last block:
            # transfers use interior pointers.
            regions: dict[int, tuple[int, int]] = {}
            for t in kv_caches.tensors:
                base = t.tensor.untyped_storage().data_ptr()
                start = t.tensor.data_ptr()
                end = t.tensor[-1].data_ptr() + t.tensor[-1].nbytes
                lo, hi = regions.get(base, (start, end))
                regions[base] = (min(lo, start), max(hi, end))
            self._vram_reg = self._agent.register_memory(
                [(lo, hi - lo, device.index, "") for lo, hi in regions.values()],
                "VRAM",
            )
            thread = threading.Thread(target=self._run, name="nixl-fs-io", daemon=True)
            thread.start()
            self._thread = thread
            if self._can_write:
                self._probe(kv_caches.tensors[0], root_dir, backend)
        except Exception:
            try:
                self.shutdown_dispatch()
            finally:
                self.shutdown_backend()
            raise
        logger.info("NIXL offloading worker: backend %s, params %s", backend, params)

    def _probe(self, kv: CanonicalKVCacheTensor, root_dir: str, backend: str) -> None:
        """Store and load back the last block of a KV tensor (an interior
        pointer, like real transfers), so that a backend that cannot do I/O
        under root_dir fails init rather than every job. The KV cache holds no
        data yet, so the load may overwrite the block."""
        os.makedirs(root_dir, exist_ok=True)
        path = os.path.join(root_dir, f".nixl_probe_{uuid.uuid4().hex}")
        ops = [FileOp(kv.tensor[-1].data_ptr(), kv.page_size_bytes, 0)]

        def cleanup() -> None:
            # A store that did not finish leaves its temp file. Remove it
            # first: renaming it would create the path.
            for p in (*glob.glob(f"{glob.escape(path)}_*.tmp"), path):
                with contextlib.suppress(FileNotFoundError):
                    os.remove(p)

        try:
            for is_store in (True, False):
                event = torch.Event()
                event.record()
                (completion,) = self.submit_io([(path, ops)], is_store, event)
                assert isinstance(completion, Future)
                completion.result()
        except Exception as e:
            raise RuntimeError(
                f"NIXL {backend} probe failed under root_dir={root_dir!r}: {e}"
            ) from e
        finally:
            cleanup()

    def _accepting(self) -> bool:
        return not (self._abandoned or self._stopped or self._closing)

    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        return self._accepting() and super().submit_store(job_id, device_ptrs, dst_spec)

    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        return self._accepting() and super().submit_load(
            job_id, src_spec, device_ptrs, expedited
        )

    def submit_io(
        self,
        file_ops: list[tuple[str, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        xfers = [
            _Xfer(file_ops[i : i + _FILES_PER_XFER], is_store, ready_event)
            for i in range(0, len(file_ops), _FILES_PER_XFER)
        ]
        with self._cv:
            if self._closing:
                raise RuntimeError("NIXL offloading worker is shut down")
            self._queue.extend(xfers)
            self._cv.notify()
        return [x.future for x in xfers]

    def _run(self) -> None:
        try:
            self._dispatch()
        except BaseException:
            # Unblock waiters instead of hanging them and refuse new jobs.
            msg = "NIXL offloading dispatcher failed"
            logger.exception(msg)
            with self._cv:
                self._closing = True
                self._pending.extend(self._queue)
                self._queue.clear()
            # A transfer with a handle may be in flight and still use its
            # memory and files, so let it finish before completing its future.
            inflight = [
                x
                for x in (*self._inflight, *self._pending)
                if x.handle and not x.future.done()
            ]
            try:
                for x in self._pending:
                    if not x.handle and not x.future.done():
                        x.error = RuntimeError(msg)
                        self._finish(x)
                while inflight:
                    inflight = [x for x in inflight if not self._poll(x)]
                    time.sleep(_MAX_POLL_S)
            except BaseException:
                logger.exception("Abandoning in-flight NIXL transfers")
                self._abandoned = True
                for x in inflight:
                    if not x.future.done():
                        self._abandon(x, msg)

    def _dispatch(self) -> None:
        current_platform.set_device(self._device)
        pending, poll_s = self._pending, _MIN_POLL_S
        while True:
            with self._cv:
                if not (self._queue or pending or self._inflight):
                    if self._closing:
                        return
                    self._cv.wait()
                pending.extend(self._queue)
                self._queue.clear()
            # Post in submission order once the device data is ready, blocking
            # on the event only when no transfer needs polling.
            while pending and (
                not self._inflight
                or (
                    sum(x.n_files for x in self._inflight) + len(pending[0].file_ops)
                    <= self._max_files
                    and pending[0].ready()
                )
            ):
                if not self._post(pending[0]):
                    self._inflight.append(pending[0])
                pending.popleft()
                poll_s = _MIN_POLL_S
            running = [x for x in self._inflight if not self._poll(x)]
            if len(running) < len(self._inflight):
                poll_s = _MIN_POLL_S
            elif running:
                with self._cv:
                    if not self._queue:
                        self._cv.wait(poll_s)
                poll_s = min(2 * poll_s, _MAX_POLL_S)
            self._inflight = running

    def _post(self, x: _Xfer) -> bool:
        """Register the transfer's files and post it. Returns whether it is
        finished; otherwise it is in flight."""
        dev = self._device.index
        regs: list[tuple[int, int, int, str]] = []
        mem: list[tuple[int, int, int]] = []
        files: list[tuple[int, int, int]] = []
        try:
            if self._abandoned or self._stopped:
                raise RuntimeError("NIXL offloading worker stopped after a failure")
            x.ready_event.synchronize()
            for path, ops in x.file_ops:
                if not ops:
                    continue
                if x.is_store:
                    tmp_path = new_temp_path(path)
                    if tmp_path is None:
                        continue
                    # Listed first: registration may create it, then fail.
                    x.publish.append((tmp_path, path))
                    meta = f"rw,direct,create:{tmp_path}"
                else:
                    meta = f"ro,direct:{path}"
                file_id = next(self._file_ids)
                # len 0 registers the whole file.
                regs.append((0, 0, file_id, meta))
                for op in ops:
                    mem.append((op.device_ptr, op.size_bytes, dev))
                    files.append((op.file_offset, op.size_bytes, file_id))
            if mem:
                agent = self._agent
                x.reg = agent.register_memory(regs, "FILE")
                x.n_files = len(regs)
                x.handle = agent.initialize_xfer(
                    "WRITE" if x.is_store else "READ",
                    agent.get_xfer_descs(mem, "VRAM"),
                    agent.get_xfer_descs(files, "FILE"),
                    self._name,
                )
                x.posted_at = time.monotonic()
                state = agent.transfer(x.handle)
                if state in _IN_FLIGHT:
                    return False
                if state != "DONE":
                    raise RuntimeError(f"NIXL transfer state {state}")
        except Exception as e:
            x.error = e
        self._finish(x)
        return True

    def _poll(self, x: _Xfer) -> bool:
        """Returns whether the transfer is finished or abandoned, so no longer
        in flight."""
        try:
            state = self._agent.check_xfer_state(x.handle)
        except Exception as e:
            return self._abandon(x, f"NIXL transfer state unknown: {e}", e)
        if state in _IN_FLIGHT:
            if time.monotonic() - x.posted_at > self._stuck_s:
                return self._abandon(
                    x, f"NIXL transfer not done after {self._stuck_s:g} s"
                )
            return False
        if state != "DONE":
            x.error = RuntimeError(f"NIXL transfer state {state}")
        self._finish(x)
        return True

    def _abandon(self, x: _Xfer, msg: str, cause: Exception | None = None) -> bool:
        """Fail the future of a transfer that may still be in flight and stop
        the worker. The transfer, the agent and the registrations stay alive in
        `_KEPT_ALIVE` until NIXL reports the transfer finished."""
        logger.error("NIXL offloading stopped, refusing new jobs: %s", msg)
        self._abandoned = True
        self._abandoned_xfers.append(x)
        self._remove_short_files(x)
        for tmp_path, _ in x.publish:
            remove_temp_file(tmp_path)
        failure = AbandonedIOError(msg)
        failure.__cause__ = cause
        x.future.set_exception(failure)
        return True

    @staticmethod
    def _remove_short_files(x: _Xfer) -> None:
        """Drop the short files of a failed load, which later stores skip."""
        if not x.is_store:
            for path, ops in x.file_ops:
                if ops:
                    remove_if_short(path, ops)

    def _finish(self, x: _Xfer) -> None:
        """Release a transfer that is not in flight, publish or drop its
        files, and complete its future."""
        error = x.error
        if error is not None:
            self._remove_short_files(x)
        try:
            if x.handle is not None:
                self._agent.release_xfer_handle(x.handle)
                x.handle = None
            if x.reg is not None:
                # NIXL closes the files.
                self._agent.deregister_memory(x.reg)
                x.reg = None
                x.n_files = 0
        except Exception as e:
            # NIXL may still use the files: keep them rather than release.
            msg = f"NIXL transfer could not be released, keeping its files: {e}"
            # With a handle, it may still be in flight.
            in_flight = x.handle is not None
            if in_flight:
                self._abandon(x, msg, e)
            else:
                logger.error("NIXL offloading stopped, refusing new jobs: %s", msg)
                self._stopped = True
                for tmp_path, _ in x.publish:
                    remove_temp_file(tmp_path)
                failure = RuntimeError(msg)
                failure.__cause__ = e
                x.future.set_exception(failure)
            return
        for tmp_path, path in x.publish:
            if error is None:
                try:
                    publish_temp_file(tmp_path, path)
                    continue
                except OSError as e:
                    error = e
            remove_temp_file(tmp_path)
        if error is None:
            x.future.set_result(None)
        else:
            x.future.set_exception(error)

    def shutdown_dispatch(self) -> None:
        """Stop taking jobs and wait for the dispatcher to drain all of them."""
        with self._cv:
            self._closing = True
            self._cv.notify()
        if self._thread is not None:
            self._thread.join()

    def shutdown_backend(self) -> None:
        if self._abandoned:
            if self._agent is not None:
                logger.warning("Keeping NIXL resources that abandoned transfers use")
                _keep_alive(
                    _KeptResources(
                        self._agent,
                        self._kv_tensors,
                        self._vram_reg,
                        self._abandoned_xfers,
                    )
                )
                self._agent = None
            return
        if self._vram_reg is not None:
            try:
                self._agent.deregister_memory(self._vram_reg)
            except Exception as e:
                logger.warning("Failed to deregister KV cache memory: %s", e)
            self._vram_reg = None
        # Dropping the agent destroys its backends (e.g. GDS closes cuFile).
        self._agent = None
        logger.info("NIXL offloading worker shut down")
