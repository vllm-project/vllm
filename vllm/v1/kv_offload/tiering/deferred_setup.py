# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import ClassVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import ReqContext
from vllm.v1.kv_offload.tiering.base import SecondaryTierRequestContext

logger = init_logger(__name__)


class DeferredPrimaryRegionSetup:
    """Register primary memory after worker setup and admit requests once ready."""

    supports_async_init: ClassVar[bool] = True
    tier_type: str
    _ready = True
    _init_lock: threading.Lock | None = None
    _init_thread: threading.Thread | None = None
    _pending_init: Callable[[], None] | None = None
    _skipped_requests: set[str] | None = None

    def _init_region(self, initialize: Callable[[], None], *, defer: bool) -> None:
        if not defer:
            initialize()
            return
        self._ready = False
        self._skipped_requests = set()
        self._init_lock = threading.Lock()
        self._pending_init = initialize

    def start_background_init(self) -> None:
        if self._init_lock is None:
            return
        with self._init_lock:
            initialize = self._pending_init
            if initialize is None:
                return
            self._pending_init = None
            thread = threading.Thread(
                target=self._run_init,
                args=(initialize,),
                name="vllm_offload_tier_setup",
                daemon=True,
            )
            try:
                thread.start()
            except RuntimeError:
                logger.exception(
                    "Failed to start %s tier initialization", self.tier_type
                )
                return
            self._init_thread = thread

    def _run_init(self, initialize: Callable[[], None]) -> None:
        try:
            initialize()
        except Exception:
            logger.exception("Failed to initialize %s tier", self.tier_type)
        else:
            self._ready = True

    def is_ready(self) -> bool:
        return self._ready

    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        return SecondaryTierRequestContext(
            receives_stores=self._admit_request(req_context)
        )

    def _admit_request(self, req_context: ReqContext) -> bool:
        if self._ready:
            return True
        assert self._skipped_requests is not None
        self._skipped_requests.add(req_context.req_id)
        return False

    def _request_is_ready(self, req_context: ReqContext) -> bool:
        return self._ready and (
            self._skipped_requests is None
            or req_context.req_id not in self._skipped_requests
        )

    def _finish_request(self, req_context: ReqContext) -> bool:
        """Forget an admission skip and report whether tier cleanup is needed."""
        if self._skipped_requests and req_context.req_id in self._skipped_requests:
            self._skipped_requests.remove(req_context.req_id)
            return False
        return self._ready

    def _finish_background_init(self) -> None:
        """Cancel pending setup or wait for registration before releasing memory."""
        if self._init_lock is None:
            return
        with self._init_lock:
            self._pending_init = None
            if self._init_thread is not None:
                self._init_thread.join()
                self._init_thread = None
