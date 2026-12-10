# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable
from datetime import timedelta
from typing import TYPE_CHECKING

from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from torch.distributed import Store

    from vllm.config import VllmConfig

_DRAIN_KEY = "supervised_frontend_drain"
_POLL_INTERVAL = 0.25


class DPGroupDrain:
    """Keep all supervised engine ranks alive until every frontend has drained."""

    def __init__(self, store: Store, rank: int, size: int):
        self.store = store
        self.rank = rank
        self.drained_keys = [f"frontend_drained/{i}" for i in range(size)]
        self.draining = False
        self.peer_failed = threading.Event()
        self._stopped = threading.Event()
        self.store.compare_set(_DRAIN_KEY, b"", b"running")

    @classmethod
    def for_config(cls, config: VllmConfig) -> DPGroupDrain | None:
        parallel = config.parallel_config
        if (
            not config.model_config.is_moe
            or parallel.enable_elastic_ep
            or parallel.enable_fault_tolerance
            or parallel.data_parallel_backend != "mp"
            or not parallel._coord_store_port
        ):
            return None

        from vllm.distributed.utils import create_tcp_store

        store = create_tcp_store(
            parallel.data_parallel_master_ip,
            parallel._coord_store_port,
            is_master=False,
            wait_for_workers=False,
            timeout=timedelta(seconds=min(config.shutdown_timeout, 5)),
        )
        return cls(store, parallel.data_parallel_rank, parallel.data_parallel_size)

    def watch(
        self,
        request_shutdown: Callable[[], object],
        local_failure: Callable[[], bool] | None = None,
    ) -> None:
        def monitor() -> None:
            notified = False
            while not self._stopped.is_set():
                if local_failure and local_failure():
                    self.fail()
                try:
                    state = self.store.get(_DRAIN_KEY)
                except RuntimeError:
                    state = b"failed"
                if self._stopped.is_set():
                    return
                if state == b"failed":
                    self.peer_failed.set()
                    request_shutdown()
                    return
                if state == b"draining" and not notified:
                    notified = True
                    request_shutdown()
                self._stopped.wait(_POLL_INTERVAL)

        threading.Thread(target=monitor, name="DPDrainMonitor", daemon=True).start()

    def stop_watching(self) -> None:
        self._stopped.set()

    def begin(self) -> None:
        self.store.compare_set(_DRAIN_KEY, b"running", b"draining")

    def fail(self) -> None:
        self.peer_failed.set()
        # A missing store already tells the other frontends to abort.
        with contextlib.suppress(RuntimeError):
            self.store.set(_DRAIN_KEY, b"failed")

    def wait_for_peers(self, deadline: float) -> None:
        self.store.set(self.drained_keys[self.rank], b"1")
        self._wait_for_keys(self.drained_keys, deadline)
        # Rank 0 owns the store. Keep it alive until every other frontend has
        # observed that all HTTP responses have completed.
        if self.rank == 0:
            self._wait_for_keys(
                [f"frontend_leaving/{i}" for i in range(1, len(self.drained_keys))],
                deadline,
            )
            self.stop_watching()
        else:
            self.stop_watching()
            self.store.set(f"frontend_leaving/{self.rank}", b"1")

    def _wait_for_keys(self, keys: list[str], deadline: float) -> None:
        while not self.peer_failed.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("DP drain deadline expired")
            if self.store.check(keys):
                return
            self.peer_failed.wait(min(remaining, _POLL_INTERVAL))
        raise RuntimeError("Lost a DP frontend during shutdown")

    def guard_admission(self, app: ASGIApp) -> ASGIApp:
        async def serve(scope: Scope, receive: Receive, send: Send) -> None:
            if self.draining:
                if scope["type"] == "http":
                    await Response(status_code=503)(scope, receive, send)
                    return
                if scope["type"] == "websocket":
                    await send({"type": "websocket.close", "code": 1001})
                    return
            await app(scope, receive, send)

        return serve
