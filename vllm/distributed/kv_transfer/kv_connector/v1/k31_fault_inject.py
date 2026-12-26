# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TEST ONLY: inject KV-transfer faults (KV transfer hardening).

Off unless ``VLLM_K31_FAULT_FILE`` is set. Never set it in a recipe.

While the file named by ``VLLM_K31_FAULT_FILE`` exists, NIXL calls made by
this worker fail with NIXL_ERR_REMOTE_DISCONNECT (a subclass of
``nixlRemoteDisconnectError``), and Mooncake store gets fail as a transfer
error (-800), at the rates it lists. Faults start and stop at runtime by
writing or removing the file; it is re-read at most once a second.

File format: one ``key=value`` per line or comma-separated, ``#`` comments.

    reg=0.2        D: send_notif of a PUSH_REG
    hb=0.1         heartbeat send_notif
    px=0.1         PUSH_CANCEL / PUSH_ABORT send_notif
    notif=0.1      any other send_notif
    prep=0.1       P: make_prepped_xfer (WRITE descriptors)
    post=0.1       P: transfer (WRITE post)
    poll=0.05      check_xfer_state (completion poll)
    handshake=0.5  add_remote_agent
    mc_get=0.1     Mooncake store get (whole batch fails, -800)
    roles=prefill|decode   which servers inject, matched against the
                   server's VLLM_K31_FAULT_ROLE (default: every server)
    ranks=0|2      which local TP ranks inject (default all)
    seed=1         RNG seed (default: per process)

A rate of 1 fails every call: e.g. ``ranks=2`` with every NIXL key at 1 makes
rank 2 behave like a GPU whose rail is down.
"""

from __future__ import annotations

import os
import random
import threading
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

FAULT_FILE = os.environ.get("VLLM_K31_FAULT_FILE", "")
FAULT_ROLE = os.environ.get("VLLM_K31_FAULT_ROLE", "any")
_RELOAD_S = 1.0
_PREFIXES = (
    (b"K31PC:", "px"),
    (b"K31PX:", "px"),
)


def enabled() -> bool:
    return bool(FAULT_FILE)


class _Rates:
    """Rates from the fault file, re-read at most once a second."""

    def __init__(self, path: str, role: str, rank: int) -> None:
        self.path = path
        self.role = role
        self.rank = rank
        self._lock = threading.Lock()
        self._next = 0.0
        self._mtime: float | None = None
        self._rates: dict[str, float] = {}
        self._rng = random.Random()
        self.injected: dict[str, int] = {}
        self._next_log = 0.0

    def _load(self) -> None:
        now = time.monotonic()
        if now < self._next:
            return
        self._next = now + _RELOAD_S
        try:
            mtime = os.stat(self.path).st_mtime
        except OSError:
            if self._rates:
                logger.warning("[k31-fault] %s removed: faults stopped", self.path)
            self._rates, self._mtime = {}, None
            return
        if mtime == self._mtime:
            return
        self._mtime = mtime
        rates: dict[str, float] = {}
        roles: set[str] | None = None
        ranks: set[int] | None = None
        try:
            with open(self.path) as f:
                text = f.read()
            for item in text.replace(",", "\n").replace(";", "\n").splitlines():
                item = item.split("#", 1)[0].strip()
                if not item or "=" not in item:
                    continue
                k, v = (x.strip() for x in item.split("=", 1))
                if k == "roles":
                    roles = {r.strip() for r in v.split("|") if r.strip()}
                elif k == "ranks":
                    ranks = {int(r) for r in v.split("|") if r.strip()}
                elif k == "seed":
                    self._rng.seed(int(v) * 1009 + self.rank)
                else:
                    rates[k] = float(v)
        except Exception:
            logger.warning("[k31-fault] cannot parse %s", self.path, exc_info=True)
            return
        if roles is not None and self.role not in roles:
            rates = {}
        if ranks is not None and self.rank not in ranks:
            rates = {}
        self._rates = rates
        logger.warning(
            "[k31-fault] %s rank %d: injecting %s", self.role, self.rank, rates or "nothing"
        )

    def hit(self, key: str) -> bool:
        with self._lock:
            self._load()
            rate = self._rates.get(key, 0.0)
            if rate <= 0.0 or self._rng.random() >= rate:
                return False
            self.injected[key] = self.injected.get(key, 0) + 1
            now = time.monotonic()
            if now >= self._next_log:
                self._next_log = now + 10.0
                logger.warning(
                    "[k31-fault] %s rank %d injected (cumulative): %s",
                    self.role,
                    self.rank,
                    dict(sorted(self.injected.items())),
                )
            return True


def _disconnect_cls() -> type[Exception]:
    try:
        from vllm.distributed.nixl_utils import nixlRemoteDisconnectError
    except Exception:
        nixlRemoteDisconnectError = None
    base = nixlRemoteDisconnectError if nixlRemoteDisconnectError else RuntimeError
    return type("K31InjectedRemoteDisconnect", (base,), {})


class FaultyNixl:
    """Proxy for a NIXL agent wrapper that injects REMOTE_DISCONNECTs."""

    def __init__(self, inner: Any, rates: _Rates) -> None:
        self._k31_inner = inner
        self._k31_rates = rates
        self._k31_exc = _disconnect_cls()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._k31_inner, name)

    def _k31_maybe_fail(self, key: str, what: str) -> None:
        if self._k31_rates.hit(key):
            raise self._k31_exc(f"[k31-fault] {what}: NIXL_ERR_REMOTE_DISCONNECT")

    def send_notif(self, remote_agent_name: Any, notif_msg: bytes, *a, **k):
        from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
            PUSH_REG_NOTIF_PREFIX,
        )

        msg = notif_msg if isinstance(notif_msg, bytes) else bytes(notif_msg)
        if msg.startswith(PUSH_REG_NOTIF_PREFIX):
            key = "reg"
        elif msg.startswith(b"HB:"):
            key = "hb"
        else:
            key = next((k for p, k in _PREFIXES if msg.startswith(p)), "notif")
        self._k31_maybe_fail(key, "genNotif")
        return self._k31_inner.send_notif(remote_agent_name, notif_msg, *a, **k)

    def make_prepped_xfer(self, *a, **k):
        self._k31_maybe_fail("prep", "makeXferReq")
        return self._k31_inner.make_prepped_xfer(*a, **k)

    def transfer(self, *a, **k):
        self._k31_maybe_fail("post", "postXferReq")
        return self._k31_inner.transfer(*a, **k)

    def check_xfer_state(self, *a, **k):
        self._k31_maybe_fail("poll", "getXferStatus")
        return self._k31_inner.check_xfer_state(*a, **k)

    def add_remote_agent(self, *a, **k):
        self._k31_maybe_fail("handshake", "loadRemoteMD")
        return self._k31_inner.add_remote_agent(*a, **k)


def maybe_wrap_nixl(wrapper: Any, rank: int, role: str = FAULT_ROLE) -> Any:
    if not FAULT_FILE:
        return wrapper
    logger.warning(
        "[k31-fault] TEST ONLY: NIXL fault injection armed (%s rank %d, file %s)",
        role,
        rank,
        FAULT_FILE,
    )
    return FaultyNixl(wrapper, _Rates(FAULT_FILE, role, rank))


_store_rates: _Rates | None = None


def store_get_fails(rank: int, role: str = FAULT_ROLE) -> bool:
    """Mooncake: whether this store get should fail (as -800)."""
    global _store_rates
    if not FAULT_FILE:
        return False
    if _store_rates is None:
        _store_rates = _Rates(FAULT_FILE, role, rank)
    return _store_rates.hit("mc_get")
