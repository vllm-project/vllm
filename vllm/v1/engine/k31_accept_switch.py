# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K31_ACCEPT_SWITCH=<file> (default off): flip spec-decode verification between
forced (synthetic) acceptance and real verification without a restart.

A measurement convenience (InferenceX AgentX: run the forced-acceptance benchmark
and the real-verification accuracy evals on one server). It never feeds an
optimization and stays off in submitted recipes.

Driven through the engine core, not an HTTP route (a Rust frontend never mounts
Python admin routes): every engine core (one per DP rank) watches the file.

File protocol: the first line is `<word> [id=<token>]`. Words:
  synthetic:<AL>   forced acceptance at mean acceptance length AL (resolved with the
                   config's min-variance schedule, as synthetic_acceptance_length)
  synthetic        forced acceptance at the boot rates (server booted synthetic)
  real:block       real block verification
  real:standard    real standard (Leviathan) verification
  real             real verification with the boot method (server booted real)
  stat             write the status file now (no flip)
Content present when the server boots is ignored (a fresh server keeps its boot
mode); a command applies when the file's text changes (write a fresh id each time;
wait for the ack before writing the next command, or the earlier one is lost).

Apply (engine-core main thread, between steps): a flip waits until this engine has
no unfinished requests, then (1) flushes the device prefix cache (required; it
retries until every block is free) and the KV connector's cache (best effort,
recorded), (2) calls every worker's `k31_set_accept_mode` (the rejection sampler
swaps its verifier inputs; K31_DRS composites, the only captured graphs that hold
the sampler, are dropped and recaptured). The sampler runs eagerly on every other
path, so the next verify launch uses the new mode; the first launch after a flip
may JIT the other Triton variant once.

Status: `<file>.status.dp<rank>.<host>.json`, rewritten atomically on every flip, on
`stat`, and every 5 s when the counters moved. It carries the applied mode and id,
the pending command, every flip (with the counters at the flip and both flush
results) and the scheduler's cumulative spec-decode counters: verify steps
(drafts), draft tokens, accepted tokens, and the histogram of accepted tokens per
verify step. AL over a window = 1 + d(accepted) / d(drafts). Bracket every flip
with probe AL readings (tools: campaigns/k31-gb300-ht/tools/al_switch/alsw.py).
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "K31_ACCEPT_SWITCH"
POLL_S = 0.5
STATUS_EVERY_S = 5.0
MAX_FLIPS_KEPT = 32


def parse_command(text: str) -> dict[str, Any] | None:
    """`<word> [id=<token>] ...` -> {kind, al, real_method, id, word}; None if empty.

    Raises ValueError on an unknown word or a bad AL."""
    toks = text.strip().split()
    if not toks:
        return None
    word = toks[0]
    cid = None
    for t in toks[1:]:
        if t.startswith("id="):
            cid = t[3:]
    cmd: dict[str, Any] = {"word": word, "id": cid, "al": None, "real_method": None}
    if word == "stat":
        cmd["kind"] = "stat"
    elif word == "synthetic":
        cmd["kind"] = "synthetic"
    elif word.startswith("synthetic:"):
        cmd["kind"] = "synthetic"
        try:
            cmd["al"] = float(word.split(":", 1)[1])
        except ValueError:
            raise ValueError(f"bad AL in {word!r}") from None
    elif word == "real":
        cmd["kind"] = "real"
    elif word in ("real:block", "real:standard"):
        cmd["kind"] = "real"
        cmd["real_method"] = word.split(":", 1)[1]
    else:
        raise ValueError(f"unknown word {word!r}")
    return cmd


def acceptance_length_to_rates(length: float, n: int) -> list[float]:
    """Mean acceptance length -> unconditional per-position rates, through the
    config's own resolver (same schedule and range check as
    synthetic_acceptance_length at boot)."""
    from vllm.config.speculative import SpeculativeConfig

    return SpeculativeConfig._resolve_synthetic_acceptance_rates(n, None, length)


def new_counts(num_spec_tokens: int) -> list[int]:
    return [0] * (3 + num_spec_tokens + 1)


def counts_dict(c: list[int]) -> dict[str, Any]:
    drafts, toks, acc = c[0], c[1], c[2]
    return {
        "drafts": drafts,
        "draft_tokens": toks,
        "accepted": acc,
        "hist": list(c[3:]),
        "al": (1.0 + acc / drafts) if drafts else None,
    }


class AcceptSwitch:
    @classmethod
    def create(cls, core) -> AcceptSwitch | None:
        path = os.environ.get(ENV)
        if not path:
            return None
        spec = core.vllm_config.speculative_config
        if spec is None:
            logger.warning("%s set but no speculative decoding: off", ENV)
            return None
        if spec.rejection_sample_method not in ("standard", "synthetic", "block"):
            logger.warning(
                "%s refused: boot verifier %r (only standard/synthetic/block)",
                ENV,
                spec.rejection_sample_method,
            )
            return None
        return cls(core, path)

    def __init__(self, core, path: str) -> None:
        self.core = core
        self.path = path
        spec = core.vllm_config.speculative_config
        self.k = int(spec.num_speculative_tokens)
        self.boot_method = spec.rejection_sample_method
        self.boot_rates = (
            list(spec.synthetic_acceptance_rates)
            if spec.synthetic_acceptance_rates is not None
            else None
        )
        self.rank = int(getattr(core, "engine_index", 0))
        # One file per engine core: DP rank + host (multi-node DP launches may
        # reuse local indices across nodes).
        self.status_path = f"{path}.status.dp{self.rank}.{socket.gethostname()}.json"
        self.mode = "synthetic" if self.boot_method == "synthetic" else "real"
        self.real_method = (
            self.boot_method if self.boot_method in ("standard", "block") else None
        )
        self.rates = self.boot_rates if self.mode == "synthetic" else None
        self.applied_id: str | None = None
        self.applied_unix: float | None = None
        self.flips: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._pending: dict[str, Any] | None = None
        self._pending_since: float | None = None
        self._wait_reason: str | None = None
        self._stat_req = False
        self._stat_id: str | None = None
        self._wlock = threading.Lock()
        self._last_status = 0.0
        self._last_counts: list[int] | None = None
        sched = core.scheduler
        n_hist = int(getattr(sched, "num_spec_tokens", self.k) or self.k)
        self.counts = new_counts(max(n_hist, self.k))
        sched.k31_spec_counts = self.counts
        # Content already present is a previous server's: ignore it.
        self._mtime, self._text = self._peek()
        self._write_status()
        self._thread = threading.Thread(
            target=self._watch, name=f"k31_accept_switch_{self.rank}", daemon=True
        )
        self._thread.start()
        logger.info(
            "%s=%s on (dp rank %d, boot %s, k %d, status %s)",
            ENV,
            path,
            self.rank,
            self.boot_method,
            self.k,
            self.status_path,
        )

    # -- watcher thread ---------------------------------------------------------
    def _watch(self) -> None:
        from vllm.v1.engine import EngineCoreRequestType

        while True:
            time.sleep(POLL_S)
            try:
                self._watch_once(EngineCoreRequestType.WAKEUP)
            except Exception as e:  # never kill the engine from the watcher
                logger.warning("%s watcher: %r", ENV, e)

    def _peek(self) -> tuple[int | None, str | None]:
        try:
            mtime = os.stat(self.path).st_mtime_ns
            with open(self.path) as f:
                return mtime, f.readline()
        except OSError:
            return None, None

    def _watch_once(self, wakeup) -> None:
        try:
            st = os.stat(self.path)
            mtime = st.st_mtime_ns
            # Lustre mtimes have 1 s resolution: re-read a recently written file
            # and compare its text (each command carries a fresh id). 30 s covers
            # writer/reader clock offsets between nodes.
            fresh = abs(time.time() - st.st_mtime) < 30.0
        except OSError:
            mtime, fresh = None, False
        if mtime is not None and (mtime != self._mtime or fresh):
            _, text = self._peek()
            self._mtime = mtime
            if text is None or text == self._text:
                text = None
            else:
                self._text = text
            cmd = None
            if text is not None:
                try:
                    cmd = parse_command(text)
                except ValueError as e:
                    self._error(f"bad command {text.strip()!r}: {e!r}")
            if cmd is not None:
                if cmd["kind"] == "stat":
                    with self._lock:
                        self._stat_req = True
                        self._stat_id = cmd["id"]
                else:
                    with self._lock:
                        self._pending = cmd
                        self._pending_since = time.time()
                        self._wait_reason = None
                    logger.info("%s: pending %s", ENV, cmd)
        with self._lock:
            stat_req, pending = self._stat_req, self._pending is not None
            self._stat_req = False
        if pending:
            # Unblock an idle engine core (blocked on its input queue); the main
            # thread applies in EngineCoreProc._process_input_queue -> poll().
            self.core.input_queue.put_nowait((wakeup, None))
        now = time.time()
        if (
            stat_req
            or (
                now - self._last_status >= STATUS_EVERY_S
                and self.counts != self._last_counts
            )
        ):
            self._write_status(stat_id=self._stat_id if stat_req else None)

    # -- main thread -------------------------------------------------------------
    def poll(self) -> None:
        """Engine-core main thread, between steps. Applies a pending flip once this
        engine is idle."""
        with self._lock:
            cmd = self._pending
        if cmd is None:
            return
        core = self.core
        if core.scheduler.has_unfinished_requests() or getattr(
            core, "batch_queue", None
        ):
            self._set_wait("unfinished requests")
            return
        try:
            rates, real_method = self._resolve(cmd)
        except ValueError as e:
            self._error(f"refused {cmd['word']} id={cmd['id']}: {e}")
            with self._lock:
                if self._pending is cmd:
                    self._pending = None
            self._write_status()
            return
        before = list(self.counts)
        t0 = time.time()
        # (1) Flush: the device prefix cache must succeed (blocks still held by
        # remote KV transfer -> retry on the next tick).
        flush_device = core.scheduler.reset_prefix_cache(False, False)
        if not flush_device:
            self._set_wait("prefix-cache flush refused (blocks in use)")
            return
        try:
            flush_connector: Any = core.scheduler.reset_connector_cache()
        except Exception as e:
            flush_connector = repr(e)
        # (2) Flip every worker (same order as steps on each worker's queue).
        try:
            results = core.collective_rpc(
                "k31_set_accept_mode", args=(cmd["kind"], rates, real_method)
            )
        except Exception as e:
            results = [{"ok": False, "error": repr(e)}]
        ok = [r for r in results if isinstance(r, dict) and r.get("ok")]
        bad = [
            r
            for r in results
            if not (isinstance(r, dict) and (r.get("ok") or r.get("skip")))
        ]
        flip = {
            "id": cmd["id"],
            "word": cmd["word"],
            "from": self._mode_label(),
            "unix": round(t0, 3),
            "apply_s": round(time.time() - t0, 4),
            "pending_s": round(t0 - (self._pending_since or t0), 3),
            "flush_device": flush_device,
            "flush_connector": flush_connector,
            "workers_ok": len(ok),
            "workers": results,
            "counts_at_flip": counts_dict(before),
        }
        if bad or not ok:
            flip["error"] = "worker flip failed" if bad else "no worker flipped"
            self._error(f"{cmd['word']} id={cmd['id']}: {flip['error']} {results}")
        else:
            self.mode = cmd["kind"]
            self.rates = rates if cmd["kind"] == "synthetic" else None
            if cmd["kind"] == "real":
                self.real_method = real_method
            self.applied_id = cmd["id"]
            self.applied_unix = time.time()
        flip["to"] = self._mode_label()
        self.flips.append(flip)
        del self.flips[:-MAX_FLIPS_KEPT]
        with self._lock:
            if self._pending is cmd:
                self._pending = None
                self._wait_reason = None
        logger.info("%s: applied %s", ENV, {k: v for k, v in flip.items() if k != "workers"})
        self._write_status()

    def _resolve(self, cmd) -> tuple[list[float] | None, str | None]:
        if cmd["kind"] == "synthetic":
            if cmd["al"] is not None:
                return acceptance_length_to_rates(cmd["al"], self.k), None
            if self.boot_rates is None:
                raise ValueError("no boot rates: give synthetic:<AL>")
            return list(self.boot_rates), None
        method = cmd["real_method"] or (
            self.boot_method if self.boot_method in ("standard", "block") else None
        )
        if method is None:
            raise ValueError("booted synthetic: give real:block or real:standard")
        return None, method

    def _mode_label(self) -> str:
        if self.mode == "synthetic":
            return "synthetic"
        return f"real:{self.real_method}"

    def _set_wait(self, why: str) -> None:
        if self._wait_reason != why:
            self._wait_reason = why
            logger.info("%s: flip waits (%s)", ENV, why)
            self._write_status()

    def _error(self, msg: str) -> None:
        logger.warning("%s: %s", ENV, msg)
        self.errors.append(f"{time.time():.3f} {msg}")
        del self.errors[:-MAX_FLIPS_KEPT]

    def status(self) -> dict[str, Any]:
        with self._lock:
            pending = dict(self._pending) if self._pending else None
            wait = self._wait_reason
        snap = list(self.counts)
        return {
            "rank": self.rank,
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "boot_method": self.boot_method,
            "mode": self._mode_label(),
            "unconditional_rates": self.rates,
            "applied_id": self.applied_id,
            "applied_unix": self.applied_unix,
            "pending": pending,
            "waiting": wait,
            "counts": counts_dict(snap),
            "flips": list(self.flips),
            "errors": list(self.errors),
        }

    def _write_status(self, stat_id: str | None = None) -> None:
        with self._wlock:
            st = self.status()
            st["stat_id"] = stat_id
            st["written_unix"] = round(time.time(), 3)
            tmp = f"{self.status_path}.tmp.{os.getpid()}"
            try:
                with open(tmp, "w") as f:
                    json.dump(st, f, default=str)
                os.replace(tmp, self.status_path)
            except OSError as e:
                logger.warning("%s: status write failed: %r", ENV, e)
            self._last_status = time.time()
            self._last_counts = list(self.counts)
