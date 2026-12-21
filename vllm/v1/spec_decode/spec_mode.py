# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime switch of the rejection-sampling mode (synthetic <-> standard).

One server launch serves a synthetic-acceptance throughput run and a real-sampling
accuracy run. Arm it at launch on a server started with
``rejection_sample_method="synthetic"``:

* ``VLLM_SPEC_MODE_SWITCH=1`` arms the switch (start-up also compiles the
  standard- and block-verification sampling kernels, so a switch compiles and
  captures nothing). Real modes: ``standard`` and ``block`` (block verification,
  what the AgentX GSM8K accuracy check uses).
* Primary interface: ``POST /v1/spec_mode`` with
  ``{"mode": "synthetic" | "standard" | "block", "acceptance_length": <float, optional>}``
  on the vLLM API server (``AsyncLLM.set_spec_mode`` -> the ``set_spec_mode``
  engine-core utility on EVERY engine (all DP ranks) -> ``collective_rpc`` to every
  worker of each engine). The utility runs in the engine-core loop between two
  steps, so all TP/DCP ranks switch between the same two steps; the call returns
  after every rank has acked with its line
  ``SPEC-MODE switched to <mode> AL=<x> step=<n> rank=<r>``.
  ``acceptance_length`` (synthetic only) re-targets the synthetic AL in place
  (same rates tensor, values only); omitted = the launch AL.
* Fallback (no HTTP server on the worker): ``VLLM_SPEC_MODE_FILE=<path>`` (also
  arms). Each engine core checks the file's mtime at most once per second at a
  step boundary; content ``<mode> [acceptance_length]``.

Sampling runs outside the CUDA graphs; a switch swaps which pre-built rates
tensor (or None) the verify kernels get. Unarmed: nothing here runs.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_SPEC_MODE_FILE"
ENV_ARM = "VLLM_SPEC_MODE_SWITCH"
MODES = ("synthetic", "standard", "block")
REAL_MODES = ("standard", "block")
POLL_INTERVAL_S = 1.0


def control_file() -> str | None:
    return os.environ.get(ENV) or None


def armed_env() -> bool:
    return os.environ.get(ENV_ARM, "0") not in ("", "0") or control_file() is not None


def enabled(speculative_config: Any) -> bool:
    """Whether this server switches modes at runtime: armed by env and started in
    synthetic mode (the rates tensor must exist)."""
    if not armed_env() or speculative_config is None:
        return False
    method = getattr(speculative_config, "rejection_sample_method", None)
    if method != "synthetic":
        logger.warning(
            "%s/%s set but rejection_sample_method=%s (not synthetic): the "
            "runtime spec-mode switch is off",
            ENV_ARM,
            ENV,
            method,
        )
        return False
    return True


def rates_for(speculative_config: Any, acceptance_length: float | None) -> list[float]:
    """Unconditional per-position rates: the launch rates, or those of a new AL."""
    if acceptance_length is None:
        return list(speculative_config.synthetic_acceptance_rates)
    from vllm.config.speculative import SpeculativeConfig

    n = speculative_config.num_speculative_tokens
    return SpeculativeConfig._resolve_synthetic_acceptance_rates(
        n, None, float(acceptance_length)
    )


def validate(mode: str, acceptance_length: float | None, k: int) -> None:
    if mode not in MODES:
        raise ValueError(f"spec mode must be one of {MODES}, got {mode!r}")
    if acceptance_length is not None:
        if mode != "synthetic":
            raise ValueError("acceptance_length is only valid with mode=synthetic")
        if not 1.0 <= float(acceptance_length) <= k + 1:
            raise ValueError(f"acceptance_length must be in [1, {k + 1}]")


class SpecModeWatcher:
    """Fallback: polls the control file (mtime, <= 1/s) at step boundaries and
    applies a change through ``apply(mode, acceptance_length)``."""

    def __init__(self, path: str, apply: Callable[[str, float | None], Any]):
        self.path = path
        self.apply = apply
        self._next_poll = 0.0
        self._mtime: int | None = None
        self._last: tuple[str, float | None] | None = None
        logger.info("SPEC-MODE file fallback armed: %s", self.path)

    def _read(self) -> tuple[str, float | None] | None:
        try:
            mtime = os.stat(self.path).st_mtime_ns
        except OSError:
            return None
        if mtime == self._mtime:
            return None
        self._mtime = mtime
        try:
            with open(self.path) as f:
                words = f.read().split()
        except OSError:
            return None
        if not words:
            return None
        mode = words[0].strip().lower()
        try:
            al = float(words[1]) if len(words) > 1 else None
        except ValueError:
            al = None
        return mode, al

    def poll(self) -> None:
        now = time.monotonic()
        if now < self._next_poll:
            return
        self._next_poll = now + POLL_INTERVAL_S
        got = self._read()
        if got is None or got == self._last:
            return
        self._last = got
        try:
            self.apply(*got)
        except Exception:
            logger.exception("SPEC-MODE file switch %s failed", got)


def switch_line(mode: str, al: float | None, step: int) -> str:
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "?"))
    try:
        from vllm.distributed import get_world_group

        rank = str(get_world_group().rank)
    except Exception:
        pass
    al_s = "real" if al is None else f"{al:.4f}"
    line = f"SPEC-MODE switched to {mode} AL={al_s} step={step} rank={rank}"
    logger.info(line)
    return line


def warm_standard_mode(
    rejection_sampler: Any, speculative_config: Any, warm: Callable[[], None]
) -> None:
    """Run ``warm`` (the start-up kernel warmups) once more in each real mode so
    every mode is compiled before CUDA graph capture. No-op when unarmed.
    Restores the synthetic mode afterwards."""
    if rejection_sampler is None or not enabled(speculative_config):
        return
    try:
        for mode in REAL_MODES:
            logger.info("SPEC-MODE warming the %s-mode sampling kernels", mode)
            rejection_sampler.set_spec_mode(mode)
            warm()
    finally:
        rejection_sampler.set_spec_mode("synthetic")


ENV_PORT = "VLLM_SPEC_MODE_PORT"


def maybe_start_listener(speculative_config: Any, set_mode: Any, rank: int) -> None:
    """For processes without the vLLM API server (a Dynamo decode worker): with
    ``VLLM_SPEC_MODE_PORT=<base>`` on an armed server, serve
    ``POST /v1/spec_mode`` (same payload/response as the API server's endpoint) on
    ``<base> + <first DP rank this process manages>`` from a daemon thread; the
    coroutine runs on the AsyncLLM's event loop. No-op otherwise."""
    base = os.environ.get(ENV_PORT)
    if not base or not enabled(speculative_config):
        return
    import asyncio
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        logger.warning("SPEC-MODE listener not started: no running event loop")
        return
    port = int(base) + int(rank)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/v1/spec_mode":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                mode = body["mode"]
                al = body.get("acceptance_length")
                fut = asyncio.run_coroutine_threadsafe(set_mode(mode, al), loop)
                acks = fut.result(timeout=600)
            except Exception as e:
                logger.exception("SPEC-MODE switch failed")
                return self._send(400, {"error": repr(e)})
            return self._send(
                200, {"mode": mode, "acceptance_length": al, "acks": acks}
            )

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, name="spec-mode-http", daemon=True).start()
    import socket

    logger.info(
        "SPEC-MODE listener: POST http://%s:%d/v1/spec_mode", socket.gethostname(), port
    )
