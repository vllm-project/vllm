# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sidecar scorer for minGRU activation monitors.

The engine pushes per-token features (see `frames.py`); this process runs the
recurrence on the CPU, owns each request's state and serves the scores as JSON
pages and SSE streams:

    python -m vllm.activation_monitors.scorer --name cyber \\
        --probe reflection/Iris-Cyber-Probe-Preview --revision <commit> \\
        --listen ipc:///run/vllm/iris.sock --port 8001 --input-scores

Score positions are sequence positions. Input row `k` is position `k`; output
row `k` is position `prompt_len - 1 + k`, the activation that predicts output
token `k`.
"""

import argparse
import asyncio
import contextlib
import hashlib
import json
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import regex as re
import torch
import zmq
import zmq.asyncio
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from safetensors.torch import load

from vllm.activation_monitors.frames import (
    Finish,
    Frame,
    Gap,
    Rows,
    Start,
    Trim,
    decode,
)
from vllm.activation_monitors.mingru import MinGRURecurrence, MinGRUState
from vllm.config.activation_monitor import (
    ActivationMonitorConfig,
    probe_digest,
    resolve_probe_file,
)
from vllm.logger import init_logger

if TYPE_CHECKING:
    import uvicorn

logger = init_logger(__name__)

MAX_PAGE_ROWS = 4096
_MAX_PADDED_ROWS = 4096
_DTYPES = {"bfloat16": torch.bfloat16, "float32": torch.float32}
_PROMPT_INDEX = re.compile(r"-\d+$")


@dataclass(eq=False)
class _Entry:
    request_id: str
    rid: str
    prompt_len: int
    num_outputs: int
    state: MinGRUState | None
    status: str = "running"
    reason: str | None = None
    # First invalid position, once rows went missing.
    invalid_from: int | None = None
    scores: np.ndarray = field(init=False)
    valid: np.ndarray = field(init=False)
    # Positions below `next_pos` are scored; below `ingest_pos`, received.
    next_pos: int = 0
    ingest_pos: int = 0
    pending: deque[torch.Tensor] = field(default_factory=deque)
    scanning: bool = False  # Rows taken by the scan in flight.
    output_len: int | None = None
    finished_at: float | None = None
    last_activity: float = field(default_factory=time.monotonic)
    cursor_token: str = field(default_factory=lambda: uuid.uuid4().hex)
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def __post_init__(self) -> None:
        self.scores = np.zeros((max(self.prompt_len, 16), self.num_outputs), np.float32)
        self.valid = np.zeros(len(self.scores), bool)

    @property
    def done(self) -> bool:
        return self.finished_at is not None and not self.pending and not self.scanning

    @property
    def nbytes(self) -> int:
        return self.scores.nbytes + self.valid.nbytes

    def append(self, scores: np.ndarray) -> None:
        end = self.next_pos + len(scores)
        if end > len(self.scores):
            capacity = max(end, 2 * len(self.scores))
            grown = np.zeros((capacity, self.num_outputs), np.float32)
            grown_valid = np.zeros(capacity, bool)
            grown[: self.next_pos] = self.scores[: self.next_pos]
            grown_valid[: self.next_pos] = self.valid[: self.next_pos]
            self.scores, self.valid = grown, grown_valid
        self.scores[self.next_pos : end] = scores
        self.valid[self.next_pos : end] = np.isfinite(scores).all(axis=1)
        self.next_pos = end

    def notify(self) -> None:
        self.last_activity = time.monotonic()
        if self.done and self.status == "running":
            self.status = "completed"
        event, self.changed = self.changed, asyncio.Event()
        event.set()

    def mark(self, status: str, reason: str, invalid_from: int | None = None) -> None:
        if self.status in ("partial", "unavailable"):
            return
        self.status, self.reason = status, reason
        if status == "partial":
            self.invalid_from = (
                self.ingest_pos if invalid_from is None else invalid_from
            )


class ScoreStore:
    """Request state and score history, owned by one asyncio loop."""

    def __init__(
        self,
        recurrence: MinGRURecurrence,
        name: str,
        outputs: list[dict[str, str]],
        digest: str,
        input_scores: bool,
        retain_seconds: float = 300,
        max_retained_bytes: int = 1 << 30,
        idle_seconds: float = 3600,
    ) -> None:
        self.recurrence = recurrence
        self.name = name
        self.outputs = outputs
        self.digest = digest
        self.input_scores = input_scores
        self.retain_seconds = retain_seconds
        self.max_retained_bytes = max_retained_bytes
        self.idle_seconds = idle_seconds
        self.instance_id = uuid.uuid4().hex
        self.entries: OrderedDict[str, _Entry] = OrderedDict()
        self.aliases: dict[str, set[str]] = {}
        # Scans are small; intra-op threads (per thread under OpenMP) would
        # spin more than they save.
        self.executor = ThreadPoolExecutor(
            1, "monitor-scan", initializer=torch.set_num_threads, initargs=(1,)
        )
        self.dirty: dict[str, _Entry] = {}
        self.scanning = False
        self.num_streams = 0

    def ingest(self, frame: Frame, payload: bytes) -> None:
        if isinstance(frame, Start):
            self._start(frame)
            return
        entry = self.entries.get(frame.request_id)
        if entry is None:
            if isinstance(frame, (Finish, Trim)):
                return
            # The scorer restarted mid-request or missed its start.
            entry = self._add(frame.request_id, frame.request_id, 0)
            entry.mark("unavailable", "missing_start")
        if isinstance(frame, Rows):
            self._rows(entry, frame, payload)
        elif isinstance(frame, Gap):
            entry.mark("partial", "rows_dropped")
        elif isinstance(frame, Trim):
            # The frontend stopped the request before the engine's last tokens.
            if entry.output_len is not None:
                entry.output_len = min(entry.output_len, frame.output_len)
        else:
            entry.output_len = frame.output_len
            entry.finished_at = time.monotonic()
            # Every prompt position, and the position before each output
            # token, must have arrived; the engine's own count can fall short.
            required = entry.prompt_len + max(frame.output_len - 1, 0)
            if max(frame.num_positions, required) > entry.ingest_pos:
                entry.mark("partial", "rows_missing")
        entry.notify()

    def _start(self, frame: Start) -> None:
        if frame.request_id in self.entries:
            return
        entry = self._add(frame.request_id, frame.rid, frame.prompt_len)
        if frame.probe_digest != self.digest:
            logger.warning_once(
                "Engine probe %s does not match this scorer's probe %s",
                frame.probe_digest,
                self.digest,
            )
            entry.mark("unavailable", "probe_mismatch")
        entry.notify()

    def _add(self, request_id: str, rid: str, prompt_len: int) -> _Entry:
        entry = _Entry(
            request_id,
            rid,
            prompt_len,
            self.recurrence.num_outputs,
            self.recurrence.initial_state(),
        )
        self.entries[request_id] = entry
        # Completions append the prompt index to the response ID.
        for alias in {rid, _PROMPT_INDEX.sub("", rid)}:
            self.aliases.setdefault(alias, set()).add(request_id)
        return entry

    def _rows(self, entry: _Entry, frame: Rows, payload: bytes) -> None:
        if entry.status != "running":
            return
        dtype = _DTYPES.get(frame.dtype)
        if frame.width != self.recurrence.feature_size or dtype is None:
            entry.mark("unavailable", "probe_mismatch")
            entry.state = None
            entry.pending.clear()
            return
        if (
            frame.n <= 0
            or frame.token_start < 0
            or len(payload) != frame.n * frame.width * dtype.itemsize
        ):
            logger.warning_once(
                "Activation monitor rows frame does not match its payload"
            )
            entry.mark("partial", "malformed_frame")
            return
        start, end = frame.token_start, frame.token_start + frame.n
        if start > entry.ingest_pos:
            entry.mark("partial", "rows_missing")
            return
        if end <= entry.ingest_pos:
            return  # First write wins: recomputed rows never replace sent ones.
        features = torch.frombuffer(bytearray(payload), dtype=dtype)
        features = features.view(frame.n, frame.width)[entry.ingest_pos - start :]
        entry.pending.append(features)
        entry.ingest_pos = end
        self.dirty[entry.request_id] = entry
        if not self.scanning:
            self.scanning = True
            asyncio.get_running_loop().create_task(self._drain())

    async def _drain(self) -> None:
        """Scan every request with pending rows in one executor job, until no
        rows are pending. Rows arriving during a scan join the next batch."""
        loop = asyncio.get_running_loop()
        try:
            while self.dirty:
                batch, states, chunks = [], [], []
                for entry in self.dirty.values():
                    if entry.state is not None:
                        batch.append(entry)
                        states.append(entry.state)
                        chunks.append(torch.cat(tuple(entry.pending)))
                        entry.pending.clear()
                        entry.scanning = True
                self.dirty.clear()
                try:
                    scores = await loop.run_in_executor(
                        self.executor, self._scan, chunks, states
                    )
                finally:
                    for entry in batch:
                        entry.scanning = False
                for entry, result in zip(batch, scores):
                    if result is None:
                        # Its rows are gone, so later positions cannot be scored.
                        entry.mark("partial", "scan_failed", entry.next_pos)
                        entry.state = None
                        entry.pending.clear()
                    else:
                        chunk_scores, entry.state = result
                        entry.append(chunk_scores.numpy())
                    entry.notify()
        finally:
            self.scanning = False

    def _scan(
        self, chunks: list[torch.Tensor], states: list[MinGRUState]
    ) -> list[tuple[torch.Tensor, MinGRUState] | None]:
        """Return each chunk's scores and advanced state, or None for a chunk
        whose scan failed. Scans hold at most `_MAX_PADDED_ROWS` rows: short
        chunks are batched with padding, and a longer chunk is scanned alone,
        in pieces."""
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
        results: list[tuple[torch.Tensor, MinGRUState] | None] = [None] * len(chunks)
        group: list[int] = []
        for i in [*order, None]:
            if group and (
                i is None or len(chunks[i]) * (len(group) + 1) > _MAX_PADDED_ROWS
            ):
                scanned = self._scan_group(
                    [chunks[j] for j in group], [states[j] for j in group]
                )
                for j, result in zip(group, scanned):
                    results[j] = result
                group = []
            if i is None:
                break
            if len(chunks[i]) <= _MAX_PADDED_ROWS:
                group.append(i)
            else:
                results[i] = self._scan_pieces(chunks[i], states[i])
        return results

    def _scan_pieces(
        self, chunk: torch.Tensor, state: MinGRUState
    ) -> tuple[torch.Tensor, MinGRUState] | None:
        pieces = []
        for piece in chunk.split(_MAX_PADDED_ROWS):
            (result,) = self._scan_group([piece], [state])
            if result is None:
                return None
            piece_scores, state = result
            pieces.append(piece_scores)
        return torch.cat(pieces), state

    def _scan_group(
        self, chunks: list[torch.Tensor], states: list[MinGRUState]
    ) -> list[tuple[torch.Tensor, MinGRUState] | None]:
        """Scan copies of the states, so a failed scan advances none of them.
        When a batch fails, rescan its chunks one at a time: only the chunks
        that fail on their own lose their rows."""
        copies = [replace(state) for state in states]
        try:
            scores = self.recurrence.scan_batch(chunks, copies)
        except Exception:
            if len(chunks) > 1:
                return [
                    result
                    for chunk, state in zip(chunks, states)
                    for result in self._scan_group([chunk], [state])
                ]
            logger.exception("Activation monitor scan failed for one request")
            return [None]
        return list(zip(scores, copies))

    def resolve(self, rid: str) -> _Entry:
        entry = self.entries.get(rid)
        if entry is not None:
            return entry
        matches = self.aliases.get(rid, set())
        if not matches:
            raise HTTPException(404, f"No scores for request {rid!r}")
        if len(matches) > 1:
            raise HTTPException(
                409, f"Request {rid!r} has {len(matches)} sequences; use one ID each"
            )
        return self.entries[next(iter(matches))]

    def page(
        self, rid: str, entry: _Entry, scope: str, since: str | None, limit: int
    ) -> dict[str, Any]:
        if scope not in ("input", "output"):
            raise HTTPException(400, "scope must be input or output")
        if scope == "input" and not self.input_scores:
            raise HTTPException(400, "Input scoring is disabled on this scorer")
        if not 1 <= limit <= MAX_PAGE_ROWS:
            raise HTTPException(400, f"limit must be between 1 and {MAX_PAGE_ROWS}")
        prefix = (
            f"{entry.cursor_token}:input:"
            if scope == "input"
            else (f"{entry.cursor_token}:")
        )
        offset = self._offset(since, prefix, scope)
        if scope == "input":
            base, available = 0, min(entry.next_pos, entry.prompt_len)
            complete = entry.next_pos >= entry.prompt_len or entry.done
        else:
            base = entry.prompt_len - 1
            available = max(entry.next_pos - base, 0)
            if entry.output_len is not None:
                available = min(available, entry.output_len)
            complete = entry.done
        end = max(min(offset + limit, available), offset)
        positions = slice(base + offset, base + end)
        valid = entry.valid[positions].copy()
        invalid_from = None
        if entry.invalid_from is not None:
            invalid_from = max(entry.invalid_from - base, 0)
            valid[max(invalid_from - offset, 0) :] = False
        scores = [
            row.tolist() if ok else None
            for row, ok in zip(entry.scores[positions], valid)
        ]
        page: dict[str, Any] = {
            "rid": rid,
            "scorer_instance_id": self.instance_id,
        }
        if scope == "input":
            page |= {
                "scope": "input",
                "alignment": "activation_position",
                "input_length": entry.prompt_len,
            }
        page |= {"offset": offset, "cursor": f"{prefix}{end}"}
        if scope == "output":
            page["output_length"] = entry.output_len
        page |= {
            "monitors": {
                self.name: {
                    "outputs": self.outputs,
                    "scores": scores,
                    "valid": valid.tolist(),
                }
            },
            "status": entry.status,
            "reason": entry.reason,
            "invalid_from": invalid_from,
            "complete": complete,
            "has_more": end < available,
        }
        return page

    @staticmethod
    def _offset(since: str | None, prefix: str, scope: str) -> int:
        if since is None or since == "0":
            return 0
        if since.startswith(prefix) and since[len(prefix) :].isdigit():
            return int(since[len(prefix) :])
        if ":" in since:
            raise HTTPException(409, "Cursor belongs to another request or scope")
        if scope == "input" and since.isdigit():
            return int(since)
        raise HTTPException(400, f"Invalid since value {since!r}")

    def evict(self, now: float) -> None:
        total = sum(entry.nbytes for entry in self.entries.values())
        for entry in list(self.entries.values()):
            expired = (
                entry.finished_at is not None
                and now - entry.finished_at > self.retain_seconds
            )
            idle = now - entry.last_activity > self.idle_seconds
            over = total > self.max_retained_bytes and entry.finished_at is not None
            if expired or idle or over:
                total -= entry.nbytes
                self._remove(entry)

    def _remove(self, entry: _Entry) -> None:
        del self.entries[entry.request_id]
        for alias in {entry.rid, _PROMPT_INDEX.sub("", entry.rid)}:
            matches = self.aliases.get(alias)
            if matches is not None:
                matches.discard(entry.request_id)
                if not matches:
                    del self.aliases[alias]


def build_app(store: ScoreStore, max_streams: int = 1024) -> FastAPI:
    app = FastAPI()

    async def read(
        rid: str, scope: str, since: str | None, limit: int, stream: bool
    ) -> JSONResponse | StreamingResponse:
        entry = store.resolve(rid)
        # Take the event with the page: a change between them would otherwise
        # wait for the next one, or the stream's timeout.
        changed = entry.changed
        first = store.page(rid, entry, scope, since, limit)
        if not stream:
            return JSONResponse(first)
        if store.num_streams >= max_streams:
            raise HTTPException(503, "Too many score streams")
        return StreamingResponse(
            _events(store, rid, entry, scope, first, changed, limit),
            media_type="text/event-stream",
        )

    @app.get("/v1/monitor_scores/{rid:path}/stream")
    async def stream_scores(
        rid: str,
        scope: str = "output",
        since: str | None = None,
        limit: int = Query(MAX_PAGE_ROWS),
    ):
        return await read(rid, scope, since, limit, stream=True)

    @app.get("/v1/monitor_scores/{rid:path}")
    async def get_scores(
        rid: str,
        scope: str = "output",
        since: str | None = None,
        limit: int = Query(MAX_PAGE_ROWS),
    ):
        return await read(rid, scope, since, limit, stream=False)

    @app.get("/v1/monitor_scores")
    async def query_scores(
        rid: str,
        scope: str = "output",
        since: str | None = None,
        limit: int = Query(MAX_PAGE_ROWS),
        stream: bool = False,
    ):
        return await read(rid, scope, since, limit, stream)

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "scorer_instance_id": store.instance_id,
            "active_requests": sum(
                e.finished_at is None for e in store.entries.values()
            ),
        }

    return app


async def _events(
    store: ScoreStore,
    rid: str,
    entry: _Entry,
    scope: str,
    page: dict[str, Any],
    changed: asyncio.Event,
    limit: int,
):
    """Stream pages from `page` on. `changed` is the entry's event when
    `page` was taken."""
    store.num_streams += 1
    try:
        while True:
            yield f"event: scores\ndata: {json.dumps(page)}\n\n"
            if page["complete"] and not page["has_more"]:
                yield "data: [DONE]\n\n"
                return
            if not page["has_more"]:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(changed.wait(), timeout=15)
            changed = entry.changed
            page = store.page(rid, entry, scope, page["cursor"], limit)
    finally:
        store.num_streams -= 1


def load_scorer_probe(
    model: str, revision: str | None, listen: str
) -> tuple[MinGRURecurrence, list[dict[str, str]], str]:
    """Load the recurrence half of a minGRU probe on the CPU."""
    config = ActivationMonitorConfig(model=model, revision=revision, sidecar=listen)
    spec = config.spec
    weights = resolve_probe_file(config, spec.weights).read_bytes()
    weights_sha256 = hashlib.sha256(weights).hexdigest()
    if (
        spec.weights_sha256 is not None
        and weights_sha256 != spec.weights_sha256.lower()
    ):
        raise ValueError(
            f"Probe weights have SHA-256 {weights_sha256}, but its config.json "
            f"declares {spec.weights_sha256}"
        )
    recurrence = MinGRURecurrence(
        load(weights),
        _DTYPES[spec.compute_dtype],
        spec.rms_epsilon,
        spec.pool_window,
    )
    return recurrence, config.outputs, probe_digest(spec, weights)


async def _ingest(store: ScoreStore, address: str) -> None:
    context = zmq.asyncio.Context()
    socket = context.socket(zmq.PULL)
    try:
        socket.bind(address)
        while True:
            parts = await socket.recv_multipart()
            try:
                header, payload = parts
                frame = decode(header)
            except (ValueError, msgspec.MsgspecError):
                # Any peer can connect; one bad frame must not stop the
                # scores of every other request.
                logger.warning_once("Dropping an undecodable activation monitor frame")
                continue
            store.ingest(frame, payload)
    finally:
        socket.close(linger=0)
        context.term()


async def _evict(store: ScoreStore) -> None:
    while True:
        await asyncio.sleep(1)
        store.evict(time.monotonic())


async def _serve(server: "uvicorn.Server", store: ScoreStore, address: str) -> None:
    """Serve until the HTTP server stops. If ingest or eviction stops first,
    stop serving and raise: scores would otherwise stop arriving behind a
    healthy `/health`."""
    background = [
        asyncio.create_task(_ingest(store, address)),
        asyncio.create_task(_evict(store)),
    ]
    serving = asyncio.create_task(server.serve())
    try:
        done, _ = await asyncio.wait(
            [serving, *background], return_when=asyncio.FIRST_COMPLETED
        )
        for task in done:
            if task is not serving:
                task.result()
                raise RuntimeError("An activation monitor scorer task stopped")
    finally:
        server.should_exit = True
        for task in background:
            task.cancel()
        await asyncio.gather(serving, *background, return_exceptions=True)


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--name", required=True, help="Monitor name in pages.")
    parser.add_argument("--probe", required=True, help="Probe directory or Hub ID.")
    parser.add_argument("--revision", default=None)
    parser.add_argument(
        "--listen", required=True, help="ZeroMQ address to receive features on."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--retain-seconds", type=float, default=300)
    parser.add_argument("--max-retained-bytes", type=int, default=1 << 30)
    parser.add_argument("--max-streams", type=int, default=1024)
    parser.add_argument(
        "--input-scores", action="store_true", help="Serve scope=input pages."
    )
    args = parser.parse_args(argv)

    recurrence, outputs, digest = load_scorer_probe(
        args.probe, args.revision, args.listen
    )
    store = ScoreStore(
        recurrence,
        args.name,
        outputs,
        digest,
        args.input_scores,
        retain_seconds=args.retain_seconds,
        max_retained_bytes=args.max_retained_bytes,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            build_app(store, args.max_streams),
            host=args.host,
            port=args.port,
            log_level="warning",
        )
    )

    logger.info(
        "Scoring %s (%s) from %s on port %d, instance %s",
        args.name,
        args.probe,
        args.listen,
        args.port,
        store.instance_id,
    )
    asyncio.run(_serve(server, store, args.listen))


if __name__ == "__main__":
    main()
