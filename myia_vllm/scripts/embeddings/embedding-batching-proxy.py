"""
Dynamic batching middleware for vLLM embedding service.

Collects individual embedding requests over a short time window, merges inputs
into optimized batches, and distributes results back to each client.

Benchmark results: 223 → 604 emb/s (2.7x) with batches of 50-75 inputs.

Architecture:
    [Clients] → [Middleware :8004] → [vLLM :8005]
                     ↓
             Collect requests for N ms
             Merge inputs into one batch
             Send to vLLM
             Split responses back

Usage:
    python scripts/embedding-batching-proxy.py
    BATCH_WINDOW_MS=30 MAX_BATCH_SIZE=75 python scripts/embedding-batching-proxy.py
"""

import asyncio
import json
import os
import time
import logging
from dataclasses import dataclass, field
from aiohttp import web, ClientSession, ClientTimeout

# --- Configuration from environment ---
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8004"))
TARGET = f"http://localhost:{os.environ.get('TARGET_PORT', '8005')}"
BATCH_WINDOW_MS = int(os.environ.get("BATCH_WINDOW_MS", "30"))
MAX_BATCH_SIZE = int(os.environ.get("MAX_BATCH_SIZE", "75"))
FORWARD_THRESHOLD = int(os.environ.get("FORWARD_THRESHOLD", "50"))
API_KEY = os.environ.get("VLLM_API_KEY", "")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("batch-proxy")


@dataclass
class PendingRequest:
    inputs: list[str]
    future: asyncio.Future
    params: dict
    model: str = ""
    auth: str = ""
    created_at: float = field(default_factory=time.time)


class BatchingProxy:
    def __init__(self):
        self.session: ClientSession | None = None
        self.pending: list[PendingRequest] = []
        self.lock = asyncio.Lock()
        self.stats = {
            "total_requests": 0,
            "batched_requests": 0,
            "batches_sent": 0,
            "inputs_batched": 0,
            "passthrough_requests": 0,
            "errors": 0,
            "start_time": time.time(),
        }

    async def start(self):
        self.session = ClientSession(timeout=ClientTimeout(total=120))
        asyncio.create_task(self._batch_loop())
        log.info(
            f"Listening :{LISTEN_PORT} → {TARGET} | "
            f"window={BATCH_WINDOW_MS}ms max_batch={MAX_BATCH_SIZE} "
            f"forward_threshold={FORWARD_THRESHOLD}"
        )

    async def stop(self):
        if self.session:
            await self.session.close()

    # ----------------------------------------------------------------
    # Main embedding handler — batch or forward
    # ----------------------------------------------------------------
    async def handle_embedding(self, request: web.Request) -> web.Response:
        body = await request.read()
        payload = json.loads(body)

        inp = payload.get("input", "")
        inputs = [inp] if isinstance(inp, str) else list(inp)

        # Already a large batch — forward directly (already optimal)
        if len(inputs) >= FORWARD_THRESHOLD:
            return await self._forward(request.method, request.path, request.headers, body)

        # Extract grouping params
        params = {}
        for k in ("encoding_format", "dimensions", "truncate_prompt_tokens"):
            if k in payload:
                params[k] = payload[k]

        auth = request.headers.get("Authorization", "")
        future = asyncio.get_event_loop().create_future()
        pending = PendingRequest(
            inputs=inputs,
            future=future,
            params=params,
            model=payload.get("model", ""),
            auth=auth,
        )

        async with self.lock:
            self.pending.append(pending)
            self.stats["total_requests"] += 1

        try:
            result = await asyncio.wait_for(future, timeout=60)
            return web.json_response(result)
        except asyncio.TimeoutError:
            async with self.lock:
                if pending in self.pending:
                    self.pending.remove(pending)
            log.warning("Timeout waiting for batch, forwarding directly")
            return await self._forward(request.method, request.path, request.headers, body)
        except Exception as e:
            async with self.lock:
                if pending in self.pending:
                    self.pending.remove(pending)
            log.error(f"Batch error, forwarding directly: {e}")
            return await self._forward(request.method, request.path, request.headers, body)

    # ----------------------------------------------------------------
    # Background batch loop
    # ----------------------------------------------------------------
    async def _batch_loop(self):
        while True:
            await asyncio.sleep(BATCH_WINDOW_MS / 1000)

            async with self.lock:
                if not self.pending:
                    continue
                batch = self.pending[:]
                self.pending.clear()

            # Group by (model, params) — different encoding_formats can't mix
            groups: dict[tuple, list[PendingRequest]] = {}
            for req in batch:
                key = (req.model, tuple(sorted(req.params.items())))
                groups.setdefault(key, []).append(req)

            for (_model, _params_tuple), group in groups.items():
                params = dict(_params_tuple)
                offset = 0
                while offset < len(group):
                    chunk = group[offset : offset + MAX_BATCH_SIZE]
                    offset += MAX_BATCH_SIZE
                    await self._send_batch(chunk, params)

    async def _send_batch(self, requests: list[PendingRequest], params: dict):
        # Merge all inputs, track which inputs belong to which request
        all_inputs: list[str] = []
        slices: list[tuple[int, int]] = []  # (start, count) per request

        for req in requests:
            start = len(all_inputs)
            all_inputs.extend(req.inputs)
            slices.append((start, len(req.inputs)))

        if not all_inputs:
            return

        payload = {"input": all_inputs, "model": requests[0].model}
        payload.update(params)

        headers = {"Content-Type": "application/json"}
        if requests[0].auth:
            headers["Authorization"] = requests[0].auth

        t0 = time.perf_counter()
        try:
            async with self.session.post(
                f"{TARGET}/v1/embeddings",
                json=payload,
                headers=headers,
            ) as resp:
                body = await resp.json()
                elapsed = time.perf_counter() - t0

                if resp.status != 200:
                    log.error(f"vLLM error {resp.status}: {json.dumps(body)[:200]}")
                    self.stats["errors"] += 1
                    for req in requests:
                        if not req.future.done():
                            req.future.set_result(body)
                    return

                all_data = body.get("data", [])
                usage = body.get("usage", {})

                for i, (start, count) in enumerate(slices):
                    req = requests[i]
                    if req.future.done():
                        continue

                    req_data = all_data[start : start + count]
                    # Fix index to be 0-based per sub-request
                    for j, item in enumerate(req_data):
                        item["index"] = j

                    result = {
                        "object": "list",
                        "data": req_data,
                        "model": body.get("model", req.model),
                        "usage": {
                            "prompt_tokens": usage.get("prompt_tokens", 0)
                            * count
                            // len(all_inputs),
                            "total_tokens": usage.get("total_tokens", 0)
                            * count
                            // len(all_inputs),
                        },
                    }
                    req.future.set_result(result)

                self.stats["batches_sent"] += 1
                self.stats["batched_requests"] += len(requests)
                self.stats["inputs_batched"] += len(all_inputs)

                log.info(
                    f"Batch {len(all_inputs)} inputs ({len(requests)} reqs) → "
                    f"{elapsed*1000:.0f}ms ({len(all_inputs)/elapsed:.0f} emb/s)"
                )

        except Exception as e:
            log.error(f"Batch send failed: {e}")
            self.stats["errors"] += 1
            for req in requests:
                if not req.future.done():
                    req.future.set_exception(e)

    # ----------------------------------------------------------------
    # Direct forwarding (passthrough)
    # ----------------------------------------------------------------
    async def _forward(
        self, method: str, path: str, req_headers: dict, body: bytes
    ) -> web.Response:
        headers = {k: v for k, v in req_headers.items() if k.lower() != "host"}
        async with self.session.request(
            method, f"{TARGET}{path}", headers=headers, data=body
        ) as resp:
            resp_body = await resp.read()
            resp_headers = {
                k: v for k, v in resp.headers.items() if k.lower() != "transfer-encoding"
            }
            self.stats["passthrough_requests"] += 1
            return web.Response(
                status=resp.status, headers=resp_headers, body=resp_body
            )

    async def handle_passthrough(self, request: web.Request) -> web.Response:
        body = await request.read()
        return await self._forward(request.method, request.path, request.headers, body)

    # ----------------------------------------------------------------
    # Endpoints
    # ----------------------------------------------------------------
    async def handle_stats(self, request: web.Request) -> web.Response:
        uptime = time.time() - self.stats["start_time"]
        avg_batch = (
            self.stats["inputs_batched"] / self.stats["batches_sent"]
            if self.stats["batches_sent"]
            else 0
        )
        return web.json_response(
            {
                **self.stats,
                "uptime_s": round(uptime, 0),
                "pending_count": len(self.pending),
                "avg_batch_size": round(avg_batch, 1),
                "config": {
                    "batch_window_ms": BATCH_WINDOW_MS,
                    "max_batch_size": MAX_BATCH_SIZE,
                    "forward_threshold": FORWARD_THRESHOLD,
                    "target": TARGET,
                },
            }
        )


# --- App setup ---
proxy = BatchingProxy()

app = web.Application()

async def on_startup(app):
    await proxy.start()

async def on_cleanup(app):
    await proxy.stop()

app.on_startup.append(on_startup)
app.on_cleanup.append(on_cleanup)

# Routes: embedding endpoint gets batching, everything else passes through
app.router.add_post("/v1/embeddings", proxy.handle_embedding)
app.router.add_get("/_proxy_stats", proxy.handle_stats)
app.router.add_route("*", "/{path:.*}", proxy.handle_passthrough)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=LISTEN_PORT, print=None)
