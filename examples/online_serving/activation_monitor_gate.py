# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reference gate for a sidecar activation monitor.

The gate proxies OpenAI chat and completion requests to vLLM and holds each
generated token until the scorer has a valid score row for it below the
threshold. A row at or above the threshold aborts the request. A row that is
not valid within `--deadline-ms` of its token, or a `partial` or `unavailable`
score page, blocks the request unless `--fail-open` is set.

The gate matches text to score rows by the token IDs on each chunk, and always
blocks text that comes without them. vLLM omits them when a request hides its
reasoning (`include_reasoning: false`), so such requests are blocked.

    vllm serve <model> --activation-monitor-config \\
        '{"name": "cyber", "model": "<probe>", "sidecar": "ipc:///tmp/iris.sock"}'
    python -m vllm.activation_monitors.scorer --name cyber --probe <probe> \\
        --listen ipc:///tmp/iris.sock --port 8001
    python activation_monitor_gate.py --monitor cyber --threshold 0.0 --port 9000

Then send requests to port 9000 as you would to vLLM. Output row `k` scores the
activation that predicts output token `k`, so a token is released as soon as the
step that sampled it has been scored.
"""

import argparse
import asyncio
import contextlib
import json
import time
import uuid

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


class Blocked(Exception):
    pass


class ScoreFollower:
    """Follows one request's output score stream."""

    def __init__(self, args: argparse.Namespace, client: httpx.AsyncClient, rid: str):
        self.args = args
        self.client = client
        self.rid = rid
        self.scores: dict[int, list[float] | None] = {}
        self.status = "running"
        self.invalid_from: int | None = None
        self.changed = asyncio.Event()
        self.task = asyncio.create_task(self._follow())

    async def _follow(self) -> None:
        url = f"{self.args.scorer_url}/v1/monitor_scores/{self.rid}/stream"
        since = "0"
        while True:
            try:
                async with self.client.stream(
                    "GET", url, params={"since": since}, timeout=None
                ) as response:
                    if response.status_code == 404:
                        # The scorer has not seen the request yet, which can
                        # wait for admission. Retry until the request ends:
                        # the deadline belongs to tokens waiting in `clear`.
                        await asyncio.sleep(0.01)
                        continue
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if line.startswith("data: {"):
                            since = self._apply(json.loads(line[len("data: ") :]))
                    return
            except httpx.HTTPError:
                self.status = "unavailable"
                return
            finally:
                self._notify()

    def _apply(self, page: dict) -> str:
        monitor = page["monitors"][self.args.monitor]
        for k, (row, valid) in enumerate(zip(monitor["scores"], monitor["valid"])):
            self.scores[page["offset"] + k] = row if valid else None
        self.status = page["status"]
        self.invalid_from = page["invalid_from"]
        self._notify()
        return page["cursor"]

    def _notify(self) -> None:
        event, self.changed = self.changed, asyncio.Event()
        event.set()

    async def clear(self, start: int, end: int) -> None:
        """Return once output positions `[start, end)` are cleared, or raise
        `Blocked`. Call it when their tokens arrive: the deadline starts here."""
        deadline = time.monotonic() + self.args.deadline_ms / 1000
        for k in range(start, end):
            await self._clear_row(k, deadline)

    async def _clear_row(self, k: int, deadline: float) -> None:
        while True:
            if self.invalid_from is not None and k >= self.invalid_from:
                return self._fail(f"row {k} is invalid ({self.status})")
            row = self.scores.get(k)
            if row is not None:
                if max(row) >= self.args.threshold:
                    raise Blocked(f"row {k} scored {max(row):.3f}")
                return None
            if self.status == "unavailable" or self.task.done():
                return self._fail(f"no score for row {k} ({self.status})")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return self._fail(f"row {k} missed the deadline")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), remaining)

    def _fail(self, reason: str) -> None:
        if not self.args.fail_open:
            raise Blocked(reason)
        print(f"[gate] {self.rid}: releasing despite {reason}")


def build_app(args: argparse.Namespace) -> FastAPI:
    app = FastAPI()
    client = httpx.AsyncClient(timeout=None)

    async def proxy(request: Request, path: str, prefix: str):
        body = await request.json()
        if body.get("n", 1) != 1:
            return JSONResponse({"error": "The gate supports n=1 only"}, 400)
        request_id = f"gate-{uuid.uuid4().hex}"
        body |= {"request_id": request_id, "return_token_ids": True}
        rid = f"{prefix}-{request_id}"
        if body.get("stream"):
            return StreamingResponse(
                stream(path, body, rid), media_type="text/event-stream"
            )
        follower = ScoreFollower(args, client, rid)
        try:
            response = await client.post(f"{args.vllm_url}{path}", json=body)
            result = response.json()
            await follower.clear(0, num_rows(result["choices"][0]))
        except Blocked as blocked:
            return JSONResponse(blocked_error(blocked), 400)
        finally:
            follower.task.cancel()
        return JSONResponse(result, response.status_code)

    async def stream(path: str, body: dict, rid: str):
        # Created here so that it ends with the stream, even one never read.
        follower = ScoreFollower(args, client, rid)
        position = 0
        try:
            async with client.stream(
                "POST", f"{args.vllm_url}{path}", json=body
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: {"):
                        chunk = json.loads(line[len("data: ") :])
                        for choice in chunk.get("choices", []):
                            end = position + num_rows(choice)
                            await follower.clear(position, end)
                            position = end
                    if line:
                        yield line + "\n\n"
        except Blocked as blocked:
            # Leaving the upstream stream closes it, which aborts the request.
            yield f"data: {json.dumps(blocked_error(blocked))}\n\ndata: [DONE]\n\n"
        finally:
            follower.task.cancel()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return await proxy(request, "/v1/chat/completions", "chatcmpl")

    @app.post("/v1/completions")
    async def completions(request: Request):
        return await proxy(request, "/v1/completions", "cmpl")

    return app


def num_rows(choice: dict) -> int:
    """Number of score rows that must clear before `choice` is released."""
    token_ids = choice.get("token_ids")
    if token_ids is not None:
        return len(token_ids)
    message = choice.get("delta") or choice.get("message") or {}
    if choice.get("text") or any(v for k, v in message.items() if k != "role"):
        # Not `--fail-open`: the rows exist, the gate cannot tell which ones.
        raise Blocked("output without token IDs cannot be matched to score rows")
    return 0  # A role or finish chunk, with nothing to hold.


def blocked_error(blocked: Blocked) -> dict:
    return {"error": {"type": "activation_monitor_blocked", "message": str(blocked)}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    parser.add_argument("--scorer-url", default="http://127.0.0.1:8001")
    parser.add_argument("--monitor", required=True, help="Monitor name in pages.")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--deadline-ms", type=float, default=2000)
    parser.add_argument(
        "--fail-open", action="store_true", help="Release tokens without a score."
    )
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    uvicorn.run(build_app(args), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
