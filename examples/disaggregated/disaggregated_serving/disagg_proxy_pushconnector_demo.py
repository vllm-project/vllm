# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Push-mode disaggregated prefilling proxy demo.

Companion to `disagg_proxy_demo.py` (pull mode). The client-facing API is
the same; the difference is in how P and D coordinate the KV transfer:

* Pull mode: proxy forwards P's `kv_transfer_params` (including
  `remote_block_ids`) to D, and D pulls KV from P via NIXL READ.
* Push mode: proxy hands D **only** P's coordinates
  (`remote_engine_id`, `remote_host`, `remote_port`, `tp_size`,
  `pp_size`) and the shared `remote_request_id`. D registers its locally
  allocated blocks with P over a NIXL notification; P then pushes the KV to D via
  NIXL WRITE. Both requests carry the same `transfer_id`, which P uses to
  pair them.

Launch multiple vLLM instances configured with `NixlPushConnector` and
matching `engine_id` / `side_channel_port`, then start this proxy:

  python3 examples/disaggregated/disaggregated_serving/\
disagg_proxy_pushconnector_demo.py \
       --model $model_name \
       --prefill localhost:8100 \
       --decode  localhost:8200 \
       --prefill-engine-id prefill-engine-001 \
       --prefill-kv-host  10.0.0.1 \
       --prefill-side-channel-port 5600 \
       --prefill-tp-size 1 \
       --prefill-pp-size 1 \
       --port 8000
"""

import argparse
import asyncio
import contextlib
import ipaddress
import itertools
import json
import logging
import os
import statistics
import sys
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

import aiohttp
import msgspec
import uvicorn
import zmq.asyncio
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

AIOHTTP_TIMEOUT = aiohttp.ClientTimeout(total=6 * 60 * 60)
logger = logging.getLogger()
logging.basicConfig(level=logging.INFO)


class SchedulingPolicy(ABC):
    @abstractmethod
    def schedule(self, cycler: itertools.cycle):
        raise NotImplementedError("Scheduling Proxy is not set.")


class RoundRobinSchedulingPolicy(SchedulingPolicy):
    def schedule(self, cycler: itertools.cycle) -> str:
        return next(cycler)


class Hint(msgspec.Struct, array_like=True):
    transfer_id: str
    remaining: int | None  # None marks receipt of the decode registration.
    scheduled: int = 0
    batch_tokens: int = 0


@dataclass
class Progress:
    prefill: str
    decode: str
    last: tuple[int, float, bool] | None = None
    timer: asyncio.TimerHandle | None = None


class PrefillStarts:
    """Correlate best-effort scheduler hints with outstanding HTTP requests."""

    def __init__(self, endpoint: str, *, just_in_time: bool = False):
        self.endpoint = endpoint
        self.just_in_time = just_in_time
        self.pending: dict[str, asyncio.Future[int]] = {}
        self.active: dict[str, Progress] = {}
        self.sent: dict[str, tuple[str, float]] = {}
        self.steps: dict[tuple[str, int], deque[float]] = defaultdict(
            lambda: deque(maxlen=32)
        )
        self.handshakes: dict[str, deque[float]] = {}

    def observe(self, hint: Hint, now: float) -> None:
        key = hint.transfer_id
        if hint.remaining is None:
            sent = self.sent.pop(key, None)
            if sent is not None:
                dest, started = sent
                # The first registration can include connection setup.
                if dest in self.handshakes:
                    self.handshakes[dest].append(now - started)
                else:
                    self.handshakes[dest] = deque(maxlen=64)
            return
        start = self.pending.get(key)
        progress = self.active.get(key)
        if progress is None:
            if start is not None and not start.done():
                start.set_result(hint.remaining)
            return
        if hint.scheduled <= 0 or hint.batch_tokens < hint.scheduled:
            if progress.timer is not None:
                progress.timer.cancel()
            if start is not None and not start.done():
                start.set_result(hint.remaining)
            return

        if progress.last is not None:
            bucket, previous, _ = progress.last
            self.steps[progress.prefill, bucket].append(now - previous)
        bucket = hint.batch_tokens.bit_length()
        progress.last = (bucket, now, hint.remaining <= hint.scheduled)
        if start is None or start.done():
            return
        if progress.timer is not None:
            progress.timer.cancel()
        delay = self.delay(progress, hint)
        if delay <= 0:
            start.set_result(hint.remaining)
        else:
            progress.timer = asyncio.get_running_loop().call_later(
                delay, start.set_result, hint.remaining
            )

    def delay(self, progress: Progress, hint: Hint) -> float:
        assert hint.remaining is not None
        samples = self.steps[progress.prefill, hint.batch_tokens.bit_length()]
        registrations = self.handshakes.get(progress.decode)
        if not samples or not registrations:
            return 0
        # A busy writer may report registrations much later than usual.
        lead = statistics.median(registrations)
        rounds = (hint.remaining + hint.scheduled - 1) // hint.scheduled
        return rounds * statistics.median(samples) - lead

    async def listen(self, sock: zmq.asyncio.Socket) -> None:
        decoder = msgspec.msgpack.Decoder(Hint)
        loop = asyncio.get_running_loop()
        while True:
            data = await sock.recv()
            try:
                hint = decoder.decode(data)
            except msgspec.DecodeError:
                continue
            self.observe(hint, loop.time())

    @contextlib.asynccontextmanager
    async def lifespan(self, app: FastAPI):
        with zmq.asyncio.Context.instance().socket(zmq.PULL) as sock:
            sock.maxmsgsize = 4096
            sock.bind(self.endpoint)
            listener = asyncio.create_task(self.listen(sock))
            try:
                yield
            finally:
                listener.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await listener

    async def wait(
        self,
        transfer_id: str,
        prefill: asyncio.Task,
        source: str,
        dest: str,
    ) -> None:
        loop = asyncio.get_running_loop()
        start = loop.create_future()
        self.pending[transfer_id] = start
        progress = Progress(source, dest) if self.just_in_time else None
        if progress is not None:
            self.active[transfer_id] = progress

            def finish(task: asyncio.Task) -> None:
                self.active.pop(transfer_id, None)
                if (
                    task.cancelled()
                    or task.exception() is not None
                    or not progress.last
                ):
                    return
                bucket, previous, final = progress.last
                if final:
                    self.steps[source, bucket].append(loop.time() - previous)

            prefill.add_done_callback(finish)
        try:
            await asyncio.wait((start, prefill), return_when=asyncio.FIRST_COMPLETED)
            if prefill.done():
                prefill.result()
        finally:
            del self.pending[transfer_id]
            if progress is not None and progress.timer is not None:
                progress.timer.cancel()


class PushProxy:
    """Push-mode proxy.

    The structure mirrors the pull-mode `Proxy` in
    `disagg_proxy_demo.py`: an APIRouter with `/v1/completions`,
    `/v1/chat/completions`, `/status` and `/instances/add`, plus
    round-robin scheduling across multiple P / D instances.

    Push-specific differences are confined to the request-handling
    methods (`create_completion` / `create_chat_completion`):

    * D's `kv_transfer_params` is built from CLI-provided P
      coordinates instead of being derived from P's response.
    * By default P and D requests are issued concurrently. Optionally
      delay D until the prefill scheduler admits the request.
    """

    def __init__(
        self,
        prefill_instances: list[str],
        decode_instances: list[str],
        model: str,
        scheduling_policy: SchedulingPolicy,
        prefill_engine_id: str,
        prefill_kv_host: str,
        prefill_side_channel_port: int,
        prefill_tp_size: int,
        prefill_pp_size: int,
        custom_create_completion: Callable[[Request], StreamingResponse] | None = None,
        custom_create_chat_completion: Callable[[Request], StreamingResponse]
        | None = None,
        prefill_starts: PrefillStarts | None = None,
    ):
        self.prefill_starts = prefill_starts
        self.prefill_instances = prefill_instances
        self.decode_instances = decode_instances
        self.prefill_cycler = itertools.cycle(prefill_instances)
        self.decode_cycler = itertools.cycle(decode_instances)
        self.model = model
        self.scheduling_policy = scheduling_policy

        # Push-mode metadata: D needs P's coordinates up-front. Pull mode
        # learns these from P's response; push mode uses CLI args because
        # D issues its registration before P responds.
        self.push_metadata = {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_engine_id": prefill_engine_id,
            "remote_host": prefill_kv_host,
            "remote_port": prefill_side_channel_port,
            "tp_size": prefill_tp_size,
            "pp_size": prefill_pp_size,
        }

        self.custom_create_completion = custom_create_completion
        self.custom_create_chat_completion = custom_create_chat_completion
        self.router = APIRouter()
        self.setup_routes()

    # ── routes ──────────────────────────────────────────────────────── #

    def setup_routes(self):
        self.router.post(
            "/v1/completions", dependencies=[Depends(self.validate_json_request)]
        )(
            self.custom_create_completion
            if self.custom_create_completion
            else self.create_completion
        )
        self.router.post(
            "/v1/chat/completions", dependencies=[Depends(self.validate_json_request)]
        )(
            self.custom_create_chat_completion
            if self.custom_create_chat_completion
            else self.create_chat_completion
        )
        self.router.get("/status", response_class=JSONResponse)(self.get_status)

    async def validate_json_request(self, raw_request: Request):
        content_type = raw_request.headers.get("content-type", "").lower()
        if content_type != "application/json":
            raise HTTPException(
                status_code=415,
                detail="Unsupported Media Type: Only 'application/json' is allowed",
            )

    # ── HTTP forwarding ─────────────────────────────────────────────── #

    async def forward_request(
        self, url, data, headers, use_chunked=True, *, strict=False
    ):
        async with aiohttp.ClientSession(timeout=AIOHTTP_TIMEOUT) as session:
            try:
                async with session.post(
                    url=url, json=data, headers=headers
                ) as response:
                    if strict and response.status >= 400:
                        raise HTTPException(response.status, await response.text())
                    if 200 <= response.status < 300 or 400 <= response.status < 500:
                        if use_chunked:
                            async for chunk_bytes in response.content.iter_chunked(
                                1024
                            ):
                                yield chunk_bytes
                        else:
                            yield await response.read()
                    else:
                        error_content = await response.text()
                        with contextlib.suppress(json.JSONDecodeError):
                            error_content = json.loads(error_content)
                        logger.error(
                            "Request failed with status %s: %s",
                            response.status,
                            error_content,
                        )
                        raise HTTPException(
                            status_code=response.status,
                            detail=f"Request failed with status {response.status}: "
                            f"{error_content}",
                        )
            except HTTPException:
                raise
            except aiohttp.ClientError as e:
                logger.error("ClientError occurred: %s", str(e))
                raise HTTPException(
                    status_code=502,
                    detail="Bad Gateway: Error communicating with upstream server.",
                ) from e
            except Exception as e:
                logger.error("Unexpected error: %s", str(e))
                raise HTTPException(status_code=500, detail=str(e)) from e

    def schedule(self, cycler: itertools.cycle) -> str:
        return self.scheduling_policy.schedule(cycler)

    async def get_status(self):
        return {
            "mode": "push",
            "prefill_node_count": len(self.prefill_instances),
            "decode_node_count": len(self.decode_instances),
            "prefill_nodes": self.prefill_instances,
            "decode_nodes": self.decode_instances,
            "prefill_engine_id": self.push_metadata["remote_engine_id"],
            "prefill_kv_host": self.push_metadata["remote_host"],
            "prefill_side_channel_port": self.push_metadata["remote_port"],
            "prefill_tp_size": self.push_metadata["tp_size"],
            "prefill_pp_size": self.push_metadata["pp_size"],
        }

    # ── push-mode request handling ──────────────────────────────────── #

    def _build_decode_kv_params(self, request_id: str, transfer_id: str) -> dict:
        """Push-mode kv_transfer_params for D.

        `remote_block_ids` is intentionally omitted: D allocates its
        own blocks and registers them with P; P determines the
        prefill-side block IDs and ships them via the WRITE.
        """
        params = self.push_metadata.copy()
        params["remote_request_id"] = request_id
        params["transfer_id"] = transfer_id
        return params

    def _common_headers(self, request_id: str) -> dict:
        h = {"X-Request-Id": request_id}
        api_key = os.environ.get("OPENAI_API_KEY")
        if api_key:
            h["Authorization"] = f"Bearer {api_key}"
        return h

    async def _push_completion(self, raw_request: Request, path: str):
        """Shared body for /v1/completions and /v1/chat/completions.

        Push mode dispatches two requests:
          * P runs a normal prefill (max_tokens=1, do_remote_decode=True).
          * D runs the decode (do_remote_prefill=True, no remote_block_ids).

        D blocks waiting for P's WRITE; the response streamed back to the
        client is the decode output from D.
        """
        request = await raw_request.json()
        request_id = str(uuid.uuid4())
        # New for every dispatch, also on retries.
        transfer_id = f"xfer-{uuid.uuid4()}"

        # Prefill leg (max_tokens=1, signals P to keep KV around for D).
        prefill_request = request.copy()
        prefill_request["max_tokens"] = 1
        if "max_completion_tokens" in prefill_request:
            prefill_request["max_completion_tokens"] = 1
        prefill_request["kv_transfer_params"] = {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "remote_engine_id": None,
            "remote_block_ids": None,
            "remote_host": None,
            "remote_port": None,
            "transfer_id": transfer_id,
        }

        # Decode leg (push mode: no remote_block_ids).
        decode_request = request.copy()
        decode_request["kv_transfer_params"] = self._build_decode_kv_params(
            request_id, transfer_id
        )

        prefill_instance = self.schedule(self.prefill_cycler)
        decode_instance = self.schedule(self.decode_cycler)
        headers = self._common_headers(request_id)

        async def drain_prefill():
            async for _ in self.forward_request(
                f"http://{prefill_instance}{path}",
                prefill_request,
                headers,
                strict=self.prefill_starts is not None,
            ):
                continue

        prefill_task = asyncio.create_task(drain_prefill())
        if self.prefill_starts is not None:
            try:
                await self.prefill_starts.wait(
                    transfer_id, prefill_task, prefill_instance, decode_instance
                )
            except asyncio.CancelledError:
                prefill_task.cancel()
                await asyncio.gather(prefill_task, return_exceptions=True)
                raise

        async def stream_decode():
            hints = self.prefill_starts
            if hints is not None and hints.just_in_time:
                hints.sent[transfer_id] = (
                    decode_instance,
                    asyncio.get_running_loop().time(),
                )
            try:
                async for chunk in self.forward_request(
                    f"http://{decode_instance}{path}", decode_request, headers
                ):
                    yield chunk
            finally:
                if hints is not None:
                    hints.sent.pop(transfer_id, None)
                await prefill_task

        return StreamingResponse(
            stream_decode(),
            media_type="text/event-stream"
            if request.get("stream")
            else "application/json",
        )

    async def create_completion(self, raw_request: Request):
        try:
            return await self._push_completion(raw_request, "/v1/completions")
        except HTTPException:
            raise
        except Exception:
            exc_info = sys.exc_info()
            print("Error occurred in disagg push proxy server")
            print(exc_info)
            raise

    async def create_chat_completion(self, raw_request: Request):
        try:
            return await self._push_completion(raw_request, "/v1/chat/completions")
        except HTTPException:
            raise
        except Exception:
            exc_info = sys.exc_info()
            error_messages = [str(e) for e in exc_info if e]
            print("Error occurred in disagg push proxy server")
            print(error_messages)
            return StreamingResponse(
                content=iter(error_messages), media_type="text/event-stream"
            )


class PushProxyServer:
    def __init__(
        self,
        args: argparse.Namespace,
        scheduling_policy: SchedulingPolicy | None = None,
        create_completion: Callable[[Request], StreamingResponse] | None = None,
        create_chat_completion: Callable[[Request], StreamingResponse] | None = None,
    ):
        self.validate_parsed_serve_args(args)
        self.port = args.port
        self.prefill_starts = (
            PrefillStarts(
                args.prefill_start_endpoint,
                just_in_time=args.decode_allocation_policy == "just_in_time",
            )
            if args.decode_allocation_policy != "early"
            else None
        )
        self.proxy_instance = PushProxy(
            prefill_instances=[] if args.prefill is None else args.prefill,
            decode_instances=[] if args.decode is None else args.decode,
            model=args.model,
            scheduling_policy=(
                scheduling_policy
                if scheduling_policy is not None
                else RoundRobinSchedulingPolicy()
            ),
            prefill_engine_id=args.prefill_engine_id,
            prefill_kv_host=args.prefill_kv_host,
            prefill_side_channel_port=args.prefill_side_channel_port,
            prefill_tp_size=args.prefill_tp_size,
            prefill_pp_size=args.prefill_pp_size,
            custom_create_completion=create_completion,
            custom_create_chat_completion=create_chat_completion,
            prefill_starts=self.prefill_starts,
        )

    def validate_parsed_serve_args(self, args: argparse.Namespace):
        if args.decode_allocation_policy != "early" and not args.prefill_start_endpoint:
            raise ValueError("Deferred decode requires --prefill-start-endpoint")
        if not args.prefill:
            raise ValueError("Please specify at least one prefill node.")
        if not args.decode:
            raise ValueError("Please specify at least one decode node.")
        if not args.prefill_engine_id:
            raise ValueError(
                "--prefill-engine-id is required in push mode (it must match "
                "the engine_id passed to the prefill vLLM instance via "
                "--kv-transfer-config)."
            )
        if not args.prefill_kv_host:
            raise ValueError(
                "--prefill-kv-host is required in push mode (the IP / host "
                "that the prefill vLLM advertises on its NIXL side channel)."
            )
        self.validate_instances(args.prefill)
        self.validate_instances(args.decode)

    def validate_instances(self, instances: list):
        for instance in instances:
            if len(instance.split(":")) != 2:
                raise ValueError(f"Invalid instance format: {instance}")
            host, port = instance.split(":")
            try:
                if host != "localhost":
                    ipaddress.ip_address(host)
                port = int(port)
                if not (0 < port < 65536):
                    raise ValueError(f"Invalid port number in instance: {instance}")
            except Exception as e:
                raise ValueError(f"Invalid instance {instance}: {str(e)}") from e

    def run_server(self):
        app = FastAPI(
            lifespan=self.prefill_starts.lifespan if self.prefill_starts else None
        )
        app.include_router(self.proxy_instance.router)
        config = uvicorn.Config(app, port=self.port, loop="uvloop")
        server = uvicorn.Server(config)
        server.run()


def parse_args():
    parser = argparse.ArgumentParser("vLLM disaggregated push-mode proxy server.")
    parser.add_argument("--model", "-m", type=str, required=True, help="Model name")

    parser.add_argument(
        "--prefill",
        "-p",
        type=str,
        nargs="+",
        help="List of prefill node URLs (host:port)",
    )

    parser.add_argument(
        "--decode",
        "-d",
        type=str,
        nargs="+",
        help="List of decode node URLs (host:port)",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port number",
    )

    # Push-mode specific: P's coordinates that D needs in advance.
    parser.add_argument(
        "--prefill-engine-id",
        type=str,
        required=True,
        help=(
            "engine_id of the prefill vLLM instance (must match "
            "--kv-transfer-config engine_id on the prefill server)"
        ),
    )
    parser.add_argument(
        "--prefill-kv-host",
        type=str,
        required=True,
        help=(
            "IP / host the prefill vLLM advertises on its NIXL side "
            "channel (VLLM_NIXL_SIDE_CHANNEL_HOST)"
        ),
    )
    parser.add_argument(
        "--prefill-side-channel-port",
        type=int,
        default=5600,
        help="NIXL side channel port on the prefill node "
        "(VLLM_NIXL_SIDE_CHANNEL_PORT, default 5600)",
    )
    parser.add_argument(
        "--prefill-tp-size",
        type=int,
        default=1,
        help="Tensor parallel size of the prefill vLLM instance",
    )
    parser.add_argument(
        "--prefill-pp-size",
        type=int,
        default=1,
        help="Pipeline parallel size of the prefill vLLM instance",
    )
    parser.add_argument(
        "--decode-allocation-policy",
        choices=("early", "prefill_start", "just_in_time"),
        default="early",
        help="When to dispatch the decode request and allow KV allocation.",
    )
    parser.add_argument(
        "--prefill-start-endpoint",
        help="Trusted ZMQ endpoint for the proxy to bind for prefill start hints.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    proxy_server = PushProxyServer(args=args)
    proxy_server.run_server()
