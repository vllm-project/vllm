# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stands in for a `vllm serve` child of the swap supervisor.

Serves the endpoints the supervisor uses on the Unix socket named in its
config file, appends each event to `<uds>.log` and writes its PID to
`<uds>.pid`. It logs `stop` when it is asked to exit, but not when it is
killed. A model named `fail-*` exits instead of loading.
"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

import yaml
from aiohttp import web


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    with open(parser.parse_args().config) as f:
        config = yaml.safe_load(f)
    model: str = config["model"]
    if model.startswith("fail-"):
        sys.exit(1)

    def log(event: str) -> None:
        with open(config["uds"] + ".log", "a") as f:
            f.write(event + "\n")

    released = asyncio.Event()

    async def health(request: web.Request) -> web.Response:
        return web.Response()

    async def control(request: web.Request) -> web.Response:
        log(f"POST {request.path_qs} {await request.text()}".rstrip())
        return web.json_response({})

    async def release(request: web.Request) -> web.Response:
        released.set()
        return web.Response()

    async def inference(request: web.Request) -> web.StreamResponse:
        if request.content_type == "application/json":
            body = await request.json()
        else:
            form = await request.post()
            body = {"model": form["model"], "upload": form["file"].file.read().decode()}
        log(f"POST {request.path}")
        if body.get("crash"):
            os._exit(1)
        if body.get("hold"):
            await released.wait()
            log("released")
        if not body.get("stream"):
            reply = {"served_by": model, "model": body["model"]}
            return web.json_response(
                reply | {k: body[k] for k in body.keys() & {"upload"}}
            )
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in (f"data: {model}\n\n", "data: [DONE]\n\n"):
            await response.write(chunk.encode())
        return response

    async def on_shutdown(app: web.Application) -> None:
        log("stop")

    app = web.Application()
    app.on_shutdown.append(on_shutdown)
    app.router.add_get("/health", health)
    app.router.add_post("/release", release)
    for path in ("/sleep", "/wake_up", "/collective_rpc"):
        app.router.add_post(path, control)
    app.router.add_post("/{path:.*}", inference)
    Path(config["uds"] + ".pid").write_text(str(os.getpid()))
    log("start")
    web.run_app(app, path=config["uds"], print=None)


if __name__ == "__main__":
    main()
