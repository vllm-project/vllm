# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM's multimodal processor as a process next to the Rust frontend."""

import asyncio
import multiprocessing
import signal
from http import HTTPStatus
from multiprocessing.process import BaseProcess

import msgspec
import uvloop
import zmq
import zmq.asyncio

from vllm.config import MultiModalConfig, VllmConfig
from vllm.entrypoints.serve import create_error_response
from vllm.logger import configure_logging, init_logger
from vllm.plugins import load_general_plugins
from vllm.renderers import BaseRenderer, renderer_from_config
from vllm.renderers.content_parts import get_modality_info, process_content_parts
from vllm.utils.network_utils import (
    ZmqListener,
    get_open_zmq_ipc_path,
    make_zmq_listener,
    make_zmq_socket,
)
from vllm.utils.system_utils import decorate_logs, set_process_title
from vllm.v1.serial_utils import MsgpackEncoder

logger = init_logger(__name__)


def create_mm_processor(
    vllm_config: VllmConfig, mm_processor_cache_gb: float
) -> tuple[BaseProcess, ZmqListener] | None:
    """The process to start next to the Rust frontend and the listener on which the
    frontend waits for it, or `None` if the frontend processes media itself."""
    model_config = vllm_config.model_config
    if not (
        model_config.using_transformers_backend()
        and model_config.supports_multimodal_inputs
    ):
        return None
    # The engine's config has it at 0, so nothing has checked this value yet.
    MultiModalConfig(mm_processor_cache_gb=mm_processor_cache_gb)
    listener = make_zmq_listener(get_open_zmq_ipc_path(), zmq.DEALER)
    process = multiprocessing.get_context("spawn").Process(
        target=run_mm_processor,
        name="MMProcessor",
        args=(vllm_config, mm_processor_cache_gb, listener.address),
    )
    return process, listener


def run_mm_processor(
    vllm_config: VllmConfig, mm_processor_cache_gb: float, address: str
) -> None:
    """Entrypoint of the process."""
    # Ctrl-C reaches the whole process group; the launcher handles it.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    configure_logging(vllm_config.logging_config)
    set_process_title("MMProcessor")
    decorate_logs()
    load_general_plugins()

    # Off in the engine, which doesn't share this cache
    mm_config = vllm_config.model_config.get_multimodal_config()
    mm_config.mm_processor_cache_gb = mm_processor_cache_gb
    renderer = renderer_from_config(vllm_config)
    renderer.start_mm_warmup_in_background()
    uvloop.run(serve_mm_processor(renderer, address))


async def serve_mm_processor(renderer: BaseRenderer, address: str) -> None:
    """Process the requests of the Rust frontend until it is gone. Its
    `PythonProcessor` documents the messages."""
    encoder = MsgpackEncoder()
    requests: dict[bytes, asyncio.Task[None]] = {}

    async def process(request_id: bytes, request: bytes) -> None:
        try:
            token_ids, content_parts = msgspec.msgpack.decode(request)
            output = await process_content_parts(renderer, token_ids, content_parts)
            frames = encoder.encode({"Ok": output})
        except Exception as e:
            error = create_error_response(e).error
            if error.code == HTTPStatus.INTERNAL_SERVER_ERROR:
                logger.exception("Failed to process multimodal inputs")
            frames = encoder.encode({"Err": error.model_dump()})
        await socket.send_multipart([request_id, *frames], copy=False)

    with (
        zmq.asyncio.Context() as ctx,
        make_zmq_socket(ctx, address, zmq.DEALER, bind=False, linger=0) as socket,
        # The listener is older than this process, so a refused connection also means
        # that the frontend is gone.
        socket.get_monitor_socket(
            zmq.EVENT_DISCONNECTED | zmq.EVENT_CONNECT_RETRIED
        ) as frontend_gone,
    ):
        poller = zmq.asyncio.Poller()
        poller.register(socket, zmq.POLLIN)
        poller.register(frontend_gone, zmq.POLLIN)
        # The Rust frontend needs this process until it has drained its requests, so
        # the end of the connection stops it, not the signal both get. The processes
        # that decode video would inherit `SIG_IGN`, but not a handler.
        signal.signal(signal.SIGTERM, lambda *_: None)
        await socket.send(
            msgspec.msgpack.encode(get_modality_info(renderer.model_config))
        )
        async with asyncio.TaskGroup() as tasks:
            while frontend_gone not in dict(await poller.poll()):
                request_id, *request = await socket.recv_multipart()
                if request:
                    task = tasks.create_task(process(request_id, *request))
                    requests[request_id] = task
                    task.add_done_callback(lambda _, id=request_id: requests.pop(id))
                elif request_id in requests:
                    requests[request_id].cancel()
            for task in requests.values():
                task.cancel()
