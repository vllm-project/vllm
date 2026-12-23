# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import signal

import msgspec
import pytest
import zmq
import zmq.asyncio
from pydantic import ValidationError

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.launchers.mm_processor import (
    create_mm_processor,
    serve_mm_processor,
)
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.utils import build_mm_features, encode_image_url
from vllm.renderers import ChatParams, renderer_from_config
from vllm.utils.network_utils import get_open_zmq_ipc_path, make_zmq_socket
from vllm.v1.serial_utils import MsgpackDecoder


@pytest.mark.asyncio
async def test_mm_processor_serves_the_rust_frontend(monkeypatch):
    """The process gives the Rust frontend the engine's inputs that Python makes of
    the same chat, also for an item sent again by UUID alone, and the HTTP status of a
    bad request. It drops a cancelled request and ends with the connection."""
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            "Qwen/Qwen2-VL-2B-Instruct",
            model_impl="transformers",
            # What the launcher sets for the engine of the Rust frontend
            mm_processor_cache_gb=0,
        )
    )
    with pytest.raises(ValidationError):
        create_mm_processor(vllm_config, mm_processor_cache_gb=-1)
    mm_processor = create_mm_processor(vllm_config, mm_processor_cache_gb=4)
    assert mm_processor is not None
    process, listener = mm_processor
    process.start()

    url = encode_image_url(ImageAsset("cherry_blossom").pil_image.resize((280, 196)))
    renderer = renderer_from_config(vllm_config)
    image_url = {"type": "image_url", "image_url": {"url": url}, "uuid": "cherry"}
    _, (chat,) = await renderer.render_chat_async(
        [[{"role": "user", "content": [image_url, {"type": "text", "text": "Hi"}]}]],
        ChatParams(),
        skip_mm_cache=True,
    )
    expected = {"Ok": (chat["prompt_token_ids"], build_mm_features(chat))}

    # Without a frontend at the address it ends as well
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    async with asyncio.timeout(10):
        await serve_mm_processor(renderer, get_open_zmq_ipc_path())
    renderer.shutdown()

    decoder = MsgpackDecoder(
        dict[str, tuple[list[int], list[MultiModalFeatureSpec]] | dict]
    )
    with (
        zmq.asyncio.Context() as ctx,
        make_zmq_socket(
            ctx, listener.address, zmq.DEALER, listener=listener.socket
        ) as socket,
    ):
        async with asyncio.timeout(120):
            info = msgspec.msgpack.decode(await socket.recv())["image"]
            prompt = renderer.get_tokenizer().apply_chat_template(
                [{"role": "user", "content": f"{info['placeholder']}Hi"}],
                tokenize=False,
            )
            token_ids = renderer.get_tokenizer().encode(prompt)

            async def send(request_id, **part):
                part = {"type": "image_url", "uuid": "cherry", **part}
                request = msgspec.msgpack.encode((token_ids, [part]))
                await socket.send_multipart([request_id, request])

            async def reply():
                request_id, *frames = await socket.recv_multipart()
                return request_id, decoder.decode(frames)

            await send(b"cancelled", url=url)
            await socket.send(b"cancelled")
            process.terminate()  # Without effect: the frontend may still drain
            await send(b"image", url=url)
            assert await reply() == (b"image", expected)
            await send(b"uuid")
            assert await reply() == (b"uuid", expected)
            await send(b"bad", url="data:image/png;base64,AAAA")
            request_id, error = await reply()
            assert (request_id, error["Err"]["code"]) == (b"bad", 400)
    process.join(60)
    assert process.exitcode == 0
    listener.cleanup()
