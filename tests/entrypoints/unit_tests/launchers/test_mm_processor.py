# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio

import msgspec
import pytest
import zmq
import zmq.asyncio
from pydantic import ValidationError

from vllm.assets.image import ImageAsset
from vllm.config import ModelConfig, VllmConfig
from vllm.entrypoints.launchers.mm_processor import create_mm_processor
from vllm.inputs import TextPrompt
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.multimodal.utils import build_mm_features, encode_image_url
from vllm.renderers import renderer_from_config
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.serial_utils import MsgpackDecoder


@pytest.mark.asyncio
async def test_mm_processor_serves_the_rust_frontend():
    """The process gives the Rust frontend the engine's inputs that Python makes of
    the same prompt, also for an item sent again by UUID alone, and the HTTP status of
    a bad request. It drops a cancelled request and ends with the connection."""
    model_config = ModelConfig(
        "Qwen/Qwen2-VL-2B-Instruct",
        model_impl="transformers",
        mm_processor_cache_gb=0,  # As the launcher sets it for the engine
    )
    vllm_config = VllmConfig(model_config=model_config)
    with pytest.raises(ValidationError):
        create_mm_processor(vllm_config, mm_processor_cache_gb=-1)
    mm_processor = create_mm_processor(vllm_config, mm_processor_cache_gb=4)
    assert mm_processor is not None
    process, listener = mm_processor
    process.start()

    image = ImageAsset("cherry_blossom").pil_image.resize((280, 196))
    prompt = TextPrompt(
        prompt="<|vision_start|><|image_pad|><|vision_end|>Hi",
        multi_modal_data={"image": image},
        multi_modal_uuids={"image": "cherry"},
    )
    renderer = renderer_from_config(vllm_config)
    token_ids = renderer.get_tokenizer().encode(prompt["prompt"])
    (inputs,) = await renderer.render_cmpl_async([prompt], skip_mm_cache=True)
    renderer.shutdown()
    expected = {"Ok": (inputs["prompt_token_ids"], build_mm_features(inputs))}
    output_type = tuple[list[int], list[MultiModalFeatureSpec]]
    decoder = MsgpackDecoder(dict[str, output_type | dict])

    with (
        zmq.asyncio.Context() as ctx,
        make_zmq_socket(
            ctx, listener.address, zmq.DEALER, listener=listener.socket
        ) as socket,
    ):

        async def send(request_id, **part):
            parts = [{"type": "image_url", "uuid": "cherry", **part}]
            request = msgspec.msgpack.encode((token_ids, parts))
            await socket.send_multipart([request_id, request])

        async def reply():
            request_id, *frames = await socket.recv_multipart()
            return request_id, decoder.decode(frames)

        async with asyncio.timeout(120):
            modalities = msgspec.msgpack.decode(await socket.recv())
            assert modalities["image"]["placeholder"] in prompt["prompt"]
            await send(b"cancelled", url=encode_image_url(image))
            await socket.send(b"cancelled")
            process.terminate()  # Without effect: the frontend may still drain
            await send(b"image", url=encode_image_url(image))
            assert await reply() == (b"image", expected)
            await send(b"uuid")
            assert await reply() == (b"uuid", expected)
            await send(b"bad", url="data:image/png;base64,AAAA")
            request_id, error = await reply()
            assert (request_id, error["Err"]["code"]) == (b"bad", 400)
    process.join(60)
    assert process.exitcode == 0
    listener.cleanup()
