# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A Mooncake consumer must accept local prompt embeddings alongside EC media."""

import torch
from PIL import Image

from tests.v1.ec_connector.unit.test_mooncake_unscheduled_loads import (
    mock_mooncake_transfer,
)
from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.multimodal.utils import encode_image_url
from vllm.utils.network_utils import get_open_port
from vllm.utils.serial_utils import tensor2base64


def test_mixed_prompt_embeds_on_image_cache_hit(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    mock_mooncake_transfer(monkeypatch)

    with vllm_runner(
        "Qwen/Qwen2-VL-2B-Instruct",
        enforce_eager=True,
        max_num_seqs=1,
        gpu_memory_utilization=0.05,
        kv_cache_memory_bytes=256 << 20,
        enable_prefix_caching=False,
        enable_prompt_embeds=True,
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECMooncakeConnector",
            ec_role="ec_consumer",
            ec_ip="127.0.0.1",
            ec_port=get_open_port(),
            ec_buffer_device="cpu",
            ec_buffer_size=1 << 20,
            ec_connector_extra_config={"push_wait_timeout_s": 1.0},
        ),
    ) as runner:
        llm = runner.llm
        url = encode_image_url(Image.new("RGB", (224, 224), "red"))
        image = {"type": "image_url", "image_url": {"url": url}}
        # Warm the encoder cache locally so no remote push is needed.
        llm.chat(
            [{"role": "user", "content": [image]}],
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )

        config = llm.model_config
        embeds = torch.zeros(3, config.get_hidden_size(), dtype=config.dtype)
        content = [image, {"type": "prompt_embeds", "data": tensor2base64(embeds)}]
        item = {"transfer_id": "image-push"}
        params = SamplingParams(
            temperature=0,
            max_tokens=1,
            extra_args={"ec_transfer_params": {"ec_items": [item]}},
        )
        [result] = llm.chat(
            [{"role": "user", "content": content}], params, use_tqdm=False
        )
        assert result.outputs[0].token_ids
