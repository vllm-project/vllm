# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from functools import cached_property, partial
from unittest.mock import patch

import pytest
import requests
import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from tests.entrypoints.rl.conftest import MODEL_NAME, cached_tokens, server
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.platforms import current_platform

PEFT_CONFIG = {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}
PROMPT = "Write a short story about a lighthouse keeper who finds a message " * 3


class _TensorSource(WeightSource):
    def __init__(self, tensors: dict[str, torch.Tensor]) -> None:
        self.tensors = tensors

    @cached_property
    def metadata(self) -> list[ParamMeta]:
        return [ParamMeta(n, t.dtype, tuple(t.shape)) for n, t in self.tensors.items()]

    def iter_full(self):
        yield from self.tensors.items()


def _random_adapter(seed: int) -> dict[str, torch.Tensor]:
    config = AutoConfig.from_pretrained(MODEL_NAME)
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    out = {
        "q_proj": config.num_attention_heads * head_dim,
        "v_proj": config.num_key_value_heads * head_dim,
    }
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for layer in range(config.num_hidden_layers):
        for module, out_dim in out.items():
            prefix = f"base_model.model.model.layers.{layer}.self_attn.{module}"
            shapes = {"lora_A": (8, config.hidden_size), "lora_B": (out_dim, 8)}
            for kind, shape in shapes.items():
                tensors[f"{prefix}.{kind}.weight"] = (
                    torch.randn(shape, generator=generator) * 0.05
                ).to(torch.bfloat16)
    return tensors


def _complete(url: str, model: str) -> dict:
    response = requests.post(
        f"{url}/v1/completions",
        json={"model": model, "prompt": PROMPT, "max_tokens": 16, "temperature": 0},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def _load_from_disk(url: str, name: str, tensors, path) -> str:
    path.mkdir()
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps(PEFT_CONFIG))
    response = requests.post(
        f"{url}/v1/load_lora_adapter",
        json={"lora_name": name, "lora_path": str(path)},
        timeout=60,
    )
    response.raise_for_status()
    return _complete(url, name)["choices"][0]["text"]


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="IPC weight transfer uses CUDA IPC."
)
def test_ipc_lora_update_matches_disk_adapter(tmp_path):
    args = [
        "--enable-lora",
        "--max-lora-rank",
        "8",
        "--max-loras",
        "2",
        "--enable-prompt-tokens-details",
        "--weight-transfer-config",
        '{"backend": "ipc"}',
    ]
    env = {
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
    }
    with patch.dict(os.environ, env), server(extra_args=args, port=8773) as url:
        base = _complete(url, "m")["choices"][0]["text"]
        source = _TensorSource({k: v.cuda() for k, v in _random_adapter(0).items()})
        client = HTTPVLLMWeightSyncClient(url)
        client.start_weight_update = partial(  # type: ignore[method-assign]
            client.start_weight_update,
            lora_adapter={"lora_name": "policy", "peft_config": PEFT_CONFIG},
        )
        trainer = WeightTransferTrainerFactory.trainer_init(
            IPCTrainerInitInfo(rank=0), client=client, source=source
        )

        trainer.send_weights()
        first = _complete(url, "policy")["choices"][0]["text"]
        reference = _load_from_disk(url, "ref0", _random_adapter(0), tmp_path / "a")
        assert first == reference != base

        # The same prompt again under a new revision must not hit the old KV.
        for name, tensor in _random_adapter(1).items():
            source.tensors[name].copy_(tensor)
        trainer.send_weights()
        response = _complete(url, "policy")
        assert cached_tokens(response) == 0
        reference = _load_from_disk(url, "ref1", _random_adapter(1), tmp_path / "b")
        assert response["choices"][0]["text"] == reference != first
