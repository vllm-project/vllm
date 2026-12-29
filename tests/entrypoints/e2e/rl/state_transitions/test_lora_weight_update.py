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

from tests.entrypoints.e2e.rl.conftest import (
    MODEL_NAME,
    cached_tokens,
    get_world_size,
    server,
)
from tests.models.utils import check_logprobs_close
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.base import ParamMeta, WeightSource
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip, get_open_port

PEFT_CONFIG = {"r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "v_proj"]}
LORA_ADAPTER = {"lora_name": "policy", "peft_config": PEFT_CONFIG}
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


def _post(url: str, model: str, stream: bool = False, **kwargs) -> requests.Response:
    response = requests.post(
        f"{url}/v1/completions",
        json={
            "model": model,
            "prompt": PROMPT,
            "max_tokens": 16,
            "temperature": 0,
            "logprobs": 5,
            "stream": stream,
            **kwargs,
        },
        stream=stream,
        timeout=60,
    )
    response.raise_for_status()
    return response


def _complete(url: str, model: str, **kwargs) -> dict:
    return _post(url, model, **kwargs).json()


def _assert_close(updated: dict, reference: dict) -> None:
    # LoRA shrink kernels accumulate with atomics, so greedy tokens may flip.
    outputs = []
    for response in (updated, reference):
        choice = response["choices"][0]
        logprobs = choice["logprobs"]
        outputs.append([(logprobs["tokens"], choice["text"], logprobs["top_logprobs"])])
    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="updated",
        name_1="from_disk",
    )


def _text(response: dict) -> str:
    return response["choices"][0]["text"]


def _load_from_disk(url: str, name: str, tensors, path) -> dict:
    path.mkdir()
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps(PEFT_CONFIG))
    response = requests.post(
        f"{url}/v1/load_lora_adapter",
        json={"lora_name": name, "lora_path": str(path)},
        timeout=60,
    )
    response.raise_for_status()
    return _complete(url, name)


def _make_sender(url: str, backend: str):
    """Set up a trainer whose returned function sends an adapter's tensors."""
    init_info: IPCTrainerInitInfo | NCCLTrainerInitInfo
    if backend == "ipc":
        init_info = IPCTrainerInitInfo(rank=0)
    else:
        # NCCL needs the trainer on its own GPU; the server is on GPU 0.
        torch.accelerator.set_device_index(1)
        init_info = NCCLTrainerInitInfo(
            master_address=get_ip(),
            master_port=get_open_port(),
            world_size=get_world_size(url).json()["world_size"] + 1,
            rank=0,
        )
    source = _TensorSource({k: v.cuda() for k, v in _random_adapter(0).items()})
    client = HTTPVLLMWeightSyncClient(url, lora_adapter=LORA_ADAPTER)
    # Reusing a version must not make the next finish look like a retry.
    finish = partial(client.finish_weight_update, "step")
    client.finish_weight_update = finish  # type: ignore[method-assign]
    trainer = WeightTransferTrainerFactory.trainer_init(
        init_info, client=client, source=source
    )

    def send(tensors: dict[str, torch.Tensor]) -> None:
        for name, tensor in tensors.items():
            source.tensors[name].copy_(tensor)
        trainer.send_weights()

    return send


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Uses CUDA IPC/NCCL.")
@pytest.mark.parametrize(
    "backend, rust_frontend",
    [
        ("ipc", "0"),
        ("ipc", "1"),
        pytest.param(
            "nccl",
            "1",
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < 2, reason="Needs 2 GPUs."
            ),
        ),
    ],
)
def test_lora_update_matches_disk_adapter(tmp_path, backend, rust_frontend):
    args = [
        "--enable-lora",
        "--max-lora-rank",
        "8",
        "--max-loras",
        "1",
        "--max-cpu-loras",
        "2",
        "--enable-prompt-tokens-details",
        "--weight-transfer-config",
        json.dumps({"backend": backend}),
    ]
    env = {
        "VLLM_USE_RUST_FRONTEND": rust_frontend,
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        # The Rust frontend only loads local adapters from allowed prefixes.
        "VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES": str(tmp_path),
    }
    with (
        patch.dict(os.environ, env),
        server(extra_args=args, port=8773, timeout=600) as url,
    ):
        base = _text(_complete(url, "m"))
        send = _make_sender(url, backend)

        send(_random_adapter(0))
        first = _complete(url, "policy", cache_salt="v0")
        assert _text(first) != base
        _assert_close(
            first, _load_from_disk(url, "ref0", _random_adapter(0), tmp_path / "a")
        )

        # Generation is not paused: a running request continues across the update.
        long = {"cache_salt": "v0", "max_tokens": 256, "ignore_eos": True}
        with _post(url, "policy", stream=True, **long) as running:
            lines = running.iter_lines()
            next(lines)
            send(_random_adapter(1))
            assert b'"finish_reason":"length"' in b"".join(lines)

        second = _complete(url, "policy", cache_salt="v1")
        assert cached_tokens(second) == 0 and _text(second) != _text(first)
        reference = _load_from_disk(url, "ref1", _random_adapter(1), tmp_path / "b")
        _assert_close(second, reference)

        # These evict "policy", which then loads again without files.
        _complete(url, "ref0")
        _complete(url, "ref1")
        _assert_close(_complete(url, "policy", cache_salt="v1"), reference)

        # A new update replaces an unfinished one, which never affects requests.
        start = f"{url}/start_lora_weight_update"
        assert requests.post(start, json=LORA_ADAPTER).ok
        _assert_close(_complete(url, "policy", cache_salt="v1"), reference)
        send(_random_adapter(0))
        _assert_close(_complete(url, "policy", cache_salt="v2"), first)
