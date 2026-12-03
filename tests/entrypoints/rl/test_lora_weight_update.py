# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from functools import cached_property
from unittest.mock import patch

import pytest
import requests
import torch
from safetensors.torch import save_file
from transformers import AutoConfig

from tests.entrypoints.rl.conftest import (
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


def _complete(url: str, model: str) -> dict:
    response = requests.post(
        f"{url}/v1/completions",
        json={
            "model": model,
            "prompt": PROMPT,
            "max_tokens": 16,
            "temperature": 0,
            "logprobs": 5,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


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


def _trainer_sender(init_info_fn):
    """Sender over a trainer engine, pushing the adapter as a `WeightSource`."""

    def make(url: str, adapter: dict[str, torch.Tensor]):
        init_info = init_info_fn(url)
        client = HTTPVLLMWeightSyncClient(url, lora_adapter=LORA_ADAPTER)
        source = _TensorSource({k: v.cuda() for k, v in adapter.items()})
        trainer = WeightTransferTrainerFactory.trainer_init(
            init_info, client=client, source=source
        )

        def send(tensors: dict[str, torch.Tensor]) -> None:
            for name, tensor in tensors.items():
                source.tensors[name].copy_(tensor)
            trainer.send_weights()

        return send

    return make


def _nccl_init_info(url: str) -> NCCLTrainerInitInfo:
    # NCCL needs the trainer on its own GPU; the server is on GPU 0.
    torch.accelerator.set_device_index(1)
    return NCCLTrainerInitInfo(
        master_address=get_ip(),
        master_port=get_open_port(),
        world_size=get_world_size(url).json()["world_size"] + 1,
        rank=0,
    )


def _http_sender(url: str, adapter: dict[str, torch.Tensor]):
    """Sender that puts the tensors in the request body; needs no engine."""
    client = HTTPVLLMWeightSyncClient(url, lora_adapter=LORA_ADAPTER)

    def send(tensors: dict[str, torch.Tensor]) -> None:
        client.start_weight_update()
        client.update_lora_weights(tensors)
        client.finish_weight_update()

    return send


@pytest.mark.parametrize(
    "make_sender, backend",
    [
        pytest.param(
            _trainer_sender(lambda _: IPCTrainerInitInfo(rank=0)),
            "ipc",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda(), reason="Uses CUDA IPC."
            ),
        ),
        pytest.param(
            _trainer_sender(_nccl_init_info),
            "nccl",
            marks=pytest.mark.skipif(
                not current_platform.is_cuda() or torch.accelerator.device_count() < 2,
                reason="Needs 2 CUDA GPUs.",
            ),
        ),
        pytest.param(_http_sender, None),
    ],
)
def test_lora_update_matches_disk_adapter(tmp_path, make_sender, backend):
    args = [
        "--enable-lora",
        "--max-lora-rank",
        "8",
        "--max-loras",
        "2",
        "--max-cpu-loras",
        "2",
        "--enable-prompt-tokens-details",
    ]
    env = {
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1",
        # The Rust frontend only loads local adapters from allowed prefixes.
        "VLLM_RUNTIME_LORA_ALLOWED_PATH_PREFIXES": str(tmp_path),
    }
    if backend is not None:
        args += ["--weight-transfer-config", json.dumps({"backend": backend})]
        env["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
    with (
        patch.dict(os.environ, env),
        server(extra_args=args, port=8773, timeout=600) as url,
    ):
        base = _text(_complete(url, "m"))
        send = make_sender(url, _random_adapter(0))

        send(_random_adapter(0))
        first = _complete(url, "policy")
        assert _text(first) != base
        _assert_close(
            first, _load_from_disk(url, "ref0", _random_adapter(0), tmp_path / "a")
        )

        # The same prompt again under a new revision must not hit the old KV.
        send(_random_adapter(1))
        second = _complete(url, "policy")
        assert cached_tokens(second) == 0 and _text(second) != _text(first)
        reference = _load_from_disk(url, "ref1", _random_adapter(1), tmp_path / "b")
        _assert_close(second, reference)

        # Reloading ref0 must evict ref1, not "policy", which has no files.
        _complete(url, "ref0")
        _assert_close(_complete(url, "policy"), reference)

        # A failed update, here a too-wide lora_A, keeps the previous revision.
        bad = _random_adapter(2)
        name = next(iter(bad))
        bad[name] = torch.zeros(8, 2 * bad[name].shape[1], dtype=torch.bfloat16)
        bad_send = make_sender(url, bad)
        with pytest.raises(requests.HTTPError):
            bad_send(bad)
        _assert_close(_complete(url, "policy"), reference)
