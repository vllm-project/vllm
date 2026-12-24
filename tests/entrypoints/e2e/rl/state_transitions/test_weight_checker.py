# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import os
from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

import pytest
import regex as re
import requests
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    LlamaModel,
    TokenizersBackend,
)

from tests.entrypoints.e2e.rl.conftest import (
    MODEL_NAME,
    gen,
    health,
    ok,
    server,
)
from tests.utils import RemoteOpenAIServer, multi_gpu_test
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.platforms import current_platform


def weight_checker(
    url: str, action: str, baseline=None, model=None, hash_algorithm=None
) -> requests.Response:
    body = {"action": action}
    if baseline is not None:
        body["baseline"] = baseline
    if model is not None:
        body["model"] = model
    if hash_algorithm is not None:
        body["hash_algorithm"] = hash_algorithm
        if baseline is not None:
            body["baseline_hash_algorithm"] = hash_algorithm
    return requests.post(f"{url}/weight_checker", json=body, timeout=300)


def checksums(url: str, model=None, hash_algorithm=None) -> dict[str, str]:
    response = weight_checker(
        url, "checksum", model=model, hash_algorithm=hash_algorithm
    )
    response.raise_for_status()
    return response.json()["checksums"]


def ranks(keys) -> set[str]:
    return {key.rsplit(":", 1)[0] for key in keys}


def reset_reload_and_compare(url: str) -> None:
    baseline = checksums(url)
    try:
        weight_checker(url, "reset").raise_for_status()
        comparison = weight_checker(url, "compare", baseline).json()
        assert ranks(comparison["mismatches"]) == ranks(baseline)
    finally:
        requests.post(
            f"{url}/collective_rpc", json={"method": "reload_weights"}, timeout=300
        ).raise_for_status()
    assert weight_checker(url, "compare", baseline).json() == {
        "match": True,
        "mismatches": [],
    }


@pytest.fixture(scope="class")
def server_url():
    with server() as url:
        yield url


class TestSingleGPU:
    @pytest.mark.parametrize(
        "payload",
        [
            {},
            {"action": "frobnicate"},
            {"action": "compare"},
            {"action": "checksum", "model": "invalid"},
            [],
            None,
        ],
    )
    def test_invalid_request_returns_400(self, server_url, payload):
        response = requests.post(
            f"{server_url}/weight_checker", json=payload, timeout=10
        )
        assert response.status_code == 400, response.text
        assert health(server_url) == 200

    def test_missing_draft_returns_409_before_any_reset(self, server_url):
        target = checksums(server_url)
        for action in ("checksum", "reset"):
            response = weight_checker(server_url, action, model="both")
            assert response.status_code == 409, response.text
            assert "resident speculative draft model" in response.text
        assert checksums(server_url) == target

    def test_checksum_is_stable_and_compare_reports_differences(self, server_url):
        baseline = checksums(server_url)
        assert all(
            re.fullmatch(r"[0-9a-f]{64}", digest) for digest in baseline.values()
        )
        assert checksums(server_url) == baseline
        assert checksums(server_url, model="target") == baseline

        changed, missing, *_ = baseline
        altered = {**baseline, changed: "0" * 64}
        del altered[missing]
        assert weight_checker(server_url, "compare", altered).json() == {
            "match": False,
            "mismatches": sorted([changed, missing]),
        }

    def test_blake3_checksum_and_comparison(self, server_url):
        def request(action, **kwargs):
            return requests.post(
                f"{server_url}/weight_checker",
                json={"action": action, "hash_algorithm": "blake3", **kwargs},
                timeout=300,
            )

        result = request("checksum").json()
        assert result["hash_algorithm"] == "blake3"
        baseline = result["checksums"]
        assert baseline.keys() == checksums(server_url).keys()
        assert request("checksum").json() == result
        assert request("compare", baseline=baseline).status_code == 400
        compare = {"baseline": baseline, "baseline_hash_algorithm": "blake3"}
        assert request("compare", **compare).json() == {
            "match": True,
            "mismatches": [],
            "hash_algorithm": "blake3",
        }
        try:
            weight_checker(server_url, "reset").raise_for_status()
            assert request("compare", **compare).json()["match"] is False
        finally:
            requests.post(
                f"{server_url}/collective_rpc",
                json={"method": "reload_weights"},
                timeout=300,
            ).raise_for_status()
        assert request("compare", **compare).json()["match"] is True

    def test_reset_changes_weights_and_reload_restores_them(self, server_url):
        reset_reload_and_compare(server_url)
        assert ok(gen(server_url))


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="IPC weight transfer uses CUDA IPC."
)
@pytest.mark.parametrize("hash_algorithm", [None, "blake3"])
def test_ipc_weight_transfer_restores_reset_weights(hash_algorithm):
    """The documented RL flow: reset, then transfer the checkpoint back."""
    if current_platform.is_xpu():
        pytest.skip("IPC weight transfer backend uses CUDA IPC handles")
    args = ["--weight-transfer-config", '{"backend": "ipc"}']
    with (
        patch.dict(os.environ, {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}),
        server(extra_args=args, port=8772) as url,
    ):
        if hash_algorithm is None:
            baseline = checksums(url)
        else:
            response = requests.post(
                f"{url}/weight_checker",
                json={"action": "checksum", "hash_algorithm": hash_algorithm},
                timeout=300,
            )
            response.raise_for_status()
            baseline = response.json()["checksums"]
        weight_checker(url, "reset").raise_for_status()
        trainer_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16
        ).cuda()
        client = HTTPVLLMWeightSyncClient(url)
        # send_weights() finishes the update itself; this makes it verify too.
        client.finish_weight_update = partial(  # type: ignore[method-assign]
            client.finish_weight_update,
            baseline=baseline,
            hash_algorithm=hash_algorithm,
            baseline_hash_algorithm=hash_algorithm,
        )
        trainer = WeightTransferTrainerFactory.trainer_init(
            IPCTrainerInitInfo(rank=0),
            client=client,
            source=ModuleSource(trainer_model),
        )
        trainer.send_weights()

        with torch.no_grad():
            trainer_model.model.norm.weight.add_(1)
        with pytest.raises(RuntimeError, match="model.norm.weight"):
            trainer.send_weights()


@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize(
    "args, expected",
    [
        (["--data-parallel-size", "2"], {"dp0:pp0:pcp0:tp0", "dp1:pp0:pcp0:tp0"}),
        (["--tensor-parallel-size", "2"], {"dp0:pp0:pcp0:tp0", "dp0:pp0:pcp0:tp1"}),
    ],
)
def test_checksum_and_reset_cover_every_worker(args, expected):
    args = [*draft_args(), *args, "--weight-transfer-config", '{"backend": "nccl"}']
    with server(extra_args=args, port=8771, timeout=600) as url:
        requests.post(f"{url}/pause?mode=abort", timeout=30).raise_for_status()
        assert ranks(checksums(url)) == expected
        reset_reload_and_compare(url)

        expected_both = expected | {f"draft:{rank}" for rank in expected}
        baseline = checksums(url, "both")
        assert ranks(baseline) == expected_both
        weight_checker(url, "reset", model="both").raise_for_status()
        comparison = weight_checker(url, "compare", baseline, model="both")
        comparison.raise_for_status()
        result = comparison.json()
        assert result["match"] is False
        assert ranks(result["mismatches"]) == expected_both


def draft_args():
    return [
        "--speculative-config",
        json.dumps(
            {
                "method": "draft_model",
                "model": MODEL_NAME,
                "num_speculative_tokens": 2,
            }
        ),
    ]


class DraftWeightSyncClient(HTTPVLLMWeightSyncClient):
    def start_weight_update(self) -> None:
        self._post("start_draft_weight_update")


def send_ipc_weights(client: HTTPVLLMWeightSyncClient, module: nn.Module) -> None:
    WeightTransferTrainerFactory.trainer_init(
        IPCTrainerInitInfo(rank=0), client=client, source=ModuleSource(module.cuda())
    ).send_weights()


@pytest.fixture
def eagle_checkpoints(tmp_path):
    """Small Llama target and an EAGLE checkpoint with no embed or head weights."""
    target_path = tmp_path / "target"
    draft_path = tmp_path / "eagle-draft"
    draft_path.mkdir()
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        target = LlamaForCausalLM(config).to(torch.bfloat16)
        target.save_pretrained(target_path)
        draft_config = LlamaConfig.from_pretrained(target_path, num_hidden_layers=1)
        draft = LlamaModel(draft_config)
        del draft.embed_tokens, draft.norm
        draft.layers[0].input_layernorm = nn.Identity()
        draft.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        draft.to(torch.bfloat16)
    draft_config.save_pretrained(draft_path)
    save_file(draft.state_dict(), draft_path / "model.safetensors")

    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({f"token{i}": i for i in range(4, config.vocab_size)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    ).save_pretrained(target_path)
    return target_path, draft_path, target, draft


@contextmanager
def paused_eagle_server(eagle_checkpoints, hash_algorithm=None):
    target_path, draft_path, _, _ = eagle_checkpoints
    args = [
        "--served-model-name",
        "m",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "128",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
        "--weight-transfer-config",
        '{"backend": "ipc"}',
        "--speculative-config",
        json.dumps(
            {"method": "eagle", "model": str(draft_path), "num_speculative_tokens": 2}
        ),
    ]
    env = {"VLLM_SERVER_DEV_MODE": "1", "VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}
    with RemoteOpenAIServer(str(target_path), args, env_dict=env) as running:
        url = running.url_root
        prompt = "token4 token5 token6"
        assert ok(gen(url, prompt))
        requests.post(f"{url}/pause?mode=abort", timeout=30).raise_for_status()

        baseline = checksums(url, "both", hash_algorithm)
        assert baseline == (
            checksums(url, "target", hash_algorithm)
            | checksums(url, "draft", hash_algorithm)
        )
        # EAGLE reuses the target embedding and head.
        shared = {
            f"draft:dp0:pp0:pcp0:tp0:{name}"
            for name in ("model.embed_tokens.weight", "lm_head.weight")
        }
        assert all(
            baseline[key] == baseline[key.removeprefix("draft:")] for key in shared
        )
        yield url, baseline, shared

        requests.post(f"{url}/resume", timeout=30).raise_for_status()
        assert ok(gen(url, prompt))


def assert_mismatches(url, baseline, expected, hash_algorithm=None):
    comparison = weight_checker(
        url, "compare", baseline, model="both", hash_algorithm=hash_algorithm
    )
    comparison.raise_for_status()
    result = {"match": not expected, "mismatches": sorted(expected)}
    if hash_algorithm is not None:
        result["hash_algorithm"] = hash_algorithm
    assert comparison.json() == result


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="IPC weight transfer uses CUDA IPC."
)
@pytest.mark.parametrize("hash_algorithm", [None, "blake3"])
def test_eagle_reset_and_recover(eagle_checkpoints, hash_algorithm):
    _, _, target, draft = eagle_checkpoints
    with paused_eagle_server(eagle_checkpoints, hash_algorithm) as (
        url,
        baseline,
        shared,
    ):
        target_keys = {key for key in baseline if not key.startswith("draft:")}
        draft_keys = baseline.keys() - target_keys
        target_shared = {key.removeprefix("draft:") for key in shared}
        target_client = HTTPVLLMWeightSyncClient(url)
        draft_client = DraftWeightSyncClient(url)
        draft_with_shared = nn.ModuleDict(
            {
                **dict(draft.named_children()),
                "embed_tokens": target.model.embed_tokens,
                "lm_head": target.lm_head,
            }
        )
        for model, reset_keys, restore in [
            ("target", target_keys | shared, [(target_client, target)]),
            ("draft", draft_keys | target_shared, [(draft_client, draft_with_shared)]),
            (
                "both",
                baseline.keys(),
                [(target_client, target), (draft_client, draft)],
            ),
        ]:
            weight_checker(url, "reset", model=model).raise_for_status()
            assert_mismatches(url, baseline, reset_keys, hash_algorithm)
            for client, module in restore:
                send_ipc_weights(client, module)
            assert_mismatches(url, baseline, set(), hash_algorithm)
