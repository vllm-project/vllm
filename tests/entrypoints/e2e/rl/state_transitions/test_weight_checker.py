# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from functools import partial
from typing import cast
from unittest.mock import patch

import pytest
import regex as re
import requests
import torch
from transformers import AutoModelForCausalLM

from tests.entrypoints.e2e.rl.conftest import (
    MODEL_NAME,
    gen,
    health,
    ok,
    pause,
    server,
)
from tests.utils import multi_gpu_test
from vllm.distributed.weight_transfer import (
    HTTPVLLMWeightSyncClient,
    ModuleSource,
    WeightTransferTrainerFactory,
)
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.platforms import current_platform
from vllm.v1.worker.worker_base import WorkerBase


def weight_checker(url: str, action: str, baseline=None, **fields) -> requests.Response:
    body = {"action": action, **fields}
    if baseline is not None:
        body["baseline"] = baseline
    return requests.post(f"{url}/weight_checker", json=body, timeout=300)


def checksums(url: str) -> dict[str, str]:
    response = weight_checker(url, "checksum")
    response.raise_for_status()
    return response.json()["checksums"]


def update_attempt_id(url: str) -> str:
    response = weight_checker(url, "update_attempt_id")
    response.raise_for_status()
    return response.json()["update_attempt_id"]


class IPCWeightUpdateExtension:
    def update_weights_from_ipc(self) -> None:
        # A failed final bucket can leave partial writes and return normally.
        with torch.no_grad():
            next(cast(WorkerBase, self).get_model().parameters()).zero_()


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
        [{}, {"action": "frobnicate"}, {"action": "compare"}, [], None],
    )
    def test_invalid_request_returns_400(self, server_url, payload):
        response = requests.post(
            f"{server_url}/weight_checker", json=payload, timeout=10
        )
        assert response.status_code == 400, response.text
        assert health(server_url) == 200

    def test_checksum_is_stable_and_compare_reports_differences(self, server_url):
        baseline = checksums(server_url)
        assert all(
            re.fullmatch(r"[0-9a-f]{64}", digest) for digest in baseline.values()
        )
        assert checksums(server_url) == baseline

        changed, missing, *_ = baseline
        altered = {**baseline, changed: "0" * 64}
        del altered[missing]
        assert weight_checker(server_url, "compare", altered).json() == {
            "match": False,
            "mismatches": sorted([changed, missing]),
        }

    def test_reset_changes_weights_and_reload_restores_them(self, server_url):
        reset_reload_and_compare(server_url)
        assert ok(gen(server_url))


def test_custom_ipc_leaves_identity_unavailable():
    args = [
        "--no-enable-sleep-mode",
        "--worker-extension-cls",
        f"{IPCWeightUpdateExtension.__module__}.IPCWeightUpdateExtension",
    ]
    with server(extra_args=args) as url:
        assert pause(url) == 200
        baseline = checksums(url)
        attempt = update_attempt_id(url)
        response = weight_checker(url, "compare", baseline, update_attempt_id=attempt)
        response.raise_for_status()
        assert response.json() == {
            "match": True,
            "mismatches": [],
            "update_attempt_id": attempt,
        }

        response = requests.post(
            f"{url}/collective_rpc",
            json={"method": "update_weights_from_ipc"},
            timeout=300,
        )
        response.raise_for_status()
        assert response.json() == {"results": [None]}
        stale = weight_checker(url, "compare", baseline, update_attempt_id=attempt)
        assert stale.status_code == 409, stale.text
        assert weight_checker(url, "update_attempt_id").status_code == 409
        comparison = weight_checker(url, "compare", baseline)
        comparison.raise_for_status()
        assert comparison.json()["match"] is False
        requests.post(
            f"{url}/collective_rpc",
            json={"method": "reload_weights"},
            timeout=300,
        ).raise_for_status()
        restored = update_attempt_id(url)
        assert restored != attempt
        assert (
            weight_checker(
                url, "compare", baseline, update_attempt_id=attempt
            ).status_code
            == 409
        )
        assert weight_checker(
            url, "compare", baseline, update_attempt_id=restored
        ).json()["match"]


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="IPC weight transfer uses CUDA IPC."
)
def test_ipc_weight_transfer_restores_reset_weights():
    """The documented RL flow: reset, then transfer the checkpoint back."""
    if current_platform.is_xpu():
        pytest.skip("IPC weight transfer backend uses CUDA IPC handles")
    args = ["--weight-transfer-config", '{"backend": "ipc"}']
    with (
        patch.dict(os.environ, {"VLLM_ALLOW_INSECURE_SERIALIZATION": "1"}),
        server(extra_args=args, port=8772) as url,
    ):
        baseline = checksums(url)
        weight_checker(url, "reset").raise_for_status()
        trainer_model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16
        ).cuda()
        client = HTTPVLLMWeightSyncClient(url)
        # send_weights() finishes the update itself; this makes it verify too.
        client.finish_weight_update = partial(  # type: ignore[method-assign]
            client.finish_weight_update, baseline=baseline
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
    with server(extra_args=args, port=8771, timeout=600) as url:
        assert ranks(checksums(url)) == expected
        reset_reload_and_compare(url)
