# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os

import requests

from tests.utils import RemoteOpenAIServer, multi_gpu_only
from vllm.utils.network_utils import get_open_port


@multi_gpu_only(num_gpus=3)
def test_mooncake_gdn_unequal_tp():
    """Resume generation on TP2 from a TP1 prefill with packed GDN states."""
    model = "Qwen/Qwen3.5-0.8B"
    port = get_open_port()
    bootstrap = f"http://127.0.0.1:{port}"

    def serve(role, devices):
        config = {
            "kv_connector": "MooncakeConnector",
            "kv_role": role,
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                "device_name": os.getenv("MOONCAKE_DEVICE_NAME", ""),
            },
        }
        args = [
            "--enforce-eager",
            "--no-enable-prefix-caching",
            "--no-enable-flashinfer-autotune",
            "--gpu-memory-utilization",
            "0.25",
            "--max-model-len",
            "1024",
            "--max-num-seqs",
            "1",
            "--tensor-parallel-size",
            str(len(devices)),
            "--kv-transfer-config",
            json.dumps(config),
        ]
        return RemoteOpenAIServer(
            model,
            args,
            env_dict={
                "CUDA_VISIBLE_DEVICES": ",".join(map(str, devices)),
                "VLLM_MOONCAKE_BOOTSTRAP_PORT": str(port),
            },
        )

    with (
        serve("kv_producer", [0]) as prefill,
        serve("kv_consumer", [1, 2]) as decode,
        prefill.get_client() as p,
        decode.get_client() as d,
    ):
        peers = requests.get(f"{bootstrap}/query", timeout=10).json()
        prompt = "The capital of France is"
        p.completions.create(
            model=model,
            prompt=prompt,
            temperature=0,
            max_tokens=1,
            extra_body={
                "kv_transfer_params": {
                    "do_remote_decode": True,
                    "transfer_id": "gdn",
                }
            },
        )
        result = d.completions.create(
            model=model,
            prompt=prompt,
            temperature=0,
            max_tokens=8,
            extra_body={
                "kv_transfer_params": {
                    "do_remote_prefill": True,
                    "transfer_id": "gdn",
                    "remote_bootstrap_addr": bootstrap,
                    "remote_engine_id": peers["0"]["engine_id"],
                }
            },
        )
        assert "Paris" in result.choices[0].text
