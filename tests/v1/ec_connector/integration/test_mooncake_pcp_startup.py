# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm import SamplingParams
from vllm.config import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.control import ControlClient
from vllm.utils.network_utils import get_open_port


@pytest.mark.distributed(num_gpus=2)
def test_mooncake_consumer_starts_with_two_pcp_shards(vllm_runner, monkeypatch):
    monkeypatch.setenv("MC_FORCE_TCP", "1")
    port = get_open_port()
    config = ECTransferConfig(
        ec_connector="ECMooncakeConnector",
        ec_role="ec_consumer",
        ec_ip="127.0.0.1",
        ec_port=port,
        ec_buffer_device="cpu",
        ec_buffer_size=1 << 20,
        ec_connector_extra_config={"mooncake_protocol": "tcp"},
    )
    with vllm_runner(
        "vllm/tiny-random-DeepseekV2ForCausalLM",
        revision="c0146ef3550ef77c6520211184cf41184b92346a",
        prefill_context_parallel_size=2,
        distributed_executor_backend="mp",
        dtype="bfloat16",
        enforce_eager=True,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=1,
        enable_prefix_caching=False,
        ec_transfer_config=config,
    ) as runner:
        addresses = [f"tcp://127.0.0.1:{port + rank}" for rank in range(2)]
        client = ControlClient(2000)
        try:
            for addr in addresses:
                assert client.discover_shards(addr) == addresses
        finally:
            client.close()
        results = runner.llm.generate(
            ["The capital of France is"],
            SamplingParams(temperature=0, max_tokens=1),
            use_tqdm=False,
        )
        assert len(results[0].outputs[0].token_ids) == 1
