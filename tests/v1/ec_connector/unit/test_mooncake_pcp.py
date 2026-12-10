# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
from transformers import Qwen2_5_VLConfig

from vllm.config import DeviceConfig, ModelConfig, ParallelConfig, VllmConfig
from vllm.config.ec_transfer import ECRole, ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig

pytestmark = pytest.mark.cpu_test


def _config(
    *,
    pcp_size: int,
    tp_size: int = 1,
    dp_rank: int = 0,
    ec_port: int = 19019,
    role: ECRole = "ec_consumer",
    model_config: ModelConfig | None = None,
) -> VllmConfig:
    model_kwargs = {"model_config": model_config} if model_config is not None else {}
    return VllmConfig(
        **model_kwargs,
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=pcp_size,
            tensor_parallel_size=tp_size,
            data_parallel_size=dp_rank + 1,
            data_parallel_rank=dp_rank,
            distributed_executor_backend="mp",
        ),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECMooncakeConnector",
            ec_role=role,
            ec_ip="127.0.0.1",
            ec_port=ec_port,
            ec_buffer_device="cpu",
            ec_buffer_size=256,
        ),
    )


@pytest.mark.parametrize(("pcp_size", "port"), [(1, 19021), (2, 19023)])
def test_consumer_control_address_offsets_by_replica(pcp_size, port):
    config = _config(pcp_size=pcp_size, tp_size=2, dp_rank=1)
    assert MooncakeECConfig.from_vllm_config(config).control_addr == (
        f"tcp://127.0.0.1:{port}"
    )


def test_consumer_control_port_range_includes_all_pcp_shards():
    config = _config(pcp_size=2, tp_size=2, dp_rank=1, ec_port=65529)
    with pytest.raises(ValueError, match=r"1\.\.65535"):
        MooncakeECConfig.from_vllm_config(config)

    config = _config(pcp_size=2, tp_size=2, dp_rank=1, ec_port=65528)
    assert MooncakeECConfig.from_vllm_config(config).control_port == 65532


@pytest.mark.parametrize("role", ["ec_producer", "ec_both"])
def test_producer_rejects_pcp(role, tmp_path):
    Qwen2_5_VLConfig(
        architectures=["Qwen2_5_VLForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), tokenizer_mode="skip")
    config = _config(pcp_size=2, role=role, model_config=model_config)
    with pytest.raises(ValueError, match="prefill_context_parallel_size=1"):
        MooncakeECConfig.from_vllm_config(config)
