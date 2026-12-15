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
) -> MooncakeECConfig:
    model_kwargs = {"model_config": model_config} if model_config is not None else {}
    config = VllmConfig(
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
        ),
    )
    return MooncakeECConfig.from_vllm_config(config)


@pytest.mark.parametrize(
    ("pcp_size", "tp_size", "dp_rank", "ports"),
    [
        (1, 2, 1, [19021, 19022]),
        (2, 1, 0, [19019, 19020]),
        (2, 2, 0, [19019, 19020, 19021, 19022]),
        (2, 2, 1, [19023, 19024, 19025, 19026]),
    ],
)
def test_consumer_shard_ports(pcp_size, tp_size, dp_rank, ports):
    config = _config(pcp_size=pcp_size, tp_size=tp_size, dp_rank=dp_rank)
    assert config.control_addr == f"tcp://127.0.0.1:{ports[0]}"
    assert [
        config.shard_port(pcp, tp) for pcp in range(pcp_size) for tp in range(tp_size)
    ] == ports


def test_consumer_control_port_range_includes_all_pcp_shards():
    with pytest.raises(ValueError, match=r"1\.\.65535"):
        _config(pcp_size=2, tp_size=2, dp_rank=1, ec_port=65529)

    config = _config(pcp_size=2, tp_size=2, dp_rank=1, ec_port=65528)
    assert config.shard_port(1, 1) == 65535


@pytest.mark.parametrize("role", ["ec_producer", "ec_both"])
def test_producer_rejects_pcp(role, tmp_path):
    Qwen2_5_VLConfig(
        architectures=["Qwen2_5_VLForConditionalGeneration"]
    ).save_pretrained(tmp_path)
    model_config = ModelConfig(model=str(tmp_path), tokenizer_mode="skip")
    with pytest.raises(ValueError, match="prefill_context_parallel_size=1"):
        _config(pcp_size=2, role=role, model_config=model_config)
