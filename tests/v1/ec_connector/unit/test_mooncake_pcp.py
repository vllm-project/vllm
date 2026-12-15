# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.config import DeviceConfig, ECTransferConfig, ParallelConfig, VllmConfig
from vllm.distributed.ec_transfer.ec_connector.mooncake.config import MooncakeECConfig

pytestmark = pytest.mark.cpu_test


def _consumer_config(
    *, pcp_size: int, tp_size: int, ec_port: int = 19019
) -> MooncakeECConfig:
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        parallel_config=ParallelConfig(
            prefill_context_parallel_size=pcp_size,
            tensor_parallel_size=tp_size,
            data_parallel_size=2,
            data_parallel_rank=1,
            distributed_executor_backend="mp",
        ),
        ec_transfer_config=ECTransferConfig(
            ec_connector="ECMooncakeConnector",
            ec_role="ec_consumer",
            ec_ip="127.0.0.1",
            ec_port=ec_port,
        ),
    )
    return MooncakeECConfig.from_vllm_config(config)


@pytest.mark.parametrize(
    ("pcp_size", "tp_size", "port"),
    [(1, 2, 19021), (2, 1, 19021), (2, 2, 19023)],
)
def test_second_replica_starts_after_all_consumer_shards(pcp_size, tp_size, port):
    config = _consumer_config(pcp_size=pcp_size, tp_size=tp_size)
    assert config.control_addr == f"tcp://127.0.0.1:{port}"


def test_consumer_control_port_range_includes_all_pcp_shards():
    with pytest.raises(ValueError, match=r"1\.\.65535"):
        _consumer_config(pcp_size=2, tp_size=2, ec_port=65529)

    config = _consumer_config(pcp_size=2, tp_size=2, ec_port=65528)
    assert config.control_port == 65532
