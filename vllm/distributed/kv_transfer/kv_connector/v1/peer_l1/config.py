# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configure peer sharing."""

from typing import Any

import regex as re

from vllm.config import VllmConfig
from vllm.distributed.kv_events import ZmqEventPublisher


def validate_options(options: dict[str, Any]) -> None:
    if options:
        raise ValueError(
            "PeerL1Connector does not support the following options: "
            f"{', '.join(sorted(options))}."
        )


def kv_events_endpoint(config: VllmConfig) -> str:
    events = config.kv_events_config
    if not events or not events.enable_kv_cache_events or events.publisher != "zmq":
        raise ValueError(
            "PeerL1Connector requires --kv-events-config with "
            'enable_kv_cache_events=true and publisher="zmq".'
        )
    port = re.fullmatch(r"tcp://\*:([0-9]{1,5})", events.endpoint)
    index = config.parallel_config.data_parallel_index
    if not port or not 0 < int(port[1]) <= 65535 - index:
        raise ValueError(
            "PeerL1Connector requires a fixed --kv-events-config endpoint "
            "tcp://*:<port> with a valid port for each DP rank."
        )
    endpoint = ZmqEventPublisher.offset_endpoint_port(events.endpoint, index)
    assert endpoint is not None
    return endpoint.replace("*", "127.0.0.1")
