# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""shortest_prefill_first: admission share when the estimate reserve is empty."""

import importlib.util
import socket
import uuid

import pytest

from tests.v1.kv_connector.unit.utils import create_request, create_scheduler
from vllm.config import (
    CacheConfig,
    DeviceConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.platforms import current_platform
from vllm.v1.outputs import ModelRunnerOutput

mori_available = importlib.util.find_spec("mori") is not None
# A P/D producer connector: cold requests have no prefill estimate.
pytestmark = pytest.mark.skipif(
    not (current_platform.is_rocm() and mori_available),
    reason="MoRIIOs are only available on ROCm with aiter package installed",
)

BLOCK, BUDGET = 16, 64


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _prefill_scheduler(max_num_seqs=16):
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=BUDGET,
            max_model_len=10000,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            policy="shortest_prefill_first",
            cache_aware_prefill_admission=True,
        ),
        model_config=ModelConfig(
            model="facebook/opt-125m", trust_remote_code=True, dtype="bfloat16", seed=42
        ),
        cache_config=CacheConfig(
            block_size=BLOCK,
            gpu_memory_utilization=0.9,
            cache_dtype="auto",
            enable_prefix_caching=True,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector="MoRIIOConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "read_mode": False,
                "backend": "xgmi",
                "host_ip": "127.0.0.1",
                "notify_port": _free_port(),
                "handshake_port": _free_port(),
            },
        ),
        device_config=DeviceConfig("cpu"),
    )
    return create_scheduler(config, num_blocks=2000)


def _prefill_leg(num_tokens: int):
    request = create_request(
        num_tokens=num_tokens, do_remote_decode=True, block_size=BLOCK
    )
    address = "host:127.0.0.1,handshake:5000,notify:5001"
    request.request_id = (
        f"cmpl-___prefill_addr_{address}___decode_addr_{address}_"
        f"{uuid.uuid4().hex}-0-aa"
    )
    request.kv_transfer_params.update(
        transfer_id="tx-" + uuid.uuid4().hex,
        remote_host="127.0.0.1",
        remote_port=5000,
        remote_notify_port=5001,
        remote_handshake_port=5000,
        remote_block_ids=None,
        remote_engine_id="decode",
    )
    return request


def _step(scheduler):
    output = scheduler.schedule()
    request_ids = list(output.num_scheduled_tokens)
    sampled = [
        [0]
        if scheduler.requests[request_id].num_computed_tokens
        >= scheduler.requests[request_id].num_prompt_tokens
        else []
        for request_id in request_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=request_ids,
            req_id_to_index={r: i for i, r in enumerate(request_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=None,
        ),
    )
    return output


def _run(scheduler):
    long_request = _prefill_leg(10 * BUDGET)
    scheduler.add_request(long_request)
    assert _step(scheduler).num_scheduled_tokens[long_request.request_id] == BUDGET
    shorts = [_prefill_leg(BLOCK) for _ in range(2)]
    for request in shorts:
        scheduler.add_request(request)
    steps = []
    for _ in range(3):
        output = _step(scheduler)
        steps.append(
            (
                output.num_scheduled_tokens.get(long_request.request_id, 0),
                [output.num_scheduled_tokens.get(r.request_id, 0) for r in shorts],
            )
        )
    return steps


def test_default_long_prefill_takes_every_step(monkeypatch):
    monkeypatch.delenv("VLLM_PREFILL_ADMISSION_SHARE", raising=False)
    steps = _run(_prefill_scheduler())
    assert steps == [(BUDGET, [0, 0])] * 3


def test_admission_share_admits_waiting_requests(monkeypatch):
    monkeypatch.setenv("VLLM_PREFILL_ADMISSION_SHARE", "0.5")
    steps = _run(_prefill_scheduler())
    assert steps[0] == (BUDGET // 2, [BLOCK, BLOCK])
    # Nothing waits any more: the long prefill gets full steps again.
    assert steps[1:] == [(BUDGET, [0, 0])] * 2


def test_full_request_slots_leave_budget_for_running_prefill(monkeypatch):
    monkeypatch.setenv("VLLM_PREFILL_ADMISSION_SHARE", "0.5")
    scheduler = _prefill_scheduler(max_num_seqs=1)
    try:
        # Waiting requests cannot use any reserved tokens until a slot opens.
        assert _run(scheduler) == [(BUDGET, [0, 0])] * 3
    finally:
        scheduler.shutdown()
