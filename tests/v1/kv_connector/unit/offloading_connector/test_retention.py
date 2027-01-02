# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV hints of requests that go through the engine scheduler and the
OffloadingConnector to the CPU tier. There is no worker: every reported job
completes in its step."""

from itertools import count

import pytest
import torch

from tests.v1.core.utils import full_layer, new_kv_cache_group
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_scheduler,
    create_vllm_config,
)
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.request import Request

BS = 4  # tokens per block, and per offloaded chunk
MAX_STEPS = 20
_REQUEST_IDS = count()


@pytest.fixture
def scheduler():
    """An engine scheduler with room for four chunks in the CPU tier."""
    init_none_hash(sha256)
    vllm_config = create_vllm_config(block_size=BS, max_num_batched_tokens=4096)
    vllm_config.scheduler_config.async_scheduling = False
    attention = AttentionSpec(
        block_size=BS, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    vllm_config.kv_transfer_config = KVTransferConfig(
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 4 * CPUOffloadingSpec.BLOCK_SIZE_ALIGNMENT,
            "store_threshold": 2,
        },
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["layer"], full_layer(attention))],
    )
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    yield scheduler
    scheduler.shutdown()


def _serve(scheduler: Scheduler, token: int, *actions: KvHintAction) -> int:
    """Serve a prompt of two chunks of `token`; return its cached tokens."""
    request_id = f"req-{next(_REQUEST_IDS)}"
    request = Request(
        request_id=request_id,
        prompt_token_ids=[token] * (2 * BS + 1),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BS, sha256),
        kv_hints=KvHintsEnvelope("0.1", request_id, list(actions)),
    )
    scheduler.add_request(request)
    cached = 0
    for _ in range(MAX_STEPS):
        output = scheduler.schedule()
        if output.scheduled_new_reqs:
            cached = output.scheduled_new_reqs[0].num_computed_tokens
        meta = output.kv_connector_metadata
        assert isinstance(meta, OffloadingConnectorMetadata)
        jobs = set(meta.load_jobs) | set(meta.store_jobs)
        loaded = {event.req_id for event in meta.load_jobs.values() if not event.sync}
        scheduler.update_from_output(
            output,
            create_model_runner_output(
                [request] if output.scheduled_new_reqs else [],
                finished_recving=loaded or None,
                kv_connector_worker_meta=OffloadingWorkerMetadata(
                    completed_jobs=dict.fromkeys(jobs, 1)
                ),
            ),
        )
        if not scheduler.has_requests():
            break
    assert request.is_finished()
    # The next request must find its prefix in the CPU tier.
    assert scheduler.reset_prefix_cache()
    return cached


@pytest.mark.cpu_test
@pytest.mark.parametrize("retain", [False, True])
def test_retain_on_a_first_turn_covers_the_chunks_of_the_next(scheduler, retain):
    """With a store_threshold of 2 the tier stores a prompt on its second turn,
    after the request with the hint has finished."""
    hint = KvHintAction("a", "cpu.retain", "1.0", {"lease_id": "session"})
    assert _serve(scheduler, 1, *([hint] if retain else [])) == 0
    assert _serve(scheduler, 1) == 0

    # The chunks of two other prompts do not fit next to these.
    for token in (2, 2, 3, 3):
        assert _serve(scheduler, token) == 0
    assert _serve(scheduler, 1) == (2 * BS if retain else 0)
