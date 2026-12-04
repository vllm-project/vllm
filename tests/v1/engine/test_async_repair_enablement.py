# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Production enablement of kv_load_failure_policy='repair' under async scheduling.

The startup refusal was removed once the engine batch-queue step learned the
repair-only step shape (vllm.v1.core.sched.output.repair_only_step): a
repair-only step rides the no-sampling branch and its verdicts reach
scheduler.update_from_output, so the supported combination is the plain
production AsyncScheduler with both async flags -- async_scheduling and an
async KV load (load_async) -- and no harness permission subclass.

Unsupported modes keep their init refusals: pipeline_parallel_size>1,
data_parallel_size>1, context parallelism and multi-group KV caches.
"""

import pytest
import torch

from tests.v1.core.test_scheduler_repair_async_schedule_ahead import (
    CLAIM,
    PROMPT,
    _vllm_config,
)
from tests.v1.core.test_scheduler_repair_budget import admit_async_external_hit
from tests.v1.kv_connector.unit.utils import (
    create_request,
    create_scheduler,
    make_kv_cache_group,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_plain_production_scheduler_admits_repair_with_both_async_flags():
    """No permission subclass: the production AsyncScheduler admits the repair
    policy with async_scheduling and an async KV load (load_async)."""
    scheduler = create_scheduler(_vllm_config("repair"))
    assert type(scheduler) is AsyncScheduler
    assert scheduler.repair_kv_load_failures is True
    assert scheduler.scheduler_config.async_scheduling is True
    # The experiment-only gate the refusal used is gone entirely.
    assert not hasattr(Scheduler, "REPAIR_ASYNC_SCHEDULING_PERMISSION")
    # The second async flag: the external load is admitted asynchronously --
    # the request parks on its claim blocks (WAITING_FOR_REMOTE_KVS) instead of
    # being scheduled with tokens in this step.
    damaged = create_request(num_tokens=PROMPT, common_prefix_len=CLAIM)
    admit_async_external_hit(scheduler, damaged, CLAIM)
    scheduler.add_request(damaged)
    out = scheduler.schedule()
    assert damaged.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert damaged.request_id not in out.num_scheduled_tokens
    assert damaged.num_computed_tokens == CLAIM


@pytest.mark.parametrize(
    ("attr", "value", "match"),
    [
        ("pipeline_parallel_size", 2, "pipeline_parallel_size=1"),
        ("data_parallel_size", 2, "data_parallel_size=1"),
        ("decode_context_parallel_size", 2, "context parallelism"),
    ],
)
def test_unsupported_parallel_layouts_still_refused_under_async(attr, value, match):
    """Removing the async refusal must not open the layouts the repair path
    cannot serve; each keeps its init refusal."""
    config = _vllm_config("repair")
    setattr(config.parallel_config, attr, value)
    with pytest.raises(RuntimeError, match=match):
        create_scheduler(config)


def test_multi_group_kv_cache_still_refused_under_async():
    """The single-KV-cache-group scope is independent of the async refusal."""
    config = _vllm_config("repair")
    block_size = config.cache_config.block_size
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    two_groups = KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(["layers.0-7"], spec),
            make_kv_cache_group(["layers.8-15"], spec),
        ],
    )
    with pytest.raises(RuntimeError, match="single KV cache group"):
        create_scheduler(config, kv_cache_config=two_groups)
