# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse in-flight prefill reservation: resident pages are bounded globally."""

from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import HiSparseResidentManager


def _scheduler(
    num_prefills: int, hisparse: bool, resident: int = 400, total: int = 700
):
    manager = object.__new__(HiSparseResidentManager)
    manager.max_admission_blocks_per_request = 512
    return SimpleNamespace(
        kv_cache_config=SimpleNamespace(
            hisparse_host_num_blocks=1 if hisparse else None
        ),
        kv_cache_manager=SimpleNamespace(
            coordinator=SimpleNamespace(single_type_managers=[manager])
        ),
        _parked_reserved_blocks=0,
        _inflight_prefills={object() for _ in range(num_prefills)},
        _request_remaining_blocks=lambda request: total,
        _request_remaining_resident_blocks=lambda request: {0: resident},
    )


def test_resident_reservation_is_capped_across_prefills():
    """30 prefills each needing 400 resident of 700 blocks: the non-resident part
    adds up, the resident part is capped once at the admission cap."""
    scheduler = _scheduler(30, hisparse=True)
    reserved = Scheduler._inflight_prefill_reserved_blocks(scheduler)
    assert reserved == 30 * 300 + 512  # not 30 * 700


def test_resident_reservation_below_the_cap_is_unchanged():
    scheduler = _scheduler(1, hisparse=True)
    assert Scheduler._inflight_prefill_reserved_blocks(scheduler) == 700


def test_non_hisparse_reservation_is_unchanged():
    scheduler = _scheduler(30, hisparse=False)
    assert Scheduler._inflight_prefill_reserved_blocks(scheduler) == 30 * 700
