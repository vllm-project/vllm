# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache-aware ordering and chunk reservation, independent of cache mutation.

The scheduler supplies current, read-only hit estimates. Admission must repeat
the authoritative lookup: an estimate neither pins blocks nor promises a hit.
"""

from collections.abc import Callable, Iterable
from typing import Any


def remaining_work(request: Any, matched_tokens: int) -> int:
    if matched_tokens < 0:
        raise ValueError("matched_tokens must be non-negative")
    return max(1, request.num_tokens - matched_tokens)


def ordered_requests(
    requests: Iterable[Any], estimate: Callable[[Any], int]
) -> list[Any]:
    # Stable ties retain queue order when arrival timestamps are equal.
    return sorted(
        requests,
        key=lambda request: (
            remaining_work(request, estimate(request)),
            request.arrival_time,
        ),
    )


def reserve_for_shorter(
    current_work: int,
    waiting_work: Iterable[int],
    budget: int,
    alignment: int,
    available_slots: int,
) -> int:
    """Return the current chunk's budget after page-aligned short-job reserve.

    A lone long request keeps the full budget. Reserve at least one aligned
    chunk for its progress. A request that cannot fit does not cause an invalid
    sub-page chunk. The caller excludes loading/blocked and already running jobs.
    """
    if alignment <= 0 or budget < 0 or current_work <= 0:
        raise ValueError("invalid prefill budget or alignment")
    if budget < 2 * alignment or available_slots <= 0:
        return budget
    reserved = 0
    for selected, work in enumerate(sorted(waiting_work), start=1):
        if work <= 0:
            raise ValueError("waiting work must be positive")
        charge = (work + alignment - 1) // alignment * alignment
        if work >= current_work or reserved + charge > budget - alignment:
            break
        reserved += charge
        if selected == available_slots:
            break
    if not reserved:
        return budget
    return (budget - reserved) // alignment * alignment


def _simple_cpu_manager(connector: Any) -> Any:
    if connector is None:
        return None
    manager = getattr(connector, "scheduler_manager", None)
    if manager is not None and hasattr(manager, "preview_num_matched_tokens"):
        return manager
    matches = [
        found
        for child in getattr(connector, "_connectors", ())
        if (found := _simple_cpu_manager(child)) is not None
    ]
    if len(matches) > 1:
        raise ValueError("SPF preview supports exactly one SimpleCPU store")
    return matches[0] if matches else None


def refresh_prefill_order(scheduler: Any) -> None:
    """Refresh estimates without allocating, pinning, or submitting KV work."""
    manager = _simple_cpu_manager(scheduler.connector)
    if manager is None:
        raise ValueError("Experimental SPF requires SimpleCPU read-only preview")
    cache = scheduler.kv_cache_manager
    estimates = {}
    for queue in (scheduler.kv_holding_waiting, scheduler.waiting):
        ready, blocked = [], []
        for request in queue:
            if request.status.name not in ("WAITING", "PREEMPTED"):
                blocked.append(request)
                continue
            matched = request.num_computed_tokens
            if not matched and cache.prefix_cache_lookup_enabled(request):
                # Avoid the public lookup's optional BlockStored event emission.
                _, local, _ = cache.coordinator.find_longest_cache_hit(
                    request.block_hashes, request.get_max_cache_hit_length()
                )
                aligned = local - local % manager.block_size
                external = manager.preview_num_matched_tokens(request, aligned)
                matched = max(local, aligned + external)
            estimates[request.request_id] = remaining_work(request, matched)
            ready.append(request)
        ready.sort(key=lambda req: (estimates[req.request_id], req.arrival_time))
        # Never combine these two queues: existing KV holders retain precedence.
        queue.clear()
        queue.extend(ready + blocked)
    scheduler._spf_work = estimates


def running_chunk_budget(scheduler: Any, request: Any, budget: int) -> int:
    remaining = request.num_tokens - request.num_computed_tokens
    if request.num_computed_tokens >= request.num_prompt_tokens or budget <= 0:
        return budget
    available = (
        scheduler.max_num_active_reqs
        - len(scheduler.running)
        - scheduler.num_waiting_for_streaming_input
    )
    work = [
        scheduler._spf_work[req.request_id]
        for queue in (scheduler.kv_holding_waiting, scheduler.waiting)
        for req in queue
        if req.request_id in scheduler._spf_work
        and req.status.name in ("WAITING", "PREEMPTED")
    ]
    return reserve_for_shorter(remaining, work, budget, scheduler.block_size, available)
