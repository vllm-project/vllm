"""Synthetic, deterministic prefix-cache workloads.

STATUS: IMPLEMENTED. These are synthetic traces (not production telemetry).
They are designed to reproduce four qualitatively different access patterns
and to be fully reproducible from (name, seed, n_requests, capacity).
"""

from __future__ import annotations

import hashlib
import random
from typing import Callable

from kv_cache_opt.simulator import BlockKey, RequestSpec


def _h(tag: str) -> bytes:
    return hashlib.blake2b(tag.encode("utf-8"), digest_size=8).digest()


def _chain(tag: str, length: int, cost: float = 16.0) -> tuple[BlockKey, ...]:
    return tuple(
        BlockKey(
            parent=_h(f"{tag}/b{i}"),
            token_cost=cost,
            prefix_position=i,
            chain_length=length,
        )
        for i in range(length)
    )


def _with_body(prefix: tuple[BlockKey, ...], body: tuple[BlockKey, ...],
               label: str, rid: str) -> RequestSpec:
    # Re-index prefix_position across the full chain so the cost model sees
    # the real distance from the head of the matched prefix.
    full = list(prefix)
    offset = len(prefix)
    for k in body:
        full.append(
            BlockKey(k.parent, k.token_cost, k.prefix_position + offset,
                     max(k.chain_length, offset + len(body)))
        )
    return RequestSpec(request_id=rid, blocks=tuple(full), label=label)


def shared_system_prompt(seed: int, n: int, capacity: int) -> list[RequestSpec]:
    rng = random.Random(seed)
    sys_prefix = _chain("system-prompt-v3", 8, cost=24.0)
    out = []
    for i in range(n):
        # Seed changes body length, so repeated runs are not identical.
        body = _chain(f"user-{seed}-{i}", rng.randint(3, 5), cost=16.0)
        out.append(_with_body(sys_prefix, body, "shared", f"shared-{i}"))
    return out


def burst_scan(seed: int, n: int, capacity: int) -> list[RequestSpec]:
    warm = _chain("hot-shared-tenant", 8, cost=24.0)
    out: list[RequestSpec] = []
    warm_n = max(4, n // 5)
    for i in range(warm_n):
        out.append(_with_body(warm, _chain(f"warm-body-{i}", 2), "warm", f"w{i}"))
    scan_len = 10
    for i in range(warm_n, n - 4):
        out.append(RequestSpec(
            request_id=f"scan-{i}",
            blocks=_chain(f"scan-{seed}-{i}", scan_len, cost=16.0),
            label="scan",
        ))
    # Post-burst probes: did the shared prefix survive?
    for i in range(4):
        out.append(_with_body(warm, _chain(f"probe-{i}", 2), "probe", f"p{i}"))
    return out


def multi_session(seed: int, n: int, capacity: int) -> list[RequestSpec]:
    rng = random.Random(seed)
    sessions = 6
    prefixes = [_chain(f"session-{s}-prefix", 5, cost=20.0)
                for s in range(sessions)]
    out = []
    for i in range(n):
        # Skewed locality: two "hot" tenants dominate, which is typical for
        # multi-tenant agent workloads and makes retention policy matter.
        s = rng.choices(range(sessions), weights=[35, 35, 6, 6, 9, 9], k=1)[0]
        body = _chain(f"session-{s}-turn-{i}", rng.randint(3, 5))
        out.append(_with_body(prefixes[s], body, f"session-{s}", f"m{i}"))
    return out


def mixed_phase_shift(seed: int, n: int, capacity: int) -> list[RequestSpec]:
    phase_len = max(3, n // 3)
    shared = _chain("mixed-hot-prefix", 7, cost=24.0)
    out: list[RequestSpec] = []
    for i in range(n):
        phase = i // phase_len
        if phase == 0:
            out.append(_with_body(shared, _chain(f"p0-{i}", 3), "phase0", f"x{i}"))
        elif phase == 1:
            out.append(RequestSpec(
                request_id=f"x{i}",
                blocks=_chain(f"mixed-scan-{seed}-{i}", 9),
                label="phase1",
            ))
        else:
            out.append(_with_body(shared, _chain(f"p2-{i}", 3), "phase2", f"x{i}"))
    return out


WORKLOADS: dict[str, Callable[[int, int, int], list[RequestSpec]]] = {
    "shared": shared_system_prompt,
    "scan": burst_scan,
    "multi_session": multi_session,
    "mixed": mixed_phase_shift,
}


def generate(name: str, seed: int, n_requests: int, capacity: int) -> list[RequestSpec]:
    key = name.lower().strip()
    if key not in WORKLOADS:
        raise ValueError(f"unknown workload {name!r}; available: {sorted(WORKLOADS)}")
    return WORKLOADS[key](seed, n_requests, capacity)
