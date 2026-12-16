# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic policy experiment. NOT a GPU or vLLM engine benchmark."""

import argparse
import json
import math
from dataclasses import dataclass, field

from vllm.v1.core.sched.adaptive_prefill import AdaptivePrefillController


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, min(len(ordered) - 1, math.ceil(len(ordered) * p) - 1))]


@dataclass
class Request:
    name: str
    arrival: float
    prompt: int
    output: int
    computed: int = 0
    emitted: int = 0
    times: list[float] = field(default_factory=list)


def run(adaptive, scenario="mixed"):
    controller = AdaptivePrefillController() if adaptive else None
    requests = []
    if scenario != "short_only":
        requests += [Request(f"long-{i}", i * 0.05, 16384, 8) for i in range(4)]
    if scenario != "long_only":
        requests += [Request(f"short-{i}", 0.1 + i * 0.02, 16, 64) for i in range(32)]
    now = 0.0
    steps = 0
    while any(r.emitted < r.output for r in requests):
        steps += 1
        if steps > 200000:
            raise RuntimeError("Policy made no progress")
        active = [r for r in requests if r.arrival <= now and r.emitted < r.output]
        if not active:
            now = min(r.arrival for r in requests if r.arrival > now)
            continue
        decode = [r for r in active if r.computed == r.prompt]
        prefill = [r for r in active if r.computed < r.prompt]
        b = None
        if controller:
            b = controller.begin(now, len(decode), 8192, {r.name for r in prefill})
            prefill.sort(key=lambda r: controller.last_progress[r.name])
        actual = {r.name: 1 for r in decode}
        contexts = {}
        tokens_left = 8192 - len(decode)
        units = 0.0
        finishing = []
        for r in prefill:
            n = min(1024, r.prompt - r.computed, tokens_left)
            if b:
                n = b.limit(r.name, n, r.computed)
            if n <= 0:
                continue
            contexts[r.name] = r.computed
            actual[r.name] = n
            units += n * (1 + r.computed / 8192)
            if b:
                b.admit(r.name, n, r.computed)
            tokens_left -= n
            r.computed += n
            if r.computed == r.prompt:
                finishing.append(r)
        # Explicit synthetic device model, intentionally distinct from bootstrap.
        device_ms = 0.5 + 0.18 * len(decode) + 0.006 * units
        if controller:
            controller.commit(steps, b, actual, contexts, len(decode), now)
        now += device_ms / 1000
        for r in decode + finishing:
            r.emitted += 1
            r.times.append(now)
        if controller:
            controller.complete(steps, device_ms)
    gaps = [
        (b - a) * 1000
        for r in requests
        if r.name.startswith("short")
        for a, b in zip(r.times, r.times[1:])
    ]
    return {
        "scenario": scenario,
        "policy": "adaptive" if adaptive else "baseline",
        "evidence": "synthetic_policy_simulation_not_gpu",
        "synthetic_cost": (
            "0.5 + 0.18*decode_reqs + 0.006*context_weighted_prefill_tokens ms"
        ),
        "decode_gap_p99_ms": percentile(gaps, 0.99),
        "short_ttft_p95_ms": percentile(
            [
                (r.times[0] - r.arrival) * 1000
                for r in requests
                if r.name.startswith("short")
            ],
            0.95,
        ),
        "long_ttft_max_ms": max(
            (
                (r.times[0] - r.arrival) * 1000
                for r in requests
                if r.name.startswith("long")
            ),
            default=None,
        ),
        "output_tokens_per_s": sum(r.emitted for r in requests) / now,
        "all_prefills_completed": all(r.computed == r.prompt for r in requests),
        "steps": steps,
    }


def probe_after_drain(device_context_divisor: int) -> dict:
    """Measure fresh admission after learning from a synthetic long prompt."""
    controller = AdaptivePrefillController(target_ms=40, token_ms=0.03)
    now = 0.0
    prompt_tokens = 32768
    context = 0
    step = 0
    while True:
        decode = step == 0 or context == prompt_tokens
        request_id = "baseline" if step == 0 else "long"
        budget = controller.begin(
            now, int(decode), 2048, set() if decode else {request_id}
        )
        grant = 1 if decode else budget.limit(
            request_id, prompt_tokens - context, context
        )
        if grant <= 0:
            raise RuntimeError("Synthetic prompt made no progress")
        contexts = {} if decode else {request_id: context}
        if not decode:
            budget.admit(request_id, grant, context)
        controller.commit(
            step, budget, {request_id: grant}, contexts, int(decode), now
        )
        device_ms = 0.5
        if not decode:
            device_ms += 0.03 * grant * (1 + context / device_context_divisor)
        controller.complete(step, device_ms)
        now += device_ms / 1000
        if decode and context == prompt_tokens:
            break
        if not decode:
            context += grant
        step += 1

    budget = controller.begin(now, 0, 2048, {"fresh"})
    grant = budget.limit("fresh", prompt_tokens, 0)
    return {
        "evidence": "synthetic_policy_simulation_not_gpu",
        "device_context_divisor": device_context_divisor,
        "fresh_prefill_tokens": grant,
        "estimated_ms": round(controller.step_ms + grant * budget.token_ms, 2),
        "synthetic_ms": round(0.5 + grant * 0.03, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--after-drain", action="store_true",
        help="Compare fresh prefill grants under synthetic context-cost mismatch.",
    )
    args = parser.parse_args()
    if args.after_drain:
        results = [probe_after_drain(divisor) for divisor in (4096, 8192, 32768)]
    else:
        results = [
            run(policy, scenario)
            for scenario in ("short_only", "long_only", "mixed")
            for policy in (False, True)
        ]
    print(json.dumps(results, indent=2))
