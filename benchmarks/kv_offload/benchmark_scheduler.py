# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay evenly spaced and bursty short prefills during steady decode.

Run from a checkout with the test dependencies and facebook/opt-125m config:
    python -m benchmarks.kv_offload.benchmark_scheduler

Each trace admits 256 unique 128-token prompts over 1024 scheduler steps
alongside 16 decoders. Measure add_request + schedule + update_from_output
on the host. The synthetic worker acknowledges stores immediately. There
is no model forward, KV copy or overlap. Step times do not measure TTFT or ITL.
"""

import gc
import random
from math import ceil
from statistics import mean, median
from time import perf_counter_ns

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.config import set_current_vllm_config
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
)
from vllm.v1.kv_offload.base import GPULoadStoreSpec

STEPS = 1024
DECODERS = 16
PROMPT_LEN = 128
BLOCK_SIZE = 16


def replay(mode: str, burst: int) -> tuple[float, float, float]:
    policy = (
        {"store_trigger": "on_preemption"}
        if mode == "idle"
        else {"offload_prompt_only": True}
    )
    config = create_vllm_config(
        max_num_seqs=64,
        max_num_batched_tokens=2048,
        max_model_len=2048,
        block_size=BLOCK_SIZE,
        kv_connector="OffloadingConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "cpu_bytes_to_use": 8 << 20,
            "access_mode": "write",
            "blocks_per_chunk": 1,
            **policy,
        },
    )
    if mode == "off":
        config.kv_transfer_config = None
    config.scheduler_config.async_scheduling = True
    with set_current_vllm_config(config):
        scheduler = create_scheduler(config, num_blocks=4096)

    step_us = []
    arrival_schedule_us = []
    try:
        decoders = [
            create_request(i + 1, PROMPT_LEN, max_tokens=STEPS + 6)
            for i in range(DECODERS)
        ]
        shorts = [
            create_request(DECODERS + 1 + i, PROMPT_LEN, max_tokens=1)
            for i in range(STEPS // 4)
        ]
        for req in decoders:
            scheduler.add_request(req)

        # Prefill the decoders and enter steady decode before timing.
        offset = 0
        for tick in range(-4, STEPS):
            arrivals = []
            if tick >= 0 and tick % (4 * burst) == 0:
                arrivals = shorts[offset : offset + burst]
                offset += burst

            start = perf_counter_ns()
            for req in arrivals:
                scheduler.add_request(req)
            added = perf_counter_ns()
            output = scheduler.schedule()
            scheduled = perf_counter_ns()

            tokens = output.num_scheduled_tokens
            assert not output.preempted_req_ids
            assert len(tokens) == DECODERS + len(arrivals)
            if tick >= 0:
                assert all(tokens[r.request_id] == 1 for r in decoders)
                assert all(tokens[r.request_id] == PROMPT_LEN for r in arrivals)

            meta = output.kv_connector_metadata
            assert meta is None or isinstance(meta, OffloadingConnectorMetadata)
            assert (meta is None) == (mode == "off")
            assert meta is None or not meta.load_jobs
            jobs = meta.store_jobs if meta is not None else {}
            blocks = 0
            for job in jobs.values():
                assert isinstance(job.src_spec, GPULoadStoreSpec)
                blocks += len(job.src_spec.block_ids)
            prompts = DECODERS if tick == -4 else len(arrivals)
            expected = prompts * (PROMPT_LEN // BLOCK_SIZE) if mode == "write" else 0
            assert blocks == expected, (mode, tick, blocks, expected)

            worker_meta = (
                OffloadingWorkerMetadata(completed_jobs={job: 1 for job in jobs})
                if meta is not None
                else None
            )
            result = create_model_runner_output(
                [scheduler.requests[key] for key in tokens],
                token_id=91,
                kv_connector_worker_meta=worker_meta,
            )
            before_update = perf_counter_ns()
            scheduler.update_from_output(output, result)
            updated = perf_counter_ns()
            if tick >= 0:
                step_us.append((scheduled - start + updated - before_update) / 1000)
                if arrivals:
                    arrival_schedule_us.append((scheduled - added) / 1000)
        assert offset == len(shorts)
    finally:
        scheduler.shutdown()

    p99 = sorted(step_us)[ceil(0.99 * STEPS) - 1]
    return mean(step_us), p99, median(arrival_schedule_us)


def main() -> None:
    cases = [(mode, size) for mode in ("off", "idle", "write") for size in (1, 8)]
    results = {case: [] for case in cases}
    print("round mode burst step_mean_us step_p99_us arrival_schedule_p50_us")
    for run in range(9):
        random.Random(731 + run).shuffle(cases)
        for case in cases:
            gc.collect()
            values = replay(*case)
            if run:  # Discard one complete warmup round.
                results[case].append(values)
                print(run, *case, *(f"{value:.1f}" for value in values))

    for case, samples in results.items():
        print("median", *case, *(f"{median(col):.1f}" for col in zip(*samples)))


if __name__ == "__main__":
    main()
