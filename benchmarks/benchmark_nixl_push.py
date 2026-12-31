# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Profile the NIXL push writer with one GPU each for prefill and decode.

CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.benchmark_nixl_push \
    --model Qwen/Qwen3-0.6B --concurrency 1 4 8 16
"""

import argparse
import os
from contextlib import contextmanager, nullcontext
from itertools import count
from time import perf_counter, perf_counter_ns
from unittest.mock import patch

import numpy as np


@contextmanager
def profile_writer(worker):
    """Observe a single producer in process, with one WRITE per request."""
    inbox = worker._finished_blocks_inbox
    put = inbox.put
    take = inbox.get_nowait
    submit = worker._xfer_blocks
    poll = worker.nixl_wrapper.check_xfer_state
    telemetry = worker._try_get_xfer_telemetry
    queued = {}
    taken = {}
    posted = {}
    first_poll = {}
    samples = []
    submit_ns = 0

    def enqueue(item):
        queued[item[0]] = perf_counter_ns()
        put(item)

    def dequeue():
        item = take()
        # The writer checks the request under the transfer lock after dequeue.
        taken[item[0]] = perf_counter_ns(), submit_ns
        return item

    def write(**kwargs):
        nonlocal submit_ns
        start = perf_counter_ns()
        handle = submit(**kwargs)
        end = perf_counter_ns()
        rid = kwargs["request_id"]
        # The same thread dequeues and submits, so the delta covers other WRITEs.
        ready, previous_ns = taken.pop(rid)
        times = (queued.pop(rid), ready, start, end)
        posted[handle] = times, submit_ns - previous_ns
        submit_ns += end - start
        return handle

    def check(handle):
        if handle not in first_poll:
            first_poll[handle] = perf_counter_ns()
        return poll(handle)

    def complete(handle):
        # The engine reads telemetry immediately after observing DONE.
        done = perf_counter_ns()
        data = telemetry(handle)
        post_us = data.postDuration if data is not None else None
        times, other_ns = posted.pop(handle)
        samples.append(((*times, first_poll.pop(handle), done), other_ns, post_us))
        return data

    with (
        patch.object(inbox, "put", enqueue),
        patch.object(inbox, "get_nowait", dequeue),
        patch.object(worker, "_xfer_blocks", write),
        patch.object(worker.nixl_wrapper, "check_xfer_state", check),
        patch.object(worker, "_try_get_xfer_telemetry", complete),
    ):
        yield samples


def report(n, elapsed, samples, iters):
    total = n * iters
    print(
        f"concurrency={n} requests={total} requests/s={total / elapsed:.2f}", flush=True
    )
    if samples is None:
        return
    if len(samples) != total:
        raise RuntimeError(f"Expected {total} WRITEs, observed {len(samples)}")
    times, other_ns, post_us = zip(*samples)
    durations_us = np.diff(times, axis=1).T / 1000
    stages = (
        "queue",
        "dequeue to submit",
        "submit",
        "return to first poll",
        "first poll to DONE",
    )
    metrics = dict(zip(stages, durations_us))
    metrics["observed completion"] = (
        metrics["return to first poll"] + metrics["first poll to DONE"]
    )
    if None not in post_us:
        metrics["NIXL post"] = post_us
    for stage, values in metrics.items():
        p50, p95 = np.percentile(values, [50, 95])
        print(f"  {stage:20} p50={p50:9.2f} us  p95={p95:9.2f} us", flush=True)
    gap_us = metrics["dequeue to submit"].sum()
    if gap_us:
        share = sum(other_ns) / 1000 / gap_us
        print(f"  Other WRITEs occupied {share:.1%} of total dequeue-to-submit time.")


def run(rank, args, devices, ports, barrier):
    producer = rank == 0
    os.environ.update(
        CUDA_VISIBLE_DEVICES=devices[rank],
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1",
        VLLM_NIXL_SIDE_CHANNEL_PORT=str(ports[rank]),
    )
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group

    llm = LLM(
        model=args.model,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=max(args.concurrency),
        max_model_len=args.input_len + args.output_len,
        max_num_batched_tokens=max(
            args.input_len * max(args.concurrency), args.input_len + args.output_len
        ),
        kv_cache_memory_bytes=1 << 30,
        gpu_memory_utilization=0.15,
        kv_transfer_config=KVTransferConfig(
            kv_connector="NixlPushConnector",
            kv_role="kv_producer" if producer else "kv_consumer",
            engine_id="prefill" if producer else "decode",
        ),
    )
    engine = llm.llm_engine
    scheduler = engine.engine_core.engine_core.scheduler
    output_len = 1 if producer else args.output_len
    ids = count()
    prompts = [
        [100 + (17 * j + 31 * i) % 2000 for j in range(args.input_len)]
        for i in range(max(args.concurrency))
    ]

    def batch(n):
        barrier.wait()
        start = perf_counter()
        for tokens in prompts[:n]:
            req = f"push-{next(ids)}"
            params = {
                "do_remote_decode": producer,
                "do_remote_prefill": not producer,
                "transfer_id": req,
            }
            if not producer:
                params.update(
                    remote_host="127.0.0.1",
                    remote_port=ports[0],
                    remote_engine_id="prefill",
                    remote_request_id=req,
                    tp_size=1,
                    pp_size=1,
                )
            engine.add_request(
                req,
                {"prompt_token_ids": tokens},
                SamplingParams(
                    temperature=0,
                    max_tokens=output_len,
                    ignore_eos=True,
                    extra_args={"kv_transfer_params": params},
                ),
            )

        finished = 0
        # Prefill may return its token before the writer has posted its KV.
        while finished < n or scheduler.has_requests():
            for out in engine.step():
                if out.finished:
                    if len(out.outputs[0].token_ids) != output_len:
                        raise RuntimeError(f"Unexpected length for {out.request_id}")
                    finished += 1
            if perf_counter() - start > 120:
                raise TimeoutError(f"Rank {rank} finished {finished}/{n} requests")
        barrier.wait()
        return perf_counter() - start

    try:
        for n in args.concurrency:
            batch(n)
            profile = producer and not args.no_profile
            worker = get_kv_transfer_group().connector_worker
            with profile_writer(worker) if profile else nullcontext() as samples:
                elapsed = sum(batch(n) for _ in range(args.iters))
            if producer:
                report(n, elapsed, samples, args.iters)
    finally:
        engine.engine_core.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--input-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=8)
    parser.add_argument(
        "--iters",
        type=int,
        default=10,
        help="Measured batches per concurrency level after one warmup batch.",
    )
    parser.add_argument(
        "--no-profile", action="store_true", help="Measure throughput without probes."
    )
    args = parser.parse_args()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(devices) != 2 or devices[0] == devices[1]:
        parser.error("Select two different GPUs with CUDA_VISIBLE_DEVICES")
    if min(*args.concurrency, args.input_len, args.output_len, args.iters) < 1:
        parser.error("Concurrency, token lengths and iterations must be positive")

    import torch.multiprocessing as mp

    from vllm.utils.network_utils import get_open_ports_list

    barrier = mp.get_context("spawn").Barrier(2, timeout=300)
    mp.spawn(run, args=(args, devices, get_open_ports_list(2), barrier), nprocs=2)
