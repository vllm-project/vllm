# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reproduce scheduler RPC overflow with synthetic long-context admissions.

Run in a Linux vLLM environment with at least 65 MiB free in /dev/shm:
    python -m benchmarks.benchmark_scheduler_rpc

The two chunk sizes match the comparison in RFC #72875. No model or GPU is
needed. The packed block tables model the wire format proposed in #72882.
"""

import pickle
from dataclasses import replace

import numpy as np
import zmq

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.token_buffer import TokenBuffer

MIB = 1024**2
WORKLOADS = ((100_000, 32), (100_000, 64), (32_000, 128))
CHUNK_SIZES_MIB = (16, 64)
TIMEOUT = 5


def make_output(num_tokens: int, batch_size: int) -> SchedulerOutput:
    # Approximate the DeepSeek-V4.1 layout from #64260: one MLA group,
    # eight sliding-window groups with four live blocks each, and one
    # circular buffer. Zero is the null block ID.
    mla_blocks = (num_tokens + 127) // 128
    swa_blocks = (num_tokens + 31) // 32
    block_ids_per_request = mla_blocks + 8 * 4 + 1
    prefix = TokenBuffer(range(1, num_tokens))
    output = SchedulerOutput.make_empty()
    for index in range(batch_size):
        prompt = TokenBuffer(prefix)
        prompt.append(index)
        first_block_id = 1 + index * block_ids_per_request
        mla = list(range(first_block_id, first_block_id + mla_blocks))
        swa_start = first_block_id + mla_blocks
        swa = tuple(
            [0] * (swa_blocks - 4) + list(range(start, start + 4))
            for start in range(swa_start, swa_start + 8 * 4, 4)
        )
        circular = [swa_start + 8 * 4]
        req_id = f"req-{index}"
        output.scheduled_new_reqs.append(
            NewRequestData(
                req_id=req_id,
                prompt_token_ids=prompt,
                prefill_token_ids=prompt,  # A fresh request shares these IDs.
                mm_features=[],
                sampling_params=None,
                pooling_params=None,
                block_ids=(mla, *swa, circular),
                num_computed_tokens=num_tokens - 1,
                lora_request=None,
            )
        )
        output.num_scheduled_tokens[req_id] = 1
    output.total_num_scheduled_tokens = batch_size
    return output


def packed_blocks(block_ids: tuple[list[int], ...]) -> tuple[np.ndarray, ...]:
    # The draft uses read-only int32 NumPy views on one immutable backing buffer.
    backing = np.concatenate(block_ids, dtype=np.int32).tobytes()
    ids = np.frombuffer(backing, dtype=np.int32)
    return tuple(np.split(ids, np.cumsum([len(group) for group in block_ids[:-1]])))


def send_and_check(rpc: tuple, chunk_size_mib: int) -> str:
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunks=1,
        max_chunk_bytes=chunk_size_mib * MIB,
    )
    try:
        reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
        try:
            writer.local_socket.setsockopt(zmq.RCVTIMEO, TIMEOUT * 1000)
            reader.local_socket.setsockopt(zmq.RCVTIMEO, TIMEOUT * 1000)
            writer.wait_until_ready()
            reader.wait_until_ready()
            writer.enqueue(rpc, timeout=TIMEOUT)
            with writer.buffer.get_data(0) as slot:
                path = "ZMQ" if slot[0] == 1 else "SHM"
            received = reader.dequeue(timeout=TIMEOUT)
            assert received[:2] == rpc[:2] and received[3:] == rpc[3:]
            sent_output, received_output = rpc[2][0], received[2][0]
            assert (
                received_output.num_scheduled_tokens == sent_output.num_scheduled_tokens
            )
            for sent, decoded in zip(
                sent_output.scheduled_new_reqs,
                received_output.scheduled_new_reqs,
                strict=True,
            ):
                assert decoded.req_id == sent.req_id
                assert decoded.prompt_token_ids == sent.prompt_token_ids
                assert decoded.prefill_token_ids is decoded.prompt_token_ids
                for before, after in zip(
                    sent.block_ids, decoded.block_ids, strict=True
                ):
                    np.testing.assert_array_equal(after, before)
            return path
        finally:
            reader.shutdown()
    finally:
        writer.shutdown()


def main() -> None:
    print(
        f"{'Tokens':>7} {'Batch':>5} {'Payload':<14} {'Pickle MiB':>10} "
        f"{'16 MiB':>8} {'64 MiB':>8}"
    )
    for num_tokens, batch_size in WORKLOADS:
        output = make_output(num_tokens, batch_size)
        for label, encode_blocks in (
            ("tokens only", lambda _: ()),
            ("block ID lists", lambda ids: ids),
            ("int32 blocks", packed_blocks),
        ):
            payload = replace(
                output,
                scheduled_new_reqs=[
                    replace(req, block_ids=encode_blocks(req.block_ids))
                    for req in output.scheduled_new_reqs
                ],
            )
            rpc = (1, "execute_model", (payload,), {}, 0)
            size_mib = len(pickle.dumps(rpc, protocol=pickle.HIGHEST_PROTOCOL)) / MIB
            small, large = (send_and_check(rpc, size) for size in CHUNK_SIZES_MIB)
            print(
                f"{num_tokens:7,d} {batch_size:5d} {label:<14} {size_mib:10.3f} "
                f"{small:>8} {large:>8}"
            )


if __name__ == "__main__":
    main()
