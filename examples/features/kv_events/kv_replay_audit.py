# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check whether one vLLM replay endpoint still covers a known batch gap."""

import argparse
import json
import math
import time
from collections import Counter
from collections.abc import Iterable

import msgspec
import zmq

from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockStored,
    KVEventBatch,
    ZmqEventPublisher,
)


def inspect_frames(
    frames: Iterable[list[bytes]], start: int, through: int, topic: bytes, rank: int
) -> dict:
    """Consume a complete replay. Only report aggregate counts in the interval."""
    decode = msgspec.msgpack.Decoder(type=KVEventBatch).decode
    missing = []
    counts: Counter[tuple[str | None, int | None]] = Counter()
    removed: Counter[tuple[str | None, int | None]] = Counter()
    clears = 0
    previous = start - 1
    for frame in frames:
        if len(frame) != 4 or frame[0] != b"":
            raise ValueError("malformed replay envelope")
        _, label, raw, payload = frame
        if not payload:
            if label or raw != ZmqEventPublisher.END_SEQ:
                raise ValueError("invalid replay terminator")
            break
        if label != topic or len(raw) != 8 or raw == ZmqEventPublisher.END_SEQ:
            raise ValueError("unexpected topic or sequence field")
        seq = int.from_bytes(raw, "big")
        if seq <= previous:
            raise ValueError("sequence regressed or repeated")
        if previous < through and seq > previous + 1:
            missing.append([previous + 1, min(through, seq - 1)])
        previous = seq
        try:
            batch = decode(payload)
        except msgspec.DecodeError:
            raise ValueError("invalid KV batch") from None
        if batch.data_parallel_rank != rank:
            raise ValueError("unexpected data parallel rank")
        if seq > through:
            continue
        for event in batch.events:
            if isinstance(event, AllBlocksCleared):
                clears += 1
            else:
                target = counts if isinstance(event, BlockStored) else removed
                target[event.medium, event.group_idx] += len(event.block_hashes)
    else:
        raise ValueError("missing replay terminator")
    if previous < through:
        missing.append([previous + 1, through])
    return {
        "status": "gap" if missing else "covered",
        "rank": rank,
        "from_seq": start,
        "through_seq": through,
        "missing_inclusive": missing,
        "clear_events": clears,
        "block_events": [
            {
                "medium": medium,
                "group": group,
                "stored": counts[medium, group],
                "removed": removed[medium, group],
            }
            for medium, group in dict.fromkeys([*counts, *removed])
        ],
    }


def audit(
    endpoint: str, start: int, through: int, rank: int, topic: str, timeout_ms: int
) -> dict:
    if not 0 <= start <= through < (1 << 64) - 1 or rank < 0 or timeout_ms < 1:
        raise ValueError("invalid sequence interval, rank or timeout")

    with zmq.Context.instance().socket(zmq.DEALER) as sock:
        sock.linger = 0
        sock.connect(endpoint)
        deadline = time.monotonic() + timeout_ms / 1000
        sock.send_multipart([b"", start.to_bytes(8, "big")])

        def replies():
            while True:
                left = math.ceil((deadline - time.monotonic()) * 1000)
                if left <= 0 or not sock.poll(left, zmq.POLLIN):
                    raise TimeoutError("replay did not finish within the deadline")
                yield sock.recv_multipart()

        return inspect_frames(replies(), start, through, topic.encode(), rank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", help="Exact replay endpoint for this rank.")
    parser.add_argument("--from-seq", type=int, required=True)
    parser.add_argument("--through-seq", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--topic", default="")
    parser.add_argument("--timeout-ms", type=int, default=5000)
    args = parser.parse_args()
    try:
        report = audit(
            args.endpoint,
            args.from_seq,
            args.through_seq,
            args.rank,
            args.topic,
            args.timeout_ms,
        )
    except (ValueError, TimeoutError, zmq.ZMQError, OverflowError) as exc:
        print(json.dumps({"status": "unknown", "reason": str(exc)}))
        raise SystemExit(2) from None
    print(json.dumps(report))
    if report["status"] != "covered":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
