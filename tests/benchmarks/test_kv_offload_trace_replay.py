# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math

import pytest

from benchmarks.kv_offload.benchmark_trace_replay import (
    block_keys,
    main,
    oracle_labels,
)


@pytest.mark.parametrize("ids_per_block", [1, 32], ids=["mooncake", "qwen"])
def test_trace_replay_compares_store_policies(tmp_path, capsys, ids_per_block):
    """A session returns twice, each time after two one-off prompts.

    The GPU cache holds one prompt of 2 blocks and the CPU tier holds two, so
    storing the one-off prompts evicts the session before it returns. The one-off
    prompts end like the session's first, but after another prefix, so they do not
    hit its blocks.
    """
    one_off = [[n, 2, 3] for n in (10, 20, 30, 40)]
    prompts = [[1, 2, 3], *one_off[:2], [1, 2, 4, 5], *one_off[2:], [1, 2, 4, 6, 7]]
    id_size = 512 // ids_per_block
    timestamps_per_second = 1000 if ids_per_block == 1 else 1
    trace = tmp_path / "tiny.jsonl"
    with trace.open("w") as f:
        for second, blocks in enumerate(prompts):
            # The last block of a prompt is not full, so it is never cached.
            length = 512 * len(blocks) - 100
            # Only the last ID of a block tells the blocks apart.
            ids = [i for block in blocks for i in [0] * (ids_per_block - 1) + [block]]
            request = {
                "timestamp": second * timestamps_per_second,
                "input_length": length,
                "hash_ids": ids[: math.ceil(length / id_size)],
            }
            f.write(json.dumps(request) + "\n")

    def replay(*options):
        main(
            [
                str(trace),
                "--gpu-tokens=1024",
                "--cpu-tokens=2048",
                f"--chunk-hash-size={id_size}",
                f"--sec-multiplier={1 / timestamps_per_second}",
                *options,
            ]
        )
        header, *_, no_offload, store_all, threshold, label, wrong_label = (
            capsys.readouterr().out.strip().splitlines()
        )
        # The seed flips none of these seven labels.
        assert wrong_label == label.replace("by label", "by label, 10% wrong")
        return header, no_offload, store_all, threshold, label

    assert replay() == (
        "tiny: 7 requests from 0 s to 6 s, 11,588 prompt tokens",
        "| no offload | 0.0% | 0 | 0 | 0.0% |",
        "| store all | 0.0% | 0 | 8,704 | 0.0% |",
        # The second turn stores blocks 1 and 2. The third loads them and stores 4.
        "| store_threshold 2 | 8.8% | 1,024 | 1,536 | 66.7% |",
        # The first turn stores 1 and 2, the second loads them and stores 4, and the
        # third loads all three.
        "| by label | 22.1% | 2,560 | 1,536 | 100.0% |",
    )
    # Storage still holds what the CPU tier evicted, so storing everything now serves
    # both returns. The threshold keeps the first turn out of storage too.
    assert replay("--storage-tokens=inf") == (
        "tiny: 7 requests from 0 s to 6 s, 11,588 prompt tokens",
        "| no offload | 0.0% | 0 | 0 | 0.0% | 0 | 0 |",
        "| store all | 22.1% | 2,560 | 6,144 | 25.0% | 2,560 | 6,144 |",
        "| store_threshold 2 | 8.8% | 1,024 | 1,536 | 66.7% | 0 | 1,536 |",
        "| by label | 22.1% | 2,560 | 1,536 | 100.0% | 0 | 1,536 |",
    )
    # With room for six blocks, the last two one-off prompts push block 2 out, so the
    # third turn loads only block 1 and stores the other three.
    assert replay("--storage-tokens=3072") == (
        "tiny: 7 requests from 0 s to 6 s, 11,588 prompt tokens",
        "| no offload | 0.0% | 0 | 0 | 0.0% | 0 | 0 |",
        "| store all | 13.3% | 1,536 | 7,168 | 14.3% | 1,536 | 6,656 |",
        "| store_threshold 2 | 8.8% | 1,024 | 1,536 | 66.7% | 0 | 1,536 |",
        "| by label | 22.1% | 2,560 | 1,536 | 100.0% | 0 | 1,536 |",
    )
    # With the first three prompts as a warm-up, the second turn still loads what the
    # first one stored, but only the store of block 4 counts.
    assert replay("--window", "3", "inf") == (
        "tiny: 4 requests from 3 s to 6 s, 7,280 prompt tokens",
        "| no offload | 0.0% | 0 | 0 | 0.0% |",
        "| store all | 0.0% | 0 | 5,632 | 0.0% |",
        "| store_threshold 2 | 14.1% | 1,024 | 1,536 | 66.7% |",
        "| by label | 35.2% | 2,560 | 512 | 100.0% |",
    )


def test_storage_returns_a_block_that_the_tracker_has_forgotten(tmp_path, capsys):
    """The CPU tier and the tracker hold one prompt each, so the second prompt pushes
    the first one out of both. Storage still has it, and the last turn loads it."""
    trace = tmp_path / "forgotten.jsonl"
    with trace.open("w") as f:
        for second, ids in enumerate([[1, 2], [1, 2], [3, 4], [3, 4], [1, 2]]):
            request = {
                "timestamp": second,
                "input_length": 1025,
                "hash_ids": [*ids, 0],
            }
            f.write(json.dumps(request) + "\n")

    main(
        [
            str(trace),
            "--gpu-tokens=1024",
            "--cpu-tokens=1024",
            "--tracker-tokens=1024",
            "--storage-tokens=inf",
        ]
    )

    assert (
        "| store_threshold 2 | 59.9% | 1,024 | 2,048 | 50.0% | 1,024 | 2,048 |"
        in capsys.readouterr().out
    )


def test_oracle_label_skips_partial_blocks():
    """The second turn completes the first one's last block, and the third reuses it.

    A partial block is never cached, so it is the second turn that brings the block.
    """
    turns = [(600, [1, 2]), (1100, [1, 2, 3]), (1100, [1, 2, 4])]
    requests = [{"input_length": n, "hash_ids": ids} for n, ids in turns]
    keys = [block_keys(request, 512, 512) for request in requests]
    assert oracle_labels(keys) == [True, True, False]


def test_oracle_label_counts_blocks_smaller_than_a_hash_id(tmp_path, capsys):
    """A prompt that does not fill one hash ID still has blocks to reuse."""
    trace = tmp_path / "short.jsonl"
    with trace.open("w") as f:
        for second, prompt in enumerate([1, 2, 1]):
            request = {"timestamp": second, "input_length": 100, "hash_ids": [prompt]}
            f.write(json.dumps(request) + "\n")

    # The GPU cache holds one prompt of 6 blocks, so the third turn needs the CPU tier.
    main([str(trace), "--block-size=16", "--gpu-tokens=96", "--cpu-tokens=192"])

    assert "| by label | 32.0% | 96 | 96 | 100.0% |" in capsys.readouterr().out
