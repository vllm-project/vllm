# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import ast
from pathlib import Path

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector,
    transfer_plan,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer_plan import (
    BlockCopy,
    plan_block_descriptors,
)


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def test_transfer_plan_import_boundary():
    """Keep transfer_plan free of ZMQ, backend, and worker runtime deps."""
    modules = _imported_modules(Path(transfer_plan.__file__))
    mooncake_prefix = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake."
    mooncake_imports = {
        m.removeprefix(mooncake_prefix)
        for m in modules
        if m.startswith(mooncake_prefix)
    }
    assert mooncake_imports <= {"metadata", "protocol"}
    assert not any(m == "zmq" or m.startswith("zmq.") for m in modules)


def test_mooncake_connector_reexports_transfer_plan_symbols():
    for name in (
        "BlockCopy",
        "TransferPlan",
        "TransferRequest",
        "plan_transfer_descriptors",
        "_coalesce_copies",
        "_contiguous_runs",
        "_normalize_paired_block_order",
    ):
        assert getattr(mooncake_connector, name) is getattr(transfer_plan, name)


def test_plan_block_descriptors_empty():
    src, dst, sizes = plan_block_descriptors(())
    assert len(src) == len(dst) == len(sizes) == 0
    assert src.dtype == dst.dtype == sizes.dtype == np.uint64


def test_plan_block_descriptors_merges_and_normalizes_batches():
    # Packed copy (size == src_stride == dst_stride) coalesces contiguous runs
    # after normalizing jointly descending pairs; split=2 expands logical IDs.
    packed = BlockCopy(src=1000, dst=2000, size=64, src_stride=64, dst_stride=64)
    strided = BlockCopy(src=5000, dst=6000, size=32, src_stride=128, dst_stride=128)

    src, dst, sizes = plan_block_descriptors(
        [
            (1, [5, 4, 3], [8, 7, 6], [packed]),
            (2, [2, 1], [4, 3], [strided]),
        ]
    )

    assert src.tolist() == [
        1000 + 3 * 64,
        5000 + 2 * 128,
        5000 + 3 * 128,
        5000 + 4 * 128,
        5000 + 5 * 128,
    ]
    assert dst.tolist() == [
        2000 + 6 * 64,
        6000 + 6 * 128,
        6000 + 7 * 128,
        6000 + 8 * 128,
        6000 + 9 * 128,
    ]
    assert sizes.tolist() == [3 * 64, 32, 32, 32, 32]
