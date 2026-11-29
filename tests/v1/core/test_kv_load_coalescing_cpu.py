# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU unit tests for in-flight async KV load coalescing and reply-first tuning."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple

import pytest

SOURCE = Path(__file__).resolve().parents[3]


def _load_scheduler_helpers():
    """Extract our coalescing helper methods directly from scheduler.py without GPU."""
    tree = ast.parse((SOURCE / "vllm/v1/core/sched/scheduler.py").read_text())
    sched_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Scheduler"
    )
    wanted = {
        "_extract_inflight_load_keys",
        "_register_inflight_kv_load",
        "_clear_inflight_kv_load",
    }
    methods = [
        n for n in sched_cls.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    assert len(methods) == len(wanted)
    mod = ast.Module(
        body=[
            ast.ClassDef(
                name="MiniScheduler",
                bases=[],
                keywords=[],
                body=methods,
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    ns: dict[str, object] = {"Any": object, "Request": object}
    exec(compile(ast.fix_missing_locations(mod), "scheduler.py", "exec"), ns)
    return ns["MiniScheduler"]


def _make_mini():
    cls = _load_scheduler_helpers()
    s = cls()
    s.hash_block_size = 32
    s._inflight_kv_load_hashes = defaultdict(set)
    s._inflight_kv_load_req_hashes = {}
    return s


def test_coalesce_12_prompt_safety_batch_joint_hit():
    s = _make_mini()
    shared_hashes = [f"h{i}" for i in range(4)]

    class FakeHit:
        def __init__(self, cpu_hashes):
            self.pinned = True
            self.blocks = (
                [NS(is_cpu=True, block=NS(block_hash=h)) for h in cpu_hashes],
            )

        def release(self):
            self.pinned = False

    # Prompt 1 of 12 starts loading shared prefix from CPU.
    hit1 = FakeHit(shared_hashes)
    keys1 = s._extract_inflight_load_keys(NS(block_hashes=shared_hashes), hit1, 0, 128)
    assert keys1 == set(shared_hashes)
    assert not any(h in s._inflight_kv_load_hashes for h in keys1)
    s._register_inflight_kv_load("saf_0", keys1)

    # Prompts 2..12 see overlap and defer (releasing their pins cleanly).
    for _ in range(1, 12):
        hit = FakeHit(shared_hashes)
        keys = s._extract_inflight_load_keys(
            NS(block_hashes=shared_hashes), hit, 0, 128
        )
        assert any(h in s._inflight_kv_load_hashes for h in keys)
        hit.release()
        assert not hit.pinned

    # Disjoint conversation is NOT blocked.
    other_hit = FakeHit(["other_0", "other_1"])
    other_keys = s._extract_inflight_load_keys(
        NS(block_hashes=["other_0", "other_1"]), other_hit, 0, 64
    )
    assert not any(h in s._inflight_kv_load_hashes for h in other_keys)

    # Once saf_0 finishes (or aborts), hashes are cleared with zero leaks.
    s._clear_inflight_kv_load("saf_0")
    assert len(s._inflight_kv_load_hashes) == 0
    assert len(s._inflight_kv_load_req_hashes) == 0


def test_coalesce_contiguous_external_hit_and_partial_overlap():
    s = _make_mini()
    req_a = NS(block_hashes=["b0", "b1", "b2", "b3"])
    req_b = NS(block_hashes=["b0", "b1", "b2", "b3", "b4"])

    # Local hit = 32 tokens (b0), external hit = 64 tokens (b1, b2)
    keys_a = s._extract_inflight_load_keys(req_a, None, 32, 64)
    assert keys_a == {"b1", "b2"}
    s._register_inflight_kv_load("a", keys_a)

    # req_b wants b1..b4 -> overlaps b1, b2 -> defers until a finishes.
    keys_b = s._extract_inflight_load_keys(req_b, None, 32, 128)
    assert keys_b == {"b1", "b2", "b3", "b4"}
    assert any(h in s._inflight_kv_load_hashes for h in keys_b)

    # Clearing a (e.g. abort or recv complete) unblocks b cleanly.
    s._clear_inflight_kv_load("a")
    assert not any(h in s._inflight_kv_load_hashes for h in keys_b)
    # Idempotent clear does not raise.
    s._clear_inflight_kv_load("a")


def _load_reply_first_budget(gpu_name: str | None):
    """`get_reply_first_budget` from scheduler.py on a fake platform; None is a
    non-CUDA platform."""
    names = {"ReplyFirstBudget", "REPLY_FIRST_BUDGETS", "get_reply_first_budget"}
    nodes = []
    for node in ast.parse(
        (SOURCE / "vllm/v1/core/sched/scheduler.py").read_text()
    ).body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", None)
        if name in names:
            nodes.append(node)
    assert len(nodes) == len(names)
    platform = NS(
        is_cuda=lambda: gpu_name is not None, get_device_name=lambda: gpu_name
    )
    ns: dict[str, object] = {"NamedTuple": NamedTuple, "current_platform": platform}
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "scheduler.py", "exec"), ns)
    return ns["get_reply_first_budget"]


@pytest.mark.parametrize(
    "gpu_name,budget",
    [
        ("NVIDIA B200", (4, 0.2, 1536)),
        ("NVIDIA H200", (4, 1.0, 512)),
        ("NVIDIA H200 NVL", (4, 1.0, 512)),
        # Other GPUs, GB200 included, keep the defaults.
        ("NVIDIA GB200", (16, 1.0, None)),
        ("NVIDIA H100 80GB HBM3", (16, 1.0, None)),
        (None, (16, 1.0, None)),
    ],
)
def test_reply_first_budget_by_gpu(gpu_name, budget):
    assert tuple(_load_reply_first_budget(gpu_name)(64)) == budget
