# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests of the one-round DCP top-k merge's round-1 cap N (`dcp_merge_local_topk`)
as a function of (K, W, I), and of the interleave the construction gate sizes it at
(`dcp_topk_merge_local_topk`: `dcp_interleave.bound`). No GPU: the platform checks
of the gate are stubbed."""

import pathlib
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

from vllm.models.kimi_k3.nvidia.ops import dcp_topk_merge as gate

TOPK = 2048


def _legacy(topk: int, world: int) -> int:
    """The interleave-blind rule before the interleave term (1.5x the fair share,
    warp-aligned; 0 when not below K)."""
    fair = -(-topk // world)
    n = -(-(3 * fair) // 64) * 32
    return n if n < topk else 0


@pytest.mark.parametrize("topk", [256, 512, 2048, 4096])
@pytest.mark.parametrize("world", [1, 2, 4, 8, 16])
def test_interleave_one_unchanged(topk, world):
    # Interleave-1 deployments keep today's N bit for bit.
    assert gate.dcp_merge_local_topk(topk, world) == _legacy(topk, world)
    assert gate.dcp_merge_local_topk(topk, world, 1) == _legacy(topk, world)
    assert gate.dcp_merge_local_topk(TOPK, 16, 1) == 192
    assert gate.dcp_merge_local_topk(TOPK, 8, 1) == 384


def test_interleave_values_k2048():
    # N(I) = max(N(1), fair share + HOT_SPANS * (I - 1)), warp-aligned up, capped at
    # the largest legal N.
    assert gate.HOT_SPANS == 4
    want16 = {2: 192, 17: 192, 18: 224, 32: 256, 64: 384, 128: 640, 210: 992}
    for interleave, n in want16.items():
        assert gate.dcp_merge_local_topk(TOPK, 16, interleave) == n, interleave
    # The measured fix at il64 (DCP16): N >= 384 removes the saturation penalty.
    assert gate.dcp_merge_local_topk(TOPK, 16, 64) >= 384
    want8 = {17: 384, 33: 384, 64: 512, 128: 768, 178: 992}
    for interleave, n in want8.items():
        assert gate.dcp_merge_local_topk(TOPK, 8, interleave) == n, interleave
    # DCP4 (DP4 x DCP4 EP16 decode): the register cap keeps N(1) at every interleave.
    for interleave in (1, 64, 1024, 4096):
        assert gate.dcp_merge_local_topk(TOPK, 4, interleave) == 768


def test_ssc_kept_through_small_interleaves():
    # SSC (Rubin) needs N <= 192: the interleave term stays inside the
    # interleave-1 margin up to I = 17 at DCP16.
    for interleave in range(1, 18):
        assert gate.dcp_merge_local_topk(TOPK, 16, interleave) == 192
    assert gate.dcp_merge_local_topk(TOPK, 16, 18) > 192


@pytest.mark.parametrize("interleave", [1024, 4096, 1 << 18])
@pytest.mark.parametrize("world", [8, 16])
def test_large_interleave_capped_not_disabled(world, interleave):
    # The largest legal N (below the fused indexer's 1024), never 0 (DCP16 has no
    # other exact DCP top-k).
    n = gate.dcp_merge_local_topk(TOPK, world, interleave)
    assert n == gate.FUSED_LOCAL_TOPK_LIMIT - 32 == 992
    assert 0 < n < TOPK


def test_register_words_k2048():
    # 2 registers per 64-bit key; the rescue's keys dominate.
    assert gate.merge_register_words(TOPK, 16, 192) == 92  # 46 keys per thread
    assert gate.merge_register_words(TOPK, 16, 384) == 64
    assert gate.merge_register_words(TOPK, 16, 992) == 78
    assert gate.merge_register_words(TOPK, 8, 384) == 52
    assert gate.merge_register_words(TOPK, 4, 768) == 28
    assert gate.merge_register_words(TOPK, 4, 800) == 30  # over W4's budget


@pytest.mark.parametrize("topk", [64, 100, 256, 2000, 2048, 4096, 8192])
@pytest.mark.parametrize("world", [2, 3, 8, 16])
@pytest.mark.parametrize("interleave", [1, 2, 7, 17, 64, 896, 1024, 1 << 20])
def test_rule_invariants(topk, world, interleave):
    n = gate.dcp_merge_local_topk(topk, world, interleave)
    base = _legacy(topk, world)
    if base == 0:  # the merge stays off where it was off
        assert n == 0
        return
    assert n % 32 == 0
    assert base <= n < topk
    if n > base:  # only a legal N above the interleave-1 one
        assert n < gate.FUSED_LOCAL_TOPK_LIMIT
        assert n <= gate.DEEP_SELECT_MAX_TOPK
        assert gate.merge_register_words(
            topk, world, n
        ) <= gate.merge_register_words(topk, world, base)
    # Non-decreasing in the interleave (a larger run length never shrinks N).
    assert gate.dcp_merge_local_topk(topk, world, interleave + 1) >= n
    # Covers fair share + HOT_SPANS * (I - 1) unless capped: no larger legal N
    # at or below that.
    fair = -(-topk // world)
    wanted = -(-(fair + gate.HOT_SPANS * (interleave - 1)) // 32) * 32
    if wanted <= n:
        return
    for m in range(n + 32, min(wanted, topk - 1, 1023) + 1, 32):
        assert gate.merge_register_words(
            topk, world, m
        ) > gate.merge_register_words(topk, world, base), m


def test_rescue_budget_shrinks_with_n():
    # The rescue select holds W * N round-1 keys + rescue_slots(K, N) * K pushed
    # ones (kernels.DCPTopkSelectKernel / DCPTopkRescueKernel, 512 threads).
    def keys(n: int) -> int:
        return 16 * n + gate.rescue_slots(TOPK, n) * TOPK

    assert keys(192) == 23_552  # 46 keys per thread (today)
    assert keys(384) == 16_384  # 32 keys per thread at il64
    assert keys(992) == 19_968  # 39 keys per thread at the cap
    assert gate.packed_row_words(384) == 396
    assert gate._box_words(192) == 204 and gate._box_words(992) == 1056


@pytest.mark.parametrize(
    ("built", "final", "warns"),
    [
        (1, 1, False),
        (64, 64, False),
        (1024, 64, True),
        (64, 16, True),
        (16, 1, False),
    ],
)
def test_check_final_interleave(built, final, warns):
    n = gate.dcp_merge_local_topk(TOPK, 16, built)
    note = gate.check_final_interleave(TOPK, 16, n, built, final, 262_144)
    assert (note is not None) is warns
    if warns:
        assert str(gate.dcp_merge_local_topk(TOPK, 16, final)) in note


def test_check_final_interleave_refuses_undersized():
    # A final interleave whose longest local shard exceeds the bound's: the
    # buffers sized at the bound are too small.
    from vllm.models.kimi_k3.nvidia.dcp_interleave import local_max_len

    max_len = 100_000
    assert local_max_len(max_len, 16, 1024) > local_max_len(max_len, 16, 64)
    with pytest.raises(ValueError, match="above the build-time bound"):
        gate.check_final_interleave(TOPK, 16, 384, 64, 1024, max_len)
    # Equal local lengths (a power-of-two context) only warn.
    assert gate.check_final_interleave(TOPK, 16, 384, 64, 1024, 262_144)
    assert gate.check_final_interleave(TOPK, 16, 0, 64, 1024, max_len) is None


def test_kernel_constants_match():
    # The N rule models the kernels' thread count and the fused indexer's bound.
    root = pathlib.Path(gate.__file__).parent
    assert re.search(r"^_TB_SIZE = 512$", (root / "kernels.py").read_text(), re.M)
    assert gate.SELECT_THREADS == 512
    indexer = (
        root.parents[1] / "specialized_decode" / "cutedsl" / "dsa" / "indexer.py"
    ).read_text()
    assert re.search(r"^LOCAL_ABOVE_BITS = 10\b", indexer, re.M)
    assert gate.FUSED_LOCAL_TOPK_LIMIT == 1 << 10


class _KV:
    def __init__(self, connector: str):
        self.is_kv_transfer_instance = True
        self.is_kv_producer = False
        self.is_kv_consumer = True
        self._connector = connector

    def has_connector(self, name: str) -> bool:
        return name == self._connector


def _config(interleave=1, dcp=16, kv=None, block=64, auto=True, pinned=None):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=1,
            cp_kv_cache_interleave_size=interleave,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=auto,
        ),
        kernel_config=SimpleNamespace(sparse_indexer_topk_backend="auto"),
        model_config=SimpleNamespace(max_model_len=262_144),
        cache_config=SimpleNamespace(block_size=block, packed_kv_block_size=pinned),
        kv_transfer_config=kv,
        speculative_config=None,
    )


@pytest.fixture
def merge_platform(monkeypatch):
    """The gate's platform checks pass (SM100, CuTe DSL, DeepSelect)."""
    platform = SimpleNamespace(
        is_cuda=lambda: True, is_device_capability_family=lambda family: True
    )
    monkeypatch.setattr(gate, "current_platform", platform)
    monkeypatch.setattr(gate, "has_cutedsl", lambda: True)
    monkeypatch.setitem(sys.modules, "vllm._deepselect_C", ModuleType("deepselect"))


@pytest.mark.parametrize(
    ("cfg", "expected"),
    [
        (_config(), 192),  # interleave 1: unchanged
        (_config(interleave=64, auto=False), 384),  # explicit, final
        (_config(dcp=8, interleave=64, auto=False), 512),
        # NIXL P/D instance, interleave not set: resolved to the KV block after
        # the build, so N is sized at the block (the bound).
        (_config(kv=_KV("NixlPullConnector")), 384),
        (_config(kv=_KV("NixlPullConnector"), block=1024), 992),
        # The pinned packed DSA block (--packed-kv-block-size) the block is raised
        # to after the build (update_block_size_for_backend) is in the bound.
        (_config(kv=_KV("NixlPullConnector"), block=16, pinned=1024), 992),
        (_config(kv=_KV("NixlPullConnector"), block=16, pinned=64), 384),
        # A connector that never raises it: the configured interleave.
        (_config(kv=_KV("NixlConnector")), 192),
    ],
)
def test_gate_sizes_n_at_the_interleave_bound(merge_platform, cfg, expected):
    from vllm.models.kimi_k3.nvidia import dcp_interleave as di

    n = gate.dcp_topk_merge_local_topk(cfg, TOPK)
    assert n == expected
    world = cfg.parallel_config.decode_context_parallel_size
    assert n == gate.dcp_merge_local_topk(TOPK, world, di.bound(cfg))
    # Sized for the bound: never below N at the interleave the engine serves.
    assert n >= gate.dcp_merge_local_topk(TOPK, world, di.live(cfg.parallel_config))
