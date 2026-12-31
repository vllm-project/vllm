# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The persistent ReplaySSM materialize kernels spread the (request, layer,
tile) work of a sparse active-request list over a fixed grid.

Published prefix states must be bit-identical to publishing each active request
alone, for compacted lists (none, one, some, all, entries past `num_reqs`), for
every SSM state dtype with fp32 and 16-bit rings, and when a few programs loop
over many work items. A new layer count compiles nothing.
"""

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.layers.mamba.ops import gdn_replayssm, replayssm_config
from vllm.model_executor.layers.mamba.ops import (
    selective_state_update_replayssm_spec as mamba2_replayssm,
)
from vllm.model_executor.layers.mamba.ops.replayssm_config import (
    replayssm_materialize_num_programs,
)
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.worker.replayssm_utils import _cuda_i64_ptrs, _cuda_i64_slot_strides

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="needs a GPU"
)

NUM_LAYERS, MAX_NUM_REQS, NUM_SLOTS = 3, 12, 64  # 12: not a power of two

# name -> (num_reqs, compacted entries of active_request_indices; the rest -1).
ACTIVE = {
    "none": (10, []),
    "one": (10, [7]),
    "some": (10, [3, 0, 8, 5]),
    "all": (MAX_NUM_REQS, [4, 0, 11, 2, 9, 1, 6, 10, 3, 8, 5, 7]),
    # Entries at or past num_reqs are ignored.
    "past_num_reqs": (4, [2, 0, 7, 3, 9, 11]),
}
# None: the default grid; small grids make each program loop over many items.
NUM_PROGRAMS = [None, 1, 5]

# (Mamba2, state dtype, ring dtype). Mamba2's rings hold the input dtype.
DTYPES = [
    (False, torch.float32, torch.float32),
    (False, torch.float32, torch.bfloat16),
    (False, torch.bfloat16, torch.bfloat16),
    (False, torch.bfloat16, torch.float32),
    (False, torch.float16, torch.float16),
    (False, torch.float16, torch.float32),
    (True, torch.float32, torch.float32),
    (True, torch.float32, torch.bfloat16),
    (True, torch.bfloat16, torch.bfloat16),
    (True, torch.float16, torch.float16),
    (True, torch.float16, torch.bfloat16),
]


def _materializer(
    mamba2, device, num_layers, state_dtype, ring_dtype, num_slots, ring_len=9
):
    """Random per-layer states and rings, and the launch that publishes into
    the states as a slot plan says."""
    R, H, HV, K, V = ring_len, 2, 4, 128, 128  # GDN
    NH, D, NG, N = 8, 24, 2, 48  # Mamba2
    if mamba2:
        shapes = ((NH, D, N), (NH, R, D), (NG, R, N))
    else:
        shapes = ((HV, V, K), (HV, R, V), (H, R, K))
    caches = [
        [torch.randn(num_slots, *shape, device=device) for _ in range(num_layers)]
        for shape in shapes
    ]
    states = [s.to(state_dtype) for s in caches[0]]
    if mamba2:
        A = [-torch.rand(NH, device=device) - 0.5 for _ in range(num_layers)]
        rings = [[r.to(ring_dtype) for r in rs] for rs in caches[1:]]
        dt = [torch.rand(num_slots, NH, R, device=device) for _ in range(num_layers)]
        rings.append([0.1 * t for t in dt])
    else:
        rings = [
            [caches[1][i].to(ring_dtype) for i in range(num_layers)],
            [F.normalize(k, dim=-1).to(ring_dtype) for k in caches[2]],
            [-torch.rand(num_slots, HV, R, device=device) for _ in range(num_layers)],
        ]

    def launch(states, *plan, num_reqs, logical_window=None):
        tables = [
            t
            for c in (states, *rings)
            for t in (_cuda_i64_ptrs(c), _cuda_i64_slot_strides(c))
        ]
        if mamba2:
            mamba2_replayssm.replayssm_materialize(
                *tables,
                _cuda_i64_ptrs(A),
                *plan,
                num_reqs=num_reqs,
                state_dtype=state_dtype,
                input_dtype=ring_dtype,
                matrixA_dtype=torch.float32,
                num_heads=NH,
                dim=D,
                dstate=N,
                heads_per_group=NH // NG,
                ring_buffer_len=R,
            )
        else:
            gdn_replayssm.gdn_replayssm_materialize(
                *tables,
                *plan,
                num_reqs=num_reqs,
                state_dtype=state_dtype,
                ring_dtype=ring_dtype,
                num_k_heads=H,
                num_v_heads=HV,
                head_k_dim=K,
                head_v_dim=V,
                ring_buffer_len=R,
                logical_window=logical_window,
            )

    return states, launch


def _plan(device, ring_len):
    """Distinct src/dst slots per (layer, request), some padded."""
    src = torch.full(
        (NUM_LAYERS, MAX_NUM_REQS), NULL_BLOCK_ID, device=device, dtype=torch.int32
    )
    dst = src.clone()
    for layer in range(NUM_LAYERS):
        perm = torch.randperm(NUM_SLOTS - 1, device=device)[: 2 * MAX_NUM_REQS] + 1
        src[layer] = perm[:MAX_NUM_REQS].int()
        dst[layer] = perm[MAX_NUM_REQS:].int()
    # The last layer keeps every entry, so each active request publishes.
    src[:-1][torch.rand(NUM_LAYERS - 1, MAX_NUM_REQS, device=device) < 0.2] = (
        NULL_BLOCK_ID
    )
    dst[:-1][torch.rand(NUM_LAYERS - 1, MAX_NUM_REQS, device=device) < 0.2] = (
        NULL_BLOCK_ID
    )
    ring_start = torch.randint(0, ring_len, (MAX_NUM_REQS,), device=device).int()
    prefix_len = torch.randint(0, ring_len, (MAX_NUM_REQS,), device=device).int()
    return src, dst, ring_start, prefix_len


def _run_and_compare(monkeypatch, mamba2, states, launch, plan, pattern, num_programs):
    device = states[0].device
    num_reqs, entries = ACTIVE[pattern]
    active = torch.full((MAX_NUM_REQS,), -1, device=device, dtype=torch.int32)
    active[: len(entries)] = torch.tensor(entries, dtype=torch.int32)
    before = [s.clone() for s in states]
    reference = [s.clone() for s in states]
    for req in entries[:num_reqs]:
        alone = torch.full_like(active, -1)
        alone[0] = req
        launch(reference, *plan, alone, num_reqs=1)
    if num_programs is not None:
        monkeypatch.setattr(
            mamba2_replayssm if mamba2 else gdn_replayssm,
            "replayssm_materialize_num_programs",
            lambda device, num_items, *_args: min(num_items, num_programs),
        )
    launch(states, *plan, active, num_reqs=num_reqs)

    for new, ref in zip(states, reference):
        assert torch.equal(new, ref)
    changed = any(not torch.equal(n, b) for n, b in zip(states, before))
    assert changed == (pattern != "none")


@pytest.mark.parametrize(
    "mamba2,state_dtype,ring_dtype,pattern,num_programs",
    [
        (mamba2, state, ring, pattern, n)
        for mamba2, state, ring in DTYPES
        for pattern in ACTIVE
        for n in NUM_PROGRAMS
        # Sweep scheduling in bf16; cover other dtypes with a partial list and a loop.
        if (
            (state == ring == torch.bfloat16 and (pattern != "none" or n is None))
            or (pattern, n) == ("some", 5)
        )
    ],
)
def test_materialize_matches_publishing_each_request_alone(
    monkeypatch, mamba2, state_dtype, ring_dtype, pattern, num_programs
):
    set_random_seed(0)
    device = current_platform.device_type
    states, launch = _materializer(
        mamba2, device, NUM_LAYERS, state_dtype, ring_dtype, NUM_SLOTS
    )
    _run_and_compare(
        monkeypatch, mamba2, states, launch, _plan(device, 9), pattern, num_programs
    )


@pytest.mark.parametrize("num_programs", NUM_PROGRAMS)
@pytest.mark.parametrize("mamba2", [False, True])
def test_materialize_inplace_aliasing(monkeypatch, mamba2, num_programs):
    """In-place publication (`src == dst`) with non-zero replay prefixes must
    process each (request, layer, tile) exactly once."""
    set_random_seed(0)
    device = current_platform.device_type
    ring_len = 9
    states, launch = _materializer(
        mamba2, device, NUM_LAYERS, torch.bfloat16, torch.bfloat16, NUM_SLOTS
    )
    slots = torch.empty((NUM_LAYERS, MAX_NUM_REQS), device=device, dtype=torch.int32)
    for layer in range(NUM_LAYERS):
        perm = torch.randperm(NUM_SLOTS - 1, device=device)[:MAX_NUM_REQS] + 1
        slots[layer] = perm.int()
    ring_start = torch.randint(0, ring_len, (MAX_NUM_REQS,), device=device).int()
    prefix_len = torch.randint(1, ring_len, (MAX_NUM_REQS,), device=device).int()
    _run_and_compare(
        monkeypatch,
        mamba2,
        states,
        launch,
        (slots, slots, ring_start, prefix_len),
        "some",
        num_programs,
    )


@pytest.mark.parametrize("mamba2", [False, True])
def test_materialize_layer_count_compiles_nothing(monkeypatch, mamba2):
    """The warmup publishes one cache group's layers with `num_reqs=1`, while
    serving runs all groups and larger batches: neither count may specialize
    (1, 8, 16 differ in Triton's `== 1` and `% 16` keys). Sizing the grid from the
    compiled kernel must not compile a second binary either."""
    device = current_platform.device_type
    kernel = (
        mamba2_replayssm._replayssm_materialize_kernel
        if mamba2
        else gdn_replayssm._gdn_replayssm_materialize_kernel
    )
    slots = torch.ones(16, MAX_NUM_REQS, device=device, dtype=torch.int32)
    zeros = torch.zeros(MAX_NUM_REQS, device=device, dtype=torch.int32)
    active = torch.full_like(zeros, -1)
    active[0] = 0
    for cache in kernel.device_caches.values():
        cache[0].clear()
    monkeypatch.setattr(replayssm_config, "_MATERIALIZE_PROGRAMS_PER_CU", {})
    num_compiled = []
    for num_layers, num_reqs in (
        (8, 1),
        (16, MAX_NUM_REQS),
        (1, 1),
        (3, MAX_NUM_REQS),
    ):
        states, launch = _materializer(
            mamba2, device, num_layers, torch.bfloat16, torch.bfloat16, 2
        )
        plan = (slots[:num_layers], slots[:num_layers], zeros, zeros, active)
        launch(states, *plan, num_reqs=num_reqs)
        num_compiled.append(
            sum(len(cache[0]) for cache in kernel.device_caches.values())
        )
    assert num_compiled == [1] * 4


@pytest.mark.parametrize(
    "logical_window,ring_len,state_dtype,ring_dtype",
    [
        (16, 20, torch.bfloat16, torch.bfloat16),
        (32, 36, torch.bfloat16, torch.bfloat16),
        (32, 40, torch.bfloat16, torch.bfloat16),
        (16, 20, torch.float32, torch.float32),
        (32, 36, torch.bfloat16, torch.float32),
    ],
)
def test_gdn_materialize_logical_window_matches_ring_buffer_len(
    logical_window, ring_len, state_dtype, ring_dtype
):
    """Sizing BH by `logical_window` (< `ring_buffer_len`) must match the
    ring-sized BH bit-for-bit, including `prefix_len == logical_window` and
    wraparound across `ring_buffer_len`."""
    set_random_seed(0)
    device = current_platform.device_type
    states, launch = _materializer(
        False, device, NUM_LAYERS, state_dtype, ring_dtype, NUM_SLOTS, ring_len=ring_len
    )
    src, dst, _, _ = _plan(device, ring_len)
    # Exercise wraparound near ring_len - 1 and prefix lengths up to logical_window.
    ring_start = torch.tensor(
        [(ring_len - 1 - i) % ring_len for i in range(MAX_NUM_REQS)],
        device=device,
        dtype=torch.int32,
    )
    prefix_vals = [
        0,
        1,
        logical_window - 1,
        logical_window,
        logical_window,
        logical_window // 2,
    ]
    prefix_len = torch.tensor(
        [prefix_vals[i % len(prefix_vals)] for i in range(MAX_NUM_REQS)],
        device=device,
        dtype=torch.int32,
    )
    active = torch.arange(MAX_NUM_REQS, device=device, dtype=torch.int32)
    active[-2:] = -1
    reference = [s.clone() for s in states]
    launch(
        reference,
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        num_reqs=MAX_NUM_REQS,
        logical_window=None,
    )
    launch(
        states,
        src,
        dst,
        ring_start,
        prefix_len,
        active,
        num_reqs=MAX_NUM_REQS,
        logical_window=logical_window,
    )
    for new, ref in zip(states, reference):
        assert torch.equal(new, ref)


@pytest.mark.parametrize("mamba2", [False, True])
def test_materialize_single_req_capacity(mamba2):
    """`max_num_reqs == 1` works for both active and empty."""
    set_random_seed(0)
    device = current_platform.device_type
    states, launch = _materializer(
        mamba2, device, 2, torch.bfloat16, torch.bfloat16, 4, ring_len=9
    )
    src = torch.ones((2, 1), device=device, dtype=torch.int32)
    dst = torch.full((2, 1), 2, device=device, dtype=torch.int32)
    ring_start = torch.tensor([3], device=device, dtype=torch.int32)
    prefix_len = torch.tensor([4], device=device, dtype=torch.int32)

    before = [s.clone() for s in states]
    launch(
        states,
        src,
        dst,
        ring_start,
        prefix_len,
        torch.tensor([-1], device=device, dtype=torch.int32),
        num_reqs=1,
    )
    for new, orig in zip(states, before):
        assert torch.equal(new, orig)

    launch(
        states,
        src,
        dst,
        ring_start,
        prefix_len,
        torch.tensor([0], device=device, dtype=torch.int32),
        num_reqs=1,
    )
    assert any(not torch.equal(n, b) for n, b in zip(states, before))


def test_materialize_num_programs_and_bounds():
    """Grid sizing caps at `programs_per_cu * num_compute_units` and handles
    unindexed devices; launchers reject out-of-range `num_reqs` /
    `logical_window` and treat `num_reqs == 0` as a no-op."""
    device = torch.device(current_platform.device_type)
    cap = 3 * num_compute_units(torch.accelerator.current_device_index())
    assert replayssm_materialize_num_programs(device, 0, 3) == 1
    assert replayssm_materialize_num_programs(device, 7, 3) == min(7, cap)
    assert replayssm_materialize_num_programs(device, cap + 100, 3) == cap

    src = torch.ones((1, 4), device=device, dtype=torch.int32)
    dst = torch.full((1, 4), 2, device=device, dtype=torch.int32)
    zeros = torch.zeros(4, device=device, dtype=torch.int32)
    active = torch.zeros(4, device=device, dtype=torch.int32)
    for mamba2 in (False, True):
        states, launch = _materializer(
            mamba2, device, 1, torch.bfloat16, torch.bfloat16, 4, ring_len=9
        )
        before = [s.clone() for s in states]
        launch(states, src, dst, zeros, zeros, active, num_reqs=0)
        assert all(torch.equal(n, b) for n, b in zip(states, before))
        with pytest.raises(AssertionError):
            launch(states, src, dst, zeros, zeros, active, num_reqs=-1)
        with pytest.raises(AssertionError):
            launch(states, src, dst, zeros, zeros, active, num_reqs=5)
        with pytest.raises(AssertionError):
            launch(states, src, dst, zeros, zeros, active[:2], num_reqs=3)
        if not mamba2:
            for bad_window in (0, 10):
                with pytest.raises(AssertionError):
                    launch(
                        states,
                        src,
                        dst,
                        zeros,
                        zeros,
                        active,
                        num_reqs=1,
                        logical_window=bad_window,
                    )
