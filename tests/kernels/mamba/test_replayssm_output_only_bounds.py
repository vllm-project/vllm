# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds regression tests for the Mamba2 ReplaySSM output-only kernel."""

import pytest
import torch

from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_output_only import (  # noqa: E501
    selective_state_update_replayssm_output_only,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="ReplaySSM output-only kernel requires a CUDA-alike or XPU device.",
)

BATCH = 2
NHEADS = 1
DIM = 32
DSTATE = 16
NGROUPS = 1
MAX_CACHE_LEN = 20
NUM_SLOTS = 4
PAD_ROWS = 16
SENTINEL_ROWS = 44
OUT_SENTINEL = -123.0
DEVICE = current_platform.device_type


def _build_case(device, write_pos, state_batch_indices, is_flush):
    """Build carved buffers with sentinel rows/positions past the contract."""
    g = torch.Generator(device=device).manual_seed(0)

    def carved(shape):
        buf = torch.empty(
            (NUM_SLOTS + SENTINEL_ROWS, *shape),
            device=device,
            dtype=torch.float16,
        )
        buf[:NUM_SLOTS].normal_(0.0, 0.5, generator=g)
        buf[NUM_SLOTS:].fill_(7.0)
        return buf

    state_buf = carved((NHEADS, DIM, DSTATE))
    xc = carved((NHEADS, MAX_CACHE_LEN + PAD_ROWS, DIM))
    xc[:, :, MAX_CACHE_LEN:] = 55.0
    dtc = carved((NHEADS, MAX_CACHE_LEN + PAD_ROWS))
    dtc[:, :, MAX_CACHE_LEN:] = 0.2
    bc = carved((NGROUPS, MAX_CACHE_LEN + PAD_ROWS, DSTATE))
    bc[:, :, MAX_CACHE_LEN:] = 55.0

    x = torch.randn(BATCH, NHEADS, DIM, device=device, dtype=torch.float16, generator=g)
    dt = (
        torch.rand(BATCH, NHEADS, 1, device=device, dtype=torch.float16, generator=g)
        + 0.1
    ).expand(BATCH, NHEADS, DIM)
    A = torch.full((NHEADS, 1, 1), -0.5, device=device, dtype=torch.float32).expand(
        NHEADS, DIM, DSTATE
    )
    Bm = torch.randn(
        BATCH, NGROUPS, DSTATE, device=device, dtype=torch.float16, generator=g
    )
    Cm = torch.randn(
        BATCH, NGROUPS, DSTATE, device=device, dtype=torch.float16, generator=g
    )
    D = torch.randn(NHEADS, DIM, device=device, dtype=torch.float32, generator=g)
    bc_pre = torch.zeros(
        BATCH, NGROUPS, MAX_CACHE_LEN, device=device, dtype=torch.float32
    )
    wp = torch.tensor(write_pos, device=device, dtype=torch.int32)
    isf = torch.tensor(is_flush, device=device, dtype=torch.int8)
    sbi = torch.tensor(state_batch_indices, device=device, dtype=torch.int32).unsqueeze(
        1
    )
    out = torch.full(
        (BATCH, NHEADS, DIM), OUT_SENTINEL, device=device, dtype=torch.float16
    )
    return {
        "state_buf": state_buf,
        "xc": xc,
        "dtc": dtc,
        "bc": bc,
        "x": x,
        "dt": dt,
        "A": A,
        "B": Bm,
        "C": Cm,
        "D": D,
        "bc_pre": bc_pre,
        "wp": wp,
        "isf": isf,
        "sbi": sbi,
        "out": out,
    }


def _call(case, out=None):
    if out is None:
        out = case["out"]
    selective_state_update_replayssm_output_only(
        case["state_buf"][:NUM_SLOTS],
        case["x"],
        case["dt"],
        case["A"],
        case["B"],
        case["C"],
        case["D"],
        dt_softplus=False,
        x_cache=case["xc"][:NUM_SLOTS, :, :MAX_CACHE_LEN],
        dt_cache=case["dtc"][:NUM_SLOTS, :, :MAX_CACHE_LEN],
        B_cache=case["bc"][:NUM_SLOTS, :, :MAX_CACHE_LEN],
        bc_pre=case["bc_pre"],
        write_pos=case["wp"],
        is_flush=case["isf"],
        max_cache_len=MAX_CACHE_LEN,
        state_batch_indices=case["sbi"],
        out=out,
    )
    return out


def test_write_pos_past_cache_len_clamps_append_and_skips_pad_reads():
    case = _build_case(DEVICE, (3, MAX_CACHE_LEN + 10), (1, 2), (0, 0))
    out_clean = _call(case)

    xc, dtc, bc = case["xc"], case["dtc"], case["bc"]
    # Valid row keeps its normal append row.
    assert torch.equal(xc[1, 0, 3], case["x"][0, 0])
    # Out-of-range write_pos is clamped to the last cache row.
    last = MAX_CACHE_LEN - 1
    assert torch.equal(xc[2, 0, last], case["x"][1, 0])
    assert torch.equal(dtc[2, 0, last], case["dt"][1, 0, 0])
    assert torch.equal(bc[2, 0, last], case["B"][1, 0])
    # The carve rows past max_cache_len stay untouched.
    assert (xc[2, 0, MAX_CACHE_LEN:] == 55.0).all()
    assert (dtc[2, 0, MAX_CACHE_LEN:] == 0.2).all()
    assert (bc[2, 0, MAX_CACHE_LEN:] == 55.0).all()
    # Out-of-range state slots stay untouched.
    assert (xc[NUM_SLOTS:, :, :MAX_CACHE_LEN] == 7.0).all()

    # History reads must not pick up rows past max_cache_len. Poisoning those
    # rows in place must leave the output unchanged for the same fixture.
    dtc[2, 0, MAX_CACHE_LEN : MAX_CACHE_LEN + 6] = 1e4
    out_poison = torch.full_like(out_clean, OUT_SENTINEL)
    _call(case, out=out_poison)
    assert torch.equal(out_clean, out_poison)


@pytest.mark.parametrize("flush", [0, 1])
def test_state_batch_indices_above_num_slots_is_skipped(flush):
    case = _build_case(DEVICE, (3, 7), (1, NUM_SLOTS + 36), (0, flush))
    out = _call(case)

    xc, dtc, bc = case["xc"], case["dtc"], case["bc"]
    # Valid row is processed normally.
    assert torch.equal(xc[1, 0, 3], case["x"][0, 0])
    assert not torch.equal(out[0], torch.full_like(out[0], OUT_SENTINEL))
    # The invalid row is skipped before touching any of the four buffers.
    assert (xc[NUM_SLOTS:, :, :MAX_CACHE_LEN] == 7.0).all()
    assert (dtc[NUM_SLOTS:, :, :MAX_CACHE_LEN] == 7.0).all()
    assert (bc[NUM_SLOTS:, :, :MAX_CACHE_LEN] == 7.0).all()
    assert (case["state_buf"][NUM_SLOTS:] == 7.0).all()
    assert torch.equal(out[1], torch.full_like(out[1], OUT_SENTINEL))
