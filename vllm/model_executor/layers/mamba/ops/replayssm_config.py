# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch-config selection for the ReplaySSM decode kernels (Mamba2
output_only and GDN).

Mirrors `mamba_ssm.py`: a hard-coded heuristic per kernel, plus an
`override` context manager for benchmarks/tests/config sweeps. Hardware is
auto-detected (Blackwell vs not) so call sites need not thread it through.
"""

import functools

from vllm.platforms import current_platform
from vllm.triton_utils import triton


@functools.cache
def _is_blackwell() -> bool:
    try:
        return current_platform.is_device_capability_family(100)
    except Exception:
        return False


# Per-kernel overrides keyed by the kernel name passed to get_replayssm_config.
_overrides: dict[str, tuple] = {}


def _dstate_tile(dstate: int, tile: int) -> int:
    return max(16, min(tile, triton.next_power_of_2(dstate)))


def _mamba2_output_only(dstate, L, is_blackwell):
    # (block_size_m, num_warps, nf_dstate_tile, fl_dstate_tile, num_stages);
    # decoupled dstate tiling, serving-batch optimum, dtype-independent per device.
    if is_blackwell:
        return 64, 1, _dstate_tile(dstate, 32), _dstate_tile(dstate, 64), 2
    return 16, 1, _dstate_tile(dstate, 64), _dstate_tile(dstate, 128), 2


# Longer GDN rings spill registers and replay more than the skipped state
# store saves: on B200 the decode step is slower than the baseline from L = 64.
GDN_MAX_BUFFER_LEN = 32


def _gdn_decode(is_blackwell, low_rank_read, num_state_heads):
    # (block_v, num_warps, num_stages, nk); serving-batch optimum per device.
    if low_rank_read:
        # fp32 rings, keyed on decode rows x value heads: small batches need
        # more programs, large ones narrow K tiles; tuned on B200 and GB300.
        if num_state_heads <= 192:
            return 32, 2, 1, 2
        if num_state_heads <= 3072:
            return 64, 2, 1, 4
        return 64, 1, 1, 8
    if is_blackwell:
        return 128, 1, 3, 4
    return 64, 1, 3, 2


def get_replayssm_config(kernel: str, **shape) -> tuple:
    """Return the launch config for `kernel` (override > tuned default).

    kernel: "mamba2_output_only" or "gdn_decode". `shape` carries the keying
    dims (dstate; `L` for the buffer length, default 16; for "gdn_decode",
    `low_rank_read` for fp32 rings and `num_state_heads` = decode rows x value
    heads); hardware is auto-detected.
    """
    if kernel in _overrides:
        return _overrides[kernel]
    bw = _is_blackwell()
    if kernel == "mamba2_output_only":
        return _mamba2_output_only(shape["dstate"], shape.get("L", 16), bw)
    if kernel == "gdn_decode":
        return _gdn_decode(
            bw, shape.get("low_rank_read", False), shape.get("num_state_heads", 0)
        )
    raise ValueError(f"unknown ReplaySSM kernel config key: {kernel}")
