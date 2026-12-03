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


# GDN decode tiers keyed on (Blackwell, fp32 rings): ascending
# (max decode rows x value heads, (block_v, num_warps, num_stages, nk)), the
# last tier unbounded. Small batches need more programs, large ones narrow K
# tiles; 16-bit rings move half the ring bytes and prefer other tiles. Tuned on
# B200 and GB300 (Blackwell) and H100 and H200 (every other GPU).
GDN_DECODE_TIERS = {
    (True, True): (
        (64, (16, 4, 1, 1)),
        (192, (32, 2, 1, 2)),
        (2048, (64, 2, 1, 4)),
        (None, (64, 1, 1, 8)),
    ),
    (True, False): (
        (128, (32, 4, 2, 1)),
        (256, (32, 2, 3, 1)),
        (4096, (64, 1, 2, 4)),
        (None, (128, 1, 2, 8)),
    ),
    (False, True): (
        (48, (16, 4, 2, 1)),
        (192, (32, 2, 1, 2)),
        (None, (64, 2, 1, 4)),
    ),
    (False, False): (
        (192, (16, 1, 1, 1)),
        (1024, (32, 1, 2, 2)),
        (None, (64, 1, 3, 4)),
    ),
}


def _gdn_decode(is_blackwell, fp32_rings, num_state_heads):
    for max_heads, cfg in GDN_DECODE_TIERS[(is_blackwell, fp32_rings)]:
        if max_heads is None or num_state_heads <= max_heads:
            return cfg
    raise AssertionError("the last GDN decode tier is unbounded")


def get_replayssm_config(kernel: str, **shape) -> tuple:
    """Return the launch config for `kernel` (override > tuned default).

    kernel: "mamba2_output_only" or "gdn_decode". `shape` carries the keying
    dims (dstate; `L` for the buffer length, default 16; for "gdn_decode",
    `fp32_rings` and `num_state_heads` = decode rows x value heads); hardware
    is auto-detected.
    """
    if kernel in _overrides:
        return _overrides[kernel]
    bw = _is_blackwell()
    if kernel == "mamba2_output_only":
        return _mamba2_output_only(shape["dstate"], shape.get("L", 16), bw)
    if kernel == "gdn_decode":
        return _gdn_decode(
            bw, shape.get("fp32_rings", False), shape.get("num_state_heads", 0)
        )
    raise ValueError(f"unknown ReplaySSM kernel config key: {kernel}")
