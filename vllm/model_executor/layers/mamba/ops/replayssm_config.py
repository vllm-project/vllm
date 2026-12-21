# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch-config selection for ReplaySSM decode and materialize kernels
(Mamba2 output_only/verify, GDN, and prefix materialization).

A hard-coded heuristic per kernel. Hardware is auto-detected (Blackwell vs
not) where decode/verify tiers differ so call sites need not thread it through.
"""

import functools
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.platform_utils import num_compute_units


@functools.cache
def _is_blackwell() -> bool:
    try:
        return current_platform.is_device_capability_family(100)
    except Exception:
        return False


def _dstate_tile(dstate: int, tile: int) -> int:
    return max(16, min(tile, triton.next_power_of_2(dstate)))


def _mamba2_output_only(dstate, L, is_blackwell):
    # (block_size_m, num_warps, nf_dstate_tile, fl_dstate_tile, num_stages);
    # decoupled dstate tiling, serving-batch optimum, dtype-independent per device.
    if is_blackwell:
        return 64, 1, _dstate_tile(dstate, 32), _dstate_tile(dstate, 64), 2
    return 16, 1, _dstate_tile(dstate, 64), _dstate_tile(dstate, 128), 2


# On H200, vector reductions are faster for two-token windows.
MAMBA2_VERIFY_MMA_MIN_TOKENS = 3
# Windows of 9–16 tokens use two eight-wide MMA chunks.
MAMBA2_VERIFY_MMA_MAX_TOKENS = 16

# Short MMA chunks benefit from narrower 16-bit checkpoint loads on
# larger grids. Count requests x local heads.
_MAMBA2_SHORT_MMA_WIDTH = 4
_MAMBA2_WIDE_LOAD_MAX_HEADS = 256

# Keyed by use_mma: (max requests x local heads, (tile_m, num_warps)).
MAMBA2_VERIFY_TIERS = {
    True: ((128, (16, 2)), (None, (16, 1))),
    False: ((128, (8, 1)), (None, (16, 1))),
}


def _mamba2_verify(num_state_heads, query_len, state_fp32, can_mma):
    use_mma = (
        can_mma
        and MAMBA2_VERIFY_MMA_MIN_TOKENS <= query_len <= MAMBA2_VERIFY_MMA_MAX_TOKENS
    )
    tile_m, num_warps = _tier(MAMBA2_VERIFY_TIERS[use_mma], num_state_heads)
    if not use_mma:
        return 0, tile_m, num_warps, False
    short = query_len <= _MAMBA2_SHORT_MMA_WIDTH
    mma_width = _MAMBA2_SHORT_MMA_WIDTH if short else 8
    narrow_loads = (
        short and not state_fp32 and num_state_heads > _MAMBA2_WIDE_LOAD_MAX_HEADS
    )
    return mma_width, tile_m, num_warps, narrow_loads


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


# GDN speculative verify (gdn_replayssm_verify) tiers: ascending (max verify
# rows x value heads, config), the last tier unbounded. An fp32 state with up
# to GDN_VERIFY_FP32_MAX_TOKENS tokens per row runs the fp32 kernel with
# (block_v, block_k, block_k_fold, num_stages) once the grid fills the GPU;
# below (config None), with longer rows and with 16-bit states (native
# tensor-core dots), the whole-tile kernel is faster. Keyed on Blackwell:
# tuned on B200 and H200 (every other GPU).
GDN_VERIFY_FP32_MAX_TOKENS = 4
GDN_VERIFY_FP32_TIERS = {
    True: ((1023, None), (None, (128, 8, 8, 3))),
    False: ((511, None), (1023, (64, 8, 8, 3)), (None, (128, 8, 8, 3))),
}
# Whole-tile kernel block_v, keyed on fp32 state (the same on B200 and H200);
# None is the whole head. Wider tiles win once the grid fills the GPU; fp32
# states keep lo tiles and fp32 rings in registers and stay at 64.
GDN_VERIFY_TILE_TIERS = {
    True: ((64, 32), (None, 64)),
    False: ((64, 32), (128, 64), (None, None)),
}


def _tier(tiers, num_state_heads):
    for max_heads, cfg in tiers:
        if max_heads is None or num_state_heads <= max_heads:
            return cfg
    raise AssertionError("the last tier is unbounded")


def _gdn_verify(
    is_blackwell, num_state_heads, head_k_dim, head_v_dim, query_len, state_fp32
):
    # The fp32 kernel reads the history keys in K chunks of 16.
    if state_fp32 and query_len <= GDN_VERIFY_FP32_MAX_TOKENS and head_k_dim >= 16:
        cfg = _tier(GDN_VERIFY_FP32_TIERS[is_blackwell], num_state_heads)
        if cfg is not None:
            block_v, block_k, block_k_fold, num_stages = cfg
            return ("fp32", min(block_v, head_v_dim), block_k, block_k_fold, num_stages)
    tiers = GDN_VERIFY_TILE_TIERS[state_fp32]
    return ("tile", min(_tier(tiers, num_state_heads) or head_v_dim, head_v_dim))


# Materialize kernels (GDN and Mamba2) run a persistent grid capped per compute
# unit; each program strides over the (active request, layer, tile) work items.
# Only the GPU knows how many requests are active (most steps have none), so
# the grid must not scale with the batch. CUDA fills each SM with the programs
# that fit at once, so active launches avoid a partial wave; other platforms use
# these fixed counts.
GDN_MATERIALIZE_PROGRAMS_PER_CU = 3
MAMBA2_MATERIALIZE_PROGRAMS_PER_CU = 6

_MATERIALIZE_PROGRAMS_PER_CU: dict[tuple, int] = {}


def _device_index(device: torch.device) -> int:
    if device.index is None:
        return torch.accelerator.current_device_index()
    return device.index


def _cuda_programs_per_sm(compiled: Any, device_index: int) -> int:
    """Programs of a loaded Triton kernel that are resident on one SM at once."""
    props: Any = torch.cuda.get_device_properties(device_index)
    threads = props.warp_size * compiled.metadata.num_warps
    # Registers are allocated per thread in units of 8.
    regs = triton.cdiv(max(compiled.n_regs, 1), 8) * 8
    limits = [
        props.regs_per_multiprocessor // (regs * threads),
        props.max_threads_per_multi_processor // threads,
    ]
    if compiled.metadata.shared > 0:
        # The driver reserves 1 KiB of shared memory per block.
        shared = compiled.metadata.shared + 1024
        limits.append(props.shared_memory_per_multiprocessor // shared)
    tmem_size = getattr(compiled.metadata, "tmem_size", 0) or 0
    if tmem_size > 0:
        # Blackwell provides 512 TMEM columns per SM.
        limits.append(512 // tmem_size)
    return max(1, min(limits))


def replayssm_materialize_programs_per_cu(
    kernel: Any,
    device: torch.device,
    compile_key: tuple,
    args: tuple,
    kwargs: dict[str, Any],
    *,
    default: int,
) -> int:
    """Programs per compute unit for a materialize launch.

    On CUDA the first call per `compile_key` (everything the binary depends on)
    compiles `kernel` with the launch arguments, so the launch reuses the binary.
    Other platforms return `default`.
    """
    if not current_platform.is_cuda():
        return default
    index = _device_index(device)
    key = (kernel, index, *compile_key)
    programs_per_cu = _MATERIALIZE_PROGRAMS_PER_CU.get(key)
    if programs_per_cu is None:
        compiled = kernel.warmup(*args, **kwargs, grid=(1,))
        compiled._init_handles()
        programs_per_cu = _cuda_programs_per_sm(compiled, index)
        _MATERIALIZE_PROGRAMS_PER_CU[key] = programs_per_cu
    return programs_per_cu


def replayssm_materialize_num_programs(
    device: torch.device, num_items: int, programs_per_cu: int
) -> int:
    """Persistent grid size for up to `num_items` materialize work items."""
    max_programs = programs_per_cu * num_compute_units(_device_index(device))
    return max(1, min(num_items, max_programs))


def get_replayssm_config(kernel: str, **shape) -> tuple:
    """Return the tuned launch config for `kernel`.

    kernel: "mamba2_output_only", "mamba2_verify", "gdn_decode" or "gdn_verify". `shape`
    carries the keying dims (dstate; `L` for the buffer length, default 16; for
    "gdn_decode", `fp32_rings` and `num_state_heads` = decode rows x value
    heads; for "mamba2_verify", num_state_heads, query_len, state_fp32 and
    can_mma, returning (MMA width or zero for vector, block_m, num_warps,
    narrow_loads);
    for "gdn_verify", `num_state_heads` = verify rows x value heads,
    `head_k_dim`, `head_v_dim`, `query_len` = tokens per row and `state_fp32`,
    returning `("fp32", block_v, block_k, block_k_fold, num_stages)` or
    `("tile", block_v)`); hardware is auto-detected.
    """
    if kernel == "mamba2_verify":
        return _mamba2_verify(
            shape["num_state_heads"],
            shape["query_len"],
            shape["state_fp32"],
            shape["can_mma"],
        )
    bw = _is_blackwell()
    if kernel == "mamba2_output_only":
        return _mamba2_output_only(shape["dstate"], shape.get("L", 16), bw)
    if kernel == "gdn_decode":
        return _gdn_decode(
            bw, shape.get("fp32_rings", False), shape.get("num_state_heads", 0)
        )
    if kernel == "gdn_verify":
        return _gdn_verify(
            bw,
            shape["num_state_heads"],
            shape["head_k_dim"],
            shape["head_v_dim"],
            shape["query_len"],
            shape["state_fp32"],
        )
    raise ValueError(f"unknown ReplaySSM kernel config key: {kernel}")
