# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 / MXFP8 weight-only grouped expert GEMM of the Ergo XPU routed
experts (W4A16 / W8A16: bf16 activations).

XPU-only module (no counterpart in `nvidia/` or `amd/`): a copy of the Beam
XPU NVFP4 W4A16 kernel (`vllm/models/beam/xpu/nvfp4_moe.py`, itself adapted
from `fused_moe_nvfp4_emulation_kernel`) for OCP MX weights:

- MXFP4: e2m1 pairs packed along K `[E, N, K // 2]` (low nibble: even K
  index); MXFP8: e4m3 bytes `[E, N, K]`;
- one e8m0 scale per 32 weights along K `[E, N, K // 32]` (value
  `2^(code - 127)`), no global scale.

A dequantized weight (e2m1 or e4m3 times a power of two) is exact in bf16, so
both MXFP4 paths (split-dots below `split_dots_bound` rows per expert, default
above) multiply the same bf16 values; they differ only in the order of the
fp32 accumulation. MXFP8 has the default path only. Launches (weight tile,
warps, stages, tensor-descriptor weight loads) are tuned offline per device,
format and shape in `configs/` next to this module (`mx_moe_launch`).
"""

import functools
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.fused_moe import write_zeros_to_output
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _e2m1_inline,
)
from vllm.triton_utils import (
    tensor_descriptor_compatible,
    tl,
    triton,
    use_tensor_descriptor,
)
from vllm.triton_utils.allocation import set_triton_allocator
from vllm.utils.platform_utils import get_device_name_as_file_name

logger = init_logger(__name__)

# OCP MX block size along K: one e8m0 scale per 32 weights.
GROUP_SIZE = 32

# Rows (token x slot) per expert below which an MXFP4 batch takes the
# split-dots path, by hidden size (`split_dots_bound`). One bound serves both
# GEMMs, and it uses the mean rows per expert.
SPLIT_DOTS_SMALL_HIDDEN_BOUND = 16
SPLIT_DOTS_LARGE_HIDDEN_BOUND = 64
SPLIT_DOTS_LARGE_HIDDEN = 4608


def _rows_per_expert(num_tokens: int, top_k: int, num_experts: int) -> int:
    return triton.cdiv(num_tokens * top_k, max(num_experts, 1))


def split_dots_bound(hidden: int) -> int:
    """Rows per expert below which the split-dots path is used at hidden
    size `hidden`."""
    if hidden >= SPLIT_DOTS_LARGE_HIDDEN:
        return SPLIT_DOTS_LARGE_HIDDEN_BOUND
    return SPLIT_DOTS_SMALL_HIDDEN_BOUND


def use_split_dots(
    num_tokens: int, top_k: int, num_experts: int, hidden: int, packed: bool
) -> bool:
    """Whether an MXFP4 (`packed`) batch takes the split-dots path: fewer
    rows per expert than `split_dots_bound(hidden)`."""
    return packed and _rows_per_expert(
        num_tokens, top_k, num_experts
    ) < split_dots_bound(hidden)


def split_dots_config(num_tokens: int, top_k: int, num_experts: int) -> dict:
    """Launch config of the split-dots path: a row block of about one
    expert's rows (16 to 64) and 128 x 128 weight tiles over 8 warps."""
    rows_per_expert = _rows_per_expert(num_tokens, top_k, num_experts)
    return {
        "BLOCK_SIZE_M": min(64, max(16, triton.next_power_of_2(rows_per_expert))),
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 2,
    }


def default_config(num_tokens: int, num_local_experts: int) -> dict:
    """Launch config of the default path for a batch of `num_tokens` tokens
    over `num_local_experts` experts: the bf16 tiles of `get_default_config`
    with its warps and stages."""
    m = num_tokens
    if m <= 32:
        block_m = 16
    elif m <= 96:
        block_m = 32
    elif m <= 512:
        block_m = 64
    else:
        block_m = 128
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 64 if m <= 64 else 128,
        "BLOCK_SIZE_K": 128 if m <= 64 else 64,
        "GROUP_SIZE_M": 16 if m // max(num_local_experts, 1) > 128 else 1,
        "num_warps": 4 if m <= 128 else 8,
        "num_stages": 4 if m <= 32 else 3,
    }


def use_mx_moe_td(
    weight: torch.Tensor, use_td: bool | None = None, tuned_td: bool = False
) -> bool:
    """Whether `mx_moe_w16` loads the weight tiles of `weight` through a
    tensor descriptor: `use_td` if given, else `VLLM_TRITON_USE_TD` (1 / 0) if
    set, else `tuned_td`, the choice of the tuned launch (`mx_moe_launch`)."""
    if use_td is None:
        use_td = envs.VLLM_TRITON_USE_TD
        if use_td is None:
            use_td = tuned_td
    return use_tensor_descriptor(use_td) and tensor_descriptor_compatible(weight)


def mx_moe_config(
    num_tokens: int,
    top_k: int,
    num_global_experts: int,
    num_local_experts: int,
    hidden: int,
    packed: bool,
) -> tuple[dict, bool]:
    """`(config, split_dots)` of a batch of `num_tokens` tokens routed to
    `top_k` of `num_global_experts` experts (`num_local_experts` here) at
    hidden size `hidden`, MXFP4 if `packed` else MXFP8. One config serves both
    GEMMs; `config["BLOCK_SIZE_M"]` is the row block of
    `moe_align_block_size`."""
    if use_split_dots(num_tokens, top_k, num_global_experts, hidden, packed):
        return split_dots_config(num_tokens, top_k, num_global_experts), True
    return default_config(num_tokens, num_local_experts), False


# Tuned launch files of `mx_moe_w16`, one per device, format, expert count and
# TP-sharded intermediate width: `configs/E=<experts>,N=<width>,dtype=<mxfp4|
# mxfp8>,device_name=<get_device_name_as_file_name()>.json`. Keys are the first
# token count of each launch; a batch takes the largest key not above its
# token count. Each entry has the path, row block, tile and `USE_TD` of the up
# (`fc1`) and down (`fc2`) projection; `USE_TD` is true only where descriptor
# loads were measured faster than pointer loads.
TUNED_LAUNCH_DIR = Path(__file__).parent / "configs"


def tuned_launch_file(num_experts: int, intermediate: int, dtype: str) -> Path:
    """This device's tuned launch file for `num_experts` `dtype` experts of
    `intermediate` (TP-sharded) width."""
    device = get_device_name_as_file_name()
    return TUNED_LAUNCH_DIR / (
        f"E={num_experts},N={intermediate},dtype={dtype},device_name={device}.json"
    )


@functools.cache
def _read_tuned_launches(path: Path) -> dict[int, dict] | None:
    if not path.is_file():
        return None
    logger.info("Using Ergo XPU MX MoE launches from %s", path)
    with open(path) as f:
        doc = json.load(f)
    return {int(k): v for k, v in doc.items() if k != "triton_version"}


def mx_moe_launch(
    num_tokens: int,
    top_k: int,
    num_global_experts: int,
    num_local_experts: int,
    hidden: int,
    intermediate: int,
    packed: bool,
) -> tuple[dict, bool, dict, dict]:
    """`(config, split_dots, up, down)` of a batch of `num_tokens` tokens:
    `mx_moe_config`, and for each GEMM `{"tile", "td"}`, the weight tile
    `(BLOCK_SIZE_N, BLOCK_SIZE_K, num_warps, num_stages)` and descriptor
    choice of this device's tuned launch file when its entry has the same
    path and row block; else the config's tile (`None`) and pointer loads."""
    config, split = mx_moe_config(
        num_tokens, top_k, num_global_experts, num_local_experts, hidden, packed
    )
    path = tuned_launch_file(
        num_local_experts, intermediate, "mxfp4" if packed else "mxfp8"
    )
    launches = _read_tuned_launches(path) or {}
    start = max((t for t in launches if t <= num_tokens), default=None)
    if start is not None:
        gemms = [launches[start][name] for name in ("fc1", "fc2")]
        if all(
            (g["SPLIT_DOTS"], g["BLOCK_SIZE_M"]) == (split, config["BLOCK_SIZE_M"])
            for g in gemms
        ):
            up, down = (
                {
                    "tile": (
                        g["BLOCK_SIZE_N"],
                        g["BLOCK_SIZE_K"],
                        g["num_warps"],
                        g["num_stages"],
                    ),
                    "td": g["USE_TD"],
                }
                for g in gemms
            )
            return config, split, up, down
    return config, split, {"tile": None, "td": False}, {"tile": None, "td": False}


@triton.jit
def _e8m0_to_f32(raw):
    """`2^(code - 127)` of e8m0 scales stored as uint8 (codes 1-254; code 0
    decodes to 0 instead of 2^-127 and 255 to inf instead of NaN)."""
    return (raw.to(tl.int32) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _split_dots_step(
    accumulator,
    a_ptrs,
    raw_bytes,
    s_ptrs,
    token_mask,
    k_left,
    stride_ak,
    block_k_diviable: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    group_size: tl.constexpr,
    compute_type: tl.constexpr,
):
    """One K step of the MXFP4 SPLIT_DOTS path: `accumulator` plus the even
    and the odd K indices of the A rows (`a_ptrs`: the even ones) times the
    weight tile `raw_bytes` [BLOCK_SIZE_N, BLOCK_SIZE_K // 2] (low nibble:
    even K index) with its e8m0 scales at `s_ptrs` [BLOCK_SIZE_N,
    BLOCK_SIZE_K // group_size]. `k_left`: the K indices from this step on."""
    GROUPS: tl.constexpr = BLOCK_SIZE_K // group_size
    if block_k_diviable:
        a_mask = token_mask[:, None]
        scale_raw = tl.load(s_ptrs)
    else:
        offs_k_packed = tl.arange(0, BLOCK_SIZE_K // 2)
        # K is even, so an even index below k_left has its odd one too.
        a_mask = token_mask[:, None] & (2 * offs_k_packed[None, :] < k_left)
        offs_g = tl.arange(0, GROUPS)
        scale_raw = tl.load(s_ptrs, mask=offs_g[None, :] * group_size < k_left, other=0)
    a_even = tl.load(a_ptrs, mask=a_mask, other=0.0)
    a_odd = tl.load(a_ptrs + stride_ak, mask=a_mask, other=0.0)
    # The scale of K index pair j (2j, 2j + 1) is scale[:, j // (group / 2)].
    scale = _e8m0_to_f32(scale_raw)
    scale = tl.reshape(
        tl.broadcast_to(scale[:, :, None], (BLOCK_SIZE_N, GROUPS, group_size // 2)),
        (BLOCK_SIZE_N, BLOCK_SIZE_K // 2),
    )
    w_even = (_e2m1_inline(raw_bytes & 0x0F) * scale).to(compute_type)
    w_odd = (_e2m1_inline((raw_bytes >> 4) & 0x0F) * scale).to(compute_type)
    accumulator = tl.dot(a_even, tl.trans(w_even), acc=accumulator)
    return tl.dot(a_odd, tl.trans(w_odd), acc=accumulator)


@triton.jit
def _mx_moe_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scale_ptr,
    topk_weights_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    # Strides: A [M, K]
    stride_am,
    stride_ak,
    # Strides: B [E, N, K bytes], passed as (expert, K bytes, N)
    stride_be,
    stride_bk,
    stride_bn,
    # Strides: C [M, topk, N]
    stride_cm,
    stride_cn,
    # Strides: B_scale [E, N, K // group_size], passed as (expert, K-scale, N)
    stride_bse,
    stride_bsk,
    stride_bsn,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    group_size: tl.constexpr,
    PACKED: tl.constexpr,
    SPLIT_DOTS: tl.constexpr = False,
    USE_TD: tl.constexpr = False,
):
    """Fused MoE GEMM over OCP MX weights, dequantized to `compute_type`.

    Activations A are bf16 / fp16. Weights B are uint8: packed e2m1 pairs
    [E, N, K // 2] (PACKED, MXFP4; low nibble: even K index) or e4m3 bytes
    [E, N, K] (MXFP8). B_scale holds e8m0 scales [E, N, K // group_size] (as
    uint8). Per element: w = decode(code) * 2^(scale - 127).

    Default path: each weight tile is loaded once N-major, decoded and scaled
    (MXFP4: both nibbles, joined by tl.interleave), and transposed to
    [BLOCK_SIZE_K, BLOCK_SIZE_N] for tl.dot.

    SPLIT_DOTS (MXFP4, small batches) keeps the two nibbles apart: the even
    and odd K indices of the tile are two [BLOCK_SIZE_N, BLOCK_SIZE_K // 2]
    weight tiles, each multiplied (tl.dot) with the matching strided columns
    of A, so there is no interleave.

    USE_TD loads the weight tiles through a tensor descriptor over the
    expert's [N, K bytes]; A, the scales and C stay pointer accesses.
    """
    BLOCK_SIZE_KB: tl.constexpr = BLOCK_SIZE_K // 2 if PACKED else BLOCK_SIZE_K
    KB: tl.constexpr = K // 2 if PACKED else K
    block_k_diviable: tl.constexpr = K % BLOCK_SIZE_K == 0

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    offs_token_id = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + offs_token_id).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        write_zeros_to_output(
            c_ptr,
            stride_cm,
            stride_cn,
            pid_n,
            N,
            offs_token,
            token_mask,
            BLOCK_SIZE_M,
            BLOCK_SIZE_N,
            compute_type,
        )
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_kb = tl.arange(0, BLOCK_SIZE_KB)

    if SPLIT_DOTS:
        # A pointers: even K indices [BLOCK_SIZE_M, BLOCK_SIZE_K // 2]; the
        # odd ones are one stride_ak further.
        a_ptrs = a_ptr + (
            offs_token[:, None] // top_k * stride_am + 2 * offs_kb[None, :] * stride_ak
        )
        GROUPS: tl.constexpr = BLOCK_SIZE_K // group_size
        offs_g = tl.arange(0, GROUPS)
        s_ptrs = (
            b_scale_ptr
            + off_experts * stride_bse
            + offs_bn[:, None] * stride_bsn
            + offs_g[None, :] * stride_bsk
        )
    else:
        a_ptrs = a_ptr + (
            offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
        )

    # B pointers: [BLOCK_SIZE_N, BLOCK_SIZE_KB], N-major.
    b_ptrs = (
        b_ptr
        + off_experts * stride_be
        + offs_bn[:, None] * stride_bn
        + offs_kb[None, :] * stride_bk
    )
    # Weight bytes per scale along K.
    group_size_bytes: tl.constexpr = group_size // 2 if PACKED else group_size

    if USE_TD:
        b_desc = tl.make_tensor_descriptor(
            base=b_ptr + off_experts * stride_be,
            shape=(N, KB),
            strides=(stride_bn, stride_bk),
            block_shape=(BLOCK_SIZE_N, BLOCK_SIZE_KB),
        )

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    if SPLIT_DOTS:
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if USE_TD:
                raw_bytes = b_desc.load([pid_n * BLOCK_SIZE_N, k * BLOCK_SIZE_KB])
            elif block_k_diviable:
                raw_bytes = tl.load(b_ptrs)
            else:
                kb_mask = offs_kb[None, :] < KB - k * BLOCK_SIZE_KB
                raw_bytes = tl.load(b_ptrs, mask=kb_mask, other=0)
            accumulator = _split_dots_step(
                accumulator,
                a_ptrs,
                raw_bytes,
                s_ptrs,
                token_mask,
                K - k * BLOCK_SIZE_K,
                stride_ak,
                block_k_diviable,
                BLOCK_SIZE_N,
                BLOCK_SIZE_K,
                group_size,
                compute_type,
            )
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_KB * stride_bk
            s_ptrs += GROUPS * stride_bsk
    else:
        for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if block_k_diviable:
                a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < K - k * BLOCK_SIZE_K),
                    other=0.0,
                )
            if not block_k_diviable:
                kb_mask = offs_kb[None, :] < KB - k * BLOCK_SIZE_KB
            if USE_TD:
                raw_bytes = b_desc.load([pid_n * BLOCK_SIZE_N, k * BLOCK_SIZE_KB])
            elif block_k_diviable:
                raw_bytes = tl.load(b_ptrs)
            else:
                raw_bytes = tl.load(b_ptrs, mask=kb_mask, other=0)

            # e8m0 scales [BLOCK_SIZE_N, BLOCK_SIZE_KB], one per
            # group_size_bytes weight bytes.
            b_scale_ptrs = (
                b_scale_ptr
                + off_experts * stride_bse
                + offs_bn[:, None] * stride_bsn
                + ((offs_kb[None, :] + BLOCK_SIZE_KB * k) // group_size_bytes)
                * stride_bsk
            )
            if block_k_diviable:
                b_scale_raw = tl.load(b_scale_ptrs)
            else:
                b_scale_raw = tl.load(b_scale_ptrs, mask=kb_mask, other=0)
            b_scale = _e8m0_to_f32(b_scale_raw)

            if PACKED:
                low = _e2m1_inline(raw_bytes & 0x0F)
                high = _e2m1_inline((raw_bytes >> 4) & 0x0F)
                b = tl.trans(tl.interleave(low * b_scale, high * b_scale))
            else:
                w = tl.cast(raw_bytes, tl.float8e4nv, bitcast=True).to(tl.float32)
                b = tl.trans(w * b_scale)
            accumulator = tl.dot(a, b.to(compute_type), acc=accumulator)

            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_KB * stride_bk

    if MUL_ROUTED_WEIGHT:
        moe_weight = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0)
        accumulator = accumulator * moe_weight[:, None]

    accumulator = accumulator.to(compute_type)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, accumulator, mask=c_mask)


def mx_moe_w16(
    a: torch.Tensor,
    weight: torch.Tensor,
    block_scale: torch.Tensor,
    out: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    top_k: int,
    config: Mapping[str, Any],
    split_dots: bool = False,
    use_td: bool | None = None,
    topk_weights: torch.Tensor | None = None,
    tile: tuple[int, int, int, int] | None = None,
    tuned_td: bool = False,
):
    """`out[m, j] = a[m] @ W[e].T` (times `topk_weights[m * top_k + j]` if
    given) for each flat row `r = m * top_k + j` that `sorted_token_ids`
    lists in a block of expert `e` of `expert_ids` (-1: the rows are
    zeroed); unlisted rows of `out` are left unset.

    Tensor contract:
        a: `[M, K]` bf16 (or fp16) activations, unquantized.
        weight: MXFP4 `[E, N, K // 2]` uint8, two e2m1 values per byte along
            K (low nibble: even K index), or MXFP8 `[E, N, K]` e4m3 (as
            `torch.float8_e4m3fn` or its uint8 view); the checkpoint layout.
        block_scale: `[E, N, K // 32]` e8m0 scales, as `torch.float8_e8m0fnu`
            or its uint8 view.
        out: `[M, top_k, N]` contiguous, `a.dtype`.
        sorted_token_ids, expert_ids, num_tokens_post_padded: the
            `moe_align_block_size` output for `config["BLOCK_SIZE_M"]`.
        topk_weights: `[M * top_k]` fp32 routing weights, applied to the
            fp32 accumulator, or None.

    `config` holds `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`,
    `GROUP_SIZE_M` and optionally `num_warps`, `num_stages`, `grf_mode` (see
    `mx_moe_config`). The weight tiles load through a tensor descriptor where
    `use_mx_moe_td(weight, use_td, tuned_td)`. The weight tile and its warps
    and stages are `tile` if given (`mx_moe_launch`), else the config's.
    `split_dots` (MXFP4 only) selects the split-dots path. Returns the
    launched kernel.
    """
    assert a.dim() == 2 and a.dtype in (torch.bfloat16, torch.float16)
    assert out.dtype == a.dtype and out.is_contiguous()
    m, k = a.shape
    num_experts, n = weight.shape[:2]
    if weight.dtype == torch.float8_e4m3fn:
        weight = weight.view(torch.uint8)
        packed = False
    else:
        assert weight.dtype == torch.uint8 and weight.shape[2] * 2 == k
        packed = True
    assert weight.shape[2] == (k // 2 if packed else k)
    assert not split_dots or packed
    assert out.shape == (m, top_k, n)
    if block_scale.dtype == torch.float8_e8m0fnu:
        block_scale = block_scale.view(torch.uint8)
    assert block_scale.dtype == torch.uint8
    assert block_scale.shape == (num_experts, n, k // GROUP_SIZE)
    block_m = config["BLOCK_SIZE_M"]
    td = use_mx_moe_td(weight, use_td, tuned_td)
    block_n, block_k, num_warps, num_stages = tile or (
        config["BLOCK_SIZE_N"],
        config["BLOCK_SIZE_K"],
        config.get("num_warps", 4),
        config.get("num_stages", 2),
    )
    # Whole scale groups per K tile on the split-dots path; 16-byte
    # descriptor blocks.
    assert not split_dots or block_k % GROUP_SIZE == 0, (block_k, config)
    assert not td or block_k >= 32, (block_k, config)
    em = sorted_token_ids.size(0)
    if m < block_m:
        em = min(em, m * top_k * block_m)

    grid = (triton.cdiv(em, block_m) * triton.cdiv(n, block_n),)
    if td:
        # On every launch: Triton's allocator is a per-thread ContextVar.
        set_triton_allocator(a.device)
    extra = {"grf_mode": config["grf_mode"]} if "grf_mode" in config else {}
    return _mx_moe_kernel[grid](
        a,
        weight,
        out,
        block_scale,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n,
        k,
        em,
        m * top_k,
        a.stride(0),
        a.stride(1),
        # weight is [E, N, K bytes]: swap N and K strides so the kernel
        # indexes [K, N].
        weight.stride(0),
        weight.stride(2),
        weight.stride(1),
        out.stride(1),
        out.stride(2),
        block_scale.stride(0),
        block_scale.stride(2),
        block_scale.stride(1),
        BLOCK_SIZE_M=block_m,
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=topk_weights is not None,
        top_k=top_k,
        compute_type=tl.bfloat16 if a.dtype == torch.bfloat16 else tl.float16,
        group_size=GROUP_SIZE,
        PACKED=packed,
        SPLIT_DOTS=split_dots,
        USE_TD=td,
        BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=block_k,
        num_warps=num_warps,
        num_stages=num_stages,
        **extra,
    )
