# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102, SIM108
"""Unified-attention Gluon kernel for Inkling 2 prefill on ROCm gfx950; the
launcher is `ua_attention.py`.

A fork of AITER's gfx950 Gluon unified-attention kernel
(https://github.com/ROCm/aiter, commit 581579ab5,
aiter/ops/triton/_gluon_kernels/gfx950/attention/unified_attention.py, itself
adapted from vLLM's triton_unified_attention.py) with Inkling 2's
relative-position bias, a natural-log LSE and its gate + sink epilogue.
Changes, all marked "Inkling2":
- every score tile is SCALE * qk + bias, the bias computed in the kernel from
  the per-token r and the transposed projection (`_fold_bias_to_shared`,
  `_score_tile`); key tiles beyond the bias extent run in their own loop
  without it;
- P is rounded to nearest before the PV dot (AITER truncates);
- the epilogue writes o * sigmoid(gate) * sigmoid(lse - sink) per token and
  head to `output_ptr` (laid out (tokens, heads * head size)) and stores only
  the block's own tokens;
- imports come from `vllm.triton_utils` and AITER's `strip_annotate` is copied
  in, so the kernel needs no AITER install;
- removed, as the launcher pins them off: the decode fast path (ALL_DECODE),
  split-KV (NUM_SPLITS) with store_partial, the single-buffer loop, the
  pre-shuffled cache (SHUFFLED_KV_CACHE), softcap, the per-head sink path,
  non-causal masking, direct block indexing (REMOVE_INDIRECT_ACCESS), the
  q/k/v descale and output scale (the scores arrive scaled), and AITER's
  epilogue (store_output, FP8 output clamp).
Everything else is AITER's code, including the FP8 KV-cache and buffer-op paths,
apart from unmarked edits vLLM's linters require (docstring placement,
comparison order, import order) and the reindentation the removals leave.

The AITER source is under the MIT License:

    Copyright © Advanced Micro Devices, Inc. All rights reserved.

    MIT License

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

from packaging.version import Version

# Inkling2: vLLM's Triton handles instead of direct triton / AITER imports
from vllm.triton_utils import aggregate, gl, gluon, tl, triton


def strip_annotate(cls):
    """Inkling2: copied from AITER (aiter/ops/triton/utils/common_utils.py).
    Neutralize '__annotate__' so Triton's aggregate hash walker skips it: on
    Python 3.14 (PEP 649) it is the compiler-generated annotate function, which
    the JIT's 'record_reference' rejects. No-op on Python < 3.14."""
    _ = cls.__annotations__
    cls.__annotate__ = None
    return cls


triton_version = Version(triton.__version__)
TRITON_BEYOND_37 = gl.constexpr(triton_version >= Version("3.7"))


# Triton 3.7 renamed gl.thread_barrier to gl.barrier.
if hasattr(gl, "barrier"):

    @gluon.jit
    def _barrier():
        gl.barrier()

else:

    @gluon.jit
    def _barrier():
        gl.thread_barrier()


def _async_copy_accepts_distributed_layout() -> bool:
    # The offset_bases KV-load path builds a DistributedLinearLayout for the
    # async_copy offsets. Triton >=3.8 accepts that; 3.7.x's async_copy requires
    # BlockedLayout/SliceLayout. Detect by inspecting the op's source (version
    # numbers alone aren't reliable across ROCm forks / dev builds).
    try:
        import inspect

        from triton.experimental.gluon.language.amd.cdna4 import async_copy

        src = inspect.getsource(async_copy.global_load_to_shared)
    except (OSError, TypeError, ImportError, AttributeError):
        return False
    return "DistributedLayout" in src


# Use the offset_bases / DistributedLinearLayout KV-load path only when async_copy
# accepts it; otherwise fall back to the BlockedLayout path (works everywhere).
ASYNC_COPY_SUPPORTS_DISTRIBUTED = _async_copy_accepts_distributed_layout()

_MAX_PROPAGATE_NAN_ALL = gl.constexpr(tl.PropagateNan.ALL)


@gluon.jit
def elementwise_max_prop_nan(a, b):
    return gl.maximum(a, b, propagate_nan=_MAX_PROPAGATE_NAN_ALL)


@gluon.jit
def reduce_max_prop_nan(input, axis=None, keep_dims=False):
    """Reduce-max that propagates NaN. Skipping NaN handling is extra work on AMD."""
    return gl.reduce(input, axis, elementwise_max_prop_nan, keep_dims=keep_dims)


@gluon.constexpr_function
def _offset_bases_to_blocked(offset_bases, contiguity, num_warps, warp_size, shape):
    """Derive a DistributedLinearLayout from a PaddedSharedLayout's offset_bases.

    Mirrors Triton's CoalesceAsyncCopy pass for CDNA4:
      1) First log2(contiguity) bases - reg  (contiguous elements per vector load)
      2) Next  log2(warp_size) bases  - lane (64 threads per warp)
      3) Next  log2(num_warps) bases  - warp
      4) Any remaining bases          - appended to reg
    """
    rank = len(shape)
    lg2_c = contiguity.bit_length() - 1
    lg2_nw = num_warps.bit_length() - 1
    lg2_ws = warp_size.bit_length() - 1

    i = 0
    reg_bases = offset_bases[i : i + lg2_c]
    i += lg2_c
    lane_bases = offset_bases[i : i + lg2_ws]
    i += lg2_ws
    warp_bases = offset_bases[i : i + lg2_nw]
    i += lg2_nw
    warp_bases = warp_bases + [[0] * rank] * (lg2_nw - len(warp_bases))
    reg_bases = reg_bases + offset_bases[i:]

    return gl.DistributedLinearLayout(
        reg_bases=reg_bases,
        lane_bases=lane_bases,
        warp_bases=warp_bases,
        block_bases=[],
        shape=shape,
    )


@gluon.constexpr_function
def _padded_pair(n0, n1, CONTIGUITY, NUM_WARPS, WARP_SIZE, padding):
    """Shared + load layout for a tile whose dim0 is the contiguous axis in memory.

    dim0 keeps identity bases, dim1's bases are cyclically rotated by the lane bits
    dim0 leaves over, which is what moves consecutive rows off the same LDS bank.
    """
    lg0 = n0.bit_length() - 1
    lg1 = n1.bit_length() - 1
    lane0 = lg0 - (CONTIGUITY.bit_length() - 1)
    bases = [[1 << i, 0] for i in range(lg0)] + [
        [0, 1 << ((i + lane0) % lg1)] for i in range(lg1)
    ]
    shared = gl.PaddedSharedLayout(
        interval_padding_pairs=[padding],
        offset_bases=bases,
        cga_layout=[],
        shape=[n0, n1],
    )
    blocked = _offset_bases_to_blocked(
        bases, CONTIGUITY, NUM_WARPS, WARP_SIZE, [n0, n1]
    )
    return blocked, shared


@gluon.constexpr_function
def _padded_kv_layouts(HEAD_SIZE, TILE_SIZE, NUM_WARPS, C, WARP_SIZE, FP8_KV):
    """Plain cache: padded shared layouts with a rotated basis, and the matching
    load layouts derived from the same bases the way CoalesceAsyncCopy would."""
    LG2_HS = HEAD_SIZE.bit_length() - 1
    LG2_TS = TILE_SIZE.bit_length() - 1
    LG2_NW = NUM_WARPS.bit_length() - 1
    LG2_WS = WARP_SIZE.bit_length() - 1

    # CDNA4 WARP_SIZE=64 -> 6 lane bits, split between the HEAD_SIZE and TILE_SIZE dims
    hs_lane = LG2_HS - (
        C.bit_length() - 1
    )  # lane bits on the HEAD_SIZE (contiguous) dim
    ts_lane = LG2_WS - hs_lane  # remaining lane bits for the TILE_SIZE dim
    ts_reg = LG2_TS - ts_lane - LG2_NW  # leftover reg bits for the TILE_SIZE dim

    # K shared [HEAD_SIZE, TILE_SIZE]
    blocked_k, shared_k = _padded_pair(
        HEAD_SIZE,
        TILE_SIZE,
        C,
        NUM_WARPS,
        WARP_SIZE,
        [1024, 16] if FP8_KV else [512, 8],
    )

    # V shared [TILE_SIZE, HEAD_SIZE] cannot reuse _padded_pair: dim1 (HEAD_SIZE)
    # is the identity one here, and dim0 (TILE_SIZE) rotates by v_N only within a
    # window of v_M bits, bits above v_M staying identity.
    if HEAD_SIZE <= TILE_SIZE:
        v_N = 1
    elif ts_reg >= ts_lane:
        v_N = LG2_NW + ts_reg
    else:
        v_N = LG2_NW
    v_M = v_N + ts_lane

    v_offset = [[0, 1 << i] for i in range(LG2_HS)] + [
        ([1 << ((i + v_N) % v_M), 0] if i < v_M else [1 << i, 0]) for i in range(LG2_TS)
    ]
    shared_v = gl.PaddedSharedLayout(
        interval_padding_pairs=[[1024, 32] if FP8_KV else [512, 32]],
        offset_bases=v_offset,
        cga_layout=[],
        shape=[TILE_SIZE, HEAD_SIZE],
    )
    blocked_v = _offset_bases_to_blocked(
        v_offset, C, NUM_WARPS, WARP_SIZE, [TILE_SIZE, HEAD_SIZE]
    )
    return blocked_k, blocked_v, shared_k, shared_v


@gluon.constexpr_function
def _legacy_kv_layouts(HEAD_SIZE, NUM_WARPS, C, WARP_SIZE, FP8_KV):
    """Fallback for a triton whose async_copy will not take a linear load layout:
    plain blocked loads over XOR-swizzled shared memory."""
    HEAD_SIZE_DIV = HEAD_SIZE // C
    blocked_v = gl.BlockedLayout(
        size_per_thread=[1, C],
        threads_per_warp=[WARP_SIZE // HEAD_SIZE_DIV, HEAD_SIZE_DIV],
        warps_per_cta=[NUM_WARPS, 1],
        order=[1, 0],
    )
    blocked_k = gl.BlockedLayout(
        size_per_thread=[C, 1],
        threads_per_warp=[HEAD_SIZE_DIV, WARP_SIZE // HEAD_SIZE_DIV],
        warps_per_cta=[1, NUM_WARPS],
        order=[0, 1],
    )
    shared_k = gl.SwizzledSharedLayout(vec=C, per_phase=2, max_phase=8, order=[0, 1])
    shared_v = gl.SwizzledSharedLayout(
        vec=C, per_phase=1, max_phase=1 if not FP8_KV else 8, order=[1, 0]
    )
    return blocked_k, blocked_v, shared_k, shared_v


@gluon.constexpr_function
def _make_cdna4_kv_load_layouts(
    HEAD_SIZE,
    TILE_SIZE,
    NUM_WARPS,
    FP8_KV,
    WARP_SIZE=64,
):
    """Load and shared layouts for CDNA4 async KV cache loading, as
    (blocked_k, blocked_v, shared_k, shared_v).

    Two paths (Inkling2: AITER's pre-shuffled cache path removed):
     - regular k cache with padded shared layout
     - swizzled shared layout
    """
    # elements per 128-bit vector load
    CONTIGUITY = 16 if FP8_KV else 8

    if TRITON_BEYOND_37 and ASYNC_COPY_SUPPORTS_DISTRIBUTED:
        return _padded_kv_layouts(
            HEAD_SIZE, TILE_SIZE, NUM_WARPS, CONTIGUITY, WARP_SIZE, FP8_KV
        )
    return _legacy_kv_layouts(HEAD_SIZE, NUM_WARPS, CONTIGUITY, WARP_SIZE, FP8_KV)


@aggregate
@strip_annotate
class AttentionConfig:
    """Layouts and derived constants for the unified attention kernel."""

    ARCH_NAME: gl.constexpr
    HEAD_SIZE: gl.constexpr
    BLOCK_SIZE: gl.constexpr
    BLOCK_M: gl.constexpr
    TILE_SIZE: gl.constexpr
    NUM_KV_BLOCKS: gl.constexpr
    NUM_QUERY_HEADS: gl.constexpr
    NUM_KV_HEADS: gl.constexpr
    SLIDING_WINDOW: gl.constexpr
    NUM_QUERIES_PER_KV: gl.constexpr
    BLOCK_Q: gl.constexpr
    RCP_LN2: gl.constexpr
    WARP_SIZE: gl.constexpr
    NUM_WARPS: gl.constexpr
    qk_layout: gl.constexpr
    pv_layout: gl.constexpr

    q_layout: gl.constexpr
    k_layout: gl.constexpr
    v_layout: gl.constexpr
    p_layout: gl.constexpr

    Q_CACHE_MODIFIER: gl.constexpr
    KV_CACHE_MODIFIER: gl.constexpr
    USE_LOAD_BUFFER_OP: gl.constexpr
    USE_STORE_BUFFER_OP: gl.constexpr

    Q_FP8: gl.constexpr
    KV_FP8: gl.constexpr
    DOT_FP8: gl.constexpr
    K_WIDTH_QK: gl.constexpr
    K_WIDTH_PV: gl.constexpr
    NUM_MASKED_TILES: gl.constexpr
    NUM_BUFFERS: gl.constexpr
    MFMA_DIM: gl.constexpr
    # constexpr so the allocated-once vLLM cache strides constant-fold into addressing
    stride_k_cache_0: gl.constexpr
    stride_k_cache_1: gl.constexpr
    stride_k_cache_2: gl.constexpr
    stride_k_cache_3: gl.constexpr
    stride_v_cache_0: gl.constexpr
    stride_v_cache_1: gl.constexpr
    stride_v_cache_2: gl.constexpr
    stride_v_cache_3: gl.constexpr

    @gluon.constexpr_function
    def __init__(
        self,
        ARCH_NAME,
        NUM_WARPS,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        Q_FP8,
        KV_FP8,
        NUM_BUFFERS,
        MFMA_DIM,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
    ):
        self.HEAD_SIZE = gl.constexpr(HEAD_SIZE)
        self.BLOCK_SIZE = gl.constexpr(BLOCK_SIZE)
        self.BLOCK_M = gl.constexpr(BLOCK_M)
        self.NUM_QUERY_HEADS = gl.constexpr(NUM_QUERY_HEADS)
        self.NUM_KV_HEADS = gl.constexpr(NUM_KV_HEADS)
        self.SLIDING_WINDOW = gl.constexpr(SLIDING_WINDOW)
        self.NUM_QUERIES_PER_KV = gl.constexpr(NUM_QUERY_HEADS // NUM_KV_HEADS)
        self.BLOCK_Q = gl.constexpr(BLOCK_Q)
        self.NUM_KV_BLOCKS = gl.constexpr(TILE_SIZE // BLOCK_SIZE)
        self.TILE_SIZE = gl.constexpr(TILE_SIZE)
        self.RCP_LN2 = gl.constexpr(1.4426950408889634)
        self.USE_LOAD_BUFFER_OP = gl.constexpr(USE_LOAD_BUFFER_OP)
        self.USE_STORE_BUFFER_OP = gl.constexpr(USE_STORE_BUFFER_OP)
        self.Q_FP8 = gl.constexpr(Q_FP8)
        self.KV_FP8 = gl.constexpr(KV_FP8)
        self.ARCH_NAME = gl.constexpr(ARCH_NAME)
        self.WARP_SIZE = gl.constexpr(64)
        self.NUM_WARPS = gl.constexpr(NUM_WARPS)
        self.DOT_FP8 = gl.constexpr(self.Q_FP8)
        self.MFMA_DIM = gl.constexpr(MFMA_DIM)
        # CDNA4 shapes: bf16 32x32x16 / 16x16x32, fp8 32x32x64 / 16x16x128.
        if MFMA_DIM == 32:
            mfma_instr = [32, 32, 16] if not self.DOT_FP8 else [32, 32, 64]
        else:
            mfma_instr = [16, 16, 32] if not self.DOT_FP8 else [16, 16, 128]
        # K comes through swizzled LDS: take the widest read a lane can do, 16 B
        self.K_WIDTH_QK = gl.constexpr(16) if self.DOT_FP8 else gl.constexpr(8)
        # P is the QK accumulator, whose contiguous run along the reduction
        # axis is 4 for every shape above, so 4 converts to the operand for
        # free. V is indifferent: ds_read_tr's granularity comes from the
        # instruction.
        self.K_WIDTH_PV = gl.constexpr(4)
        # The PV dot reduces over TILE_SIZE, so the tile has to supply at least the
        # instruction's K
        assert mfma_instr[2] <= TILE_SIZE, (
            f"TILE_SIZE={TILE_SIZE} is below the MFMA K={mfma_instr[2]} of "
            f"{mfma_instr[0]}x{mfma_instr[1]}x{mfma_instr[2]} (MFMA_DIM={MFMA_DIM}): the PV "
            f"dot reduces over TILE_SIZE"
        )
        self.NUM_BUFFERS = gl.constexpr(NUM_BUFFERS)

        # calculate how many masked tiles we need, upper bound
        QUERY_SPAN = gl.constexpr((self.BLOCK_M - 1) // self.NUM_QUERIES_PER_KV + 1)
        self.NUM_MASKED_TILES = gl.constexpr(
            max(1, ((QUERY_SPAN + self.TILE_SIZE - 1) // self.TILE_SIZE))
        )
        self.qk_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                transposed=True,
                instr_shape=mfma_instr,
                warps_per_cta=[NUM_WARPS, 1],
            )
        )

        self.pv_layout = gl.constexpr(
            gl.amd.AMDMFMALayout(
                version=4,
                transposed=True,
                instr_shape=mfma_instr,
                warps_per_cta=[NUM_WARPS, 1],
            )
        )
        self.q_layout = gl.constexpr(
            gl.DotOperandLayout(0, self.qk_layout, self.K_WIDTH_QK)
        )
        self.k_layout = gl.constexpr(
            gl.DotOperandLayout(1, self.qk_layout, self.K_WIDTH_QK)
        )
        self.v_layout = gl.constexpr(
            gl.DotOperandLayout(1, self.pv_layout, self.K_WIDTH_PV)
        )
        self.p_layout = gl.constexpr(
            gl.DotOperandLayout(0, self.pv_layout, self.K_WIDTH_PV)
        )

        self.Q_CACHE_MODIFIER = gl.constexpr(".cg")
        self.KV_CACHE_MODIFIER = gl.constexpr("")
        self.stride_k_cache_0 = gl.constexpr(stride_k_cache_0)
        self.stride_k_cache_1 = gl.constexpr(stride_k_cache_1)
        self.stride_k_cache_2 = gl.constexpr(stride_k_cache_2)
        self.stride_k_cache_3 = gl.constexpr(stride_k_cache_3)
        self.stride_v_cache_0 = gl.constexpr(stride_v_cache_0)
        self.stride_v_cache_1 = gl.constexpr(stride_v_cache_1)
        self.stride_v_cache_2 = gl.constexpr(stride_v_cache_2)
        self.stride_v_cache_3 = gl.constexpr(stride_v_cache_3)


@aggregate
@strip_annotate
class AsyncKVLoaderConfig:
    """Derived blocked / shared-memory layouts for the async KV load path.
    Only tuned for CDNA4. 2D (HEAD_SIZE, TILE_SIZE) / (TILE_SIZE, HEAD_SIZE)
    tile layouts from _make_cdna4_kv_load_layouts.
    """

    blocked_k: gl.constexpr
    blocked_v: gl.constexpr
    shared_k_layout: gl.constexpr
    shared_v_layout: gl.constexpr

    @gluon.constexpr_function
    def __init__(self, cfg):
        blocked_k, blocked_v, shared_k, shared_v = _make_cdna4_kv_load_layouts(
            cfg.HEAD_SIZE,
            cfg.TILE_SIZE,
            cfg.NUM_WARPS,
            cfg.KV_FP8,
            cfg.WARP_SIZE,
        )
        self.blocked_k = gl.constexpr(blocked_k)
        self.blocked_v = gl.constexpr(blocked_v)
        self.shared_k_layout = gl.constexpr(shared_k)
        self.shared_v_layout = gl.constexpr(shared_v)


@aggregate
@strip_annotate
class AsyncKVLoader:
    cfg: AttentionConfig
    kv_cfg: AsyncKVLoaderConfig
    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    block_tables_ptr_shifted: gl.tensor
    block_table_stride: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_base_offset: gl.tensor
    v_base_offset: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        kv_cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        k_shared,
        v_shared,
        k_base_offset,
        v_base_offset,
    ):
        self.cfg = cfg
        self.kv_cfg = kv_cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_base_offset = k_base_offset
        self.v_base_offset = v_base_offset
        self.block_tables_ptr_shifted = block_tables_ptr_shifted
        self.block_table_stride = block_table_stride

    @gluon.jit
    def initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
    ):
        kv_cfg = AsyncKVLoaderConfig(cfg)
        k_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.HEAD_SIZE, cfg.TILE_SIZE]
        v_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.TILE_SIZE, cfg.HEAD_SIZE]
        k_shared = gl.allocate_shared_memory(
            key_cache_ptr.type.element_ty, k_shape, layout=kv_cfg.shared_k_layout
        )
        v_shared = gl.allocate_shared_memory(
            value_cache_ptr.type.element_ty, v_shape, layout=kv_cfg.shared_v_layout
        )

        # Precompute KV load offsets (constant across tiles)
        offs_d_k = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_k)
        )[:, None]
        offs_n_k = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_k)
        )[None, :]
        k_base_offset = (
            kv_head_idx * cfg.stride_k_cache_2
            + offs_d_k * cfg.stride_k_cache_3
            + offs_n_k * cfg.stride_k_cache_1
        )

        offs_d_v = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_v)
        )[None, :]
        offs_n_v = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_v)
        )[:, None]
        v_base_offset = (
            kv_head_idx * cfg.stride_v_cache_2
            + offs_d_v * cfg.stride_v_cache_3
            + offs_n_v * cfg.stride_v_cache_1
        )

        return AsyncKVLoader(
            cfg,
            kv_cfg,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr_shifted,
            block_table_stride,
            k_shared,
            v_shared,
            k_base_offset,
            v_base_offset,
        )

    @gluon.jit
    def load_k_to_shared(self, k_offset, buffer_id=0):
        # Async copy K tile from global to shared memory
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr,
                self.k_base_offset + k_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr + self.k_base_offset + k_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_v_to_shared(self, v_offset, buffer_id=0):
        # Async copy V tile from global to shared memory
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr,
                self.v_base_offset + v_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr + self.v_base_offset + v_offset,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def k_tile(self, buffer_id):
        return self.k_shared.index(buffer_id)

    @gluon.jit
    def v_tile(self, buffer_id):
        return self.v_shared.index(buffer_id)

    @gluon.jit
    def load_k_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        # Wait for async K copy and load from shared memory
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.k_tile(buffer_id), self.cfg.k_layout
            )
        else:
            raw = self.k_tile(buffer_id).load(layout=self.cfg.k_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_v_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        # Wait for async V copy and load from shared memory
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.v_tile(buffer_id), self.cfg.v_layout
            )
        else:
            raw = self.v_tile(buffer_id).load(layout=self.cfg.v_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_block_ids(self, i):
        blk = gl.load(self.block_tables_ptr_shifted + i)
        # For >2 GB caches (not USE_LOAD_BUFFER_OP) this is the one term that can exceed int32
        if self.cfg.USE_LOAD_BUFFER_OP:
            return blk * self.cfg.stride_k_cache_0
        else:
            return blk.to(gl.int64) * self.cfg.stride_k_cache_0


@aggregate
@strip_annotate
class AsyncGatherKVLoader:
    """Async CDNA4 KV loader supporting TILE_SIZE != BLOCK_SIZE.

    Works for:
        TILE_SIZE > BLOCK_SIZE
        TILE_SIZE < BLOCK_SIZE
    """

    cfg: AttentionConfig
    kv_cfg: AsyncKVLoaderConfig
    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    block_tables_ptr_shifted: gl.tensor
    block_table_stride: gl.tensor
    k_shared: gl.shared_memory_descriptor
    v_shared: gl.shared_memory_descriptor
    k_head_d_offset: gl.tensor
    v_head_d_offset: gl.tensor
    offs_n_k: gl.tensor
    offs_n_v: gl.tensor
    num_blocks: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        kv_cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        k_shared,
        v_shared,
        k_head_d_offset,
        v_head_d_offset,
        offs_n_k,
        offs_n_v,
        num_blocks,
    ):
        self.cfg = cfg
        self.kv_cfg = kv_cfg
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.block_tables_ptr_shifted = block_tables_ptr_shifted
        self.block_table_stride = block_table_stride
        self.k_shared = k_shared
        self.v_shared = v_shared
        self.k_head_d_offset = k_head_d_offset
        self.v_head_d_offset = v_head_d_offset
        self.offs_n_k = offs_n_k
        self.offs_n_v = offs_n_v
        self.num_blocks = num_blocks

    @gluon.jit
    def initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
    ):
        kv_cfg = AsyncKVLoaderConfig(cfg)
        k_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.HEAD_SIZE, cfg.TILE_SIZE]
        v_shape: gl.constexpr = [cfg.NUM_BUFFERS, cfg.TILE_SIZE, cfg.HEAD_SIZE]
        k_shared = gl.allocate_shared_memory(
            key_cache_ptr.type.element_ty, k_shape, layout=kv_cfg.shared_k_layout
        )
        v_shared = gl.allocate_shared_memory(
            value_cache_ptr.type.element_ty, v_shape, layout=kv_cfg.shared_v_layout
        )
        offs_d_k = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_k)
        )[:, None]
        offs_n_k = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_k)
        )[None, :]
        k_head_d_offset = (
            kv_head_idx * cfg.stride_k_cache_2 + offs_d_k * cfg.stride_k_cache_3
        )

        offs_d_v = gl.arange(
            0, cfg.HEAD_SIZE, layout=gl.SliceLayout(0, kv_cfg.blocked_v)
        )[None, :]
        offs_n_v = gl.arange(
            0, cfg.TILE_SIZE, layout=gl.SliceLayout(1, kv_cfg.blocked_v)
        )[:, None]
        v_head_d_offset = (
            kv_head_idx * cfg.stride_v_cache_2 + offs_d_v * cfg.stride_v_cache_3
        )

        return AsyncGatherKVLoader(
            cfg,
            kv_cfg,
            key_cache_ptr,
            value_cache_ptr,
            block_tables_ptr_shifted,
            block_table_stride,
            k_shared,
            v_shared,
            k_head_d_offset,
            v_head_d_offset,
            offs_n_k,
            offs_n_v,
            num_blocks,
        )

    @gluon.jit
    def k_tile(self, buffer_id):
        return self.k_shared.index(buffer_id)

    @gluon.jit
    def v_tile(self, buffer_id):
        return self.v_shared.index(buffer_id)

    @gluon.jit
    def load_k_to_shared(self, k_offset, buffer_id=0):
        # load_block_ids returns the (k, v) offset pair
        k_offset_tensor = k_offset[0]
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr,
                k_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.k_shared.index(buffer_id),
                self.key_cache_ptr + k_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_v_to_shared(self, v_offset, buffer_id=0):
        v_offset_tensor = v_offset[1]
        if self.cfg.USE_LOAD_BUFFER_OP:
            gl.amd.cdna4.async_copy.buffer_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr,
                v_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        else:
            gl.amd.cdna4.async_copy.global_load_to_shared(
                self.v_shared.index(buffer_id),
                self.value_cache_ptr + v_offset_tensor,
                cache_modifier=self.cfg.KV_CACHE_MODIFIER,
            )
        gl.amd.cdna4.async_copy.commit_group()

    @gluon.jit
    def load_k_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.k_tile(buffer_id), self.cfg.k_layout
            )
        else:
            raw = self.k_tile(buffer_id).load(layout=self.cfg.k_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_v_from_shared(
        self,
        wait_count,
        target_dtype,
        buffer_id=0,
        skip_wait: gl.constexpr = False,
        RELAXED: gl.constexpr = False,
    ):
        if not skip_wait:
            gl.amd.cdna4.async_copy.wait_group(wait_count)
        # keep the partial vmcnt that a plain .load() widens to vmcnt(0)
        if self.cfg.NUM_WARPS == 1 or RELAXED:
            raw = gl.amd.cdna4.async_copy.load_shared_relaxed(
                self.v_tile(buffer_id), self.cfg.v_layout
            )
        else:
            raw = self.v_tile(buffer_id).load(layout=self.cfg.v_layout)
        return raw.to(target_dtype)

    @gluon.jit
    def load_block_ids(self, i):
        # The loop calls this two tiles ahead of the copy that uses it
        seq_offset_k = i * self.cfg.TILE_SIZE + self.offs_n_k
        seq_offset_v = i * self.cfg.TILE_SIZE + self.offs_n_v
        # clamp so the loop's j+2 prefetch never reads past the block table
        block_table_idx_k = gl.minimum(
            seq_offset_k // self.cfg.BLOCK_SIZE, self.block_table_stride - 1
        ).to(gl.int32)
        block_table_idx_v = gl.minimum(
            seq_offset_v // self.cfg.BLOCK_SIZE, self.block_table_stride - 1
        ).to(gl.int32)
        block_ids_k = gl.amd.cdna4.buffer_load(
            ptr=self.block_tables_ptr_shifted, offsets=block_table_idx_k
        )
        block_ids_v = gl.amd.cdna4.buffer_load(
            ptr=self.block_tables_ptr_shifted, offsets=block_table_idx_v
        )
        within_block_k = (
            seq_offset_k % self.cfg.BLOCK_SIZE
        ) * self.cfg.stride_k_cache_1
        within_block_v = (
            seq_offset_v % self.cfg.BLOCK_SIZE
        ) * self.cfg.stride_v_cache_1
        # Widen the block index for >2 GB caches (constexpr stride stays baked in).
        if self.cfg.USE_LOAD_BUFFER_OP:
            block_base_k = block_ids_k * self.cfg.stride_k_cache_0
            block_base_v = block_ids_v * self.cfg.stride_v_cache_0
        else:
            block_base_k = block_ids_k.to(gl.int64) * self.cfg.stride_k_cache_0
            block_base_v = block_ids_v.to(gl.int64) * self.cfg.stride_v_cache_0
        return (
            self.k_head_d_offset + within_block_k + block_base_k,
            self.v_head_d_offset + within_block_v + block_base_v,
        )


@aggregate
@strip_annotate
class AttentionProgram:
    cfg: AttentionConfig

    q: gl.tensor

    key_cache_ptr: gl.tensor
    value_cache_ptr: gl.tensor
    output_ptr: gl.tensor

    tile_start: gl.tensor
    tile_end: gl.tensor
    safe_tile_end: gl.tensor
    query_mask_qk: gl.tensor
    context_len_q_pos_qk: gl.tensor
    SM_scale: gl.tensor

    @gluon.constexpr_function
    def __init__(
        self,
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        tile_start,
        tile_end,
        safe_tile_end,
        query_mask_qk,
        context_len_q_pos_qk,
        SM_scale,
    ):
        self.cfg = cfg
        self.q = q
        self.key_cache_ptr = key_cache_ptr
        self.value_cache_ptr = value_cache_ptr
        self.output_ptr = output_ptr
        self.tile_start = tile_start
        self.tile_end = tile_end
        self.safe_tile_end = safe_tile_end
        self.query_mask_qk = query_mask_qk
        self.context_len_q_pos_qk = context_len_q_pos_qk
        self.SM_scale = SM_scale

    @gluon.jit
    def initialize(
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        query_pos,
        query_mask,
        cur_batch_in_all_start_index,
        kv_head_idx,
        output_stride_0,
        output_stride_1,
    ):
        num_tiles = (max_seq_prefix_len + cfg.TILE_SIZE - 1) // cfg.TILE_SIZE
        tile_start = 0
        tile_end = num_tiles
        if cfg.SLIDING_WINDOW > 0:
            qpos_lo = q_block_local_idx * cfg.BLOCK_Q
            qpos_hi = gl.minimum(
                qpos_lo + (cfg.BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV,
                cur_batch_query_len - 1,
            )
            first_allowed_key = context_len + qpos_lo - cfg.SLIDING_WINDOW + 1
            last_allowed_key = context_len + qpos_hi
            tile_start = gl.maximum(0, first_allowed_key // cfg.TILE_SIZE)
            tile_end = gl.minimum((last_allowed_key // cfg.TILE_SIZE) + 1, num_tiles)

        query_pos_qk = gl.convert_layout(query_pos, gl.SliceLayout(1, cfg.qk_layout))[
            :, None
        ]
        query_mask_qk = gl.convert_layout(query_mask, cfg.qk_layout)

        context_len_q_pos_qk = context_len + query_pos_qk

        min_causal_pos = context_len + q_block_local_idx * cfg.BLOCK_Q
        safe_tile_end = (min_causal_pos + 1) // cfg.TILE_SIZE

        safe_tile_end = gl.minimum(safe_tile_end, tile_end - 1)
        safe_tile_end = gl.maximum(safe_tile_end, tile_start)

        # Inkling2: the score tile is already SCALE * qk + bias (_score_tile)
        SM_scale = cfg.RCP_LN2

        return AttentionProgram(
            cfg,
            q,
            key_cache_ptr,
            value_cache_ptr,
            output_ptr,
            tile_start,
            tile_end,
            safe_tile_end,
            query_mask_qk,
            context_len_q_pos_qk,
            SM_scale,
        )

    @gluon.jit
    def compute_qk(self, k):
        S = gl.zeros(
            [self.cfg.BLOCK_M, self.cfg.TILE_SIZE],
            dtype=gl.float32,
            layout=self.cfg.qk_layout,
        )
        if not self.cfg.DOT_FP8:
            S = gl.amd.cdna4.mfma(self.q, k, S)
        else:
            S = gl.amd.cdna4.mfma_scaled(
                a=self.q,
                a_scale=None,
                a_format="e4m3",
                b=k,
                b_scale=None,
                b_format="e4m3",
                acc=S,
            )
        return S

    @gluon.jit
    def apply_mask_qk(self, S, j):
        seq_offset = (
            j * self.cfg.TILE_SIZE
            + gl.arange(0, self.cfg.TILE_SIZE, layout=gl.SliceLayout(0, S.type.layout))[
                None, :
            ]
        )

        seq_mask = seq_offset < (self.context_len_q_pos_qk + 1)
        if self.cfg.SLIDING_WINDOW > 0:
            seq_mask = seq_mask & (
                (self.context_len_q_pos_qk - seq_offset) < self.cfg.SLIDING_WINDOW
            )
        full_mask = seq_mask
        S = gl.where(full_mask, S, float("-inf"))
        return S

    @gluon.jit
    def softmax_part0(self, S, M):
        # more numerically stable
        # TODO: investigate why
        m = reduce_max_prop_nan(S, -1)
        m_ij = elementwise_max_prop_nan(M, m)
        # Guard against all-masked rows
        m_ij = gl.where(m_ij > float("-inf"), m_ij, 0.0)
        m_ij_scaled = m_ij * self.SM_scale
        q_shifted = S * self.SM_scale - m_ij_scaled[:, None]
        p = gl.exp2(q_shifted)
        m_diff_scaled = M * self.SM_scale - m_ij_scaled
        alpha = gl.exp2(m_diff_scaled)
        return p, alpha, m_ij

    @gluon.jit
    def softmax_part1(self, p, L, acc, alpha, target_dtype=gl.bfloat16):
        acc = acc * alpha[:, None]
        l_ij = gl.sum(p, 1)
        # Inkling2: round to nearest (AITER truncates bf16, ~3e-3 relative error in o)
        p = p.to(target_dtype)
        L = L * alpha + l_ij
        return p, L, acc

    @gluon.jit
    def compute_pv(self, p, v, acc):
        p = gl.convert_layout(p, self.cfg.p_layout, assert_trivial=False)
        if not self.cfg.DOT_FP8:
            return gl.amd.cdna4.mfma(p, v, acc)
        else:
            return gl.amd.cdna4.mfma_scaled(
                a=p,
                a_scale=None,
                a_format="e4m3",
                b=v,
                b_scale=None,
                b_format="e4m3",
                acc=acc,
            )


@gluon.jit
def _fold_bias_to_shared(
    dest, j, r_a, wt_ptr, g_base0, TILE_SIZE: gl.constexpr, REL_E: gl.constexpr
):
    """Inkling2: G[m, u] = r_m . proj[:, d0 + u], d0 = g_base0 - j * TILE_SIZE, for the key tile j,
    as bf16 in LDS (one K = d_rel MFMA, the producer's instruction, so bitwise its bias); row m's
    bias of tile key c is then G[m, t_m + TILE_SIZE - 1 - c] (_score_tile). Distances outside
    [0, REL_E) give 0, the bias there (window layers mask those keys; full layers attend keys at
    distances >= REL_E without bias, as `shift_rel_proj` pads them)."""
    gmfma: gl.constexpr = r_a.type.layout.parent
    BM: gl.constexpr = r_a.shape[0]
    D_REL: gl.constexpr = r_a.shape[1]
    GU: gl.constexpr = dest.shape[1]
    NW: gl.constexpr = gl.num_warps()
    blk_w: gl.constexpr = gl.BlockedLayout(
        [8, 1], [D_REL // 8, 64 // (D_REL // 8)], [1, NW], [0, 1]
    )
    kk = gl.arange(0, D_REL, layout=gl.SliceLayout(1, blk_w))
    d = g_base0 - j * TILE_SIZE + gl.arange(0, GU, layout=gl.SliceLayout(0, blk_w))
    w = gl.load(
        wt_ptr + d[None, :] * D_REL + kk[:, None],
        mask=((d >= 0) & (d < REL_E))[None, :],
        other=0.0,
    )
    g = gl.amd.cdna4.mfma(
        r_a,
        gl.convert_layout(
            w, gl.DotOperandLayout(operand_index=1, parent=gmfma, k_width=8)
        ),
        gl.zeros([BM, GU], gl.float32, layout=gmfma),
    )
    dest.store(g.to(dest.dtype))


@gluon.jit
def _score_tile(S, g_smem, g_idx, b_scale):
    """Inkling2: SCALE * qk plus the key tile's bias, gathered from its G."""
    return S * b_scale + g_smem.gather(g_idx, axis=1).to(gl.float32)


@gluon.jit
def attention_loop_standard(
    pgm,
    kv_loader,
    q,
    M,
    L,
    acc,
    b_scale,
    g_smem,
    r_a,
    wt_ptr,
    g_base0,
    g_idx,
    REL_E: gl.constexpr,
    j_near,
):
    """Double-buffered attention loop, safe/masked tile split.

    Per iter:
        QK -> SM0 -> SM1 -> PV (K/V double-buffered across iters)
    """
    physical_block_idx = kv_loader.load_block_ids(pgm.tile_start)
    next_physical_block_idx = kv_loader.load_block_ids(pgm.tile_start + 1)

    buffer_id: gl.int32 = 0
    kv_loader.load_k_to_shared(physical_block_idx, buffer_id=buffer_id)
    kv_loader.load_v_to_shared(physical_block_idx, buffer_id=buffer_id)
    # Inkling2: the bias tile G is computed into LDS one key tile ahead, double-buffered with
    # K/V; the wait_group(0) + barrier at the top of each iteration fences it
    gl.static_assert(
        pgm.cfg.NUM_WARPS > 1, "the bias tile relies on the merged wait_group(0)"
    )
    # Inkling2: key tiles before j_near (the first within REL_E - 1 of the block; on local
    # layers' windows none) carry no bias and run in their own loop, without the bias code
    far_end = gl.maximum(pgm.tile_start, gl.minimum(j_near, pgm.safe_tile_end))
    if far_end == pgm.tile_start:
        _fold_bias_to_shared(
            g_smem.index(buffer_id),
            pgm.tile_start,
            r_a,
            wt_ptr,
            g_base0,
            pgm.cfg.TILE_SIZE,
            REL_E,
        )
    # ---- Inkling2: safe tiles beyond the bias extent (no bias) ----
    for j in range(pgm.tile_start, far_end):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # Manually inserting barriers to compansate for the relaxed loads
            # Also merged waits to have fewer barriers.
            # this leads to better code-gen
            gl.amd.cdna4.async_copy.wait_group(0)
            _barrier()
            # below the drain, or vmcnt(0) waits on this load too
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)

        S = pgm.compute_qk(k) * b_scale  # Inkling2
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M)
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)

        if pgm.cfg.NUM_WARPS == 1:
            v = kv_loader.load_v_from_shared(
                wait_count=2, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # ordered by the wait at the top of the iteration
            v = kv_loader.load_v_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        acc = pgm.compute_pv(p, v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    # Inkling2: G of the first tile after the far loop; the next iteration's barrier fences it
    if far_end > pgm.tile_start:
        _fold_bias_to_shared(
            g_smem.index(buffer_id),
            far_end,
            r_a,
            wt_ptr,
            g_base0,
            pgm.cfg.TILE_SIZE,
            REL_E,
        )
    # ---- Safe tiles (no mask) ----
    for j in range(far_end, pgm.safe_tile_end):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # Manually inserting barriers to compansate for the relaxed loads
            # Also merged waits to have fewer barriers.
            # this leads to better code-gen
            gl.amd.cdna4.async_copy.wait_group(0)
            _barrier()
            # below the drain, or vmcnt(0) waits on this load too
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        # Inkling2
        _fold_bias_to_shared(
            g_smem.index(1 - buffer_id),
            j + 1,
            r_a,
            wt_ptr,
            g_base0,
            pgm.cfg.TILE_SIZE,
            REL_E,
        )

        S = _score_tile(pgm.compute_qk(k), g_smem.index(buffer_id), g_idx, b_scale)
        if pgm.cfg.SLIDING_WINDOW > 0:
            S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M)
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=q.dtype)

        if pgm.cfg.NUM_WARPS == 1:
            v = kv_loader.load_v_from_shared(
                wait_count=2, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # ordered by the wait at the top of the iteration
            v = kv_loader.load_v_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        acc = pgm.compute_pv(p, v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx
    # ---- Masked tiles (causal boundary) ----
    for j in range(pgm.safe_tile_end, pgm.tile_end - 1):
        if pgm.cfg.NUM_WARPS == 1:
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=1, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            # same merged wait as the safe-tile loop
            gl.amd.cdna4.async_copy.wait_group(0)
            _barrier()
            next2_physical_block_idx = kv_loader.load_block_ids(j + 2)
            k = kv_loader.load_k_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        kv_loader.load_k_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        kv_loader.load_v_to_shared(next_physical_block_idx, buffer_id=1 - buffer_id)
        # Inkling2
        _fold_bias_to_shared(
            g_smem.index(1 - buffer_id),
            j + 1,
            r_a,
            wt_ptr,
            g_base0,
            pgm.cfg.TILE_SIZE,
            REL_E,
        )

        S = _score_tile(pgm.compute_qk(k), g_smem.index(buffer_id), g_idx, b_scale)
        S = pgm.apply_mask_qk(S, j)
        S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
        p, alpha, M = pgm.softmax_part0(S, M)
        p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype)

        if pgm.cfg.NUM_WARPS == 1:
            v = kv_loader.load_v_from_shared(
                wait_count=2, target_dtype=q.dtype, buffer_id=buffer_id
            )
        else:
            v = kv_loader.load_v_from_shared(
                wait_count=0,
                target_dtype=q.dtype,
                buffer_id=buffer_id,
                skip_wait=True,
                RELAXED=True,
            )
        acc = pgm.compute_pv(p, v, acc)
        buffer_id = 1 - buffer_id
        next_physical_block_idx = next2_physical_block_idx

    # Last tile is always masked
    if pgm.cfg.NUM_WARPS > 1:
        gl.amd.cdna4.async_copy.wait_group(0)
        _barrier()
    k = kv_loader.load_k_from_shared(
        wait_count=1,
        target_dtype=q.dtype,
        buffer_id=buffer_id,
        RELAXED=pgm.cfg.NUM_WARPS > 1,
    )
    S = _score_tile(pgm.compute_qk(k), g_smem.index(buffer_id), g_idx, b_scale)
    S = pgm.apply_mask_qk(S, pgm.tile_end - 1)
    S = gl.convert_layout(S, pgm.cfg.pv_layout, assert_trivial=True)
    p, alpha, M = pgm.softmax_part0(S, M)
    p, L, acc = pgm.softmax_part1(p, L, acc, alpha, target_dtype=k.dtype)
    if pgm.cfg.NUM_WARPS == 1:
        v = kv_loader.load_v_from_shared(
            wait_count=0, target_dtype=q.dtype, buffer_id=buffer_id
        )
    else:
        v = kv_loader.load_v_from_shared(
            wait_count=0,
            target_dtype=q.dtype,
            buffer_id=buffer_id,
            skip_wait=True,
            RELAXED=True,
        )
    acc = pgm.compute_pv(p, v, acc)

    return M, L, acc


@gluon.jit
def find_seq_idx(
    query_start_len_ptr,
    target_idx,
    num_seqs,
    BLOCK_Q: gl.constexpr,
    use_q_block_mode: tl.constexpr = True,
):
    left = 0
    right = num_seqs
    while left < right:
        mid = (left + right) // 2
        val = gl.load(query_start_len_ptr + mid)
        mid_val = val // BLOCK_Q + mid if use_q_block_mode else val
        if mid_val <= target_idx:
            left = mid + 1
        else:
            right = mid
    return left - 1


@gluon.jit(do_not_specialize=["num_blocks"])
def _unified_attention_gluon_kernel(
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    value_cache_ptr,  # [num_blks, blk_size, num_kv_heads, head_size]
    output_ptr,  # [num_tokens, num_query_heads, head_size]
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs+1]
    query_stride_0,
    query_stride_1,
    output_stride_0,
    output_stride_1,
    SLIDING_WINDOW: gl.constexpr,  # int
    num_blocks,
    stride_k_cache_0: gl.constexpr,
    stride_k_cache_1: gl.constexpr,
    stride_k_cache_2: gl.constexpr,
    stride_k_cache_3: gl.constexpr,
    stride_v_cache_0: gl.constexpr,
    stride_v_cache_1: gl.constexpr,
    stride_v_cache_2: gl.constexpr,
    stride_v_cache_3: gl.constexpr,
    block_table_stride: tl.int32,
    num_seqs: tl.int32,
    SCALE,
    NUM_QUERY_HEADS: gl.constexpr,
    NUM_KV_HEADS: gl.constexpr,
    BLOCK_SIZE: gl.constexpr,
    TILE_SIZE: gl.constexpr,
    HEAD_SIZE: gl.constexpr,
    BLOCK_Q: gl.constexpr,
    BLOCK_M: gl.constexpr,
    ARCH_NAME: gl.constexpr,
    USE_LOAD_BUFFER_OP: gl.constexpr = False,
    USE_STORE_BUFFER_OP: gl.constexpr = False,
    NUM_BUFFERS: gl.constexpr = 2,
    MFMA_DIM: gl.constexpr = 32,
    # Inkling2: the gate + sink epilogue (gated output to output_ptr)
    gate_ptr=None,  # [num_tokens, num_query_heads * head_size]
    stride_gate=0,
    tsink_ptr=None,  # [num_tokens, num_query_heads], per-token sink logits
    stride_tsink=0,
    # Inkling2: the bias computed in the kernel from r (num_tokens, num_query_heads, d_rel)
    # and proj^T (REL_E, d_rel)
    r_ptr=None,
    stride_r_t=0,
    stride_r_h=0,
    wt_ptr=None,
    D_REL: gl.constexpr = 16,
    REL_E: gl.constexpr = 1024,
):
    NUM_WARPS: gl.constexpr = gl.num_warps()
    kv_head_idx = gl.program_id(0)
    q_block_global_idx = gl.num_programs(1) - 1 - gl.program_id(1)
    Q_FP8: gl.constexpr = query_ptr.dtype.is_fp8()
    KV_FP8: gl.constexpr = key_cache_ptr.dtype.is_fp8()

    cfg = AttentionConfig(
        ARCH_NAME,
        NUM_WARPS,
        HEAD_SIZE,
        BLOCK_SIZE,
        TILE_SIZE,
        BLOCK_M,
        BLOCK_Q,
        NUM_QUERY_HEADS,
        NUM_KV_HEADS,
        SLIDING_WINDOW,
        USE_LOAD_BUFFER_OP,
        USE_STORE_BUFFER_OP,
        Q_FP8,
        KV_FP8,
        NUM_BUFFERS,
        MFMA_DIM,
        stride_k_cache_0,
        stride_k_cache_1,
        stride_k_cache_2,
        stride_k_cache_3,
        stride_v_cache_0,
        stride_v_cache_1,
        stride_v_cache_2,
        stride_v_cache_3,
    )

    if not USE_STORE_BUFFER_OP:
        output_stride_0 = output_stride_0.to(gl.int64)
        output_stride_1 = output_stride_1.to(gl.int64)

    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, cfg.BLOCK_Q
    )

    cur_batch_in_all_start_index = gl.load(query_start_len_ptr + seq_idx).to(gl.int32)
    q_block_start_idx = cur_batch_in_all_start_index // cfg.BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx

    cur_batch_in_all_stop_index = gl.load(query_start_len_ptr + seq_idx + 1).to(
        gl.int32
    )
    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    # Not needed when num programs is computed precisely
    if q_block_local_idx * cfg.BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.q_layout))
    offs_d = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.q_layout))
    query_pos = q_block_local_idx * cfg.BLOCK_Q + offs_m // cfg.NUM_QUERIES_PER_KV

    query_offset_0 = cur_batch_in_all_start_index + query_pos
    query_offset_1 = (
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m % cfg.NUM_QUERIES_PER_KV
    )

    query_mask_0 = query_pos < cur_batch_query_len
    query_mask_1 = query_offset_1 < NUM_QUERY_HEADS
    query_mask = query_mask_0[:, None] & query_mask_1[:, None]

    q_offs = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )

    q = gl.amd.cdna4.buffer_load(
        ptr=query_ptr,
        offsets=q_offs,
        mask=query_mask,
        other=0.0,
        cache=cfg.Q_CACHE_MODIFIER,
    )

    seq_len = gl.load(seq_lens_ptr + seq_idx).to(gl.int32)
    context_len = seq_len - cur_batch_query_len
    block_tables_ptr_shifted = block_tables_ptr + seq_idx * block_table_stride
    max_seq_prefix_len = (
        context_len
        + q_block_local_idx * cfg.BLOCK_Q
        + (BLOCK_M - 1) // cfg.NUM_QUERIES_PER_KV
        + 1
    )
    # Clamp to [1, seq_len]. The lower bound handles the degenerate case
    # where every query in this M-block has an empty causally-allowed key
    # set (happens when cur_batch_query_len > kv_len and q_pos+context_len<0
    # for the whole block). Forcing tile_end >= 1 keeps the loop-final
    # "last masked tile" well-defined (j=0 with all-mask, not j=-N).
    max_seq_prefix_len = gl.maximum(1, gl.minimum(max_seq_prefix_len, seq_len))

    pgm = AttentionProgram.initialize(
        cfg,
        q,
        key_cache_ptr,
        value_cache_ptr,
        output_ptr,
        max_seq_prefix_len,
        q_block_local_idx,
        cur_batch_query_len,
        context_len,
        query_pos,
        query_mask,
        cur_batch_in_all_start_index,
        kv_head_idx,
        output_stride_0,
        output_stride_1,
    )

    # TILE_SIZE == BLOCK_SIZE: one page per tile (fast path). Otherwise gather
    if TILE_SIZE == BLOCK_SIZE:
        KVLoader: gl.constexpr = AsyncKVLoader
    else:
        KVLoader: gl.constexpr = AsyncGatherKVLoader

    kv_loader = KVLoader.initialize(
        cfg,
        key_cache_ptr,
        value_cache_ptr,
        block_tables_ptr_shifted,
        block_table_stride,
        kv_head_idx,
        num_blocks,
    )

    M = gl.full(
        [BLOCK_M],
        float("-inf"),
        dtype=gl.float32,
        layout=gl.SliceLayout(1, cfg.pv_layout),
    )

    L = gl.full(
        [BLOCK_M], 1.0, dtype=gl.float32, layout=gl.SliceLayout(1, cfg.pv_layout)
    )

    acc = gl.zeros([BLOCK_M, HEAD_SIZE], dtype=gl.float32, layout=cfg.pv_layout)
    # Inkling2: the bias runs in the double-buffered loop (AITER's single-buffer
    # loop is removed)
    gl.static_assert(NUM_BUFFERS == 2, "the Inkling2 kernel is double-buffered")
    b_scale = SCALE
    # G per key tile: BLOCK_Q tokens x NUM_QUERIES_PER_KV heads rows over the tile's distances plus BLOCK_Q - 1
    GU: gl.constexpr = 2 * TILE_SIZE
    gl.static_assert(
        TILE_SIZE + cfg.BLOCK_Q <= GU, "G must cover the tile's skewed distances"
    )
    gmfma: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[32, 32, 16],
        transposed=True,
        warps_per_cta=[NUM_WARPS, 1],
    )
    blk_r: gl.constexpr = gl.BlockedLayout(
        [1, 8], [64 // (D_REL // 8), D_REL // 8], [NUM_WARPS, 1], [1, 0]
    )
    mr = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, blk_r))
    qpos_r = gl.minimum(
        q_block_local_idx * cfg.BLOCK_Q + mr // cfg.NUM_QUERIES_PER_KV,
        cur_batch_query_len - 1,
    )
    head_r = gl.minimum(
        kv_head_idx * cfg.NUM_QUERIES_PER_KV + mr % cfg.NUM_QUERIES_PER_KV,
        NUM_QUERY_HEADS - 1,
    )
    dr = gl.arange(0, D_REL, layout=gl.SliceLayout(0, blk_r))
    r = gl.load(
        r_ptr
        + (
            (cur_batch_in_all_start_index + qpos_r).to(gl.int64) * stride_r_t
            + head_r * stride_r_h
        )[:, None]
        + dr[None, :]
    )
    r_a = gl.convert_layout(
        r, gl.DotOperandLayout(operand_index=0, parent=gmfma, k_width=8)
    )
    # tile 0's first G distance: P0 - (TILE_SIZE - 1), P0 the block's first query position
    g_base0 = context_len + q_block_local_idx * cfg.BLOCK_Q - (TILE_SIZE - 1)
    mg = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.qk_layout))
    cg = gl.arange(0, TILE_SIZE, layout=gl.SliceLayout(0, cfg.qk_layout))
    g_idx = (mg // cfg.NUM_QUERIES_PER_KV)[:, None] + (TILE_SIZE - 1) - cg[None, :]
    g_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [2, BLOCK_M, GU],
        # swizzled: G is stored by row and gathered across rows
        layout=gl.SwizzledSharedLayout(vec=4, per_phase=1, max_phase=8, order=[1, 0]),
    )
    M, L, acc = attention_loop_standard(
        pgm, kv_loader, q, M, L, acc, b_scale, g_smem, r_a, wt_ptr, g_base0, g_idx, REL_E,
        gl.maximum((context_len + q_block_local_idx * cfg.BLOCK_Q - REL_E + 1) // TILE_SIZE, 0),
    )  # fmt: skip

    # Inkling2 epilogue: o * sigmoid(gate) * sigmoid(lse - sink) (gate_sink's math), per token and
    # head; M is the raw row max (no-sink path), so lse = (M * SM_scale + log2 L) * ln 2
    offs_m_o = gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, cfg.pv_layout))
    offs_d_o = gl.arange(0, HEAD_SIZE, layout=gl.SliceLayout(0, cfg.pv_layout))
    qpos_o = q_block_local_idx * cfg.BLOCK_Q + offs_m_o // cfg.NUM_QUERIES_PER_KV
    head_o = kv_head_idx * cfg.NUM_QUERIES_PER_KV + offs_m_o % cfg.NUM_QUERIES_PER_KV
    # BLOCK_M rows past BLOCK_Q * NUM_QUERIES_PER_KV repeat the next block's first token, which
    # that block also writes; storing them here too races two accumulation orders
    ok_o = (
        (qpos_o < cur_batch_query_len)
        & (head_o < NUM_QUERY_HEADS)
        & (offs_m_o // cfg.NUM_QUERIES_PER_KV < cfg.BLOCK_Q)
    )
    tok_o = (cur_batch_in_all_start_index + qpos_o).to(gl.int64)
    has_keys = L > 0.0
    L_safe = gl.where(has_keys, L, 1.0)
    out = acc / L_safe[:, None]
    lse = gl.where(
        has_keys,
        (M * pgm.SM_scale + gl.log2(L_safe)) * 0.6931471805599453,
        float("-inf"),
    )
    cols = head_o[:, None] * HEAD_SIZE + offs_d_o[None, :]
    gate = gl.load(
        gate_ptr + tok_o[:, None] * stride_gate + cols, mask=ok_o[:, None], other=0.0
    ).to(gl.float32)
    sink = gl.load(tsink_ptr + tok_o * stride_tsink + head_o, mask=ok_o, other=0.0).to(
        gl.float32
    )
    y = out * (1.0 / (gl.exp2(-gate * 1.4426950408889634) + 1.0))
    y = y * (1.0 / (gl.exp2(-(lse - sink) * 1.4426950408889634) + 1.0))[:, None]
    o_offs = (
        tok_o[:, None] * output_stride_0
        + head_o[:, None] * output_stride_1
        + offs_d_o[None, :]
    )
    gl.store(output_ptr + o_offs, y.to(output_ptr.dtype.element_ty), mask=ok_o[:, None])
