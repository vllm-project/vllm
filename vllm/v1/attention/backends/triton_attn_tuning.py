# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TRITON_ATTN tuning per GPU architecture (currently gfx1201 and gfx1100).

The metadata builder picks split-KV (3D) configs with get_split_kv_config(), and
unified_attention() picks the launch with get_launch(). Architectures without
tuning keep vLLM's defaults. The tables are keyed by the padded head size (next
power of 2), which the kernel's tiles use: head_size 96 runs as 128, 192 as 256.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.kv_cache_interface import KVQuantMode

NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments
MAX_PAR_SOFTMAX_SEGMENTS = 128  # Most segments a split-KV config may choose


def tuned_arch() -> str | None:
    """This GPU's architecture if it has tuning here, else None."""
    # on_gfx1201() and on_gfx1100() query the ROCm device.
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    if on_gfx1201():
        return "gfx1201"
    if on_gfx1100():
        return "gfx1100"
    return None


@dataclass(frozen=True)
class LayerShape:
    """An attention layer, as both the metadata builder and the launcher see it."""

    head_size: int
    num_heads_q: int  # per GPU
    num_heads_kv: int  # per GPU
    kv_cache_dtype: torch.dtype
    kv_quant_mode: KVQuantMode
    sliding_window: int  # 0 for none
    block_size: int  # KV cache block size


@dataclass(frozen=True)
class BatchShape:
    """One launch's batch, as the launcher sees it."""

    is_3d: bool  # vLLM's 2D/3D choice
    q_dtype: torch.dtype
    num_seqs: int
    num_tokens: int  # query tokens
    max_seqlen_q: int

    @property
    def avg_query_len(self) -> int:
        return self.num_tokens // max(self.num_seqs, 1)


@dataclass(frozen=True, kw_only=True)
class LaunchConfig:
    """Kernel launch for a batch. A None field keeps vLLM's default.

    Attributes:
        block_m: BLOCK_M (query rows per program).
        tile_size: TILE_SIZE (KV tokens per loop iteration).
        num_warps: Triton num_warps.
        num_stages: Triton num_stages.
        kwargs: Extra launch or kernel keyword arguments.

    """

    block_m: int | None = None
    tile_size: int | None = None
    num_warps: int | None = None
    num_stages: int | None = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitKVConfig:
    """Split-KV (3D) tuning for one kind of batch.

    Attributes:
        min_programs_2d: The 2D kernel runs once requests x KV heads (its program
            count) reaches this; smaller batches run split-KV. None keeps vLLM's
            threshold.
        target_programs_3d: Split-KV programs (requests x KV heads x segments) to
            aim for. Segments must be a power of two: the smallest one that reaches
            the target, from min_segments to MAX_PAR_SOFTMAX_SEGMENTS. None keeps
            NUM_PAR_SOFTMAX_SEGMENTS.
        min_segments: The fewest segments.
        launch: Split-KV launch, or None for the default.

    """

    min_programs_2d: int | None = None
    target_programs_3d: int | None = None
    min_segments: int = 1
    launch: LaunchConfig | None = None

    def segments(self, num_reqs: int, num_kv_heads: int) -> int:
        if self.target_programs_3d is None:
            return NUM_PAR_SOFTMAX_SEGMENTS
        segments = next_power_of_2(
            cdiv(self.target_programs_3d, num_reqs * num_kv_heads)
        )
        return min(max(segments, self.min_segments), MAX_PAR_SOFTMAX_SEGMENTS)


# Split-KV tuning per architecture:
#     KV cache quantization -> padded head size -> {
#         "decode": config,                      one query token per request
#         "spec_decode": config,                 speculative-decoding verify
#         "swa_decode": {window: config},        decode, sliding-window layers
#         "swa_spec_decode": {window: config},   verify, sliding-window layers
#     }
# A window key is the shortest sliding window its config applies to, up to the next
# key: {1: a, 2048: b} uses a for windows 1-2047 and b from 2048. KV cache
# quantizations and head sizes that are not listed keep vLLM's default.
#
# The spec_decode configs are placeholders: the decode configs with vLLM's split-KV
# threshold (no min_programs_2d), better than the default, not tuned.

# gfx1201, 16-bit query: about 128 programs and at least 4 segments; sliding windows
# shorter than 2048 keep 16 segments.
_GFX1201_16BIT = {
    64: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
    },
    128: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=16, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=16, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
    },
    256: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=4,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=4,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
    },
    # 16 segments and the default launch.
    512: {
        "decode": SplitKVConfig(),
        "spec_decode": SplitKVConfig(),
        "swa_decode": {1: SplitKVConfig()},
        "swa_spec_decode": {1: SplitKVConfig()},
    },
}
# gfx1201, fp8 query (fp8 per-tensor KV cache): about 128 programs (64 at head size
# 256) and at least 16 segments, with TILE_SIZE >= 32 for the fp8 P @ V dot.
_GFX1201_FP8 = {
    64: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1)
            ),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=1, num_stages=1),
            ),
        },
    },
    128: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
        ),
        "swa_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=128,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
            ),
        },
    },
    256: {
        "decode": SplitKVConfig(
            target_programs_3d=64,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=64,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
        ),
        "swa_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=64,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            2048: SplitKVConfig(
                target_programs_3d=64,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=4, num_stages=2),
            ),
        },
    },
}
_GFX1201_SPLIT_KV: dict[KVQuantMode, dict[int, dict[str, Any]]] = {
    KVQuantMode.NONE: _GFX1201_16BIT,
    KVQuantMode.FP8_PER_TENSOR: _GFX1201_FP8,
    # fp8 and int8 per-token-head KV caches keep a 16-bit query and reuse the
    # 16-bit configs: better than the default, not tuned. INT4 has its own launcher
    # and keeps vLLM's default.
    KVQuantMode.FP8_PER_TOKEN_HEAD: _GFX1201_16BIT,
    KVQuantMode.INT8_PER_TOKEN_HEAD: _GFX1201_16BIT,
}

# gfx1100, 16-bit query: at least 16 segments; sliding windows shorter than 512 keep
# 16 segments.
_GFX1100_16BIT = {
    64: {
        "decode": SplitKVConfig(
            target_programs_3d=512,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=512,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(min_programs_2d=32),
            512: SplitKVConfig(
                min_programs_2d=32,
                target_programs_3d=2048,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=2048,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=2, num_stages=1),
            ),
        },
    },
    128: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=1024,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=1024,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
            ),
        },
    },
    256: {
        "decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=128,
            min_segments=16,
            launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=1024,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=1024,
                min_segments=16,
                launch=LaunchConfig(tile_size=16, num_warps=4, num_stages=1),
            ),
        },
    },
    512: {
        "decode": SplitKVConfig(
            target_programs_3d=64,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=8, num_stages=1),
        ),
        "spec_decode": SplitKVConfig(
            target_programs_3d=64,
            min_segments=16,
            launch=LaunchConfig(tile_size=32, num_warps=8, num_stages=1),
        ),
        "swa_decode": {
            1: SplitKVConfig(min_programs_2d=8),
            512: SplitKVConfig(
                min_programs_2d=8,
                target_programs_3d=512,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=8, num_stages=1),
            ),
        },
        "swa_spec_decode": {
            1: SplitKVConfig(),
            512: SplitKVConfig(
                target_programs_3d=512,
                min_segments=16,
                launch=LaunchConfig(tile_size=32, num_warps=8, num_stages=1),
            ),
        },
    },
}
# gfx1100 keeps a 16-bit query with every KV cache, so quantized KV caches reuse the
# 16-bit configs: better than the default, not tuned. INT4 has its own launcher and
# keeps vLLM's default.
_GFX1100_SPLIT_KV: dict[KVQuantMode, dict[int, dict[str, Any]]] = {
    mode: _GFX1100_16BIT
    for mode in (
        KVQuantMode.NONE,
        KVQuantMode.FP8_PER_TENSOR,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
        KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
}
_SPLIT_KV = {"gfx1201": _GFX1201_SPLIT_KV, "gfx1100": _GFX1100_SPLIT_KV}


def get_split_kv_config(
    arch: str, batch_kind: str, layer: LayerShape
) -> SplitKVConfig | None:
    """Split-KV tuning for `batch_kind` ("decode" or "spec_decode") batches of
    `layer` on `arch` (see tuned_arch()), or None for vLLM's default."""
    if (
        envs.VLLM_BATCH_INVARIANT
        # Limits of the current tables (gfx1201 and gfx1100 tuning).
        # fp32 KV caches were never tuned.
        or (
            layer.kv_quant_mode == KVQuantMode.NONE
            and layer.kv_cache_dtype not in (torch.float16, torch.bfloat16)
        )
        # Only GQA with up to 8 KV heads per GPU is tuned.
        or layer.num_heads_kv > 8
        or layer.num_heads_q < 2 * layer.num_heads_kv
    ):
        return None
    head_size = next_power_of_2(layer.head_size)
    entry = _SPLIT_KV[arch].get(layer.kv_quant_mode, {}).get(head_size)
    if entry is None:
        return None
    if layer.sliding_window == 0:
        return entry[batch_kind]
    by_window = entry["swa_" + batch_kind]
    return by_window[max(w for w in by_window if w <= layer.sliding_window)]


# 2D launch for batches with prefill tokens: padded head size -> one config per
# max_seqlen_q band (<= 64, 65-4095, >= 4096), each (BLOCK_M, TILE_SIZE, num_warps,
# num_stages), or None for the default launch.
_GFX1201_2D_CONFIGS = {
    64: (None, (64, 64, 4, 1), (128, 64, 8, 1)),
    128: (None, (64, 32, 4, 1), (128, 32, 8, 2)),
    256: (None, (32, 32, 4, 1), (128, 32, 8, 1)),
    512: (None, (64, 16, 8, 1), (64, 16, 8, 1)),
}
_GFX1100_2D_CONFIGS = {
    64: ((16, 32, 2, 1), (32, 32, 2, 1), (128, 64, 8, 1)),
    128: (None, (64, 32, 4, 1), (128, 32, 8, 1)),
    256: ((32, 32, 8, 1), (64, 32, 8, 1), (128, 64, 8, 1)),
    512: ((64, 32, 8, 1), (64, 32, 8, 1), (64, 32, 8, 1)),
}
# 2D decode (decode batches above the split-KV threshold): padded head size ->
# (TILE_SIZE, num_warps, num_stages); BLOCK_M keeps its default.
_GFX1201_2D_DECODE_CONFIGS = {
    64: (16, 1, 1),
    128: (16, 2, 1),
    256: (16, 2, 1),
    512: (16, 8, 1),
}
_GFX1100_2D_DECODE_CONFIGS = {
    64: (16, 2, 1),
    128: (16, 2, 1),
    256: (16, 4, 1),
    512: (32, 8, 1),
}


def _prefill_band_config(configs, head_size_padded, max_seqlen_q):
    """2D launch for a batch with prefill tokens: (BLOCK_M, TILE_SIZE, num_warps,
    num_stages) from `configs` for the max_seqlen_q band, or None."""
    bands = configs.get(head_size_padded)
    if bands is None:
        return None
    return bands[0 if max_seqlen_q <= 64 else 1 if max_seqlen_q < 4096 else 2]


def _decode_2d_config(configs, head_size_padded, min_tile):
    """2D decode launch from `configs`, with TILE_SIZE at least `min_tile`, or
    None."""
    config = configs.get(head_size_padded)
    if config is None:
        return None
    tile, warps, stages = config
    return LaunchConfig(
        tile_size=max(tile, min_tile), num_warps=warps, num_stages=stages
    )


def _band_launch(config):
    """LaunchConfig for a (BLOCK_M, TILE_SIZE, num_warps, num_stages) band entry."""
    if config is None:
        return None
    block_m, tile, warps, stages = config
    return LaunchConfig(
        block_m=block_m, tile_size=tile, num_warps=warps, num_stages=stages
    )


def get_launch(arch: str, layer: LayerShape, batch: BatchShape) -> LaunchConfig | None:
    """Launch for a batch of `layer` on `arch` (see tuned_arch()), after vLLM's
    2D/3D choice, or None for the default launch. A split-KV config's launch, set
    by the metadata builder, takes precedence for 3D batches."""
    if batch.is_3d:
        return None
    head_size_padded = next_power_of_2(layer.head_size)
    num_queries_per_kv = layer.num_heads_q // layer.num_heads_kv
    q_size = batch.q_dtype.itemsize
    max_seqlen_q = batch.max_seqlen_q
    if arch == "gfx1201":
        if max_seqlen_q == 1:
            if q_size > 2:
                return None
            # an fp8 query needs TILE_SIZE >= 32 (fp8 P @ V dot)
            return _decode_2d_config(
                _GFX1201_2D_DECODE_CONFIGS, head_size_padded, 32 if q_size == 1 else 0
            )
        if num_queries_per_kv > 16 or q_size > 2:
            return None
        config = _prefill_band_config(
            _GFX1201_2D_CONFIGS, head_size_padded, max_seqlen_q
        )
        # The default launch is kept for batches with BLOCK_Q > 16 and an average
        # query below 16 tokens, and for configs with TILE_SIZE < 32 when the query
        # is fp8.
        if (
            config is None
            or (config[0] // num_queries_per_kv > 16 and batch.avg_query_len < 16)
            or (q_size == 1 and config[1] < 32)
        ):
            return None
        return _band_launch(config)
    if arch == "gfx1100":
        if num_queries_per_kv > 16 or q_size != 2:
            return None
        if max_seqlen_q > 1:
            return _band_launch(
                _prefill_band_config(
                    _GFX1100_2D_CONFIGS, head_size_padded, max_seqlen_q
                )
            )
        # an fp8 KV tile needs TILE_SIZE >= 32
        fp8_kv = layer.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
        return _decode_2d_config(
            _GFX1100_2D_DECODE_CONFIGS, head_size_padded, 32 if fp8_kv else 0
        )
    return None
