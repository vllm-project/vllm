# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-architecture tuning of TRITON_ATTN: split-KV and kernel launches."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.v1.kv_cache_interface import KVQuantMode

NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments
MAX_PAR_SOFTMAX_SEGMENTS = 128  # Most segments a tuned split-KV may use


@dataclass(frozen=True)
class Device:
    """A GPU with tuning."""

    arch: str
    num_compute_units: int


@lru_cache(maxsize=1)
def tuned_device() -> Device | None:
    """This GPU, or None if it has no tuning."""
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    if on_gfx1201():
        arch = "gfx1201"
    elif on_gfx1100():
        arch = "gfx1100"
    else:
        return None
    return Device(arch, current_platform.num_compute_units())


@dataclass(frozen=True)
class AttentionFeatures:
    """Attention features of a layer."""

    sinks: bool = False
    softcap: bool = False
    alibi: bool = False
    attn_type: str = "decoder"
    chunk_lookback: bool = False
    rswa: bool = False
    mm_prefix: bool = False


def kv_element_dtype(kv_quant_mode: KVQuantMode, dtype: torch.dtype) -> torch.dtype:
    """The KV cache's element dtype. `dtype` may be its storage dtype instead (uint8
    for fp8)."""
    if kv_quant_mode in (KVQuantMode.FP8_PER_TENSOR, KVQuantMode.FP8_PER_TOKEN_HEAD):
        return current_platform.fp8_dtype()
    if kv_quant_mode == KVQuantMode.INT8_PER_TOKEN_HEAD:
        return torch.int8
    if kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
        return torch.uint8  # two 4-bit values per byte
    return dtype


@dataclass(frozen=True)
class LayerShape:
    """An attention layer, or a group of layers with the same shape."""

    head_size: int
    num_heads_q: int  # per GPU
    num_heads_kv: int  # per GPU
    kv_dtype: torch.dtype
    kv_quant_mode: KVQuantMode
    block_size: int
    sliding_window: int  # 0 for none
    features: AttentionFeatures | None = None  # None if the group's layers differ

    @property
    def num_queries_per_kv(self) -> int:
        return self.num_heads_q // self.num_heads_kv


@dataclass(frozen=True)
class BatchShape:
    """The batch of one unified_attention() call."""

    q_dtype: torch.dtype
    num_seqs: int
    num_tokens: int
    max_seqlen_q: int
    max_seqlen_k: int  # upper bound
    kind: str = "other"  # "decode", "spec_decode" or "other"
    num_single_token_reqs: int | None = None  # None if unknown
    causal: bool = True
    per_seq_causal: bool = False
    mm_prefix_ranges: bool = False
    qq_bias: bool = False
    fp8_output: bool = False

    @property
    def avg_query_len(self) -> int:
        return self.num_tokens // max(self.num_seqs, 1)


@dataclass(frozen=True, kw_only=True)
class LaunchConfig:
    """Kernel launch parameters. None keeps vLLM's default."""

    block_m: int | None = None  # query rows per program
    tile_size: int | None = None  # KV tokens per loop iteration
    num_warps: int | None = None
    num_stages: int | None = None
    # Extra launch or kernel arguments.
    kwargs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SplitKVConfig:
    """Split-KV (3D) tuning for one kind of batch."""

    # 2D programs (requests x KV heads) from which the 2D kernel runs instead. None
    # keeps vLLM's threshold.
    min_programs_2d: int | None = None
    # Split-KV programs (requests x KV heads x segments) to reach, with as few
    # segments as possible. None keeps NUM_PAR_SOFTMAX_SEGMENTS.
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


# Split-KV tuning:
#     KV cache quantization -> padded head size (next power of 2) -> {
#         "decode": config,                      one query token per request
#         "spec_decode": config,                 speculative-decoding verify
#         "swa_decode": {window: config},        decode, sliding-window layers
#         "swa_spec_decode": {window: config},   verify, sliding-window layers
#     }
# A window key is the shortest window its config applies to: {1: a, 2048: b} uses a
# for windows 1-2047 and b from 2048. Anything not listed keeps vLLM's default.
#
# The spec_decode configs are the decode ones with vLLM's threshold: better than the
# default, not tuned.

# gfx1201, 16-bit query.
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
# gfx1201, fp8 query, which needs TILE_SIZE >= 32.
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
    # Reused 16-bit configs: better than the default, not tuned. INT4 has its own
    # launcher.
    KVQuantMode.FP8_PER_TOKEN_HEAD: _GFX1201_16BIT,
    KVQuantMode.INT8_PER_TOKEN_HEAD: _GFX1201_16BIT,
}

# gfx1100, 16-bit query.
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
# Quantized KV caches reuse the 16-bit configs: better than the default, not tuned.
# INT4 has its own launcher.
_GFX1100_SPLIT_KV: dict[KVQuantMode, dict[int, dict[str, Any]]] = {
    mode: _GFX1100_16BIT
    for mode in (
        KVQuantMode.NONE,
        KVQuantMode.FP8_PER_TENSOR,
        KVQuantMode.FP8_PER_TOKEN_HEAD,
        KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
}


def _rdna_split_kv(
    table: dict[KVQuantMode, dict[int, dict[str, Any]]], layer: LayerShape, kind: str
) -> SplitKVConfig | None:
    """The `table` entry for `kind` batches of `layer`, or None if it isn't tuned."""
    if (
        kind not in ("decode", "spec_decode")
        # fp32 KV caches were never tuned.
        or (
            layer.kv_quant_mode == KVQuantMode.NONE
            and layer.kv_dtype not in (torch.float16, torch.bfloat16)
        )
        # Only GQA with up to 8 KV heads per GPU is tuned.
        or layer.num_heads_kv > 8
        or layer.num_heads_q < 2 * layer.num_heads_kv
    ):
        return None
    head_size = next_power_of_2(layer.head_size)
    entry = table.get(layer.kv_quant_mode, {}).get(head_size)
    if entry is None:
        return None
    if layer.sliding_window == 0:
        return entry[kind]
    by_window = entry["swa_" + kind]
    return by_window[max(w for w in by_window if w <= layer.sliding_window)]


def _gfx1201_split_kv(
    device: Device, layer: LayerShape, kind: str
) -> SplitKVConfig | None:
    return _rdna_split_kv(_GFX1201_SPLIT_KV, layer, kind)


def _gfx1100_split_kv(
    device: Device, layer: LayerShape, kind: str
) -> SplitKVConfig | None:
    return _rdna_split_kv(_GFX1100_SPLIT_KV, layer, kind)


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


def _gfx1201_2d_launch(
    device: Device, layer: LayerShape, batch: BatchShape
) -> LaunchConfig | None:
    head_size = next_power_of_2(layer.head_size)
    q_size = batch.q_dtype.itemsize
    if q_size > 2:
        return None
    if batch.max_seqlen_q == 1:
        # an fp8 query needs TILE_SIZE >= 32 (fp8 P @ V dot)
        return _decode_2d_config(
            _GFX1201_2D_DECODE_CONFIGS, head_size, 32 if q_size == 1 else 0
        )
    if layer.num_queries_per_kv > 16:
        return None
    config = _prefill_band_config(_GFX1201_2D_CONFIGS, head_size, batch.max_seqlen_q)
    # The default launch is kept for batches with BLOCK_Q > 16 and an average query
    # below 16 tokens, and for configs with TILE_SIZE < 32 when the query is fp8.
    if (
        config is None
        or (config[0] // layer.num_queries_per_kv > 16 and batch.avg_query_len < 16)
        or (q_size == 1 and config[1] < 32)
    ):
        return None
    return _band_launch(config)


def _gfx1100_2d_launch(
    device: Device, layer: LayerShape, batch: BatchShape
) -> LaunchConfig | None:
    head_size = next_power_of_2(layer.head_size)
    if layer.num_queries_per_kv > 16 or batch.q_dtype.itemsize != 2:
        return None
    if batch.max_seqlen_q > 1:
        return _band_launch(
            _prefill_band_config(_GFX1100_2D_CONFIGS, head_size, batch.max_seqlen_q)
        )
    # an fp8 KV tile needs TILE_SIZE >= 32
    fp8_kv = layer.kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
    return _decode_2d_config(_GFX1100_2D_DECODE_CONFIGS, head_size, 32 if fp8_kv else 0)


# Each architecture's own rules and limits. None keeps vLLM's default.
_SPLIT_KV = {"gfx1201": _gfx1201_split_kv, "gfx1100": _gfx1100_split_kv}
_2D_LAUNCH = {"gfx1201": _gfx1201_2d_launch, "gfx1100": _gfx1100_2d_launch}


def get_split_kv_threshold(device: Device, layer: LayerShape, kind: str) -> int | None:
    """2D programs (requests x KV heads) from which `kind` batches run the 2D kernel
    instead of split-KV, or None for vLLM's threshold."""
    config = _SPLIT_KV[device.arch](device, layer, kind)
    return None if config is None else config.min_programs_2d


def get_split_kv_segments(
    device: Device, layer: LayerShape, kind: str, num_reqs: int
) -> int | None:
    """Split-KV segments per request (a power of two), or None for vLLM's default."""
    config = _SPLIT_KV[device.arch](device, layer, kind)
    return None if config is None else config.segments(num_reqs, layer.num_heads_kv)


def get_launch(
    device: Device, layer: LayerShape, batch: BatchShape, is_3d: bool
) -> LaunchConfig | None:
    """Launch of the 2D or 3D (split-KV) kernel, or None for vLLM's default."""
    if is_3d:
        config = _SPLIT_KV[device.arch](device, layer, batch.kind)
        return None if config is None else config.launch
    return _2D_LAUNCH[device.arch](device, layer, batch)
