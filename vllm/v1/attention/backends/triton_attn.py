# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-Performance Triton-only Attention layer."""

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode, VllmConfig, get_layers_from_vllm_config
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import cdiv, next_power_of_2, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    compute_mm_prefix_range_tensor,
    get_num_attention_heads_from_layers,
    set_triton_ptr_range,
)
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    MAX_3D_QUERY_LEN,
    unified_attention,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

logger = init_logger(__name__)


# constants
MIN_LAUNCH_GRID_SIZE_2D = 128  # Minimum launch grid size of 2D kernel
NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments
MAX_PAR_SOFTMAX_SEGMENTS = 128  # Most segments a split-KV config may choose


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
        launch: Split-KV launch (TILE_SIZE, num_warps, num_stages), or None for
            the default.

    """

    min_programs_2d: int | None = None
    target_programs_3d: int | None = None
    min_segments: int = 1
    launch: tuple[int, int, int] | None = None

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
#         "swa_decode": {window: config},        the same, sliding-window layers
#         "spec_decode": config,                 speculative-decoding verify
#         "swa_spec_decode": {window: config},   the same, sliding-window layers
#     }
# A window key is the shortest sliding window its config applies to, up to the next
# key: {1: a, 2048: b} uses a for windows 1-2047 and b from 2048. KV cache
# quantizations and head sizes that are not listed keep vLLM's default.


def _with_spec_decode(entries: dict[int, dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Add speculative-decoding verify configs that reuse the decode configs with
    vLLM's split-KV threshold: better than the default, not tuned."""

    def verify(config: SplitKVConfig) -> SplitKVConfig:
        return replace(config, min_programs_2d=None)

    return {
        head_size: {
            **entry,
            "spec_decode": verify(entry["decode"]),
            "swa_spec_decode": {
                window: verify(config) for window, config in entry["swa_decode"].items()
            },
        }
        for head_size, entry in entries.items()
    }


# gfx1201, 16-bit query: about 128 programs and at least 4 segments; sliding windows
# shorter than 2048 keep 16 segments.
_GFX1201_16BIT = _with_spec_decode(
    {
        64: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(launch=(32, 1, 1)),
                2048: SplitKVConfig(
                    target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
                ),
            },
        },
        128: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(launch=(16, 1, 1)),
                2048: SplitKVConfig(
                    target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
                ),
            },
        },
        256: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(),
                2048: SplitKVConfig(
                    target_programs_3d=128, min_segments=4, launch=(16, 2, 1)
                ),
            },
        },
        # 16 segments and the default launch.
        512: {
            "decode": SplitKVConfig(),
            "swa_decode": {1: SplitKVConfig()},
        },
    }
)
# gfx1201, fp8 query (fp8 per-tensor KV cache): about 128 programs (64 at head size
# 256) and at least 16 segments, with TILE_SIZE >= 32 for the fp8 P @ V dot.
_GFX1201_FP8 = _with_spec_decode(
    {
        64: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=16, launch=(32, 1, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(launch=(32, 1, 1)),
                2048: SplitKVConfig(
                    target_programs_3d=128, min_segments=16, launch=(32, 1, 1)
                ),
            },
        },
        128: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=16, launch=(32, 4, 2)
            ),
            "swa_decode": {
                1: SplitKVConfig(),
                2048: SplitKVConfig(
                    target_programs_3d=128, min_segments=16, launch=(32, 4, 2)
                ),
            },
        },
        256: {
            "decode": SplitKVConfig(
                target_programs_3d=64, min_segments=16, launch=(32, 4, 2)
            ),
            "swa_decode": {
                1: SplitKVConfig(),
                2048: SplitKVConfig(
                    target_programs_3d=64, min_segments=16, launch=(32, 4, 2)
                ),
            },
        },
    }
)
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
_GFX1100_16BIT = _with_spec_decode(
    {
        64: {
            "decode": SplitKVConfig(
                target_programs_3d=512, min_segments=16, launch=(16, 2, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(min_programs_2d=32),
                512: SplitKVConfig(
                    min_programs_2d=32,
                    target_programs_3d=2048,
                    min_segments=16,
                    launch=(16, 2, 1),
                ),
            },
        },
        128: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=16, launch=(16, 4, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(),
                512: SplitKVConfig(
                    target_programs_3d=1024, min_segments=16, launch=(16, 4, 1)
                ),
            },
        },
        256: {
            "decode": SplitKVConfig(
                target_programs_3d=128, min_segments=16, launch=(16, 4, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(),
                512: SplitKVConfig(
                    target_programs_3d=1024, min_segments=16, launch=(16, 4, 1)
                ),
            },
        },
        512: {
            "decode": SplitKVConfig(
                target_programs_3d=64, min_segments=16, launch=(32, 8, 1)
            ),
            "swa_decode": {
                1: SplitKVConfig(min_programs_2d=8),
                512: SplitKVConfig(
                    min_programs_2d=8,
                    target_programs_3d=512,
                    min_segments=16,
                    launch=(32, 8, 1),
                ),
            },
        },
    }
)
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


def _rdna_split_kv_table() -> dict[KVQuantMode, dict[int, dict[str, Any]]] | None:
    """The split-KV table of this GPU if it is gfx1201 or gfx1100 (RDNA), else None."""
    # on_gfx1201() and on_gfx1100() query the ROCm device.
    if not current_platform.is_rocm():
        return None
    from vllm.platforms.rocm import on_gfx1100, on_gfx1201

    if on_gfx1201():
        return _GFX1201_SPLIT_KV
    if on_gfx1100():
        return _GFX1100_SPLIT_KV
    return None


def get_split_kv_config(
    batch_kind: str,
    head_size: int,
    num_heads_q: int,
    num_heads_kv: int,
    kv_cache_dtype: torch.dtype,
    kv_quant_mode: KVQuantMode,
    sliding_window: int,
) -> SplitKVConfig | None:
    """Split-KV tuning for `batch_kind` ("decode" or "spec_decode") batches of
    an attention layer on RDNA (gfx1201, gfx1100), or None for vLLM's default."""
    table = _rdna_split_kv_table()
    if (
        table is None
        or envs.VLLM_BATCH_INVARIANT
        # fp32 KV caches were never tuned.
        or (
            kv_quant_mode == KVQuantMode.NONE
            and kv_cache_dtype not in (torch.float16, torch.bfloat16)
        )
        # Only GQA with up to 8 KV heads per GPU is tuned.
        or num_heads_kv > 8
        or num_heads_q < 2 * num_heads_kv
    ):
        return None
    entry = table.get(kv_quant_mode, {}).get(head_size)
    if entry is None:
        return None
    if sliding_window == 0:
        return entry[batch_kind]
    by_window = entry["swa_" + batch_kind]
    return by_window[max(w for w in by_window if w <= sliding_window)]


@dataclass
class TritonAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor

    seq_threshold_3D: int
    num_par_softmax_segments: int
    softmax_segm_output: torch.Tensor
    softmax_segm_max: torch.Tensor
    softmax_segm_expsum: torch.Tensor

    causal: bool | torch.Tensor

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    mm_prefix_range_tensor: torch.Tensor | None = None
    rswa_prefix_lens: torch.Tensor | None = None
    rswa_window: int | None = None
    # Split-KV launch (TILE_SIZE, num_warps, num_stages); None keeps the default.
    split_kv_launch: tuple[int, int, int] | None = None


class TritonAttentionMetadataBuilder(AttentionMetadataBuilder[TritonAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS
    # Step-dependent fields reference persistent input buffers directly.
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.block_size = kv_cache_spec.block_size

        model_config = vllm_config.model_config
        # Compatible with models with non-uniform per-layer head counts.
        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        self.num_heads_kv = kv_cache_spec.num_kv_heads
        self.headdim = kv_cache_spec.head_size

        # Check if CUDA Graphs are enabled for decode
        self.decode_cudagraph_enabled = (
            self.vllm_config.compilation_config.cudagraph_mode
            in (
                CUDAGraphMode.FULL_AND_PIECEWISE,
                CUDAGraphMode.FULL_DECODE_ONLY,
                CUDAGraphMode.FULL,
            )
        )

        # The launch grid for the 2D kernel is defined as (num_q_blocks, num_heads_kv).
        # A lower bound for num_q_blocks is the number of sequences.
        # To ensure the minimum launch grid size is achieved, the number of sequences
        # must be at least equal to the threshold below.
        # If this threshold is not reached (i.e., the batch size is not large enough),
        # the 3D kernel will be selected instead.
        self.seq_threshold_3D = self._snap_to_CG_capture_size(
            MIN_LAUNCH_GRID_SIZE_2D // self.num_heads_kv
        )

        self.num_par_softmax_segments = NUM_PAR_SOFTMAX_SEGMENTS
        # On SM120, batches whose 16-segment decode grid under-fills the SMs use
        # 64. This counts requests, not Q blocks, on purpose: for 1..11 verify
        # requests (K=3/5, 8 q / 1 KV head, 2k-128k context) 64 segments were
        # faster or within 6% at 2k, and 1.1-3.6x faster from 8k up.
        self.max_seqs_64_segments = 0
        if current_platform.is_cuda() and current_platform.is_device_capability(
            (12, 0)
        ):
            self.max_seqs_64_segments = (current_platform.num_compute_units() - 1) // (
                NUM_PAR_SOFTMAX_SEGMENTS * self.num_heads_kv
            )
        elif current_platform.is_rocm():
            from vllm.platforms.rocm import get_cdna_version

            # 64 segments stay faster until the 16-segment grid has about two
            # programs per CU (measured on MI325X, 304 CUs).
            if get_cdna_version() == 3:
                self.max_seqs_64_segments = (
                    2 * current_platform.num_compute_units() - 1
                ) // (NUM_PAR_SOFTMAX_SEGMENTS * self.num_heads_kv)
        headdim_padded = next_power_of_2(self.headdim)
        max_query_len_3d = 1
        speculative_config = vllm_config.speculative_config
        # The INT4 launcher runs multi-query batches in 2D only.
        if (
            speculative_config is not None
            and kv_cache_spec.kv_quant_mode != KVQuantMode.INT4_PER_TOKEN_HEAD
        ):
            num_speculative_tokens = speculative_config.num_speculative_tokens or 0
            query_len = 1 + num_speculative_tokens * (
                2 if speculative_config.speculator_config.parallel_drafting else 1
            )
            max_query_len_3d = min(query_len, MAX_3D_QUERY_LEN)
        self.max_query_len_3d = max_query_len_3d
        # Tuned split-KV for decode and speculative-decoding verify batches; None
        # keeps vLLM's default.
        self.split_kv_decode = self._split_kv_config(kv_cache_spec, "decode")
        self.split_kv_verify = (
            self._split_kv_config(kv_cache_spec, "spec_decode")
            if max_query_len_3d > 1
            else None
        )
        self.seq_threshold_3D_decode = self._split_kv_threshold(self.split_kv_decode)
        self.seq_threshold_3D_verify = self._split_kv_threshold(self.split_kv_verify)
        # Scratch is indexed by query token, including verification tokens.
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_num_seqs_3d = min(self.seq_threshold_3D, max_num_seqs)
        max_num_tokens_3d = max_num_seqs_3d * max_query_len_3d
        # vLLM's default scratch rows. Batches without a tuned config only see these
        # rows in build(), so their 2D/3D choice stays the default.
        self.max_num_tokens_3d = max_num_tokens_3d
        max_num_tokens_3d = self._split_kv_scratch_rows(max_num_tokens_3d, max_num_seqs)
        if self.max_seqs_64_segments > 0:
            self.num_par_softmax_segments = 64
            # build() reuses this scratch at 16 segments with proportionally more rows.
            max_num_tokens_3d = max(
                min(self.max_seqs_64_segments, max_num_seqs_3d) * max_query_len_3d,
                cdiv(
                    max_num_tokens_3d,
                    self.num_par_softmax_segments // NUM_PAR_SOFTMAX_SEGMENTS,
                ),
            )
        self.softmax_segm_output = torch.empty(
            (
                max_num_tokens_3d,
                self.num_heads_q,
                self.num_par_softmax_segments,
                headdim_padded,
            ),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_max = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_expsum = torch.empty(
            (max_num_tokens_3d, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.rswa_window = model_config.rswa_window
        # R-SWA restages prefix lengths in build(), which the no-op
        # update_draft_decode_metadata() does not refresh.
        self.supports_draft_decode_metadata_update = self.rswa_window is None
        self.persistent_rswa_prefix_lens: torch.Tensor | None = None
        if self.rswa_window is not None:
            self.persistent_rswa_prefix_lens = torch.empty(
                vllm_config.scheduler_config.max_num_seqs,
                dtype=torch.int32,
                device=device,
            )

    def _split_kv_config(
        self, kv_cache_spec: AttentionSpec, batch_kind: str
    ) -> SplitKVConfig | None:
        if _rdna_split_kv_table() is None:
            return None
        sliding_window = self._sliding_window()
        if sliding_window is None:
            return None
        return get_split_kv_config(
            batch_kind,
            next_power_of_2(self.headdim),
            self.num_heads_q,
            self.num_heads_kv,
            kv_cache_spec.dtype,
            kv_cache_spec.kv_quant_mode,
            sliding_window,
        )

    def _sliding_window(self) -> int | None:
        """The sliding window shared by this group's layers (0 for none), or None
        if they differ."""
        layers = get_layers_from_vllm_config(
            self.vllm_config,
            AttentionLayerBase,  # type: ignore[type-abstract]
            self.layer_names,
        )
        windows = {
            getattr(layer, "sliding_window", None) or 0 for layer in layers.values()
        }
        if len(windows) > 1:
            return None
        return windows.pop() if windows else 0

    def _split_kv_threshold(self, config: SplitKVConfig | None) -> int:
        """Most requests a batch runs split-KV with under `config`: the largest
        request count below its min_programs_2d, snapped like vLLM's threshold."""
        if config is None or config.min_programs_2d is None:
            return self.seq_threshold_3D
        # min_programs_2d counts programs (requests x KV heads): split-KV runs while
        # requests x KV heads <= min_programs_2d - 1, i.e. for at most
        # (min_programs_2d - 1) // num_heads_kv requests. 0 means never; it is not
        # snapped, since the smallest capture size is at least 1.
        threshold = (config.min_programs_2d - 1) // self.num_heads_kv
        return self._snap_to_CG_capture_size(threshold) if threshold > 0 else 0

    def _split_kv_scratch_rows(self, min_rows: int, max_num_seqs: int) -> int:
        """Rows of the split-KV scratch, at least `min_rows`.

        The scratch keeps vLLM's allocation with NUM_PAR_SOFTMAX_SEGMENTS segments
        per row; build() views the same memory with each batch's segment count. A
        batch of `tokens` query tokens with `segments` segments fits while
        tokens x segments <= rows x NUM_PAR_SOFTMAX_SEGMENTS.
        """
        # Every batch that can run the tuned split-KV, as (config, requests, query
        # tokens per request): decode batches up to the decode threshold and verify
        # batches up to the verify threshold.
        batches = []
        if self.split_kv_decode is not None:
            max_reqs = min(self.seq_threshold_3D_decode, max_num_seqs)
            batches += [(self.split_kv_decode, n, 1) for n in range(1, max_reqs + 1)]
        if self.split_kv_verify is not None:
            max_reqs = min(self.seq_threshold_3D_verify, max_num_seqs)
            batches += [
                (self.split_kv_verify, n, self.max_query_len_3d)
                for n in range(1, max_reqs + 1)
            ]
        if not batches:
            return min_rows
        # Segments shrink as requests grow, so any batch size can need the most
        # (query token, segment) slots.
        slots = max(
            n * q * config.segments(n, self.num_heads_kv) for config, n, q in batches
        )
        # Whole rows at the largest segment count (one request), so that the view at
        # every segment count divides the scratch exactly.
        max_segments = max(
            config.segments(1, self.num_heads_kv) for config, _, _ in batches
        )
        return round_up(
            max(min_rows, cdiv(slots, NUM_PAR_SOFTMAX_SEGMENTS)),
            max(1, max_segments // NUM_PAR_SOFTMAX_SEGMENTS),
        )

    def _snap_to_CG_capture_size(self, threshold: int) -> int:
        # Move 2d/3d threshold to the nearest CG capture size so each captured decode
        # graph takes a single 2D/3D path.
        if not self.decode_cudagraph_enabled:
            return threshold
        capture_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
        assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."
        return min(capture_sizes, key=lambda x: abs(x - threshold))

    def _view_scratch(
        self,
        attn_metadata: TritonAttentionMetadata,
        segments: int,
        max_rows: int | None = None,
    ) -> None:
        """Point `attn_metadata` at the split-KV scratch laid out with
        `segments` segments per row, and at most `max_rows` rows."""
        attn_metadata.num_par_softmax_segments = segments
        attn_metadata.softmax_segm_output = self.softmax_segm_output.view(
            -1, self.num_heads_q, segments, self.softmax_segm_output.shape[-1]
        )[:max_rows]
        attn_metadata.softmax_segm_max = self.softmax_segm_max.view(
            -1, self.num_heads_q, segments
        )[:max_rows]
        attn_metadata.softmax_segm_expsum = self.softmax_segm_expsum.view(
            -1, self.num_heads_q, segments
        )[:max_rows]

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TritonAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # When doing full graph capture, setting seq_lens to
        # max_model_len will cause graph capture to be extremely
        # slow, so here we set it to 1.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> TritonAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor

        # Decode batches (one query token per request) and speculative-decoding
        # verify batches have their own threshold and split-KV config; other
        # batches use vLLM's threshold.
        if max_query_len == 1:
            seq_threshold_3D = self.seq_threshold_3D_decode
            split_kv = self.split_kv_decode
        elif max_query_len <= self.max_query_len_3d:
            seq_threshold_3D = self.seq_threshold_3D_verify
            split_kv = self.split_kv_verify
        else:
            seq_threshold_3D = self.seq_threshold_3D
            split_kv = None

        attn_metadata = TritonAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            causal=common_attn_metadata.causal,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
        )
        if split_kv is not None:
            # The segment count depends only on the (padded) batch size, so it is
            # fixed per CUDA graph.
            self._view_scratch(
                attn_metadata, split_kv.segments(seq_lens.shape[0], self.num_heads_kv)
            )
            attn_metadata.split_kv_launch = split_kv.launch
        elif self.split_kv_decode is not None:
            # The scratch is sized for the tuned batches; other multi-token batches
            # see vLLM's rows, so their 2D/3D choice stays the default.
            self._view_scratch(
                attn_metadata, NUM_PAR_SOFTMAX_SEGMENTS, self.max_num_tokens_3d
            )
        if self.max_seqs_64_segments > 0 and (
            self.max_seqs_64_segments < seq_lens.shape[0]
            or self.softmax_segm_max.shape[0] < num_actual_tokens
        ):
            # The 16-segment grid fills the SMs, or the 64-segment rows cannot
            # hold every query token: same scratch, 16-segment layout.
            segments = NUM_PAR_SOFTMAX_SEGMENTS
            attn_metadata.num_par_softmax_segments = segments
            attn_metadata.softmax_segm_output = self.softmax_segm_output.view(
                -1, self.num_heads_q, segments, self.softmax_segm_output.shape[-1]
            )
            attn_metadata.softmax_segm_max = self.softmax_segm_max.view(
                -1, self.num_heads_q, segments
            )
            attn_metadata.softmax_segm_expsum = self.softmax_segm_expsum.view(
                -1, self.num_heads_q, segments
            )

        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None:
            attn_metadata.mm_prefix_range = mm_ranges
            attn_metadata.mm_prefix_range_tensor = compute_mm_prefix_range_tensor(
                mm_ranges, num_reqs, seq_lens.device
            )

        rswa_prefix_lens = common_attn_metadata.rswa_prefix_lens
        if self.rswa_window is not None and rswa_prefix_lens is not None:
            assert self.persistent_rswa_prefix_lens is not None
            rswa_prefix_lens = rswa_prefix_lens.to(
                device=self.device, dtype=torch.int32, non_blocking=True
            )
            persistent_prefix_lens = self.persistent_rswa_prefix_lens[:num_reqs]
            persistent_prefix_lens.copy_(rswa_prefix_lens[:num_reqs])
            attn_metadata.rswa_prefix_lens = persistent_prefix_lens
            attn_metadata.rswa_window = self.rswa_window

        return attn_metadata

    def update_draft_decode_metadata(self, _metadata: TritonAttentionMetadata) -> None:
        pass


class TritonAttentionBackend(AttentionBackend):
    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Per-token-head modes pack inline fp32 scales after each head's
        data, so the content is (data + one scale) per K/V side."""
        mode = spec.kv_quant_mode
        if spec.state_content_bytes is not None or not mode.is_per_token_head:
            return spec
        hs_k, hs_v = spec.head_size, spec.head_size_v
        if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            hs_k, hs_v = hs_k // 2, hs_v // 2
        scale_bytes = get_dtype_size(torch.float32)
        content = (hs_k + hs_v) * get_dtype_size(spec.dtype) + 2 * scale_bytes
        return replace(spec, state_content_bytes=content)

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4_per_token_head",
        "int8_per_token_head",
        "fp8_per_token_head",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @classmethod
    def supports_rswa(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionImpl"]:
        return TritonAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["TritonAttentionMetadataBuilder"]:
        return TritonAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """TritonAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True


class TritonAttentionImpl(AttentionImpl):
    # Per-token-head quant: scale views carved from inline head padding.
    _k_scale_cache: torch.Tensor | None = None
    _v_scale_cache: torch.Tensor | None = None

    def _ensure_scale_caches(self, kv_cache: torch.Tensor) -> None:
        """Extract per-head scale views from the padded content dimension.

        The KV cache is packed as logical shape
        `(num_blocks, nkv, block_size, 2 * (hs + pad))` where
        `pad = sizeof(float32) / sizeof(cache_dtype)`.  The content dim holds
        `[K(hs) | K_scale(pad) | V(hs) | V_scale(pad)]` per (head, slot); the
        last `pad` elements of each half hold one float32 scale.  We create
        strided float32 views over those bytes.  `kv_cache` must be the
        packed logical tensor (call before any transpose), but may have HND or
        NHD physical strides.

        Scale shape: `(num_blocks, block_size, num_kv_heads)`
        """
        if self._k_scale_cache is not None:
            return
        from vllm.utils.torch_utils import get_dtype_size

        num_blocks, nkv, block_size, content = kv_cache.shape
        dtype_sz = kv_cache.element_size()
        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        padded_hs = content // 2
        hs = padded_hs - scale_pad

        raw = kv_cache.untyped_storage()
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(
            raw
        )

        def to_f32_units(elements: int) -> int:
            nbytes = elements * dtype_sz
            assert nbytes % 4 == 0
            return nbytes // 4

        # Actual strides (in float32 units) from the tensor. The logical cache
        # may be physically NHD, so do not assume C-contiguous HND layout.
        strides = kv_cache.stride()
        block_f32 = to_f32_units(strides[0])
        head_f32 = to_f32_units(strides[1])
        slot_f32 = to_f32_units(strides[2])
        # Scale sits at byte offset hs within each (K, then V) content half.
        base_off_f32 = to_f32_units(kv_cache.storage_offset())
        k_scale_off_f32 = base_off_f32 + to_f32_units(hs)
        v_scale_off_f32 = base_off_f32 + to_f32_units(padded_hs + hs)

        # Not initialized: each scale is written with its token before any
        # unmasked read, and an extensible KV cache backs only a prefix of
        # num_blocks during warmup.
        # K scales (first content half)
        self._k_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=k_scale_off_f32,
        )

        # V scales (second content half)
        self._v_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(block_f32, slot_f32, head_f32),
            storage_offset=v_scale_off_f32,
        )
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, self._k_scale_cache, self._v_scale_cache)

    def fused_output_quant_supported(self, quant_key: QuantKey):
        return quant_key == kFp8StaticTensorSym

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if current_platform.is_cuda():
            cap = current_platform.get_device_capability()
            cap_str = cap.as_version_str() if cap is not None else "unknown"
            dev = current_platform.get_device_name()
            if self.kv_cache_dtype.startswith("fp8") and not (
                current_platform.has_device_capability(89)
            ):
                suggested = (
                    "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
                )
                raise ValueError(
                    f"FP8 KV cache is not supported by the Triton attention backend "
                    f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                    f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
                )
            if self.kv_cache_dtype == "bfloat16" and not (
                current_platform.has_device_capability(80)
            ):
                raise ValueError(
                    f"bfloat16 KV cache is not supported on {dev} (compute capability "
                    f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                    f"--kv-cache-dtype float16."
                )
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.fp8_dtype = current_platform.fp8_dtype()

        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )
        self.use_alibi_sqrt = use_alibi_sqrt
        self.chunk_lookback = chunk_lookback
        self.supports_quant_query_input = current_platform.is_cuda()
        if current_platform.is_rocm():
            # Enable GPUs with fp8 MMA support
            from vllm.platforms.rocm import on_gfx11, on_gfx90a

            self.supports_quant_query_input = not (on_gfx90a() or on_gfx11())

        self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
        self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head
        if self._kv_quant_mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            from vllm.v1.attention.ops.int4_per_token_head import init_rht_signs

            init_rht_signs(
                head_size,
                torch.device(
                    current_platform.device_type,
                    torch.accelerator.current_device_index(),
                ),
            )

        # Enable tensor descriptors for Q/K/V load/store on platforms that
        # benefit from HW 2D block reads (Intel XPU).  The dead branch
        # is eliminated at Triton compile time, so other platforms see
        # zero cost when TD is off.
        #
        # ``VLLM_TRITON_USE_TD``:
        #   - unset or ``1``: on for XPU, off elsewhere,
        #   - ``0``: force TD off regardless of platform (useful for A/B).
        td_override = envs.VLLM_TRITON_USE_TD
        if td_override is None:
            self.use_td = current_platform.is_xpu()
        else:
            self.use_td = td_override and current_platform.is_xpu()
            if td_override and not self.use_td:
                logger.warning_once(
                    "VLLM_TRITON_USE_TD=1 is ignored by TRITON_ATTN: its "
                    "tensor-descriptor path is XPU-only."
                )
        self._set_kv_ptr_range = current_platform.is_rocm()

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with Paged Attention impl. in Triton.

        Args:
            layer: The attention layer, providing the q/k/v quantization scales.
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, num_kv_heads, block_size, 2 * head_size]
            attn_metadata: Metadata for attention.
            output: Tensor that the attention result is written into.
            output_scale: Scale for fused output quantization.
            output_block_scale: Block scale for fused output quantization;
                not supported by this backend.

        Returns:
            shape = [num_tokens, num_heads * head_size]

        """
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for TritonAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # KV cache arrives in logical (B, H, N, 2*hs) order.
        # Per-token-head quantized KV cache: handled by the core unified
        # kernel, which dequantizes per-(token, head) inline via constexpr
        # branches (INT8 / FP8) and dispatches to the packed INT4 kernel.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            q_descale = k_descale = v_descale = None
        # FP8 per-tensor / auto path (original flow).
        else:
            kv_cache = kv_cache.transpose(1, 2)
            hs = self.head_size
            key_cache, value_cache = kv_cache.split(hs, dim=-1)
            if (
                is_quantized_kv_cache(self.kv_cache_dtype)
                and key_cache.dtype != self.fp8_dtype
            ):
                key_cache = key_cache.view(self.fp8_dtype)
                value_cache = value_cache.view(self.fp8_dtype)
            if self._set_kv_ptr_range:
                set_triton_ptr_range(kv_cache, key_cache, value_cache)
            descale_shape = (
                attn_metadata.query_start_loc.shape[0] - 1,
                key_cache.shape[2],
            )
            q_descale = (
                layer._q_scale
                if (
                    self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    and query.dtype == self.fp8_dtype
                )
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)
            k_scale_cache = None
            v_scale_cache = None

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        seq_threshold_3D = attn_metadata.seq_threshold_3D
        num_par_softmax_segments = attn_metadata.num_par_softmax_segments
        softmax_segm_output = attn_metadata.softmax_segm_output
        softmax_segm_max = attn_metadata.softmax_segm_max
        softmax_segm_expsum = attn_metadata.softmax_segm_expsum

        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor
        if mm_prefix_range_tensor is not None and not layer.use_mm_prefix:
            mm_prefix_range_tensor = None

        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=mm_prefix_range_tensor,
            rswa_prefix_lens=attn_metadata.rswa_prefix_lens,
            rswa_window=attn_metadata.rswa_window,
            kv_quant_mode=self._kv_quant_mode,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            chunk_lookback=self.chunk_lookback,
            use_td=self.use_td,
            split_kv_launch=attn_metadata.split_kv_launch,
            mm_prefix_clamp_sliding_window=getattr(
                layer, "mm_prefix_clamp_sliding_window", False
            ),
        )

        return output

    def _pth_key_value_caches(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token-head K/V cache views (ensures scale caches; FP8 retyped)."""
        self._ensure_scale_caches(kv_cache)
        padded_hs = kv_cache.shape[-1] // 2
        key_cache, value_cache = kv_cache.transpose(1, 2).split(padded_hs, dim=-1)
        if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        return key_cache, value_cache

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer

        """
        # Quantized KV cache is not supported for encoder attention.
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantized KV cache is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        query_start_loc = attn_metadata.query_start_loc
        # No KV cache: K/V length is the query length, not seq_lens.
        seq_lens = query_start_loc[1:] - query_start_loc[:-1]
        max_query_len = attn_metadata.max_query_len

        # Call flash attention directly on Q, K, V tensors
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=query_start_loc,
            b_seq_len=seq_lens,
            max_input_len=max_query_len,
            is_causal=False,  # Encoder attention is bidirectional
            softmax_scale=self.scale,
            sliding_window_q=self.sliding_window[0],
            sliding_window_k=self.sliding_window[1],
            sinks=self.sinks,
        )
        return output

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        # Reshape the input keys and values and store them in the cache.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            triton_reshape_and_cache_flash_per_token_head_quant(
                key,
                value,
                key_cache,
                value_cache,
                k_scale_cache,
                v_scale_cache,
                slot_mapping,
                kv_quant_mode=self._kv_quant_mode,
            )
            return
        # For decoder and cross-attention, use KV cache as before.
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        if self._set_kv_ptr_range:
            set_triton_ptr_range(kv_cache, key_cache, value_cache)
        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        if self._is_per_token_head_quant:
            return False
        return rocm_aiter_ops.is_enabled()

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
        query_out: torch.Tensor | None = None,
        key_out: torch.Tensor | None = None,
    ):
        # (B, H, N, 2*hs) -> ((B, N, H, hs), (B, N, H, hs))
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        flash_layout = True

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        rocm_aiter_ops.triton_rope_and_cache(
            query,
            key,
            value,
            positions,
            cos_sin_cache,
            is_neox,
            key_cache,
            value_cache,
            layer_slot_mapping,
            layer._k_scale,
            layer._v_scale,
            flash_layout,
            is_fp8_kv_cache,
            query_out=query_out,
            key_out=key_out,
        )
