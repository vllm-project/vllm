# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 in-tree attention backend for vLLM v1 (CUDA and Intel XPU).

Implements:
  - Planar head-major 64-token DC sub-blocks with FP16 rotated DC means
  - 0-byte sign-bit per-token DC gate packed in bit 15 of the FP16 scale
  - Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  - 0-byte post-RoPE Cauchy-Schwarz preconditioning fused into R_k and R_q
  - Exact BF16 attention-sink preservation for positions 0..3
  - BlockPool-backed 64-token exact BF16 recent-token tail rings
"""

from __future__ import annotations

import contextlib
import os
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
try:
    from vllm.utils.platform_utils import is_pin_memory_available
except Exception:  # noqa: BLE001

    def is_pin_memory_available() -> bool:
        return torch.cuda.is_available()
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.triton_manifold import ManifoldNestedDemotionController
from vllm.v1.attention.ops.triton_manifold import (
    ANCHOR_MACRO_PERIOD as _ANCHOR_MACRO_PERIOD,
)
from vllm.v1.attention.ops.triton_manifold import (
    ANCHOR_PAGE_SIZE as _ANCHOR_PAGE_SIZE,
)
from vllm.v1.attention.ops.triton_manifold import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
)
from vllm.v1.attention.ops.triton_manifold import (
    DEFAULT_DEQUANT_SLAB_BYTES as _DEFAULT_DEQUANT_SLAB_BYTES,
    DEFAULT_DEQUANT_SLAB_TOKENS as _DEFAULT_DEQUANT_SLAB_TOKENS,
    MANIFOLD_PRESETS,
    MAX_DEQUANT_SLAB_BYTES as _MAX_DEQUANT_SLAB_BYTES,
    MAX_DEQUANT_SLAB_TOKENS as _MAX_DEQUANT_SLAB_TOKENS,
    NUM_EXACT_SINKS,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    TwoPageCommitTailRing,
    _cast_r,
    _cast_r_t,
    _is_dual_band_active,
    _is_graph_capturing,
    _rotate_kv_pair,
    _strip_dual_band_keys,
    anchor_page_slot_size,
    bp_tail_read_slice,
    bp_tail_write_slice,
    build_rht2_matrix,
    build_rht_matrix,
    compute_bp_tail_layout,
    compute_postrope_cs_precond,
    compute_safe_l0_skip_config,
    dc_subblock_size,
    dual_band_carrier_logit_addback_heads,
    find_contiguous_full_subblocks,
    get_auto_demote_config,
    get_lloyd_max_codebook,
    get_manifold_preset,
    is_absorbed_rv_enabled,
    is_anchor_page_16_enabled,
    is_auto_demote_enabled,
    is_dual_band_dc_enabled,
    is_rht2_enabled,
    manifold_anchor_page_dequant,
    manifold_anchor_page_dequant_slice,
    manifold_anchor_page_store,
    manifold_anchor_page_store_batch,
    manifold_anchor_page_store_prefill_batch,
    manifold_dequant_kv,
    manifold_dequant_kv_slice,
    manifold_nested_decode_attention,
    manifold_nested_encode_page,
    manifold_nested_encode_rotated_block,
    manifold_online_softmax_merge,
    manifold_paged_batched_verify_attention,
    manifold_paged_compressed_prefill_attention,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
    manifold_tail_write_verify,
    manifold_unpack_paged_to_bf16,
    prewarm_dual_band_carrier,
    prewarm_manifold_device_caches,
    resolve_dequant_slab_bytes,
    resolve_dequant_slab_tokens,
    should_skip_layer0_keys,
    slot_size,
)
from vllm.v1.attention.ops.triton_manifold import (
    MAX_BP_SPEC_TAIL_BLOCKS as _MAX_BP_SPEC_TAIL_BLOCKS,
)
from vllm.v1.attention.ops.triton_manifold import (
    MAX_BP_TAIL_BLOCKS as _MAX_BP_TAIL_BLOCKS,
)
from vllm.v1.attention.ops.triton_manifold import (
    TAIL_SUB_BLK as _TAIL_SUB_BLK,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_s4d_2b2b",
    "manifold_3b2b",
    "manifold_3b3b",
    "manifold_4b2b",
    "manifold_4b_s4d2b",
    "manifold_4b3b",
    "manifold_4b4b",
    "manifold_5b4b_fp16",
    "manifold_5b5b_fp16",
]
_MAX_SINK_SLOTS = 256
_DEFAULT_TAIL_SLOTS = 32
_LOCAL_TAIL_RING_LEN = 8
_ACTIVE_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass
class ManifoldMetadata(TurboQuantMetadata):
    """Per-step attention metadata for ManifoldKV v4 with BlockPool/local 2-page commit tail rings."""

    tail_slots: int = _DEFAULT_TAIL_SLOTS
    tail_blk_table: torch.Tensor | None = None
    has_spec_decode: bool = False
    use_local_tail: bool = False
    local_tail_cap: int = 0
    tail_sub_blk: int = _TAIL_SUB_BLK
    tail_ring_pages: int = 1
    use_anchor_page_16: bool = False
    uniform_query_len: int = 0
    positions: torch.Tensor | None = None
    pos_offset: int = 0
    kv_usage_ratio: float | None = None
    dequant_slab_tokens: int = _DEFAULT_DEQUANT_SLAB_TOKENS


# Single shared flat BF16 scratch slab per device (reused across ALL layers & ALL (Hk, D) shapes!).
# Strictly bounded <= 16 MiB default / <= 32 MiB hard ceiling (NEVER O(max_model_len)!).
_SCRATCH_KV: dict[str, torch.Tensor] = {}
_CU_SEQLENS_2_CACHE: dict[tuple[str, int], torch.Tensor] = {}


def _scratch_device_key(device: torch.device | str) -> str:
    """Canonicalize `cuda` -> `cuda:<current_idx>` so all callers share one slab per GPU."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    if (
        dev.type == "xpu"
        and dev.index is None
        and hasattr(torch, "xpu")
        and torch.xpu.is_available()
    ):
        return f"xpu:{torch.xpu.current_device()}"
    return str(dev)


def _is_scratch_prefill_enabled() -> bool:
    """True when fast bounded-slab chunk-and-merge FlashAttention prefill is active.

    Default is ON (`<= 16 MiB` single shared flat slab per device, pre-reserved during
    `profile_run()` so `gpu_memory_utilization=0.95..1.0` never OOMs). Set
    `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0` to force zero-scratch direct Triton prefill.
    """
    raw = os.environ.get("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _get_cu_seqlens_2(device: torch.device, n: int) -> torch.Tensor:
    key = (_scratch_device_key(device), int(n))
    t = _CU_SEQLENS_2_CACHE.get(key)
    if t is None:
        t = torch.tensor([0, int(n)], device=device, dtype=torch.int32)
        if not _is_graph_capturing(device):
            if len(_CU_SEQLENS_2_CACHE) >= 256:
                _CU_SEQLENS_2_CACHE.clear()
            _CU_SEQLENS_2_CACHE[key] = t
    return t


def clear_scratch_kv() -> None:
    """Release the cached shared prefill dequant scratch slab(s)."""
    _SCRATCH_KV.clear()
    _CU_SEQLENS_2_CACHE.clear()


def scratch_kv_bytes(device: torch.device | str | None = None) -> int:
    """Total BF16 bytes currently allocated across the shared `_SCRATCH_KV` slab(s)."""
    target = torch.device(device) if device is not None else None
    total = 0
    for k_dev, buf in _SCRATCH_KV.items():
        kd = torch.device(k_dev)
        if target is None or (
            kd.type == target.type
            and (target.index is None or kd.index == target.index)
        ):
            total += buf.numel() * buf.element_size()
    return total


def _reserve_scratch_kv(
    device: torch.device,
    Hk: int,
    D: int,
    *,
    max_num_batched_tokens: int | None = None,
    block_size: int = 64,
    max_model_len: int = 0,
    max_slab_bytes: int | None = None,
) -> int:
    """Pre-allocate (or verify) the single shared bounded flat BF16 slab on `device`.

    Called during `profile_run()` (BEFORE vLLM computes available KV cache memory) and
    idempotently in `_reserve_workspace()`, guaranteeing 0 extra post-profiling allocations
    and 0 OOM even at `gpu_memory_utilization=1.0`, across all layers and heterogeneous
    `(Hk, D)` shapes (e.g. Gemma-4 D=256/512). Returns the reserved token capacity.
    """
    if Hk <= 0 or D <= 0:
        return 0
    dev = torch.device(device)
    slab_cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        num_kv_heads=Hk,
        head_size=D,
        max_slab_bytes=max_slab_bytes,
    )
    bs = max(1, int(block_size))
    if max_model_len > 0:
        alloc_len = min(((int(max_model_len) + bs - 1) // bs) * bs, slab_cap)
    else:
        alloc_len = slab_cap
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2  # BF16 = 2 bytes/elem
    need_elems = min(max_elems, 2 * alloc_len * int(Hk) * int(D))
    if need_elems <= 0:
        return 0
    key = _scratch_device_key(dev)
    buf = _SCRATCH_KV.get(key)
    if buf is None or buf.numel() < need_elems or buf.numel() > max_elems:
        if _is_graph_capturing(dev):
            return slab_cap
        _SCRATCH_KV[key] = torch.empty(
            (need_elems,), device=dev, dtype=torch.bfloat16
        )
    return alloc_len


def _get_scratch_kv(
    device: torch.device,
    kv_len: int,
    Hk: int,
    D: int,
    *,
    max_slab_tokens: int | None = None,
    max_slab_bytes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return strictly bounded BF16 `(k_slab, v_slab)` views from the single shared device slab.

    NEVER sizes to `max_model_len`: capped strictly to
    `resolve_dequant_slab_tokens(..., num_kv_heads=Hk, head_size=D)` (`<= 4096` tokens AND
    `<= 16 MiB` default / `<= 32 MiB` hard ceiling). Callers with `kv_len > cap` MUST
    chunk-and-merge over bounded slabs.
    """
    cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_slab_tokens,
        block_size=1,
        num_kv_heads=Hk,
        head_size=D,
        max_slab_bytes=max_slab_bytes,
    )
    if kv_len > cap:
        raise ValueError(
            f"ManifoldKV scratch slab request kv_len={kv_len} exceeds bounded slab cap={cap}; "
            "chunk-and-merge over bounded slabs <= min(max_num_batched_tokens, 4096) and <= 32 MiB."
        )
    dev = torch.device(device)
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2
    side_elems = int(kv_len) * int(Hk) * int(D)
    need_elems = 2 * side_elems
    if need_elems > max_elems:
        raise ValueError(
            f"ManifoldKV scratch slab request ({need_elems * 2} B) exceeds bounded byte cap ({byte_cap} B)."
        )
    key = _scratch_device_key(dev)
    buf = _SCRATCH_KV.get(key)
    if buf is None or buf.numel() < need_elems or buf.numel() > max_elems:
        alloc_len = min(cap, max(kv_len, ((max(kv_len, 256) + 255) // 256) * 256))
        alloc_elems = min(max_elems, max(need_elems, 2 * alloc_len * int(Hk) * int(D)))
        buf = torch.empty((alloc_elems,), device=dev, dtype=torch.bfloat16)
        if not _is_graph_capturing(dev):
            _SCRATCH_KV[key] = buf
    k_view = buf[:side_elems].view(kv_len, Hk, D)
    v_view = buf[side_elems : 2 * side_elems].view(kv_len, Hk, D)
    return k_view, v_view


class ManifoldAttentionBackend(TurboQuantAttentionBackend):
    """In-tree vLLM v1 backend for ManifoldKV `manifold_*` KV dtypes."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MANIFOLD_DTYPES
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    _preset_name: ClassVar[str | None] = None

    @classmethod
    def _resolve_preset_name(cls, spec: AttentionSpec) -> str | None:
        if cls._preset_name is not None:
            return cls._preset_name
        mode = getattr(spec, "kv_quant_mode", None)
        if mode is not None and getattr(mode, "is_manifold", False):
            return mode.name.lower()
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
            cache_dtype = getattr(
                getattr(cfg, "cache_config", None), "cache_dtype", None
            )
            if isinstance(cache_dtype, str) and cache_dtype in MANIFOLD_PRESETS:
                return cache_dtype
        except Exception:
            pass
        return None

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Compute exact per-head packed slot size (and 1-page / 2-page commit BlockPool
        tail count, supporting both `B=64` and APC-safe `P=16` Causal Anchor-Page mode)."""
        if spec.state_content_bytes is not None:
            return spec
        if spec.dtype != torch.uint8:
            return spec
        qmode = getattr(spec, "kv_quant_mode", None)
        if qmode is not None and getattr(qmode, "name", "") == "NONE":
            return spec
        preset_name = cls._resolve_preset_name(spec)
        if preset_name is None or preset_name not in MANIFOLD_PRESETS:
            return spec

        use_anchor16 = (spec.block_size == _ANCHOR_PAGE_SIZE) or (
            is_anchor_page_16_enabled() and spec.block_size % _ANCHOR_PAGE_SIZE == 0
        )
        tail_sub_blk = _ANCHOR_PAGE_SIZE if use_anchor16 else _TAIL_SUB_BLK
        if use_anchor16 and spec.block_size == _ANCHOR_PAGE_SIZE:
            ss = anchor_page_slot_size(
                spec.head_size, preset_name, page_size=_ANCHOR_PAGE_SIZE
            )
        else:
            eff_block_size = 64 if spec.block_size == 1 else spec.block_size
            ss = slot_size(spec.head_size, preset_name, block_size=eff_block_size)

        if hasattr(spec, "extra_blocks_per_req"):
            has_spec_decode = False
            try:
                from vllm.config import get_current_vllm_config

                cfg = get_current_vllm_config()
                has_spec_decode = getattr(cfg, "speculative_config", None) is not None
            except Exception:
                pass
            # v4: NEVER disable BlockPool tails under speculative decode!
            # Use a 2-page commit tail ring so uncommitted draft tokens are never flushed.
            ring_pages = 2 if has_spec_decode else 1
            extra_blks = (
                compute_bp_tail_layout(
                    spec.block_size,
                    ss,
                    spec.head_size,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=ring_pages,
                )[0]
                if spec.block_size >= tail_sub_blk
                else 0
            )
            return replace(spec, state_content_bytes=ss, extra_blocks_per_req=extra_blks)
        return replace(spec, state_content_bytes=ss)

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_KV"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        if is_anchor_page_16_enabled():
            return _ANCHOR_PAGE_SIZE
        return max(64, default_block_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [16, 32, MultipleOf(64)]

    @staticmethod
    def get_impl_cls() -> type[ManifoldAttentionImpl]:
        return ManifoldAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ManifoldAttentionMetadataBuilder]:
        return ManifoldAttentionMetadataBuilder

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in MANIFOLD_PRESETS

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256, 512)

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


class ManifoldAttentionMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder for ManifoldKV-v2 with BlockPool-backed tail tables."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Defensively release any max_model_len dequant scratch buffers a parent
        # TurboQuantMetadataBuilder may have allocated during super().__init__().
        for _attr in ("_dequant_k", "_dequant_v", "_scratch_k", "_scratch_v", "_kv_dequant_buf"):
            if getattr(self, _attr, None) is not None:
                setattr(self, _attr, None)
        max_num_seqs = max(1, int(self.vllm_config.scheduler_config.max_num_seqs))
        raw_batched = int(
            getattr(
                getattr(self.vllm_config, "scheduler_config", None),
                "max_num_batched_tokens",
                0,
            )
            or 0
        )
        self._dequant_slab_tokens = resolve_dequant_slab_tokens(
            max_num_batched_tokens=raw_batched if raw_batched > 0 else None,
            block_size=self.kv_cache_spec.block_size,
            num_kv_heads=self.kv_cache_spec.num_kv_heads,
            head_size=self.kv_cache_spec.head_size,
        )
        self._has_spec_decode = (
            getattr(self.vllm_config, "speculative_config", None) is not None
        )
        self._use_anchor_page_16 = (
            self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
            or (
                is_anchor_page_16_enabled()
                and self.kv_cache_spec.block_size % _ANCHOR_PAGE_SIZE == 0
            )
        )
        self._tail_sub_blk = (
            _ANCHOR_PAGE_SIZE if self._use_anchor_page_16 else _TAIL_SUB_BLK
        )
        self._tail_ring_pages = 2 if self._has_spec_decode else 1
        self._max_tbt_cols = (
            _MAX_BP_SPEC_TAIL_BLOCKS if self._has_spec_decode else _MAX_BP_TAIL_BLOCKS
        )
        self._use_bp_tail = (
            self.kv_cache_spec.block_size >= self._tail_sub_blk
            and getattr(self.kv_cache_spec, "extra_blocks_per_req", 0) > 0
        )
        local_tail_env = (
            os.environ.get("VLLM_MANIFOLD_LOCAL_TAIL", "auto").strip().lower()
        )
        if local_tail_env in ("0", "false", "no"):
            want_local_tail = False
        elif local_tail_env in ("1", "true", "yes"):
            want_local_tail = True
        else:
            # Default ("auto"): enable the per-layer BF16 local tail ring only where
            # it helps (<=2-bit K or V presets, spec-decode rollback, auto-demotion),
            # avoiding unnecessary VRAM overhead on 3b+/4b+/5b+ presets.
            preset_name = None
            qmode = getattr(self.kv_cache_spec, "kv_quant_mode", None)
            if qmode is not None and getattr(qmode, "is_manifold", False):
                preset_name = qmode.name.lower()
            if preset_name is None:
                cache_dtype = getattr(
                    getattr(self.vllm_config, "cache_config", None),
                    "cache_dtype",
                    None,
                )
                if isinstance(cache_dtype, str) and cache_dtype in MANIFOLD_PRESETS:
                    preset_name = cache_dtype
            if preset_name is not None and preset_name in MANIFOLD_PRESETS:
                preset_obj = get_manifold_preset(preset_name)
                want_local_tail = (
                    preset_obj.k_bits <= 2
                    or preset_obj.v_bits <= 2
                    or self._has_spec_decode
                    or is_auto_demote_enabled()
                )
            else:
                want_local_tail = True
        self._use_local_tail = (
            (not self._use_bp_tail)
            and self.kv_cache_spec.block_size >= self._tail_sub_blk
            and want_local_tail
        )
        sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
        cache_cfg = getattr(self.vllm_config, "cache_config", None)
        can_cont = bool(
            getattr(sched_cfg, "enable_chunked_prefill", False)
            or getattr(cache_cfg, "enable_prefix_caching", False)
            or self._has_spec_decode
        )
        slack = min(max_num_seqs, 4) if can_cont else min(max_num_seqs, 2)
        slots_override = os.environ.get("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "").strip()
        if slots_override.isdigit() and int(slots_override) > 0:
            self._local_tail_cap = int(slots_override)
        else:
            self._local_tail_cap = max(2, max_num_seqs + slack)
        self._tail_slots = max(max_num_seqs + slack, self._local_tail_cap)
        self._local_tail_lru: OrderedDict[int, int] = OrderedDict()
        self._local_tail_free: list[int] = list(range(self._local_tail_cap, 0, -1))
        comp_cfg = getattr(self.vllm_config, "compilation_config", None)
        max_cg = int(getattr(comp_cfg, "max_cudagraph_capture_size", 0) or 0)
        cg_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None)
        if cg_sizes:
            max_cg = max(max_cg, max(int(x) for x in cg_sizes))
        buf_cap = max(self._tail_slots + 64, max_cg, 512)
        self._bp_tail_blk_table = torch.zeros(
            (buf_cap, self._max_tbt_cols), device=self.device, dtype=torch.int32
        )
        pin = is_pin_memory_available()
        self._local_tail_cpu_ring = [
            torch.zeros((buf_cap, 2), dtype=torch.int32, pin_memory=pin)
            for _ in range(_LOCAL_TAIL_RING_LEN)
        ]
        self._local_tail_ring_idx = 0
        self._in_cg_capture = False
        self._local_tail_dec_cache_key: tuple[Any, ...] | None = None
        self._local_tail_dec_cache_r: int = 0

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: Any, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        # FULL CUDA graphs are supported across both B=64 and P=16 Anchor-Page modes,
        # including with VLLM_MANIFOLD_AUTO_DEMOTE=1 (zero-overhead GPU fast path under
        # high_water_mark; pressure demotion triggers out-of-band only above watermark).
        if os.environ.get(
            "VLLM_MANIFOLD_CUDAGRAPH_NEVER", ""
        ).strip().lower() in ("1", "true", "yes"):
            return getattr(AttentionCGSupport, "NEVER", cls._cudagraph_support)
        if getattr(vllm_config, "speculative_config", None) is not None:
            return getattr(
                AttentionCGSupport,
                "UNIFORM_BATCH",
                AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
            )
        return cls._cudagraph_support

    def _ensure_tail_buf(self, num_reqs: int) -> None:
        if num_reqs > self._bp_tail_blk_table.shape[0]:
            cap = num_reqs + 64
            logger.warning(
                "ManifoldKV resizing _bp_tail_blk_table from %d to %d; "
                "captured CUDA graphs may hold stale pointers if capture already ran.",
                self._bp_tail_blk_table.shape[0],
                cap,
            )
            self._bp_tail_blk_table = torch.zeros(
                (cap, self._max_tbt_cols),
                device=self.device,
                dtype=torch.int32,
            )
            pin = is_pin_memory_available()
            self._local_tail_cpu_ring = [
                torch.zeros((cap, 2), dtype=torch.int32, pin_memory=pin)
                for _ in range(_LOCAL_TAIL_RING_LEN)
            ]
            self._local_tail_ring_idx = 0

    def _alloc_local_tail_slot(
        self, phys_blk: int, protected: set[int] | None = None
    ) -> int:
        if phys_blk <= 0:
            return 0
        slot = self._local_tail_lru.get(phys_blk)
        if slot is not None:
            self._local_tail_lru.move_to_end(phys_blk)
            return slot
        if self._local_tail_free:
            slot = self._local_tail_free.pop()
        else:
            evict_key: int | None = None
            for k in self._local_tail_lru:
                if protected is None or k not in protected:
                    evict_key = k
                    break
            if evict_key is None:
                return 0
            slot = self._local_tail_lru.pop(evict_key)
        self._local_tail_lru[phys_blk] = slot
        return slot

    def _reset_warmup_state_for_capture(self) -> None:
        if _is_graph_capturing(self.device):
            return
        self._local_tail_lru.clear()
        self._local_tail_free = list(range(self._local_tail_cap, 0, -1))
        self._local_tail_dec_cache_key = None
        self._local_tail_dec_cache_r = 0
        for layer in list(_ACTIVE_LAYERS):
            real_num_blocks = 0
            kv_bound = getattr(layer, "kv_cache", None)
            if isinstance(kv_bound, torch.Tensor) and kv_bound.ndim >= 1:
                if kv_bound.device.type == self.device.type and (
                    self.device.index is None or kv_bound.device.index == self.device.index
                ):
                    real_num_blocks = int(kv_bound.shape[0])
            elif isinstance(kv_bound, (list, tuple)):
                for t in kv_bound:
                    if (
                        isinstance(t, torch.Tensor)
                        and t.ndim >= 1
                        and t.device.type == self.device.type
                        and (self.device.index is None or t.device.index == self.device.index)
                    ):
                        real_num_blocks = max(real_num_blocks, int(t.shape[0]))
            b2s = getattr(layer, "_mkv_blk_to_sink", None)
            if (
                b2s is not None
                and b2s.device.type == self.device.type
                and (self.device.index is None or b2s.device.index == self.device.index)
            ):
                # If vLLM bound the real KV cache after profile_run's dummy cache,
                # size _mkv_blk_to_sink to the exact final block count BEFORE graph capture
                # so captured graphs hold a permanent, pointer-stable map without a
                # 262144-entry over-allocation.
                if real_num_blocks > b2s.shape[0]:
                    b2s = torch.full(
                        (real_num_blocks,), -1, device=b2s.device, dtype=torch.int32
                    )
                    layer._mkv_blk_to_sink = b2s
                else:
                    b2s.fill_(-1)
                sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
                if isinstance(sink_map, dict):
                    sink_map.clear()
                owner = getattr(layer, "_mkv_sink_owner", None)
                if isinstance(owner, list):
                    for i in range(len(owner)):
                        owner[i] = -1
                layer._mkv_sink_cursor = 0
            # Size _mkv_anchor_dc_slab to the exact real KV block count BEFORE graph capture
            # so captured P=16 CUDA graphs hold a permanent, pointer-stable anchor DC slab!
            cur_adc = getattr(layer, "_mkv_anchor_dc_slab", None)
            if self._use_anchor_page_16 and real_num_blocks > 0:
                if cur_adc is None or (
                    cur_adc.device.type == self.device.type
                    and (self.device.index is None or cur_adc.device.index == self.device.index)
                    and cur_adc.shape[0] < real_num_blocks
                ):
                    hk_adc = int(
                        cur_adc.shape[1]
                        if cur_adc is not None
                        else getattr(self.kv_cache_spec, "num_kv_heads", 1)
                    )
                    d_adc = int(
                        cur_adc.shape[3]
                        if cur_adc is not None
                        else getattr(self.kv_cache_spec, "head_size", 128)
                    )
                    layer._mkv_anchor_dc_slab = torch.zeros(
                        (real_num_blocks, hk_adc, 2, d_adc),
                        device=self.device,
                        dtype=torch.float16,
                    )
                elif cur_adc is not None:
                    cur_adc.zero_()
            ctrl = getattr(layer, "_mkv_nested_controller", None)
            if ctrl is not None and real_num_blocks > 0:
                ctrl.ensure_capacity(real_num_blocks)
            carrier = getattr(layer, "_mkv_dual_band_carrier", None)
            if carrier is not None:
                hq_l = int(getattr(layer, "num_heads", 0) or 0)
                if hq_l > 0:
                    prewarm_dual_band_carrier(carrier, self.device, hq_l)

    def _make_metadata(
        self,
        cam: CommonAttentionMetadata,
        num_decodes: int,
        num_decode_tokens: int,
        tail_blk_table: torch.Tensor | None,
        uniform_query_len: int = 0,
    ) -> ManifoldMetadata:
        return ManifoldMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            # Under speculative decoding, cam.seq_lens_cpu_upper_bound is only an upper bound
            # assuming 100% draft acceptance; leave None so exact GPU seq_lens is read once/step.
            seq_lens_cpu=(None if self._has_spec_decode else cam.seq_lens_cpu_upper_bound),
            tail_slots=self._tail_slots,
            tail_blk_table=tail_blk_table,
            has_spec_decode=self._has_spec_decode,
            use_local_tail=self._use_local_tail,
            local_tail_cap=self._local_tail_cap,
            tail_sub_blk=self._tail_sub_blk,
            tail_ring_pages=self._tail_ring_pages,
            use_anchor_page_16=self._use_anchor_page_16,
            uniform_query_len=uniform_query_len,
            positions=getattr(cam, "positions", None),
            dequant_slab_tokens=self._dequant_slab_tokens,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> ManifoldMetadata:
        if not self._in_cg_capture:
            self._reset_warmup_state_for_capture()
            self._in_cg_capture = True
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        is_p16_anchor = (
            self._use_anchor_page_16
            and self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
        )
        if not is_p16_anchor and (self._use_bp_tail or self._use_local_tail):
            self._ensure_tail_buf(num_reqs)
            self._bp_tail_blk_table[:num_reqs].zero_()
        u_qlen = 0
        if num_reqs > 0 and cam.max_query_len > 1 and cam.num_actual_tokens == num_reqs * cam.max_query_len:
            u_qlen = int(cam.max_query_len)
            cam.seq_lens.fill_(u_qlen)
        else:
            cam.seq_lens.fill_(1)
        bp_view = (
            self._bp_tail_blk_table[:num_reqs]
            if (not is_p16_anchor and (self._use_bp_tail or self._use_local_tail))
            else None
        )
        return self._make_metadata(
            cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
        )

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        self._in_cg_capture = False
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        bp_view: torch.Tensor | None = None
        src = getattr(cam, "tail_block_table", None)
        tail_mask = self._tail_sub_blk - 1
        is_p16_anchor = (
            self._use_anchor_page_16
            and self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
        )
        u_qlen = 0
        if (
            num_reqs > 0
            and 2 <= cam.max_query_len <= 16
            and cam.query_start_loc_cpu is not None
        ):
            q_lens_chk = (
                cam.query_start_loc_cpu[1 : num_reqs + 1]
                - cam.query_start_loc_cpu[:num_reqs]
            )
            if bool((q_lens_chk == cam.max_query_len).all()):
                u_qlen = int(cam.max_query_len)
        if self._use_bp_tail and not is_p16_anchor:
            self._ensure_tail_buf(num_reqs)
            bp_view = self._bp_tail_blk_table[:num_reqs]
            bp_view.zero_()
            if src is not None and num_reqs > 0:
                r_n = min(num_reqs, src.shape[0])
                c_n = min(self._max_tbt_cols, src.shape[1])
                bp_view[:r_n, :c_n].copy_(src[:r_n, :c_n], non_blocking=True)
        elif self._use_local_tail and not is_p16_anchor:
            self._ensure_tail_buf(num_reqs)
            bp_view = self._bp_tail_blk_table[:num_reqs]
            r_n = min(num_reqs, cam.block_table_tensor.shape[0])
            bs = self.kv_cache_spec.block_size
            # Zero-sync fast path for steady-state B=64 decode: when req_idx & logical
            # block indices are unchanged on CPU, bp_view already holds exact tail slots!
            req_idx_np = getattr(cam, "req_idx", None)
            sl_cpu_ub = cam.seq_lens_cpu_upper_bound
            if (
                not self._has_spec_decode
                and cam.max_query_len == 1
                and r_n > 0
                and r_n == self._local_tail_dec_cache_r
                and req_idx_np is not None
                and sl_cpu_ub is not None
                and len(req_idx_np) >= r_n
                and sl_cpu_ub.shape[0] >= r_n
            ):
                cur_bidx_cpu = tuple(
                    max(0, int(x) - 1) // bs for x in sl_cpu_ub[:r_n].tolist()
                )
                cache_key = (
                    num_reqs,
                    r_n,
                    tuple(int(x) for x in req_idx_np[:r_n]),
                    cur_bidx_cpu,
                )
                if cache_key == self._local_tail_dec_cache_key:
                    return self._make_metadata(
                        cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
                    )
            else:
                cache_key = None
            if r_n > 0 and cam.block_table_tensor.shape[1] > 0:
                max_b = cam.block_table_tensor.shape[1]
                sl_g = cam.seq_lens[:r_n]
                valid_sl = sl_g > 0
                cur_idx = (
                    ((sl_g - 1).clamp_min(0) // bs).to(torch.int64).clamp(0, max_b - 1)
                )
                req_need_prev: list[bool] | None = None
                prev_idx_t: torch.Tensor | None = None
                if cam.max_query_len > 1:
                    qsl_c = cam.query_start_loc_cpu
                    sl_c = cam.seq_lens_cpu_upper_bound
                    if qsl_c is not None and sl_c is not None:
                        q_lens = (qsl_c[1 : r_n + 1] - qsl_c[:r_n]).tolist()
                        sl_list = sl_c[:r_n].tolist()
                        req_need_prev = [
                            (sl_list[r] - q_lens[r]) > 0
                            and ((sl_list[r] - q_lens[r]) & tail_mask) != 0
                            for r in range(r_n)
                        ]
                        if any(req_need_prev):
                            prev_idx_t = torch.tensor(
                                [
                                    min(
                                        max_b - 1,
                                        max(0, (sl_list[r] - q_lens[r] - 1) // bs),
                                    )
                                    for r in range(r_n)
                                ],
                                device=cam.block_table_tensor.device,
                                dtype=torch.int64,
                            )
                if prev_idx_t is not None:
                    both_idx = torch.stack([cur_idx, prev_idx_t], dim=1)
                    both_blks = cam.block_table_tensor[:r_n].gather(1, both_idx)
                    both_blks = torch.where(
                        valid_sl.unsqueeze(1), both_blks, torch.zeros_like(both_blks)
                    )
                    both_list = both_blks.tolist()
                    cur_blks = [int(row[0]) for row in both_list]
                    prev_blks = [
                        int(both_list[r][1])
                        if (req_need_prev is not None and req_need_prev[r])
                        else 0
                        for r in range(r_n)
                    ]
                else:
                    cur_t = cam.block_table_tensor[:r_n].gather(
                        1, cur_idx.unsqueeze(1)
                    ).squeeze(1)
                    cur_t = torch.where(valid_sl, cur_t, torch.zeros_like(cur_t))
                    cur_blks = [int(x) for x in cur_t.tolist()]
                    prev_blks = None

                # Protect and touch all active keys first so nothing in this batch is evicted
                protected: set[int] = set()
                for b in cur_blks:
                    if b > 0:
                        protected.add(b)
                        if b in self._local_tail_lru:
                            self._local_tail_lru.move_to_end(b)
                if prev_blks is not None:
                    for b in prev_blks:
                        if b > 0:
                            protected.add(b)
                            if b in self._local_tail_lru:
                                self._local_tail_lru.move_to_end(b)
                cpu_buf = self._local_tail_cpu_ring[self._local_tail_ring_idx]
                self._local_tail_ring_idx = (self._local_tail_ring_idx + 1) & (
                    _LOCAL_TAIL_RING_LEN - 1
                )
                cpu_view = cpu_buf[:num_reqs]
                cpu_np = cpu_view.numpy()
                for r in range(r_n):
                    cpu_np[r, 0] = self._alloc_local_tail_slot(
                        cur_blks[r], protected=protected
                    )
                    cpu_np[r, 1] = (
                        self._alloc_local_tail_slot(prev_blks[r], protected=protected)
                        if (prev_blks is not None and prev_blks[r] > 0)
                        else 0
                    )
                if r_n < num_reqs:
                    cpu_np[r_n:num_reqs, :] = 0
                bp_view.zero_()
                bp_view[:, :2].copy_(cpu_view, non_blocking=cpu_buf.is_pinned())
                if cache_key is not None:
                    self._local_tail_dec_cache_key = cache_key
                    self._local_tail_dec_cache_r = r_n
                else:
                    self._local_tail_dec_cache_key = None
            else:
                bp_view.zero_()
                self._local_tail_dec_cache_key = None
        return self._make_metadata(
            cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
        )

    def _reserve_workspace(self) -> None:
        # Reserve the single shared bounded BF16 prefill slab (<= 16 MiB default, <= 32 MiB
        # hard cap — NEVER O(max_model_len) / 2+ GiB!). Idempotent if already reserved during
        # `profile_run()` before KV-pool sizing; skipped only when explicitly disabled via
        # `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0`.
        if not _is_scratch_prefill_enabled():
            return
        sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
        cache_cfg = getattr(self.vllm_config, "cache_config", None)
        model_cfg = getattr(self.vllm_config, "model_config", None)
        can_continuation = bool(
            getattr(sched_cfg, "enable_chunked_prefill", False)
            or getattr(cache_cfg, "enable_prefix_caching", False)
            or getattr(self.vllm_config, "speculative_config", None) is not None
        )
        max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
        if (
            can_continuation
            and self.kv_cache_spec.head_size <= 256
            and is_flash_attn_varlen_func_available()
            and max_model_len > 0
        ):
            bs = self.kv_cache_spec.block_size
            raw_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 0) or 0)
            _reserve_scratch_kv(
                self.device,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
                max_num_batched_tokens=(raw_batched if raw_batched > 0 else None),
                block_size=bs,
                max_model_len=max_model_len,
            )


class ManifoldAttentionImpl(TurboQuantAttentionImpl):
    """Full ManifoldKV-v2 attention implementation (CUDA and Intel XPU)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "manifold_5b5b_fp16",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        if logits_soft_cap is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support logits_soft_cap."
            )
        if alibi_slopes is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support alibi_slopes."
            )
        if head_size not in (64, 128, 256, 512):
            raise ValueError(
                f"ManifoldAttentionImpl requires head_size in (64, 128, 256, 512), got {head_size}"  # noqa: E501
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        self.sliding_window = sliding_window
        self.sinks = kwargs.get("sinks")
        self.fa_version = get_flash_attn_version(head_size=head_size)

    def _ensure_on_device(
        self,
        layer: Any,
        device: torch.device | str,
        tail_slots: int = _DEFAULT_TAIL_SLOTS,
        num_blocks: int = 0,
        use_local_tail: bool = False,
        local_tail_cap: int = 0,
        tail_sub_blk: int = _TAIL_SUB_BLK,
        tail_ring_pages: int = 1,
        use_anchor_page_16: bool = False,
        active_dtype: torch.dtype | None = None,
    ) -> None:
        dev = torch.device(device)
        with contextlib.suppress(TypeError):
            _ACTIVE_LAYERS.add(layer)
        cfg = None
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
        except Exception:
            cfg = None
        eff_tail_slots = int(tail_slots)
        if eff_tail_slots <= 0:
            eff_tail_slots = _DEFAULT_TAIL_SLOTS
            cfg_seqs = int(
                getattr(getattr(cfg, "scheduler_config", None), "max_num_seqs", 0) or 0
            )
            if cfg_seqs > 0:
                eff_tail_slots = max(2, cfg_seqs + min(cfg_seqs, 4))
        n_loc_req = (
            max(1, int(local_tail_cap))
            if local_tail_cap > 0
            else max(2, eff_tail_slots)
        )
        tail_tok_cap = int(tail_sub_blk) * max(1, int(tail_ring_pages))
        if hasattr(layer, "_tq_cached"):
            if num_blocks > 0 and self.sinks is None:
                self._ensure_sink_map(layer, num_blocks, dev)
            if use_anchor_page_16 and num_blocks > 0:
                cur_adc = getattr(layer, "_mkv_anchor_dc_slab", None)
                if cur_adc is None or (
                    cur_adc.shape[0] < num_blocks and not _is_graph_capturing(dev)
                ):
                    layer._mkv_anchor_dc_slab = torch.zeros(
                        (num_blocks, self.num_kv_heads, 2, self.head_size),
                        device=dev,
                        dtype=torch.float16,
                    )
            if use_local_tail and not use_anchor_page_16:
                cur_loc = getattr(layer, "_mkv_local_tail_kv", None)
                need_cols = tail_tok_cap * 2 * self.num_kv_heads * self.head_size
                if cur_loc is None or (
                    (cur_loc.shape[0] < n_loc_req + 1 or cur_loc.shape[1] < need_cols)
                    and not _is_graph_capturing(dev)
                ):
                    loc_dt = getattr(layer, "_mkv_active_dtype", None)
                    if loc_dt not in (torch.float16, torch.bfloat16):
                        loc_dt = (
                            active_dtype
                            if active_dtype in (torch.float16, torch.bfloat16)
                            else torch.bfloat16
                        )
                    layer._mkv_local_tail_kv = torch.zeros(
                        (n_loc_req + 1, need_cols),
                        device=dev,
                        dtype=loc_dt,
                    )
            if num_blocks > 0 and not _is_graph_capturing(dev):
                ctrl = getattr(layer, "_mkv_nested_controller", None)
                if ctrl is None and is_auto_demote_enabled():
                    cfg_d = get_auto_demote_config()
                    layer._mkv_nested_controller = ManifoldNestedDemotionController(
                        max_pages=max(num_blocks, 64),
                        device=dev,
                        high_water_mark=float(cfg_d["high_water_mark"]),
                        critical_water_mark=float(cfg_d["critical_water_mark"]),
                        protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                        protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                        max_demote_tier=int(cfg_d["max_demote_tier"]),
                    )
                elif ctrl is not None:
                    ctrl.ensure_capacity(num_blocks)
            if not _is_graph_capturing(dev):
                carrier_c = getattr(layer, "_mkv_dual_band_carrier", None)
                if carrier_c is not None:
                    prewarm_dual_band_carrier(carrier_c, dev, self.num_heads)
            if not hasattr(layer, "_mkv_nested_staging"):
                layer._mkv_nested_staging = {}
            return
        self.preset = get_manifold_preset(
            self.kv_cache_dtype,
            is_hybrid=bool(getattr(layer, "_mkv_is_hybrid", False)),
        )
        D = self.head_size
        R = build_rht2_matrix(D, dev) if is_rht2_enabled() else build_rht_matrix(D, dev)
        layer._tq_PiT = R
        layer._tq_Pi = R
        layer._tq_centroids = get_lloyd_max_codebook(self.preset.k_bits, dev)[0]

        qk_norm = getattr(layer, "_mkv_qk_norm", None)
        if qk_norm is not None:
            is_neox = bool(getattr(layer, "_mkv_qk_norm_neox", True))
            if len(qk_norm) >= 4:
                kw, qw, rotary_dim, is_neox = qk_norm[:4]
            else:
                kw, qw, rotary_dim = qk_norm
            d_q, d_k_inv = compute_postrope_cs_precond(
                kw.to(dev), qw.to(dev), rotary_dim, is_neox_style=bool(is_neox)
            )
            layer._mkv_R_k = (d_k_inv.unsqueeze(1) * R).contiguous()
            layer._mkv_R_q = (d_q.unsqueeze(1) * R).contiguous()
        else:
            layer._mkv_R_k = R
            layer._mkv_R_q = R
        eff_dtype = active_dtype
        if eff_dtype not in (torch.bfloat16, torch.float16):
            cfg_dt = getattr(getattr(cfg, "model_config", None), "dtype", None)
            if cfg_dt in (torch.bfloat16, torch.float16):
                eff_dtype = cfg_dt
            elif dev.type == "cuda" and not torch.cuda.is_bf16_supported():
                eff_dtype = torch.float16
            else:
                eff_dtype = torch.bfloat16
        layer._mkv_active_dtype = eff_dtype
        prewarm_manifold_device_caches(
            dev,
            self.preset,
            R,
            layer._mkv_R_k,
            layer._mkv_R_q,
            active_dtype=eff_dtype,
        )
        if eff_dtype == torch.bfloat16:
            # Reuse the prewarmed _R_CAST_CACHE / _R_T_CAST_CACHE tensors (zero duplication).
            layer._mkv_R_k_bf16 = _cast_r(layer._mkv_R_k, dev, torch.bfloat16)
            layer._mkv_R_q_bf16 = _cast_r(layer._mkv_R_q, dev, torch.bfloat16)
            layer._mkv_R_v_bf16 = _cast_r(R, dev, torch.bfloat16)
            layer._mkv_R_vT_bf16 = _cast_r_t(R, dev, torch.bfloat16)
        else:
            layer._mkv_R_k_bf16 = None
            layer._mkv_R_q_bf16 = None
            layer._mkv_R_v_bf16 = None
            layer._mkv_R_vT_bf16 = None
        layer._mkv_prefill_rot = None
        layer._mkv_blk_to_sink_map = {}
        if getattr(layer, "_mkv_nested_controller", None) is None and is_auto_demote_enabled():
            cfg_d = get_auto_demote_config()
            layer._mkv_nested_controller = ManifoldNestedDemotionController(
                max_pages=max(num_blocks, 64),
                device=dev,
                high_water_mark=float(cfg_d["high_water_mark"]),
                critical_water_mark=float(cfg_d["critical_water_mark"]),
                protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                max_demote_tier=int(cfg_d["max_demote_tier"]),
            )
        else:
            layer._mkv_nested_controller = getattr(layer, "_mkv_nested_controller", None)
        if not hasattr(layer, "_mkv_nested_staging"):
            layer._mkv_nested_staging = {}
        if not hasattr(layer, "_mkv_dual_band_carrier"):
            layer._mkv_dual_band_carrier = None
        elif layer._mkv_dual_band_carrier is not None and not _is_graph_capturing(dev):
            prewarm_dual_band_carrier(layer._mkv_dual_band_carrier, dev, self.num_heads)
        if not hasattr(layer, "_mkv_rope_params"):
            layer._mkv_rope_params = (D, 10000.0, True)
        if use_anchor_page_16 and num_blocks > 0:
            layer._mkv_anchor_dc_slab = torch.zeros(
                (num_blocks, self.num_kv_heads, 2, D),
                device=dev,
                dtype=torch.float16,
            )
        else:
            layer._mkv_anchor_dc_slab = None

        if use_local_tail and not use_anchor_page_16:
            layer._mkv_local_tail_kv = torch.zeros(
                (n_loc_req + 1, tail_tok_cap * 2 * self.num_kv_heads * D),
                device=dev,
                dtype=eff_dtype,
            )
        else:
            layer._mkv_local_tail_kv = None

        if self.sinks is None:
            sink_override = os.environ.get("VLLM_MANIFOLD_SINK_SLOTS", "").strip()
            if sink_override.isdigit() and int(sink_override) > 0:
                n_sink_slots = int(sink_override)
            else:
                prefix_cache_on = bool(
                    getattr(
                        getattr(cfg, "cache_config", None),
                        "enable_prefix_caching",
                        False,
                    )
                )
                sink_mult = 2 if prefix_cache_on else 1
                n_sink_slots = max(8, min(2048, eff_tail_slots * sink_mult))
            layer._mkv_sink_slots = n_sink_slots
            layer._mkv_sink_k = torch.zeros(
                (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                device=dev,
                dtype=eff_dtype,
            )
            layer._mkv_sink_v = torch.zeros(
                (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                device=dev,
                dtype=eff_dtype,
            )
            layer._mkv_blk_to_sink = None
            layer._mkv_sink_owner = [-1] * n_sink_slots
            layer._mkv_sink_cursor = 0
            if num_blocks > 0:
                self._ensure_sink_map(layer, num_blocks, dev)
        else:
            layer._mkv_sink_slots = 0
            layer._mkv_sink_k = None
            layer._mkv_sink_v = None
            layer._mkv_blk_to_sink = None
        layer._tq_cached = True

    def attach_nested_demotion_controller(self, layer: Any, controller: Any) -> None:
        """Attach a `ManifoldNestedDemotionController` to `layer` for O(1) K4V4->K4V2->K2V2 demotion."""
        layer._mkv_nested_controller = controller

    def attach_dual_band_carrier(self, layer: Any, carrier: Any) -> None:
        """Attach a precomputed `DualBandCarrier` (`c_fast`) to `layer`."""
        layer._mkv_dual_band_carrier = carrier

    def attach_nope_high_gain_policy(
        self,
        layer: Any,
        *,
        rope_theta: float | None = None,
        qk_scale_factor: float = 1.0,
        gqa_ratio: float | None = None,
    ) -> Any:
        """Attach a ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing policy to `layer`."""
        from vllm.v1.attention.ops.triton_manifold import detect_nope_high_gain_sensitivity

        gqa = float(self.num_kv_groups) if gqa_ratio is None else float(gqa_ratio)
        policy = detect_nope_high_gain_sensitivity(
            rope_theta=rope_theta,
            qk_scale_factor=qk_scale_factor,
            gqa_ratio=gqa,
            head_dim=self.head_size,
        )
        layer._mkv_nope_high_gain_policy = policy
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is not None and policy.max_demote_tier < ctrl.max_demote_tier:
            ctrl.max_demote_tier = policy.max_demote_tier
        return policy

    def _dual_band_explicitly_disabled(self) -> bool:
        raw = os.environ.get("VLLM_MANIFOLD_DUAL_BAND_DC", "").strip().lower()
        return raw in ("0", "false", "no")

    def _resolve_dual_band_carrier(
        self,
        layer: Any,
        *,
        key: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        sub_blk: int = 64,
    ) -> Any:
        """Return active `DualBandCarrier` for `layer`, lazily extracting Case-A (from
        `k_proj.bias`) or Case-B (from Block 0) when `VLLM_MANIFOLD_DUAL_BAND_DC=1`.
        Skips fast-band RoPE phase ALU on NoPE layers (`rope_theta == 0`)."""
        if layer is None or self._dual_band_explicitly_disabled():
            return None
        nope_pol = getattr(layer, "_mkv_nope_high_gain_policy", None)
        if nope_pol is not None and getattr(nope_pol, "skip_fast_band_phase_alu", False):
            return None
        rot_params = getattr(layer, "_mkv_rope_params", None)
        if rot_params is not None and len(rot_params) >= 2 and float(rot_params[1]) == 0.0:
            return None
        carrier = getattr(layer, "_mkv_dual_band_carrier", None)
        if carrier is None and is_dual_band_dc_enabled():
            rot_dim, rope_base, is_neox = getattr(
                layer, "_mkv_rope_params", (self.head_size, 10000.0, True)
            )
            # Case A: extract from k_proj.bias if attached to layer
            k_bias = getattr(layer, "_mkv_k_proj_bias", None)
            if k_bias is None:
                kp = getattr(layer, "k_proj", None)
                if kp is not None:
                    k_bias = getattr(kp, "bias", None)
            if k_bias is not None and k_bias.numel() % self.head_size == 0:
                from vllm.v1.attention.ops.triton_manifold import estimate_fast_carrier_from_bias

                carrier = estimate_fast_carrier_from_bias(
                    k_bias.detach().reshape(k_bias.numel() // self.head_size, self.head_size),
                    rotary_dim=rot_dim,
                    block_size=sub_blk,
                    base=rope_base,
                    is_neox_style=is_neox,
                )
                layer._mkv_dual_band_carrier = carrier
                layer._mkv_dual_band_source = "bias"
            elif (
                key is not None
                and positions is not None
                and key.shape[0] >= max(NUM_EXACT_SINKS + 4, 16)
                and not _is_graph_capturing(key.device)
            ):
                # Case B: lazy extraction strictly from Block 0 (APC-invariant root block)
                p0_min = int(positions.min().item())
                blk0_mask = (positions >= p0_min) & (positions < p0_min + max(sub_blk, 16))
                n_blk0 = int(blk0_mask.sum().item())
                if n_blk0 >= max(NUM_EXACT_SINKS + 4, 16):
                    from vllm.v1.attention.ops.triton_manifold import estimate_fast_carrier_from_block0

                    k_b0 = key[blk0_mask][: max(sub_blk, 16)]
                    p_b0 = positions[blk0_mask][: max(sub_blk, 16)]
                    carrier = estimate_fast_carrier_from_block0(
                        k_b0,
                        positions0=p_b0,
                        rotary_dim=rot_dim,
                        block_size=sub_blk,
                        base=rope_base,
                        is_neox_style=is_neox,
                    )
                    layer._mkv_dual_band_carrier = carrier
                    layer._mkv_dual_band_source = "block0"
        if carrier is not None and _is_dual_band_active(carrier):
            return carrier
        return None

    @staticmethod
    def _exact_seq_lens_list(meta: ManifoldMetadata) -> list[int]:
        """Exact per-request seq_lens cached once per step on `meta` (avoids stale
        `seq_lens_cpu_upper_bound` under speculative decoding AND avoids 28x GPU syncs)."""
        cached = getattr(meta, "_mkv_exact_sl_list", None)
        if cached is not None:
            return cached
        if not getattr(meta, "has_spec_decode", False) and meta.seq_lens_cpu is not None:
            sl_l = meta.seq_lens_cpu.tolist()
        else:
            sl_l = meta.seq_lens.tolist()
        with contextlib.suppress(Exception):
            meta._mkv_exact_sl_list = sl_l  # type: ignore[attr-defined]
        return sl_l

    def _derive_batch_positions(
        self,
        meta: ManifoldMetadata | None,
        n_total: int,
        start_tok: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if meta is None or n_total <= start_tok:
            return None
        need_len = n_total - start_tok
        pos_off = int(getattr(meta, "pos_offset", 0))
        if getattr(meta, "positions", None) is not None and meta.positions is not None:
            p = meta.positions[start_tok:n_total].to(device=device, dtype=torch.int64) + pos_off
            if p.shape[0] < need_len:
                pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                p = torch.cat([p, pad], dim=0)
            return p
        if not meta.is_prefill:
            p = (meta.seq_lens[:need_len].to(device=device, dtype=torch.int64) - 1 + pos_off).clamp_min(0)
            if p.shape[0] < need_len:
                pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                p = torch.cat([p, pad], dim=0)
            return p
        u_qlen = int(getattr(meta, "uniform_query_len", 0))
        if (2 <= u_qlen <= 16 and need_len >= u_qlen and (need_len % u_qlen) == 0) or _is_graph_capturing(device):
            eff_q = max(1, u_qlen) if u_qlen > 0 else 1
            B_u = min(int(meta.seq_lens.shape[0]), need_len // eff_q)
            if B_u > 0:
                sl_g = meta.seq_lens[:B_u].to(device=device, dtype=torch.int64)
                q_offs = torch.arange(eff_q, device=device, dtype=torch.int64)
                p = (sl_g[:, None] - eff_q + q_offs[None, :] + pos_off).clamp_min(0).reshape(B_u * eff_q)
                if p.shape[0] < need_len:
                    pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                    p = torch.cat([p, pad], dim=0)
                return p
            return torch.full((need_len,), pos_off, device=device, dtype=torch.int64)
        qsl = (
            meta.query_start_loc_cpu.tolist()
            if meta.query_start_loc_cpu is not None
            else meta.query_start_loc.tolist()
        )
        sl = self._exact_seq_lens_list(meta)
        num_reqs = min(len(qsl) - 1, len(sl))
        pos_parts: list[torch.Tensor] = []
        for r in range(num_reqs):
            s, e = int(qsl[r]), int(qsl[r + 1])
            q_len = e - s
            if q_len <= 0:
                continue
            cached = max(0, int(sl[r]) - q_len)
            pos_parts.append(
                torch.arange(
                    cached + pos_off, cached + q_len + pos_off, device=device, dtype=torch.int64
                )
            )
        if not pos_parts:
            return None
        all_pos = torch.cat(pos_parts, dim=0)
        if all_pos.shape[0] >= n_total:
            return all_pos[start_tok:n_total]
        p = all_pos[start_tok:]
        if p.shape[0] < need_len:
            pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
            p = torch.cat([p, pad], dim=0)
        return p

    def store_nested_pages(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        block_table_row: torch.Tensor,
        start_pos: int,
        page_size: int,
        *,
        pos_offset: int = 0,
        num_blocks: int = 0,
    ) -> list[int]:
        """Encode full pages into 2-plane `Manifold-Nested` storage managed by the layer's
        `ManifoldNestedDemotionController`, enabling live mixed-tier `K4V4->K4V2->K2V2` decode."""
        self._ensure_on_device(layer, key.device, num_blocks=max(num_blocks, int(block_table_row.max().item()) + 1))
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None:
            cfg_d = get_auto_demote_config()
            ctrl = ManifoldNestedDemotionController(
                max_pages=max(num_blocks, int(block_table_row.max().item()) + 1, 64),
                device=key.device,
                high_water_mark=float(cfg_d["high_water_mark"]),
                critical_water_mark=float(cfg_d["critical_water_mark"]),
                protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                max_demote_tier=int(cfg_d["max_demote_tier"]),
            )
            layer._mkv_nested_controller = ctrl
        carrier = self._resolve_dual_band_carrier(
            layer,
            key=key,
            positions=torch.arange(
                start_pos + pos_offset,
                start_pos + pos_offset + key.shape[0],
                device=key.device,
                dtype=torch.int64,
            ),
            sub_blk=page_size,
        )
        absorbed_rv = is_absorbed_rv_enabled(layer)
        R = layer._tq_PiT
        R_k = getattr(layer, "_mkv_R_k", R)
        stored_pids: list[int] = []
        N = key.shape[0]
        base_blk_id = max(num_blocks, ctrl.max_pages)
        staging = getattr(layer, "_mkv_nested_staging", None)
        cur = 0
        while cur < N:
            take = min(page_size, N - cur)
            logical_p = (start_pos + cur) // page_size
            pid = int(block_table_row[logical_p].item())
            ctrl.ensure_capacity(pid + 1)
            sink_mask = (
                (torch.arange(take, device=key.device) < NUM_EXACT_SINKS)
                if (start_pos + cur == 0)
                else None
            )
            enc = manifold_nested_encode_page(
                key[cur : cur + take],
                value[cur : cur + take],
                R,
                R_k_mat=R_k,
                sink_mask=sink_mask,
                dual_band_carrier=carrier,
                start_pos=start_pos + cur + pos_offset,
                absorbed_rv=absorbed_rv,
                as_block=True,
            )
            ctrl.register_page(
                pid,
                enc,
                k1_blk_id=base_blk_id + pid,
                v1_blk_id=2 * base_blk_id + pid,
                tier=TIER_K4V4,
            )
            if isinstance(staging, dict):
                staging.pop(pid, None)
            stored_pids.append(pid)
            cur += take
        return stored_pids

    def _register_nested_page_from_kv(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        pid: int,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        *,
        num_blocks: int,
        already_rotated: bool = False,
        carrier: Any = None,
        start_pos: int = 0,
        positions: torch.Tensor | None = None,
        absorbed_rv: bool = False,
        sink_mask: torch.Tensor | None = None,
    ) -> None:
        """Encode one sealed physical block into a 2-plane `NestedBlockEncoding` in `ctrl._pages`."""
        ctrl.ensure_capacity(pid + 1)
        if already_rotated:
            enc = manifold_nested_encode_rotated_block(
                k_blk, v_blk, sink_mask=sink_mask
            )
        else:
            R = layer._tq_PiT
            R_k = getattr(layer, "_mkv_R_k", R)
            enc = manifold_nested_encode_page(
                k_blk,
                v_blk,
                R,
                R_k_mat=R_k,
                sink_mask=sink_mask,
                dual_band_carrier=carrier,
                start_pos=start_pos,
                positions=positions,
                absorbed_rv=absorbed_rv,
                as_block=True,
            )
        base_blk_id = max(num_blocks, ctrl.max_pages)
        ctrl.register_page(
            pid,
            enc,
            k1_blk_id=base_blk_id + pid,
            v1_blk_id=2 * base_blk_id + pid,
            tier=TIER_K4V4,
        )
        staging = getattr(layer, "_mkv_nested_staging", None)
        if isinstance(staging, dict):
            staging.pop(pid, None)

    def _stage_nested_rotated_tokens(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        pid: int,
        offs: torch.Tensor,
        k_rot: torch.Tensor,
        v_rot: torch.Tensor,
        *,
        block_size: int,
        num_blocks: int,
        sink_flags: torch.Tensor | None = None,
        off_list: list[int] | None = None,
    ) -> bool:
        """Stage partial rotated tokens for unsealed block `pid`; seals into `ctrl._pages`
        and releases the staging buffer as soon as all `block_size` slots are populated.
        Uses a pure-Python `filled_mask` bitmask so normal decode steps have ZERO GPU syncs."""
        staging: dict[int, dict[str, Any]] = getattr(layer, "_mkv_nested_staging", None)
        if staging is None:
            staging = {}
            layer._mkv_nested_staging = staging
        ol = off_list if off_list is not None else offs.tolist()
        has_zero = 0 in ol
        st = staging.get(pid)
        if st is None and not has_zero and pid in ctrl._pages:
            # Partial speculative-verify overwrite of an already-sealed page (e.g. rejected draft at
            # offset 15 re-verified on the next step): patch rotated tokens and re-seal cleanly!
            from vllm.v1.attention.ops.triton_manifold import manifold_nested_dequant_page

            old_pg = ctrl.get_page(pid)
            k_old, v_old = manifold_nested_dequant_page(
                old_pg,
                ctrl.get_tier(pid),
                layer._tq_PiT,
                rotated_space=True,
                out_dtype=torch.float32,
            )
            if k_old.shape[0] == block_size:
                k_old = k_old.clone()
                v_old = v_old.clone()
                if offs is None and len(ol) == 1:
                    k_old[int(ol[0])] = k_rot[0].to(torch.float32)
                    v_old[int(ol[0])] = v_rot[0].to(torch.float32)
                else:
                    k_old[offs] = k_rot.to(torch.float32)
                    v_old[offs] = v_rot.to(torch.float32)
                self._register_nested_page_from_kv(
                    layer,
                    ctrl,
                    pid,
                    k_old,
                    v_old,
                    num_blocks=num_blocks,
                    already_rotated=True,
                    sink_mask=None,
                )
                return True
        if (
            st is None
            or st["block_size"] != block_size
            or (has_zero and (st["filled_mask"] & 1) == 0 and pid in ctrl._pages)
            or (has_zero and (st["filled_mask"] & 1) != 0)
        ):
            if has_zero and pid in ctrl._pages:
                ctrl.evict_page(pid)
            st = {
                "block_size": block_size,
                "k_rot": torch.zeros(
                    (block_size, self.num_kv_heads, self.head_size),
                    device=k_rot.device,
                    dtype=torch.bfloat16,
                ),
                "v_rot": torch.zeros(
                    (block_size, self.num_kv_heads, self.head_size),
                    device=v_rot.device,
                    dtype=torch.bfloat16,
                ),
                "filled_mask": 0,
                "has_sink": False,
                "sink_mask": torch.zeros((block_size,), device=k_rot.device, dtype=torch.bool),
            }
            staging[pid] = st
        if len(ol) == 1 and offs is None:
            o0 = int(ol[0])
            st["k_rot"][o0] = k_rot[0].to(torch.bfloat16)
            st["v_rot"][o0] = v_rot[0].to(torch.bfloat16)
            if sink_flags is not None:
                st["sink_mask"][o0] = bool(sink_flags)
                st["has_sink"] = True
        else:
            st["k_rot"][offs] = k_rot.to(torch.bfloat16)
            st["v_rot"][offs] = v_rot.to(torch.bfloat16)
            if sink_flags is not None:
                st["sink_mask"][offs] = sink_flags.to(device=k_rot.device, dtype=torch.bool)
                st["has_sink"] = True
        fm = st["filled_mask"]
        for o_i in ol:
            if 0 <= o_i < block_size:
                fm |= 1 << o_i
        st["filled_mask"] = fm
        full_mask = (1 << block_size) - 1
        if fm == full_mask:
            st_done = staging.pop(pid)
            sm_done = st_done["sink_mask"] if st_done["has_sink"] else None
            self._register_nested_page_from_kv(
                layer,
                ctrl,
                pid,
                st_done["k_rot"],
                st_done["v_rot"],
                num_blocks=num_blocks,
                already_rotated=True,
                sink_mask=sm_done,
            )
            return True
        return False

    def _update_nested_pages_from_slots(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_slice: torch.Tensor,
        *,
        block_size: int,
        num_blocks: int,
        subblock_plan: tuple[
            torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
        ]
        | None = None,
        positions: torch.Tensor | None = None,
        pos_offset: int = 0,
        carrier: Any = None,
        absorbed_rv: bool = False,
        rot_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Physically encode and register 2-plane `NestedBlockEncoding` pages into `ctrl._pages`
        whenever full `block_size` blocks seal inside `do_kv_cache_update()`."""
        if k.shape[0] == 0 or block_size <= 0:
            return
        dev = k.device
        have_rot = (
            rot_pair is not None
            and rot_pair[0] is not None
            and rot_pair[1] is not None
            and rot_pair[0].shape[0] == k.shape[0]
        )
        if (
            subblock_plan is not None
            and dc_subblock_size(block_size) == block_size
            and subblock_plan[0] is not None
        ):
            tok_starts, blk_ids, rem_idx, _ = subblock_plan
        elif (
            block_size >= 2
            and (block_size & (block_size - 1)) == 0
            and k.shape[0] >= block_size
        ):
            tok_starts, blk_ids, rem_idx, _ = find_contiguous_full_subblocks(
                sm_slice, block_size
            )
        else:
            tok_starts, blk_ids, rem_idx = None, None, None

        if tok_starts is not None and blk_ids is not None:
            for ts, pid in zip(tok_starts.tolist(), blk_ids.tolist()):
                if pid < 0:
                    continue
                pos_blk = (
                    positions[ts : ts + block_size]
                    if (positions is not None and ts + block_size <= positions.shape[0])
                    else None
                )
                sink_mask = None
                start_pos_abs = pos_offset
                if pos_blk is not None:
                    start_pos_abs = int(pos_blk[0].item())
                    rel_pos = pos_blk - pos_offset
                    if bool(((rel_pos >= 0) & (rel_pos < NUM_EXACT_SINKS)).any().item()):
                        sink_mask = (rel_pos >= 0) & (rel_pos < NUM_EXACT_SINKS)
                if have_rot:
                    assert rot_pair is not None
                    self._register_nested_page_from_kv(
                        layer,
                        ctrl,
                        int(pid),
                        rot_pair[0][ts : ts + block_size],
                        rot_pair[1][ts : ts + block_size],
                        num_blocks=num_blocks,
                        already_rotated=True,
                        sink_mask=sink_mask,
                    )
                else:
                    self._register_nested_page_from_kv(
                        layer,
                        ctrl,
                        int(pid),
                        k[ts : ts + block_size],
                        v[ts : ts + block_size],
                        num_blocks=num_blocks,
                        already_rotated=False,
                        carrier=carrier,
                        start_pos=start_pos_abs,
                        positions=pos_blk,
                        absorbed_rv=absorbed_rv,
                        sink_mask=sink_mask,
                    )
        else:
            rem_idx = (sm_slice >= 0).nonzero(as_tuple=False).squeeze(-1)

        if rem_idx is not None and rem_idx.numel() > 0:
            sm_rem = sm_slice[rem_idx].to(torch.int64)
            pos_rem = (
                positions[rem_idx]
                if (positions is not None and int(rem_idx.max().item()) < positions.shape[0])
                else None
            )
            if have_rot:
                assert rot_pair is not None
                k_rem_rot = rot_pair[0][rem_idx]
                v_rem_rot = rot_pair[1][rem_idx]
            else:
                k_rem = k[rem_idx]
                v_rem = v[rem_idx]
                k_rem_eff = k_rem
                if _is_dual_band_active(carrier) and pos_rem is not None:
                    k_rem_eff = _strip_dual_band_keys(k_rem, pos_rem, carrier)
                R = layer._tq_PiT
                R_k = getattr(layer, "_mkv_R_k", R)
                k_rem_rot = torch.matmul(k_rem_eff.float(), R_k.to(device=dev, dtype=torch.float32))
                v_rem_rot = (
                    v_rem.float()
                    if absorbed_rv
                    else torch.matmul(v_rem.float(), R.to(device=dev, dtype=torch.float32))
                )
            pids_rem = (sm_rem // block_size).tolist()
            offs_rem = (sm_rem % block_size).tolist()
            by_pid: dict[int, tuple[list[int], list[int]]] = {}
            for idx_local, (pid_i, off_i) in enumerate(zip(pids_rem, offs_rem)):
                if pid_i < 0:
                    continue
                entry = by_pid.get(pid_i)
                if entry is None:
                    entry = ([], [])
                    by_pid[pid_i] = entry
                entry[0].append(idx_local)
                entry[1].append(off_i)
            for pid_i, (loc_idxs, off_list) in by_pid.items():
                loc_t = torch.tensor(loc_idxs, device=dev, dtype=torch.int64)
                off_t = torch.tensor(off_list, device=dev, dtype=torch.int64)
                sink_flags = None
                if pos_rem is not None:
                    rel_p = pos_rem[loc_t] - pos_offset
                    sink_flags = (rel_p >= 0) & (rel_p < NUM_EXACT_SINKS)
                self._stage_nested_rotated_tokens(
                    layer,
                    ctrl,
                    pid_i,
                    off_t,
                    k_rem_rot[loc_t],
                    v_rem_rot[loc_t],
                    block_size=block_size,
                    num_blocks=num_blocks,
                    sink_flags=sink_flags,
                    off_list=off_list,
                )

    def _read_tail_rot_for_req(
        self,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        req_idx: int,
        start_t: int,
        end_t: int,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Read rotated BF16 tail tokens `[start_t..end_t)` from local/BlockPool tail ring."""
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        n_tok = end_t - start_t
        if (
            tail_blk_table is None
            or n_tok <= 0
            or req_idx >= tail_blk_table.shape[0]
            or kv_cache.shape[1] < tail_sub_blk
        ):
            return None
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (use_local and layer is not None)
            else None
        )
        if use_local:
            if tail_kv_buf is None:
                return None
            row_use = tail_blk_table[req_idx, 0:1]
            if int(row_use[0].item()) <= 0:
                return None
            toks_per_blk = tail_sub_blk * tail_ring_pages
        else:
            row_use = tail_blk_table[req_idx]
            if int(row_use[0].item()) <= 0:
                return None
            _, toks_per_blk = compute_bp_tail_layout(
                kv_cache.shape[1],
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if toks_per_blk <= 0:
            return None
        tail_dt = tail_kv_buf.dtype if tail_kv_buf is not None else torch.bfloat16
        k_t = torch.empty(
            (n_tok, self.num_kv_heads, self.head_size),
            device=kv_cache.device,
            dtype=tail_dt,
        )
        v_t = torch.empty_like(k_t)
        ok = bp_tail_read_slice(
            kv_cache,
            row_use,
            start_t,
            end_t,
            k_t,
            v_t,
            toks_per_blk,
            tail_kv_buf=tail_kv_buf,
        )
        if not ok:
            return None
        return k_t, v_t

    @staticmethod
    def _should_eager_stage_nested(
        ctrl: ManifoldNestedDemotionController | None,
        num_blocks: int,
        meta: ManifoldMetadata | None,
        device: torch.device,
    ) -> bool:
        """True iff eager per-token Python nested staging should run in `do_kv_cache_update()`.

        Zero-overhead fast path: NEVER runs inside CUDA graph capture, and skips Python
        `NestedBlockEncoding` staging on large KV pools (`num_blocks >= 64`) while occupancy
        stays well below `high_water_mark` with 0 demoted pages. Keeps full physical 2-plane
        staging active on high-pressure batches, `meta=None`, and tight KV pools.
        """
        if ctrl is None or _is_graph_capturing(device):
            return False
        if meta is None:
            return True
        if ctrl.num_demoted_pages > 0 or num_blocks < 64:
            return True
        usage = getattr(meta, "kv_usage_ratio", None)
        if usage is not None:
            return float(usage) >= ctrl.high_water_mark * 0.8
        return ctrl.num_active_pages >= int(num_blocks * ctrl.high_water_mark * 0.8)

    def _maybe_auto_demote(
        self,
        layer: Any,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
    ) -> list[int]:
        """Run automatic KV-pressure `ManifoldNestedDemotionController` live in `forward()`.
        Caches `(sl_list, bt_list, max_blk)` once per step on `attn_metadata` across all layers."""
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None or _is_graph_capturing(kv_cache.device):
            return []
        num_blocks = int(kv_cache.shape[0])
        block_size = int(kv_cache.shape[1])
        usage_ratio = getattr(attn_metadata, "kv_usage_ratio", None)
        # Fast-path bypass on low-pressure eager decode/verify steps: avoid GPU->CPU
        # `.tolist()` sync on block_table when occupancy is well below high_water_mark.
        if (
            usage_ratio is None
            and num_blocks >= 64
            and ctrl.num_demoted_pages == 0
            and (
                not attn_metadata.is_prefill
                or 2 <= int(getattr(attn_metadata, "uniform_query_len", 0)) <= 16
            )
        ):
            sl_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
            if sl_cpu is not None and block_size > 0:
                est_pages = int(((sl_cpu + block_size - 1) // block_size).sum().item())
                if est_pages < int(num_blocks * ctrl.high_water_mark * 0.8):
                    return []
            elif ctrl.num_active_pages < int(num_blocks * ctrl.high_water_mark * 0.8):
                return []
        cached_tb = getattr(attn_metadata, "_mkv_cached_track_batch", None)
        if cached_tb is None:
            sl_l = (
                self._exact_seq_lens_list(attn_metadata)
                if isinstance(attn_metadata, ManifoldMetadata)
                else attn_metadata.seq_lens.tolist()
            )
            B = min(int(attn_metadata.block_table.shape[0]), len(sl_l))
            bt_l = attn_metadata.block_table[:B].tolist() if B > 0 else []
            max_blk = 0
            for r in range(B):
                sl_r = int(sl_l[r])
                if sl_r <= 0:
                    continue
                n_p = min(len(bt_l[r]), (sl_r + block_size - 1) // block_size)
                for p in bt_l[r][:n_p]:
                    if p > max_blk:
                        max_blk = p
            cached_tb = (sl_l, bt_l, max_blk)
            with contextlib.suppress(Exception):
                attn_metadata._mkv_cached_track_batch = cached_tb  # type: ignore[attr-defined]
        sl_l, bt_l, max_blk = cached_tb
        ctrl.track_batch(
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            block_size=block_size,
            num_blocks=num_blocks,
            is_prefill=bool(attn_metadata.is_prefill),
            sl_list=sl_l,
            bt_list=bt_l,
            max_blk=max_blk,
        )
        return ctrl.check_and_demote(
            total_blocks=num_blocks,
            usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
        )

    def demote_kv_pages(
        self,
        layer: Any,
        page_indices: list[int],
        target_tier: int = TIER_K4V2,
    ) -> list[int]:
        """In-place O(1) Manifold-Nested demotion hook returning freed Plane-1 block IDs."""
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None:
            return []
        return ctrl.demote_pages(page_indices, target_tier)

    def _ensure_sink_map(
        self, layer: Any, num_blocks: int, device: torch.device
    ) -> None:
        if self.sinks is not None or layer is None:
            return
        if not hasattr(layer, "_mkv_blk_to_sink_map"):
            layer._mkv_blk_to_sink_map = {}
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        cap_override = os.environ.get("VLLM_MANIFOLD_SINK_MAP_CAP", "").strip()
        env_cap = int(cap_override) if (cap_override.isdigit() and int(cap_override) > 0) else 0
        need_cap = max(int(num_blocks), env_cap, 16)
        if b2s is None or b2s.shape[0] < need_cap:
            if b2s is not None and _is_graph_capturing(device):
                logger.warning(
                    "ManifoldKV cannot resize _mkv_blk_to_sink from %d to %d during CUDA graph capture.",
                    b2s.shape[0],
                    need_cap,
                )
                return
            if b2s is not None and b2s.shape[0] > 16:
                logger.warning(
                    "ManifoldKV reallocating _mkv_blk_to_sink from %d to %d; "
                    "captured CUDA graphs may hold stale pointers if capture already ran.",
                    b2s.shape[0],
                    need_cap,
                )
            new_b2s = torch.full((need_cap,), -1, device=device, dtype=torch.int32)
            if b2s is not None:
                new_b2s[: b2s.shape[0]].copy_(b2s)
            layer._mkv_blk_to_sink = new_b2s

    def _evict_sink_block(self, layer: Any, phys_blk0: int) -> None:
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        sink_map: dict[int, int] | None = getattr(layer, "_mkv_blk_to_sink_map", None)
        if b2s is not None and 0 <= phys_blk0 < b2s.shape[0]:
            old_slot = sink_map.pop(phys_blk0, -1) if sink_map is not None else -1
            b2s[phys_blk0] = -1
            owner = getattr(layer, "_mkv_sink_owner", None)
            if isinstance(owner, list) and 0 <= old_slot < len(owner) and owner[old_slot] == phys_blk0:
                owner[old_slot] = -1

    def _alloc_sink_slot(self, layer: Any, phys_blk0: int) -> int:
        b2s = layer._mkv_blk_to_sink
        if b2s is None or phys_blk0 < 0 or phys_blk0 >= b2s.shape[0]:
            return -1
        sink_map: dict[int, int] = layer._mkv_blk_to_sink_map
        s_slot = sink_map.get(phys_blk0, -1)
        if s_slot < 0:
            n_sink_slots = int(getattr(layer, "_mkv_sink_slots", _MAX_SINK_SLOTS))
            s_slot = layer._mkv_sink_cursor
            layer._mkv_sink_cursor = (s_slot + 1) % n_sink_slots
            old_blk = layer._mkv_sink_owner[s_slot]
            if 0 <= old_blk < b2s.shape[0]:
                b2s[old_blk] = -1
                sink_map.pop(old_blk, None)
            layer._mkv_sink_owner[s_slot] = phys_blk0
            sink_map[phys_blk0] = s_slot
            b2s[phys_blk0] = s_slot
        return s_slot

    def _save_exact_sinks_batch(
        self,
        layer: Any,
        items: list[tuple[int, int, int, int]],
        key: torch.Tensor,
        value: torch.Tensor,
        num_blocks: int,
        *,
        dual_band_carrier: Any = None,
        pos_offset: int = 0,
        absorbed_rv: bool = False,
    ) -> None:
        if not items or self.sinks is not None or layer is None:
            return
        self._ensure_sink_map(layer, num_blocks, key.device)
        slots = [self._alloc_sink_slot(layer, blk0) for _, _, _, blk0 in items]
        k_cat = (
            key[items[0][0] : items[0][0] + items[0][2]]
            if len(items) == 1
            else torch.cat([key[s : s + ns] for s, _, ns, _ in items], dim=0)
        )
        v_cat = (
            value[items[0][0] : items[0][0] + items[0][2]]
            if len(items) == 1
            else torch.cat([value[s : s + ns] for s, _, ns, _ in items], dim=0)
        )
        if _is_dual_band_active(dual_band_carrier):
            pos_s = torch.cat(
                [
                    torch.arange(
                        dst_start + int(pos_offset),
                        dst_start + ns + int(pos_offset),
                        device=key.device,
                        dtype=torch.int64,
                    )
                    for _, dst_start, ns, _ in items
                ],
                dim=0,
            )
            k_cat = _strip_dual_band_keys(k_cat, pos_s, dual_band_carrier)
        sink_dt = layer._mkv_sink_k.dtype
        k_rot = torch.nan_to_num(
            torch.matmul(k_cat.float(), layer._mkv_R_k),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).to(sink_dt)
        v_rot = torch.nan_to_num(
            v_cat.float()
            if absorbed_rv
            else torch.matmul(v_cat.float(), layer._tq_PiT),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).to(sink_dt)
        off = 0
        for s_slot, (_, dst_start, ns, _) in zip(slots, items):
            if s_slot >= 0:
                if dst_start == 0 and ns < NUM_EXACT_SINKS:
                    layer._mkv_sink_k[s_slot, ns:].zero_()
                    layer._mkv_sink_v[s_slot, ns:].zero_()
                layer._mkv_sink_k[s_slot, dst_start : dst_start + ns].copy_(
                    k_rot[off : off + ns]
                )
                layer._mkv_sink_v[s_slot, dst_start : dst_start + ns].copy_(
                    v_rot[off : off + ns]
                )
            off += ns

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into paged cache, skipping redundant decode writes
        when the BlockPool-backed 64-token exact BF16 tail ring is active."""
        N = slot_mapping.shape[0]
        if N <= 0:
            return
        device = key.device
        meta: ManifoldMetadata | None = None
        try:
            raw_meta: Any = get_forward_context().attn_metadata
            lname = getattr(layer, "layer_name", None)
            if isinstance(raw_meta, dict):
                cand = (
                    raw_meta.get(lname)
                    if lname is not None
                    else next(iter(raw_meta.values()), None)
                )
            elif isinstance(raw_meta, list) and raw_meta:
                cand = (
                    raw_meta[0].get(lname)
                    if lname is not None
                    else next(iter(raw_meta[0].values()), None)
                )
            else:
                cand = raw_meta
            if isinstance(cand, ManifoldMetadata):
                meta = cand
        except Exception:  # noqa: BLE001
            meta = None

        tail_sub_blk = int(getattr(meta, "tail_sub_blk", _TAIL_SUB_BLK)) if meta is not None else _TAIL_SUB_BLK
        tail_ring_pages = int(getattr(meta, "tail_ring_pages", 1)) if meta is not None else 1
        is_anchor_phys = (
            kv_cache.shape[2] == _ANCHOR_PAGE_SIZE
            and kv_cache.shape[3]
            < slot_size(self.head_size, self.preset, block_size=kv_cache.shape[2])
        )
        use_anchor16 = (
            bool(getattr(meta, "use_anchor_page_16", False)) if meta is not None else False
        ) or is_anchor_phys
        self._ensure_on_device(
            layer,
            device,
            tail_slots=meta.tail_slots if meta is not None else 0,
            num_blocks=kv_cache.shape[0],
            use_local_tail=bool(getattr(meta, "use_local_tail", False)),
            local_tail_cap=int(getattr(meta, "local_tail_cap", 0)),
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            use_anchor_page_16=use_anchor16,
            active_dtype=key.dtype,
        )

        block_size = kv_cache.shape[2]
        anchor_dc_slab_chk = getattr(layer, "_mkv_anchor_dc_slab", None)
        is_anchor_cache_pre = (
            anchor_dc_slab_chk is not None
            and block_size == _ANCHOR_PAGE_SIZE
            and (
                use_anchor16
                or kv_cache.shape[3] < slot_size(self.head_size, self.preset, block_size=block_size)
            )
        )
        d = 0
        if (
            not is_anchor_cache_pre
            and meta is not None
            and block_size >= tail_sub_blk
            and meta.tail_blk_table is not None
        ):
            if not meta.is_prefill:
                return
            d = int(meta.num_decode_tokens)
            if d > 0 and d >= N:
                return

        k = key[d:N].view(N - d, self.num_kv_heads, self.head_size)
        v = value[d:N].view(N - d, self.num_kv_heads, self.head_size)
        sm_slice = slot_mapping[d:N] if d > 0 else slot_mapping
        kv_cache = kv_cache.transpose(1, 2)

        subblock_plan = None
        if meta is not None:
            subblock_plan = getattr(meta, "_mkv_subblock_plan", None)
            if subblock_plan is None:
                sub_blk = dc_subblock_size(block_size)
                n_eff = N - d
                if (
                    sub_blk <= n_eff
                    and (sub_blk & (sub_blk - 1)) == 0
                    and not (
                        sm_slice.is_cuda and torch.cuda.is_current_stream_capturing()
                    )
                ):
                    subblock_plan = find_contiguous_full_subblocks(sm_slice, sub_blk)
                else:
                    subblock_plan = (None, None, None, True)
                meta._mkv_subblock_plan = subblock_plan  # type: ignore[attr-defined]

        u_qlen_upd = int(getattr(meta, "uniform_query_len", 0)) if meta is not None else 0
        in_cg_cap = _is_graph_capturing(device)
        need_rot = (
            meta is not None
            and meta.is_prefill
            and meta.max_query_len < meta.max_seq_len
            and not (2 <= u_qlen_upd <= 16)
            and not in_cg_cap
        )
        need_positions = (
            is_dual_band_dc_enabled()
            or getattr(layer, "_mkv_dual_band_carrier", None) is not None
            or (
                getattr(layer, "_mkv_nested_controller", None) is not None
                and not in_cg_cap
                and self._should_eager_stage_nested(
                    getattr(layer, "_mkv_nested_controller", None),
                    kv_cache.shape[0],
                    meta,
                    device,
                )
            )
        )
        positions = (
            self._derive_batch_positions(meta, N, d, device)
            if need_positions
            else None
        )
        sub_blk_eff = _ANCHOR_PAGE_SIZE if use_anchor16 else dc_subblock_size(block_size)
        carrier = self._resolve_dual_band_carrier(
            layer, key=k, positions=positions, sub_blk=sub_blk_eff
        )
        absorbed_rv = is_absorbed_rv_enabled(layer)
        anchor_dc_slab = getattr(layer, "_mkv_anchor_dc_slab", None)
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        want_nested_stage = self._should_eager_stage_nested(
            ctrl, kv_cache.shape[0], meta, device
        )
        pos_off = int(getattr(meta, "pos_offset", 0)) if meta is not None else 0
        is_anchor_cache = (
            anchor_dc_slab is not None
            and block_size == _ANCHOR_PAGE_SIZE
            and (
                use_anchor16
                or kv_cache.shape[3] < slot_size(self.head_size, self.preset, block_size=block_size)
            )
        )
        if is_anchor_cache and anchor_dc_slab is not None:
            P = _ANCHOR_PAGE_SIZE
            k_rot_parts: list[torch.Tensor] = []
            v_rot_parts: list[torch.Tensor] = []
            if (
                meta is not None
                and meta.is_prefill
                and 2 <= u_qlen_upd <= P
                and k.shape[0] >= u_qlen_upd
                and meta.num_decodes == 0
                and (k.shape[0] == meta.block_table.shape[0] * u_qlen_upd or meta.num_actual_tokens == meta.block_table.shape[0] * u_qlen_upd)
            ):
                # Single-launch pure-GPU fused P=16 Anchor-Page verify store (2 <= q_len <= 16,
                # e.g. UniSpec q_len=5): ZERO host syncs, 100% CUDA-graph capture & replay safe!
                B_v = min(meta.block_table.shape[0], k.shape[0] // u_qlen_upd)
                n_act_v = B_v * u_qlen_upd
                pos_1d: torch.Tensor | None = None
                pos_2d: torch.Tensor | None = None
                if _is_dual_band_active(carrier) or want_nested_stage:
                    sl_g = meta.seq_lens[:B_v].to(torch.int64)
                    q_offs = torch.arange(u_qlen_upd, device=device, dtype=torch.int64)
                    pos_2d = (sl_g[:, None] - u_qlen_upd + q_offs[None, :]).clamp_min(0)
                    pos_1d = pos_2d.reshape(n_act_v) + pos_off
                kr_b, vr_b = manifold_anchor_page_store_batch(
                    k[:n_act_v],
                    v[:n_act_v],
                    kv_cache,
                    sm_slice[:n_act_v],
                    None,
                    layer._tq_PiT,
                    self.preset,
                    anchor_dc_slab,
                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                    dual_band_carrier=carrier,
                    positions=pos_1d,
                    absorbed_rv=absorbed_rv,
                    block_table=meta.block_table[:B_v],
                    seq_lens=meta.seq_lens[:B_v],
                    q_len=u_qlen_upd,
                    macro_period=_ANCHOR_MACRO_PERIOD,
                )
                if want_nested_stage and ctrl is not None:
                    assert pos_2d is not None
                    # Cache slot decomposition once per step on meta across all layers
                    sm_cached = getattr(meta, "_mkv_v_sm_list", None)
                    if sm_cached is None:
                        sm_cached = (sm_slice[:n_act_v].tolist(), pos_2d.reshape(n_act_v).tolist())
                        with contextlib.suppress(Exception):
                            meta._mkv_v_sm_list = sm_cached  # type: ignore[attr-defined]
                    sm_l, rel_pos_l = sm_cached
                    by_p_v: dict[int, tuple[list[int], list[int], list[bool]]] = {}
                    for gi, (s_i, rp_i) in enumerate(zip(sm_l, rel_pos_l)):
                        if s_i < 0:
                            continue
                        pi_v = s_i // P
                        oi_v = s_i % P
                        ent = by_p_v.get(pi_v)
                        if ent is None:
                            ent = ([], [], [])
                            by_p_v[pi_v] = ent
                        ent[0].append(gi)
                        ent[1].append(oi_v)
                        ent[2].append(rp_i < NUM_EXACT_SINKS)
                    for pi_v, (g_idxs, o_list, sf_list) in by_p_v.items():
                        gt = torch.tensor(g_idxs, device=device, dtype=torch.int64)
                        ot = torch.tensor(o_list, device=device, dtype=torch.int64)
                        sf_t = torch.tensor(sf_list, device=device, dtype=torch.bool) if any(sf_list) else None
                        self._stage_nested_rotated_tokens(
                            layer,
                            ctrl,
                            pi_v,
                            ot,
                            kr_b[gt],
                            vr_b[gt],
                            block_size=P,
                            num_blocks=kv_cache.shape[0],
                            sink_flags=sf_t,
                            off_list=o_list,
                        )
            elif meta is not None and meta.is_prefill:
                # Fused batched GPU P=16 Causal Anchor-Page prefill store:
                # Builds & caches the anchor-page plan ONCE per step on `meta` across all layers,
                # then runs 1 batched rotate GEMM + 1 vectorized anchor-mean + 1 fused Triton kernel!
                plan = getattr(meta, "_mkv_p16_prefill_plan", None)
                if plan is None or plan[0] != (d, int(k.shape[0])):
                    qsl = (
                        meta.query_start_loc_cpu.tolist()
                        if meta.query_start_loc_cpu is not None
                        else meta.query_start_loc.tolist()
                    )
                    sl = self._exact_seq_lens_list(meta)
                    start_req = int(meta.num_decodes) if d > 0 else 0
                    end_req = min(len(qsl) - 1, len(sl), int(meta.block_table.shape[0]))
                    max_blk_col = 0
                    req_spans: list[tuple[int, int, int, int]] = []
                    for r in range(start_req, end_req):
                        rs = int(qsl[r]) - d
                        re_ = int(qsl[r + 1]) - d
                        if re_ <= rs or rs < 0 or re_ > k.shape[0]:
                            continue
                        q_len_r = re_ - rs
                        start_pos_r = max(0, int(sl[r]) - q_len_r)
                        end_pos_r = start_pos_r + q_len_r
                        last_col = (end_pos_r - 1) // P
                        if last_col > max_blk_col:
                            max_blk_col = last_col
                        req_spans.append((r, rs, re_, start_pos_r))
                    max_bt_c = int(meta.block_table.shape[1])
                    take_cols = min(max_bt_c, max_blk_col + 1) if max_bt_c > 0 else 0
                    bt_cpu = (
                        meta.block_table[start_req:end_req, :take_cols].cpu().tolist()
                        if (req_spans and take_cols > 0)
                        else []
                    )
                    n_tok_p = int(k.shape[0])
                    phys_ancs_l = [0] * n_tok_p
                    fa_starts_l: list[int] = []
                    fa_phys_l: list[int] = []
                    fa_skip4_l: list[bool] = []
                    num_adc_max = int(anchor_dc_slab.shape[0])
                    for r, rs, re_, start_pos_r in req_spans:
                        bt_r_l = bt_cpu[r - start_req]
                        bt_len = len(bt_r_l)
                        q_len_r = re_ - rs
                        cur_p = 0
                        while cur_p < q_len_r:
                            abs_pos = start_pos_r + cur_p
                            blk_idx = abs_pos // P
                            off_in_p = abs_pos - blk_idx * P
                            take = min(q_len_r - cur_p, P - off_in_p)
                            if blk_idx >= bt_len:
                                break
                            anc_idx = (blk_idx // _ANCHOR_MACRO_PERIOD) * _ANCHOR_MACRO_PERIOD
                            phys_anc = int(bt_r_l[anc_idx]) if anc_idx < bt_len else 0
                            if (
                                (blk_idx % _ANCHOR_MACRO_PERIOD) == 0
                                and off_in_p == 0
                                and take == P
                                and 0 <= phys_anc < num_adc_max
                            ):
                                fa_starts_l.append(rs + cur_p)
                                fa_phys_l.append(phys_anc)
                                fa_skip4_l.append(blk_idx == 0)
                            t0_i = rs + cur_p
                            for j in range(take):
                                phys_ancs_l[t0_i + j] = phys_anc
                            cur_p += take
                    phys_ancs_t = torch.tensor(phys_ancs_l, device=device, dtype=torch.int64)
                    fa_starts_t = (
                        torch.tensor(fa_starts_l, device=device, dtype=torch.int64)
                        if fa_starts_l
                        else None
                    )
                    fa_phys_t = (
                        torch.tensor(fa_phys_l, device=device, dtype=torch.int64)
                        if fa_phys_l
                        else None
                    )
                    fa_skip4_t = (
                        torch.tensor(fa_skip4_l, device=device, dtype=torch.bool)
                        if fa_skip4_l
                        else None
                    )
                    plan = (
                        (d, n_tok_p),
                        req_spans,
                        start_req,
                        bt_cpu,
                        phys_ancs_t,
                        fa_starts_t,
                        fa_phys_t,
                        fa_skip4_t,
                    )
                    with contextlib.suppress(Exception):
                        meta._mkv_p16_prefill_plan = plan  # type: ignore[attr-defined]
                (
                    _,
                    req_spans,
                    start_req,
                    bt_cpu,
                    phys_ancs_t,
                    fa_starts_t,
                    fa_phys_t,
                    fa_skip4_t,
                ) = plan
                kr_all, vr_all = manifold_anchor_page_store_prefill_batch(
                    k,
                    v,
                    kv_cache,
                    sm_slice,
                    phys_ancs_t,
                    fa_starts_t,
                    fa_phys_t,
                    fa_skip4_t,
                    layer._tq_PiT,
                    self.preset,
                    anchor_dc_slab,
                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                    dual_band_carrier=carrier,
                    positions=positions,
                    absorbed_rv=absorbed_rv,
                )
                if want_nested_stage and ctrl is not None:
                    for r, rs, re_, start_pos_r in req_spans:
                        bt_r_l = bt_cpu[r - start_req]
                        q_len_r = re_ - rs
                        end_pos_r = start_pos_r + q_len_r
                        kr_r = kr_all[rs:re_]
                        vr_r = vr_all[rs:re_]
                        lp_start = start_pos_r // P
                        lp_end = (end_pos_r + P - 1) // P
                        for lp in range(lp_start, lp_end):
                            if lp >= len(bt_r_l):
                                break
                            pid = int(bt_r_l[lp])
                            if pid < 0:
                                continue
                            p_lo = max(start_pos_r, lp * P)
                            p_hi = min(end_pos_r, (lp + 1) * P)
                            s_off = p_lo - start_pos_r
                            e_off = p_hi - start_pos_r
                            if p_lo == lp * P and p_hi == (lp + 1) * P:
                                sm_p = (
                                    (torch.arange(P, device=device) < NUM_EXACT_SINKS)
                                    if lp == 0
                                    else None
                                )
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl,
                                    pid,
                                    kr_r[s_off:e_off],
                                    vr_r[s_off:e_off],
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                    sink_mask=sm_p,
                                )
                            else:
                                off_list_p = list(range(p_lo - lp * P, p_hi - lp * P))
                                off_t = torch.arange(
                                    p_lo - lp * P, p_hi - lp * P, device=device, dtype=torch.int64
                                )
                                sf = (
                                    (torch.arange(p_lo, p_hi, device=device) < NUM_EXACT_SINKS)
                                    if lp == 0
                                    else None
                                )
                                self._stage_nested_rotated_tokens(
                                    layer,
                                    ctrl,
                                    pid,
                                    off_t,
                                    kr_r[s_off:e_off],
                                    vr_r[s_off:e_off],
                                    block_size=P,
                                    num_blocks=kv_cache.shape[0],
                                    sink_flags=sf,
                                    off_list=off_list_p,
                                )
                if need_rot:
                    k_rot_parts.append(kr_all)
                    v_rot_parts.append(vr_all)
            elif meta is not None:
                # Single-launch pure-GPU fused P=16 single-token decode store:
                # ZERO host syncs, ZERO intermediate buffers, 100% CUDA-graph capture safe!
                n_dec_r = min(meta.seq_lens.shape[0], k.shape[0], meta.block_table.shape[0])
                if n_dec_r > 0:
                    pos_dec_rel: torch.Tensor | None = None
                    pos_dec_abs: torch.Tensor | None = None
                    if _is_dual_band_active(carrier) or want_nested_stage:
                        pos_dec_rel = (meta.seq_lens[:n_dec_r].to(torch.int64) - 1).clamp_min(0)
                        pos_dec_abs = pos_dec_rel + pos_off
                    kr_d, vr_d = manifold_anchor_page_store_batch(
                        k[:n_dec_r],
                        v[:n_dec_r],
                        kv_cache,
                        sm_slice[:n_dec_r],
                        None,
                        layer._tq_PiT,
                        self.preset,
                        anchor_dc_slab,
                        R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                        dual_band_carrier=carrier,
                        positions=pos_dec_abs,
                        absorbed_rv=absorbed_rv,
                        block_table=meta.block_table[:n_dec_r],
                        seq_lens=meta.seq_lens[:n_dec_r],
                        q_len=1,
                        macro_period=_ANCHOR_MACRO_PERIOD,
                    )
                    if want_nested_stage and ctrl is not None:
                        assert pos_dec_rel is not None
                        # Cache slot decomposition once per step on meta across all 28 layers!
                        dec_sm_c = getattr(meta, "_mkv_d_sm_list", None)
                        if dec_sm_c is None:
                            dec_sm_c = (sm_slice[:n_dec_r].tolist(), pos_dec_rel.tolist())
                            with contextlib.suppress(Exception):
                                meta._mkv_d_sm_list = dec_sm_c  # type: ignore[attr-defined]
                        sm_dl, rp_dl = dec_sm_c
                        for r in range(n_dec_r):
                            s_i = int(sm_dl[r])
                            if s_i < 0:
                                continue
                            pid_r = s_i // P
                            off_r = s_i % P
                            rp_r = int(rp_dl[r])
                            self._stage_nested_rotated_tokens(
                                layer,
                                ctrl,
                                pid_r,
                                None,
                                kr_d[r : r + 1],
                                vr_d[r : r + 1],
                                block_size=P,
                                num_blocks=kv_cache.shape[0],
                                sink_flags=(rp_r < NUM_EXACT_SINKS) if rp_r < P else None,
                                off_list=[off_r],
                            )
            else:
                # Direct meta=None slot_mapping store into P=16 Anchor-Page cache
                valid_idx = (sm_slice >= 0).nonzero(as_tuple=False).squeeze(-1)
                if valid_idx.numel() > 0:
                    sm_v = sm_slice[valid_idx].to(torch.int64)
                    pids_v = (sm_v // P).tolist()
                    offs_v = (sm_v % P).tolist()
                    by_p: dict[int, tuple[list[int], list[int]]] = {}
                    for loc_i, (pi, oi) in enumerate(zip(pids_v, offs_v)):
                        ent = by_p.get(pi)
                        if ent is None:
                            ent = ([], [])
                            by_p[pi] = ent
                        ent[0].append(int(valid_idx[loc_i].item()))
                        ent[1].append(oi)
                    for pi, (idx_list, off_list) in by_p.items():
                        bt_1 = torch.tensor([pi], device=device, dtype=torch.int32)
                        idx_t = torch.tensor(idx_list, device=device, dtype=torch.int64)
                        off_t = torch.tensor(off_list, device=device, dtype=torch.int64)
                        # Store contiguous runs or individual slots
                        is_contig = (
                            len(off_list) > 0
                            and off_list == list(range(off_list[0], off_list[0] + len(off_list)))
                        )
                        if is_contig:
                            kr_p, vr_p = manifold_anchor_page_store(
                                k[idx_t],
                                v[idx_t],
                                kv_cache,
                                bt_1,
                                off_list[0],
                                layer._tq_PiT,
                                self.preset,
                                anchor_dc_slab,
                                R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                                dual_band_carrier=carrier,
                                pos_offset=pos_off,
                                absorbed_rv=absorbed_rv,
                            )
                        else:
                            kr_l, vr_l = [], []
                            for gi, oi in zip(idx_list, off_list):
                                kr_i, vr_i = manifold_anchor_page_store(
                                    k[gi : gi + 1],
                                    v[gi : gi + 1],
                                    kv_cache,
                                    bt_1,
                                    oi,
                                    layer._tq_PiT,
                                    self.preset,
                                    anchor_dc_slab,
                                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                                    dual_band_carrier=carrier,
                                    pos_offset=pos_off,
                                    absorbed_rv=absorbed_rv,
                                )
                                kr_l.append(kr_i)
                                vr_l.append(vr_i)
                            kr_p = torch.cat(kr_l, dim=0)
                            vr_p = torch.cat(vr_l, dim=0)
                        if ctrl is not None and not _is_graph_capturing(device):
                            if len(off_list) == P and is_contig:
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl,
                                    pi,
                                    kr_p,
                                    vr_p,
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                )
                            else:
                                self._stage_nested_rotated_tokens(
                                    layer,
                                    ctrl,
                                    pi,
                                    off_t,
                                    kr_p,
                                    vr_p,
                                    block_size=P,
                                    num_blocks=kv_cache.shape[0],
                                    off_list=off_list,
                                )
            rot_pair = (
                (torch.cat(k_rot_parts, dim=0), torch.cat(v_rot_parts, dim=0))
                if (need_rot and k_rot_parts)
                else None
            )
        else:
            want_nested = want_nested_stage and ctrl is not None
            rot_pair = self._store_kv(
                k,
                v,
                kv_cache,
                sm_slice,
                layer,
                subblock_plan=subblock_plan,
                return_rotated=(need_rot or want_nested),
                dual_band_carrier=carrier,
                positions=positions,
                absorbed_rv=absorbed_rv,
            )
            if want_nested:
                assert ctrl is not None
                self._update_nested_pages_from_slots(
                    layer,
                    ctrl,
                    k,
                    v,
                    sm_slice,
                    block_size=block_size,
                    num_blocks=kv_cache.shape[0],
                    subblock_plan=subblock_plan,
                    positions=positions,
                    pos_offset=pos_off,
                    carrier=carrier,
                    absorbed_rv=absorbed_rv,
                    rot_pair=rot_pair,
                )
        layer._mkv_prefill_rot = (
            (rot_pair[0], rot_pair[1], key[d:N].data_ptr(), d)
            if (need_rot and rot_pair is not None)
            else None
        )

    def _store_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        layer: Any,
        contig_hint: bool | None = None,
        return_rotated: bool = False,
        subblock_plan: tuple[
            torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
        ]
        | None = None,
        *,
        dual_band_carrier: Any = None,
        positions: torch.Tensor | None = None,
        absorbed_rv: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        eff_absorbed = (
            is_absorbed_rv_enabled(layer) if absorbed_rv is None else bool(absorbed_rv)
        )
        return manifold_store(
            key=key,
            value=value,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            R_mat=layer._tq_PiT,
            preset=self.preset,
            R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
            contig_hint=contig_hint,
            return_rotated=return_rotated,
            subblock_plan=subblock_plan,
            dual_band_carrier=dual_band_carrier,
            positions=positions,
            absorbed_rv=eff_absorbed,
        )

    def _get_tail_blk0_list(
        self, attn_metadata: TurboQuantMetadata | None, tail_blk_table: torch.Tensor
    ) -> list[int]:
        cached = (
            getattr(attn_metadata, "_mkv_tail_blk0_list", None)
            if attn_metadata is not None
            else None
        )
        if cached is None:
            cached = tail_blk_table[:, 0].tolist()
            if attn_metadata is not None:
                with contextlib.suppress(Exception):
                    attn_metadata._mkv_tail_blk0_list = cached  # type: ignore[attr-defined]
        return cached

    def _overlay_bp_tail(
        self,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata | None,
        req_idx: int,
        cached_len: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layer: Any = None,
        slab_start: int = 0,
    ) -> None:
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_mask = tail_sub_blk - 1
        if (
            tail_blk_table is None
            or kv_cache.shape[1] < tail_sub_blk
            or cached_len <= 0
            or (cached_len & tail_mask) == 0
            or req_idx >= tail_blk_table.shape[0]
        ):
            return
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (use_local and layer is not None)
            else None
        )
        if use_local:
            if tail_kv_buf is None:
                return
            t_row = tail_blk_table[req_idx]
            prev_slot = int(t_row[1].item()) if t_row.numel() > 1 else 0
            row_use = t_row[1:2] if prev_slot > 0 else t_row[0:1]
            if int(row_use[0].item()) <= 0:
                return
            toks_per_blk = tail_sub_blk * tail_ring_pages
        else:
            if (
                int(self._get_tail_blk0_list(attn_metadata, tail_blk_table)[req_idx])
                <= 0
            ):
                return
            row_use = tail_blk_table[req_idx]
            _, toks_per_blk = compute_bp_tail_layout(
                kv_cache.shape[1],
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        c_sub = (cached_len - 1) // tail_sub_blk
        c_rem = cached_len & tail_mask
        has_seq_sink = False
        if c_sub == 0 and self.sinks is None and layer is not None:
            sink_k = getattr(layer, "_mkv_sink_k", None)
            sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
            blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
            if sink_k is not None:
                blk0 = (
                    int(blk0_list[req_idx])
                    if (blk0_list is not None and req_idx < len(blk0_list))
                    else (
                        int(attn_metadata.block_table[req_idx, 0].item())
                        if (
                            attn_metadata is not None
                            and attn_metadata.block_table.shape[1] > 0
                        )
                        else -1
                    )
                )
                s_slot = -1
                if sink_map is not None and blk0 >= 0:
                    s_slot = int(sink_map.get(blk0, -1))
                else:
                    b2s = getattr(layer, "_mkv_blk_to_sink", None)
                    if b2s is not None and 0 <= blk0 < b2s.shape[0]:
                        s_slot = int(b2s[blk0].item())
                has_seq_sink = 0 <= s_slot < sink_k.shape[0]
        c0 = 4 if has_seq_sink else 0
        if c_rem <= c0 or toks_per_blk <= 0:
            return
        t_start = c_sub * tail_sub_blk
        tail_lo = t_start + c0
        tail_hi = cached_len
        slab_lo = max(0, int(slab_start))
        slab_hi = slab_lo + int(k_buf.shape[0])
        ov_lo = max(slab_lo, tail_lo)
        ov_hi = min(slab_hi, tail_hi)
        if ov_hi <= ov_lo:
            return
        r0 = ov_lo - t_start
        r1 = ov_hi - t_start
        dst_lo = ov_lo - slab_lo
        dst_hi = ov_hi - slab_lo
        if k_buf.dtype == torch.bfloat16:
            bp_tail_read_slice(
                kv_cache,
                row_use,
                r0,
                r1,
                k_buf[dst_lo:dst_hi],
                v_buf[dst_lo:dst_hi],
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            )
        else:
            kt = torch.empty(
                (r1 - r0, self.num_kv_heads, self.head_size),
                device=k_buf.device,
                dtype=torch.bfloat16,
            )
            vt = torch.empty_like(kt)
            if bp_tail_read_slice(
                kv_cache,
                row_use,
                r0,
                r1,
                kt,
                vt,
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            ):
                k_buf[dst_lo:dst_hi].copy_(kt.to(k_buf.dtype))
                v_buf[dst_lo:dst_hi].copy_(vt.to(v_buf.dtype))

    def _update_prefill_tail(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        qsl: list[int],
        seq_lens_list: list[int],
        R: torch.Tensor,
        req_indices: list[int] | None = None,
        skip_reqs: set[int] | None = None,
    ) -> None:
        """Populate/flush the BlockPool-backed 64-token BF16 tail after prefill."""
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        tail_mask = tail_sub_blk - 1
        if (
            layer is None
            or tail_blk_table is None
            or kv_cache.shape[1] < tail_sub_blk
        ):
            return
        block_size = kv_cache.shape[1]
        num_reqs = len(qsl) - 1
        target_reqs = [
            r
            for r in (req_indices if req_indices is not None else range(num_reqs))
            if skip_reqs is None or r not in skip_reqs
        ]
        if not target_reqs:
            return
        has_any_tail = any(
            (qsl[r + 1] - qsl[r]) > 0
            and (
                (
                    (seq_lens_list[r] - (qsl[r + 1] - qsl[r])) > 0
                    and ((seq_lens_list[r] - (qsl[r + 1] - qsl[r])) & tail_mask) != 0
                )
                or (
                    (seq_lens_list[r] & tail_mask) != 0
                    and (qsl[r + 1] - qsl[r]) >= (seq_lens_list[r] & tail_mask)
                )
            )
            for r in target_reqs
        )
        if not has_any_tail:
            return
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None) if use_local else None
        )
        if use_local:
            if tail_kv_buf is None:
                return
            k_tail, toks_per_blk = 1, tail_sub_blk * tail_ring_pages
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if k_tail <= 0 or toks_per_blk <= 0:
            return
        tail_dt = (
            tail_kv_buf.dtype
            if tail_kv_buf is not None
            else getattr(layer, "_mkv_active_dtype", torch.bfloat16)
        )
        R_v_bf16 = (
            getattr(layer, "_mkv_R_v_bf16", None)
            if tail_dt == torch.bfloat16
            else None
        )
        if R_v_bf16 is None:
            R_v_bf16 = _cast_r(R, key.device, tail_dt)
        R_k_bf16 = (
            getattr(layer, "_mkv_R_k_bf16", None)
            if tail_dt == torch.bfloat16
            else None
        )
        if R_k_bf16 is None:
            R_k_bf16 = _cast_r(getattr(layer, "_mkv_R_k", R), key.device, tail_dt)
        t_blk0_list = self._get_tail_blk0_list(attn_metadata, tail_blk_table)
        carrier = self._resolve_dual_band_carrier(layer)
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        absorbed_rv = is_absorbed_rv_enabled(layer)

        for r in target_reqs:
            if r >= len(t_blk0_list) or t_blk0_list[r] <= 0:
                continue
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len <= 0:
                continue
            t_row = tail_blk_table[r]
            kv_len = seq_lens_list[r]
            cached_len = kv_len - q_len

            if cached_len > 0 and (cached_len & tail_mask) != 0:
                c_sub = (cached_len - 1) // tail_sub_blk
                c_rem = cached_len & tail_mask
                need = tail_sub_blk - c_rem
                take = min(need, q_len)
                k_src = key[s : s + take]
                if _is_dual_band_active(carrier):
                    pos_take = torch.arange(
                        cached_len + pos_off,
                        cached_len + take + pos_off,
                        device=key.device,
                        dtype=torch.int64,
                    )
                    k_src = _strip_dual_band_keys(k_src, pos_take, carrier)
                k_add = torch.matmul(k_src.to(tail_dt), R_k_bf16)
                v_add = (
                    value[s : s + take].to(tail_dt)
                    if absorbed_rv
                    else torch.matmul(value[s : s + take].to(tail_dt), R_v_bf16)
                )
                prev_row = (
                    t_row[1:2]
                    if (use_local and t_row.numel() > 1 and int(t_row[1].item()) > 0)
                    else (t_row[0:1] if use_local else t_row)
                )
                bp_tail_write_slice(
                    kv_cache,
                    prev_row,
                    c_rem,
                    k_add,
                    v_add,
                    toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                )
                if take == need and not getattr(attn_metadata, "has_spec_decode", False):
                    completed_len = (c_sub + 1) * tail_sub_blk
                    manifold_tail_flush_subblock(
                        kv_cache=kv_cache,
                        block_table_row=attn_metadata.block_table[r],
                        completed_seq_len=completed_len,
                        preset=self.preset,
                        head_dim=self.head_size,
                        tail_blk_row=prev_row,
                        tail_kv_buf=tail_kv_buf,
                        tail_sub_blk=tail_sub_blk,
                    )
                    ctrl_t = getattr(layer, "_mkv_nested_controller", None)
                    if (
                        ctrl_t is not None
                        and not _is_graph_capturing(key.device)
                        and tail_sub_blk == block_size
                        and (completed_len % block_size) == 0
                    ):
                        lp_done = (completed_len // block_size) - 1
                        if 0 <= lp_done < attn_metadata.block_table.shape[1]:
                            sealed_pid = int(attn_metadata.block_table[r, lp_done].item())
                            k_done = torch.empty(
                                (block_size, self.num_kv_heads, self.head_size),
                                device=key.device,
                                dtype=torch.bfloat16,
                            )
                            v_done = torch.empty_like(k_done)
                            if bp_tail_read_slice(
                                kv_cache,
                                prev_row,
                                0,
                                block_size,
                                k_done,
                                v_done,
                                toks_per_blk,
                                tail_kv_buf=tail_kv_buf,
                            ):
                                sm_done = (
                                    (torch.arange(block_size, device=key.device) < NUM_EXACT_SINKS)
                                    if lp_done == 0
                                    else None
                                )
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl_t,
                                    sealed_pid,
                                    k_done,
                                    v_done,
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                    sink_mask=sm_done,
                                )
                else:
                    continue

            rem = kv_len & tail_mask
            if rem > 0 and q_len >= rem:
                k_src_t = key[e - rem : e]
                if _is_dual_band_active(carrier):
                    pos_rem = torch.arange(
                        kv_len - rem + pos_off,
                        kv_len + pos_off,
                        device=key.device,
                        dtype=torch.int64,
                    )
                    k_src_t = _strip_dual_band_keys(k_src_t, pos_rem, carrier)
                k_tail_s = torch.matmul(k_src_t.to(tail_dt), R_k_bf16)
                v_tail_s = (
                    value[e - rem : e].to(tail_dt)
                    if absorbed_rv
                    else torch.matmul(value[e - rem : e].to(tail_dt), R_v_bf16)
                )
                cur_row = t_row[0:1] if use_local else t_row
                bp_tail_write_slice(
                    kv_cache,
                    cur_row,
                    0,
                    k_tail_s,
                    v_tail_s,
                    toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                )

    def _reserve_prefill_scratch_for_profile(self, device: torch.device) -> None:
        """Pre-allocate the single shared bounded prefill slab during `profile_run()`.

        Runs when `forward(..., attn_metadata=None)` is invoked inside vLLM's
        `determine_available_memory()` profiling pass, BEFORE KV cache blocks are sized.
        This guarantees vLLM subtracts the exact single shared slab (`<= 16 MiB` default,
        `<= 32 MiB` hard ceiling) from available KV cache memory, preventing startup or
        first-prefill OOM even at `gpu_memory_utilization=0.95..1.0`.
        """
        if (
            not _is_scratch_prefill_enabled()
            or self.head_size > 256
            or self.sinks is not None
            or _is_graph_capturing(device)
        ):
            return
        if device.type == "cuda" and not is_flash_attn_varlen_func_available():
            return
        cfg = None
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
        except Exception:
            cfg = None
        if cfg is not None:
            sched_cfg = getattr(cfg, "scheduler_config", None)
            cache_cfg = getattr(cfg, "cache_config", None)
            model_cfg = getattr(cfg, "model_config", None)
            if sched_cfg is not None or cache_cfg is not None:
                can_continuation = bool(
                    getattr(sched_cfg, "enable_chunked_prefill", False)
                    or getattr(cache_cfg, "enable_prefix_caching", False)
                    or getattr(cfg, "speculative_config", None) is not None
                )
                if not can_continuation:
                    return
            bs = int(getattr(cache_cfg, "block_size", 64) or 64)
            raw_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 0) or 0)
            max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
            _reserve_scratch_kv(
                device,
                self.num_kv_heads,
                self.head_size,
                max_num_batched_tokens=(raw_batched if raw_batched > 0 else None),
                block_size=bs,
                max_model_len=max_model_len,
            )
        else:
            _reserve_scratch_kv(
                device,
                self.num_kv_heads,
                self.head_size,
            )

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = query.shape[0]
        if output is None:
            output = torch.zeros(
                num_tokens,
                self.num_heads * self.head_size,
                dtype=query.dtype,
                device=query.device,
            )
        if attn_metadata is None:
            self._reserve_prefill_scratch_for_profile(query.device)
            return output.fill_(0)

        kv_cache = kv_cache.transpose(1, 2)
        N = attn_metadata.num_actual_tokens
        if N <= 0:
            return output.fill_(0)

        q = query[:N].view(N, self.num_heads, self.head_size)
        k = key[:N].view(N, self.num_kv_heads, self.head_size)
        v = value[:N].view(N, self.num_kv_heads, self.head_size)

        meta_tail_slots = getattr(attn_metadata, "tail_slots", _DEFAULT_TAIL_SLOTS)
        has_spec = getattr(attn_metadata, "has_spec_decode", False)
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        local_tail_cap = int(getattr(attn_metadata, "local_tail_cap", 0))
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        is_anchor_phys = (
            kv_cache.shape[1] == _ANCHOR_PAGE_SIZE
            and kv_cache.shape[3]
            < slot_size(self.head_size, self.preset, block_size=kv_cache.shape[1])
        )
        use_anchor16 = (
            bool(getattr(attn_metadata, "use_anchor_page_16", False))
            or is_anchor_phys
        )
        self._ensure_on_device(
            layer,
            q.device,
            tail_slots=meta_tail_slots,
            num_blocks=kv_cache.shape[0],
            use_local_tail=use_local,
            local_tail_cap=local_tail_cap,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            use_anchor_page_16=use_anchor16,
            active_dtype=q.dtype,
        )
        # Live automatic KV-pressure demotion (K4V4 -> K4V2 -> K2V2) protecting recent turns
        self._maybe_auto_demote(layer, kv_cache, attn_metadata)
        Pi, PiT, centroids = layer._tq_Pi, layer._tq_PiT, layer._tq_centroids

        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens

        if not attn_metadata.is_prefill:
            layer._mkv_prefill_rot = None
            attn_out = self._decode_attention(
                q, kv_cache, attn_metadata, Pi, centroids, PiT, layer, key=k, value=v
            )
        elif num_decodes == 0:
            attn_out = self._prefill_attention(
                q, k, v, kv_cache, attn_metadata, Pi, centroids, PiT, layer=layer
            )
        else:
            attn_out = torch.empty(
                N, self.num_heads, self.head_size, device=q.device, dtype=q.dtype
            )
            t_bpt = getattr(attn_metadata, "tail_blk_table", None)
            decode_meta = ManifoldMetadata(
                seq_lens=attn_metadata.seq_lens[:num_decodes],
                slot_mapping=attn_metadata.slot_mapping[:num_decode_tokens],
                block_table=attn_metadata.block_table[:num_decodes],
                query_start_loc=attn_metadata.query_start_loc[: num_decodes + 1],
                num_actual_tokens=num_decode_tokens,
                max_query_len=1,
                max_seq_len=attn_metadata.max_seq_len,
                is_prefill=False,
                tail_slots=meta_tail_slots,
                tail_blk_table=t_bpt[:num_decodes] if t_bpt is not None else None,
                has_spec_decode=has_spec,
                use_local_tail=use_local,
                local_tail_cap=local_tail_cap,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
                use_anchor_page_16=use_anchor16,
                pos_offset=int(getattr(attn_metadata, "pos_offset", 0)),
                kv_usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
            )
            attn_out[:num_decode_tokens] = self._decode_attention(
                q[:num_decode_tokens],
                kv_cache,
                decode_meta,
                Pi,
                centroids,
                PiT,
                layer,
                key=k[:num_decode_tokens],
                value=v[:num_decode_tokens],
            )

            prefill_max_seq = (
                int(attn_metadata.seq_lens_cpu[num_decodes:].max())
                if attn_metadata.seq_lens_cpu is not None
                else attn_metadata.max_seq_len
            )
            prefill_meta = ManifoldMetadata(
                seq_lens=attn_metadata.seq_lens[num_decodes:],
                slot_mapping=attn_metadata.slot_mapping[num_decode_tokens:N],
                block_table=attn_metadata.block_table[num_decodes:],
                query_start_loc=attn_metadata.query_start_loc[num_decodes:]
                - num_decode_tokens,
                num_actual_tokens=N - num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=prefill_max_seq,
                is_prefill=True,
                query_start_loc_cpu=(
                    attn_metadata.query_start_loc_cpu[num_decodes:] - num_decode_tokens
                    if attn_metadata.query_start_loc_cpu is not None
                    else None
                ),
                seq_lens_cpu=(
                    attn_metadata.seq_lens_cpu[num_decodes:]
                    if attn_metadata.seq_lens_cpu is not None
                    else None
                ),
                tail_slots=meta_tail_slots,
                tail_blk_table=t_bpt[num_decodes:] if t_bpt is not None else None,
                has_spec_decode=has_spec,
                use_local_tail=use_local,
                local_tail_cap=local_tail_cap,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
                use_anchor_page_16=use_anchor16,
                pos_offset=int(getattr(attn_metadata, "pos_offset", 0)),
                kv_usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
                dequant_slab_tokens=int(
                    getattr(attn_metadata, "dequant_slab_tokens", _DEFAULT_DEQUANT_SLAB_TOKENS)
                ),
            )
            attn_out[num_decode_tokens:] = self._prefill_attention(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                kv_cache,
                prefill_meta,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )

        if output.ndim == 3:
            output[:N] = attn_out.to(output.dtype)
        else:
            output[:N] = attn_out.reshape(N, self.num_heads * self.head_size).to(
                output.dtype
            )
        return output

    def _decode_attention(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        use_anchor16 = bool(getattr(attn_metadata, "use_anchor_page_16", False))
        anchor_dc_slab = (
            getattr(layer, "_mkv_anchor_dc_slab", None)
            if (layer is not None and (use_anchor16 or kv_cache.shape[1] == _ANCHOR_PAGE_SIZE))
            else None
        )
        is_anchor_cache = (
            anchor_dc_slab is not None
            and kv_cache.shape[1] == _ANCHOR_PAGE_SIZE
            and (
                use_anchor16
                or kv_cache.shape[3] < slot_size(self.head_size, self.preset, block_size=kv_cache.shape[1])
            )
        )
        if is_anchor_cache:
            # P=16 Anchor-Page cache stores directly via manifold_anchor_page_store() +
            # anchor_dc_slab (slot_size < inline-DC slot_size), so bypass inline-DC tail ops.
            tail_blk_table = None
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (
                layer is not None
                and getattr(attn_metadata, "use_local_tail", False)
                and not is_anchor_cache
            )
            else None
        )
        carrier = self._resolve_dual_band_carrier(layer)
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        absorbed_rv = is_absorbed_rv_enabled(layer)

        # 1. Update exact BF16 tail ring first when active (and seal any completed block into ctrl._pages)
        ctrl = getattr(layer, "_mkv_nested_controller", None) if layer is not None else None
        tail_updated_here = False
        if (
            key is not None
            and value is not None
            and tail_blk_table is not None
            and kv_cache.shape[1] >= tail_sub_blk
        ):
            manifold_tail_update_and_flush(
                key=key,
                value=value,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                R_v=R,
                R_k=R_k,
                preset=self.preset,
                tail_blk_table=tail_blk_table,
                blk_to_sink=blk_to_sink,
                sink_k=sink_k,
                sink_v=sink_v,
                tail_kv_buf=tail_kv_buf,
                tail_sub_blk=tail_sub_blk,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
            )
            tail_updated_here = True
            if (
                ctrl is not None
                and not _is_graph_capturing(query.device)
                and query.shape[0] > 0
            ):
                block_size_t = kv_cache.shape[1]
                sl_t = attn_metadata.seq_lens[: query.shape[0]].tolist()
                bt_t = attn_metadata.block_table[: query.shape[0]].tolist()
                for b in range(query.shape[0]):
                    sl_b = int(sl_t[b])
                    if sl_b > 0 and (sl_b % block_size_t) == 0:
                        lp_done = (sl_b // block_size_t) - 1
                        if 0 <= lp_done < len(bt_t[b]):
                            sealed_pid = int(bt_t[b][lp_done])
                            sealed_pair = (
                                self._read_tail_rot_for_req(
                                    kv_cache, attn_metadata, b, 0, block_size_t, layer
                                )
                                if tail_sub_blk == block_size_t
                                else None
                            )
                            if sealed_pair is not None:
                                sm_done = (
                                    (torch.arange(block_size_t, device=query.device) < NUM_EXACT_SINKS)
                                    if lp_done == 0
                                    else None
                                )
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl,
                                    sealed_pid,
                                    sealed_pair[0],
                                    sealed_pair[1],
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                    sink_mask=sm_done,
                                )

        # 2. Live mixed-tier Manifold-Nested decode: ONLY enter when at least one page has
        # actually been demoted (`ctrl.num_demoted_pages > 0`); when 0 pages are demoted, stay
        # on the fast fused Triton `manifold_paged_decode_attention` kernel!
        if (
            ctrl is not None
            and ctrl.num_demoted_pages > 0
            and ctrl._pages
            and not _is_graph_capturing(query.device)
            and query.shape[0] > 0
        ):
            B_dec = query.shape[0]
            block_size = kv_cache.shape[1]
            sl_list = attn_metadata.seq_lens[:B_dec].tolist()
            bt_list = attn_metadata.block_table[:B_dec].tolist()
            staging = getattr(layer, "_mkv_nested_staging", None) if layer is not None else None
            sink_map = getattr(layer, "_mkv_blk_to_sink_map", None) if layer is not None else None
            on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
            nested_reqs: list[
                tuple[
                    int,
                    list[Any],
                    list[int],
                    int,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]
            ] = []
            fallback_reqs: list[int] = []
            any_has_nested_page = False

            for b in range(B_dec):
                sl_b = int(sl_list[b])
                if sl_b <= 0:
                    nested_reqs.append((b, [], [], 0, None, None, None, None))
                    continue
                n_full = sl_b // block_size
                rem = sl_b % block_size
                full_pids = [int(p) for p in bt_list[b][:n_full]]
                if n_full > 0 and not ctrl.has_nested_pages_for(full_pids):
                    fallback_reqs.append(b)
                    continue
                pages_b = [ctrl.get_page(pid) for pid in full_pids]
                tiers_b = [ctrl.get_tier(pid) for pid in full_pids]
                if pages_b:
                    any_has_nested_page = True

                tail_k_rot: torch.Tensor | None = None
                tail_v_rot: torch.Tensor | None = None
                if rem > 0:
                    tail_pid = int(bt_list[b][n_full])
                    got_tail = False
                    if (
                        tail_updated_here
                        and tail_blk_table is not None
                        and tail_sub_blk == block_size
                        and on_gpu
                        and _HAVE_MANIFOLD_TRITON
                    ):
                        tp = self._read_tail_rot_for_req(
                            kv_cache, attn_metadata, b, 0, rem, layer
                        )
                        if tp is not None:
                            tail_k_rot, tail_v_rot = tp
                            got_tail = True
                    if (
                        not got_tail
                        and isinstance(staging, dict)
                        and tail_pid in staging
                        and int(staging[tail_pid]["block_size"]) == block_size
                        and (staging[tail_pid]["filled_mask"] & ((1 << rem) - 1)) == ((1 << rem) - 1)
                    ):
                        tail_k_rot = staging[tail_pid]["k_rot"][:rem]
                        tail_v_rot = staging[tail_pid]["v_rot"][:rem]
                        got_tail = True
                    if not got_tail and tail_pid in ctrl._pages:
                        p_tail = ctrl.get_page(tail_pid)
                        p_len = (
                            int(p_tail.plane0.length)
                            if hasattr(p_tail, "plane0")
                            else int(p_tail["k_codes0"].shape[0])
                        )
                        if p_len >= rem:
                            pages_b.append(p_tail)
                            tiers_b.append(ctrl.get_tier(tail_pid))
                            any_has_nested_page = True
                            got_tail = True
                    if not got_tail:
                        t_row_1 = torch.tensor(
                            [tail_pid], device=kv_cache.device, dtype=torch.int32
                        )
                        if use_anchor16 and anchor_dc_slab is not None and block_size == _ANCHOR_PAGE_SIZE:
                            tk_dq, tv_dq = manifold_anchor_page_dequant(
                                kv_cache,
                                t_row_1,
                                rem,
                                self.head_size,
                                R,
                                self.preset,
                                anchor_dc_slab,
                                out_dtype=torch.float32,
                                rotated_space=True,
                            )
                            tail_k_rot, tail_v_rot = tk_dq, tv_dq
                        else:
                            tks, tvs = manifold_dequant_kv(
                                kv_cache,
                                t_row_1.unsqueeze(0),
                                torch.tensor([rem], device=kv_cache.device, dtype=torch.int32),
                                self.head_size,
                                R,
                                self.preset,
                                out_dtype=torch.float32,
                                rotated_space=True,
                            )
                            tail_k_rot, tail_v_rot = tks[0], tvs[0]

                ex_sk: torch.Tensor | None = None
                ex_sv: torch.Tensor | None = None
                if (
                    self.sinks is None
                    and sink_k is not None
                    and sink_v is not None
                    and len(bt_list[b]) > 0
                ):
                    blk0 = int(bt_list[b][0])
                    s_slot = -1
                    if isinstance(sink_map, dict) and blk0 >= 0:
                        s_slot = int(sink_map.get(blk0, -1))
                    elif blk_to_sink is not None and 0 <= blk0 < blk_to_sink.shape[0]:
                        s_slot = int(blk_to_sink[blk0].item())
                    if 0 <= s_slot < sink_k.shape[0]:
                        ns = min(NUM_EXACT_SINKS, sl_b)
                        ex_sk = sink_k[s_slot, :ns]
                        ex_sv = sink_v[s_slot, :ns]

                nested_reqs.append(
                    (b, pages_b, tiers_b, sl_b, tail_k_rot, tail_v_rot, ex_sk, ex_sv)
                )

            if any_has_nested_page and nested_reqs:
                out_nested = torch.zeros_like(query)
                for (
                    b,
                    pages_b,
                    tiers_b,
                    sl_b,
                    tk_rot,
                    tv_rot,
                    ex_sk,
                    ex_sv,
                ) in nested_reqs:
                    if sl_b <= 0:
                        continue
                    out_nested[b] = manifold_nested_decode_attention(
                        query[b],
                        pages_b,
                        tiers_b,
                        R,
                        self.scale,
                        R_q_mat=R_q,
                        dual_band_carrier=carrier,
                        pos_offset=pos_off,
                        absorbed_rv=absorbed_rv,
                        kv_len=sl_b,
                        tail_k_rot=tk_rot,
                        tail_v_rot=tv_rot,
                        exact_sink_k=ex_sk,
                        exact_sink_v=ex_sv,
                        sliding_window=self.sliding_window,
                        sinks=self.sinks,
                    )
                if not fallback_reqs:
                    return out_nested
                fb_idx = torch.tensor(fallback_reqs, device=query.device, dtype=torch.int64)
                out_fb = manifold_paged_decode_attention(
                    query=query[fb_idx],
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[fb_idx],
                    seq_lens=attn_metadata.seq_lens[fb_idx],
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=self.sliding_window,
                    sinks=self.sinks,
                    max_seq_len=attn_metadata.max_seq_len,
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_table=(
                        tail_blk_table[fb_idx] if tail_blk_table is not None else None
                    ),
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    anchor_dc_slab=anchor_dc_slab,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
                out_nested[fb_idx] = out_fb
                return out_nested

        return manifold_paged_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            R_mat=R,
            preset=self.preset,
            scale=self.scale,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
            max_seq_len=attn_metadata.max_seq_len,
            R_q_mat=R_q,
            exact_sink_k=sink_k,
            exact_sink_v=sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            anchor_dc_slab=anchor_dc_slab,
            dual_band_carrier=carrier,
            pos_offset=pos_off,
            absorbed_rv=absorbed_rv,
        )

    def _streaming_tiled_attention(
        self,
        qr: torch.Tensor,
        kv_len: int,
        q_len: int,
        k_source: torch.Tensor | None,
        v_source: torch.Tensor | None,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        R: torch.Tensor,
        kv_chunk_tokens: int = _DEFAULT_DEQUANT_SLAB_TOKENS,
        q_chunk_tokens: int = 256,
        layer: Any = None,
        attn_metadata: TurboQuantMetadata | None = None,
        req_idx: int = 0,
        cur_k: torch.Tensor | None = None,
        cur_v: torch.Tensor | None = None,
        cur_rot: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """True O(slab)-memory tiled online-softmax chunk-and-merge attention.

        Never materializes full `kv_len` (e.g. 1M ctx) in BF16/FP32: each history slab
        is strictly capped to `resolve_dequant_slab_tokens(...)` (`<= 4096` tokens) and
        merged via exact FP32 online softmax `(m_all, l_all, acc_all)`.
        """
        device = qr.device
        Hq, D = self.num_heads, self.head_size
        Hk, G = self.num_kv_heads, self.num_kv_groups
        block_size = kv_cache.shape[1]
        sw = (
            self.sliding_window
            if (self.sliding_window is not None and self.sliding_window > 0)
            else 0
        )
        work_dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        use_anchor16 = bool(getattr(attn_metadata, "use_anchor_page_16", False)) if attn_metadata is not None else False
        anchor_dc_slab = (
            getattr(layer, "_mkv_anchor_dc_slab", None)
            if (layer is not None and (use_anchor16 or block_size == _ANCHOR_PAGE_SIZE))
            else None
        )
        is_anchor_cache = (
            anchor_dc_slab is not None
            and block_size == _ANCHOR_PAGE_SIZE
            and (
                use_anchor16
                or kv_cache.shape[3] < slot_size(self.head_size, self.preset, block_size=block_size)
            )
        )
        meta_slab = (
            int(getattr(attn_metadata, "dequant_slab_tokens", 0) or 0)
            if attn_metadata is not None
            else 0
        )
        slab_tokens = resolve_dequant_slab_tokens(
            max_num_batched_tokens=(meta_slab if meta_slab > 0 else None),
            block_size=block_size,
            requested=kv_chunk_tokens,
        )

        in_rot_space = k_source is None
        carrier = self._resolve_dual_band_carrier(layer) if in_rot_space else None
        pos_off = int(getattr(attn_metadata, "pos_offset", 0)) if attn_metadata is not None else 0
        absorbed_rv = is_absorbed_rv_enabled(layer) if in_rot_space else False
        cached_len = kv_len - q_len

        cur_k_rot_buf: torch.Tensor | None = None
        cur_v_rot_buf: torch.Tensor | None = None
        if in_rot_space:
            q_eff = torch.matmul(qr, R_q.to(device=device, dtype=torch.float32))
            if cur_rot is not None:
                cur_k_rot_buf = cur_rot[0].to(device=device, dtype=work_dtype)
                cur_v_rot_buf = cur_rot[1].to(device=device, dtype=work_dtype)
            elif cur_k is not None and cur_v is not None and q_len > 0:
                cur_k_eff = cur_k
                if _is_dual_band_active(carrier):
                    pos_cur = torch.arange(
                        cached_len + pos_off,
                        kv_len + pos_off,
                        device=device,
                        dtype=torch.int64,
                    )
                    cur_k_eff = _strip_dual_band_keys(cur_k, pos_cur, carrier)
                cur_k_rot_buf = torch.matmul(
                    cur_k_eff.float(), R_k.to(device=device, dtype=torch.float32)
                ).to(work_dtype)
                cur_v_rot_buf = (
                    cur_v.to(work_dtype)
                    if absorbed_rv
                    else torch.matmul(
                        cur_v.float(), R.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
        else:
            q_eff = qr

        q_grouped = q_eff.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
        kv_start_global = max(0, kv_len - q_len - sw + 1) if sw > 0 else 0

        if self.sinks is not None:
            m_all = (
                self.sinks.to(device=device, dtype=torch.float32)
                .view(Hk, G, 1)
                .expand(Hk, G, q_len)
                .clone()
            )
            l_all = torch.ones((Hk, G, q_len), device=device, dtype=torch.float32)
        else:
            m_all = torch.full(
                (Hk, G, q_len), float("-inf"), device=device, dtype=torch.float32
            )
            l_all = torch.zeros((Hk, G, q_len), device=device, dtype=torch.float32)
        acc_all = torch.zeros((Hk, G, q_len, D), device=device, dtype=torch.float32)
        q_pos_all = torch.arange(kv_len - q_len, kv_len, device=device)

        can_triton_unpack = (
            in_rot_space
            and not is_anchor_cache
            and _HAVE_MANIFOLD_TRITON
            and (device.type in ("cuda", "xpu"))
            and (D & (D - 1)) == 0
            and (block_size % 16 == 0)
        )

        for ks in range(kv_start_global, kv_len, slab_tokens):
            ke = min(ks + slab_tokens, kv_len)
            if not in_rot_space:
                assert k_source is not None and v_source is not None
                k_chunk = k_source[ks:ke]
                v_chunk = v_source[ks:ke]
            else:
                h_hi = min(ke, cached_len)
                k_parts: list[torch.Tensor] = []
                v_parts: list[torch.Tensor] = []
                if ks < h_hi:
                    h_len = h_hi - ks
                    if can_triton_unpack:
                        kh_s, vh_s = _get_scratch_kv(
                            device, h_len, Hk, D, max_slab_tokens=slab_tokens
                        )
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=block_table_row,
                            kv_len=h_len,
                            head_dim=D,
                            preset=self.preset,
                            k_out=kh_s,
                            v_out=vh_s,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            start_pos=ks,
                        )
                    elif is_anchor_cache and anchor_dc_slab is not None:
                        kh_s, vh_s = manifold_anchor_page_dequant_slice(
                            kv_cache,
                            block_table_row,
                            ks,
                            h_hi,
                            D,
                            R,
                            self.preset,
                            anchor_dc_slab,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                    else:
                        kh_s, vh_s = manifold_dequant_kv_slice(
                            kv_cache,
                            block_table_row,
                            ks,
                            h_hi,
                            D,
                            R,
                            self.preset,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                    if not is_anchor_cache:
                        self._overlay_bp_tail(
                            kv_cache,
                            attn_metadata,
                            req_idx,
                            cached_len,
                            kh_s,
                            vh_s,
                            layer=layer,
                            slab_start=ks,
                        )
                    k_parts.append(kh_s)
                    v_parts.append(vh_s)
                c_lo = max(ks, cached_len)
                if c_lo < ke:
                    if cur_k_rot_buf is not None and cur_v_rot_buf is not None:
                        k_parts.append(cur_k_rot_buf[c_lo - cached_len : ke - cached_len])
                        v_parts.append(cur_v_rot_buf[c_lo - cached_len : ke - cached_len])
                    elif is_anchor_cache and anchor_dc_slab is not None:
                        kc_s, vc_s = manifold_anchor_page_dequant_slice(
                            kv_cache,
                            block_table_row,
                            c_lo,
                            ke,
                            D,
                            R,
                            self.preset,
                            anchor_dc_slab,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                        k_parts.append(kc_s)
                        v_parts.append(vc_s)
                    else:
                        kc_s, vc_s = manifold_dequant_kv_slice(
                            kv_cache,
                            block_table_row,
                            c_lo,
                            ke,
                            D,
                            R,
                            self.preset,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                        k_parts.append(kc_s)
                        v_parts.append(vc_s)
                if not k_parts:
                    continue
                k_chunk = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
                v_chunk = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)

            kc_t = (
                k_chunk
                .to(work_dtype)
                .transpose(0, 1)
                .transpose(1, 2)
                .contiguous()
            )
            vc_t = v_chunk.to(work_dtype).transpose(0, 1).contiguous()
            k_pos = torch.arange(ks, ke, device=device)

            for qs in range(0, q_len, q_chunk_tokens):
                qe = min(qs + q_chunk_tokens, q_len)
                if kv_len - q_len + qe - 1 < ks:
                    continue
                if sw > 0 and (ke - 1) < (kv_len - q_len + qs - sw + 1):
                    continue
                qc_len = qe - qs
                q_pos = q_pos_all[qs:qe]
                logits = (
                    torch.bmm(
                        q_grouped[:, :, qs:qe, :].reshape(Hk, G * qc_len, D), kc_t
                    )
                    .float()
                    .view(Hk, G, qc_len, ke - ks)
                    * self.scale
                )
                if _is_dual_band_active(carrier) and carrier is not None:
                    dz_db = (
                        dual_band_carrier_logit_addback_heads(
                            qr[qs:qe], carrier, ks + pos_off, ke - ks
                        )
                        .transpose(0, 1)
                        .view(Hk, G, qc_len, ke - ks)
                    )
                    logits = logits + dz_db * self.scale
                if not (sw <= 0 and (ke - 1) <= (kv_len - q_len + qs)):
                    mask = k_pos[None, :] <= q_pos[:, None]
                    if sw > 0:
                        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                    logits = logits.masked_fill(
                        ~mask.view(1, 1, qc_len, ke - ks), float("-inf")
                    )

                m_i = m_all[:, :, qs:qe]
                m_new = torch.maximum(m_i, logits.amax(dim=-1))
                fin = torch.isfinite(m_new)
                alpha = torch.where(fin, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                p = torch.where(
                    fin.unsqueeze(-1),
                    torch.exp(logits - m_new.unsqueeze(-1)),
                    torch.zeros_like(logits),
                )
                l_all[:, :, qs:qe] = l_all[:, :, qs:qe] * alpha + p.sum(dim=-1)
                pv = (
                    torch.bmm(p.to(work_dtype).reshape(Hk, G * qc_len, ke - ks), vc_t)
                    .float()
                    .view(Hk, G, qc_len, D)
                )
                acc_all[:, :, qs:qe, :] = (
                    acc_all[:, :, qs:qe, :] * alpha.unsqueeze(-1) + pv
                )
                m_all[:, :, qs:qe] = m_new

        out = (
            (acc_all / l_all.clamp(min=1e-12).unsqueeze(-1))
            .reshape(Hq, q_len, D)
            .transpose(0, 1)
        )
        if in_rot_space and not absorbed_rv:
            out = torch.matmul(
                out, R.to(device=device, dtype=torch.float32).T.contiguous()
            )
        return out

    def _prefill_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = key.shape[1]
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R

        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        is_anchor_phys = (
            kv_cache.shape[1] == _ANCHOR_PAGE_SIZE
            and kv_cache.shape[3]
            < slot_size(self.head_size, self.preset, block_size=kv_cache.shape[1])
        )
        use_anchor16 = (
            bool(getattr(attn_metadata, "use_anchor_page_16", False))
            or is_anchor_phys
        )
        anchor_dc_slab = (
            getattr(layer, "_mkv_anchor_dc_slab", None)
            if (layer is not None and (use_anchor16 or kv_cache.shape[1] == _ANCHOR_PAGE_SIZE))
            else None
        )
        is_anchor_cache = (
            anchor_dc_slab is not None
            and kv_cache.shape[1] == _ANCHOR_PAGE_SIZE
            and (
                use_anchor16
                or kv_cache.shape[3] < slot_size(self.head_size, self.preset, block_size=kv_cache.shape[1])
            )
        )
        carrier = self._resolve_dual_band_carrier(layer)
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        absorbed_rv = is_absorbed_rv_enabled(layer)

        # Pure-GPU zero-host-sync fast path for UNIFORM_BATCH CUDA graph capture (2 <= q_len <= 16).
        # Must execute BEFORE any .tolist()/.item() host transfers on CUDA metadata tensors!
        u_qlen_cg = int(getattr(attn_metadata, "uniform_query_len", 0))
        if (
            _is_graph_capturing(query.device)
            and 2 <= u_qlen_cg <= 16
            and N > 0
            and (N % u_qlen_cg) == 0
        ):
            num_reqs_cg = N // u_qlen_cg
            R_k_cg = getattr(layer, "_mkv_R_k", R) if layer is not None else R
            sink_k_cg = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
            sink_v_cg = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
            blk_to_sink_cg = getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
            # Under stock vLLM spec-decode (no external commit_accepted), do_kv_cache_update
            # persists every verified token directly into kv_cache so page boundaries are
            # never lost; bypass the uncommitted tail ring during spec-verify capture too.
            has_spec_cg = bool(getattr(attn_metadata, "has_spec_decode", False))
            t_bpt_cg = (
                None
                if (is_anchor_cache or has_spec_cg)
                else getattr(attn_metadata, "tail_blk_table", None)
            )
            tail_kv_cg = (
                getattr(layer, "_mkv_local_tail_kv", None)
                if (
                    layer is not None
                    and getattr(attn_metadata, "use_local_tail", False)
                    and t_bpt_cg is not None
                )
                else None
            )
            eff_ring_cg = max(2, tail_ring_pages) if has_spec_cg else tail_ring_pages
            if t_bpt_cg is not None and kv_cache.shape[1] >= tail_sub_blk:
                manifold_tail_write_verify(
                    key=key.view(num_reqs_cg, u_qlen_cg, Hk, D),
                    value=value.view(num_reqs_cg, u_qlen_cg, Hk, D),
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[:num_reqs_cg],
                    seq_lens=attn_metadata.seq_lens[:num_reqs_cg],
                    R_v=R,
                    R_k=R_k_cg,
                    tail_blk_table=t_bpt_cg[:num_reqs_cg],
                    blk_to_sink=blk_to_sink_cg,
                    sink_k=sink_k_cg,
                    sink_v=sink_v_cg,
                    tail_kv_buf=tail_kv_cg,
                    tail_sub_blk=tail_sub_blk,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
            out_cg = manifold_paged_batched_verify_attention(
                query=query.view(num_reqs_cg, u_qlen_cg, Hq, D),
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs_cg],
                seq_lens=attn_metadata.seq_lens[:num_reqs_cg],
                R_mat=R,
                preset=self.preset,
                scale=self.scale,
                sliding_window=self.sliding_window,
                sinks=self.sinks,
                max_seq_len=attn_metadata.max_seq_len,
                R_q_mat=R_q,
                exact_sink_k=sink_k_cg,
                exact_sink_v=sink_v_cg,
                blk_to_sink=blk_to_sink_cg,
                tail_blk_table=t_bpt_cg[:num_reqs_cg] if t_bpt_cg is not None else None,
                tail_kv_buf=tail_kv_cg,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=eff_ring_cg,
                anchor_dc_slab=anchor_dc_slab,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
            )
            return out_cg.reshape(N, Hq, D)

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            self._exact_seq_lens_list(attn_metadata)
            if isinstance(attn_metadata, ManifoldMetadata)
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = len(qsl) - 1

        prefill_rot = (
            getattr(layer, "_mkv_prefill_rot", None) if layer is not None else None
        )
        if layer is not None:
            layer._mkv_prefill_rot = None
        if prefill_rot is not None and (
            prefill_rot[2] != key.data_ptr() or prefill_rot[0].shape[0] != N
        ):
            prefill_rot = None

        blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
        if blk0_list is None and num_reqs > 0:
            blk0_list = attn_metadata.block_table[:num_reqs, 0].tolist()
            with contextlib.suppress(Exception):
                attn_metadata._mkv_blk0_list = blk0_list  # type: ignore[attr-defined]

        t_bpt_pre_check = None if is_anchor_cache else getattr(attn_metadata, "tail_blk_table", None)
        has_tail_active = (
            t_bpt_pre_check is not None and kv_cache.shape[1] >= tail_sub_blk
        )
        if self.sinks is None and layer is not None:
            sink_items: list[tuple[int, int, int, int]] = []
            for r in range(num_reqs):
                q_len_r = qsl[r + 1] - qsl[r]
                if q_len_r <= 0:
                    continue
                kv_len_r = seq_lens_list[r]
                cached_r = kv_len_r - q_len_r
                if 0 <= cached_r < NUM_EXACT_SINKS:
                    blk0 = (
                        int(blk0_list[r])
                        if blk0_list is not None
                        else int(attn_metadata.block_table[r, 0].item())
                    )
                    ns = min(NUM_EXACT_SINKS, kv_len_r) - cached_r
                    if ns > 0:
                        if (
                            cached_r == 0
                            and kv_len_r < NUM_EXACT_SINKS
                            and not has_tail_active
                        ):
                            self._evict_sink_block(layer, blk0)
                        else:
                            sink_items.append((qsl[r], cached_r, ns, blk0))
            if sink_items:
                self._save_exact_sinks_batch(
                    layer,
                    sink_items,
                    key,
                    value,
                    kv_cache.shape[0],
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )

        all_first_chunk = all(
            seq_lens_list[r] == (qsl[r + 1] - qsl[r]) for r in range(num_reqs)
        )
        if (
            _HAS_FLASH_ATTN
            and self.fa_version is not None
            and self.sinks is None
            and (self.sliding_window is None or self.sliding_window <= 0)
            and all_first_chunk
            and D <= 256
        ):
            if not is_anchor_cache:
                self._update_prefill_tail(
                    layer, key, value, kv_cache, attn_metadata, qsl, seq_lens_list, R
                )
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        sw = self.sliding_window
        on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and (kv_cache.shape[1] % 16 == 0)
        )
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        sink_map: dict[int, int] | None = (
            getattr(layer, "_mkv_blk_to_sink_map", None) if layer is not None else None
        )
        t_bpt_pre = None if is_anchor_cache else getattr(attn_metadata, "tail_blk_table", None)
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (
                layer is not None
                and getattr(attn_metadata, "use_local_tail", False)
                and not is_anchor_cache
            )
            else None
        )

        # v4 Unified MTP / Speculative Verify Fast Path:
        # Single batched (B, q_len) _launch_splitk under AttentionCGSupport.UNIFORM_BATCH
        # with 2-page commit tail ring (zero Python per-req loop, never flushes draft tokens!).
        u_qlen = int(getattr(attn_metadata, "uniform_query_len", 0))
        if u_qlen == 0 and num_reqs > 0:
            q0 = qsl[1] - qsl[0]
            if 2 <= q0 <= 16 and all((qsl[r + 1] - qsl[r]) == q0 for r in range(num_reqs)):
                u_qlen = q0
        if (
            2 <= u_qlen <= 16
            and num_reqs > 0
            and N == num_reqs * u_qlen
            and all(seq_lens_list[r] > u_qlen for r in range(num_reqs))
        ):
            R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
            eff_ring_pages = max(2, tail_ring_pages) if getattr(attn_metadata, "has_spec_decode", False) else tail_ring_pages
            # In eager stock vLLM spec-verify, do_kv_cache_update already persisted candidate tokens
            # directly into kv_cache (so pages crossing boundaries are never lost when vLLM doesn't
            # invoke commit_accepted); bypass the tail ring during eager spec verify!
            use_verify_tail = (
                t_bpt_pre is not None
                and kv_cache.shape[1] >= tail_sub_blk
                and not (getattr(attn_metadata, "has_spec_decode", False) and not _is_graph_capturing(query.device))
            )
            if use_verify_tail:
                assert t_bpt_pre is not None
                manifold_tail_write_verify(
                    key=key.view(num_reqs, u_qlen, Hk, D),
                    value=value.view(num_reqs, u_qlen, Hk, D),
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[:num_reqs],
                    seq_lens=attn_metadata.seq_lens[:num_reqs],
                    R_v=R,
                    R_k=R_k,
                    tail_blk_table=t_bpt_pre[:num_reqs],
                    blk_to_sink=blk_to_sink,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
            out_b = manifold_paged_batched_verify_attention(
                query=query.view(num_reqs, u_qlen, Hq, D),
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs],
                seq_lens=attn_metadata.seq_lens[:num_reqs],
                R_mat=R,
                preset=self.preset,
                scale=self.scale,
                sliding_window=sw,
                sinks=self.sinks,
                max_seq_len=attn_metadata.max_seq_len,
                R_q_mat=R_q,
                exact_sink_k=sink_k,
                exact_sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                tail_blk_table=t_bpt_pre[:num_reqs] if use_verify_tail else None,
                tail_kv_buf=tail_kv_buf if use_verify_tail else None,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=eff_ring_pages,
                anchor_dc_slab=anchor_dc_slab,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
            )
            return out_b.reshape(N, Hq, D)

        output = torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)
        has_fa_varlen = (
            self.fa_version is not None
            and D <= 256
            and is_flash_attn_varlen_func_available()
            and flash_attn_varlen_func is not None
        )
        use_slab_fa_prefill = _is_scratch_prefill_enabled()
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R

        tail_updated: set[int] = set()
        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            kv_len = seq_lens_list[r]
            cached_len_r = kv_len - q_len
            meta_slab_r = int(getattr(attn_metadata, "dequant_slab_tokens", 0) or 0)
            slab_cap_r = resolve_dequant_slab_tokens(
                max_num_batched_tokens=(meta_slab_r if meta_slab_r > 0 else None),
                block_size=kv_cache.shape[1],
                num_kv_heads=Hk,
                head_size=D,
            )
            sw_fa_ok = (sw is None or sw <= 0) or (
                (kv_len - max(0, cached_len_r - int(sw) + 1)) <= slab_cap_r
            )

            if self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                out_r = (
                    F.scaled_dot_product_attention(
                        query[s:e].transpose(0, 1).unsqueeze(0),
                        key[s:e].transpose(0, 1).unsqueeze(0),
                        value[s:e].transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=(Hk < Hq),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(query.dtype)
                )
            elif can_triton and q_len <= 16 and q_len < kv_len:
                r_tbt = None
                if (
                    t_bpt_pre is not None
                    and r < t_bpt_pre.shape[0]
                    and kv_cache.shape[1] >= tail_sub_blk
                ):
                    self._update_prefill_tail(
                        layer,
                        key,
                        value,
                        kv_cache,
                        attn_metadata,
                        qsl,
                        seq_lens_list,
                        R,
                        req_indices=[r],
                    )
                    tail_updated.add(r)
                    r_tbt = t_bpt_pre[r : r + 1]
                out_r = manifold_paged_verify_attention(
                    query=query[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=self.sinks,
                    seq_len_tensor=attn_metadata.seq_lens[r : r + 1],
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_table=r_tbt,
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=tail_ring_pages,
                    anchor_dc_slab=anchor_dc_slab,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
            elif (
                can_triton
                and use_slab_fa_prefill
                and not _is_dual_band_active(carrier)
                and has_fa_varlen
                and self.sinks is None
                and sw_fa_ok
                and q_len < kv_len
            ):
                # Default fast Tensor-Core FlashAttention-2 bounded-slab chunk-and-merge!
                # Reuses ONE single shared flat slab (<= 16 MiB default, <= 32 MiB hard cap)
                # pre-reserved during `profile_run()`, with fused Triton online-softmax merge.
                slab_cap = slab_cap_r
                cached_len = cached_len_r
                win_start = (
                    max(0, cached_len - int(sw) + 1)
                    if (sw is not None and sw > 0)
                    else 0
                )
                eff_cached = cached_len - win_start
                eff_kv = eff_cached + q_len
                fa_win_kw: dict[str, Any] = (
                    {"window_size": (int(sw) - 1, 0)}
                    if (sw is not None and sw > 0)
                    else {}
                )
                r_sink_slot: int | None = None
                if sink_k is not None and sink_v is not None:
                    if sink_map is not None and blk0_list is not None:
                        r_sink_slot = sink_map.get(int(blk0_list[r]), -1)
                    elif blk_to_sink is None:
                        r_sink_slot = -1

                if prefill_rot is not None:
                    k_cur_bf16 = prefill_rot[0][s:e].to(torch.bfloat16)
                    v_cur_bf16 = prefill_rot[1][s:e].to(torch.bfloat16)
                else:
                    k_cur_bf16, v_cur_bf16 = _rotate_kv_pair(
                        key[s:e],
                        value[s:e],
                        R_k,
                        R,
                        torch.bfloat16,
                        absorbed_rv=absorbed_rv,
                    )

                R_q_bf16 = (
                    getattr(layer, "_mkv_R_q_bf16", None) if layer is not None else None
                )
                if R_q_bf16 is None:
                    R_q_bf16 = R_q.to(device=query.device, dtype=torch.bfloat16)
                q_rot = torch.matmul(query[s:e].to(torch.bfloat16), R_q_bf16)
                assert self.fa_version is not None
                cu_q_1 = _get_cu_seqlens_2(query.device, q_len)
                adc_for_unpack = anchor_dc_slab if is_anchor_cache else None

                if eff_kv <= slab_cap:
                    k_rot, v_rot = _get_scratch_kv(
                        query.device, eff_kv, Hk, D, max_slab_tokens=slab_cap
                    )
                    if eff_cached > 0:
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            kv_len=eff_cached,
                            head_dim=D,
                            preset=self.preset,
                            k_out=k_rot[:eff_cached],
                            v_out=v_rot[:eff_cached],
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            sink_slot=r_sink_slot,
                            start_pos=win_start,
                            anchor_dc_slab=adc_for_unpack,
                        )
                        if not is_anchor_cache:
                            self._overlay_bp_tail(
                                kv_cache,
                                attn_metadata,
                                r,
                                cached_len,
                                k_rot,
                                v_rot,
                                layer=layer,
                                slab_start=win_start,
                            )
                    k_rot[eff_cached:eff_kv].copy_(k_cur_bf16)
                    v_rot[eff_cached:eff_kv].copy_(v_cur_bf16)
                    cu_k_1 = _get_cu_seqlens_2(query.device, eff_kv)
                    out_rot = flash_attn_varlen_func(
                        q_rot,
                        k_rot,
                        v_rot,
                        max_seqlen_q=q_len,
                        cu_seqlens_q=cu_q_1,
                        max_seqlen_k=eff_kv,
                        cu_seqlens_k=cu_k_1,
                        softmax_scale=self.scale,
                        causal=True,
                        fa_version=self.fa_version,
                        **fa_win_kw,
                    )
                    if absorbed_rv:
                        out_r = out_rot.to(query.dtype)
                    else:
                        R_vT_bf16 = (
                            getattr(layer, "_mkv_R_vT_bf16", None)
                            if layer is not None
                            else None
                        )
                        if R_vT_bf16 is None:
                            R_vT_bf16 = R.to(
                                device=query.device, dtype=torch.bfloat16
                            ).T.contiguous()
                        out_r = torch.matmul(out_rot, R_vT_bf16).to(query.dtype)
                else:
                    # Multi-slab online-softmax chunk-and-merge with fused Triton LSE merge
                    # and last-remainder + current-chunk fusion!
                    out_rot_merged: torch.Tensor | None = None
                    try:
                        out_acc = torch.empty(
                            (q_len, Hq, D), device=query.device, dtype=torch.float32
                        )
                        lse_acc = torch.empty(
                            (q_len, Hq), device=query.device, dtype=torch.float32
                        )
                        first_slab = True
                        cur_merged = False

                        # 1. History slabs [s0, s1) strictly before query positions -> causal=False
                        #    When remaining history + current chunk fits in one slab, fuse them
                        #    into a single causal=True FlashAttention call!
                        for s0 in range(0, cached_len, slab_cap):
                            rem = cached_len - s0
                            if rem + q_len <= slab_cap:
                                tot_len = rem + q_len
                                k_slab, v_slab = _get_scratch_kv(
                                    query.device, tot_len, Hk, D, max_slab_tokens=slab_cap
                                )
                                manifold_unpack_paged_to_bf16(
                                    kv_cache=kv_cache,
                                    block_table_row=attn_metadata.block_table[r],
                                    kv_len=rem,
                                    head_dim=D,
                                    preset=self.preset,
                                    k_out=k_slab[:rem],
                                    v_out=v_slab[:rem],
                                    sink_k=sink_k,
                                    sink_v=sink_v,
                                    blk_to_sink=blk_to_sink,
                                    sink_slot=r_sink_slot,
                                    start_pos=s0,
                                    anchor_dc_slab=adc_for_unpack,
                                )
                                if not is_anchor_cache:
                                    self._overlay_bp_tail(
                                        kv_cache,
                                        attn_metadata,
                                        r,
                                        cached_len,
                                        k_slab[:rem],
                                        v_slab[:rem],
                                        layer=layer,
                                        slab_start=s0,
                                    )
                                k_slab[rem:tot_len].copy_(k_cur_bf16)
                                v_slab[rem:tot_len].copy_(v_cur_bf16)
                                fa_res = flash_attn_varlen_func(
                                    q_rot,
                                    k_slab,
                                    v_slab,
                                    max_seqlen_q=q_len,
                                    cu_seqlens_q=cu_q_1,
                                    max_seqlen_k=tot_len,
                                    cu_seqlens_k=_get_cu_seqlens_2(query.device, tot_len),
                                    softmax_scale=self.scale,
                                    causal=True,
                                    return_softmax_lse=True,
                                    fa_version=self.fa_version,
                                )
                                if not isinstance(fa_res, tuple) or len(fa_res) < 2:
                                    raise TypeError("flash_attn_varlen_func did not return LSE")
                                manifold_online_softmax_merge(
                                    out_acc, lse_acc, fa_res[0], fa_res[1], is_first=first_slab
                                )
                                first_slab = False
                                cur_merged = True
                                break

                            s1 = min(s0 + slab_cap, cached_len)
                            slen = s1 - s0
                            k_slab, v_slab = _get_scratch_kv(
                                query.device, slen, Hk, D, max_slab_tokens=slab_cap
                            )
                            manifold_unpack_paged_to_bf16(
                                kv_cache=kv_cache,
                                block_table_row=attn_metadata.block_table[r],
                                kv_len=slen,
                                head_dim=D,
                                preset=self.preset,
                                k_out=k_slab,
                                v_out=v_slab,
                                sink_k=sink_k,
                                sink_v=sink_v,
                                blk_to_sink=blk_to_sink,
                                sink_slot=r_sink_slot,
                                start_pos=s0,
                                anchor_dc_slab=adc_for_unpack,
                            )
                            if not is_anchor_cache:
                                self._overlay_bp_tail(
                                    kv_cache,
                                    attn_metadata,
                                    r,
                                    cached_len,
                                    k_slab,
                                    v_slab,
                                    layer=layer,
                                    slab_start=s0,
                                )
                            fa_res = flash_attn_varlen_func(
                                q_rot,
                                k_slab,
                                v_slab,
                                max_seqlen_q=q_len,
                                cu_seqlens_q=cu_q_1,
                                max_seqlen_k=slen,
                                cu_seqlens_k=_get_cu_seqlens_2(query.device, slen),
                                softmax_scale=self.scale,
                                causal=False,
                                return_softmax_lse=True,
                                fa_version=self.fa_version,
                            )
                            if not isinstance(fa_res, tuple) or len(fa_res) < 2:
                                raise TypeError("flash_attn_varlen_func did not return LSE")
                            manifold_online_softmax_merge(
                                out_acc, lse_acc, fa_res[0], fa_res[1], is_first=first_slab
                            )
                            first_slab = False

                        # 2. Current chunk [cached_len, kv_len) -> causal=True (unless already fused)
                        if not cur_merged:
                            fa_cur = flash_attn_varlen_func(
                                q_rot,
                                k_cur_bf16,
                                v_cur_bf16,
                                max_seqlen_q=q_len,
                                cu_seqlens_q=cu_q_1,
                                max_seqlen_k=q_len,
                                cu_seqlens_k=cu_q_1,
                                softmax_scale=self.scale,
                                causal=True,
                                return_softmax_lse=True,
                                fa_version=self.fa_version,
                            )
                            if not isinstance(fa_cur, tuple) or len(fa_cur) < 2:
                                raise TypeError("flash_attn_varlen_func did not return LSE")
                            manifold_online_softmax_merge(
                                out_acc, lse_acc, fa_cur[0], fa_cur[1], is_first=first_slab
                            )
                        out_rot_merged = out_acc
                    except (TypeError, RuntimeError):
                        out_rot_merged = None

                    if out_rot_merged is not None:
                        if absorbed_rv:
                            out_r = out_rot_merged.to(query.dtype)
                        else:
                            R_vT_bf16 = (
                                getattr(layer, "_mkv_R_vT_bf16", None)
                                if layer is not None
                                else None
                            )
                            if R_vT_bf16 is None:
                                R_vT_bf16 = R.to(
                                    device=query.device, dtype=torch.bfloat16
                                ).T.contiguous()
                            out_r = torch.matmul(
                                out_rot_merged.to(torch.bfloat16), R_vT_bf16
                            ).to(query.dtype)
                    else:
                        out_r = self._streaming_tiled_attention(
                            qr=query[s:e].float(),
                            kv_len=kv_len,
                            q_len=q_len,
                            k_source=None,
                            v_source=None,
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            R=R,
                            kv_chunk_tokens=slab_cap,
                            layer=layer,
                            attn_metadata=attn_metadata,
                            req_idx=r,
                            cur_k=key[s:e],
                            cur_v=value[s:e],
                            cur_rot=(k_cur_bf16, v_cur_bf16),
                        ).to(query.dtype)
            elif (
                can_triton
                and q_len < kv_len
            ):
                # Direct compressed-history prefill/append (zero BF16 HBM scratch unpack:
                # used when VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0, D>256 e.g. Gemma-4 D=512,
                # Dual-Band DC, attention sinks, or wide sliding windows).
                r_tbr = (
                    t_bpt_pre[r]
                    if (
                        t_bpt_pre is not None
                        and r < t_bpt_pre.shape[0]
                        and kv_cache.shape[1] >= tail_sub_blk
                    )
                    else None
                )
                if r_tbr is not None and getattr(attn_metadata, "use_local_tail", False):
                    prev_s = int(r_tbr[1].item()) if r_tbr.numel() > 1 else 0
                    r_tbr = r_tbr[1:2] if prev_s > 0 else r_tbr[0:1]
                cur_rot = (
                    (prefill_rot[0][s:e], prefill_rot[1][s:e])
                    if prefill_rot is not None
                    else None
                )
                out_r = manifold_paged_compressed_prefill_attention(
                    query=query[s:e],
                    key_cur=key[s:e],
                    value_cur=value[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=self.sinks,
                    R_q_mat=R_q,
                    R_k_mat=R_k,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_row=r_tbr,
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    anchor_dc_slab=anchor_dc_slab,
                    prefill_rot=cur_rot,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
            else:
                out_r = self._streaming_tiled_attention(
                    qr=query[s:e].float(),
                    kv_len=kv_len,
                    q_len=q_len,
                    k_source=(key[s:e] if q_len == kv_len else None),
                    v_source=(value[s:e] if q_len == kv_len else None),
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    R=R,
                    kv_chunk_tokens=int(
                        getattr(attn_metadata, "dequant_slab_tokens", _DEFAULT_DEQUANT_SLAB_TOKENS)
                    ),
                    layer=layer,
                    attn_metadata=attn_metadata,
                    req_idx=r,
                    cur_k=key[s:e],
                    cur_v=value[s:e],
                    cur_rot=(
                        (prefill_rot[0][s:e], prefill_rot[1][s:e])
                        if prefill_rot is not None
                        else None
                    ),
                ).to(query.dtype)
            output[s:e] = out_r

        if not is_anchor_cache:
            self._update_prefill_tail(
                layer,
                key,
                value,
                kv_cache,
                attn_metadata,
                qsl,
                seq_lens_list,
                R,
                skip_reqs=tail_updated,
            )
        return output


class Manifold2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_2b2b"]
    _preset_name: ClassVar[str | None] = "manifold_2b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_2b2b"


class ManifoldS4D2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_s4d_2b2b"]
    _preset_name: ClassVar[str | None] = "manifold_s4d_2b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_S4D_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_s4d_2b2b"


class Manifold3B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_3b2b"]
    _preset_name: ClassVar[str | None] = "manifold_3b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_3B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_3b2b"


class Manifold3B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_3b3b"]
    _preset_name: ClassVar[str | None] = "manifold_3b3b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_3B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_3b3b"


class Manifold4B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b2b"]
    _preset_name: ClassVar[str | None] = "manifold_4b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b2b"


class Manifold4BS4D2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b_s4d2b"]
    _preset_name: ClassVar[str | None] = "manifold_4b_s4d2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B_S4D2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b_s4d2b"


class Manifold4B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b3b"]
    _preset_name: ClassVar[str | None] = "manifold_4b3b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b3b"


class Manifold4B4BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b4b"]
    _preset_name: ClassVar[str | None] = "manifold_4b4b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B4B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b4b"


class Manifold5B4BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_5b4b_fp16"]
    _preset_name: ClassVar[str | None] = "manifold_5b4b_fp16"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_5B4B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_5b4b_fp16"


class Manifold5B5BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_5b5b_fp16"]
    _preset_name: ClassVar[str | None] = "manifold_5b5b_fp16"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_5B5B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_5b5b_fp16"


MANIFOLD_BACKEND_CLASSES: dict[str, type[ManifoldAttentionBackend]] = {
    "manifold_2b2b": Manifold2B2BBackend,
    "manifold_s4d_2b2b": ManifoldS4D2B2BBackend,
    "manifold_3b2b": Manifold3B2BBackend,
    "manifold_3b3b": Manifold3B3BBackend,
    "manifold_4b2b": Manifold4B2BBackend,
    "manifold_4b_s4d2b": Manifold4BS4D2BBackend,
    "manifold_4b3b": Manifold4B3BBackend,
    "manifold_4b4b": Manifold4B4BBackend,
    "manifold_5b4b_fp16": Manifold5B4BFP16Backend,
    "manifold_5b5b_fp16": Manifold5B5BFP16Backend,
}
