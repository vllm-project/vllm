# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import IntEnum, StrEnum, unique
from fractions import Fraction
from functools import cached_property
from itertools import product
from math import prod
from typing import TYPE_CHECKING, NamedTuple, Self

import torch

from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_layout import (
    _DIM_B,
    _DIM_L,
    _LAYER_DIM_C,
    _LAYER_DIM_H,
    _LAYER_DIM_N,
    KVCacheLayout,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager


# ds_mla layouts pack NoPE + RoPE + scales into one opaque per-token blob,
# so the page size is not derivable from head_size.
DS_MLA_STATE_CONTENT_BYTES = {"fp8_ds_mla": 656, "nvfp4_ds_mla": 352}


# ---------------------------------------------------------------------------
# KV cache quantization mode
# ---------------------------------------------------------------------------


@unique
class KVQuantMode(IntEnum):
    """KV cache quantization mode.

    Used by attention backends and kernels to dispatch quantization logic
    without string matching on `kv_cache_dtype`.
    """

    NONE = 0
    FP8_PER_TENSOR = 1  # per-tensor scales (current fp8 path)
    INT8_PER_TOKEN_HEAD = 2  # per-token-head dynamic scales for int8
    FP8_PER_TOKEN_HEAD = 3  # per-token-head dynamic scales for fp8
    INT4_PER_TOKEN_HEAD = 4  # packed 2×int4/byte, RHT + asymmetric zp
    NVFP4 = 5  # packed fp4 data + fp8 block scales
    # Hadamard-rotated Lloyd-Max quant, packed K+V per slot.
    TURBOQUANT_K8V4 = 6
    TURBOQUANT_4BIT_NC = 7
    TURBOQUANT_K3V4_NC = 8
    TURBOQUANT_3BIT_NC = 9
    NVFP4_DS_MLA = 10  # opaque-bytes NVFP4 DS-MLA layouts (FlashMLA sparse)
    ULTRAQUANT_4BIT = 11  # packed FP4 values + UE8M0 group scales
    # Hadamard-rotated Lloyd-Max codes, packed K+V per slot (ROCm).
    OCTAVE_K3V4 = 12
    OCTAVE_K3V3 = 13
    OCTAVE_K3V3_COMPACT = 14

    # Backend self-manages kernel dispatch. Reads as quantized but matches no
    # generic kernel mode (is_per_token_head / is_nvfp4 / is_turboquant all
    # False). Registered handlers return this when they own kernel selection
    # rather than reusing an upstream kernel path. See KVCacheDTypeHandler.
    CUSTOM = 15

    @property
    def is_per_token_head(self) -> bool:
        """True for any per-token-head quantization mode."""
        return self in (
            KVQuantMode.INT8_PER_TOKEN_HEAD,
            KVQuantMode.FP8_PER_TOKEN_HEAD,
            KVQuantMode.INT4_PER_TOKEN_HEAD,
        )

    @property
    def is_nvfp4(self) -> bool:
        """True for NVFP4 packed quantization mode."""
        return self == KVQuantMode.NVFP4

    @property
    def is_octave(self) -> bool:
        """True for any Octave quantization mode."""
        return self in (
            KVQuantMode.OCTAVE_K3V4,
            KVQuantMode.OCTAVE_K3V3,
            KVQuantMode.OCTAVE_K3V3_COMPACT,
        )

    @property
    def is_turboquant(self) -> bool:
        """True for any turboquant quantization mode."""
        return self in (
            KVQuantMode.TURBOQUANT_K8V4,
            KVQuantMode.TURBOQUANT_4BIT_NC,
            KVQuantMode.TURBOQUANT_K3V4_NC,
            KVQuantMode.TURBOQUANT_3BIT_NC,
        )

    @property
    def is_ultraquant(self) -> bool:
        """True for the UltraQuant 4-bit KV-cache format."""
        return self == KVQuantMode.ULTRAQUANT_4BIT


def get_kv_quant_mode(kv_cache_dtype: str) -> KVQuantMode:
    """Map a `kv_cache_dtype` string to a `KVQuantMode`."""
    from vllm.config.cache import get_kv_cache_dtype_handler

    handler = get_kv_cache_dtype_handler(kv_cache_dtype)
    if handler is not None:
        return handler.quant_mode()
    if kv_cache_dtype == "int4_per_token_head":
        return KVQuantMode.INT4_PER_TOKEN_HEAD
    if kv_cache_dtype == "int8_per_token_head":
        return KVQuantMode.INT8_PER_TOKEN_HEAD
    if kv_cache_dtype == "fp8_per_token_head":
        return KVQuantMode.FP8_PER_TOKEN_HEAD
    # Must precede the ``nvfp4`` prefix test below, which would otherwise match.
    if kv_cache_dtype == "nvfp4_ds_mla":
        # Page size is keyed on cache_dtype_str in the MLA specs, not
        # nvfp4_kv_cache_full_dim.
        return KVQuantMode.NVFP4_DS_MLA
    if kv_cache_dtype.startswith("nvfp4"):
        return KVQuantMode.NVFP4
    if isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("turboquant_"):
        return KVQuantMode[kv_cache_dtype.upper()]
    if isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("octave_"):
        return KVQuantMode[kv_cache_dtype.upper()]
    if kv_cache_dtype == "ultraquant_4bit":
        return KVQuantMode.ULTRAQUANT_4BIT
    if isinstance(kv_cache_dtype, str) and kv_cache_dtype.startswith("fp8"):
        return KVQuantMode.FP8_PER_TENSOR
    return KVQuantMode.NONE


def is_quantized_kv_cache(kv_cache_dtype: str) -> bool:
    return get_kv_quant_mode(kv_cache_dtype) != KVQuantMode.NONE


def kv_cache_uses_per_token_head_scales(kv_cache_dtype: str) -> bool:
    """Return True if *kv_cache_dtype* needs per-token-head scales."""
    return get_kv_quant_mode(kv_cache_dtype).is_per_token_head


class KVCacheSpecKind(StrEnum):
    FULL_ATTENTION = "full_attention"
    MLA_ATTENTION = "mla_attention"
    SLIDING_WINDOW = "sliding_window"
    SLIDING_WINDOW_MLA = "sliding_window_mla"
    MAMBA = "mamba"
    CHUNKED_LOCAL_ATTENTION = "chunked_local_attention"
    SINK_FULL_ATTENTION = "sink_full_attention"
    ENCODER_ONLY_ATTENTION = "encoder_only_attention"
    CROSS_ATTENTION = "cross_attention"
    UNKNOWN = "unknown"


class KVHeadSlotLayout(StrEnum):
    """How a backend packs KV heads into custom head slots."""

    OPAQUE = "opaque"  # The slots transfer together.
    HEAD_MAJOR = "head_major"  # [head, slot, N, C]
    SLOT_MAJOR = "slot_major"  # [slot, head, N, C]


class SparseCacheRole(StrEnum):
    SPARSE = "sparse"
    INDEXER = "indexer"


@dataclass(frozen=True, slots=True)
class ManagerConfig:
    """Allocation policy of a layer: the `SingleTypeKVCacheManager` that
    enforces it and that manager's `Params`. Layers whose configs compare
    equal may share a block table."""

    manager_cls: type[SingleTypeKVCacheManager]
    params: SingleTypeKVCacheManager.Params

    def __post_init__(self):
        assert isinstance(self.params, self.manager_cls.Params), (
            f"{self.manager_cls.__name__} takes {self.manager_cls.Params.__name__}, "
            f"got {type(self.params).__name__}"
        )
        hash(self.params)  # Params must be hashable (a frozen dataclass)

    def replace_params(self, **changes) -> ManagerConfig:
        return replace(self, params=replace(self.params, **changes))


@dataclass(frozen=True)
class KVCacheSpec:
    """A base class for specifying the KV cache format of one layer."""

    # number of tokens in a block
    block_size: int
    dcp_sharded: bool = field(default=False, kw_only=True)
    """Whether DCP shards this cache's token positions across ranks."""

    block_stride_alignment: int | MultipleOf | None = field(default=None, kw_only=True)
    """Required byte alignment between physical blocks, including packed layers.
    `MultipleOf(n)`: whole kernel blocks, when blocks are split into kernel
    blocks of up to `n` tokens."""

    tokens_per_state: int | Fraction = field(default=-1, kw_only=True)
    """Tokens covered by one stored state. Ints > 1 compress multiple tokens
    into one state (DSv4 sparse MLA); fractions < 1 store multiple states per
    token (Whisper block pooling: `Fraction(1, block_pool_size)`). Not
    positive: the states do not follow the tokens of a block."""

    page_size_padded: int | None = field(default=None, kw_only=True)
    """The page size in bytes, if larger than its content."""

    def __post_init__(self):
        alignment = self.block_stride_alignment
        if isinstance(alignment, int) and alignment <= 0:
            raise ValueError("block_stride_alignment must be positive")

    def get_block_stride_alignment(self) -> int:
        """Bytes the stride between physical blocks must be a multiple of."""
        from vllm.v1.attention.backend import MultipleOf

        alignment = self.block_stride_alignment
        if not isinstance(alignment, MultipleOf):
            return alignment or 1
        kernel_block_size = math.gcd(alignment.base, self.block_size)
        if kernel_block_size == self.block_size:
            return 1
        return self.copy_with_new_block_size(kernel_block_size).page_size_bytes

    @property
    def num_heads(self) -> int:
        raise NotImplementedError

    @property
    def state_content_size_bytes(self) -> int:
        raise NotImplementedError

    @property
    def unpadded_page_size_bytes(self) -> int:
        return self.num_heads * self.num_states * self.state_content_size_bytes

    @property
    def page_size_bytes(self) -> int:
        """The size of a page with `block_size` tokens in bytes."""
        if self.page_size_padded is not None:
            assert self.page_size_padded >= self.unpadded_page_size_bytes
            return self.page_size_padded
        return self.unpadded_page_size_bytes

    @property
    def real_page_size_bytes(self) -> int:
        """Alias of `unpadded_page_size_bytes`
        TODO(lucas): follow up with TPU backend to see if we can remove this property.
        """
        return self.unpadded_page_size_bytes

    @property
    def num_states(self) -> int:
        return self.get_num_kernel_states(self.block_size)

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        if self.tokens_per_state > 0:
            return kernel_block_size // self.tokens_per_state
        return 1

    def copy_with_new_block_size(self, block_size: int) -> Self:
        """Create a new KVCacheSpec from self but replacing the block size."""
        return replace(self, block_size=block_size)

    @property
    def uses_slot_mapping(self) -> bool:
        """Whether the worker computes a per-token slot mapping for this cache.
        A cache written at slots that already address its pages takes none."""
        return True

    @property
    def has_layer_views(self) -> bool:
        """Whether generic allocation creates per-layer cache views.

        Specs without a per-layer shape keep the raw backing tensor and lay it
        out themselves. They also have no attention module of their own, so
        they take no part in attention-backend or kernel-block selection.
        """
        return True

    def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
        """The parts of `cache` that are sharded across TP, by component name
        (`""` for a spec without components).

        `cache` is a rank's `[B, H, N, C]` page view of one layer, real or on
        the meta device. Dim 1 of each returned view is what TP shards: a rank
        holds a contiguous run of it, or a copy of all of it. Two ranks of
        different TP sizes each cut their own views into shards and pair them
        with `pair_shards`.
        """
        return {"": cache}


@dataclass(frozen=True, kw_only=True)
class ComponentSpec(KVCacheSpec):
    """A `[H, N, C]` block of bytes, sharded across TP by head: a rank holds a
    contiguous run of the heads of all ranks, or a copy of the one head."""

    num_heads: int = 1
    num_kernel_states: int = 1
    state_content_bytes: int
    max_tp_shards: int | None = None
    """Distinct shards this component splits into across TP; consecutive TP
    ranks hold replicas when TP exceeds this. None: not replicated."""

    def get_num_kernel_states(self, kernel_block_size: int) -> int:
        return self.num_kernel_states

    @property
    def state_content_size_bytes(self) -> int:
        return self.state_content_bytes


@dataclass(frozen=True)
class MultiComponentSpec(KVCacheSpec):
    """A page made of named components, each with its own spec.

    Planning and allocation see one page. `split` views its components, and
    TP transfers slice each component with its own spec. The components are
    back to back in the page: each is its own `[H, N, C]`, stored as the page
    stores its heads and states and aligned to `component_alignment`. For
    components K and V of a page with two states:

        | K state 0 | K state 1 | V state 0 | V state 1 |

    A subclass that packs its components another way overrides `split`.
    """

    component_specs: tuple[tuple[str, KVCacheSpec], ...] = field(
        default=(), kw_only=True
    )
    """The named components, unless a subclass derives `components`."""

    @property
    def components(self) -> dict[str, KVCacheSpec]:
        return dict(self.component_specs)

    @property
    def component_alignment(self) -> int:
        """Byte alignment of each component within the page."""
        return 1

    @property
    def num_heads(self) -> int:
        return 1

    @property
    def state_content_size_bytes(self) -> int:
        return sum(
            round_up(
                spec.num_heads * spec.num_states * spec.state_content_size_bytes,
                self.component_alignment,
            )
            for spec in self.components.values()
        )

    def split(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
        """Byte `[B, H, N, C]` views of the components of `cache`, a byte
        `[B, H, N, C]` page view of this spec."""
        assert cache.element_size() == 1, "split takes a byte page view"
        num_blocks, _, page_states, _ = cache.shape
        block_stride, head_stride, state_stride, _ = cache.stride()
        tokens = (
            page_states * self.tokens_per_state
            if self.tokens_per_state > 0
            else self.block_size
        )
        # Each component is a dense `[H, N, C]` at its offset in every block,
        # with its heads and states in the order the page stores its own.
        layout = (
            KVCacheLayout.LBHNC if head_stride >= state_stride else KVCacheLayout.LBNHC
        )
        views = {}
        offset = cache.storage_offset()
        for name, spec in self.components.items():
            _, heads, states, content = compute_layer_kv_cache_shape_bytes(
                spec, 1, tokens
            )
            _, *strides = compute_layout_strides(
                spec, 1, 1, layout, tokens, (None, block_stride, None, None, None)
            )
            views[name] = view = cache.as_strided(
                (num_blocks, heads, states, content), strides, offset
            )
            offset += round_up(view[0].numel(), self.component_alignment)
        return views

    def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each component's views, sliced by its own spec."""
        return {
            f"{name}/{sub}".rstrip("/"): view
            for (name, spec), part in zip(
                self.components.items(), self.split(cache).values(), strict=True
            )
            for sub, view in spec.slice_for_tp_transfer(part).items()
        }


def get_block_table_width(
    max_num_blocks: int,
    block_size: int,
    *,
    token_alignment: int | None = 128,
) -> int:
    """Return the width after optional alignment."""
    if token_alignment is not None:
        if token_alignment <= 0:
            raise ValueError("token_alignment must be positive")
        block_alignment = token_alignment // math.gcd(token_alignment, block_size)
        max_num_blocks = cdiv(max_num_blocks, block_alignment) * block_alignment
    return max_num_blocks


def group_kernel_blocks(cache: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """View a kernel-block-granular layer cache with manager blocks as dim 0.

    Kernel block splitting subdivides each manager block into uniformly strided
    kernel blocks, so grouping is a pure view: `(num_blocks * ratio, ...)`
    """
    if cache.shape[0] == num_blocks:
        return cache
    assert cache.shape[0] % num_blocks == 0
    return cache.unflatten(0, (num_blocks, -1))


def compute_layer_kv_cache_shape_bytes(
    spec: KVCacheSpec,
    num_blocks: int,
    kernel_block_size: int | None = None,
) -> tuple[int, ...]:
    """Return the 4D logical shape `(B, H, N, C)` where C is in bytes."""
    bs = kernel_block_size if kernel_block_size is not None else spec.block_size
    assert spec.block_size % bs == 0, (
        f"Kernel block size {bs} must divide KV cache block size {spec.block_size}."
    )
    blocks_per_page = spec.block_size // bs
    return (
        num_blocks * blocks_per_page,
        spec.num_heads,
        spec.get_num_kernel_states(bs),
        spec.state_content_size_bytes,
    )


def compute_layout_strides(
    spec: KVCacheSpec,
    num_blocks: int,
    num_layers: int,
    layout: KVCacheLayout,
    kernel_block_size: int | None = None,
    fixed_strides: tuple[int | None, ...] = (None,) * 5,
) -> tuple[int, ...]:
    """Byte strides in logical `[L, B, H, N, C]` axis order."""
    assert len(fixed_strides) == 5
    assert all(stride is None or stride > 0 for stride in fixed_strides)
    shape = (
        num_layers,
        *compute_layer_kv_cache_shape_bytes(spec, num_blocks, kernel_block_size),
    )
    order = layout.stride_order
    padded_page_size = getattr(spec, "page_size_padded", None)
    if padded_page_size is not None:
        blocks_per_page = shape[_DIM_B] // num_blocks
        assert padded_page_size % blocks_per_page == 0, (
            "Padded page size must divide into equal kernel pages."
        )
        padded_page_size //= blocks_per_page
        page_grid_end = max(order.index(_DIM_L), order.index(_DIM_B)) + 1
        page_grid_shape = tuple(shape[dim] for dim in order[:page_grid_end])
        assert prod(page_grid_shape) == num_layers * shape[_DIM_B], (
            "Page padding requires dimensions outside the page tail to be L, B, "
            f"or singleton; got {layout.name} with shape {shape}."
        )

    strides = [0] * 5
    current_stride = 1
    for physical_idx, dim in reversed(tuple(enumerate(order))):
        if padded_page_size is not None and physical_idx == page_grid_end - 1:
            current_stride = max(current_stride, padded_page_size)
            assert current_stride % padded_page_size == 0
        strides[dim] = fixed_strides[dim] or current_stride
        current_stride = strides[dim] * shape[dim]
    return tuple(strides)


def create_kv_cache_views(
    raw: torch.Tensor,
    spec: KVCacheSpec,
    num_blocks: int,
    layout: KVCacheLayout,
    kv_cache_tensor: KVCacheTensor,
    kernel_block_size: int | None = None,
) -> list[torch.Tensor]:
    """View a flat int8 buffer as one 4D `[B, H, N, C]` view per layer.

    Block `b` of layer `l` starts at the tensor offset plus its layer and
    block stride contributions.
    """
    num_layers = len(kv_cache_tensor.layers)
    layer_stride = kv_cache_tensor.layer_stride
    block_stride = kv_cache_tensor.block_stride
    shape_bytes = compute_layer_kv_cache_shape_bytes(
        spec, num_blocks, kernel_block_size
    )
    ratio = shape_bytes[0] // num_blocks
    if ratio > 1:
        # Distribute page padding evenly among the kernel blocks. Other
        # layers must not sit between consecutive pages of this layer.
        page_size = getattr(spec, "page_size_padded", None) or prod(
            compute_layer_kv_cache_shape_bytes(spec, 1)[1:]
        )
        if block_stride != page_size:
            raise ValueError(
                f"The resolved KV cache layout ({layout.name}) does not store "
                "blocks as contiguous pages (block stride "
                f"{block_stride} != page {page_size}), so a manager "
                f"block cannot be split into {ratio} kernel blocks of "
                f"{kernel_block_size} tokens. Reduce --block-size to "
                f"{kernel_block_size} or set VLLM_KV_CACHE_LAYOUT to a "
                "layer-compact layout (e.g. LBNHC)."
            )
        assert block_stride % ratio == 0, (
            f"Block stride {block_stride} must divide into {ratio} equal kernel blocks."
        )
        block_stride //= ratio

    logical_shape = (num_layers, *shape_bytes)
    strides = compute_layout_strides(
        spec,
        num_blocks,
        num_layers,
        layout,
        kernel_block_size,
        fixed_strides=(layer_stride, block_stride, None, None, None),
    )
    dtype = getattr(spec, "dtype", None)

    view_5d = torch.as_strided(
        raw,
        size=logical_shape,
        stride=strides,
        storage_offset=raw.storage_offset() + kv_cache_tensor.offset,
    )

    views = []
    for layer_idx in range(num_layers):
        cache_logical = view_5d[layer_idx]
        if dtype is not None:
            cache_logical = cache_logical.view(dtype)
        views.append(cache_logical)
    return views


@dataclass(frozen=True, kw_only=True)
class HiSparsePageSpec(KVCacheSpec):
    """Raw pages HiSparse lays out itself (hot and device caches)."""

    page_size: int

    @property
    def page_size_bytes(self) -> int:
        return self.page_size

    @property
    def has_layer_views(self) -> bool:
        return False


@dataclass(frozen=True, kw_only=True)
class HiSparseHotPageSpec(HiSparsePageSpec):
    """Hot-cache pages, which kernels read as flat rows."""

    def get_block_stride_alignment(self) -> int:
        from vllm.v1.attention.backend import MultipleOf

        row_bytes = self.page_size // self.block_size
        alignment = self.block_stride_alignment
        if isinstance(alignment, MultipleOf):
            return math.gcd(alignment.base, self.block_size) * row_bytes
        return math.lcm(row_bytes, alignment or 1)


def block_size_is_supported(
    supported_sizes: Sequence[Sequence[int | MultipleOf]],
    block_size: int,
) -> bool:
    """Check if `block_size` is accepted by every backend constraint list."""
    from vllm.v1.attention.backend import MultipleOf

    for sizes in supported_sizes:
        is_supported = False
        for supported_size in sizes:
            if isinstance(supported_size, int):
                if block_size == supported_size:
                    is_supported = True
            elif isinstance(supported_size, MultipleOf):
                if block_size % supported_size.base == 0:
                    is_supported = True
            else:
                raise ValueError(f"Unknown supported size: {supported_size}")
        if not is_supported:
            return False
    return True


def select_common_kernel_block_size(
    kv_manager_block_size: int,
    supported_sizes: Sequence[Sequence[int | MultipleOf]],
) -> int | None:
    """Select the largest kernel block size dividing `kv_manager_block_size`
    that every backend constraint list accepts, or `None` if none exists."""
    if block_size_is_supported(supported_sizes, kv_manager_block_size):
        return kv_manager_block_size

    # MultipleOf constraints also accept the manager size if they accept a
    # divisor; any remaining candidate must be an explicit int from a backend.
    candidates = {
        size
        for sizes in supported_sizes
        for size in sizes
        if isinstance(size, int) and kv_manager_block_size % size == 0
    }
    for size in sorted(candidates, reverse=True):
        if block_size_is_supported(supported_sizes, size):
            return size
    return None


@dataclass(frozen=True, kw_only=True)
class AttentionSpec(KVCacheSpec):
    dcp_sharded: bool = True
    max_tp_shards: int | None = None
    """Distinct shards this cache splits into across TP; TP ranks beyond this
    hold replicas. None: unknown, treated as not replicated."""
    num_kv_heads: int
    head_size: int
    dtype: torch.dtype
    head_size_v: int = None  # type: ignore[assignment]
    kv_quant_mode: KVQuantMode = KVQuantMode.NONE
    num_head_slots: int | None = None
    """H of the logical `[B, H, N, C]` page when packing diverges from one
    slot per KV head. None means one slot per KV head. Published by the backend.
    """
    state_content_bytes: int | None = None
    """C in bytes when packed; None means dense K/V content."""
    head_slot_layout: KVHeadSlotLayout = KVHeadSlotLayout.OPAQUE
    tokens_per_state: int | Fraction = 1
    cache_role: SparseCacheRole | None = None
    """Role in a sparse-attention index group; None for dense attention."""
    topk_buffer_width: int | None = None
    """Width of the model's sparse top-k indices buffer, including padding."""
    is_index_group_leader: bool = False
    supported_kernel_block_sizes: tuple[int | MultipleOf, ...] | int | None = None
    """Kernel block sizes accepted by the layer's attention backend, when known."""

    def __post_init__(self):
        super().__post_init__()
        if self.head_size_v is None:
            object.__setattr__(self, "head_size_v", self.head_size)
        if self.supported_kernel_block_sizes is not None:
            raw = (
                (self.supported_kernel_block_sizes,)
                if isinstance(self.supported_kernel_block_sizes, int)
                else self.supported_kernel_block_sizes
            )
            canonical = tuple(
                sorted(
                    set(raw),
                    key=lambda s: (0, s) if isinstance(s, int) else (1, s.base),
                )
            )
            object.__setattr__(self, "supported_kernel_block_sizes", canonical)

    @property
    def num_heads(self) -> int:
        if self.num_head_slots is not None:
            return self.num_head_slots
        return self.num_kv_heads

    # NOTE: KV-head placement across TP belongs to a GQA spec subclass; it
    # moves there (or goes away) with the spec split of RFC #42449 (#61452).
    def slice_for_tp_transfer(self, cache: torch.Tensor) -> dict[str, torch.Tensor]:
        """Expose KV heads on dim 1. Custom slots become [B, H, N, slots, C]."""
        if self.num_head_slots is None:
            return {"": cache}

        if self.head_slot_layout == KVHeadSlotLayout.SLOT_MAJOR:
            blocks, slots, states, _ = cache.shape
            cache = cache.view(blocks, slots, self.num_kv_heads, states, -1)
            cache = cache.movedim(_LAYER_DIM_H, _LAYER_DIM_C)
        else:
            by_head = self.head_slot_layout == KVHeadSlotLayout.HEAD_MAJOR
            heads = self.num_kv_heads if by_head else 1
            cache = cache.unflatten(_LAYER_DIM_H, (heads, -1))
            cache = cache.movedim(_LAYER_DIM_N, _LAYER_DIM_C)
        return {"": cache}

    @property
    def state_content_size_bytes(self) -> int:
        """Bytes per (head slot, stored state) cell of the page."""
        if self.state_content_bytes is not None:
            return self.state_content_bytes
        return (self.head_size + self.head_size_v) * get_dtype_size(self.dtype)


@dataclass(frozen=True, kw_only=True)
class MLAAttentionSpec(AttentionSpec):
    # TODO(Lucas/Chen): less hacky way to do this
    cache_dtype_str: str | None = None
    # DeepseekV4 only fields. Non-DeepseekV4 MLA models leave these at defaults.
    alignment: int | None = None  # Default to None for no padding.
    model_version: str | None = None
    # MLA stores a single latent vector per state; there is no separate V.
    head_size_v: int = 0

    def __post_init__(self):
        super().__post_init__()
        if self.alignment is not None:
            padded = round_up(self.real_page_size_bytes, self.alignment)
            if padded != self.real_page_size_bytes:
                object.__setattr__(self, "page_size_padded", padded)


@dataclass(frozen=True, kw_only=True)
class HiddenStateCacheSpec(MLAAttentionSpec):
    """Marker for hidden-state cache layers used by extract_hidden_states."""

    pass


@dataclass(frozen=True)
class MambaSpec(MultiComponentSpec):
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[torch.dtype, ...]
    mamba_type: MambaAttentionBackendEnum = MambaAttentionBackendEnum.MAMBA2
    # False: the state is sharded across TP ranks (e.g. GDN). True: every TP
    # rank holds the full state (e.g. the replicated PLE conv state).
    tp_replicated: bool = False

    @property
    def components(self) -> dict[str, KVCacheSpec]:
        """The states (e.g. conv, temporal) as the layer declared them, or
        else each whole, by index: sharded across TP in a way unknown here."""
        return super().components or {
            str(i): ComponentSpec(
                block_size=self.block_size,
                state_content_bytes=prod(shape) * get_dtype_size(dtype),
            )
            for i, (shape, dtype) in enumerate(zip(self.shapes, self.dtypes))
        }

    def split_states(self, cache: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """`[B, *shape]` views of the states (e.g. conv, temporal) of `cache`,
        a byte `[B, 1, 1, C]` page view of this spec."""
        return tuple(
            view.view(len(view), -1).view(dtype).view(-1, *shape)
            for view, shape, dtype in zip(
                self.split(cache).values(), self.shapes, self.dtypes, strict=True
            )
        )


def get_reusable_prefix_length(
    num_tokens: int,
    num_hash_lookahead_tokens: int,
    alignment_tokens: int = 1,
) -> int:
    """Bound prefix reuse by known tokens, reserving logits and hash lookahead.

    This does not establish that the corresponding KV has been computed or cached.
    """
    token_limit = max(0, num_tokens - max(1, num_hash_lookahead_tokens))
    return token_limit // alignment_tokens * alignment_tokens


def is_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_block_size: int,
    checkpoint_alignment: int | None,
) -> bool:
    """Whether a backend can export the checkpoint in this query."""
    if checkpoint_alignment is None:
        return False
    assert checkpoint_alignment > 0

    return (
        query_start % hash_block_size == 0
        and query_start + hash_block_size <= checkpoint_position
        and checkpoint_position < query_end
        and (checkpoint_position - query_start) % checkpoint_alignment == 0
    )


@dataclass(slots=True)
class KVCacheTensor:
    """A class for specifying how the workers should initialize the KV cache.

    Placement of a set of same-shaped layers in the KV cache allocation.
    Layer `layers[l]`'s page for block `b` starts at
    `offset + l * layer_stride + b * block_stride` bytes into the backing
    allocation of `size` bytes. Layer-outermost layouts give each layer a
    contiguous region (`layer_stride = page * num_blocks`,
    `block_stride = page`); block-outermost layouts make each block a
    block of all layers' pages (`layer_stride = page`, `block_stride` =
    the packed block). Tensors whose address ranges overlap
    alias the same bytes: cache groups overlay each other, which is sound
    because a block ID is owned by one group at a time.
    """

    size: int  # total size of the backing allocation in bytes
    layers: list[str]  # layer names in L order
    layer_stride: int
    block_stride: int
    offset: int = 0  # byte offset of layers[0]'s block 0
    host_resident: bool = False


class KVCacheGroupRole(StrEnum):
    DEFAULT = "default"
    HISPARSE_INDEXER = "hisparse_indexer"


@dataclass(frozen=True, slots=True)
class KVCacheLayerConfig:
    """What one layer needs from the KV cache: the manager that allocates its
    blocks, that manager's policy, and the layer's tensor layout."""

    manager_config: ManagerConfig
    spec: KVCacheSpec
    is_draft: bool = field(default=False, kw_only=True, compare=False)
    """Whether a draft model owns this layer; excluded from equality so it never
    affects grouping."""

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]:
        return self.manager_config.manager_cls

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        blocks = self.manager_cls.max_allocated_blocks_per_request(
            self.manager_config,
            self.spec.block_size,
            self.spec.dcp_sharded,
            vllm_config,
        )
        return blocks * self.spec.page_size_bytes


@dataclass(slots=True)
class KVCacheGroup:
    """Represents a group of model layers that share the same KV cache block table.
    These layers are regarded as one layer in the KV cache manager.
    """

    # The cache layout of each model layer in the group
    kv_cache_specs: dict[str, KVCacheSpec]
    # The allocation policy, which names the manager allocating the blocks
    manager_config: ManagerConfig
    # Tokens per block of the group's block table
    block_size: int
    # Whether DCP shards the group's token positions across ranks
    dcp_sharded: bool = False
    # Host groups use the dedicated HiSparse pool; others share the device pool.
    host_resident: bool = False
    # Whether this group is part of the externally transferable KV state.
    # Ephemeral accelerator-side replicas are rebuilt from their transferable
    # source group after a connector load.
    enable_kv_transfer: bool = True
    role: KVCacheGroupRole = KVCacheGroupRole.DEFAULT

    @classmethod
    def from_layers(
        cls,
        layer_configs: Mapping[str, KVCacheLayerConfig],
        **kwargs,
    ) -> KVCacheGroup:
        """A group of layers sharing a manager policy and block size."""
        first = next(iter(layer_configs.values()))
        assert all(
            lc.manager_config == first.manager_config
            and lc.spec.block_size == first.spec.block_size
            and lc.spec.dcp_sharded == first.spec.dcp_sharded
            for lc in layer_configs.values()
        ), "Layers in a KV cache group must share a manager policy and block size."
        return cls(
            {name: lc.spec for name, lc in layer_configs.items()},
            first.manager_config,
            first.spec.block_size,
            first.spec.dcp_sharded,
            **kwargs,
        )

    @property
    def layer_names(self) -> list[str]:
        return list(self.kv_cache_specs)

    def for_layers(self, layers: Container[str]) -> KVCacheGroup:
        """The group holding only those of its layers in `layers`."""
        return replace(
            self,
            kv_cache_specs={
                name: spec
                for name, spec in self.kv_cache_specs.items()
                if name in layers
            },
        )

    @property
    def page_size_bytes(self) -> int:
        """Bytes one block of the group occupies across all its layers."""
        return sum(spec.page_size_bytes for spec in self.kv_cache_specs.values())

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]:
        return self.manager_config.manager_cls

    @property
    def prefix_cacheable(self) -> bool:
        return self.manager_cls.prefix_cacheable(self.manager_config)

    @property
    def prefix_replay_tokens(self) -> int:
        return self.manager_cls.prefix_replay_tokens(self.manager_config)

    @property
    def sliding_window_reach(self) -> int:
        return self.manager_cls.sliding_window_reach(self.manager_config)

    @property
    def uses_slot_mapping(self) -> bool:
        return self.manager_cls.uses_slot_mapping and any(
            spec.uses_slot_mapping for spec in self.kv_cache_specs.values()
        )

    def max_allocated_blocks_per_request(self, vllm_config: VllmConfig) -> int:
        """Blocks one request at `max_model_len` holds in this group."""
        return self.manager_cls.max_allocated_blocks_per_request(
            self.manager_config, self.block_size, self.dcp_sharded, vllm_config
        )

    def max_num_blocks_per_req(
        self, vllm_config: VllmConfig, max_len: int | None = None
    ) -> int:
        """The row length of the worker-side block table for this group, sized
        for `max_len` tokens (default: `max_model_len`)."""
        if max_len is None:
            max_len = vllm_config.model_config.max_model_len
        return self.manager_cls.max_num_blocks_per_req(
            self.manager_config, self.block_size, self.dcp_sharded, vllm_config, max_len
        )

    def block_table_width(self, vllm_config: VllmConfig, max_len: int) -> int:
        """`max_num_blocks_per_req` (which accounts for DCP sharding: attention
        KV is sharded, recurrent state replicated) padded to the manager's
        block-table token alignment."""
        return get_block_table_width(
            self.max_num_blocks_per_req(vllm_config, max_len),
            self.block_size,
            token_alignment=self.manager_cls.block_table_token_alignment,
        )


class PrefixLookupGroup(NamedTuple):
    """KV cache groups looked up jointly for cache hits: they share a manager
    policy, block size and DCP sharding."""

    manager_config: ManagerConfig
    block_size: int
    group_ids: list[int]

    @property
    def manager_cls(self) -> type[SingleTypeKVCacheManager]:
        return self.manager_config.manager_cls


def prefix_lookup_groups(
    groups: Sequence[KVCacheGroup],
) -> list[PrefixLookupGroup]:
    """Partition the prefix-cacheable groups into joint cache-hit lookups."""
    lookups: dict[tuple, PrefixLookupGroup] = {}
    for i, g in enumerate(groups):
        if not g.prefix_cacheable:
            continue
        key = (g.manager_config, g.block_size, g.dcp_sharded)
        lookup = lookups.setdefault(
            key, PrefixLookupGroup(g.manager_config, g.block_size, [])
        )
        lookup.group_ids.append(i)
    return list(lookups.values())


@dataclass(frozen=True, slots=True)
class KVCacheStage:
    """The KV cache of one pipeline stage."""

    bytes_per_block: int
    """Bytes one block takes in the device KV cache of each worker of the
    stage: the size the engine core plans that worker's `num_blocks` with."""
    layers: frozenset[str]
    """The stage's layers."""


@dataclass
class KVCacheConfig:
    """The KV cache configuration of a model."""

    num_blocks: int
    """The number of KV cache blocks"""
    kv_cache_tensors: list[KVCacheTensor]
    """How should model runner initialize the KV cache tensors for each layer;
    empty on the scheduler"""
    kv_cache_groups: list[KVCacheGroup]
    """
    The kv cache groups of the model.
    For models with only one type of attention, there is only one group that
    contains all layers.
    For models with multiple types of attention, there will be multiple groups,
    see `_get_kv_cache_groups_uniform_page_size` for more details.
    """
    prefix_cache_retention_interval: int | None = None
    """Resolved retention policy for local prefix-cache checkpoints."""
    kv_cache_layout: str | None = None
    """The KV cache layout resolved by the engine core, adopted by all workers."""
    hash_block_size: int | None = None
    """Tokens per prefix-cache block hash, resolved by the engine core."""
    cache_hit_alignment_tokens: int | None = None
    """Token granularity of prefix-cache hits, resolved by the engine core."""
    hisparse_host_num_blocks: int | None = None
    """Capacity of the dedicated HiSparse host-block manager, when enabled."""

    hisparse_host_block_stride: int | None = None
    """Physical bytes between consecutive HiSparse host blocks."""

    hisparse_shared_host_pool: bool = False
    """Whether local TP ranks share one physical HiSparse host pool."""

    kv_tp_replicas: int = 1
    """Consecutive TP ranks holding identical KV for every layer (1: none)."""

    global_kv_cache_groups: tuple[KVCacheGroup, ...] = field(default=(), repr=False)
    """The kv cache groups of the whole model, holding the layers of every
    pipeline stage; set by planning."""

    pipeline_stages: tuple[KVCacheStage, ...] = ()
    """The KV cache of every pipeline stage, by PP rank, set by planning so that
    both halves of a KV connector see every stage."""

    needs_kv_cache_zeroing: bool = False
    """Whether newly allocated attention blocks must be zeroed before use,
    resolved by planning across every pipeline stage."""

    def stage_groups(self, layers: Container[str]) -> list[KVCacheGroup]:
        """The whole model's kv cache groups, each holding only those of its
        layers in `layers` (a pipeline stage's)."""
        return [group.for_layers(layers) for group in self.global_kv_cache_groups]

    @property
    def max_stage_bytes_per_block(self) -> int:
        """Bytes per block of the pipeline stage with the largest blocks."""
        return max(stage.bytes_per_block for stage in self.pipeline_stages)

    @cached_property
    def transfer_group_ids(self) -> tuple[int, ...]:
        """IDs of cache groups that participate in external KV transfer."""
        return tuple(
            group_id
            for group_id, group in enumerate(self.kv_cache_groups)
            if group.enable_kv_transfer
        )

    @cached_property
    def prefix_cacheable_group_ids(self) -> tuple[int, ...]:
        """IDs of transferable groups eligible for hash-addressed stores."""
        return tuple(
            group_id
            for group_id in self.transfer_group_ids
            if self.kv_cache_groups[group_id].prefix_cacheable
        )

    @cached_property
    def prefix_cacheable_groups(self) -> tuple[KVCacheGroup, ...]:
        """Transferable groups eligible for hash-addressed stores."""
        return tuple(
            self.kv_cache_groups[group_id]
            for group_id in self.prefix_cacheable_group_ids
        )

    @cached_property
    def transfer_groups(self) -> tuple[KVCacheGroup, ...]:
        """Cache groups that participate in external KV transfer."""
        return tuple(
            self.kv_cache_groups[group_id] for group_id in self.transfer_group_ids
        )

    @cached_property
    def transfer_group_index_by_layer(self) -> dict[str, int]:
        """Transfer-group tuple index for each participating layer."""
        return {
            layer_name: group_index
            for group_index, group in enumerate(self.transfer_groups)
            for layer_name in group.layer_names
        }

    def select_transfer_block_ids(
        self, block_ids: Sequence[list[int]]
    ) -> tuple[list[int], ...]:
        """Select block IDs for externally transferable cache groups."""
        if len(block_ids) != len(self.kv_cache_groups):
            raise ValueError(
                f"Expected {len(self.kv_cache_groups)} KV cache groups, "
                f"got {len(block_ids)}."
            )
        return tuple(block_ids[group_id] for group_id in self.transfer_group_ids)

    @property
    def host_group_ids(self) -> tuple[int, ...]:
        return tuple(
            group_id
            for group_id, group in enumerate(self.kv_cache_groups)
            if group.host_resident
        )

    @cached_property
    def block_pool_ids(self) -> tuple[int, ...]:
        """Block pool each cache group indexes; pool 0 holds `num_blocks`.

        Block IDs are unique within a pool, not across pools.
        """
        return tuple(int(group.host_resident) for group in self.kv_cache_groups)

    def pool_num_blocks(self, pool_id: int) -> int:
        """Number of blocks in pool `pool_id`, null block included."""
        if pool_id == 0:
            return self.num_blocks
        assert self.hisparse_host_num_blocks is not None
        return self.hisparse_host_num_blocks

    def num_blocks_per_group(self, pool0_num_blocks: int) -> tuple[int, ...]:
        """Blocks addressable by each cache group: its pool's size, with pool 0
        limited to `pool0_num_blocks`."""
        return tuple(
            pool0_num_blocks if pool_id == 0 else self.pool_num_blocks(pool_id)
            for pool_id in self.block_pool_ids
        )

    def num_blocks_of(self, tensor: KVCacheTensor) -> int:
        """Number of blocks addressable by the pool backing `tensor`."""
        return self.pool_num_blocks(int(tensor.host_resident))

    @cached_property
    def group_id_by_layer(self) -> dict[str, int]:
        """Cache group index for each layer in `kv_cache_groups`."""
        return {
            layer_name: group_id
            for group_id, group in enumerate(self.kv_cache_groups)
            for layer_name in group.kv_cache_specs
        }

    def layer_spans(
        self, layout: KVCacheLayout
    ) -> dict[str, tuple[KVCacheBlockSpan, ...]]:
        """Per-layer `KVCacheMemory.layer_spans` for memory allocated with this
        config's block counts, using the same strides as `create_kv_cache_views`.

        Connectors should read `kv_caches.memory.layer_spans` rather than
        calling this on their `KVCacheConfig`, which `ExtensibleKVCache` may
        have rewritten for committed storages.
        """
        spans: dict[str, tuple[KVCacheBlockSpan, ...]] = {}
        for tensor in self.kv_cache_tensors:
            first_layer = tensor.layers[0]
            group_id = self.group_id_by_layer[first_layer]
            spec = self.kv_cache_groups[group_id].kv_cache_specs[first_layer]
            pool = self.block_pool_ids[group_id]
            page_spans = _page_byte_spans(
                spec, self.num_blocks_of(tensor), layout, tensor
            )
            stride = tensor.block_stride
            for layer_idx, layer_name in enumerate(tensor.layers):
                start = tensor.offset + layer_idx * tensor.layer_stride
                spans[layer_name] = tuple(
                    KVCacheBlockSpan(pool, start + offset, stride, length)
                    for offset, length in page_spans
                )
        return spans

    def segments(self, layout: KVCacheLayout) -> tuple[KVCacheBlockSpan, ...]:
        """Disjoint whole-slot segments (`length == block_stride`) tiling each
        pool's allocation, ordered by `(pool, offset)`.

        Each segment is one contiguous `[num_blocks, block_stride]` array of
        whole block slots (the unit of VMM growth and whole-pool block copies):

        - Block-outermost (`BLHNC`, `BLNHC`, `BHLNC`): 1 segment at offset 0
          holding all layers packed inside each block slot.
        - Layer-outermost (`LBNHC`, `LBHNC`): 1 segment per layer (shared by
          overlaid cache groups).
        - Head-split (`LHBNC`): 1 segment per `(layer, head)`.

        Connectors should read `kv_caches.memory.segments` rather than calling
        this on their `KVCacheConfig`.
        """
        spans_by_layer = self.layer_spans(layout)
        segs: set[KVCacheBlockSpan] = set()
        for tensor in self.kv_cache_tensors:
            stride = tensor.block_stride
            # Block-outermost tensors (including HiSparse's device pool, while
            # its host pool is layer-outermost) pack layers inside one segment
            # starting at offset 0; otherwise each layer span starts its own.
            in_block = stride > tensor.layer_stride
            for layer_name in tensor.layers:
                segs.update(
                    span._replace(offset=0 if in_block else span.offset, length=stride)
                    for span in spans_by_layer[layer_name]
                )
        return tuple(sorted(segs))

    @property
    def has_mamba_layers(self) -> bool:
        return any(
            isinstance(spec, MambaSpec)
            for group in self.kv_cache_groups
            for spec in group.kv_cache_specs.values()
        )

    @property
    def has_mixed_precision_kv_cache(self) -> bool:
        """Whether device attention caches use more than one precision."""
        kv_cache_precisions: set[tuple[torch.dtype, KVQuantMode]] = set()
        for group in self.kv_cache_groups:
            if group.host_resident:
                continue
            kv_cache_precisions.update(
                (spec.dtype, spec.kv_quant_mode)
                for spec in group.kv_cache_specs.values()
                if isinstance(spec, AttentionSpec)
            )
        return len(kv_cache_precisions) > 1


class KVCacheBlockSpan(NamedTuple):
    """Per-block byte span in block pool `pool`: for each block `b`, `length`
    bytes starting at `offset + b * block_stride` from the pool's base tensor.
    All offsets, strides and lengths are in bytes, with `length <= block_stride`.
    """

    pool: int
    offset: int
    block_stride: int
    length: int


def _page_byte_spans(
    spec: KVCacheSpec, num_blocks: int, layout: KVCacheLayout, tensor: KVCacheTensor
) -> list[tuple[int, int]]:
    """`(offset, length)` in bytes of each contiguous byte span making up one
    layer's page for block 0, relative to the start of that layer's block 0.

    Examples:
    - `LBNHC`, `LBHNC`, `BLHNC`, `BLNHC`: `(H, N, C)` are adjacent, so a page
      is one span `[(0, spec.page_size_bytes)]` (page padding included).
    - `LHBNC` (e.g. `H=4`, `num_blocks=16`, 2 KiB per head-block): `H` sits
      outside `B`, so heads are `16 * 2 KiB = 32 KiB` apart ->
      `[(0, 2048), (32768, 2048), (65536, 2048), (98304, 2048)]`.
    - `BHLNC` (`H > 1`, `L > 1`): `H` sits outside `L`, so heads are separated
      by other layers' pages -> `H` spans, one per head.

    """
    if not spec.has_layer_views:
        return [(0, spec.page_size_bytes)]
    _, _, *page_strides = compute_layout_strides(
        spec,
        num_blocks,
        len(tensor.layers),
        layout,
        fixed_strides=(tensor.layer_stride, tensor.block_stride, None, None, None),
    )
    page_shape = compute_layer_kv_cache_shape_bytes(spec, num_blocks)[1:]
    span_length, outer_offsets = 1, []
    for stride, size in sorted(zip(page_strides, page_shape)):
        if size == 1:
            continue
        # Bound by `block_stride` so LHBNC with `num_blocks == 1` does not
        # merge separate head segments into one span exceeding its block slot.
        if stride == span_length and span_length * size <= tensor.block_stride:
            span_length *= size
        else:
            outer_offsets.append(range(0, size * stride, stride))
    if not outer_offsets:
        return [(0, spec.page_size_bytes)]
    return sorted((sum(offsets), span_length) for offsets in product(*outer_offsets))


@dataclass(frozen=True, eq=False)
class KVCacheMemory:
    """The backing memory of a worker's KV cache and where each layer's pages
    live in it. Addresses stay fixed until shutdown, across sleep and wake-up."""

    base_tensors: tuple[torch.Tensor, ...]
    """Each block pool's byte-addressable base tensor, by pool ID: span offsets
    count from byte 0 of this tensor. May span uncommitted virtual addresses
    (under `ExtensibleKVCache`) or be a sub-slice of a larger pinned allocation
    (under HiSparse); use `registration_tensors` for transport registration."""

    registration_tensors: tuple[tuple[torch.Tensor, ...], ...]
    """Each block pool's contiguous, physically backed tensors, by pool ID: what
    a transport registers (one memory region each). Together they cover every
    live block of the pool."""

    segments: tuple[KVCacheBlockSpan, ...]
    """Whole block slots (`length == block_stride`) partitioning each pool into
    disjoint contiguous `[num_blocks, block_stride]` arrays, ordered by
    `(pool, offset)`:

    - `BLHNC` / `BLNHC` / `BHLNC`: 1 segment covering all packed layers.
    - `LBNHC` / `LBHNC`: 1 segment per layer (shared across overlaid groups).
    - `LHBNC`: 1 segment per `(layer, head)`.

    This is the unit of VMM growth (`ExtensibleKVCache`) and whole-pool block
    copies (`SimpleCPUOffload`, packed `OffloadingConnector`)."""

    layer_spans: dict[str, tuple[KVCacheBlockSpan, ...]]
    """Each layer's page as one `KVCacheBlockSpan` per contiguous byte span:
    one unless the layout separates heads (`LHBNC`, `BHLNC`). A padded page is
    one span, padding included. Layers sharing another layer's KV are absent."""

    def address(self, span: KVCacheBlockSpan) -> int:
        """Byte address of block 0 of `span`."""
        return self.base_tensors[span.pool].data_ptr() + span.offset

    def span_view(self, span: KVCacheBlockSpan, num_blocks: int) -> torch.Tensor:
        """The first `num_blocks` blocks of `span` as a `[num_blocks, length]`
        int8 tensor (`num_blocks` at most the pool's block count). Its storage
        is `base_tensors[span.pool]`, which under `ExtensibleKVCache` includes
        uncommitted virtual addresses: access only these blocks, and register
        `registration_tensors` rather than this storage."""
        base = self.base_tensors[span.pool].view(torch.int8)
        return base.as_strided(
            (num_blocks, span.length),
            (span.block_stride, 1),
            base.storage_offset() + span.offset,
        )


class KVCacheViews(dict[str, torch.Tensor]):
    """A worker's per-layer `[B, H, N, C]` KV cache views by layer name, the
    memory they view, and the kernel block sizes they are viewed with. Core
    builds and changes it; connectors only read it. `dict(kv_caches)`, `copy()`
    and `|` return plain dicts without `memory` and `kernel_block_sizes`."""

    def __init__(
        self,
        views: Mapping[str, torch.Tensor],
        memory: KVCacheMemory,
        kernel_block_sizes: tuple[int, ...],
    ):
        super().__init__(views)
        self.memory = memory
        self.kernel_block_sizes = kernel_block_sizes
        """Tokens per kernel block of each cache group: a page of the group
        splits into `block_size // kernel_block_size` equal kernel pages."""

    def clear(self) -> None:
        """Drop this mapping's references to the views and to the memory's
        tensors; references held elsewhere keep them alive."""
        super().clear()
        self.memory = replace(self.memory, base_tensors=(), registration_tensors=())
