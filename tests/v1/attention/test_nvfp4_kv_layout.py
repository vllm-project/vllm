# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for NVFP4 KV-cache layout and stride contracts (#61225)."""

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import (
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferImpl,
    NVFP4AttentionSpec,
    _nvfp4_kv_views,
)
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheTensor,
    KVQuantMode,
    compute_layout_strides,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


def _byte_span(t: torch.Tensor) -> tuple[int, int]:
    """Return [min_offset, max_offset] byte interval accessed by tensor view `t`."""
    offset = int(t.storage_offset())
    if t.numel() == 0:
        return (offset, offset)
    lo = offset * t.element_size()
    hi = (
        lo
        + sum((int(s) - 1) * int(st) for s, st in zip(t.shape, t.stride()))
        * t.element_size()
    )
    return (lo, hi + t.element_size())


def _make_nvfp4_layer_views(
    layout: KVCacheLayout,
    *,
    num_layers: int = 2,
    num_blocks: int = 4,
    num_kv_heads: int = 4,
    block_size: int = 16,
    head_size: int = 128,
    page_size_padded: int | None = None,
) -> tuple[list[torch.Tensor], NVFP4AttentionSpec]:
    base_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.NVFP4,
        page_size_padded=page_size_padded,
    )
    spec = FlashInferBackend.customize_spec(base_spec)
    assert isinstance(spec, NVFP4AttentionSpec)
    strides = compute_layout_strides(spec, num_blocks, num_layers, layout)
    layer_stride, block_stride = strides[0], strides[1]
    total_bytes = max(
        layer_stride * num_layers,
        block_stride * num_blocks,
    )
    # Allocate full backing buffer matching layout geometry.
    raw = torch.zeros(total_bytes, dtype=torch.uint8)
    tensor_desc = KVCacheTensor(
        size=total_bytes,
        layers=[f"layer.{i}" for i in range(num_layers)],
        layer_stride=layer_stride,
        block_stride=block_stride,
        offset=0,
    )
    views = create_kv_cache_views(raw, spec, num_blocks, layout, tensor_desc)
    return views, spec


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize("num_kv_heads", [1, 4])
@pytest.mark.parametrize("transposed", [False, True])
def test_nvfp4_split_data_scale_rejects_interleaved_token_major(
    layout: KVCacheLayout, num_kv_heads: int, transposed: bool
) -> None:
    """Interleaved K/V token-major views (LBNHC/BLNHC) must fail fast instead of
    silently aliasing K scales onto V data."""
    views, _ = _make_nvfp4_layer_views(layout, num_kv_heads=num_kv_heads)
    kv_cache = views[1]  # non-zero storage_offset
    if transposed:
        k_cache, v_cache = kv_cache.transpose(1, 2).split(num_kv_heads, dim=-2)
    else:
        k_cache, v_cache = kv_cache.split(num_kv_heads, dim=1)

    with pytest.raises(ValueError, match="side-contiguous"):
        nvfp4_split_data_scale(k_cache)
    with pytest.raises(ValueError, match="side-contiguous"):
        nvfp4_split_data_scale(v_cache)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.BLHNC])
@pytest.mark.parametrize("num_kv_heads", [1, 4])
@pytest.mark.parametrize("num_blocks", [1, 4])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("transposed", [False, True])
def test_nvfp4_split_data_scale_valid_head_major_zero_copy_and_disjoint(
    layout: KVCacheLayout,
    num_kv_heads: int,
    num_blocks: int,
    padded: bool,
    transposed: bool,
) -> None:
    """Head-major views (with storage offsets, BLHNC block strides, page padding,
    and singleton dims) split zero-copy into disjoint K/V data+scale regions."""
    head_size = 128
    block_size = 16
    full_dim = nvfp4_kv_cache_full_dim(head_size)
    raw_page_bytes = 2 * num_kv_heads * block_size * full_dim
    page_size_padded = raw_page_bytes + 256 if padded else None

    views, _ = _make_nvfp4_layer_views(
        layout,
        num_layers=2,
        num_blocks=num_blocks,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        page_size_padded=page_size_padded,
    )
    for layer_idx, kv_cache in enumerate(views):
        if layer_idx > 0:
            assert kv_cache.storage_offset() > 0
        if transposed:
            k_cache, v_cache = kv_cache.transpose(1, 2).split(num_kv_heads, dim=-2)
        else:
            k_cache, v_cache = kv_cache.split(num_kv_heads, dim=1)

        k_data, k_scale = nvfp4_split_data_scale(k_cache)
        v_data, v_scale = nvfp4_split_data_scale(v_cache)

        # Zero-copy: all views share the underlying storage.
        base_ptr = kv_cache.untyped_storage().data_ptr()
        for view in (k_data, k_scale, v_data, v_scale):
            assert view.untyped_storage().data_ptr() == base_ptr

        # Verify page 0 components occupy strictly disjoint byte ranges.
        spans = sorted(_byte_span(v[0]) for v in (k_data, k_scale, v_data, v_scale))
        for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
            assert prev_end <= next_start, f"Overlapping NVFP4 spans: {spans}"


def test_nvfp4_split_data_scale_singleton_dim_canonicalized_stride() -> None:
    """Singleton dims (H=1 or N=1) with non-multiple canonicalized stride=1 must
    produce valid non-zero output strides instead of floor-dividing to 0."""
    head_size = 128
    full_dim = nvfp4_kv_cache_full_dim(head_size)
    block_size = 16
    raw = torch.zeros(2, block_size * full_dim * 2, dtype=torch.uint8)
    # Valid side-contiguous H=1 view with singleton stride(1) == 1 (as from
    # squeeze/unsqueeze or canonicalization), non-zero offset=64.
    kv_side = torch.as_strided(
        raw,
        size=(2, 1, block_size, full_dim),
        stride=(raw.stride(0), 1, full_dim, 1),
        storage_offset=64,
    )
    data, scale = nvfp4_split_data_scale(kv_side)
    assert data.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    assert data.stride() == (raw.stride(0), block_size * 64, 64, 1)
    assert scale.stride() == (raw.stride(0), block_size * 8, 8, 1)
    assert data.storage_offset() == 64
    assert scale.storage_offset() == 64 + block_size * 64


def test_nvfp4_split_data_scale_side_contiguous_nhd_and_bad_block_stride() -> None:
    """Side-contiguous NHD (as in kv_cache_factory_flashinfer) stays accepted,
    while overlapping block_stride < side_bytes is rejected."""
    head_size = 128
    full_dim = nvfp4_kv_cache_full_dim(head_size)
    num_blocks, block_size, num_heads = 3, 16, 4
    side_bytes = block_size * num_heads * full_dim

    # Valid side-contiguous NHD: (B, 2, N, H, full_dim) -> kv[:, 0], kv[:, 1]
    kv = torch.zeros(num_blocks, 2, block_size, num_heads, full_dim, dtype=torch.uint8)
    k_side, v_side = kv[:, 0], kv[:, 1]
    kd, ks = nvfp4_split_data_scale(k_side)
    vd, vs = nvfp4_split_data_scale(v_side)
    assert kd.stride() == (kv.stride(0), num_heads * 64, 64, 1)
    assert ks.stride() == (kv.stride(0), num_heads * 8, 8, 1)
    assert _byte_span(kd[0])[1] == _byte_span(ks[0])[0]
    assert _byte_span(ks[0])[1] == _byte_span(vd[0])[0]

    # Overlapping block_stride < side_bytes with B > 1 must be rejected.
    bad_block_stride = torch.as_strided(
        kv.view(-1),
        size=(num_blocks, block_size, num_heads, full_dim),
        stride=(side_bytes - full_dim, num_heads * full_dim, full_dim, 1),
    )
    with pytest.raises(ValueError, match="block stride"):
        nvfp4_split_data_scale(bad_block_stride)


@pytest.mark.parametrize(
    "layout",
    [
        KVCacheLayout.LBHNC,
        KVCacheLayout.BLHNC,
        KVCacheLayout.LBNHC,
        KVCacheLayout.BLNHC,
    ],
)
@pytest.mark.parametrize("num_kv_heads", [1, 4])
@pytest.mark.parametrize("padded", [False, True])
def test_nvfp4_fa2_views_preserve_both_nhd_and_hnd_zero_copy(
    layout: KVCacheLayout, num_kv_heads: int, padded: bool
) -> None:
    """FA2 NVFP4 path (`_nvfp4_kv_views`) supports both NHD and HND layouts with
    storage offsets, BL* block strides, and page padding without copying."""
    head_size = 128
    block_size = 16
    full_dim = nvfp4_kv_cache_full_dim(head_size)
    raw_page_bytes = 2 * num_kv_heads * block_size * full_dim
    page_size_padded = raw_page_bytes + 128 if padded else None

    views, _ = _make_nvfp4_layer_views(
        layout,
        num_layers=2,
        num_blocks=3,
        num_kv_heads=num_kv_heads,
        block_size=block_size,
        head_size=head_size,
        page_size_padded=page_size_padded,
    )
    expected_fi_layout = (
        "HND" if layout in (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC) else "NHD"
    )
    for kv_cache in views:
        (kd, vd), (ks, vs), fi_layout = _nvfp4_kv_views(
            kv_cache, num_kv_heads, head_size
        )
        assert fi_layout == expected_fi_layout
        base_ptr = kv_cache.untyped_storage().data_ptr()
        for view in (kd, vd, ks, vs):
            assert view.untyped_storage().data_ptr() == base_ptr
        spans = sorted(_byte_span(v[0]) for v in (kd, ks, vd, vs))
        for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
            assert prev_end <= next_start


def _patch_capability(monkeypatch, capability: tuple[int, int]) -> None:
    cap = DeviceCapability(*capability)
    monkeypatch.setattr(
        current_platform, "get_device_capability", lambda device_id=0: cap
    )
    monkeypatch.setattr(
        current_platform,
        "is_device_capability_family",
        lambda family, device_id=0: cap.major * 10 == family,
    )


@pytest.mark.parametrize("cache_dtype", ["nvfp4", "nvfp4_4over6"])
@pytest.mark.parametrize(
    "capability", [(8, 0), (8, 6), (8, 9), (9, 0), (12, 0), (12, 1)]
)
def test_flashinfer_supported_layouts_preserves_fa2_nhd_and_hnd(
    monkeypatch, cache_dtype: str, capability: tuple[int, int]
) -> None:
    """On SM8x/SM90/SM12x where FA2 handles NVFP4, both NHD and HND remain allowed
    and real FlashInferImpl selects the nvfp4_fa2 execution path."""
    _patch_capability(monkeypatch, capability)
    vllm_config = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))
    with set_current_vllm_config(vllm_config):
        layouts = FlashInferBackend.supported_kv_cache_layouts()
        impl = FlashInferImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=cache_dtype,
        )
    assert impl.nvfp4_fa2 is True
    assert impl.nvfp4_trtllm is False
    assert KVCacheLayout.LBNHC in layouts
    assert KVCacheLayout.LBHNC in layouts
    assert KVCacheLayout.BLNHC in layouts
    assert KVCacheLayout.BLHNC in layouts


@pytest.mark.parametrize("cache_dtype", ["nvfp4", "nvfp4_4over6"])
@pytest.mark.parametrize("capability", [(10, 0), (11, 0)])
def test_flashinfer_supported_layouts_restricts_side_contiguous_nvfp4(
    monkeypatch, cache_dtype: str, capability: tuple[int, int]
) -> None:
    """When FlashInfer takes the side-contiguous NVFP4 path (non-FA2), only
    head-major layouts (LBHNC, BLHNC) are supported and LBNHC/BLNHC fail fast."""
    _patch_capability(monkeypatch, capability)
    vllm_config = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))
    with set_current_vllm_config(vllm_config):
        layouts = FlashInferBackend.supported_kv_cache_layouts()
        impl = FlashInferImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype=cache_dtype,
        )
    assert impl.nvfp4_fa2 is False
    assert impl.nvfp4_trtllm is True
    assert layouts == (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)

    monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "BLNHC")
    vllm_config_bad = VllmConfig(cache_config=CacheConfig(cache_dtype=cache_dtype))
    with pytest.raises(ValueError):
        resolve_kv_cache_layout(vllm_config_bad, [[layout.name for layout in layouts]])
