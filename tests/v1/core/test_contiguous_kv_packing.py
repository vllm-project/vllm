# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for contiguous KV cache packing.

Every cache group packs its layers densely into one block; groups overlay each other
(a block ID is owned by one group at a time), so the packed block stride is the
largest group's packing. The layout decides whether the layer dim sits outside the
block dim (a contiguous region per layer) or inside it (all layers' pages within each
block); the allocation is the same either way.
"""

from dataclasses import replace
from math import gcd, lcm, prod
from unittest.mock import MagicMock

import pytest
import torch
from transformers import LlamaConfig, Qwen3NextConfig

from tests.v1.core.utils import (
    create_requests,
    full_layer,
    new_kv_cache_group,
    sliding_window_layer,
)
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.quantization.fp8 import Fp8Config
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_bytes_per_block,
    _get_packed_kv_cache_groups,
    _pool_bytes_per_block,
    get_global_kv_cache_groups,
    get_kv_cache_config_from_groups,
    get_kv_cache_configs,
    get_kv_cache_groups,
)
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
    get_max_concurrency_for_kv_cache_config,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    HiSparseHotManager,
    MambaManager,
)
from vllm.v1.hisparse.layout import _build_hisparse_kv_cache_tensors
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparseHotPageSpec,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.worker.utils import allocate_kv_cache

NUM_BLOCKS = 16


def _mla(head_size: int) -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=head_size, dtype=torch.uint8
    )


def _full() -> AttentionSpec:
    return AttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.float16
    )


def _uniform_group(specs: dict) -> KVCacheGroup:
    return KVCacheGroup.from_layers(
        {name: full_layer(spec) for name, spec in specs.items()}
    )


def _mixed_page_groups(n_mla=3, n_idx=3, n_swa=5):
    """A DeepSeek-V4-style hybrid: two groups with different page mixes."""
    g1 = {f"mla.{i}": _mla(512) for i in range(n_mla)}
    g1.update({f"idx.{i}": _mla(128) for i in range(n_idx)})
    g2 = {f"swa.{i}": _mla(512) for i in range(n_swa)}
    return [_uniform_group(g1), _uniform_group(g2)], g1, g2


def _mock_vllm_config(layout: str | None):
    config = MagicMock()
    config.cache_config = CacheConfig()
    config.cache_config.num_gpu_blocks_override = None
    config.cache_config.kv_cache_layout = layout
    config.attention_config.hisparse_config = None
    config.model_config.is_hybrid = False
    config.quant_config.has_layerwise_kv_cache.return_value = False
    return config


def test_packed_alignment_preserves_hot_rows_and_generic_stride():
    """One shared stride must satisfy both constraints, regardless of rounding
    order. Hot blocks need only be whole rows apart."""
    spec = replace(_mla(128), block_stride_alignment=1152)
    hot = HiSparseHotPageSpec(block_size=16, page_size=5120)
    hot_layer = HiSparseHotManager.layer_config(hot, blocks_per_request=2)
    groups = [
        new_kv_cache_group(["attention"], spec),
        new_kv_cache_group(["hot"], hot_layer),
    ]
    alignment = lcm(1152, hot.page_size_bytes // hot.block_size)
    stride = _pool_bytes_per_block(_mock_vllm_config("BLHNC"), groups)
    assert stride == 2 * alignment
    layout = KVCacheLayout.BLHNC
    tensors = _build_hisparse_kv_cache_tensors(groups, 3, 3 * stride, layout, stride)
    assert {tensor.block_stride for tensor in tensors} == {stride}
    assert {tensor.size for tensor in tensors} == {3 * stride}


@pytest.mark.parametrize("spec", [_full(), _mla(128)])
def test_block_alignment_survives_grouping_and_rejects_non_positive(spec):
    aligned = replace(spec, block_stride_alignment=512)
    group = KVCacheGroup.from_layers({"a": full_layer(aligned), "b": full_layer(spec)})
    assert group.kv_cache_specs["a"].block_stride_alignment == 512
    assert group.kv_cache_specs["b"].block_stride_alignment is None
    with pytest.raises(ValueError, match="must be positive"):
        replace(spec, block_stride_alignment=0)


def _pages(groups) -> dict[str, int]:
    return {
        name: spec.page_size_bytes
        for group in groups
        for name, spec in group.kv_cache_specs.items()
    }


def _expected_bytes_per_block(groups) -> int:
    pages = _pages(groups)
    return max(sum(pages[n] for n in g.layer_names) for g in groups)


def _bind(config, layout: str):
    return allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout[layout], None)


class _MambaLayer(MambaBase):
    def __init__(self, spec: MambaSpec):
        self.spec = spec

    def get_state_shape(self):
        return self.spec.shapes

    def get_state_dtype(self):
        return self.spec.dtypes

    @property
    def mamba_type(self):
        return self.spec.mamba_type


def _mamba_states(cache, spec):
    mixer = _MambaLayer(spec)
    mixer.bind_kv_cache(cache)
    return mixer.kv_cache


@pytest.mark.parametrize("layout", [KVCacheLayout.LBNHC, KVCacheLayout.BLHNC])
def test_replayssm_low_head_packed_alignment(layout):
    # The page `MambaBase.get_kv_cache_config` builds with FlashInfer ReplaySSM
    # for two-head STP: conv, ssm, x, B, a 136-byte dt ring and the trackers.
    # dt goes after x and B, so the states FlashInfer reads with 16-byte
    # copies (ssm, x, B) stay aligned without padding between states.
    spec = MambaSpec(
        block_size=16,
        shapes=((3, 384), (2, 64, 128), (2, 17, 64), (1, 17, 128), (2, 17), (2,)),
        dtypes=(
            torch.bfloat16,
            torch.float16,
            torch.bfloat16,
            torch.bfloat16,
            torch.float32,
            torch.int32,
        ),
        block_stride_alignment=16,
    )
    # Hybrid models pad the Mamba page to a multiple of the attention page.
    padded_page_size = round_up(spec.state_content_size_bytes, 16) + 16
    spec = replace(spec, page_size_padded=padded_page_size)
    assert spec.page_size_bytes == padded_page_size
    # Block-outer packing must also align an overlay with a larger, odd page.
    other_bytes = (
        2 * spec.page_size_bytes + 4
        if layout.is_block_outermost
        else spec.page_size_bytes
    )
    other = MambaSpec(block_size=16, shapes=((other_bytes,),), dtypes=(torch.int8,))
    groups = [
        new_kv_cache_group(["a0", "a1"], spec),
        new_kv_cache_group(["other"], other),
    ]
    vllm_config = _mock_vllm_config(layout.name)
    config = get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=4)
    assert config.num_blocks == 4
    pages = allocate_kv_cache(config, torch.device("cpu"), layout)
    states = [_mamba_states(pages[name], spec) for name in ("a0", "a1")]
    for layer_states in states:
        assert [tuple(state.shape[1:]) for state in layer_states] == list(spec.shapes)
        for state in layer_states:
            assert state[0].is_contiguous()
            assert state.stride(0) * state.element_size() % 16 == 0
        # FlashInfer reads ssm, x and B with 16-byte copies; dt and the
        # trackers need only 4-byte alignment.
        for index, state in enumerate(layer_states):
            alignment = 16 if index in (1, 2, 3) else 4
            for slot in range(config.num_blocks):
                assert state[slot].data_ptr() % alignment == 0
    for index, state in enumerate((*states[0], *states[1]), start=1):
        state[1].fill_(index)
    for index, state in enumerate((*states[0], *states[1]), start=1):
        assert torch.all(state[1] == index)


def test_generic_mamba_keeps_unaligned_packed_layout():
    spec = MambaSpec(
        block_size=16,
        shapes=((2,), (3,), (4,), (5,), (6,)),
        dtypes=(torch.float32,) * 5,
    )
    state_sizes = [
        prod(shape) * get_dtype_size(dtype)
        for shape, dtype in zip(spec.shapes, spec.dtypes)
    ]
    spec = replace(
        spec, page_size_padded=sum(state_sizes) + 2 * get_dtype_size(torch.float32)
    )
    assert spec.state_content_size_bytes == sum(state_sizes)
    assert spec.page_size_bytes == spec.page_size_padded
    assert spec.get_block_stride_alignment() == 1
    pages = torch.zeros((3, 1, 1, spec.page_size_bytes), dtype=torch.int8)
    states = _mamba_states(pages, spec)
    offset = 0
    for state, size in zip(states, state_sizes):
        assert state.data_ptr() - pages.data_ptr() == offset
        assert state.stride(0) * state.element_size() == spec.page_size_bytes
        offset += size


def test_mamba_grouping_allows_different_state_shapes_with_equal_page_size():
    spec = MambaSpec(
        block_size=2,
        shapes=((8,), (12,), (4,), (4,), (4,)),
        dtypes=(torch.float32,) * 5,
    )
    other = replace(spec, shapes=(*spec.shapes[:2], (1, 4), *spec.shapes[3:]))
    assert other.page_size_bytes == spec.page_size_bytes
    assert MambaManager.can_share_block_table([spec, other])


MAIN_KV_PAGE_BYTES = 2_048
COMPRESSED_PAGE_BYTES = 128
NUM_CACHE_TUPLES = 3
BYTES_PER_BLOCK = NUM_CACHE_TUPLES * (MAIN_KV_PAGE_BYTES + COMPRESSED_PAGE_BYTES)


def _main_kv_name(layer_index: int) -> str:
    return f"model.layers.{layer_index}.self_attn"


def _compressed_name(layer_index: int) -> str:
    return f"model.layers.{layer_index}.self_attn.indexer.compressed_key_cache"


def _compressor_state_name(layer_index: int) -> str:
    return f"model.layers.{layer_index}.self_attn.indexer.raw_key_cache"


def _make_csa_linear_specs(
    num_mamba: int = 7,
    num_tuples: int = NUM_CACHE_TUPLES,
    enable_prefix_caching: bool = False,
) -> dict[str, KVCacheLayerConfig]:
    specs: dict[str, KVCacheLayerConfig] = {}
    for layer_index in range(num_mamba):
        specs[f"model.layers.{layer_index}.linear_attn"] = MambaManager.layer_config(
            MambaSpec(block_size=16, shapes=((32,),), dtypes=(torch.bfloat16,)),
            enable_prefix_caching=enable_prefix_caching,
        )
    specs["model.layers.0.ple"] = MambaManager.layer_config(
        MambaSpec(
            block_size=16,
            shapes=((24,),),
            dtypes=(torch.bfloat16,),
            tp_replicated=True,
        ),
        enable_prefix_caching=enable_prefix_caching,
    )
    for layer_index in range(num_tuples):
        specs[_main_kv_name(layer_index)] = full_layer(
            AttentionSpec(
                block_size=16,
                num_kv_heads=2,
                head_size=16,
                head_size_v=16,
                dtype=torch.bfloat16,
            )
        )
        specs[_compressed_name(layer_index)] = full_layer(
            MLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.bfloat16,
                tokens_per_state=4,
            )
        )
        specs[_compressor_state_name(layer_index)] = CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=8,
                head_size_v=0,
                dtype=torch.bfloat16,
            )
        )
    return specs


def _shared_layout_config():
    config = _mock_vllm_config("BLNHC")
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.speculative_config = None
    config.model_config.max_model_len = 16
    config.model_config.get_total_num_hidden_layers.return_value = 64
    config.model_config.get_total_num_kv_heads.return_value = 2
    config.model_config.get_num_kv_heads.return_value = 2
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.cache_config.block_size = 16
    config.cache_config.enable_prefix_caching = False
    config.cache_config.prefix_match_unit = None
    return config


class TestCSALinearGrouping:
    """A CSA + linear-attention model (sparse attention with a compressor ring,
    plus sharded GDN and one TP-replicated PLE state) goes through the generic
    packed-group path; no model-specific branch is involved."""

    @staticmethod
    def _mamba_groups(groups):
        """(group, per-layer mamba spec) for every group holding mamba state."""
        out = []
        for group in groups:
            spec = next(iter(group.kv_cache_specs.values()))
            if isinstance(spec, MambaSpec):
                out.append((group, spec))
        return out

    def test_replicated_state_gets_its_own_group(self):
        """The PLE state is TP-replicated and a different size, so it must not
        share a manager group with the sharded GDN states (the NIXL worker
        requires exactly one single-layer replicated group)."""
        groups = get_kv_cache_groups(_shared_layout_config(), _make_csa_linear_specs())

        mamba_groups = self._mamba_groups(groups)
        replicated = [g for g, spec in mamba_groups if spec.tp_replicated]
        assert len(replicated) == 1
        assert replicated[0].layer_names == ["model.layers.0.ple"]
        sharded = [g for g, spec in mamba_groups if not spec.tp_replicated]
        assert sharded, "GDN states must keep their own groups"
        assert sorted(n for g in sharded for n in g.layer_names) == sorted(
            f"model.layers.{i}.linear_attn" for i in range(7)
        )

    def test_roles_land_in_separate_groups(self):
        groups = get_kv_cache_groups(_shared_layout_config(), _make_csa_linear_specs())

        owner = next(g for g in groups if _main_kv_name(0) in g.layer_names)
        assert sorted(owner.layer_names) == sorted(
            [
                *(_main_kv_name(i) for i in range(NUM_CACHE_TUPLES)),
                *(_compressed_name(i) for i in range(NUM_CACHE_TUPLES)),
            ]
        )
        assert owner.prefix_cacheable

        scratch = next(g for g in groups if _compressor_state_name(0) in g.layer_names)
        assert scratch.layer_names == [
            _compressor_state_name(i) for i in range(NUM_CACHE_TUPLES)
        ]
        assert not scratch.prefix_cacheable

    def test_every_group_fits_one_packed_block(self):
        config = _shared_layout_config()
        groups = get_kv_cache_groups(config, _make_csa_linear_specs())
        bytes_per_block = _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC)

        pages = _pages(groups)
        for group in groups:
            assert sum(pages[n] for n in group.layer_names) <= bytes_per_block

        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=32)
        assert kv_cache_config.num_blocks == 32
        # Groups overlay from byte 0 of each block, so a layer never addresses
        # past the block it belongs to.
        for tensor in kv_cache_config.kv_cache_tensors:
            assert tensor.block_stride == bytes_per_block
            assert tensor.offset < bytes_per_block

    def test_scratch_group_survives_computed_block_truncation(self):
        """The scratch group contributes no computed blocks, so truncating a
        lookup result must skip it: its block size is the ring capacity, which
        neither divides the hit length nor bounds the (empty) block list."""
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        config.cache_config.enable_prefix_caching = True
        groups = get_kv_cache_groups(
            config, _make_csa_linear_specs(enable_prefix_caching=True)
        )
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=64)
        scheduler_config = generate_scheduler_kv_cache_config([kv_cache_config])
        manager = KVCacheManager(
            scheduler_config,
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=16,
            scheduler_block_size=16,
        )
        blocks = manager.create_kv_cache_blocks(
            tuple(
                manager.block_pool.get_new_blocks(3) if group.prefix_cacheable else []
                for group in scheduler_config.kv_cache_groups
            )
        )
        truncated = manager.truncate_computed_blocks(blocks, 48)
        scratch_index = next(
            i
            for i, group in enumerate(scheduler_config.kv_cache_groups)
            if not group.prefix_cacheable
        )
        assert truncated.blocks[scratch_index] == []

    def test_prefix_hits_respect_compression_alignment(self):
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        config.cache_config.prefix_match_unit = 16
        config.cache_config.enable_prefix_caching = True
        specs = _make_csa_linear_specs(num_tuples=1, enable_prefix_caching=True)
        groups = get_kv_cache_groups(config, specs)
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=8)
        assert resolve_kv_cache_block_sizes(kv_cache_config, config) == (16, 16)

        # 2 tokens is not a multiple of the compression ratio 4: a prefix hit
        # could land inside a partially filled compressed state.
        config.cache_config.prefix_match_unit = 2
        with pytest.raises(ValueError, match="per-state compression"):
            resolve_kv_cache_block_sizes(kv_cache_config, config)

    def test_scratch_ring_does_not_drag_hash_granularity(self):
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        config.cache_config.enable_prefix_caching = True
        specs = _make_csa_linear_specs(num_tuples=1, enable_prefix_caching=True)
        groups = get_kv_cache_groups(config, specs)
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=8)
        # The hash granularity is the GCD over prefix-cacheable groups only;
        # the 4-token scratch ring is excluded (it would drag it to 4).
        assert resolve_kv_cache_block_sizes(kv_cache_config, config) == (16, 16)

    def test_compressed_attention_hashes_can_be_finer_than_cache_hits(self):
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        specs = {
            "compressed.4": full_layer(
                MLAAttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.bfloat16,
                    tokens_per_state=4,
                )
            ),
            "compressed.128": full_layer(
                MLAAttentionSpec(
                    block_size=256,
                    num_kv_heads=1,
                    head_size=16,
                    dtype=torch.bfloat16,
                    tokens_per_state=128,
                )
            ),
            "compressor_state.4": sliding_window_layer(
                MLAAttentionSpec(
                    block_size=4,
                    num_kv_heads=1,
                    head_size=8,
                    head_size_v=0,
                    dtype=torch.bfloat16,
                ),
                sliding_window=8,
            ),
        }
        groups = get_kv_cache_groups(config, specs)
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=8)

        # Hashes are computed every 4 tokens, but without an align-mode Mamba
        # group cache hits remain on the 256-token scheduler boundary.
        assert resolve_kv_cache_block_sizes(kv_cache_config, config) == (256, 4)

    @pytest.mark.parametrize("wide", ["unbalanced_attention", "unsplittable_state"])
    def test_mamba_split_measures_the_block_the_other_groups_already_force(self, wide):
        """Whatever fixes the block stride -- a bucket with unequal layer counts
        per page size, which is emitted whole, or a single-layer state that
        cannot be split at all -- the mamba layers must be sized against it.
        Sizing them against a narrower bucket splits them past what the block
        already fits, spending a pool block per extra group for no saving."""
        config = _mock_vllm_config("BLNHC")
        config.speculative_config = None
        specs = {}
        if wide == "unbalanced_attention":
            for i in range(3):
                specs[f"wide.{i}"] = full_layer(_mla(1024))
            specs["wide.odd"] = full_layer(_mla(800))
        else:
            specs["wide.state"] = MambaManager.layer_config(
                MambaSpec(
                    block_size=16,
                    shapes=((51_200,),),
                    dtypes=(torch.bfloat16,),
                    tp_replicated=True,
                )
            )
        # Mixed and balanced, but far narrower than the bucket above.
        for i in range(10):
            specs[f"narrow.a.{i}"] = full_layer(
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=8, dtype=torch.uint8
                )
            )
            specs[f"narrow.b.{i}"] = full_layer(
                AttentionSpec(
                    block_size=16, num_kv_heads=1, head_size=16, dtype=torch.uint8
                )
            )
        for i in range(100):
            specs[f"gdn.{i}"] = MambaManager.layer_config(
                MambaSpec(block_size=16, shapes=((512,),), dtypes=(torch.bfloat16,))
            )

        groups = _get_packed_kv_cache_groups(config, specs)
        assert groups is not None
        gdn = [g for g in groups if g.layer_names[0].startswith("gdn.")]

        assert _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC) == sum(
            specs[name].spec.page_size_bytes
            for name in specs
            if name.startswith("wide.")
        )
        # That block holds every GDN state at once, so the repeat pattern alone
        # decides the split; the cap must not add groups on top of it.
        assert len(gdn) == 10


class TestSlidingWindowBucketCap:
    def test_sliding_window_bucket_is_capped_at_the_main_page(self):
        """DeepSeek-V4.1 shape: 43 sliding-window MLA caches beside an
        unbalanced 8-layer paged MLA bucket. Left whole, the SWA bucket would
        set the block width and the MLA group would fill under a third of
        every block; capped, it splits into groups no wider than the MLA
        page."""
        config = _shared_layout_config()
        specs: dict[str, KVCacheLayerConfig] = {}
        for layer, ratio in ((2, 2), (8, 2), (14, 2), (20, 1)):
            specs[f"layers.{layer}.attn"] = full_layer(
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=584,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    alignment=576,
                )
            )
            specs[f"layers.{layer}.idx"] = full_layer(
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=132,
                    dtype=torch.uint8,
                    tokens_per_state=ratio,
                    alignment=576,
                )
            )
        for layer in range(43):
            specs[f"layers.{layer}.swa"] = sliding_window_layer(
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    head_size=584,
                    dtype=torch.uint8,
                    alignment=576,
                ),
                sliding_window=128,
            )
        groups = get_kv_cache_groups(config, specs)
        pages = _pages(groups)
        main = next(g for g in groups if "layers.2.attn" in g.layer_names)
        main_bytes = sum(pages[n] for n in main.layer_names)
        assert _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC) == main_bytes
        swa_groups = [g for g in groups if g.layer_names[0].endswith(".swa")]
        per_group = main_bytes // pages["layers.0.swa"]
        assert len(swa_groups) == -(-43 // per_group)
        for g in swa_groups:
            assert sum(pages[n] for n in g.layer_names) <= main_bytes
        assert sorted(n for g in swa_groups for n in g.layer_names) == sorted(
            f"layers.{i}.swa" for i in range(43)
        )


@pytest.fixture
def layerwise_config(tmp_path, request):
    if getattr(request, "param", True):
        hf_config = Qwen3NextConfig(
            architectures=["Qwen3NextForCausalLM"],
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
        )
    else:
        hf_config = LlamaConfig(architectures=["LlamaForCausalLM"], num_hidden_layers=2)
    hf_config.save_pretrained(tmp_path)

    class LayerwiseKVConfig(Fp8Config):
        def has_layerwise_kv_cache(self):
            return True

    config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True),
        quant_config=LayerwiseKVConfig(),
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    config.model_config = ModelConfig(
        model=str(tmp_path), max_model_len=64, skip_tokenizer_init=True
    )
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    return config


def _gemma4_layers(case: str) -> dict[str, KVCacheLayerConfig]:
    def nvfp4(heads: int, head_size: int) -> AttentionSpec:
        return AttentionSpec(
            block_size=64,
            num_kv_heads=heads,
            head_size=head_size,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.NVFP4,
            num_head_slots=2 * heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(head_size),
        )

    sliding = AttentionSpec(
        block_size=64,
        num_kv_heads=8,
        head_size=256,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    full = (
        replace(sliding, num_kv_heads=2, head_size=512, head_size_v=512)
        if case == "explicit_dtype"
        else nvfp4(2, 512)
    )
    if case == "divisible_pages":
        sliding = nvfp4(8, 256)
    layers = {}
    for i in range(60):
        is_full = (i + 1) % 6 == 0
        if is_full:
            layer = full_layer(full)
        else:
            spec = nvfp4(8, 256) if case == "mixed_sliding" and i == 0 else sliding
            layer = sliding_window_layer(spec, sliding_window=1024)
        native_blocks: tuple[int, ...] = (64,)
        if case in ("reuse", "automatic_blocks", "context_parallel"):
            native_blocks = (32, 64) if is_full else (16, 32, 64)
        elif case == "second_stage_kernel_subdivision" and i == 35:
            native_blocks = ()
        layers[str(i)] = replace(layer, native_block_sizes=native_blocks)
    return layers


class TestDensePacking:
    @pytest.mark.skip_global_cleanup
    @pytest.mark.parametrize("layerwise_config", [False], indirect=True)
    @pytest.mark.parametrize(
        "case",
        [
            "auto",
            "explicit_layout",
            "mixed_sliding",
            "explicit_dtype",
            "backend_limit",
            "second_stage_kernel_subdivision",
            "short_context",
            "divisible_pages",
        ],
    )
    def test_gemma4_sliding_and_full_layerwise_pages(
        self, layerwise_config, monkeypatch, case
    ):
        """Gemma 4 31B at TP2 has eight local sliding KV heads and two global."""
        config = layerwise_config
        config.cache_config.kv_cache_layout = None
        config.model_config.max_model_len = 4096 if case == "short_context" else 131_072
        config.scheduler_config.max_num_batched_tokens = 2048
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        if case == "explicit_layout":
            monkeypatch.setenv("VLLM_KV_CACHE_LAYOUT", "LBHNC")
        if case == "explicit_dtype":
            config.cache_config.cache_dtype = "fp8"

        layers = _gemma4_layers(case)
        supported = ["LBHNC"] if case == "backend_limit" else ["LBHNC", "BLHNC"]
        workers = [layers]
        if case == "second_stage_kernel_subdivision":
            config.parallel_config.pipeline_parallel_size = 2
            workers = [
                {str(i): layers[str(i)] for i in range(start, start + 30)}
                for start in (0, 30)
            ]
        layout = resolve_kv_cache_layout(
            config, [supported] * len(workers), worker_layer_configs=workers
        )
        groups = get_global_kv_cache_groups(config, workers)
        assert sorted(name for group in groups for name in group.layer_names) == sorted(
            layers
        )
        assert all(
            group.manager_config == layers[name].manager_config
            for group in groups
            for name in group.layer_names
        )
        if case in ("auto", "short_context"):
            assert layout is KVCacheLayout.BLHNC
            assert all(
                spec == layers[name].spec
                for group in groups
                for name, spec in group.kv_cache_specs.items()
            )
            expected_row_bytes = max(group.page_size_bytes for group in groups)
        else:
            assert layout is KVCacheLayout.LBHNC
            expected_row_bytes = 10 * layers["1"].spec.page_size_bytes
        assert _get_kv_cache_bytes_per_block(groups, layout) == expected_row_bytes
        # One physical budget, including all packed NVFP4 scales.
        budget = 8 << 30
        caches = get_kv_cache_configs(config, workers, [budget] * len(workers), groups)
        # The two equal pipeline stages own half of each group's layers.
        row_bytes_per_worker = expected_row_bytes // len(workers)
        assert all(
            cache.num_blocks == budget // row_bytes_per_worker for cache in caches
        )
        if case in ("auto", "short_context"):
            concurrency = get_max_concurrency_for_kv_cache_config(config, caches[0])
            config.cache_config.kv_cache_layout = (
                "LBHNC" if layout is KVCacheLayout.BLHNC else "BLHNC"
            )
            other_groups = get_global_kv_cache_groups(config, workers)
            (other_cache,) = get_kv_cache_configs(
                config, workers, [budget], other_groups
            )
            assert concurrency > get_max_concurrency_for_kv_cache_config(
                config, other_cache
            )

    @pytest.mark.skip_global_cleanup
    @pytest.mark.parametrize("layerwise_config", [False], indirect=True)
    @pytest.mark.parametrize(
        "case", ["reuse", "short_burst", "automatic_blocks", "context_parallel"]
    )
    def test_gemma4_fixed_budget_cache(self, layerwise_config, monkeypatch, case):
        config = layerwise_config
        config.cache_config.kv_cache_layout = None
        monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
        config.model_config.max_model_len = 1024 if case == "short_burst" else 32768
        chunk = 2048
        config.scheduler_config.max_num_batched_tokens = chunk
        layers = _gemma4_layers(case)
        config.cache_config.user_specified_block_size = case in ("reuse", "short_burst")
        if case == "context_parallel":
            config.parallel_config.prefill_context_parallel_size = 2
            config.parallel_config.cp_kv_cache_interleave_size = 32

        resolve_kv_cache_layout(
            config, [["LBHNC", "BLHNC"]], worker_layer_configs=[layers]
        )
        groups = get_global_kv_cache_groups(config, [layers])
        caches = get_kv_cache_configs(config, [layers], [2 << 30], groups)
        cache = generate_scheduler_kv_cache_config(caches)
        scheduler_block, hash_block = resolve_kv_cache_block_sizes(cache, config)
        assert all(
            group.block_size in layers[name].native_block_sizes
            for group in groups
            for name in group.layer_names
        )
        group_blocks = [g.block_size for g in cache.kv_cache_groups]
        assert scheduler_block == lcm(*group_blocks)
        assert hash_block == gcd(*group_blocks)
        if case == "context_parallel":
            assert all(
                group.block_size % config.parallel_config.cp_kv_cache_interleave_size
                == 0
                for group in groups
                if group.dcp_sharded
            )
        elif case == "automatic_blocks":
            assert min(group_blocks) < config.cache_config.block_size
        else:
            assert set(group_blocks) == {config.cache_config.block_size}
        manager = KVCacheManager(
            cache,
            max_model_len=config.model_config.max_model_len,
            scheduler_block_size=scheduler_block,
            hash_block_size=hash_block,
            max_in_flight_tokens=2 * chunk,
        )

        if case == "short_burst":
            # Hold nine independent sliding windows live at the same time.
            requests = create_requests(9, num_tokens=1024, block_size=hash_block)
            for req in requests:
                manager.new_step_starts()
                assert manager.allocate_slots(req, req.num_tokens) is not None
            return

        # Cache three independent prefixes and extend each after all three finish.
        # The former P64 grouping evicted the first prefix at this budget.
        prompt_len = 25_984
        requests = create_requests(3, num_tokens=prompt_len, block_size=hash_block)
        for req in requests:
            while req.num_computed_tokens < prompt_len:
                manager.new_step_starts()
                count = min(chunk, prompt_len - req.num_computed_tokens)
                assert manager.allocate_slots(req, count) is not None
                req.num_computed_tokens += count
            manager.free(req)
        replays = create_requests(4, num_tokens=prompt_len + 1, block_size=hash_block)
        for req in replays[:3]:
            cached, hit, _ = manager.get_computed_blocks(req)
            assert hit == prompt_len
            for group_id, (group, blocks) in enumerate(zip(groups, cached.blocks)):
                length = (
                    prompt_len if group.manager_cls is FullAttentionManager else 1024
                )
                assert (
                    sum(not block.is_null for block in blocks)
                    == length // group.block_size
                )
                # The last full hash block is common to every group's native grid.
                tail = manager.block_pool.get_cached_block(
                    req.block_hashes[-1], [group_id]
                )
                assert tail == [blocks[-1]]
        missed, hit, _ = manager.get_computed_blocks(replays[3])
        assert hit == 0
        assert not any(missed.blocks)

    @pytest.mark.skip_global_cleanup
    @pytest.mark.parametrize("layerwise_config", [False], indirect=True)
    @pytest.mark.parametrize("async_scheduling", [False, True])
    def test_gemma4_packing_on_uneven_pipeline_stages(
        self, layerwise_config, async_scheduling
    ):
        config = layerwise_config
        config.model_config.max_model_len = 32_768
        config.parallel_config.pipeline_parallel_size = 2
        config.scheduler_config.max_num_batched_tokens = 2048
        config.scheduler_config.async_scheduling = async_scheduling
        config.scheduler_config.async_scheduling_depth = 2
        layers = _gemma4_layers("pipeline")
        workers = [
            {name: layer for name, layer in layers.items() if lo <= int(name) < hi}
            for lo, hi in [(0, 24), (24, 60)]
        ]

        def request_bytes_per_rank(groups):
            rows = sum(
                group.max_allocated_blocks_per_request(config) for group in groups
            )
            caches = get_kv_cache_configs(config, workers, [8 << 30] * 2, groups)
            result = []
            for cache, worker in zip(caches, workers):
                assert {
                    name for tensor in cache.kv_cache_tensors for name in tensor.layers
                } == set(worker)
                storage_bytes = max(t.size for t in cache.kv_cache_tensors)
                result.append(storage_bytes // cache.num_blocks * rows)
            return result

        # Planning for one unsharded worker can hurt the narrower stage.
        before = request_bytes_per_rank(get_kv_cache_groups(config, layers))
        after = request_bytes_per_rank(get_global_kv_cache_groups(config, workers))
        assert all(new <= old for new, old in zip(after, before))
        assert max(after) < max(before)

    @pytest.mark.skip_global_cleanup
    @pytest.mark.parametrize("layerwise_config", [False, True], indirect=True)
    def test_layerwise_packing_preserves_exact_pages_and_capacity(
        self, layerwise_config
    ):
        config = layerwise_config
        fp8 = AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        )
        nvfp4 = replace(
            fp8,
            kv_quant_mode=KVQuantMode.NVFP4,
            num_head_slots=2 * fp8.num_kv_heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(128),
        )
        layers = {"fp8": full_layer(fp8), "nvfp4": full_layer(nvfp4)}
        attention_bytes = fp8.page_size_bytes + nvfp4.page_size_bytes
        if config.model_config.is_hybrid:
            layers["mamba"] = MambaManager.layer_config(
                MambaSpec(
                    block_size=64,
                    shapes=((20_000,),),
                    dtypes=(torch.bfloat16,),
                ),
                enable_prefix_caching=True,
            )
            config.cache_config.kv_cache_layout = None
            layout = resolve_kv_cache_layout(
                config, [["LBHNC", "BLHNC"]], layers.values()
            )
            assert layout is KVCacheLayout.BLHNC

        groups = get_kv_cache_groups(config, layers)
        bytes_per_block = _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC)
        padded_attention_bytes = 2 * fp8.page_size_bytes
        assert bytes_per_block == attention_bytes < padded_attention_bytes
        assert all(group.block_size == 64 for group in groups)

        available_memory = bytes_per_block * 32
        (kv_cache_config,) = get_kv_cache_configs(
            config, [layers], [available_memory], groups
        )
        assert kv_cache_config.num_blocks == 32
        assert resolve_kv_cache_block_sizes(kv_cache_config, config) == (64, 64)
        assert available_memory // padded_attention_bytes == 25

        views = _bind(kv_cache_config, "BLHNC")
        assert set(views) == set(layers)
        for name, view in views.items():
            assert view.shape[0] == 32, name

    def test_bytes_per_block_is_largest_group(self):
        groups, g1, g2 = _mixed_page_groups()
        assert _get_kv_cache_bytes_per_block(
            groups, KVCacheLayout.BLHNC
        ) == _expected_bytes_per_block(groups)

        config = get_kv_cache_config_from_groups(
            _mock_vllm_config("BLHNC"), groups, NUM_BLOCKS
        )
        # Groups overlay: both start at offset 0.
        assert [tensor.offset for tensor in config.kv_cache_tensors].count(0) == 2
        assert [tensor.layers for tensor in config.kv_cache_tensors] == [
            list(g1)[:3],
            list(g1)[3:],
            list(g2),
        ]

    def test_layers_within_a_group_are_dense(self):
        groups, _, _ = _mixed_page_groups()
        pages = _pages(groups)
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config("BLHNC"), groups, NUM_BLOCKS
        )
        offsets = {
            name: tensor.offset + i * tensor.layer_stride
            for tensor in config.kv_cache_tensors
            for i, name in enumerate(tensor.layers)
        }
        for group in groups:
            expected = 0
            for name in group.layer_names:
                assert offsets[name] == expected
                expected += pages[name]

    @pytest.mark.parametrize("layout", ["LBNHC", "BLHNC"])
    def test_allocation_is_layout_invariant(self, layout):
        specs = {f"l.{i}": _full() for i in range(4)}
        groups = [new_kv_cache_group(list(specs), _full())]
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(layout), groups, NUM_BLOCKS
        )
        (tensor,) = config.kv_cache_tensors
        page = _full().page_size_bytes
        assert tensor.layers == list(specs)
        assert config.num_blocks == NUM_BLOCKS
        assert tensor.size == 4 * page * config.num_blocks
        if layout == "LBNHC":
            assert (tensor.layer_stride, tensor.block_stride) == (
                page * config.num_blocks,
                page,
            )
        else:
            assert (tensor.layer_stride, tensor.block_stride) == (page, 4 * page)

    @pytest.mark.parametrize("layout", ["LBNHC", "BLHNC"])
    def test_single_group_mixed_pages_follows_layout(self, layout):
        specs = {"mla.0": _mla(512), "mla.1": _mla(512), "idx.0": _mla(128)}
        groups = [_uniform_group(specs)]
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(layout), groups, NUM_BLOCKS
        )
        block_stride = _expected_bytes_per_block(groups)
        mla_tensor, idx_tensor = config.kv_cache_tensors
        assert mla_tensor.layers == ["mla.0", "mla.1"]
        assert idx_tensor.layers == ["idx.0"]
        assert {t.size for t in config.kv_cache_tensors} == {
            block_stride * config.num_blocks
        }
        if layout == "LBNHC":
            assert (
                idx_tensor.offset == 2 * _mla(512).page_size_bytes * config.num_blocks
            )
            assert mla_tensor.block_stride == _mla(512).page_size_bytes
        else:
            assert idx_tensor.offset == 2 * _mla(512).page_size_bytes
            assert mla_tensor.block_stride == block_stride

    def test_layer_outer_pads_only_unaligned_pages(self):
        """Layer-outer block strides are pages, so only an unaligned page pads."""
        mla_page = _mla(512).page_size_bytes
        idx = replace(_mla(128), block_stride_alignment=12288)
        groups = [_uniform_group({"mla.0": _mla(512), "idx.0": idx})]
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config("LBNHC"), groups, NUM_BLOCKS
        )
        mla_tensor, idx_tensor = config.kv_cache_tensors
        assert config.num_blocks == NUM_BLOCKS
        assert mla_tensor.size == (mla_page + 12288) * NUM_BLOCKS
        assert (mla_tensor.block_stride, idx_tensor.block_stride) == (mla_page, 12288)
        assert idx_tensor.offset == mla_page * config.num_blocks
        _bind(config, "LBNHC")

    @pytest.mark.parametrize(
        ("layout", "n_swa"),
        [
            ("BLNHC", 5),
            # Layer-compact overlays the groups only where the overlaid layers
            # have the same page: 3 swa layers on the 3 mla layers.
            ("LBNHC", 3),
        ],
    )
    def test_overlaid_groups_alias_and_stay_isolated(self, layout, n_swa):
        groups, g1, g2 = _mixed_page_groups(n_swa=n_swa)
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(layout), groups, NUM_BLOCKS
        )
        assert config.num_blocks == NUM_BLOCKS
        assert {t.size for t in config.kv_cache_tensors} == {
            _expected_bytes_per_block(groups) * NUM_BLOCKS
        }
        assert _pool_bytes_per_block(
            _mock_vllm_config(layout), groups
        ) == _expected_bytes_per_block(groups)

        views = _bind(config, layout)
        assert set(views) == set(g1) | set(g2)
        for i in range(3):
            assert views[f"swa.{i}"].data_ptr() == views[f"mla.{i}"].data_ptr()
        assert len({views[name].data_ptr() for name in g1}) == len(g1)

        # A block is owned by one group at a time: writes to group-owned
        # blocks never disturb the other group's blocks.
        for i, name in enumerate(g1):
            views[name][0].fill_(i + 1)
            views[name][2].fill_(i + 1)
        for i, name in enumerate(g2):
            views[name][1].fill_(100 + i)
            views[name][3].fill_(100 + i)
        for i, name in enumerate(g1):
            assert (views[name][0].to(torch.int32) == i + 1).all()
            assert (views[name][2].to(torch.int32) == i + 1).all()
        for i, name in enumerate(g2):
            assert (views[name][1].to(torch.int32) == 100 + i).all()
            assert (views[name][3].to(torch.int32) == 100 + i).all()
        # Layers within a group are disjoint.
        views["mla.0"][0].fill_(77)
        for i, name in enumerate(list(g1)[1:], start=1):
            assert (views[name][0].to(torch.int32) == i + 1).all()

    def test_layer_compact_layout_rejected_for_overlaid_groups(self):
        # swa.3 and swa.4 would share the regions of the idx layers, whose block
        # stride differs, so a layer-compact layout is refused.
        groups, _, _ = _mixed_page_groups(n_swa=5)
        with pytest.raises(
            ValueError, match="cannot express this model's mixed page sizes"
        ):
            get_kv_cache_config_from_groups(
                _mock_vllm_config("LBNHC"), groups, NUM_BLOCKS
            )

    def test_layer_compact_overlay_follows_the_placement_order(self):
        # Layers with the same spec are placed together, so mla.0, idx.0, mla.1,
        # idx.1 has the regions [512, 512, 128, 128]: two swa layers share the
        # mla regions.
        mixed = {"mla.0": _mla(512), "idx.0": _mla(128)}
        mixed |= {"mla.1": _mla(512), "idx.1": _mla(128)}
        swa = {f"swa.{i}": _mla(512) for i in range(2)}
        groups = [_uniform_group(mixed), _uniform_group(swa)]
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config("LBNHC"), groups, NUM_BLOCKS
        )
        views = _bind(config, "LBNHC")
        for i in range(2):
            assert views[f"swa.{i}"].data_ptr() == views[f"mla.{i}"].data_ptr()

    def test_unresolved_layout_rejected(self):
        groups, _, _ = _mixed_page_groups()
        with pytest.raises(ValueError, match="has not been resolved"):
            get_kv_cache_config_from_groups(_mock_vllm_config(None), groups, NUM_BLOCKS)

    def test_head_outer_layout_rejected_for_mixed_pages(self):
        groups, _, _ = _mixed_page_groups()
        with pytest.raises(
            ValueError, match="cannot express this model's mixed page sizes"
        ):
            get_kv_cache_config_from_groups(
                _mock_vllm_config("LHBNC"), groups, NUM_BLOCKS
            )

    @pytest.mark.parametrize("layout", ["LBNHC", "BLHNC"])
    def test_bound_views_round_trip(self, layout):
        specs = {"mla.0": _mla(512), "mla.1": _mla(512), "idx.0": _mla(128)}
        groups = [_uniform_group(specs)]
        config = get_kv_cache_config_from_groups(
            _mock_vllm_config(layout), groups, NUM_BLOCKS
        )
        views = _bind(config, layout)
        for i, name in enumerate(specs):
            views[name].fill_(i + 1)
        for i, name in enumerate(specs):
            assert (views[name].to(torch.int32) == i + 1).all(), name
            assert views[name].shape[0] == config.num_blocks


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


class TestCompressorRingGroup:
    def test_ring_beside_paged_groups_keeps_the_kv_block_as_scheduler_block(self):
        """DeepSeek-V4.1 compressor state: a circular-buffer ring (capacity
        8) beside 128-token paged MLA groups and 64-token SWA groups. The ring
        claims one block per request, never hashes, and does not disturb the
        scheduler/hash block sizes the paged groups imply."""
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        specs: dict[str, KVCacheLayerConfig] = {
            "layers.2.attn": full_layer(
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=584,
                    dtype=torch.uint8,
                    tokens_per_state=2,
                    alignment=576,
                )
            ),
            "layers.2.attn.compressor.state_cache": CircularBufferManager.layer_config(
                AttentionSpec(
                    block_size=8,
                    num_kv_heads=1,
                    head_size=1024,
                    head_size_v=0,
                    dtype=torch.float32,
                )
            ),
        }
        for layer in range(4):
            specs[f"layers.{layer}.attn.swa_cache"] = sliding_window_layer(
                MLAAttentionSpec(
                    block_size=64,
                    num_kv_heads=1,
                    head_size=584,
                    dtype=torch.uint8,
                    alignment=576,
                ),
                sliding_window=128,
            )
        groups = get_kv_cache_groups(config, specs)
        ring_groups = [g for g in groups if "state_cache" in g.layer_names[0]]
        assert len(ring_groups) == 1
        assert not ring_groups[0].prefix_cacheable
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=64)
        assert resolve_kv_cache_block_sizes(kv_cache_config, config) == (128, 64)
        manager = KVCacheManager(
            generate_scheduler_kv_cache_config([kv_cache_config]),
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=64,
            scheduler_block_size=128,
        )
        assert len(manager.coordinator.single_type_managers) == len(groups)


class TestSWABoundedReplayGrouping:
    def test_non_cacheable_swa_leaves_hits_to_the_paged_group(self):
        """Under SWA bounded replay only the paged MLA group hashes (hash
        block = its block) and the coordinator probes one spec group."""
        config = _shared_layout_config()
        config.cache_config.enable_prefix_caching = True
        specs: dict[str, KVCacheLayerConfig] = {
            "layers.2.attn": full_layer(
                MLAAttentionSpec(
                    block_size=128,
                    num_kv_heads=1,
                    head_size=584,
                    dtype=torch.uint8,
                    tokens_per_state=2,
                    alignment=576,
                )
            )
        }
        swa = sliding_window_layer(
            MLAAttentionSpec(
                block_size=32,
                num_kv_heads=1,
                head_size=584,
                dtype=torch.uint8,
                alignment=576,
            ),
            sliding_window=128,
            bounded_replay=True,
        )
        for layer in range(4):
            specs[f"layers.{layer}.attn.swa_cache"] = swa

        groups = get_kv_cache_groups(config, specs)
        # The worker reads the replay window off the (packed) group specs to
        # arm the window clamp; the wrapper must forward it like cacheability.
        assert sorted((g.prefix_cacheable, g.prefix_replay_tokens) for g in groups) == [
            (False, 128)
        ] * 4 + [(True, 0)]
        kv_cache_config = get_kv_cache_config_from_groups(config, groups, num_blocks=64)
        manager = KVCacheManager(
            generate_scheduler_kv_cache_config([kv_cache_config]),
            max_model_len=8192,
            enable_caching=True,
            hash_block_size=128,
            scheduler_block_size=128,
        )
        coordinator = manager.coordinator
        assert isinstance(coordinator, HybridKVCacheCoordinator)
        (group,) = coordinator.attention_groups
        assert group.manager_cls is FullAttentionManager

        # Allocating and caching a request goes through every group's manager;
        # the 32-token SWA group must skip hashing rather than assert on the
        # 128-token hash block.
        from tests.v1.core.utils import create_requests

        request = create_requests(num_requests=1, num_tokens=256, block_size=128)[0]
        assert manager.allocate_slots(request, 256) is not None
        request.num_computed_tokens = 256
        manager.cache_blocks(request, 256)
        for single in manager.coordinator.single_type_managers:
            cached = single.num_cached_block.get(request.request_id, 0)
            assert cached == (
                2 if single.prefix_cacheable(single.manager_config) else 0
            )
