# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padded-page handling in create_kv_cache_views.

Guards that a page_size_padded spec strides the block dimension by the padded page
while keeping per-block content compact, so padding bytes at the end of each page are
never addressed by the logical view.
"""

import importlib
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm.v1.hisparse.binding as attn_utils_module
import vllm.v1.hisparse.runtime as hisparse_runtime_module
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    dense_kv_cache_views,
)
from tests.v1.core.utils import (
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    new_kv_cache_spec,
)
from vllm.config import ModelConfig, VllmConfig
from vllm.config.attention import HiSparseConfig
from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.models.kimi_k3.common.dsa_cache import SelfAddressedMLASpec
from vllm.utils import host_memory
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, MultipleOf
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.backend import CUDAHiSparseBackend
from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseRuntime,
    _has_hisparse_ops,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparseHotPageSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    compute_layout_strides,
)
from vllm.v1.worker.gpu import attn_utils
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    get_attn_cg_support,
    get_query_lens_mismatch_unsupported_backend,
)
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.utils import (
    AttentionGroup,
    allocate_kv_cache,
    copy_kv_cache_blocks_inplace,
    customize_attention_spec,
    map_kv_caches_to_kernel_blocks,
    prepare_kernel_block_sizes,
)


@pytest.mark.parametrize(
    ("enabled", "block_size", "main_sizes", "indexer_sizes", "expected", "indexer"),
    [
        (True, 256, [64], [64], 64, 64),
        (True, 64, [32, 64], [16, 32], 32, 32),
        (True, 64, [MultipleOf(16)], [32], 32, 32),
        (True, 64, [64], [32], None, None),
        (False, 256, [64], [64], 256, 256),
        (True, 384, [MultipleOf(32)], [128, 256], 128, 256),
    ],
)
def test_get_kv_cache_layer_configs_resolves_hisparse_block_size(
    monkeypatch, enabled, block_size, main_sizes, indexer_sizes, expected, indexer
):
    """Resolve shared MLA geometry before planning; leave other specs alone."""
    specs = {
        "main": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.SPARSE,
        ),
        "indexer": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.INDEXER,
        ),
        "dense": AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        ),
    }
    layers = {}
    for name, sizes in zip(specs, [main_sizes, indexer_sizes, [block_size]]):
        backend = SimpleNamespace(
            get_name=lambda name=name: name,
            customize_spec=AttentionBackend.customize_spec,
            get_supported_kernel_block_sizes=lambda _=None, sizes=sizes: sizes,
            get_supported_kernel_block_sizes_for_layers=lambda *_, sizes=sizes: sizes,
        )
        layers[name] = SimpleNamespace(
            get_kv_cache_config=lambda _, spec=specs[name]: full_layer(spec),
            get_attn_backend=lambda backend=backend: backend,
            is_draft_layer=False,
            kv_sharing_target_layer_name=None,
        )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(
        attn_utils_module, "get_hisparse_page_layer_configs", lambda *_: {}
    )
    mamba_fit_inputs: list[dict[str, KVCacheLayerConfig]] = []

    def fit_mamba_blocks(_, layer_configs, __):
        mamba_fit_inputs.append(layer_configs)
        return layer_configs

    monkeypatch.setattr(
        attn_utils_module, "fit_mamba_blocks_to_attention", fit_mamba_blocks
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object() if enabled else None)
    )
    if expected is None:
        with pytest.raises(ValueError, match="supported by every sparse"):
            attn_utils.get_kv_cache_layer_configs(config)
        return

    resolved = attn_utils.get_kv_cache_layer_configs(config)
    assert resolved["main"].spec.block_size == expected
    assert resolved["indexer"].spec.block_size == indexer
    assert [lcs["indexer"].spec.block_size for lcs in mamba_fit_inputs] == (
        [indexer] if enabled else []
    )
    dense_backend = layers["dense"].get_attn_backend()
    assert resolved["dense"] == full_layer(
        customize_attention_spec(dense_backend, specs["dense"], "dense")
    )
    assert all(spec.block_size == block_size for spec in specs.values())


def test_resolve_hisparse_specs_before_kv_cache_layout():
    """Workers derive HiSparse's device/hot specs before the engine core
    resolves the KV cache layout, even when the other layers have mixed page
    sizes, and derive the specs the engine core lays out."""
    specs: dict[str, KVCacheLayerConfig] = {}
    for i in range(2):
        specs[f"layers.{i}.attn"] = full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=True,
                topk_buffer_width=128,
            )
        )
        specs[f"layers.{i}.indexer"] = full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
        specs[f"layers.{i}.tail"] = CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=4,
                num_kv_heads=2,
                head_size=128,
                head_size_v=0,
                dtype=torch.bfloat16,
            )
        )
        specs[f"layers.{i}.kda"] = mamba_layer(
            MambaSpec(
                shapes=((3, 6144), (16, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                block_size=64,
            ),
            num_speculative_blocks=0,
        )
    backend = SimpleNamespace(
        get_name=lambda: "sparse",
        get_supported_kernel_block_sizes=lambda _=None: [64],
    )
    layers = {name: SimpleNamespace(get_attn_backend=lambda: backend) for name in specs}
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=8192))
    vllm_config.attention_config.hisparse_config = HiSparseConfig()
    vllm_config.cache_config.enable_prefix_caching = False
    assert vllm_config.cache_config.kv_cache_layout is None

    resolved = attn_utils_module.resolve_hisparse_specs(vllm_config, specs, layers)

    vllm_config.cache_config.kv_cache_layout = KVCacheLayout.BLHNC.name
    planned = {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in get_kv_cache_groups(vllm_config, resolved)
        for name, spec in group.kv_cache_specs.items()
        if isinstance(spec, HiSparsePageSpec)
    }
    assert len(planned) == 4
    assert {
        name: lc
        for name, lc in resolved.items()
        if isinstance(lc.spec, HiSparsePageSpec)
    } == planned


def test_get_kv_cache_layer_configs_tags_draft_layers(monkeypatch):
    layer_config = full_layer(
        AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
    )
    backend = SimpleNamespace(
        customize_spec=AttentionBackend.customize_spec,
        get_supported_kernel_block_sizes=lambda _=None: [16],
        get_supported_kernel_block_sizes_for_layers=lambda *_: [16],
    )
    layers = {
        name: SimpleNamespace(
            get_kv_cache_config=lambda _: layer_config,
            get_attn_backend=lambda: backend,
            is_draft_layer=name == "draft",
            kv_sharing_target_layer_name=None,
        )
        for name in ("target", "draft")
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))

    layer_configs = attn_utils.get_kv_cache_layer_configs(config)
    assert layer_configs["draft"].is_draft and not layer_configs["target"].is_draft


class _FakeMetadataBuilder:
    def __init__(self, support: AttentionCGSupport, varlen_bound: int | None = None):
        self.support = support
        self.varlen_bound = varlen_bound

    def get_cudagraph_support(self, *_args):
        return self.support

    def get_varlen_cudagraph_max_query_len(self, *_args):
        return self.varlen_bound


class _TargetBackend:
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True


class _DraftBackend:
    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


def test_attention_checks_preserve_global_and_target_scoped_support():
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    target_group = AttentionGroup(
        _TargetBackend,
        ["target"],
        spec,
        0,
    )
    target_group.metadata_builders = [
        _FakeMetadataBuilder(AttentionCGSupport.ALWAYS)  # type: ignore[list-item]
    ]
    draft_group = AttentionGroup(
        _DraftBackend,
        ["draft"],
        spec,
        0,
    )
    draft_group.metadata_builders = [
        _FakeMetadataBuilder(AttentionCGSupport.UNIFORM_BATCH)  # type: ignore[list-item]
    ]
    groups = [[target_group, draft_group]]

    # The runner-wide execution mode must still honor the drafter's limit.
    unfiltered = get_attn_cg_support(groups, None)
    assert unfiltered.min_cg_support == AttentionCGSupport.UNIFORM_BATCH
    assert unfiltered.min_cg_attn_backend == "_DraftBackend"

    # Adaptive verification validates only the target's varlen graphs.
    target_only = get_attn_cg_support(
        groups,
        None,
        checked_layer_names={"target"},
    )
    assert target_only.min_cg_support == AttentionCGSupport.ALWAYS
    assert target_only.min_cg_attn_backend is None
    assert (
        get_query_lens_mismatch_unsupported_backend(
            groups,
            checked_layer_names={"target"},
        )
        is None
    )

    # Shared target/draft groups still participate in target-scoped checks.
    draft_group.layer_names.append("target")
    target_with_shared_group = get_attn_cg_support(
        groups,
        None,
        checked_layer_names={"target"},
    )
    assert target_with_shared_group.min_cg_support == AttentionCGSupport.UNIFORM_BATCH
    assert (
        get_query_lens_mismatch_unsupported_backend(
            groups,
            checked_layer_names={"target"},
        )
        == "_DraftBackend"
    )


def test_no_attn_metadata_layers_keep_their_layout_without_builders(monkeypatch):
    """A context-K/V-only drafter's layers keep their kernel blocks, so the cache
    layout is unchanged, but get no builders: no workspace, no CUDA graph limit
    and no metadata."""
    workspaces: list[str] = []

    def backend(name, kernel_block_sizes, cg_support, owns_workspace):
        class Builder:
            requires_block_table_width = False
            supports_update_block_table = False

            def __init__(self, *_args):
                pass

            def get_cudagraph_support(self, *_args):
                return cg_support

            def build(self, *_args, **_kwargs):
                return name

            if owns_workspace:

                def _get_workspace_buffer(self):
                    workspaces.append(name)
                    return torch.empty(0)

        return SimpleNamespace(
            __name__=name,
            full_cls_name=lambda: name,
            get_supported_kernel_block_sizes=lambda _spec=None: kernel_block_sizes,
            get_supported_kernel_block_sizes_for_layers=lambda *_: kernel_block_sizes,
            get_builder_cls=lambda: Builder,
        )

    target = backend("Target", [MultipleOf(16)], AttentionCGSupport.ALWAYS, False)
    draft = backend("Draft", [16, 32, 64], AttentionCGSupport.UNIFORM_BATCH, True)
    layers = {
        "target": SimpleNamespace(get_attn_backend=lambda: target),
        "draft": SimpleNamespace(get_attn_backend=lambda: draft),
    }
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda _config, _type, names: {name: layers[name] for name in names},
    )
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda _: {})
    spec = new_kv_cache_spec(
        block_size=256, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["target", "draft"], spec)],
    )
    vllm_config: Any = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        model_config=SimpleNamespace(max_model_len=1024),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        parallel_config=SimpleNamespace(
            use_ubatching=False, decode_context_parallel_size=1
        ),
    )

    def init(**kwargs):
        workspaces.clear()
        return attn_utils.init_attn_backend(
            kv_cache_config, vllm_config, torch.device("cpu"), **kwargs
        )

    _, cg_support, _ = init()
    assert workspaces == ["Draft"]
    assert cg_support.min_cg_support == AttentionCGSupport.UNIFORM_BATCH

    attn_groups, cg_support, kernel_block_sizes = init(
        no_attn_metadata_layer_names={"draft"}
    )
    assert workspaces == []
    assert cg_support.min_cg_support == AttentionCGSupport.ALWAYS
    assert (
        attn_utils.get_varlen_cudagraph_unsupported_backend(attn_groups, vllm_config, 4)
        is None
    )
    # The draft backend still limits the kernel block size.
    assert kernel_block_sizes == [64]
    draft_group = attn_groups[0][1]
    assert draft_group.kernel_block_size == 64
    assert not draft_group.metadata_builders

    query_start_loc = torch.tensor([0, 4], dtype=torch.int32)
    attn_metadata = attn_utils.build_attn_metadata(
        attn_groups,
        num_reqs=1,
        num_tokens=4,
        query_start_loc_gpu=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        max_query_len=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        max_seq_len=4,
        block_tables=[torch.zeros(1, 4, dtype=torch.int32)],
        slot_mappings=torch.zeros(1, 4, dtype=torch.int64),
        kv_cache_config=kv_cache_config,
    )
    assert attn_metadata == {"target": "Target"}


@pytest.mark.parametrize("pcp_partitioned", [False, True])
def test_build_attn_metadata_carries_pcp_layout(pcp_partitioned):
    """Builders read the forward's PCP layout from the common metadata instead
    of inferring it from slot-mapping lengths."""
    seen = []

    def build_metadata(common, _idx):
        seen.append(common)
        return "metadata"

    group: Any = SimpleNamespace(
        metadata_builders=[object()],
        layer_names=["attn"],
        kv_cache_spec=None,
        get_metadata_builder=lambda _idx: SimpleNamespace(
            supports_update_block_table=False
        ),
        build_metadata=build_metadata,
    )
    spec = new_kv_cache_spec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["attn"], spec)],
    )
    query_start_loc = torch.tensor([0, 4], dtype=torch.int32)

    attn_metadata = attn_utils.build_attn_metadata(
        [[group]],
        num_reqs=1,
        num_tokens=4,
        query_start_loc_gpu=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        max_query_len=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        max_seq_len=4,
        block_tables=[torch.zeros(1, 4, dtype=torch.int32)],
        slot_mappings=torch.zeros(1, 8, dtype=torch.int64),
        kv_cache_config=kv_cache_config,
        pcp_partitioned=pcp_partitioned,
    )

    assert attn_metadata == {"attn": "metadata"}
    assert [common.pcp_partitioned for common in seen] == [pcp_partitioned]


def test_varlen_cudagraph_unsupported_backend_checks_scoped_bounds():
    """ALWAYS passes without a bound, other builders need one at least as wide as
    the requested length, and NEVER fails whatever bound a builder reports."""
    config: Any = SimpleNamespace()
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )

    def group(
        backend: Any,
        layer_name: str,
        support: AttentionCGSupport,
        bound: int | None = None,
    ):
        builder: Any = _FakeMetadataBuilder(support, bound)
        attn_group = AttentionGroup(backend, [layer_name], spec, 0)
        attn_group.metadata_builders = [builder]
        return attn_group

    target = group(_TargetBackend, "target", AttentionCGSupport.ALWAYS)
    draft = group(_DraftBackend, "draft", AttentionCGSupport.UNIFORM_BATCH, 8)
    never = group(_DraftBackend, "never", AttentionCGSupport.NEVER, 8)

    unsupported = attn_utils.get_varlen_cudagraph_unsupported_backend
    assert unsupported([[target, draft]], config, 8) is None
    assert unsupported([[target, draft]], config, 9) == ("_DraftBackend", 8)
    assert (
        unsupported([[target, draft]], config, 9, checked_layer_names={"target"})
        is None
    )
    assert unsupported([[target, never]], config, 1) == ("_DraftBackend", None)


@pytest.mark.parametrize(
    "backend_qualname",
    [
        "flashinfer_mla_sparse.FlashInferMLASparseTRTLLMBackend",
        "flashinfer_mla_sparse_sm90.FlashInferMLASparseSM90Backend",
        "flashinfer_mla_sparse.FlashInferMLASparseSM120Backend",
    ],
)
@pytest.mark.parametrize("num_speculative_tokens", [0, 7])
def test_flashinfer_sparse_full_graphs_exclude_prefill_keep_varlen_decode(
    num_speculative_tokens,
    backend_qualname,
):
    """Prefill must fall back without disabling adaptive verification graphs."""
    from vllm.utils.import_utils import resolve_obj_by_qualname

    backend = resolve_obj_by_qualname(
        f"vllm.v1.attention.backends.mla.{backend_qualname}"
    )
    config: Any = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            max_num_new_slots_for_drafting=0,
        ),
    )
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    group = AttentionGroup(backend, ["target"], spec, 0)
    group.metadata_builders = [object.__new__(backend.get_builder_cls())]
    groups = [[group]]
    support = get_attn_cg_support(groups, config)
    compilation = CompilationConfig(cudagraph_mode=CUDAGraphMode.FULL)
    mode = compilation.resolve_cudagraph_mode_and_sizes(
        support.min_cg_support,
        support.min_cg_attn_backend,
        uniform_decode_query_len=1 + num_speculative_tokens,
    )
    assert mode.mixed_mode() != CUDAGraphMode.FULL
    assert mode.decode_mode() == CUDAGraphMode.FULL
    assert get_query_lens_mismatch_unsupported_backend(groups) is None
    unsupported = attn_utils.get_varlen_cudagraph_unsupported_backend
    assert unsupported(groups, config, 1 + num_speculative_tokens) is None
    assert unsupported(groups, config, 2 + num_speculative_tokens) == (
        backend.__name__,
        1 + num_speculative_tokens,
    )


@pytest.mark.parametrize(
    ("module_name", "backend_name"),
    [
        ("vllm.models.deepseek_v41.sparse_mla", "DeepseekV4FlashMLABackend"),
        (
            "vllm.models.deepseek_v41.nvidia.flashinfer_sparse",
            "DeepseekV4FlashInferMLASparseBackend",
        ),
        (
            "vllm.models.deepseek_v41.nvidia.flashinfer_sparse",
            "DeepseekSparseSWAFlashInferBackend",
        ),
        (
            "vllm.models.deepseek_v41.nvidia.flashmla",
            "DeepseekSparseSWAFlashMLABackend",
        ),
        ("vllm.models.deepseek_v41.compressor", "CompressorBackend"),
    ],
    ids=["flashmla", "flashinfer_mla", "swa_flashinfer", "swa_flashmla", "compressor"],
)
@pytest.mark.parametrize("num_speculative_tokens", [0, 7])
def test_dsv41_sparse_builders_keep_varlen_decode_graphs_only(
    module_name, backend_name, num_speculative_tokens
):
    """DSV4.1 sparse builders graph varlen decode but not prefill (#59970).

    Prefill metadata is not graph-safe, so FULL capture must degrade to uniform
    decode batches sized by the speculation width instead of every batch.
    """
    backend = getattr(importlib.import_module(module_name), backend_name)
    config: Any = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            max_num_new_slots_for_drafting=0,
        ),
    )
    spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
    )
    group = AttentionGroup(backend, ["target"], spec, 0)
    group.metadata_builders = [object.__new__(backend.get_builder_cls())]
    groups = [[group]]

    support = get_attn_cg_support(groups, config)
    assert support.min_cg_support == AttentionCGSupport.UNIFORM_BATCH
    assert support.min_cg_attn_backend == backend_name

    decode_width = 1 + num_speculative_tokens
    unsupported = attn_utils.get_varlen_cudagraph_unsupported_backend
    assert unsupported(groups, config, decode_width) is None
    assert unsupported(groups, config, decode_width + 1) == (
        backend_name,
        decode_width,
    )


def test_get_kv_sharing_fast_prefill_eligible_layers(monkeypatch: pytest.MonkeyPatch):
    """Fast prefill applies to the contiguous suffix of KV-sharing layers.

    Draft-model layers register after the target model's and may share KV, so
    they must not extend (or break) the target's eligible suffix.
    """

    def check(
        layer_names: list[str],
        shared: dict[str, str],
        draft_layer_names: set[str] | None = None,
    ) -> set[str]:
        monkeypatch.setattr(
            attn_utils,
            "get_layers_from_vllm_config",
            lambda *a, **k: {name: None for name in layer_names},
        )
        monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *a: shared)
        vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(kv_sharing_fast_prefill=True)
        )
        return attn_utils.get_kv_sharing_fast_prefill_eligible_layers(
            vllm_config, draft_layer_names
        )

    # No KV sharing: nothing is eligible.
    assert check(["t0", "t1"], {}) == set()

    # Trailing run of sharing layers (YOCO-style second half).
    assert check(["t0", "t1", "t2", "t3"], {"t2": "t1", "t3": "t1"}) == {"t2", "t3"}

    # A non-sharing layer after a sharing one breaks the suffix.
    assert check(["t0", "t1", "t2", "t3"], {"t1": "t0", "t3": "t0"}) == {"t3"}

    # KV-sharing draft layers at the end are collected without an exclusion...
    assert check(
        ["t0", "t1", "t2", "t3", "d0", "d1"],
        {"t2": "t1", "t3": "t1", "d0": "t1", "d1": "t1"},
    ) == {"t2", "t3", "d0", "d1"}

    # ...so the runner excludes them: skipped, not collected, and they do not
    # break the target's trailing run.
    assert check(
        ["t0", "t1", "t2", "t3", "d0", "d1"],
        {"t2": "t1", "t3": "t1", "d0": "t1", "d1": "t1"},
        draft_layer_names={"d0", "d1"},
    ) == {"t2", "t3"}

    # Feature flag off: nothing is eligible even with sharing layers.
    monkeypatch.setattr(
        attn_utils, "get_layers_from_vllm_config", lambda *a, **k: {"t0": None}
    )
    monkeypatch.setattr(
        attn_utils, "get_shared_kv_cache_layers", lambda *a: {"t0": "t0"}
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False)
    )
    assert attn_utils.get_kv_sharing_fast_prefill_eligible_layers(vllm_config) == set()


def test_fast_prefill_skips_lora_batches():
    """LoRA batches fall back, and subsequent base batches still use fast prefill."""
    manager = MagicMock(device="cpu")
    manager.dispatch.return_value = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4, num_reqs=None
    )
    helper = FastPrefillHelper(manager, max_num_tokens=8)
    logits_indices = torch.tensor([3, 7], dtype=torch.int32)
    for num_active_loras in (0, 1, 2, 0):
        manager.dispatch.reset_mock()
        metadata = helper.prepare(
            logits_indices,
            num_reqs=2,
            cu_num_logits_np=np.array([0, 1, 2], dtype=np.int32),
            has_prefill=True,
            batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.PIECEWISE,
                num_tokens=8,
                num_reqs=2,
                num_active_loras=num_active_loras,
            ),
            num_active_loras=num_active_loras,
        )

        if num_active_loras:
            assert metadata is None
            manager.dispatch.assert_not_called()
        else:
            assert metadata is not None
            assert metadata.num_logits_indices == 2
            torch.testing.assert_close(
                metadata.logits_indices_padded,
                torch.tensor([3, 7, 7, 7], dtype=torch.int32),
            )
            assert metadata.max_logits_per_req == 1


def test_fast_prefill_helper_guards_and_logits_cg_mode():
    manager = MagicMock(device="cpu", use_breakable_cg=False)
    helper = FastPrefillHelper(manager, max_num_tokens=8)
    base_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=8, num_reqs=2
    )
    logits_indices = torch.tensor([3, 7], dtype=torch.int32)
    cu_num_logits = np.array([0, 1, 2], dtype=np.int32)

    # 1. num_logits >= num_tokens skips fast prefill (e.g. 1-token prefill/extend).
    assert (
        helper.prepare(
            logits_indices,
            num_reqs=2,
            cu_num_logits_np=cu_num_logits,
            has_prefill=True,
            batch_desc=base_desc,
            num_tokens=2,
        )
        is None
    )

    # 2. needs_prompt_logprobs skips fast prefill.
    assert (
        helper.prepare(
            logits_indices,
            num_reqs=2,
            cu_num_logits_np=cu_num_logits,
            has_prefill=True,
            batch_desc=base_desc,
            needs_prompt_logprobs=True,
        )
        is None
    )

    # 3. use_breakable_cg=True skips fast prefill.
    manager.use_breakable_cg = True
    assert (
        helper.prepare(
            logits_indices,
            num_reqs=2,
            cu_num_logits_np=cu_num_logits,
            has_prefill=True,
            batch_desc=base_desc,
        )
        is None
    )
    manager.use_breakable_cg = False

    # 4. num_logits == 0 returns empty metadata cleanly without crashing.
    empty_meta = helper.prepare(
        torch.empty(0, dtype=torch.int32),
        num_reqs=2,
        cu_num_logits_np=np.array([0, 0, 0], dtype=np.int32),
        has_prefill=True,
        batch_desc=base_desc,
    )
    assert empty_meta is not None
    assert empty_meta.num_logits_indices == 0
    assert empty_meta.logits_indices_padded.numel() == 0
    assert empty_meta.max_logits_per_req == 0
    assert empty_meta.logits_cg_mode == CUDAGraphMode.NONE

    # 5. Captured PIECEWISE size sets logits_cg_mode=PIECEWISE and pads.
    manager.dispatch.return_value = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=4, num_reqs=None
    )
    pw_meta = helper.prepare(
        logits_indices,
        num_reqs=2,
        cu_num_logits_np=cu_num_logits,
        has_prefill=True,
        batch_desc=base_desc,
        num_tokens=8,
        allow_cudagraph=True,
    )
    assert pw_meta is not None
    assert pw_meta.logits_cg_mode == CUDAGraphMode.PIECEWISE
    assert pw_meta.logits_indices_padded.shape[0] == 4

    # 6. allow_cudagraph=False or non-PIECEWISE dispatch keeps unpadded NONE mode.
    eager_meta = helper.prepare(
        logits_indices,
        num_reqs=2,
        cu_num_logits_np=cu_num_logits,
        has_prefill=True,
        batch_desc=base_desc,
        num_tokens=8,
        allow_cudagraph=False,
    )
    assert eager_meta is not None
    assert eager_meta.logits_cg_mode == CUDAGraphMode.NONE
    assert eager_meta.logits_indices_padded.shape[0] == 2

    manager.dispatch.return_value = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=2, num_reqs=2
    )
    uncaptured_meta = helper.prepare(
        logits_indices,
        num_reqs=2,
        cu_num_logits_np=cu_num_logits,
        has_prefill=True,
        batch_desc=base_desc,
        num_tokens=8,
        allow_cudagraph=True,
    )
    assert uncaptured_meta is not None
    assert uncaptured_meta.logits_cg_mode == CUDAGraphMode.NONE
    assert uncaptured_meta.logits_indices_padded.shape[0] == 2

    # Oversized dispatch (> max_num_tokens) must also stay NONE and unpadded.
    manager.dispatch.return_value = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.PIECEWISE, num_tokens=16, num_reqs=None
    )
    oversized_meta = helper.prepare(
        logits_indices,
        num_reqs=2,
        cu_num_logits_np=cu_num_logits,
        has_prefill=True,
        batch_desc=base_desc,
        num_tokens=8,
        allow_cudagraph=True,
    )
    assert oversized_meta is not None
    assert oversized_meta.logits_cg_mode == CUDAGraphMode.NONE
    assert oversized_meta.logits_indices_padded.shape[0] == 2

    # 7. allow_host_cu_num_logits toggles cu_num_logits_np propagation.
    assert pw_meta.cu_num_logits_np is not None
    assert pw_meta.cu_num_logits_np.tolist() == [0, 1, 2]
    no_host_cu_meta = helper.prepare(
        logits_indices,
        num_reqs=2,
        cu_num_logits_np=cu_num_logits,
        has_prefill=True,
        batch_desc=base_desc,
        num_tokens=8,
        allow_host_cu_num_logits=False,
    )
    assert no_host_cu_meta is not None
    assert no_host_cu_meta.cu_num_logits_np is None


@pytest.mark.parametrize("for_capture", [False, True])
def test_build_attn_metadata_same_group_decode_cache(for_capture: bool):
    from vllm.v1.attention.backends.utils import create_fast_prefill_custom_backend
    from vllm.v1.worker.gpu.attn_utils import FastPrefillBatchMetadata

    class _BaseBackend(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "BASE"

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            return MagicMock

    class _OtherBackend(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "OTHER"

        @staticmethod
        def get_impl_cls():
            raise NotImplementedError

        @staticmethod
        def get_builder_cls():
            return MagicMock

    fast_backend = create_fast_prefill_custom_backend("FastPrefill", _BaseBackend)
    spec = new_kv_cache_spec(block_size=16)
    kv_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["l0", "l1"], spec)],
    )

    def _make_group(
        backend,
        layers,
        num_heads_q=8,
        kernel_block_size=None,
        kernel_block_stride=0,
        build_extra=None,
    ):
        builder = MagicMock()
        builder.supports_update_block_table = False
        builder.kv_sharing_workspace = None

        def _make_built(*a, **k):
            obj = SimpleNamespace(layer=layers[0])
            if build_extra:
                for ek, ev in build_extra.items():
                    setattr(obj, ek, ev)
            return obj

        builder.build.side_effect = _make_built
        builder.build_for_cudagraph_capture.side_effect = lambda *a, **k: (
            SimpleNamespace(layer=layers[0], capture=True, **(build_extra or {}))
        )
        group = AttentionGroup(
            backend=backend,
            layer_names=layers,
            kv_cache_spec=spec,
            kv_cache_group_id=0,
            kernel_block_size=kernel_block_size,
            kernel_block_stride=kernel_block_stride,
            num_heads_q=num_heads_q,
        )
        if kernel_block_size is not None:
            group.kernel_block_table = torch.zeros((1, 1, 4), dtype=torch.int32)
            group.kernel_block_offsets = torch.arange(2, dtype=torch.int32)
        group.metadata_builders = [builder]
        return group, builder

    g0, b0 = _make_group(_BaseBackend, ["l0"], num_heads_q=8, kernel_block_size=None)
    g1, b1 = _make_group(fast_backend, ["l1"], num_heads_q=8, kernel_block_size=None)

    qsl = torch.tensor([0, 1], dtype=torch.int32)
    seq_lens = torch.tensor([4], dtype=torch.int32)
    block_tables = [torch.zeros((1, 2), dtype=torch.int32)]
    slot_mappings = torch.zeros((1, 1), dtype=torch.int64)

    # When fast_prefill is None, g1 reuses g0's metadata in BOTH capture and replay!
    meta = attn_utils.build_attn_metadata(
        attn_groups=[[g0, g1]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=1,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta["l0"] is meta["l1"]
    if for_capture:
        assert b0.build_for_cudagraph_capture.call_count == 1
        assert b1.build_for_cudagraph_capture.call_count == 0
    else:
        assert b0.build.call_count == 1
        assert b1.build.call_count == 0

    # Differing num_heads_q, kernel_block_size, or backend must NOT share.
    g_diff_heads, b_diff_heads = _make_group(
        fast_backend, ["l1"], num_heads_q=16, kernel_block_size=None
    )
    b0.build.reset_mock()
    b0.build_for_cudagraph_capture.reset_mock()
    meta_diff = attn_utils.build_attn_metadata(
        attn_groups=[[g0, g_diff_heads]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=1,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta_diff["l0"] is not meta_diff["l1"]
    if for_capture:
        assert b_diff_heads.build_for_cudagraph_capture.call_count == 1
    else:
        assert b_diff_heads.build.call_count == 1

    # Differing underlying backend must NOT share.
    g_diff_backend, b_diff_backend = _make_group(
        _OtherBackend, ["l1"], num_heads_q=8, kernel_block_size=None
    )
    meta_diff_backend = attn_utils.build_attn_metadata(
        attn_groups=[[g0, g_diff_backend]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=1,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta_diff_backend["l0"] is not meta_diff_backend["l1"]

    # When fast_prefill is armed, g1 builds its own metadata and sees logits_cg_mode.
    if not for_capture:
        b0.build.reset_mock()
        b1.build.reset_mock()
        fp = FastPrefillBatchMetadata(
            logits_indices_padded=torch.tensor([0], dtype=torch.int32),
            num_logits_indices=1,
            max_logits_per_req=1,
            logits_cg_mode=CUDAGraphMode.PIECEWISE,
        )
        meta_fp = attn_utils.build_attn_metadata(
            attn_groups=[[g0, g1]],
            num_reqs=1,
            num_tokens=4,
            query_start_loc_gpu=torch.tensor([0, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
            max_query_len=4,
            seq_lens=seq_lens,
            max_seq_len=4,
            block_tables=block_tables,
            slot_mappings=torch.zeros((1, 4), dtype=torch.int64),
            kv_cache_config=kv_config,
            fast_prefill=fp,
        )
        assert meta_fp["l0"] is not meta_fp["l1"]
        assert b0.build.call_count == 1
        assert b1.build.call_count == 1
        passed_common = b1.build.call_args.args[1]
        assert passed_common.logits_cg_mode == CUDAGraphMode.PIECEWISE

    # Differing kernel_block_stride must NOT share.
    g_diff_stride, _ = _make_group(
        fast_backend,
        ["l1"],
        num_heads_q=8,
        kernel_block_size=None,
        kernel_block_stride=2,
    )
    meta_diff_stride = attn_utils.build_attn_metadata(
        attn_groups=[[g0, g_diff_stride]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=1,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta_diff_stride["l0"] is not meta_diff_stride["l1"]

    # max_query_len > 1 must NOT share even when fast_prefill is None.
    meta_prefill_fallback = attn_utils.build_attn_metadata(
        attn_groups=[[g0, g1]],
        num_reqs=1,
        num_tokens=3,
        query_start_loc_gpu=torch.tensor([0, 3], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 3], dtype=torch.int32),
        max_query_len=3,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=torch.zeros((1, 3), dtype=torch.int64),
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta_prefill_fallback["l0"] is not meta_prefill_fallback["l1"]

    # Metadata with per-layer k_scale/v_scale (ROCm FP8 shuffle) must NOT share.
    g0_fp8, _ = _make_group(_BaseBackend, ["l0"], build_extra={"k_scale": {"l0": 1.0}})
    g1_fp8, _ = _make_group(fast_backend, ["l1"], build_extra={"k_scale": {"l1": 1.0}})
    meta_fp8 = attn_utils.build_attn_metadata(
        attn_groups=[[g0_fp8, g1_fp8]],
        num_reqs=1,
        num_tokens=1,
        query_start_loc_gpu=qsl,
        query_start_loc_cpu=qsl,
        max_query_len=1,
        seq_lens=seq_lens,
        max_seq_len=4,
        block_tables=block_tables,
        slot_mappings=slot_mappings,
        kv_cache_config=kv_config,
        for_cudagraph_capture=for_capture,
        fast_prefill=None,
    )
    assert meta_fp8["l0"] is not meta_fp8["l1"]


class _FakeSharedHostRegion:
    def __init__(self) -> None:
        self.abort_calls = 0
        self.base_tensor = torch.empty(1, dtype=torch.int8)

    def abort_startup_cleanup(self) -> None:
        self.abort_calls += 1


@pytest.mark.skipif(not _has_hisparse_ops(), reason="HiSparse CUDA ops not compiled")
def test_profiling_cleanup_keeps_host_pool_for_real_kv_cache():
    """The real KV cache must reuse the profiling host pool, not pin it again."""
    from vllm.config import DeviceConfig, VllmConfig
    from vllm.platforms import current_platform
    from vllm.v1.hisparse.runtime import (
        HiSparseCacheHandle,
        HiSparseRuntime,
        ResolvedHiSparseConfig,
        release_pinned_state,
    )

    config = VllmConfig(device_config=DeviceConfig(device=current_platform.device_type))
    kv_config = KVCacheConfig(num_blocks=1, kv_cache_groups=[], kv_cache_tensors=[])
    pool = attn_utils_module.get_hisparse_host_pool(config, kv_config)
    backing = pool.allocate(4096)
    assert pool.registered is not None
    registered_pointer = pool.registered.data_ptr()
    runtime = HiSparseRuntime(
        config=ResolvedHiSparseConfig(top_k=4, device_buffer_size=5, max_union_rows=5),
        max_num_reqs=2,
        row_width=8,
        kv_dtype=torch.float32,
        device=current_platform.device_type,
    )
    cache = HiSparseCacheHandle(runtime)
    layer = torch.nn.Module()
    layer.hisparse_cache = cache
    try:
        runtime.bind_host_cache(
            backing.view(torch.float32).view(-1, 64, 8),
            registered_host_pool=pool.registered,
        )
        runtime.host_pool = pool
        attn_utils_module.unbind_hisparse_caches({"layer": layer})

        assert not hasattr(runtime, "_host_cache")
        assert runtime.host_pool is None
        reused = attn_utils_module.get_hisparse_host_pool(config, kv_config)
        assert reused is pool
        assert reused.allocate(4096) is backing
        assert reused.registered is not None
        assert reused.registered.data_ptr() == registered_pointer
    finally:
        torch.accelerator.synchronize()
        cache.unbind_cache()
        release_pinned_state(pool.pinned, pool.shared_region)
        hisparse_runtime_module.drop_hisparse_host_pool(config)


@pytest.mark.parametrize("failure_phase", ["allocation", "views", "binding", "buffers"])
@pytest.mark.parametrize("shared", [False, True])
def test_init_hisparse_rolls_back_host_pool(monkeypatch, failure_phase, shared):
    """Failed initialization must release shared or private registrations."""

    class Backend(CUDAHiSparseBackend):
        def prepare_kv_cache_views(self, *args):
            if failure_phase == "views":
                raise RuntimeError("initialization failed")

    backend = Backend()
    monkeypatch.setattr(attn_utils_module, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(
        hisparse_runtime_module, "get_hisparse_backend", lambda: backend
    )
    region = _FakeSharedHostRegion()
    registered = torch.empty(4096, dtype=torch.int8)
    cudart = MagicMock()
    cudart.cudaHostUnregister.return_value = 0
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(host_memory, "_cudart", lambda: cudart)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=1),
        instance_id="rollback",
    )
    pools = []

    def allocate(*args, **kwargs):
        pools.append(args[-1])
        if shared:
            args[-1].shared_region = region
        else:
            args[-1].registered = registered
            args[-1].backing = registered[:8]
        args[-1].pinned = [registered]
        if failure_phase == "allocation":
            raise RuntimeError("initialization failed")
        return {}

    def bind(**kwargs):
        if failure_phase == "binding":
            raise RuntimeError("initialization failed")
        return []

    def buffers(*args, **kwargs):
        raise RuntimeError("initialization failed")

    monkeypatch.setattr(attn_utils_module, "allocate_hisparse_kv_caches", allocate)
    monkeypatch.setattr(attn_utils_module, "bind_hisparse_kv_caches", bind)
    monkeypatch.setattr(
        attn_utils_module, "initialize_hisparse_runtime_buffers", buffers
    )
    with pytest.raises(RuntimeError, match="initialization failed"):
        attn_utils_module.init_hisparse_kv_cache(
            SimpleNamespace(),
            torch.device("cpu"),
            [],
            vllm_config,
            {},
            SimpleNamespace(),
        )
    assert region.abort_calls == int(shared)
    cudart.cudaHostUnregister.assert_called_once_with(registered.data_ptr())
    assert attn_utils_module.get_hisparse_host_pool(vllm_config, None) is not pools[0]
    hisparse_runtime_module.drop_hisparse_host_pool(vllm_config)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_split_padded_pages_preserves_manager_block_boundaries(layout, ratio):
    # TP8 hybrid attention: 512 tokens occupy 512 KiB in a 1280 KiB page.
    spec = AttentionSpec(
        block_size=512,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
        page_size_padded=1310720,
    )
    num_blocks, num_layers = 3, 2
    raw = torch.zeros(num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8)
    caches = dense_kv_cache_views(
        raw,
        spec,
        num_blocks,
        num_layers,
        layout,
        kernel_block_size=spec.block_size // ratio,
    )
    page_bytes = spec.page_size_bytes // ratio
    content_bytes = spec.real_page_size_bytes // ratio
    for layer, cache in enumerate(caches):
        assert cache.shape == (num_blocks * ratio, 1, 512 // ratio, 512)
        assert cache.stride(0) * cache.element_size() == page_bytes
        for block in range(num_blocks * ratio):
            cache[block].fill_(1 + layer * num_blocks * ratio + block)
    pages = raw.view(-1, page_bytes)
    assert torch.count_nonzero(pages[:, content_bytes:]) == 0
    for layer, cache in enumerate(caches):
        for block in range(num_blocks * ratio):
            assert torch.all(cache[block] == 1 + layer * num_blocks * ratio + block)
    expected = [cache[:ratio].clone() for cache in caches]
    copy_kv_cache_blocks_inplace(
        caches, num_blocks, [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)]
    )
    for cache, want in zip(caches, expected):
        torch.testing.assert_close(cache[2 * ratio : 3 * ratio], want)


def test_split_padded_pages_rejects_nonuniform_kernel_pages():
    spec = AttentionSpec(
        block_size=48,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
        page_size_padded=1024,
    )
    with pytest.raises(AssertionError, match="equal kernel pages"):
        compute_layout_strides(spec, 3, 1, KVCacheLayout.LBHNC, kernel_block_size=16)


def test_split_padded_pages_rejects_interleaved_layers():
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
        page_size_padded=768,
    )
    raw = torch.zeros(3 * 2 * spec.page_size_bytes, dtype=torch.int8)
    with pytest.raises(ValueError, match="contiguous pages"):
        dense_kv_cache_views(raw, spec, 3, 2, KVCacheLayout.BLHNC, kernel_block_size=8)


def test_reshape_padded_kv_cache_strides_by_padded_page():
    num_blocks = 3
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
        page_size_padded=384,
    )
    assert spec.real_page_size_bytes == 256

    raw = torch.zeros(spec.page_size_bytes * num_blocks, dtype=torch.int8)
    (kv_cache,) = dense_kv_cache_views(raw, spec, num_blocks, 1, KVCacheLayout.LBHNC)

    elem_size = 4  # float32
    # Content dim packs K and V: 2 * head_size.
    assert kv_cache.shape == (num_blocks, 1, 16, 2 * spec.head_size)
    assert kv_cache.dtype == spec.dtype
    assert spec.page_size_padded is not None
    assert kv_cache.stride(0) == spec.page_size_padded // elem_size
    assert kv_cache[1].storage_offset() == spec.page_size_padded // elem_size
    # Within one block the (unpadded) content stays compact.
    assert kv_cache[0].is_contiguous()


@pytest.mark.parametrize(
    (
        "kernel_block_sizes",
        "expected_num_blocks",
        "expected_num_states",
    ),
    [
        (None, 4, 64),
        ([256], 4, 64),
        ([64], 16, 16),
    ],
)
def test_allocate_compressed_mla_cache(
    kernel_block_sizes: list[int] | None,
    expected_num_blocks: int,
    expected_num_states: int,
):
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    num_pages = 4
    config = KVCacheConfig(
        num_blocks=num_pages,
        kv_cache_tensors=[
            KVCacheTensor(
                size=num_pages * spec.page_size_bytes,
                layers=["layer.0"],
                layer_stride=num_pages * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
        ],
        kv_cache_groups=[new_kv_cache_group(["layer.0"], spec)],
    )

    caches = allocate_kv_cache(
        config, torch.device("cpu"), KVCacheLayout.LBHNC, kernel_block_sizes
    )

    assert caches["layer.0"].shape == (expected_num_blocks, 1, expected_num_states, 128)


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
    ),
]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_copy_kv_cache_blocks_shared_storage(layout: KVCacheLayout, device: str):
    num_blocks = 4
    num_layers = 2
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8, device=device
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)

    for layer_idx, cache in enumerate(caches):
        for block_idx in range(num_blocks):
            cache[block_idx].fill_(10 * layer_idx + block_idx)

    expected = [[cache[i].clone() for i in range(num_blocks)] for cache in caches]
    copies = [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)]

    copy_kv_cache_blocks_inplace(caches, num_blocks, copies)

    for layer_idx, cache in enumerate(caches):
        torch.testing.assert_close(cache[2], expected[layer_idx][0])
        torch.testing.assert_close(cache[1], expected[layer_idx][1])


def test_fixed_block_stride_propagates_outward_in_lhbnc():
    num_blocks = 3
    num_layers = 2
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
    )
    natural = compute_layout_strides(spec, num_blocks, num_layers, KVCacheLayout.LHBNC)
    block_stride = natural[1] + 8

    strides = compute_layout_strides(
        spec,
        num_blocks,
        num_layers,
        KVCacheLayout.LHBNC,
        fixed_strides=(None, block_stride, None, None, None),
    )

    assert strides[1] == block_stride
    assert strides[2] == block_stride * num_blocks
    assert strides[0] == strides[2] * spec.num_heads


@pytest.mark.parametrize("device", _DEVICES)
def test_copy_kv_cache_blocks_separate_head_groups(device: str):
    # LHBNC stores each head group separately, so a block's bytes are scattered
    # across L*H regions.
    layout = KVCacheLayout.LHBNC
    num_blocks = 4
    num_layers = 2
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
        num_head_slots=2,
        state_content_bytes=2 * 2 * 4,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8, device=device
    )
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)

    for layer_idx, cache in enumerate(caches):
        for block_idx in range(num_blocks):
            for head_idx in range(cache.shape[1]):
                cache[block_idx, head_idx].fill_(
                    100 * layer_idx + 10 * head_idx + block_idx
                )

    expected = [[cache[i].clone() for i in range(num_blocks)] for cache in caches]
    copy_kv_cache_blocks_inplace(
        caches,
        num_blocks,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)],
    )

    for layer_idx, cache in enumerate(caches):
        torch.testing.assert_close(cache[2], expected[layer_idx][0])
        torch.testing.assert_close(cache[1], expected[layer_idx][1])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
    "layout,num_layers",
    [
        (KVCacheLayout.LBHNC, 2),
        # Splitting needs a manager block to be one dense page, which a
        # block-outermost layout only gives when the block holds one layer.
        (KVCacheLayout.BLHNC, 1),
    ],
)
def test_copy_kv_cache_blocks_with_virtual_block_splitting(
    layout: KVCacheLayout, num_layers: int, device: str
):
    num_blocks = 4
    physical_per_logical = 2
    spec = AttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
    )
    raw = torch.zeros(
        num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8, device=device
    )
    caches = dense_kv_cache_views(
        raw,
        spec,
        num_blocks,
        num_layers,
        layout,
        kernel_block_size=spec.block_size // physical_per_logical,
    )

    for layer_idx, cache in enumerate(caches):
        for block_idx in range(cache.shape[0]):
            cache[block_idx].fill_(100 * layer_idx + block_idx)
    expected = [[cache[i].clone() for i in range(cache.shape[0])] for cache in caches]

    copy_kv_cache_blocks_inplace(
        caches,
        num_blocks,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)],
    )

    dst_start = 2 * physical_per_logical
    for layer_idx, cache in enumerate(caches):
        for physical_idx in range(physical_per_logical):
            torch.testing.assert_close(
                cache[dst_start + physical_idx], expected[layer_idx][physical_idx]
            )


def test_allocate_hisparse_kv_caches_host_pool_and_view_less_specs():
    """Host tensors get their own backing; view-less specs keep the raw one."""
    spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float32)
    page = spec.page_size_bytes
    device = HiSparseDeviceManager.layer_config(
        HiSparsePageSpec(block_size=2, page_size=page)
    )
    device_size = 4 * page
    config = KVCacheConfig(
        num_blocks=4,
        hisparse_host_num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=3 * page,
                layers=["source"],
                layer_stride=3 * page,
                block_stride=page,
                host_resident=True,
            ),
            KVCacheTensor(
                size=device_size,
                layers=["indexer"],
                layer_stride=device_size,
                block_stride=page,
            ),
            KVCacheTensor(
                size=device_size,
                layers=["device"],
                layer_stride=device_size,
                block_stride=page,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(
                ["source"], HiSparseHostManager.layer_config(spec), host_resident=True
            ),
            new_kv_cache_group(["indexer"], spec),
            new_kv_cache_group(["device"], device),
        ],
    )
    host_buffers: list[torch.Tensor] = []
    host_pool = SimpleNamespace(registered=None)

    def host_allocator(size: int) -> torch.Tensor:
        # The registered range starts at the backing and may extend past it.
        host_pool.registered = torch.zeros(size + page, dtype=torch.int8)
        host_buffers.append(host_pool.registered[:size])
        return host_buffers[-1]

    host_pool.allocate = host_allocator
    caches = allocate_hisparse_kv_caches(
        config, torch.device("cpu"), KVCacheLayout.LBHNC, [2, 2, 2], host_pool
    )
    assert len(config.kv_cache_tensors) == 3

    assert [buf.numel() for buf in host_buffers] == [3 * page]
    # Transports register the host pool's own tensor, not the views' bytes.
    (host_reg,) = caches.memory.registration_tensors[1]
    assert host_reg is host_pool.registered
    assert caches.memory.base_tensors[1] is host_buffers[0]
    assert caches["source"].shape[0] == 3
    assert (
        caches["source"].untyped_storage().data_ptr()
        == host_buffers[0].untyped_storage().data_ptr()
    )
    assert caches["indexer"].shape[0] == 4
    backing = caches["device"]
    assert backing.dtype == torch.int8 and backing.numel() >= device_size
    assert (
        backing.untyped_storage().data_ptr()
        == caches["indexer"].untyped_storage().data_ptr()
    )


def test_bind_hisparse_full_kv_preserves_token_head_and_kv_rows():
    """The row copy data plane sees all heads' K/V without copying host storage."""
    spec = AttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.bfloat16,
        topk_buffer_width=2,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    pages = [("layer", spec, HiSparseHostManager.config(), True)]
    for suffix, page_spec_cls, manager_config in (
        ("device", HiSparsePageSpec, HiSparseDeviceManager.config()),
        ("hot", HiSparseHotPageSpec, HiSparseHotManager.config(blocks_per_request=2)),
    ):
        page_spec = page_spec_cls(block_size=2, page_size=32)
        pages.append((f"layer.hisparse_{suffix}", page_spec, manager_config, False))
    config = KVCacheConfig(
        num_blocks=4,
        hisparse_host_num_blocks=3,
        kv_cache_tensors=[
            KVCacheTensor(
                size=96 if host else 128,
                layers=[name],
                layer_stride=32,
                block_stride=32,
                host_resident=host,
            )
            for name, _, _, host in pages
        ],
        kv_cache_groups=[
            new_kv_cache_group([name], page_spec, manager, host_resident=host)
            for name, page_spec, manager, host in pages
        ],
    )
    host_backing = torch.zeros(96, dtype=torch.int8)
    host_pool = SimpleNamespace(
        allocate=lambda size: host_backing,
        registered=host_backing,
        shared_region=None,
    )
    caches = allocate_hisparse_kv_caches(
        config, torch.device("cpu"), KVCacheLayout.BLNHC, [2, 2, 2], host_pool
    )
    # Exercise the real bind methods on CPU without starting GPU streams.
    runtime = object.__new__(HiSparseRuntime)
    runtime.row_width = 8
    runtime.kv_dtype = torch.bfloat16
    runtime.backend = CUDAHiSparseBackend()
    runtime.is_group_leader = True
    runtime.index_group = SimpleNamespace(
        followers=[],
        device_global_indices=torch.full((1, 2), -1),
        lru_slots=torch.arange(2),
        swap_stats=torch.zeros(2),
    )
    handle = HiSparseCacheHandle(runtime)
    # Distinct block/token/head/K/V values in the canonical attention view
    # detect a silent head/token transpose in the row-copy view.
    tagged_rows = torch.arange(48, dtype=torch.float32).view(3, 2, 2, 4)
    caches["layer"].copy_(tagged_rows.to(torch.bfloat16).transpose(1, 2))

    attn_utils_module.bind_hisparse_kv_caches(
        forward_context={
            "layer": SimpleNamespace(hisparse_cache=handle, is_draft_layer=False)
        },
        kv_cache_config=config,
        kv_caches=caches,
        block_tables=SimpleNamespace(
            input_block_tables=[torch.tensor([[1, 2]], dtype=torch.int32)] * 3,
            slot_mappings=[torch.arange(2, dtype=torch.int64)] * 3,
        ),
        host_pool=host_pool,
    )

    assert runtime.host_cache.data_ptr() == caches["layer"].data_ptr()
    torch.testing.assert_close(runtime.host_cache.float(), tagged_rows.view(6, 8))


class _TableBuilder:
    requires_block_table_width = False
    supports_update_block_table = False

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        self.kv_cache_spec = kv_cache_spec

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return common_attn_metadata.block_table_tensor


_VLLM_CONFIG = SimpleNamespace(
    model_config=SimpleNamespace(max_model_len=8192),
    scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
    parallel_config=SimpleNamespace(decode_context_parallel_size=1),
)


def _packed_group(
    tokens_per_state, row_bytes, supported_sizes, spec_cls=MLAAttentionSpec
):
    spec = spec_cls(
        block_size=1024,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.uint8,
        state_content_bytes=row_bytes,
        tokens_per_state=tokens_per_state,
    )
    backend = SimpleNamespace(
        get_builder_cls=lambda: _TableBuilder,
        get_supported_kernel_block_sizes=lambda _=None: supported_sizes,
        get_supported_kernel_block_sizes_for_layers=lambda *_: supported_sizes,
        get_name=lambda: "FAKE",
        customize_spec=lambda spec: spec,
    )
    return AttentionGroup(backend, ["layer.0"], spec, 0)


def _kv_cache_group(group):
    return new_kv_cache_group(group.layer_names, group.kv_cache_spec)


def test_packed_compressed_group_gets_kernel_block_table():
    """A packed indexer cache whose kernel needs 64-state pages gets a table and
    a bound view in kernel blocks that address the same packed-block rows."""
    row, stride_rows = 132, 5 * 64
    group = _packed_group(4, row, [128, 256])
    group.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=1024,
        kv_cache_group=_kv_cache_group(group),
    )
    assert group.get_metadata_builder().kv_cache_spec.block_size == 256

    backing = torch.arange(3 * stride_rows).repeat_interleave(row)
    manager = backing.view(3, 1, stride_rows, row)[:, :, :256]
    pages = map_kv_caches_to_kernel_blocks({"layer.0": manager}, [group])["layer.0"]
    metadata = create_common_attn_metadata(BatchSpec([2048], [1]), 1024, "cpu")
    metadata.block_table_tensor = torch.tensor([[0, 2]], dtype=torch.int32)
    table = group.build_metadata(metadata)
    assert table.tolist() == [[0, 1, 2, 3, 10, 11, 12, 13]]
    assert torch.equal(pages[table[0, 4:], 0].flatten(0, 1), manager[2, 0])


def test_split_group_maps_manager_block_table():
    """Groups split in a dense layout keep manager block tables; builders get
    b * blocks_per_kv_block + j against the view allocated in kernel blocks."""
    group = _packed_group(4, 132, [128, 256])
    group.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=256,
        kv_cache_group=_kv_cache_group(group),
    )
    kernel_view = torch.zeros(12, 1, 64, 132)
    bound = map_kv_caches_to_kernel_blocks({"layer.0": kernel_view}, [group])
    assert bound["layer.0"] is kernel_view

    metadata = create_common_attn_metadata(BatchSpec([2048], [1]), 1024, "cpu")
    metadata.block_table_tensor = torch.tensor([[0, 2]], dtype=torch.int32)
    table = group.build_metadata(metadata)
    assert table.tolist() == [[0, 1, 2, 3, 8, 9, 10, 11]]


class _DraftAwareBackend:
    """Takes 512-token kernel pages, except on the draft layer."""

    @staticmethod
    def get_supported_kernel_block_sizes_for_layers(kv_cache_spec, layer_names):
        return [64] if "draft" in layer_names else [64, 512]

    get_builder_cls = staticmethod(lambda: _TableBuilder)
    get_name = staticmethod(lambda: "DRAFT_AWARE")


def test_kernel_block_sizes_follow_each_groups_layers():
    """A target and a draft attention group share one KV cache group. Kernel
    block selection asks the backend about each group's own layers."""
    spec = AttentionSpec(
        block_size=512, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    target = AttentionGroup(_DraftAwareBackend, ["target"], spec, 0)
    draft = AttentionGroup(_DraftAwareBackend, ["draft"], spec, 0)
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                kv_cache_specs={"target": spec, "draft": spec},
                block_size=512,
                layer_names=[],
            )
        ],
        kv_cache_tensors=[],
    )
    assert prepare_kernel_block_sizes(kv_cache_config, [[target]]) == [512]
    assert prepare_kernel_block_sizes(kv_cache_config, [[target, draft]]) == [64]

    draft.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=512,
        kv_cache_group=_kv_cache_group(draft),
    )
    assert draft.kernel_block_size == 64


@pytest.mark.parametrize(
    ("block_size", "page_states"), [(1024, 64), (384, 32), (256, 0)]
)
def test_split_blocks_align_to_kernel_blocks(block_size, page_states):
    """Backends taking only fixed kernel blocks align packed blocks to the kernel
    block the final block size is split into, and not at all when unsplit."""
    group = _packed_group(4, 132, [128, 256])
    spec = customize_attention_spec(group.backend, group.kv_cache_spec, "layer.0")
    spec = spec.copy_with_new_block_size(block_size)
    assert spec.get_block_stride_alignment() == max(page_states * 132, 1)


def test_packed_token_cache_without_slot_mapping_is_split():
    """A packed token cache that takes no slot mapping is split like a compressed
    one: its kernel blocks address the manager blocks' rows."""
    row, stride_rows = 132, 20 * 64
    group = _packed_group(1, row, [64], spec_cls=SelfAddressedMLASpec)
    group.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=1024,
        kv_cache_group=_kv_cache_group(group),
    )
    # Each row holds its own row index.
    backing = torch.arange(3 * stride_rows).repeat_interleave(row)
    manager = backing.view(3, 1, stride_rows, row)[:, :, :1024]
    pages = map_kv_caches_to_kernel_blocks({"layer.0": manager}, [group])["layer.0"]
    metadata = create_common_attn_metadata(BatchSpec([2048], [1]), 1024, "cpu")
    metadata.block_table_tensor = torch.tensor([[0, 2]], dtype=torch.int32)

    table = group.build_metadata(metadata)

    assert group.get_metadata_builder().kv_cache_spec.block_size == 64
    second_block = pages[table[0, 16:], 0].flatten(0, 1)
    assert torch.equal(second_block, manager[2, 0])


def test_packed_token_cache_cannot_be_split():
    group = _packed_group(1, 1152, [64])
    group.create_metadata_builders(
        _VLLM_CONFIG,
        "cpu",
        kernel_block_size=1024,
        kv_cache_group=_kv_cache_group(group),
    )
    packed = torch.zeros(3, 1, 2048, 1152, dtype=torch.uint8)[:, :, :1024]
    with pytest.raises(ValueError, match="cannot be split"):
        map_kv_caches_to_kernel_blocks({"layer.0": packed}, [group])


@pytest.mark.parametrize("device", _DEVICES)
def test_copy_kv_cache_blocks_overlaid_views_copy_whole_block(device: str):
    """Hybrid overlays: a Mamba state view and an attention view of one tensor
    share a base address but span different bytes per block, and several such
    tensors live in one allocation (so the whole-storage fast path is off).
    The copy must cover the attention span even though the narrow Mamba view
    is encountered first; otherwise the pages past the Mamba state size in
    the destination block keep whatever they held before."""
    num_blocks = 4
    num_tensors = 2
    block_stride = 64  # bytes per scheduler block in every tensor
    state_bytes = 24  # Mamba state occupies only the leading bytes of a block
    tensor_bytes = num_blocks * block_stride
    raw = torch.arange(num_tensors * tensor_bytes, dtype=torch.int32).to(
        device=device, dtype=torch.uint8
    )
    storage = raw.untyped_storage()

    caches: list[torch.Tensor] = []
    for tensor_idx in range(num_tensors):
        base = tensor_idx * tensor_bytes
        mamba = torch.empty(0, dtype=torch.int8, device=device)
        mamba.set_(storage)
        mamba = mamba.as_strided(
            (num_blocks, 1, 1, state_bytes), (block_stride, 1, 1, 1), base
        )
        # 2 kernel pages of 8 int16 per scheduler block cover the whole block.
        attn = torch.empty(0, dtype=torch.int16, device=device)
        attn.set_(storage)
        attn = attn.as_strided((num_blocks * 2, 1, 8, 2), (16, 16, 2, 1), base // 2)
        assert mamba.data_ptr() == attn.data_ptr()
        caches += [mamba, attn]

    expected = raw.view(num_tensors, num_blocks, block_stride).clone()
    expected[:, 2] = expected[:, 0]

    copy_kv_cache_blocks_inplace(
        caches,
        num_blocks,
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)],
    )

    torch.testing.assert_close(
        raw.view(num_tensors, num_blocks, block_stride), expected
    )


def test_pp_stage_without_group_layers_keeps_manager_block_size():
    """Under PP a stage may hold none of a group's layers; the group then has no
    specs to dispatch on and keeps its manager block size."""
    group = new_kv_cache_group([], new_kv_cache_spec(block_size=64))
    config = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[group])
    assert prepare_kernel_block_sizes(config, [[]]) == [64]


def test_drafter_uses_the_kernel_block_size_the_cache_was_allocated_with(
    monkeypatch,
):
    """Draft layers sharing a KV cache group with the target read its cache in
    the kernel blocks the target's backend needs, even when the draft's backend
    alone accepts the larger manager block size."""
    layers = {}
    for name, sizes in [("target", [128]), ("draft", [128, 512])]:
        backend = SimpleNamespace(
            full_cls_name=lambda name=name: (__name__, name),
            get_supported_kernel_block_sizes=lambda _=None, sizes=sizes: sizes,
            get_supported_kernel_block_sizes_for_layers=lambda *_, sizes=sizes: sizes,
        )
        layers[name] = SimpleNamespace(
            get_attn_backend=lambda backend=backend: backend,
            kv_sharing_target_layer_name=None,
        )
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda _config, _type, names=None: {n: layers[n] for n in names or layers},
    )
    monkeypatch.setattr(attn_utils, "get_attn_cg_support", lambda *_: None)
    built: dict[str, int | None] = {}
    monkeypatch.setattr(
        AttentionGroup,
        "create_metadata_builders",
        lambda self, kernel_block_size=None, **_: built.update(
            dict.fromkeys(self.layer_names, kernel_block_size)
        ),
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        parallel_config=SimpleNamespace(use_ubatching=False),
    )
    spec = new_kv_cache_spec(block_size=512)
    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[new_kv_cache_group(["target", "draft"], spec)],
    )
    target_groups, _, kernel_block_sizes = attn_utils.init_attn_backend(
        kv_cache_config, vllm_config, "cpu"
    )
    assert kernel_block_sizes == [128]
    draft_group = next(g for g in target_groups[0] if g.layer_names == ["draft"])
    assert prepare_kernel_block_sizes(kv_cache_config, [[draft_group]]) == [512]

    built.clear()
    drafter = SimpleNamespace(
        attn_vllm_config=vllm_config,
        device="cpu",
        draft_attn_layer_names={"draft"},
        speculative_config=SimpleNamespace(prefill_context_kv_only=False),
        _configure_decode_metadata_update=lambda: None,
    )
    DraftModelSpeculator.set_attn(
        drafter, None, kv_cache_config, None, None, target_groups, kernel_block_sizes
    )
    assert built == {"draft": 128}


@pytest.mark.parametrize(
    ("sliding_windows", "suggested_dtype"),
    [((None, 16), None), ((None, None), "nvfp4"), ((16, 16), "fp8")],
)
def test_kv_cache_dtype_recipe_warns_without_interleaved_layers(
    monkeypatch, sliding_windows, suggested_dtype
):
    """A recipe on a model without both layer kinds leaves one dtype unused."""
    from vllm.config import CacheConfig

    layers = {
        f"layer.{i}": SimpleNamespace(sliding_window=w)
        for i, w in enumerate(sliding_windows)
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    mock_logger = MagicMock()
    monkeypatch.setattr(attn_utils, "logger", mock_logger)
    attn_utils.warn_if_kv_cache_dtype_recipe_unused(
        SimpleNamespace(cache_config=CacheConfig(cache_dtype="nvfp4_swa_fp8"))
    )
    if suggested_dtype is None:
        mock_logger.warning_once.assert_not_called()
    else:
        assert mock_logger.warning_once.call_args.args[-1] == suggested_dtype
