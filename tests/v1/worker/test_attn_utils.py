# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Padded-page handling in create_kv_cache_views.

Guards that a page_size_padded spec strides the block dimension by the padded page
while keeping per-block content compact, so padding bytes at the end of each page are
never addressed by the logical view.
"""

import importlib
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm.v1.hisparse.binding as attn_utils_module
import vllm.v1.hisparse.runtime as hisparse_runtime_module
from tests.v1.attention.utils import dense_kv_cache_views
from tests.v1.core.utils import (
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    new_kv_cache_spec,
)
from vllm.config import ModelConfig, VllmConfig
from vllm.config.attention import HiSparseConfig
from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.utils import host_memory
from vllm.utils.math_utils import round_up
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
from vllm.v1.worker.utils import (
    AttentionGroup,
    allocate_kv_cache,
    bind_kv_cache_to_layers,
    copy_kv_cache_blocks_inplace,
    copy_kv_cache_group_blocks,
    customize_attention_spec,
)


@pytest.mark.parametrize(
    ("enabled", "block_size", "main_sizes", "indexer_sizes", "expected", "indexer"),
    [
        (True, 256, [64], [64], 64, 64),
        (True, 64, [32, 64], [16, 32], 32, 32),
        (True, 64, [MultipleOf(16)], [32], 32, 32),
        (True, 64, [64], [32], None, None),
        (False, 256, [64], [64], 256, 256),
        (True, 384, [MultipleOf(32)], [128, 256], 128, 128),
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
    assert resolved["dense"].spec == specs["dense"]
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
    """A context-K/V-only drafter's layers keep their KV cache group but get no
    builders: no workspace, no CUDA graph limit and no metadata."""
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
        block_size=64, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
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
            kv_cache_config,
            vllm_config,
            torch.device("cpu"),
            block_table_widths=[16],
            **kwargs,
        )

    _, cg_support = init()
    assert workspaces == ["Draft"]
    assert cg_support.min_cg_support == AttentionCGSupport.UNIFORM_BATCH

    attn_groups, cg_support = init(no_attn_metadata_layer_names={"draft"})
    assert workspaces == []
    assert cg_support.min_cg_support == AttentionCGSupport.ALWAYS
    assert (
        attn_utils.get_varlen_cudagraph_unsupported_backend(attn_groups, vllm_config, 4)
        is None
    )
    assert not attn_groups[0][1].metadata_builders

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


class _FakeSharedHostRegion:
    def __init__(self) -> None:
        self.cleanup_calls = 0
        self.base_tensor = torch.empty(1, dtype=torch.int8)

    def cleanup(self) -> None:
        self.cleanup_calls += 1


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
            vllm_config,
            {},
            SimpleNamespace(),
        )
    assert region.cleanup_calls == int(shared)
    cudart.cudaHostUnregister.assert_called_once_with(registered.data_ptr())
    assert attn_utils_module.get_hisparse_host_pool(vllm_config, None) is not pools[0]
    hisparse_runtime_module.drop_hisparse_host_pool(vllm_config)


@pytest.mark.parametrize("layout", [KVCacheLayout.LBHNC, KVCacheLayout.LBNHC])
def test_padded_pages_preserve_block_boundaries(layout):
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
    caches = dense_kv_cache_views(raw, spec, num_blocks, num_layers, layout)
    for layer, cache in enumerate(caches):
        assert cache.shape == (num_blocks, 1, 512, 512)
        assert cache.stride(0) * cache.element_size() == spec.page_size_bytes
        for block in range(num_blocks):
            cache[block].fill_(1 + layer * num_blocks + block)
    pages = raw.view(-1, spec.page_size_bytes)
    assert torch.count_nonzero(pages[:, spec.real_page_size_bytes :]) == 0
    for layer, cache in enumerate(caches):
        for block in range(num_blocks):
            assert torch.all(cache[block] == 1 + layer * num_blocks + block)
    expected = [cache[0].clone() for cache in caches]
    copy_kv_cache_blocks_inplace(
        caches, num_blocks, [KVCacheBlockCopy(src_block_id=0, dst_block_id=2)]
    )
    for cache, want in zip(caches, expected):
        torch.testing.assert_close(cache[2], want)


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


def test_allocate_compressed_mla_cache():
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

    caches = allocate_kv_cache(config, torch.device("cpu"), KVCacheLayout.LBHNC)

    assert caches["layer.0"].shape == (num_pages, 1, 64, 128)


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
                group_id=1,
                layer_stride=device_size,
                block_stride=page,
            ),
            KVCacheTensor(
                size=device_size,
                layers=["device"],
                group_id=2,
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

    def host_allocator(size: int) -> torch.Tensor:
        host_buffers.append(torch.zeros(size, dtype=torch.int8))
        return host_buffers[-1]

    caches = allocate_hisparse_kv_caches(
        config,
        torch.device("cpu"),
        KVCacheLayout.LBHNC,
        SimpleNamespace(allocate=host_allocator),
    )
    assert len(config.kv_cache_tensors) == 3

    assert [buf.numel() for buf in host_buffers] == [3 * page]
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
                group_id=group_id,
            )
            for group_id, (name, _, _, host) in enumerate(pages)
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
        config, torch.device("cpu"), KVCacheLayout.BLNHC, host_pool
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


def _attention_group(supported_sizes, block_size=1024, strided=False, **spec_fields):
    spec = AttentionSpec(
        **dict(block_size=block_size, num_kv_heads=1, head_size=1)
        | dict(dtype=torch.bfloat16)
        | spec_fields
    )
    backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda *_: supported_sizes,
        get_supported_kernel_block_sizes_for_layers=lambda *_: supported_sizes,
        supports_strided_kernel_blocks=lambda: strided,
        get_name=lambda: "FAKE",
        bind_kv_cache_geometry=lambda *_: None,
        customize_spec=lambda spec: spec,
    )
    return AttentionGroup(backend, ["layer.0"], spec, 0)


@pytest.mark.parametrize(
    "cache",
    [
        # One head: a block is contiguous token rows.
        torch.arange(4 * 8 * 2).view(4, 1, 8, 2),
        # Head-major: a block is a run of token rows per head.
        torch.arange(4 * 2 * 8 * 2).view(4, 2, 8, 2),
        # Block-major: a block holds two layers' token rows.
        torch.arange(4 * 2 * 8 * 2).view(4, 2, 8, 2)[:, :1],
    ],
    ids=["one_head", "head_major", "two_layers"],
)
@pytest.mark.parametrize("strided", [True, False], ids=["strided", "pages"])
def test_kernel_blocks_address_blocks_by_table_and_slot(cache, strided):
    group = _attention_group([2, 4], block_size=8, strided=strided)
    specs = []

    class Builder:
        requires_block_table_width = False

        def __init__(self, spec, *_, **__):
            specs.append(spec)

        def build(self, common_prefix_len, common_attn_metadata):
            return common_attn_metadata

    group.backend.get_builder_cls = lambda: Builder
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        model_config=SimpleNamespace(max_model_len=8),
    )
    # The encoder can require a wider table than the decoder's model limit.
    group = replace(group, block_table_width=2)
    group.create_metadata_builders(config, "cpu")
    assert group.kernel_block_size == 4
    assert [spec.block_size for spec in specs] == [4]
    draft = AttentionGroup(group.backend, ["layer.0"], group.kv_cache_spec, 0)
    draft.create_metadata_builders(
        config, "cpu", kv_cache_group=SimpleNamespace(block_table_width=lambda *_: 3)
    )

    class Layer:
        def bind_kv_cache(self, view):
            self.kv_cache = view

    layer = Layer()
    caches = {"layer.0": cache}
    bind_kv_cache_to_layers(caches, {"layer.0": layer}, [[group, draft]])
    kernel_view = layer.kv_cache
    assert caches["layer.0"] is cache
    assert kernel_view.data_ptr() == cache.data_ptr()

    @dataclass
    class Metadata:
        block_table_tensor: torch.Tensor

    block_table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    kernel_table = group.build_metadata(Metadata(block_table)).block_table_tensor
    captured = draft.build_metadata(Metadata(block_table)).block_table_tensor
    torch.testing.assert_close(captured, kernel_table)
    # Graph replay reuses the captured tensor without rebuilding metadata.
    draft.map_to_kernel_block_table(block_table.flip(0))
    torch.testing.assert_close(captured, kernel_table.flip(0))
    # The cache holds its offsets. Strided kernel blocks read a block's bytes in
    # place; dense pages tile them. Slot `block * rows_per_block + i` is token i
    # of the block's kernel blocks.
    for block, kernel_blocks in zip(block_table.flatten(), kernel_table.reshape(-1, 2)):
        pages = kernel_view[kernel_blocks]
        if strided:
            torch.testing.assert_close(
                pages.transpose(0, 1).flatten(1, 2), cache[block]
            )
        else:
            start = cache[block].min()
            torch.testing.assert_close(
                pages.flatten(), torch.arange(start, start + cache[block].numel())
            )
        for i in range(8):
            slot = block * group.rows_per_block + i
            torch.testing.assert_close(
                kernel_view[slot // 4, :, slot % 4], pages[i // 4, :, i % 4]
            )


@pytest.mark.parametrize(
    "cache, strided",
    [
        # Two layers with 2- and 3-element rows packed per block: a block of
        # the second spans no whole number of its rows.
        (torch.zeros(4 * 40).as_strided((4, 1, 8, 3), (40, 40, 3, 1), 16), True),
        # Heads outside the blocks leave no room for dense pages.
        (torch.zeros(2, 4, 8, 2).transpose(0, 1), False),
    ],
    ids=["mixed_rows", "heads_outside_blocks"],
)
def test_kernel_blocks_need_addressable_blocks(cache, strided):
    group = _attention_group([4], block_size=8, strided=strided)
    group.kernel_block_size = 4
    with pytest.raises(ValueError, match="cannot address"):
        group.map_kv_cache_to_kernel_blocks(cache)


def test_packed_blocks_are_strided_by_whole_kernel_blocks():
    """Packed layers of 4- and 12-byte token rows leave a block that spans no
    whole number of the wider layer's rows, until the block stride is padded to
    the kernel block alignment of every spec that is split."""
    groups = [_attention_group([4], block_size=8, head_size=h) for h in (1, 3)]
    specs = [
        customize_attention_spec(group.backend, group.kv_cache_spec, "layer.0")
        for group in groups
    ]
    assert [spec.block_stride_alignment for spec in specs] == [MultipleOf(4)] * 2
    page_bytes = sum(spec.page_size_bytes for spec in specs)
    alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in specs))
    for stride, addressable in (
        (page_bytes, [True, False]),
        (round_up(page_bytes, alignment), [True, True]),
    ):
        storage = torch.zeros(4 * stride, dtype=torch.uint8)
        offset = 0
        for group, spec, ok in zip(groups, specs, addressable):
            group = replace(group, kernel_block_size=4)
            row = spec.page_size_bytes // 8
            cache = storage.as_strided(
                (4, 1, 8, row), (stride, 8 * row, row, 1), offset
            )
            offset += spec.page_size_bytes
            if not ok:
                with pytest.raises(ValueError, match="cannot address"):
                    group.map_kv_cache_to_kernel_blocks(cache)
                continue
            view = group.map_kv_cache_to_kernel_blocks(cache)
            # Kernel block 0 of block 1.
            assert group.rows_per_block is not None
            assert view[group.rows_per_block // 4].data_ptr() == cache[1].data_ptr()


@pytest.mark.parametrize(
    "tokens_per_state", [2, Fraction(1, 2)], ids=["compressed", "pooled"]
)
def test_kernel_blocks_of_state_caches(tokens_per_state):
    """Kernel blocks of a cache with a state per several tokens, or several per
    token, hold their tokens' states; block tables and slots stay in tokens."""
    group = _attention_group([4], block_size=8, tokens_per_state=tokens_per_state)
    group.kernel_block_size = 4
    states = 8 // tokens_per_state
    # The second of two layers packed per block.
    cache = torch.arange(4 * 2 * states).view(4, 2, states, 1)[:, 1:]
    view = group.map_kv_cache_to_kernel_blocks(cache)
    page = view.shape[2]
    assert group.rows_per_block == 16
    for block in range(4):
        kernel_blocks = block * group.rows_per_block // 4 + torch.arange(2)
        torch.testing.assert_close(
            view[kernel_blocks].flatten(), cache[block].flatten()
        )
        # A pooled layer writes the states of token i at slot * 2 + q.
        for i in range(8) if tokens_per_state < 1 else ():
            for q in range(2):
                row = (block * group.rows_per_block + i) * 2 + q
                assert view[row // page, 0, row % page] == cache[block, 0, 2 * i + q]
    # A compressed cache computes its own slots, so only the layers writing
    # through the KV cache group's slots must agree on its rows per block.
    native = _attention_group([8], block_size=8)
    if tokens_per_state > 1:
        assert attn_utils._rows_per_block([native, group], 8) == 8
    else:
        with pytest.raises(ValueError, match="different token rows"):
            attn_utils._rows_per_block([native, group], 8)


def test_kernel_pages_that_move_heads_refuse_kv_transfer():
    group = _attention_group([4], block_size=8)
    group.kernel_block_size = 4
    cache = torch.zeros(4, 2, 8, 2)
    group.map_kv_cache_to_kernel_blocks(cache)
    with pytest.raises(ValueError, match="KV connectors"):
        group.map_kv_cache_to_kernel_blocks(cache, kv_transfer=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_copy_kv_cache_blocks_preserves_other_group_and_adjacent_slots(device: str):
    """The same numeric ID addresses different slabs in the two groups."""
    wide = AttentionSpec(block_size=8, num_kv_heads=2, head_size=1, dtype=torch.float16)
    narrow = AttentionSpec(
        block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float16
    )
    config = KVCacheConfig(
        num_blocks=6,
        block_size=8,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["wide"], wide),
            new_kv_cache_group(["narrow"], narrow, blocks_per_slab=2),
        ],
    )
    raw = torch.arange(6 * wide.page_size_bytes, device=device).to(torch.uint8)
    expected = raw.clone()
    # Group 1 copies the second slot of slab 1 to the second slot of slab 2.
    expected[160:192] = raw[96:128]
    copy_kv_cache_group_blocks(
        config,
        {"wide": raw.view(6, -1), "narrow": raw.view(12, -1)},
        raw.device,
        [KVCacheBlockCopy(src_block_id=3, dst_block_id=5, kv_cache_group_id=1)],
    )
    torch.testing.assert_close(raw, expected)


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
