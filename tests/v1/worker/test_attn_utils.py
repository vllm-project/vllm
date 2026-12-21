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
from vllm.config.compilation import CompilationConfig, CUDAGraphMode
from vllm.v1.attention.backend import AttentionBackend, AttentionCGSupport, MultipleOf
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.hisparse.backend import CUDAHiSparseBackend
from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    HiSparseResidentSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheLayout,
    KVCacheTensor,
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
    copy_kv_cache_blocks_inplace,
    customize_attention_spec,
    map_kv_caches_to_kernel_blocks,
)


@pytest.mark.parametrize(
    ("enabled", "block_size", "main_sizes", "indexer_sizes", "expected"),
    [
        (True, 256, [64], [64], 64),
        (True, 64, [32, 64], [16, 32], 32),
        (True, 64, [MultipleOf(16)], [32], 32),
        (True, 64, [64], [32], None),
        (False, 256, [64], [64], 256),
    ],
)
def test_get_kv_cache_spec_resolves_hisparse_block_size(
    monkeypatch, enabled, block_size, main_sizes, indexer_sizes, expected
):
    """Resolve shared MLA geometry before planning; leave other specs alone."""
    specs = {
        "main": MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=576, dtype=torch.bfloat16
        ),
        "indexer": MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.INDEXER,
        ),
        "dense": FullAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        ),
    }
    layers = {}
    for name, sizes in zip(specs, [main_sizes, indexer_sizes, [block_size]]):
        backend = SimpleNamespace(
            get_name=lambda name=name: name,
            customize_spec=AttentionBackend.customize_spec,
            get_supported_kernel_block_sizes=lambda _=None, sizes=sizes: sizes,
        )
        layers[name] = SimpleNamespace(
            get_kv_cache_spec=lambda _, spec=specs[name]: spec,
            get_attn_backend=lambda backend=backend: backend,
            is_draft_layer=False,
        )
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(
        attn_utils_module, "get_hisparse_kv_cache_groups", lambda *_: []
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=object() if enabled else None)
    )
    if expected is None:
        with pytest.raises(ValueError, match="supported by every sparse"):
            attn_utils.get_kv_cache_spec(config)
        return

    resolved = attn_utils.get_kv_cache_spec(config)
    assert resolved["main"].block_size == resolved["indexer"].block_size == expected
    dense_backend = layers["dense"].get_attn_backend()
    assert resolved["dense"] == customize_attention_spec(dense_backend, specs["dense"])
    assert all(spec.block_size == block_size for spec in specs.values())


def test_get_kv_cache_spec_tags_draft_layers(monkeypatch):
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    backend = SimpleNamespace(
        customize_spec=AttentionBackend.customize_spec,
        get_supported_kernel_block_sizes=lambda _=None: [16],
    )
    layers = {
        name: SimpleNamespace(
            get_kv_cache_spec=lambda _: spec,
            get_attn_backend=lambda: backend,
            is_draft_layer=name == "draft",
        )
        for name in ("target", "draft")
    }
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    config = SimpleNamespace(attention_config=SimpleNamespace(hisparse_config=None))

    specs = attn_utils.get_kv_cache_spec(config)
    assert specs["draft"].is_draft and not specs["target"].is_draft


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
    spec = FullAttentionSpec(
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


def test_varlen_cudagraph_unsupported_backend_checks_scoped_bounds():
    """ALWAYS passes without a bound, other builders need one at least as wide as
    the requested length, and NEVER fails whatever bound a builder reports."""
    config: Any = SimpleNamespace()
    spec = FullAttentionSpec(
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


@pytest.mark.parametrize("num_speculative_tokens", [0, 7])
def test_flashinfer_sparse_full_graphs_exclude_prefill_keep_varlen_decode(
    num_speculative_tokens,
):
    """Prefill must fall back without disabling adaptive verification graphs."""
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
        FlashInferMLASparseTRTLLMBackend,
    )

    backend = FlashInferMLASparseTRTLLMBackend
    config: Any = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens, parallel_drafting=False
        ),
        use_v2_model_runner=True,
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
        use_v2_model_runner=True,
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
            parallel_drafting=False,
        ),
        use_v2_model_runner=True,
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


@pytest.mark.parametrize(
    "num_tokens", [1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128]
)
@pytest.mark.parametrize("num_active_loras", [1, 2, 4])
def test_fast_prefill_dispatch_preserves_active_lora_count(
    num_tokens: int, num_active_loras: int
):
    """Fast-prefill padding must match the main dispatch's LoRA variant."""

    class FakeCudaGraphManager:
        device = "cpu"

        def __init__(self):
            self.dispatch_calls = []

        def dispatch(self, **kwargs):
            self.dispatch_calls.append(kwargs)
            # A captured no-LoRA graph is padded to 8 tokens, while the
            # active-LoRA path stays eager at the unpadded token count.
            if kwargs["num_active_loras"] == 0:
                num_tokens = 8
                mode = CUDAGraphMode.PIECEWISE
            else:
                num_tokens = kwargs["num_tokens"]
                mode = CUDAGraphMode.NONE
            return BatchExecutionDescriptor(
                cg_mode=mode,
                num_tokens=num_tokens,
                num_reqs=kwargs["num_reqs"],
                num_active_loras=kwargs["num_active_loras"],
                num_ubatches=1,
            )

    manager = FakeCudaGraphManager()
    helper = FastPrefillHelper(manager, max_num_tokens=max(32, num_tokens))
    metadata = helper.prepare(
        torch.arange(num_tokens, dtype=torch.int32),
        num_reqs=1,
        cu_num_logits_np=np.array([0, num_tokens], dtype=np.int32),
        has_prefill=True,
        batch_desc=BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=1,
            num_active_loras=num_active_loras,
            num_ubatches=1,
        ),
        num_active_loras=num_active_loras,
    )

    assert metadata is not None
    assert metadata.num_logits_indices == num_tokens
    assert metadata.logits_indices_padded.shape[0] == num_tokens
    assert metadata.max_logits_per_req == num_tokens
    assert manager.dispatch_calls[-1]["num_active_loras"] == num_active_loras


class _FakeSharedHostRegion:
    def __init__(self) -> None:
        self.cleanup_calls = 0
        self.base_tensor = torch.empty(1, dtype=torch.int8)

    def cleanup(self) -> None:
        self.cleanup_calls += 1


def test_profiling_cleanup_keeps_host_pool_for_real_kv_cache(monkeypatch):
    """The real KV cache must reuse the profiling host pool, not pin it again."""
    pinned = torch.empty(8, dtype=torch.int8)
    allocate_pinned = MagicMock(return_value=(pinned, pinned))
    monkeypatch.setattr(
        hisparse_runtime_module, "allocate_pinned_host_pool", allocate_pinned
    )
    monkeypatch.setattr(
        hisparse_runtime_module, "check_hisparse_host_memory", lambda size: None
    )
    vllm_config = SimpleNamespace(instance_id="profiling-reuse")
    kv_cache_config = SimpleNamespace(hisparse_shared_host_pool=False)
    pool = attn_utils_module.get_hisparse_host_pool(vllm_config, kv_cache_config)
    backing = pool.allocate(8)
    runtime = SimpleNamespace(
        _host_cache=backing,
        registered_host_pool=pinned,
        hot_backing=object(),
        host_pool=pool,
    )
    forward_context = {
        "layer": SimpleNamespace(hisparse_cache=SimpleNamespace(runtime=runtime))
    }

    attn_utils_module.release_hisparse_profiling_cache(forward_context)

    assert not hasattr(runtime, "_host_cache")
    assert runtime.host_pool is None
    reused = attn_utils_module.get_hisparse_host_pool(vllm_config, kv_cache_config)
    assert reused is pool
    assert reused.allocate(8) is backing
    allocate_pinned.assert_called_once_with(8)
    hisparse_runtime_module.drop_hisparse_host_pool(vllm_config)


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
    cudart.cudaHostUnregister.return_value.value = 0
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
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
    assert region.cleanup_calls == int(shared)
    cudart.cudaHostUnregister.assert_called_once_with(registered.data_ptr())
    assert attn_utils_module.get_hisparse_host_pool(vllm_config, None) is not pools[0]
    hisparse_runtime_module.drop_hisparse_host_pool(vllm_config)


def test_reshape_padded_kv_cache_strides_by_padded_page():
    num_blocks = 3
    spec = FullAttentionSpec(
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
        kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
    )

    caches = allocate_kv_cache(
        config, torch.device("cpu"), KVCacheLayout.LBHNC, kernel_block_sizes
    )

    assert caches["layer.0"].shape == (expected_num_blocks, 1, expected_num_states, 128)


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_copy_kv_cache_blocks_shared_storage(layout: KVCacheLayout):
    num_blocks = 4
    num_layers = 2
    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
    )
    raw = torch.zeros(num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8)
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
    spec = FullAttentionSpec(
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


def test_copy_kv_cache_blocks_separate_head_groups():
    # LHBNC stores each head group separately, so a block's bytes are scattered
    # across L*H regions.
    layout = KVCacheLayout.LHBNC
    num_blocks = 4
    num_layers = 2
    spec = FullAttentionSpec(
        block_size=2,
        num_kv_heads=2,
        head_size=2,
        dtype=torch.float32,
        num_head_slots=2,
        state_content_bytes=2 * 2 * 4,
    )
    raw = torch.zeros(num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8)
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
    layout: KVCacheLayout, num_layers: int
):
    num_blocks = 4
    physical_per_logical = 2
    spec = FullAttentionSpec(
        block_size=4,
        num_kv_heads=1,
        head_size=2,
        dtype=torch.float32,
    )
    raw = torch.zeros(num_blocks * num_layers * spec.page_size_bytes, dtype=torch.int8)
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
    spec = FullAttentionSpec(
        block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float32
    )
    page = spec.page_size_bytes
    resident_spec = HiSparseResidentSpec(block_size=2, page_size=page)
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
                layers=["resident"],
                layer_stride=device_size,
                block_stride=page,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["source"], spec, host_resident=True),
            KVCacheGroupSpec(["indexer"], spec),
            KVCacheGroupSpec(["resident"], resident_spec),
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
        [2, 2, 2],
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
    backing = caches["resident"]
    assert backing.dtype == torch.int8 and backing.numel() >= device_size
    assert (
        backing.untyped_storage().data_ptr()
        == caches["indexer"].untyped_storage().data_ptr()
    )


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
    tokens_per_state, row_bytes, supported_sizes, writes_from_block_table=False
):
    spec = MLAAttentionSpec(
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
        get_name=lambda: "FAKE",
        customize_spec=lambda spec: spec,
        writes_kv_cache_from_block_table=lambda: writes_from_block_table,
    )
    return AttentionGroup(backend, ["layer.0"], spec, 0)


def test_packed_compressed_group_gets_kernel_block_table():
    """A packed indexer cache whose kernel needs 64-state pages gets a table and
    a bound view in kernel blocks that address the same packed-block rows."""
    row, stride_rows = 132, 5 * 64
    group = _packed_group(4, row, [128, 256])
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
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
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=256)
    kernel_view = torch.zeros(12, 1, 64, 132)
    bound = map_kv_caches_to_kernel_blocks({"layer.0": kernel_view}, [group])
    assert bound["layer.0"] is kernel_view

    metadata = create_common_attn_metadata(BatchSpec([2048], [1]), 1024, "cpu")
    metadata.block_table_tensor = torch.tensor([[0, 2]], dtype=torch.int32)
    table = group.build_metadata(metadata)
    assert table.tolist() == [[0, 1, 2, 3, 8, 9, 10, 11]]


@pytest.mark.parametrize(
    ("block_size", "page_states"), [(1024, 64), (384, 32), (256, 0)]
)
def test_split_blocks_align_to_kernel_blocks(block_size, page_states):
    """Backends taking only fixed kernel blocks align packed blocks to the kernel
    block the final block size is split into, and not at all when unsplit."""
    group = _packed_group(4, 132, [128, 256])
    spec = customize_attention_spec(group.backend, group.kv_cache_spec)
    spec = spec.copy_with_new_block_size(block_size)
    assert spec.get_block_stride_alignment() == max(page_states * 132, 1)


def test_packed_token_cache_written_from_block_table_is_split():
    """A packed token cache whose layers write it from the block table is split
    like a compressed one: its kernel blocks address the manager blocks' rows."""
    row, stride_rows = 132, 20 * 64
    group = _packed_group(1, row, [64], writes_from_block_table=True)
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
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
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
    packed = torch.zeros(3, 1, 2048, 1152, dtype=torch.uint8)[:, :, :1024]
    with pytest.raises(ValueError, match="cannot be split"):
        map_kv_caches_to_kernel_blocks({"layer.0": packed}, [group])


def test_packed_token_cache_splits_with_mapped_slots():
    """A runner that maps slots too can split a packed token cache: slot
    b * block_size + t is written to the row block b's offset t is read from."""
    row, stride_rows = 8, 1280  # other layers' pages sit between blocks
    group = _packed_group(1, row, [64])
    group.maps_slot_mapping = True
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
    backing = torch.arange(3 * stride_rows).repeat_interleave(row)
    manager = backing.view(3, 1, stride_rows, row)[:, :, :1024]
    pages = map_kv_caches_to_kernel_blocks({"layer.0": manager}, [group])["layer.0"]

    slots = torch.tensor([5, 2 * 1024 + 700, -1])
    mapped = group.map_to_kernel_slot_mapping(slots)
    assert mapped[2] == -1
    for (block, offset), slot in zip([(0, 5), (2, 700)], mapped[:2].tolist()):
        assert torch.equal(pages[slot // 64, 0, slot % 64], manager[block, 0, offset])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_kernel_slot_mapping_cuda_matches_torch():
    """The fused CUDA slot remap matches the elementwise torch path, padded
    (negative) slots included."""
    row, stride_rows = 8, 1280
    group = _packed_group(1, row, [64])
    group.maps_slot_mapping = True
    group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
    manager = torch.zeros(3 * stride_rows, 1, row).view(3, 1, stride_rows, row)
    map_kv_caches_to_kernel_blocks({"layer.0": manager[:, :, :1024]}, [group])

    slots = torch.randint(-1, 3 * 1024, (3000,))
    slots[:3] = torch.tensor([-1, 0, 3 * 1024 - 1])
    expected = group.map_to_kernel_slot_mapping(slots).clone()
    out = torch.empty(slots.shape, dtype=slots.dtype, device="cuda")
    mapped = group.map_to_kernel_slot_mapping(slots.cuda(), out=out)
    assert torch.equal(mapped.cpu(), expected)


def _slot_mapped_groups(monkeypatch, num_groups: int):
    """Packed token-cache groups with mapped slots, and the list that records
    every group a slot mapping is mapped for."""
    groups = []
    for _ in range(num_groups):
        group = _packed_group(1, 8, [64])
        group.maps_slot_mapping = True
        group.create_metadata_builders(_VLLM_CONFIG, "cpu", kernel_block_size=1024)
        manager = torch.zeros(3, 1, 1280 + 64 * len(groups), 8)[:, :, :1024]
        map_kv_caches_to_kernel_blocks({"layer.0": manager}, [group])
        groups.append(group)
    mapped: list[AttentionGroup] = []
    map_slots = AttentionGroup.map_to_kernel_slot_mapping

    def record(self, *args, **kwargs):
        mapped.append(self)
        return map_slots(self, *args, **kwargs)

    monkeypatch.setattr(AttentionGroup, "map_to_kernel_slot_mapping", record)
    return groups, mapped, map_slots


@pytest.mark.parametrize("layer_groups", [[0] * 5, [0, 1, 0, 1, 1]])
def test_dflash_context_slots_map_once_per_group(monkeypatch, layer_groups):
    """The draft layers' context slots are mapped once per KV cache group, not
    once per layer; each layer still gets its group's slots at the same address
    with the same values."""
    from types import MethodType

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    num_groups = max(layer_groups) + 1
    groups, mapped, map_slots = _slot_mapped_groups(monkeypatch, num_groups)
    context = torch.randint(-1, 3 * 1024, (num_groups, 16))
    stored = []
    draft = SimpleNamespace(
        _layer_group_idx=layer_groups,
        _context_slot_mappings=context,
        _kernel_context_slot_mappings=torch.zeros_like(context),
        draft_kv_cache_group_ids=list(range(num_groups)),
        attn_groups=[[group] for group in groups],
        hidden_states=torch.zeros(16, 1),
        context_positions=torch.zeros(16, dtype=torch.int64),
        model=SimpleNamespace(
            precompute_and_store_context_kv=lambda *args: stored.append(args[2])
        ),
    )
    draft._kernel_context_slots = MethodType(
        DFlashSpeculator._kernel_context_slots, draft
    )

    DFlashSpeculator._precompute_context_kv(draft, 2, 13)

    (slots,) = stored
    assert mapped == groups
    assert len(slots) == len(layer_groups)
    for layer_slots, gidx in zip(slots, layer_groups):
        out = draft._kernel_context_slot_mappings[gidx, 2:13]
        expected = map_slots(groups[gidx], context[gidx, 2:13], out=out.clone())
        assert layer_slots.data_ptr() == out.data_ptr()
        assert torch.equal(layer_slots, expected)


@pytest.mark.parametrize("supports_update", [False, True])
def test_dflash_full_graph_maps_query_slots_once(monkeypatch, supports_update):
    """A FULL draft replay reads each packed group's query slots mapped into
    its persistent buffer, mapped once per step: by the metadata build when it
    runs, else before it."""
    from types import MethodType
    from unittest.mock import patch

    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator

    groups, mapped, map_slots = _slot_mapped_groups(monkeypatch, 2)
    num_reqs, query_len = 2, 4
    num_tokens = num_reqs * query_len
    slot_mappings = torch.randint(-1, 3 * 1024, (2, 16))
    replayed = []
    draft = SimpleNamespace(
        num_query_per_req=query_len,
        max_model_len=8192,
        pcp_manager=None,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0, 1],
        attn_groups=[[group] for group in groups],
        kv_cache_config=SimpleNamespace(kv_cache_groups=[None, None]),
        block_tables=SimpleNamespace(
            slot_mappings=slot_mappings,
            input_block_tables=[torch.zeros(4, 8, dtype=torch.int32)] * 2,
        ),
        input_buffers=SimpleNamespace(
            query_start_loc=torch.arange(
                0, 5 * query_len, query_len, dtype=torch.int32
            ),
            seq_lens=torch.full((4,), 100, dtype=torch.int32),
            positions=torch.zeros(16, dtype=torch.int64),
        ),
        draft_is_prefilling=torch.zeros(4, dtype=torch.bool),
        arange_np=np.arange(5),
        dcp_size=1,
        dp_size=1,
        dp_rank=0,
        _group_causal=True,
        supports_decode_metadata_update=supports_update,
        query_cudagraph_manager=SimpleNamespace(
            run_fullgraph=lambda desc: replayed.append(
                [group.kernel_slot_mapping.clone() for group in groups]
            )
        ),
        draft_tokens=torch.zeros(4, query_len - 1, dtype=torch.int64),
        _prepare_inputs=lambda *args, **kwargs: None,
        _prepare_graph_replay=lambda *args: None,
        _prepare_eplb_forward=lambda num_tokens: None,
    )
    for name in ("_build_uniform_attn_metadata", "_build_attn_metadata"):
        setattr(draft, name, MethodType(getattr(DFlashSpeculator, name), draft))
    before = [group.kernel_slot_mapping.clone() for group in groups]
    batch_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL, num_tokens=num_tokens, num_reqs=num_reqs
    )
    input_batch = SimpleNamespace(
        num_reqs=num_reqs,
        num_tokens=num_tokens,
        seq_lens_cpu_upper_bound=torch.tensor([96, 96], dtype=torch.int32),
    )
    with patch(
        "vllm.v1.worker.gpu.spec_decode.dflash.speculator.dispatch_cg_and_sync_dp",
        return_value=(batch_desc, None),
    ):
        DFlashSpeculator.propose(draft, input_batch, {}, {}, None, None, *([None] * 6))

    assert mapped == groups
    (at_replay,) = replayed
    for gid, group in enumerate(groups):
        expected = before[gid].clone()
        slots = slot_mappings[gid, :num_tokens]
        expected[0, :num_tokens] = map_slots(group, slots, out=slots.clone())
        assert torch.equal(at_replay[gid], expected)


def test_copy_kv_cache_blocks_overlaid_views_copy_whole_block():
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
    raw = torch.arange(num_tensors * tensor_bytes, dtype=torch.int32).to(torch.uint8)
    storage = raw.untyped_storage()

    caches: list[torch.Tensor] = []
    for tensor_idx in range(num_tensors):
        base = tensor_idx * tensor_bytes
        mamba = torch.empty(0, dtype=torch.int8)
        mamba.set_(storage)
        mamba = mamba.as_strided(
            (num_blocks, 1, 1, state_bytes), (block_stride, 1, 1, 1), base
        )
        # 2 kernel pages of 8 int16 per scheduler block cover the whole block.
        attn = torch.empty(0, dtype=torch.int16)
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
