# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

import vllm.model_executor.model_loader.reload.inplace as reload_inplace_module
from vllm.config.load import LoadConfig
from vllm.lora.layers import LoRAMappingType
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.model_loader.base_loader import (
    BaseModelLoader,
    bind_model_loader,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import Platform
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerBackend
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.hisparse.binding import fit_mamba_blocks_to_attention
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVCacheSpec,
    get_block_table_width,
)
from vllm.v1.worker.gpu.lora_utils import LoraState
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.utils import select_common_block_size


@pytest.fixture(autouse=True)
def _restore_default_dtype():
    """Several tests here set the process-wide default dtype to float16 and
    previously leaked it, corrupting later float-sensitive tests in the same
    pytest process (torch.randn silently produced fp16)."""
    old = torch.get_default_dtype()
    yield
    torch.set_default_dtype(old)


def _make_mock_backend_for_kernel_block_size(
    supported_sizes: list[int | MultipleOf],
):
    class _MockBackend:
        @staticmethod
        def get_name():
            return "MOCK"

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return supported_sizes

    return _MockBackend()


def test_select_common_block_size_prefers_manager_block_size():
    backend_a = _make_mock_backend_for_kernel_block_size([MultipleOf(32)])
    backend_b = _make_mock_backend_for_kernel_block_size([64, MultipleOf(16)])

    selected_size = select_common_block_size(128, [backend_a, backend_b])
    assert selected_size == 128


def test_select_common_block_size_uses_largest_shared_int():
    backend_a = _make_mock_backend_for_kernel_block_size([128, 64])
    backend_b = _make_mock_backend_for_kernel_block_size([64, 32])

    selected_size = select_common_block_size(256, [backend_a, backend_b])
    assert selected_size == 64


def test_select_common_block_size_without_active_backends_uses_manager_size():
    assert select_common_block_size(256, []) == 256


def test_select_common_block_size_accepts_rocm_sparse_block_size_16(monkeypatch):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)

    selected_size = select_common_block_size(
        16,
        [DeepseekV32IndexerBackend, ROCMAiterMLASparseBackend],  # type: ignore[type-abstract]  # not instantiated
    )
    assert selected_size == 16


def test_select_common_block_size_no_valid_option():
    backend_a = _make_mock_backend_for_kernel_block_size([64])
    backend_b = _make_mock_backend_for_kernel_block_size([MultipleOf(16)])

    with pytest.raises(ValueError):
        select_common_block_size(48, [backend_a, backend_b])


def _mock_backend(
    supported: list, *, exact: bool = False, preferred: int | None = None
):
    """Backend accepting multiples of `supported`, or only those exact sizes
    when `exact` (as CPU_MLA does). `preferred` overrides the size the
    backend asks for."""
    from vllm.v1.attention.backend import AttentionBackend

    class _MockBackendCls(AttentionBackend):
        @staticmethod
        def get_name() -> str:
            return "MOCK_EXACT" if exact else "MOCK"

        @staticmethod
        def get_supported_kernel_block_sizes(
            kv_cache_spec: KVCacheSpec | None = None,
        ) -> list[int | MultipleOf]:
            return list(supported)

        if exact:

            @classmethod
            def supports_block_size(cls, block_size: int | None) -> bool:
                return block_size is None or block_size in supported

        if preferred is not None:

            @classmethod
            def get_preferred_block_size(cls, default_block_size: int) -> int:
                return preferred

    return _MockBackendCls


@pytest.mark.parametrize(
    "backends,expected",
    [
        # A lone backend keeps the default; MultipleOf(8) makes a
        # minimum-based regression return 8 instead of 16.
        ([[MultipleOf(8)]], 16),
        # Sparse-MLA main backend (32 or 64) beside an indexer supporting only
        # 64: the main backend alone picks 32, which the indexer rejects at
        # select_common_block_size time.
        ([[32, 64], [64]], 64),
        ([[32, 64]], 32),
        # Neither divides the other, so only the LCM satisfies both.
        ([[32], [48]], 96),
        # Both accept the default 16 and prefer 64, so the shared preference
        # wins over 16.
        ([([MultipleOf(16)], 64), ([MultipleOf(16)], 64)], 64),
        # A backend that rejects 16 stays on the LCM path. Preferring 256
        # must not replace lcm(64, 32).
        ([[64], ([MultipleOf(32)], 256)], 64),
    ],
)
def test_preferred_block_size_satisfies_every_backend(backends, expected):
    classes = []
    for spec in backends:
        if isinstance(spec, tuple):
            supported, preferred = spec
            classes.append(_mock_backend(supported, preferred=preferred))
        else:
            classes.append(_mock_backend(spec))
    assert Platform._preferred_block_size_for_backends(classes, 16, None) == expected


@pytest.mark.parametrize(
    "backends,expected",
    [
        # ROCm: both backends prefer 16 while the default is 64.
        ([([MultipleOf(16)], 16), ([MultipleOf(16)], 16)], 16),
        # HPU: full attention and its chunked-local subclass both prefer 128.
        ([([16, 128], 128), ([16, 128], 128)], 128),
        # DeepSeek-V4.1 on SM90: SWA prefers 256, the indexer stays at 64.
        # 256 is legal for both, and must not replace the default.
        ([([64], 64), ([MultipleOf(32)], 256)], 64),
    ],
)
def test_preferred_block_size_requires_a_unanimous_preference(backends, expected):
    classes = [
        _mock_backend(supported, preferred=preferred)
        for supported, preferred in backends
    ]
    assert Platform._preferred_block_size_for_backends(classes, 64, None) == expected


def test_preferred_block_size_searches_past_an_exact_size_backend():
    # Extending greedily picks lcm(16, 32) = 32, which the exact backend
    # rejects; 96 is accepted by both.
    classes = [_mock_backend([16, 96], exact=True), _mock_backend([MultipleOf(32)])]
    assert Platform._preferred_block_size_for_backends(classes, 16, None) == 96


def test_preferred_block_size_rejects_backends_with_no_common_size():
    classes = [_mock_backend([16], exact=True), _mock_backend([MultipleOf(64)])]
    with pytest.raises(ValueError, match="share no supported KV cache block size"):
        Platform._preferred_block_size_for_backends(classes, 16, None)


@pytest.mark.parametrize("cpu", [False, True])
def test_alignment_rejected_by_a_sibling_backend_raises(monkeypatch, cpu):
    # Alignment that lands on a size an exact-size sibling rejects must fail
    # here, not later in select_common_block_size().
    backends = [_mock_backend([MultipleOf(16)]), _mock_backend([16], exact=True)]
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, c: backends)
    )

    def bump(cls, vllm_config, backend_cls):
        vllm_config.cache_config.block_size = 32

    monkeypatch.setattr(Platform, "_align_hybrid_block_size", classmethod(bump))
    cache_config = SimpleNamespace(
        block_size=16,
        user_specified_block_size=True,
        kv_cache_dtype_skip_layers=None,
        sliding_window_cache_dtype=None,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config, model_config=SimpleNamespace(is_hybrid=True)
    )
    from vllm.platforms.cpu import CpuPlatform  # overrides the method; must check too

    platform = CpuPlatform if cpu else Platform
    with pytest.raises(ValueError, match="MOCK_EXACT"):
        platform.update_block_size_for_backend(vllm_config)


def _align_qwen3_5_blocks(
    *prefill_checkpoint_alignments: int | None,
    grid_layers: set[int] | None = None,
    prefix_match_unit: int | None = None,
):
    from tests.v1.attention.utils import CheckpointingMambaLayer, create_vllm_config

    vllm_config = create_vllm_config(model_name="Qwen/Qwen3.5-0.8B")
    cache_config = vllm_config.cache_config
    cache_config.enable_prefix_caching = True
    cache_config.prefix_match_unit = prefix_match_unit
    forward_context = vllm_config.compilation_config.static_forward_context
    for i, alignment in enumerate(prefill_checkpoint_alignments):
        forward_context[f"mamba.{i}"] = CheckpointingMambaLayer(
            alignment, requires_grid=bool(grid_layers and i in grid_layers)
        )
    Platform._align_hybrid_block_size(vllm_config, _mock_backend([MultipleOf(16)]))
    return vllm_config


@pytest.mark.parametrize(
    ("prefill_checkpoint_alignments", "block_size"),
    [((64,), 576), ((16, 64), 576), ((None,), 544), ((64, None), 544)],
)
def test_blocks_land_on_the_mamba_checkpoint_grid(
    prefill_checkpoint_alignments, block_size
):
    """A layer that checkpoints every 64 tokens needs 64-aligned blocks.

    Unaligned, Qwen3.5-0.8B's block (544) puts every other checkpoint off the
    grid. A Mamba layer that cannot checkpoint (like Qwen4Exp's PLE short conv)
    stops the scheduler from taking any, so the block stays.
    """
    vllm_config = _align_qwen3_5_blocks(*prefill_checkpoint_alignments)

    assert vllm_config.cache_config.block_size == block_size


@pytest.mark.parametrize(
    ("alignments", "grid_layers", "prefix_match_unit", "expected_alignment"),
    [
        ((64, 1), set(), None, 64),
        ((64, 1), {0}, None, 576),
        ((64, 1), {0}, 16, 64),
        ((64, 1), {0}, 256, 256),
        ((64, None), {0}, None, None),
    ],
)
def test_heterogeneous_mamba_layers_share_checkpoint_alignment(
    alignments, grid_layers, prefix_match_unit, expected_alignment
):
    """All Mamba layers in a heterogeneous model derive one shared KV cache
    checkpoint alignment from their per-layer declarations."""
    from vllm.model_executor.layers.mamba.abstract import (
        get_kv_cache_checkpoint_alignment,
    )

    vllm_config = _align_qwen3_5_blocks(
        *alignments,
        grid_layers=grid_layers,
        prefix_match_unit=prefix_match_unit,
    )
    layers = vllm_config.compilation_config.static_forward_context

    assert get_kv_cache_checkpoint_alignment(vllm_config) == expected_alignment
    for i in range(len(alignments)):
        layer_cfg = layers[f"mamba.{i}"].get_kv_cache_config(vllm_config)
        params = layer_cfg.manager_config.params
        assert params.prefill_checkpoint_alignment == expected_alignment
        assert params.num_prefill_checkpoint_blocks == int(
            expected_alignment is not None
        )


@pytest.mark.parametrize(
    ("attn_block_sizes", "mamba_block_size"), [((576,), 576), ((128, 768), 384)]
)
def test_mamba_blocks_divide_resized_attention_blocks(
    attn_block_sizes, mamba_block_size
):
    """Mamba blocks of the hybrid block (576) would grow the scheduler block of
    attention specs resized to 128 and 768 tokens from 768 to 2304, so they
    shrink to the largest 128-multiple of at most 576 that divides 768."""
    vllm_config = _align_qwen3_5_blocks(64)
    layers = vllm_config.compilation_config.static_forward_context
    layer_configs: dict[str, KVCacheLayerConfig] = {
        "mamba.0": layers["mamba.0"].get_kv_cache_config(vllm_config)
    }
    for i, block_size in enumerate(attn_block_sizes):
        layer_configs[f"attn.{i}"] = FullAttentionManager.layer_config(
            AttentionSpec(
                block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float16
            )
        )

    layer_configs = fit_mamba_blocks_to_attention(vllm_config, layer_configs, layers)

    assert vllm_config.cache_config.mamba_block_size == mamba_block_size
    assert layer_configs["mamba.0"].spec.block_size == mamba_block_size


@pytest.mark.parametrize("draft_kv_heads", [2, 16])
def test_mamba_page_covers_a_drafter_with_more_kv_per_token(draft_kv_heads):
    """An EAGLE drafter with more KV per token than the target sets the largest
    attention page. Sized for the target alone, the block makes that page several
    Mamba pages, and the planner pads every Mamba page up to it."""
    from tests.v1.attention.utils import create_vllm_config

    vllm_config = create_vllm_config(model_name="Qwen/Qwen3.5-0.8B")
    draft = SimpleNamespace(
        use_mla=False,
        get_num_kv_heads=lambda parallel_config: draft_kv_heads,
        get_head_size=lambda: 128,
    )
    vllm_config.speculative_config = SimpleNamespace(
        draft_model_config=draft, draft_parallel_config=None, num_speculative_tokens=3
    )
    cache_config = vllm_config.cache_config
    Platform._align_hybrid_block_size(vllm_config, _mock_backend([MultipleOf(16)]))

    model_config = vllm_config.model_config
    target_page = (
        cache_config.block_size
        * AttentionSpec(
            block_size=1,
            num_kv_heads=model_config.get_num_kv_heads(vllm_config.parallel_config),
            head_size=model_config.get_head_size(),
            dtype=model_config.dtype,
        ).page_size_bytes
    )
    draft_page = cache_config.block_size * 2 * draft_kv_heads * 128 * 2
    assert cache_config.mamba_page_size_padded == max(target_page, draft_page)


@pytest.mark.parametrize("enable_prefix_caching", [False, True])
def test_packed_hybrid_block_size_hook_sets_the_block_size(
    monkeypatch, enable_prefix_caching
):
    """A hybrid model that packs every layer's page into one block row sizes
    that block itself, with `get_packed_hybrid_block_size`. The startup block
    size update must ask the model and use its answer without padding any Mamba
    page. If the call is dropped, such models start with a different KV cache
    layout and no error."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm.model_executor.models import ModelRegistry

    # Qwen3.5-0.8B is hybrid; give its class a hook that records each call.
    vllm_config = create_vllm_config(model_name="Qwen/Qwen3.5-0.8B")
    cache_config = vllm_config.cache_config
    cache_config.enable_prefix_caching = enable_prefix_caching
    model_config = vllm_config.model_config
    model_cls, _ = ModelRegistry.resolve_model_cls(
        model_config.architecture, model_config=model_config
    )
    packed_block_size = 37 * 64  # not a size the default sizing gives
    calls = []

    def hook(cls, config, attn_page_size_1_token, mamba_page_size, alignment):
        calls.append((attn_page_size_1_token, mamba_page_size, alignment))
        return packed_block_size

    monkeypatch.setattr(
        model_cls, "get_packed_hybrid_block_size", classmethod(hook), raising=False
    )
    backends = [_mock_backend([MultipleOf(64)])]
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, c: backends)
    )

    Platform.update_block_size_for_backend(vllm_config)

    assert len(calls) == 1, "get_packed_hybrid_block_size was not called"
    attn_page_size_1_token, mamba_page_size, alignment = calls[0]
    assert attn_page_size_1_token > 0 and mamba_page_size > 0
    assert alignment % 64 == 0  # the backend's kernel block
    assert cache_config.block_size == packed_block_size
    assert cache_config.mamba_page_size_padded is None
    if enable_prefix_caching:
        assert cache_config.mamba_block_size == packed_block_size


@pytest.mark.parametrize(
    (
        "method",
        "draft_kv_cache_dtype",
        "expected_draft_bytes_per_tok",
        "expected_block_size",
    ),
    [
        # Qwen4-35B-A3B NVFP4 (576 B/tok) + DFlash2 BF16 (1,024 B/tok):
        # unset kv_cache_dtype on DFlash falls back to "auto" (BF16), not 288 B/tok.
        ("dflash", None, 1024, 2112),
        ("dflash", "auto", 1024, 2112),
        ("dflash", "bfloat16", 1024, 2112),
        # Explicit fp8 draft (512 B/tok) is smaller than NVFP4 target (576 B/tok).
        ("dflash", "fp8", 512, 3776),
        # Explicit override works for non-DFlash speculators too.
        ("eagle3", "bfloat16", 1024, 2112),
        # Unset kv_cache_dtype on non-DFlash keeps inheriting target NVFP4 (288 B/tok).
        ("eagle3", None, 288, 3776),
    ],
)
def test_hybrid_block_size_honors_draft_kv_cache_dtype(
    monkeypatch,
    method,
    draft_kv_cache_dtype,
    expected_draft_bytes_per_tok,
    expected_block_size,
):
    """_align_hybrid_block_size must price the drafter using its resolved KV
    cache dtype (speculative_config.kv_cache_dtype or DFlash's NVFP4 fallback)
    and unify cleanly with max rather than exploding via lcm(576, 1024)=9216."""
    import math
    from dataclasses import replace

    from vllm.config import CacheConfig, CompilationConfig, ParallelConfig
    from vllm.model_executor.models import ModelRegistry
    from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim
    from vllm.v1.core.kv_cache_planning import unify_kv_cache_spec_page_size
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.kv_cache_interface import KVQuantMode, MambaSpec

    class _MockQwen4HybridModel:
        @classmethod
        def get_mamba_state_shape_from_config(cls, vllm_config):
            # Qwen4-35B-A3B GDN state: conv (49,152 B) + ssm (2,097,152 B) = 2,146,304 B
            return ((8192, 3), (32, 128, 128))

        @classmethod
        def get_mamba_state_dtype_from_config(cls, vllm_config):
            return (torch.bfloat16, torch.float32)

    class _MockNVFP4Backend:
        @classmethod
        def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
            if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
                return spec
            return replace(
                spec,
                num_head_slots=2 * spec.num_kv_heads,
                state_content_bytes=(
                    nvfp4_kv_cache_full_dim(spec.head_size) * get_dtype_size(spec.dtype)
                ),
            )

        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return [MultipleOf(64)]

        @staticmethod
        def get_name():
            return "MOCK_NVFP4"

    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        staticmethod(lambda arch, model_config=None: (_MockQwen4HybridModel, arch)),
    )

    cache_config = CacheConfig(
        cache_dtype="nvfp4",
        block_size=64,
        enable_prefix_caching=True,
    )
    model_config = SimpleNamespace(
        is_hybrid=True,
        use_mla=False,
        dtype=torch.bfloat16,
        architecture="MockQwen4Hybrid",
        get_num_kv_heads=lambda pc: 2,
        get_head_size=lambda: 256,
    )
    draft_model_config = SimpleNamespace(
        use_mla=False,
        dtype=torch.bfloat16,
        get_num_kv_heads=lambda pc: 2,
        get_head_size=lambda: 128,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        model_config=model_config,
        parallel_config=ParallelConfig(),
        compilation_config=CompilationConfig(),
        speculative_config=SimpleNamespace(
            method=method,
            kv_cache_dtype=draft_kv_cache_dtype,
            attention_backend=None,
            draft_model_config=draft_model_config,
            draft_parallel_config=None,
        ),
    )

    Platform._align_hybrid_block_size(vllm_config, _MockNVFP4Backend)

    assert cache_config.block_size == expected_block_size
    target_bytes_per_tok = 576  # NVFP4: 2 * 2 * (128 + 16)
    target_page = cache_config.block_size * target_bytes_per_tok
    draft_page = cache_config.block_size * expected_draft_bytes_per_tok
    assert cache_config.mamba_page_size_padded == max(target_page, draft_page)

    # Verify downstream KV-cache page unification preserves a single block size.
    target_spec = _MockNVFP4Backend.customize_spec(
        AttentionSpec(
            block_size=cache_config.block_size,
            num_kv_heads=2,
            head_size=256,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.NVFP4,
        )
    )
    if expected_draft_bytes_per_tok == 1024:
        draft_spec = AttentionSpec(
            block_size=cache_config.block_size,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
        )
    elif expected_draft_bytes_per_tok == 512:
        draft_spec = AttentionSpec(
            block_size=cache_config.block_size,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
        )
    else:
        draft_spec = _MockNVFP4Backend.customize_spec(
            AttentionSpec(
                block_size=cache_config.block_size,
                num_kv_heads=2,
                head_size=128,
                dtype=torch.uint8,
                kv_quant_mode=KVQuantMode.NVFP4,
            )
        )
    mamba_spec = MambaSpec(
        shapes=((8192, 3), (32, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
        block_size=cache_config.mamba_block_size,
        page_size_padded=cache_config.mamba_page_size_padded,
    )
    layer_configs = {
        "mamba.0": MambaManager.layer_config(mamba_spec),
        "target.0": FullAttentionManager.layer_config(target_spec),
        "draft.0": FullAttentionManager.layer_config(draft_spec),
    }
    unified = unify_kv_cache_spec_page_size(layer_configs)
    block_sizes = [lc.spec.block_size for lc in unified.values()]
    assert math.lcm(*block_sizes) == max(block_sizes)
    if expected_draft_bytes_per_tok >= target_bytes_per_tok:
        assert max(block_sizes) == expected_block_size


def test_non_hybrid_model_skips_hybrid_block_size_alignment(monkeypatch):
    """Non-hybrid models must not invoke hybrid block-size alignment even when
    speculative_config.kv_cache_dtype differs from the target's."""
    called = False

    def _fail_if_called(cls, vllm_config, backend_cls):
        nonlocal called
        called = True

    monkeypatch.setattr(
        Platform, "_align_hybrid_block_size", classmethod(_fail_if_called)
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, c: [_mock_backend([MultipleOf(16)])]),
    )
    cache_config = SimpleNamespace(
        cache_dtype="nvfp4",
        block_size=16,
        user_specified_block_size=True,
        kv_cache_dtype_skip_layers=None,
        sliding_window_cache_dtype=None,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config,
        model_config=SimpleNamespace(is_hybrid=False),
        speculative_config=SimpleNamespace(method="dflash", kv_cache_dtype="bfloat16"),
    )

    Platform.update_block_size_for_backend(vllm_config)

    assert not called
    assert cache_config.block_size == 16


def test_xpu_gdn_rounding_rejected_by_a_sibling_backend_raises(monkeypatch):
    # XPU's GDN rounding runs after super()'s check, so it must check again.
    try:
        from vllm.platforms.xpu import XPUPlatform
    except ImportError:
        pytest.skip("vllm_xpu_kernels not importable outside an XPU stack")

    backends = [_mock_backend([MultipleOf(16)]), _mock_backend([16], exact=True)]
    monkeypatch.setattr(
        Platform, "update_block_size_for_backend", classmethod(lambda cls, c: None)
    )
    monkeypatch.setattr(
        Platform, "_find_non_ssm_backends", classmethod(lambda cls, c: backends)
    )
    gdn_layer = SimpleNamespace(
        get_attn_backend=lambda: SimpleNamespace(get_name=lambda: "GDN_ATTN")
    )
    monkeypatch.setattr(
        "vllm.config.vllm.get_layers_from_vllm_config",
        lambda vllm_config, layer_type: {"gdn": gdn_layer},
    )
    cache_config = SimpleNamespace(
        block_size=16,
        enable_prefix_caching=False,
        mamba_page_size_padded=None,
        user_specified_block_size=True,
        kv_cache_dtype_skip_layers=None,
        sliding_window_cache_dtype=None,
    )
    vllm_config = SimpleNamespace(
        cache_config=cache_config, model_config=SimpleNamespace(is_hybrid=True)
    )
    with pytest.raises(ValueError, match="MOCK_EXACT"):
        XPUPlatform.update_block_size_for_backend(vllm_config)


def test_set_active_mm_loras_builds_tower_and_connector_mappings():
    model = Mock()
    model.get_mm_lora_token_counts.side_effect = (
        lambda *, modality, mm_kwargs, num_mm_embeds: (
            num_mm_embeds + 1,
            num_mm_embeds + 11,
        )
    )
    model.get_mm_mapping.return_value = SimpleNamespace(connector=True)

    lora_manager = Mock()
    lora_manager.supports_tower_connector_lora.return_value = True

    encoder_cache = EncoderCache()
    encoder_cache.mm_features["req-with-lora"] = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="image",
            identifier="img-0",
            mm_position=PlaceholderRange(offset=0, length=2),
        ),
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="image",
            identifier="img-1",
            mm_position=PlaceholderRange(offset=2, length=3),
        ),
    ]
    encoder_cache.mm_features["req-no-lora"] = [
        MultiModalFeatureSpec(
            data=MultiModalKwargsItem.dummy(),
            modality="image",
            identifier="img-2",
            mm_position=PlaceholderRange(offset=0, length=1),
        )
    ]

    lora_state = LoraState(max_num_reqs=4)
    lora_request = LoRARequest("vision-lora", 7, "/tmp/vision-lora")
    lora_state.add_request("req-with-lora", 0, lora_request)
    lora_state.add_request("req-no-lora", 1, None)

    set_active_mm_loras(
        model=model,
        lora_manager=lora_manager,
        encoder_cache=encoder_cache,
        req_id_to_index={
            "req-with-lora": 0,
            "req-no-lora": 1,
        },
        lora_state=lora_state,
        scheduled_encoder_inputs={
            "req-with-lora": [1, 0],
            "req-no-lora": [0],
            "missing-req": [0],
        },
    )

    assert lora_manager.set_active_adapters.call_count == 2

    tower_requests, tower_mapping = lora_manager.set_active_adapters.call_args_list[
        0
    ].args
    assert tower_requests == {lora_request}
    assert tower_mapping.type is LoRAMappingType.TOWER
    assert tower_mapping.prompt_mapping == (7, 7, 0)
    assert tower_mapping.index_mapping == (7, 7, 7, 7, 7, 7, 7, 0, 0)

    connector_requests, connector_mapping = (
        lora_manager.set_active_adapters.call_args_list[1].args
    )
    assert connector_requests == {lora_request}
    assert connector_mapping.type is LoRAMappingType.CONNECTOR
    assert connector_mapping.prompt_mapping == (7, 7, 0)
    assert connector_mapping.index_mapping == ((7,) * 14 + (7,) * 13 + (0,) * 12)


def test_set_active_mm_loras_follows_modality_sorted_encoder_order():
    model = Mock()
    model.get_mm_lora_token_counts.side_effect = (
        lambda *, modality, mm_kwargs, num_mm_embeds: (num_mm_embeds, None)
    )
    lora_manager = Mock()
    lora_manager.supports_tower_connector_lora.return_value = True

    encoder_cache = EncoderCache()
    for req_id, modality, length in [("req-a", "video", 1), ("req-b", "image", 2)]:
        encoder_cache.mm_features[req_id] = [
            MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                modality=modality,
                identifier=f"{req_id}-0",
                mm_position=PlaceholderRange(offset=0, length=length),
            )
        ]
    lora_state = LoraState(max_num_reqs=2)
    lora_request = LoRARequest("vision-lora", 7, "/tmp/vision-lora")
    lora_state.add_request("req-a", 0, lora_request)
    lora_state.add_request("req-b", 1, None)

    set_active_mm_loras(
        model=model,
        lora_manager=lora_manager,
        encoder_cache=encoder_cache,
        req_id_to_index={"req-a": 0, "req-b": 1},
        lora_state=lora_state,
        scheduled_encoder_inputs={"req-a": [0], "req-b": [0]},
    )

    # The image is encoded before the video, so its tokens come first.
    _, tower_mapping = lora_manager.set_active_adapters.call_args_list[0].args
    assert tower_mapping.index_mapping == (0, 0, 7)


def test_reload_weights_path_replaces_object_storage_source(monkeypatch):
    # An engine started from an object-storage URI keeps that URI in
    # model_config.model_weights, which the runai_streamer loader prefers over
    # model_config.model. A new weights_path must replace it, or the loader
    # silently re-streams the original checkpoint.
    loader = Mock()
    loader.get_all_weights.return_value = iter(())
    loader.reload_model.side_effect = partial(BaseModelLoader.reload_model, loader)
    monkeypatch.setattr(reload_inplace_module, "get_model_loader", lambda _: loader)
    monkeypatch.setattr(reload_inplace_module, "start_reload", Mock())
    monkeypatch.setattr(reload_inplace_module, "finish_reload", Mock())

    vllm_config = SimpleNamespace(
        lora_config=None,
        load_config=SimpleNamespace(load_format="runai_streamer", device=None),
        device_config=SimpleNamespace(device="cpu"),
        model_config=SimpleNamespace(
            model="/tmp/pulled-config-files",
            model_weights="s3://bucket/original",
            revision="abc123",
            quantization=None,
        ),
    )

    class EmptyModel(torch.nn.Module):
        def load_weights(self, weights):
            return {name for name, _ in weights}

    model = EmptyModel()

    reload_inplace_module.reload_weights(
        vllm_config,
        model,
        weights_iterator=None,
        weights_path="org/new-model",
        is_checkpoint_format=True,
    )

    loader.get_all_weights.assert_called_once_with(vllm_config.model_config, model)
    cfg = vllm_config.model_config
    assert (cfg.model, cfg.model_weights, cfg.revision) == ("org/new-model", "", None)


def test_reload_weights_reloads_in_checkpoint_draft_first(monkeypatch):
    """Disk reload reloads an in-checkpoint draft (e.g. MTP) before the target,
    inside draft_context() with draft overrides active, passing draft
    model_config and load_config separately without calling replace()."""
    from contextlib import contextmanager

    from vllm.v1.worker.gpu import model_runner as mrv2

    events: list[tuple] = []
    target_model = nn.Module()
    draft_model = nn.Module()
    draft_load_cfg = SimpleNamespace(tag="draft_load")
    draft_model_cfg = SimpleNamespace(model="org/model")
    override_cfg = SimpleNamespace(overridden=True)
    target_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model="org/model"),
        speculative_config=SimpleNamespace(
            draft_model_config=draft_model_cfg,
            prefill_context_kv_only=False,
            apply_draft_overrides=lambda cfg: override_cfg,
        ),
    )

    @contextmanager
    def fake_draft_ctx():
        events.append(("enter_draft_ctx",))
        yield
        events.append(("exit_draft_ctx",))

    @contextmanager
    def fake_set_cfg(cfg):
        events.append(("enter_cfg", cfg))
        yield
        events.append(("exit_cfg",))

    def fake_reload(
        vllm_config,
        model,
        weights_iterator,
        weights_path,
        is_ckpt,
        *,
        model_config=None,
        load_config=None,
    ):
        events.append(
            (
                "reload",
                model,
                vllm_config,
                model_config,
                load_config,
                weights_path,
                is_ckpt,
            )
        )

    monkeypatch.setattr(mrv2, "reload_weights", fake_reload)
    monkeypatch.setattr(mrv2, "get_draft_load_config", lambda cfg: draft_load_cfg)
    monkeypatch.setattr(mrv2, "set_current_vllm_config", fake_set_cfg)

    runner = object.__new__(mrv2.GPUModelRunner)
    runner.vllm_config = target_cfg
    runner.get_model = lambda: target_model
    runner.get_draft_model = lambda: draft_model
    runner.draft_context = fake_draft_ctx
    runner.on_target_weights_replaced = lambda: events.append(("on_replaced",))
    runner.reset_encoder_cache = lambda: None
    runner.reset_mm_cache = lambda: None

    mrv2.GPUModelRunner.reload_weights(
        runner, weights_path="/new/ckpt", is_checkpoint_format=True
    )

    assert events == [
        ("enter_draft_ctx",),
        ("enter_cfg", override_cfg),
        (
            "reload",
            draft_model,
            override_cfg,
            draft_model_cfg,
            draft_load_cfg,
            "/new/ckpt",
            True,
        ),
        ("exit_cfg",),
        ("exit_draft_ctx",),
        ("reload", target_model, target_cfg, None, None, "/new/ckpt", True),
        ("on_replaced",),
    ]


def test_reload_weights_explicit_configs_do_not_touch_vllm_config(monkeypatch):
    """Passing `model_config=` and `load_config=` to `reload_weights` forwards
    both to the loader and `finish_reload` without mutating `vllm_config`."""
    draft_load_cfg = LoadConfig(load_format="auto")
    loader = DefaultModelLoader(draft_load_cfg)
    loader.get_all_weights = Mock(return_value=[])
    loader_cfgs: list[object] = []

    def fake_get_loader(lc):
        loader_cfgs.append(lc)
        return loader

    monkeypatch.setattr(reload_inplace_module, "get_model_loader", fake_get_loader)
    monkeypatch.setattr(reload_inplace_module, "start_reload", Mock())
    finished: list[object] = []
    monkeypatch.setattr(
        reload_inplace_module,
        "finish_reload",
        lambda model, mc, dev: finished.append(mc),
    )

    target_mc = SimpleNamespace(
        model="org/old-model",
        model_weights="s3://bucket/old",
        revision="rev-old",
        quantization=None,
    )
    draft_mc = SimpleNamespace(
        model="org/old-model",
        model_weights="s3://bucket/old",
        revision="rev-old",
        quantization=None,
    )
    vllm_config = SimpleNamespace(
        model_config=target_mc,
        load_config=LoadConfig(load_format="dummy"),
        device_config=SimpleNamespace(device="cpu"),
        lora_config=None,
    )

    class EmptyModel(torch.nn.Module):
        def load_weights(self, weights):
            return {name for name, _ in weights}

    model = EmptyModel()
    reload_inplace_module.reload_weights(
        vllm_config,
        model,
        weights_iterator=None,
        weights_path="/new/ckpt",
        is_checkpoint_format=True,
        model_config=draft_mc,
        load_config=draft_load_cfg,
    )

    assert loader_cfgs == [draft_load_cfg]
    loader.get_all_weights.assert_called_once_with(draft_mc, model)
    assert finished == [draft_mc]
    assert (draft_mc.model, draft_mc.model_weights, draft_mc.revision) == (
        "/new/ckpt",
        "",
        None,
    )
    assert (target_mc.model, target_mc.model_weights, target_mc.revision) == (
        "org/old-model",
        "s3://bucket/old",
        "rev-old",
    )


@pytest.mark.parametrize(
    "weights_iterator,draft_model_name,prefill_context_kv_only",
    [
        (iter(()), "org/model", False),
        (None, "org/separate-draft", False),
        (None, "org/model", True),
    ],
)
def test_reload_weights_skips_draft_when_not_in_checkpoint(
    monkeypatch, weights_iterator, draft_model_name, prefill_context_kv_only
):
    from vllm.v1.worker.gpu import model_runner as mrv2

    reloaded: list[nn.Module] = []
    target_model = nn.Module()
    draft_model = nn.Module()

    monkeypatch.setattr(
        mrv2,
        "reload_weights",
        lambda cfg, model, *args: reloaded.append(model),
    )

    runner = object.__new__(mrv2.GPUModelRunner)
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="org/model"),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(model=draft_model_name),
            prefill_context_kv_only=prefill_context_kv_only,
        ),
    )
    runner.get_model = lambda: target_model
    runner.get_draft_model = lambda: draft_model
    runner.on_target_weights_replaced = lambda: None
    runner.reset_encoder_cache = lambda: None
    runner.reset_mm_cache = lambda: None

    mrv2.GPUModelRunner.reload_weights(runner, weights_iterator=weights_iterator)
    assert reloaded == [target_model]


def test_reload_weights_uses_fresh_generic_loader(monkeypatch):
    """A loader without its own `reload_model` keeps per-load state (e.g. EP
    expert filters) that must not leak into a reload."""
    load_config = LoadConfig(load_format="auto")
    model = nn.Module()
    bind_model_loader(model, DefaultModelLoader(load_config))
    fresh = Mock()
    monkeypatch.setattr(reload_inplace_module, "get_model_loader", lambda _: fresh)

    reload_inplace_module.reload_weights(
        SimpleNamespace(load_config=load_config, model_config=SimpleNamespace()),
        model,
        weights_iterator=None,
        weights_path=None,
        is_checkpoint_format=True,
    )

    fresh.reload_model.assert_called_once()


def test_init_kv_cache_with_kv_sharing_invalid_target_layer_order(default_vllm_config):
    torch.set_default_dtype(torch.float16)
    layer_0 = "model.layers.0.self_attn.attn"
    layer_1 = "model.layers.1.self_attn.attn"
    error_msg = f"{layer_1} must come before the current layer"
    with pytest.raises(ValueError, match=error_msg):
        fwd_context = {
            # initialization below will fail because target layer is invalid;
            # the target layer needs to come before layer 1
            layer_0: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_0,
                kv_sharing_target_layer_name=layer_1,
            ),
            layer_1: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_1,
            ),
        }
        # suppress var not used error
        assert fwd_context is not None


def test_init_kv_cache_with_kv_sharing_target_layer_not_exist(default_vllm_config):
    torch.set_default_dtype(torch.float16)
    layer_0 = "model.layers.0.self_attn.attn"
    layer_1 = "model.layers.1.self_attn.attn"
    invalid_layer = "model.layers.0.cross_attn.attn"
    error_msg = f"{invalid_layer} is not a valid Attention layer in the model"
    with pytest.raises(ValueError, match=error_msg):
        fwd_context = {
            layer_0: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_0,
            ),
            layer_1: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_1,
                # invalid layer: cross_attn.atn doesn't exist!
                kv_sharing_target_layer_name=invalid_layer,
            ),
        }
        # suppress var not used error
        assert fwd_context is not None


def test_init_kv_cache_with_kv_sharing_target_same_as_current(default_vllm_config):
    torch.set_default_dtype(torch.float16)
    layer_0 = "model.layers.0.self_attn.attn"
    layer_1 = "model.layers.1.self_attn.attn"
    error_msg = f"{layer_1} cannot be the same as the current layer"
    with pytest.raises(ValueError, match=error_msg):
        fwd_context = {
            # initialization below will fail because target layer is invalid;
            # the target layer needs to come before layer 1
            layer_0: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_0,
            ),
            layer_1: Attention(
                num_heads=8,
                head_size=64,
                scale=1.0,
                prefix=layer_1,
                kv_sharing_target_layer_name=layer_1,
            ),
        }
        # suppress var not used error
        assert fwd_context is not None


def test_v2_runner_snapshots_late_interleave_adjustment(monkeypatch):
    from vllm.v1.worker.gpu import model_runner as v2_model_runner_module

    runner = object.__new__(v2_model_runner_module.GPUModelRunner)
    runner.parallel_config = SimpleNamespace(cp_kv_cache_interleave_size=16)
    runner.cp_interleave = 1

    class StopInitialization(Exception):
        pass

    monkeypatch.setattr(
        v2_model_runner_module,
        "deepcopy",
        Mock(side_effect=StopInitialization),
    )

    with pytest.raises(StopInitialization):
        runner.initialize_kv_cache(SimpleNamespace())

    assert runner.cp_interleave == 16


def test_get_block_table_width_aligns_to_128_tokens():
    assert get_block_table_width(1875, 64) == 1876
