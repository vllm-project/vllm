# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for attention backend selectors."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.config_utils import create_test_vllm_config
from vllm.config.attention import AttentionConfig
from vllm.config.parallel import ParallelConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig
from vllm.v1.kv_cache_interface import AttentionSpec

# ROCm-specific attention backend selection tests
pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)


@pytest.fixture
def mock_vllm_config():
    """Create a mock VllmConfig for testing."""
    config = MagicMock()
    config.model_config.dtype = torch.float16
    config.model_config.hf_config.architectures = ["LlamaForCausalLM"]
    config.cache_config.block_size = 16
    return config


@pytest.fixture
def mock_get_cdna_version():
    """Mock cdna version arch detection to return True."""
    with patch("vllm.platforms.rocm.get_cdna_version", return_value=3):
        yield


@pytest.fixture
def cleared_attention_selector_cache():
    from vllm.v1.attention.selector import _cached_get_attn_backend

    _cached_get_attn_backend.cache_clear()
    yield
    _cached_get_attn_backend.cache_clear()


def test_deepseek_rocm_backend_registry_paths_are_model_specific():
    assert AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV4.get_path() == (
        "vllm.models.deepseek_v4.amd.rocm.DeepseekV4ROCMAiterMLASparseBackend"
    )
    assert AttentionBackendEnum.ROCM_FLASHMLA_SPARSE_DSV41.get_path() == (
        "vllm.models.deepseek_v41.amd.rocm.DeepseekV41ROCMAiterMLASparseBackend"
    )


@pytest.mark.parametrize(
    "backend_name, expect_warning",
    [
        ("ROCM_FLASHMLA_SPARSE_DSV4", True),
        ("ROCM_FLASHMLA_SPARSE_DSV41", False),
    ],
    ids=["legacy", "canonical"],
)
def test_deepseek_v41_rocm_accepts_legacy_backend_alias(backend_name, expect_warning):
    from vllm.models.deepseek_v41.amd import model as dsv41_model
    from vllm.models.deepseek_v41.amd.rocm import (
        DeepseekV41ROCMAiterMLAAttention,
        DeepseekV41ROCMAiterMLASparseBackend,
    )

    config = SimpleNamespace(
        attention_config=AttentionConfig(backend=backend_name),
        parallel_config=ParallelConfig(),
    )

    with patch.object(dsv41_model.logger, "warning_once") as warning_once:
        selected = dsv41_model._select_dsv4_attn_cls(config)

    assert selected is DeepseekV41ROCMAiterMLAAttention
    if expect_warning:
        warning_once.assert_called_once()
    else:
        warning_once.assert_not_called()
    assert (
        DeepseekV41ROCMAiterMLASparseBackend.get_name() == "ROCM_FLASHMLA_SPARSE_DSV41"
    )


def test_aiter_unified_attention_uses_dedicated_metadata_builder():
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
        RocmAiterUnifiedAttentionMetadataBuilder,
    )
    from vllm.v1.attention.backends.rocm_attn import (
        RocmAttentionBackend,
        RocmAttentionMetadataBuilder,
    )

    assert RocmAttentionBackend.get_builder_cls() is RocmAttentionMetadataBuilder
    assert (
        RocmAiterUnifiedAttentionBackend.get_builder_cls()
        is RocmAiterUnifiedAttentionMetadataBuilder
    )


def test_rocm_attn_graph_capture_keeps_batch_shape():
    """FULL graphs read every row of the live input buffers, so building capture
    metadata must keep the active rows' lengths and leave unused rows empty."""
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadataBuilder
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

    device = torch.device("cpu")
    buffers = InputBuffers(max_num_reqs=16, max_num_tokens=32, device=device)
    batch = InputBatch.make_dummy(num_reqs=2, num_tokens=32, input_buffers=buffers)
    spec = AttentionSpec(block_size=16, num_kv_heads=4, head_size=64, dtype=torch.half)
    builder = RocmAttentionMetadataBuilder(spec, [], create_test_vllm_config(), device)
    builder.build_for_cudagraph_capture(
        CommonAttentionMetadata(
            query_start_loc=batch.query_start_loc,
            query_start_loc_cpu=batch.query_start_loc.clone(),
            seq_lens=batch.seq_lens,
            num_reqs=2,
            num_actual_tokens=32,
            max_query_len=16,
            max_seq_len=16,
            block_table_tensor=torch.zeros((2, 1), dtype=torch.int32),
            slot_mapping=torch.zeros(32, dtype=torch.int64),
        )
    )

    expected = [16, 16] + [0] * 14
    assert buffers.query_start_loc.diff().tolist() == expected
    assert buffers.seq_lens.tolist() == expected


def test_rocm_backends_do_not_support_mm_prefix():
    """Regression test: ROCm backends must not claim mm_prefix support.

    If they do, prefix-LM multimodal models that attend vision tokens
    bidirectionally (e.g. Gemma3 4B) will use bidirectional attention
    via the ROCm backend instead of falling back to Triton, producing
    incorrect results. Remove this test only if support is properly added.
    """
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
    )
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionBackend

    assert not RocmAttentionBackend.supports_mm_prefix(), (
        "RocmAttentionBackend does not support mm_prefix — "
        "defer to Triton unified attention instead for now"
        "See https://github.com/vllm-project/vllm/issues/48172"
    )
    assert not RocmAiterUnifiedAttentionBackend.supports_mm_prefix(), (
        "RocmAiterUnifiedAttentionBackend does not support mm_prefix — "
        "defer to Triton unified attention instead for now"
        "See https://github.com/ROCm/aiter/issues/4168"
    )


def test_segmented_attention_uses_dedicated_backend_components():
    from vllm.v1.attention.backends.rocm_segmented_attn import (
        RocmSegmentedAttentionBackend,
        RocmSegmentedAttentionImpl,
        RocmSegmentedAttentionMetadataBuilder,
    )

    assert (
        RocmSegmentedAttentionBackend.get_builder_cls()
        is RocmSegmentedAttentionMetadataBuilder
    )
    assert RocmSegmentedAttentionBackend.get_impl_cls() is RocmSegmentedAttentionImpl
    assert RocmSegmentedAttentionBackend.get_name() == "ROCM_SEGMENTED_ATTN"
    assert RocmSegmentedAttentionBackend.supports_non_causal()
    assert RocmSegmentedAttentionBackend.supports_sliding_window()
    assert RocmSegmentedAttentionBackend.supports_sink()
    assert not RocmSegmentedAttentionBackend.supports_mm_prefix()


@pytest.mark.parametrize(
    "sliding_window,logits_soft_cap,has_sinks",
    [(4096, None, False), (None, 50.0, False), (None, None, True)],
)
def test_segmented_attention_admits_unified_fallback_features(
    monkeypatch, sliding_window, logits_soft_cap, has_sinks
):
    from vllm.platforms import rocm
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.rocm_segmented_attn import (
        RocmSegmentedAttentionImpl,
    )

    monkeypatch.setattr(rocm, "on_rdna", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx12x", lambda: True)
    sinks = torch.zeros(8) if has_sinks else None

    impl = RocmSegmentedAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=sliding_window,
        kv_cache_dtype="auto",
        logits_soft_cap=logits_soft_cap,
        attn_type=AttentionType.DECODER,
        sinks=sinks,
    )

    assert isinstance(impl, RocmSegmentedAttentionImpl)


@pytest.mark.parametrize(
    "platform,rdna",
    [("cuda", False), ("cpu", False), ("xpu", False), ("rocm", False), ("rocm", True)],
)
def test_segmented_attention_requires_rocm_rdna(monkeypatch, platform, rdna):
    """Reject unsupported platforms before probing ROCm or constructing kernels."""
    from vllm.platforms import rocm
    from vllm.platforms.interface import DeviceCapability
    from vllm.v1.attention.backends import rocm_segmented_attn as segmented

    monkeypatch.setattr(
        segmented,
        "current_platform",
        SimpleNamespace(is_rocm=lambda: platform == "rocm"),
    )

    def on_rdna():
        assert platform == "rocm", "Must not probe ROCm on another platform"
        return rdna

    monkeypatch.setattr(rocm, "on_rdna", on_rdna)
    reason = segmented.RocmSegmentedAttentionBackend.supports_combination(
        128,
        torch.bfloat16,
        "auto",
        32,
        False,
        False,
        False,
        False,
        DeviceCapability(12, 0),
    )
    if rdna:
        assert reason is None
        segmented.RocmSegmentedAttentionImpl(8, 128, 128**-0.5, 2, None, None, "auto")
    else:
        assert reason == "ROCM_SEGMENTED_ATTN requires AMD RDNA GPUs on ROCm"
        with pytest.raises(ValueError, match="requires AMD RDNA GPUs on ROCm"):
            segmented.RocmSegmentedAttentionImpl(
                8, 128, 128**-0.5, 2, None, None, "auto"
            )


@pytest.mark.parametrize("explicit_cache", [False, True])
def test_segmented_triton_cache_survives_standalone_compilation(
    monkeypatch, tmp_path, explicit_cache
):
    """Backend initialization preserves one cache across model compilations."""
    import os

    from vllm.compilation.compiler_interface import InductorStandaloneAdaptor
    from vllm.platforms import rocm
    from vllm.v1.attention.backends.rocm_segmented_attn import (
        RocmSegmentedAttentionImpl,
    )

    monkeypatch.setattr(rocm, "on_rdna", lambda: True)
    monkeypatch.setenv("VLLM_CACHE_ROOT", str(tmp_path))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    expected = tmp_path / "rocm_segmented_attention" / "triton"
    if explicit_cache:
        expected = tmp_path / "custom"
        monkeypatch.setenv("TRITON_CACHE_DIR", str(expected))
    for model in ("target", "draft", "restart_target"):
        RocmSegmentedAttentionImpl(8, 128, 128**-0.5, 2, None, None, "auto")
        assert os.environ["TRITON_CACHE_DIR"] == str(expected)
        assert expected.is_dir()
        InductorStandaloneAdaptor(
            use_aot_compile=True, save_format="binary"
        ).initialize_cache(str(tmp_path / model))
        assert os.environ["TRITON_CACHE_DIR"] == str(expected)


def test_segmented_attention_is_opt_in(monkeypatch):
    from vllm.platforms import rocm
    from vllm.platforms.rocm import RocmPlatform, _get_backend_priorities

    assert AttentionBackendEnum.ROCM_SEGMENTED_ATTN not in _get_backend_priorities(
        use_mla=False, use_sparse=False
    )

    monkeypatch.setattr(rocm, "on_rdna", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx12x", lambda: True)
    config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8",
        block_size=32,
    )

    path = RocmPlatform.get_attn_backend_cls(
        selected_backend=AttentionBackendEnum.ROCM_SEGMENTED_ATTN,
        attn_selector_config=config,
    )

    assert path == AttentionBackendEnum.ROCM_SEGMENTED_ATTN.get_path()


def test_segmented_attention_rejects_mm_prefix_at_selection(monkeypatch):
    from vllm.platforms import rocm
    from vllm.platforms.rocm import RocmPlatform

    monkeypatch.setattr(rocm, "on_rdna", lambda: True)
    config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=32,
        use_mm_prefix=True,
    )

    with pytest.raises(ValueError, match="multimodal token full attention"):
        RocmPlatform.get_attn_backend_cls(
            selected_backend=AttentionBackendEnum.ROCM_SEGMENTED_ATTN,
            attn_selector_config=config,
        )


def test_rdna4_octave_advertises_only_the_supported_head_size(monkeypatch):
    from vllm.platforms import rocm
    from vllm.v1.attention.backends.rocm_octave_attn import (
        RocmOctaveAttentionBackend,
    )

    monkeypatch.setattr(rocm, "on_rdna4", lambda: True)
    assert RocmOctaveAttentionBackend.get_supported_head_sizes() == [256]


@pytest.mark.parametrize("head_dim,rope_dim", [(128, 32), (256, 32), (256, 128)])
def test_qsa_octave_spec_selection_rejects_unsupported_geometry(
    monkeypatch, head_dim, rope_dim
):
    """QSA cache selection must reject an unsupported Octave D/R pair early."""
    from vllm.models.qwen4_exp.amd import model as _qwen4_exp_model  # noqa: F401
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSABackend
    from vllm.platforms import rocm
    from vllm.v1.attention.ops import rocm_octave
    from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

    monkeypatch.setattr(rocm, "on_rdna4", lambda: True)
    monkeypatch.setattr(rocm_octave, "registered_rope_dim", lambda _: rope_dim)
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=2,
        head_size=head_dim,
        dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode("octave_k3v4"),
    )
    with pytest.raises(ValueError, match="only head dimension 256 with 64 RoPE"):
        Qwen4ExpQSABackend.customize_spec(spec)


def test_segmented_attention_forward_uses_dedicated_dispatch(monkeypatch):
    from vllm.config import KernelConfig
    from vllm.platforms import rocm
    from vllm.v1.attention.backends.rocm_segmented_attn import (
        RocmSegmentedAttentionImpl,
    )

    monkeypatch.setattr(rocm, "on_rdna", lambda: True)
    impl = RocmSegmentedAttentionImpl(8, 128, 128**-0.5, 2, None, None, "auto")
    impl._segmented_attention_config = SimpleNamespace(
        kernel_config=KernelConfig(),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=3),
        model_config=SimpleNamespace(max_model_len=16),
    )
    query = torch.empty(3, 8, 128, dtype=torch.bfloat16)
    key = torch.empty(3, 2, 128, dtype=torch.bfloat16)
    value = torch.empty_like(key)
    output = torch.empty_like(query)
    kv_cache = torch.empty(2, 2, 16, 256, dtype=torch.bfloat16)
    metadata = SimpleNamespace(
        num_actual_tokens=3,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
        seq_lens=torch.tensor([3], dtype=torch.int32),
        max_seq_len=3,
        max_query_len=3,
        causal=True,
    )
    layer = SimpleNamespace(_k_scale=torch.ones(()), _v_scale=torch.ones(()))

    with patch(
        "vllm.v1.attention.backends.rocm_segmented_attn.segmented_attention"
    ) as dispatch:
        result = impl.forward(layer, query, key, value, kv_cache, metadata, output)

    assert result is output
    dispatch.assert_called_once()
    assert dispatch.call_args.kwargs["key_cache"].shape == (2, 16, 2, 128)


def test_aiter_unified_attention_capture_preserves_query_start_locations(
    monkeypatch: pytest.MonkeyPatch,
):
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionMetadataBuilder,
    )

    builder = object.__new__(RocmAiterUnifiedAttentionMetadataBuilder)
    metadata = MagicMock()
    metadata.seq_lens = torch.tensor([1048576, 524288], dtype=torch.int32)
    build = MagicMock(return_value=metadata)
    monkeypatch.setattr(builder, "build", build)
    common = MagicMock()
    expected_query_start_loc = torch.tensor([0, 2, 5], dtype=torch.int32)
    common.query_start_loc = expected_query_start_loc.clone()
    metadata.query_start_loc = common.query_start_loc

    actual = builder.build_for_cudagraph_capture(common)

    build.assert_called_once_with(0, common)
    assert actual is metadata
    assert torch.equal(actual.seq_lens, torch.ones_like(actual.seq_lens))
    assert actual.query_start_loc is common.query_start_loc
    assert torch.equal(actual.query_start_loc, expected_query_start_loc)


@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize(
    "env_vars, selected_backend, expected_backend_path",
    [
        # Test Case: Explicit FLEX_ATTENTION backend
        (
            {},
            "FLEX_ATTENTION",
            AttentionBackendEnum.FLEX_ATTENTION.get_path(),
        ),
        # Test Case 1: Default (no env vars, no explicit backend)
        (
            {},
            None,
            AttentionBackendEnum.ROCM_ATTN.get_path(),
        ),
        # Test Case 2: Explicit TRITON_ATTN backend
        (
            {},
            "TRITON_ATTN",
            AttentionBackendEnum.TRITON_ATTN.get_path(),
        ),
        # Test Case 3: Explicit ROCM_ATTN backend
        (
            {},
            "ROCM_ATTN",
            AttentionBackendEnum.ROCM_ATTN.get_path(),
        ),
        # Test Case 4: Explicit ROCM_AITER_FA backend
        (
            {},
            "ROCM_AITER_FA",
            AttentionBackendEnum.ROCM_AITER_FA.get_path(),
        ),
        # Test Case 5: Explicit ROCM_AITER_UNIFIED_ATTN backend
        (
            {},
            "ROCM_AITER_UNIFIED_ATTN",
            AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN.get_path(),
        ),
        # Test Case 6: VLLM_ROCM_USE_AITER=1
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            None,
            AttentionBackendEnum.ROCM_ATTN.get_path(),
        ),
        # Test Case 7: VLLM_ROCM_USE_AITER=1 + explicit TRITON_ATTN
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            "TRITON_ATTN",
            AttentionBackendEnum.TRITON_ATTN.get_path(),
        ),
        # Test Case 8: VLLM_ROCM_USE_AITER=1 + VLLM_ROCM_USE_AITER_MHA=0
        (
            {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MHA": "0"},
            None,
            AttentionBackendEnum.ROCM_ATTN.get_path(),
        ),
        # Test Case 9: VLLM_ROCM_USE_AITER=1 + explicit ROCM_ATTN
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            "ROCM_ATTN",
            AttentionBackendEnum.ROCM_ATTN.get_path(),
        ),
    ],
)
def test_standard_attention_backend_selection(
    env_vars,
    selected_backend,
    expected_backend_path,
    use_dcp,
    mock_vllm_config,
    mock_get_cdna_version,
    monkeypatch,
):
    """Standard ROCm backends remain selectable without DCP and reject DCP."""
    # These cases describe vLLM's default order; gfx1201 and gfx1100 swap
    # ROCM_ATTN and TRITON_ATTN (covered by test_rdna_prefers_triton_attn), and
    # gfx1150..gfx1153 put ROCM_RDNA_ATTN first.
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx115x", lambda: False)
    # Set environment variables
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)

    # Import after setting env vars to ensure they're picked up
    # Reload envs to pick up new environment variables
    import importlib

    import vllm.envs as envs

    importlib.reload(envs)

    # Convert string backend to enum if provided
    backend_enum = None
    if selected_backend:
        backend_enum = getattr(AttentionBackendEnum, selected_backend)

    # Get the backend class path
    from vllm.platforms.rocm import RocmPlatform

    attn_selector_config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_dcp=use_dcp,
    )

    if use_dcp:
        with pytest.raises(ValueError, match="DCP not supported"):
            RocmPlatform.get_attn_backend_cls(backend_enum, attn_selector_config)
        return

    backend_path = RocmPlatform.get_attn_backend_cls(
        selected_backend=backend_enum, attn_selector_config=attn_selector_config
    )

    assert backend_path == expected_backend_path


_AUTO_KV = dict(
    head_size=128, dtype=torch.bfloat16, kv_cache_dtype="auto", block_size=16
)


@pytest.mark.parametrize(
    "arch, selector_kwargs, selected_backend, expected_backend",
    [
        # gfx1201 and gfx1100: TRITON_ATTN, including where ROCM_ATTN would use its
        # HIP paged-attention decode kernel (head 128, block 16, bf16, `auto` KV).
        ("gfx1201", {}, None, AttentionBackendEnum.TRITON_ATTN),
        ("gfx1100", {}, None, AttentionBackendEnum.TRITON_ATTN),
        # An fp8 cache is swapped too; fp8_e5m2 keeps ROCM_ATTN (see
        # get_valid_backends()).
        ("gfx1201", {"kv_cache_dtype": "fp8"}, None, AttentionBackendEnum.TRITON_ATTN),
        ("gfx1100", {"kv_cache_dtype": "fp8"}, None, AttentionBackendEnum.TRITON_ATTN),
        (
            "gfx1201",
            {"kv_cache_dtype": "fp8_e5m2"},
            None,
            AttentionBackendEnum.ROCM_ATTN,
        ),
        (
            "gfx1100",
            {"kv_cache_dtype": "fp8_e5m2"},
            None,
            AttentionBackendEnum.ROCM_ATTN,
        ),
        # An explicitly selected backend is unchanged.
        (
            "gfx1201",
            {},
            AttentionBackendEnum.ROCM_ATTN,
            AttentionBackendEnum.ROCM_ATTN,
        ),
        # Other RDNA archs keep vLLM's default order (ROCM_ATTN first).
        ("gfx1200", {}, None, AttentionBackendEnum.ROCM_ATTN),
        ("gfx1101", {}, None, AttentionBackendEnum.ROCM_ATTN),
    ],
)
def test_rdna_prefers_triton_attn(
    arch,
    selector_kwargs,
    selected_backend,
    expected_backend,
    mock_get_cdna_version,
    cleared_attention_selector_cache,
    monkeypatch,
):
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: arch == "gfx1201")
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: arch == "gfx1100")
    monkeypatch.setattr(rocm, "on_rdna4", lambda: arch in ("gfx1200", "gfx1201"))
    monkeypatch.setattr(rocm, "on_gfx115x", lambda: False)
    config = AttentionSelectorConfig(**{**_AUTO_KV, **selector_kwargs})
    backend_path = rocm.RocmPlatform.get_attn_backend_cls(
        selected_backend=selected_backend, attn_selector_config=config
    )
    assert backend_path == expected_backend.get_path()


def _run_config(
    spec_decode=False,
    hybrid=False,
    sliding_window=None,
    skip_layers=(),
    num_queries_per_kv=None,
):
    """A VllmConfig with the run-wide inputs ROCm ranks ROCM_ATTN by. Use with
    the _gqa_from_run_config fixture for num_queries_per_kv."""
    from vllm.config import VllmConfig

    config = VllmConfig()
    if spec_decode:
        config.speculative_config = SimpleNamespace(enable_adaptive_verification=False)
    config.model_config = SimpleNamespace(
        is_hybrid=hybrid,
        hf_text_config=SimpleNamespace(sliding_window=sliding_window),
        rswa_window=None,
        attn_type="decoder",
        num_queries_per_kv=num_queries_per_kv,
    )
    if skip_layers:
        config.cache_config.kv_cache_dtype_skip_layers = list(skip_layers)
        config.cache_config.cache_dtype = "fp8"
    return config


@pytest.fixture
def _gqa_from_run_config(monkeypatch):
    """Read the GQA ratio from _run_config's stand-in model config."""
    from vllm.v1.attention import selector

    monkeypatch.setattr(
        selector,
        "get_num_queries_per_kv",
        lambda config: config.model_config.num_queries_per_kv,
    )


# (AttentionSelectorConfig fields, _run_config kwargs) where ROCM_ATTN would
# not run its HIP kernel on CDNA.
_HIP_KERNEL_FALLBACKS = [
    ({}, {"spec_decode": True}),
    ({}, {"hybrid": True}),
    # #71503: one sliding-window layer moves every layer off the kernel.
    ({}, {"sliding_window": 4096}),
    ({"has_sliding_window": True}, {}),
    # #54438
    ({"head_size": 256}, {}),
    # #70172
    ({}, {"skip_layers": ("0",)}),
    ({}, {"num_queries_per_kv": 32}),
]


@pytest.mark.parametrize(
    "arch, expected_backend",
    [
        ("gfx1201", AttentionBackendEnum.TRITON_ATTN),
        ("gfx1100", AttentionBackendEnum.TRITON_ATTN),
        ("gfx1200", AttentionBackendEnum.ROCM_ATTN),
        ("gfx1101", AttentionBackendEnum.ROCM_ATTN),
        ("gfx1151", AttentionBackendEnum.ROCM_ATTN),
    ],
)
def test_rdna_spec_decode_order_is_unchanged(
    arch, expected_backend, mock_get_cdna_version, monkeypatch
):
    """Spec decode picks what dense does on RDNA, as on main. Ranking ROCM_ATTN
    by its HIP kernel is for CDNA only."""
    import vllm.platforms.rocm as rocm
    from vllm.config import set_current_vllm_config

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: arch == "gfx1201")
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: arch == "gfx1100")
    monkeypatch.setattr(rocm, "on_rdna4", lambda: arch in ("gfx1200", "gfx1201"))
    monkeypatch.setattr(rocm, "on_gfx1x", lambda: True)
    monkeypatch.setattr(rocm, "on_cdna", lambda: False)
    with set_current_vllm_config(_run_config(spec_decode=True)):
        backend_path = rocm.RocmPlatform.get_attn_backend_cls(
            selected_backend=None,
            attn_selector_config=AttentionSelectorConfig(**_AUTO_KV),
        )
    assert backend_path == expected_backend.get_path()


@pytest.mark.parametrize(
    "selector_kwargs, run_kwargs, uses_hip_kernel",
    [
        ({}, {}, True),
        ({"head_size": 64}, {}, True),
        ({"block_size": 32}, {}, True),
        ({"dtype": torch.float16}, {}, True),
        ({"kv_cache_dtype": "fp8"}, {}, True),
        ({}, {"num_queries_per_kv": 16}, True),
        *[(*case, False) for case in _HIP_KERNEL_FALLBACKS],
        ({"head_size": 96}, {}, False),
        ({"head_size": 80}, {}, False),
        ({"block_size": 64}, {}, False),
        ({"dtype": torch.float32}, {}, False),
    ],
)
def test_rocm_attn_uses_hip_kernel(
    selector_kwargs, run_kwargs, uses_hip_kernel, _gqa_from_run_config, monkeypatch
):
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_cdna", lambda: True)
    config = AttentionSelectorConfig(**{**_AUTO_KV, **selector_kwargs})
    assert (
        rocm._rocm_attn_uses_hip_kernel(config, _run_config(**run_kwargs))
        == uses_hip_kernel
    )


@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize(
    "env_vars, selected_backend, block_size, expected_backend_path, should_raise",
    [
        # Test Case 1: TRITON_MLA with block_size != 1
        (
            {},
            "TRITON_MLA",
            16,
            AttentionBackendEnum.TRITON_MLA.get_path(),
            False,
        ),
        # Test Case 2: TRITON_MLA with block_size == 1 (should raise)
        (
            {},
            "TRITON_MLA",
            1,
            None,
            True,
        ),
        # Test Case 3: ROCM_AITER_MLA with block_size == 1
        (
            {},
            "ROCM_AITER_MLA",
            1,
            AttentionBackendEnum.ROCM_AITER_MLA.get_path(),
            False,
        ),
        # Test Case 4: ROCM_AITER_MLA with block_size != 1 (should raise)
        (
            {},
            "ROCM_AITER_MLA",
            16,
            AttentionBackendEnum.ROCM_AITER_MLA.get_path(),
            False,
        ),
        # Test Case 5: VLLM_ROCM_USE_AITER=1 with block_size == 1
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            None,
            1,
            AttentionBackendEnum.ROCM_AITER_MLA.get_path(),
            False,
        ),
        # Test Case 6: VLLM_ROCM_USE_AITER=1 with block_size == 16
        # (should use ROCM_AITER_MLA now, as it supports block_size 16)
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            None,
            16,
            AttentionBackendEnum.ROCM_AITER_MLA.get_path(),
            False,
        ),
        # Test Case 7: VLLM_ROCM_USE_AITER=1 + explicit TRITON_MLA
        (
            {"VLLM_ROCM_USE_AITER": "1"},
            "TRITON_MLA",
            16,
            AttentionBackendEnum.TRITON_MLA.get_path(),
            False,
        ),
        # Test Case 8: Explicit ROCM_AITER_TRITON_MLA
        (
            {},
            "ROCM_AITER_TRITON_MLA",
            16,
            AttentionBackendEnum.ROCM_AITER_TRITON_MLA.get_path(),
            False,
        ),
    ],
)
def test_mla_backend_selection(
    env_vars,
    selected_backend,
    block_size,
    expected_backend_path,
    should_raise,
    use_dcp,
    mock_vllm_config,
    monkeypatch,
):
    """Dense MLA remains selectable with DCP for valid block sizes."""
    # Set environment variables
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)

    # Import after setting env vars
    # Reload envs
    import importlib

    import vllm.envs as envs

    importlib.reload(envs)

    # Mock is_aiter_mla_enabled based on env vars and block_size
    aiter_enabled = env_vars.get("VLLM_ROCM_USE_AITER") == "1"

    mock_rocm_ops = MagicMock()
    mock_rocm_ops.is_mla_enabled.return_value = aiter_enabled
    mock_aiter_module = MagicMock()
    mock_aiter_module.rocm_aiter_ops = mock_rocm_ops

    with patch.dict("sys.modules", {"vllm._aiter_ops": mock_aiter_module}):
        # Convert string backend to enum if provided
        backend_enum = None
        if selected_backend:
            backend_enum = getattr(AttentionBackendEnum, selected_backend)

        from vllm.platforms.rocm import RocmPlatform

        if should_raise:
            with pytest.raises(ValueError):
                attn_selector_config = AttentionSelectorConfig(
                    head_size=128,
                    dtype=torch.float16,
                    kv_cache_dtype="auto",
                    block_size=block_size,
                    use_mla=True,
                    has_sink=False,
                    use_sparse=False,
                    use_dcp=use_dcp,
                )
                attn_selector_config = AttentionSelectorConfig(
                    head_size=128,
                    dtype=torch.float16,
                    kv_cache_dtype="auto",
                    block_size=block_size,
                    use_mla=True,
                    has_sink=False,
                    use_sparse=False,
                    use_dcp=use_dcp,
                )
                backend_path = RocmPlatform.get_attn_backend_cls(
                    selected_backend=backend_enum,
                    attn_selector_config=attn_selector_config,
                )

        else:
            attn_selector_config = AttentionSelectorConfig(
                head_size=128,
                dtype=torch.float16,
                kv_cache_dtype="auto",
                block_size=block_size,
                use_mla=True,
                has_sink=False,
                use_sparse=False,
                use_dcp=use_dcp,
            )

            backend_path = RocmPlatform.get_attn_backend_cls(
                selected_backend=backend_enum, attn_selector_config=attn_selector_config
            )

            assert backend_path == expected_backend_path


@pytest.mark.parametrize("has_sink", [False, True])
@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize(
    "selected_backend", [None, AttentionBackendEnum.ROCM_AITER_MLA_SPARSE]
)
def test_sparse_mla_backend_dcp_support(selected_backend, use_dcp, has_sink):
    """Sparse MLA supports DCP unless sinks leave it without a mergeable LSE."""
    from vllm.platforms.rocm import RocmPlatform

    selector_config = AttentionSelectorConfig(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=16,
        use_mla=True,
        has_sink=has_sink,
        use_sparse=True,
        use_dcp=use_dcp,
    )
    if use_dcp and has_sink:
        with pytest.raises(ValueError, match="DCP not supported"):
            RocmPlatform.get_attn_backend_cls(selected_backend, selector_config)
        return
    assert RocmPlatform.get_attn_backend_cls(selected_backend, selector_config) == (
        AttentionBackendEnum.ROCM_AITER_MLA_SPARSE.get_path()
    )


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "bfloat16", "fp8"])
def test_sparse_mla_backend_pcp_dcp_requires_fp8_kv(kv_cache_dtype):
    """PCP+DCP with a BF16 KV cache produces wrong outputs, so reject it."""
    from vllm.platforms.rocm import RocmPlatform

    selector_config = AttentionSelectorConfig(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=16,
        use_mla=True,
        use_sparse=True,
        use_pcp=True,
        use_dcp=True,
    )
    if kv_cache_dtype != "fp8":
        with pytest.raises(ValueError, match="requires an fp8 KV cache"):
            RocmPlatform.get_attn_backend_cls(None, selector_config)
        return
    assert RocmPlatform.get_attn_backend_cls(None, selector_config) == (
        AttentionBackendEnum.ROCM_AITER_MLA_SPARSE.get_path()
    )


@pytest.mark.parametrize("use_pcp", [False, True])
def test_sparse_mla_backend_fp8_ds_mla_dcp_support(use_pcp):
    """fp8_ds_mla DCP runs the packed-row path, which has no PCP+DCP KV gather."""
    from vllm.platforms.rocm import RocmPlatform

    selector_config = AttentionSelectorConfig(
        head_size=576,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8_ds_mla",
        block_size=64,
        use_mla=True,
        use_sparse=True,
        use_pcp=use_pcp,
        use_dcp=True,
    )
    backend = AttentionBackendEnum.ROCM_AITER_MLA_SPARSE
    if use_pcp:
        with pytest.raises(ValueError, match="fp8_ds_mla"):
            RocmPlatform.get_attn_backend_cls(backend, selector_config)
        return
    assert RocmPlatform.get_attn_backend_cls(backend, selector_config) == (
        backend.get_path()
    )


@pytest.mark.parametrize("use_dcp", [False, True])
@pytest.mark.parametrize(
    "selected_backend, head_size, kv_cache_dtype",
    [
        (AttentionBackendEnum.TRITON_ATTN_DIFFKV, 192, "bfloat16"),
        # A 128-dimensional head uses 118 packed bytes, or 59 fp16 elements.
        (AttentionBackendEnum.TURBOQUANT, 59, "turboquant_k3v4_nc"),
    ],
)
def test_specialized_attention_backends_reject_dcp(
    selected_backend, head_size, kv_cache_dtype, use_dcp
):
    """Valid DiffKV and compressed-cache configurations must reject DCP."""
    from vllm.platforms.rocm import RocmPlatform

    selector_config = AttentionSelectorConfig(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype=kv_cache_dtype,
        block_size=16,
        use_dcp=use_dcp,
    )
    if use_dcp:
        with pytest.raises(ValueError, match="DCP not supported"):
            RocmPlatform.get_attn_backend_cls(selected_backend, selector_config)
    else:
        assert RocmPlatform.get_attn_backend_cls(selected_backend, selector_config) == (
            selected_backend.get_path()
        )


def test_aiter_fa_requires_mi3xx(mock_vllm_config):
    """Test that ROCM_AITER_FA requires CDNA3+ architecture."""
    from vllm.platforms.rocm import RocmPlatform

    # Mock cdna version to return 1 (used by supports_compute_capability)
    with (
        patch("vllm.platforms.rocm.get_cdna_version", return_value=1),
        pytest.raises(
            ValueError,
            match="compute capability not supported",
        ),
    ):
        attn_selector_config = AttentionSelectorConfig(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
        )

        RocmPlatform.get_attn_backend_cls(
            selected_backend=AttentionBackendEnum.ROCM_AITER_FA,
            attn_selector_config=attn_selector_config,
        )


@pytest.fixture
def turboquant_run_config():
    """Current config of a run whose KV cache dtype is a turboquant_* preset."""
    config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="turboquant_k8v4")
    )
    with patch(
        "vllm.config.get_current_vllm_config_or_none",
        return_value=config,
    ):
        yield config


def test_turboquant_boundary_selection_is_not_cached_from_ordinary_run(
    cleared_attention_selector_cache,
    monkeypatch,
):
    import vllm.platforms.rocm as rocm

    # The ordinary run expects vLLM's default order (gfx1201/gfx1100 swap it).
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: False)
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
    from vllm.v1.attention.selector import get_attn_backend
    from vllm.v1.kv_cache_layout import KVCacheLayout

    ordinary_config = VllmConfig(cache_config=CacheConfig(cache_dtype="auto"))
    turboquant_config = VllmConfig(
        cache_config=CacheConfig(cache_dtype="turboquant_k8v4")
    )

    backend_priorities = [
        AttentionBackendEnum.ROCM_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.TURBOQUANT,
    ]
    with patch(
        "vllm.platforms.rocm._get_backend_priorities",
        return_value=backend_priorities,
    ):
        with set_current_vllm_config(ordinary_config):
            ordinary_backend = get_attn_backend(128, torch.float16, "auto")

        with set_current_vllm_config(turboquant_config):
            boundary_backend = get_attn_backend(128, torch.float16, "auto")
            quantized_backend = get_attn_backend(128, torch.float16, "turboquant_k8v4")

    assert ordinary_backend is AttentionBackendEnum.ROCM_ATTN.get_class()
    assert quantized_backend is AttentionBackendEnum.TURBOQUANT.get_class()
    assert get_supported_kv_cache_layouts([boundary_backend, quantized_backend]) == [
        KVCacheLayout.LBNHC
    ]


def test_ultraquant_boundary_selection_shares_a_layout(
    cleared_attention_selector_cache,
    monkeypatch,
):
    """Automatic selection for an ultraquant_4bit run must give the native-dtype
    boundary layers a backend whose KV layout ULTRAQUANT can share; otherwise
    get_supported_kv_cache_layouts() fails at engine startup."""
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: False)
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
    from vllm.v1.attention.selector import get_attn_backend

    ultraquant_config = VllmConfig(
        cache_config=CacheConfig(cache_dtype="ultraquant_4bit")
    )
    backend_priorities = [
        AttentionBackendEnum.ROCM_ATTN,
        AttentionBackendEnum.TRITON_ATTN,
        AttentionBackendEnum.ULTRAQUANT,
    ]
    with (
        patch(
            "vllm.platforms.rocm._get_backend_priorities",
            return_value=backend_priorities,
        ),
        set_current_vllm_config(ultraquant_config),
    ):
        boundary_backend = get_attn_backend(128, torch.bfloat16, "auto")
        quantized_backend = get_attn_backend(128, torch.bfloat16, "ultraquant_4bit")

    assert quantized_backend is AttentionBackendEnum.ULTRAQUANT.get_class()
    assert boundary_backend is not AttentionBackendEnum.ROCM_ATTN.get_class()
    assert get_supported_kv_cache_layouts([boundary_backend, quantized_backend])


def test_turboquant_run_does_not_mask_unsupported_selected_backend(
    turboquant_run_config,
):
    from vllm.platforms.rocm import RocmPlatform

    attn_selector_config = AttentionSelectorConfig(
        head_size=128,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=16,
    )

    with (
        patch("vllm.platforms.rocm.get_cdna_version", return_value=1),
        pytest.raises(ValueError, match="compute capability not supported"),
    ):
        RocmPlatform.get_attn_backend_cls(
            selected_backend=AttentionBackendEnum.ROCM_AITER_FA,
            attn_selector_config=attn_selector_config,
        )


def test_turboquant_layout_check_respects_backend_override():
    from vllm.platforms.rocm import _shares_layout_with_turboquant
    from vllm.v1.kv_cache_layout import KVCacheLayout

    boundary_backend = MagicMock()
    boundary_backend.supported_kv_cache_layouts.return_value = (KVCacheLayout.LBHNC,)
    turboquant_override = MagicMock()
    turboquant_override.supported_kv_cache_layouts.return_value = (KVCacheLayout.LBHNC,)

    with patch.object(
        AttentionBackendEnum.TURBOQUANT,
        "get_class",
        return_value=turboquant_override,
    ) as get_turboquant_class:
        assert _shares_layout_with_turboquant(boundary_backend)
    get_turboquant_class.assert_called_once_with()


@pytest.mark.parametrize(
    "selected_backend",
    [None, "ROCM_ATTN", "ROCM_AITER_FA", "TURBOQUANT"],
)
def test_turboquant_boundary_layers_share_a_layout(
    selected_backend,
    turboquant_run_config,
    mock_get_cdna_version,
):
    """A turboquant_* run must resolve to backends with a common KV layout.

    The boundary layers keep the native dtype and pick their own backend while
    every other layer picks TURBOQUANT. Engine startup hard-errors when the two
    share no layout, so the boundary layers must not land on a native ROCm or
    AITER backend, whichever backend the run asked for.
    """
    from vllm.platforms.rocm import RocmPlatform
    from vllm.utils.import_utils import resolve_obj_by_qualname
    from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts

    backend_enum = (
        getattr(AttentionBackendEnum, selected_backend) if selected_backend else None
    )

    def resolve(kv_cache_dtype):
        path = RocmPlatform.get_attn_backend_cls(
            selected_backend=backend_enum,
            attn_selector_config=AttentionSelectorConfig(
                head_size=128,
                dtype=torch.float16,
                kv_cache_dtype=kv_cache_dtype,
                block_size=16,
            ),
        )
        return resolve_obj_by_qualname(path)

    boundary_backend = resolve("auto")
    quantized_backend = resolve("turboquant_k8v4")

    assert quantized_backend is AttentionBackendEnum.TURBOQUANT.get_class()
    # Raises when the intersection is empty, which is the startup failure.
    assert get_supported_kv_cache_layouts([boundary_backend, quantized_backend])


def test_sparse_not_supported(mock_vllm_config):
    """Test that sparse MLA without use_mla flag raises an error."""
    from vllm.platforms.rocm import RocmPlatform

    with pytest.raises(
        ValueError,
        match="No valid attention backend found",
    ):
        attn_selector_config = AttentionSelectorConfig(
            head_size=128,
            dtype=torch.float16,
            kv_cache_dtype="auto",
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=True,
        )

        RocmPlatform.get_attn_backend_cls(
            selected_backend=None, attn_selector_config=attn_selector_config
        )


def _kv_connector_selector_config() -> AttentionSelectorConfig:
    return AttentionSelectorConfig(
        head_size=128,
        dtype=torch.float16,
        kv_cache_dtype="auto",
        block_size=16,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_kv_connector=True,
    )


def test_unified_attn_declares_kv_connector_support():
    """ROCM_AITER_UNIFIED_ATTN opts into KV connectors and ROCM_ATTN does not."""
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
    )
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionBackend

    assert RocmAiterUnifiedAttentionBackend.supports_kv_connector() is True
    assert RocmAttentionBackend.supports_kv_connector() is False


def test_unified_attn_supports_kv_connector(mock_vllm_config, mock_get_cdna_version):
    """ROCM_AITER_UNIFIED_ATTN can be selected with KV connectors."""
    from vllm.platforms.rocm import RocmPlatform

    backend_path = RocmPlatform.get_attn_backend_cls(
        selected_backend=AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN,
        attn_selector_config=_kv_connector_selector_config(),
    )

    assert backend_path == AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN.get_path()


def test_rocm_attn_rejects_kv_connector(mock_vllm_config, mock_get_cdna_version):
    """Selecting ROCM_ATTN with a KV connector is illegal."""
    from vllm.platforms.rocm import RocmPlatform

    attn_selector_config = _kv_connector_selector_config()

    with pytest.raises(ValueError, match="KV connector not supported"):
        RocmPlatform.get_attn_backend_cls(
            selected_backend=AttentionBackendEnum.ROCM_ATTN,
            attn_selector_config=attn_selector_config,
        )


@pytest.mark.parametrize(
    "aiter_found, expected_backend",
    [
        (True, AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN),
        (False, AttentionBackendEnum.TRITON_ATTN),
    ],
)
def test_auto_selection_for_kv_connector(
    aiter_found, expected_backend, mock_vllm_config, mock_get_cdna_version
):
    """Auto-selection with a KV connector and AITER enabled resolves to unified attn,
    and to triton attn if AITER not enabled."""
    from vllm.platforms.rocm import RocmPlatform

    with patch(
        "vllm._aiter_ops.is_aiter_found_and_supported", return_value=aiter_found
    ):
        backend_path = RocmPlatform.get_attn_backend_cls(
            selected_backend=None,
            attn_selector_config=_kv_connector_selector_config(),
        )

    assert backend_path == expected_backend.get_path()


def test_unified_attn_prefers_block_contiguous_layout():
    """Unified attn prefers a block-first KV layout, hence ok with kv connectors."""
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
    )
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionBackend

    unified_preferred = RocmAiterUnifiedAttentionBackend.supported_kv_cache_layouts()[0]
    rocm_attn_preferred = RocmAttentionBackend.supported_kv_cache_layouts()[0]

    assert unified_preferred.is_block_contiguous is True
    assert rocm_attn_preferred.is_block_contiguous is False


def test_unified_attn_drops_lhbnc_with_kv_connector():
    """Connectors move a block as one contiguous byte range, which LHBNC breaks."""
    from vllm.config import KVTransferConfig, VllmConfig, set_current_vllm_config
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
    )
    from vllm.v1.kv_cache_interface import KVCacheLayout

    assert KVCacheLayout.LHBNC in (
        RocmAiterUnifiedAttentionBackend.supported_kv_cache_layouts()
    )

    config = VllmConfig(
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleConnector", kv_role="kv_both"
        )
    )
    with set_current_vllm_config(config):
        layouts = RocmAiterUnifiedAttentionBackend.supported_kv_cache_layouts()

    assert layouts
    assert all(layout.is_block_compact for layout in layouts)


@pytest.mark.parametrize(
    "case, aiter_found, use_aiter, expected",
    [
        *[
            (case, True, False, AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)
            for case in _HIP_KERNEL_FALLBACKS
        ],
        # AITER MHA on: ROCM_AITER_FA would come next, so main's order stays.
        (({}, {"spec_decode": True}), True, True, AttentionBackendEnum.ROCM_ATTN),
        # No aiter (e.g. gfx90a): TRITON_ATTN would come next; main's order.
        (({}, {"spec_decode": True}), False, False, AttentionBackendEnum.ROCM_ATTN),
    ],
)
def test_cdna_ranks_rocm_attn_after_aiter_unified_without_hip_kernel(
    case,
    aiter_found,
    use_aiter,
    expected,
    mock_get_cdna_version,
    _gqa_from_run_config,
    monkeypatch,
):
    """Where ROCM_ATTN would run its Triton fallbacks, ROCM_AITER_UNIFIED_ATTN
    takes the top."""
    import vllm.platforms.rocm as rocm
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.config import set_current_vllm_config

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1100", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx1x", lambda: False)
    monkeypatch.setattr(rocm, "on_cdna", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", use_aiter)
    monkeypatch.setattr(rocm_aiter_ops, "_MHA_ENABLED", True)

    selector_kwargs, run_kwargs = case
    config = AttentionSelectorConfig(**{**_AUTO_KV, **selector_kwargs})
    with (
        set_current_vllm_config(_run_config(**run_kwargs)),
        patch("vllm._aiter_ops.is_aiter_found_and_supported", return_value=aiter_found),
    ):
        backend_path = rocm.RocmPlatform.get_attn_backend_cls(
            selected_backend=None, attn_selector_config=config
        )
    assert backend_path == expected.get_path()


def test_cdna_keeps_rocm_attn_where_aiter_unified_rejects(
    mock_get_cdna_version, monkeypatch
):
    """fp32 skips the HIP kernel, but ROCM_AITER_UNIFIED_ATTN rejects it, so
    ROCM_ATTN is still picked rather than TRITON_ATTN."""
    import vllm.platforms.rocm as rocm
    from vllm._aiter_ops import rocm_aiter_ops

    monkeypatch.setattr(rocm, "on_gfx1x", lambda: False)
    monkeypatch.setattr(rocm, "on_cdna", lambda: True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", False)
    config = AttentionSelectorConfig(**{**_AUTO_KV, "dtype": torch.float32})
    with patch("vllm._aiter_ops.is_aiter_found_and_supported", return_value=True):
        backend_path = rocm.RocmPlatform.get_attn_backend_cls(
            selected_backend=None, attn_selector_config=config
        )
    assert backend_path == AttentionBackendEnum.ROCM_ATTN.get_path()


@pytest.mark.parametrize(
    "run_kwargs, key",
    [
        ({"spec_decode": True}, "_use_spec_decode"),
        ({"hybrid": True}, "_run_is_hybrid"),
        ({"sliding_window": 4096}, "_run_has_sliding_window"),
        ({"skip_layers": ("0",)}, "_run_kv_cache_dtype_skip_layers"),
    ],
)
def test_run_wide_ranking_inputs_are_in_selection_cache_key(run_kwargs, key):
    """ROCm reads them from the run's config, so the selection cache is keyed by
    them; a second engine in the same process does not reuse a stale choice."""
    from vllm.config import set_current_vllm_config
    from vllm.v1.attention import selector

    keys = []
    for config in (_run_config(), _run_config(**run_kwargs)):
        with (
            set_current_vllm_config(config),
            patch.object(selector, "_cached_get_attn_backend") as cached,
        ):
            selector.get_attn_backend(128, torch.bfloat16, "auto")
        keys.append(cached.call_args.kwargs[key])
    assert keys[0] != keys[1]


def test_ultraquant_starts_with_automatic_backend_selection(vllm_runner):
    """ultraquant_4bit without --attention-backend: the boundary layers must get a
    backend whose KV layout UltraQuant can share, so the engine starts and answers.
    Before the fix startup failed with "No KV cache layout satisfies every
    supported set"."""
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        kv_cache_dtype="ultraquant_4bit",
        max_model_len=1024,
        enforce_eager=True,
    ) as llm:
        outputs = llm.generate_greedy(["The capital of France is"], max_tokens=8)
    assert "Paris" in outputs[0][1]
