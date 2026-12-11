# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch

from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.config.cache import CacheConfig
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.models.qwen4_exp.common.qsa import packed_qsa_block_size
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
)

# Qwen4-35B-A3B geometry: 40 layers (3:1 GDN:QSA = 30 linear + 10 QSA),
# 2 KV heads, head_dim=256, indexer_head_dim=128, compress_ratio=4.
_QWEN4_35B_LAYER_TYPES = [
    "qwen_sparse_attention" if (i + 1) % 4 == 0 else "linear_attention"
    for i in range(40)
]


def _qwen4_35b_text_config(**overrides) -> SimpleNamespace:
    values = {
        "hidden_size": 2048,
        "hc_count": 4,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "layer_types": list(_QWEN4_35B_LAYER_TYPES),
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 1024,
        "mtp_num_hidden_layers": 1,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _gdn_state_bytes(tp_size: int, num_spec: int = 0) -> int:
    shapes = MambaStateShapeCalculator.gated_delta_net_state_shape(
        tp_size, 16, 32, 128, 128, 4, num_spec
    )
    dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        torch.bfloat16, "auto", "float32", False
    )
    return MambaSpec(shapes=shapes, dtypes=dtypes, block_size=-1).page_size_bytes


def _ple_state_bytes(num_spec: int = 0) -> int:
    shapes = MambaStateShapeCalculator.short_conv_state_shape(
        tp_world_size=1,
        intermediate_size=2048 * 4,
        conv_kernel=(4 - 1) * 3 + 1,
        num_spec=num_spec,
    )
    dtypes = MambaStateDtypeCalculator.short_conv_state_dtype(torch.bfloat16, "auto")
    return MambaSpec(
        shapes=shapes, dtypes=dtypes, block_size=-1, tp_replicated=True
    ).page_size_bytes


def _make_vllm_config(
    *,
    cache_dtype: str = "nvfp4",
    indexer_kv_dtype: str = "fp8",
    tp_size: int = 1,
    pp_size: int = 1,
    block_size: int | None = 16,
    spec_method: str | None = None,
    num_spec: int = 0,
    kv_cache_layout: str | None = None,
    kv_cache_dtype_skip_layers: list[str] | None = None,
    hisparse_config: object | None = None,
    enable_prefix_caching: bool = True,
    text_config: SimpleNamespace | None = None,
) -> SimpleNamespace:
    text_cfg = text_config or _qwen4_35b_text_config()
    total_kv_heads = text_cfg.num_key_value_heads
    local_kv_heads = max(1, total_kv_heads // tp_size)

    spec_config = (
        SimpleNamespace(
            method=spec_method,
            num_speculative_tokens=num_spec,
            draft_model_config=None,
            draft_parallel_config=None,
        )
        if spec_method is not None
        else None
    )

    cache_config = CacheConfig(
        cache_dtype=cache_dtype,
        block_size=block_size if block_size is not None else 16,
        enable_prefix_caching=enable_prefix_caching,
        mamba_ssm_cache_dtype="float32",
        kv_cache_dtype_skip_layers=kv_cache_dtype_skip_layers or [],
    )
    if block_size is None:
        cache_config.block_size = None  # type: ignore[assignment]
    cache_config.kv_cache_layout = kv_cache_layout
    attention_config = AttentionConfig(
        indexer_kv_dtype=indexer_kv_dtype,
        hisparse_config=hisparse_config,
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=text_cfg,
            dtype=torch.bfloat16,
            use_mla=False,
            architecture="Qwen4ExpForConditionalGeneration",
            max_model_len=8192,
            original_max_model_len=8192,
            supports_kv_cache_grouping=False,
            get_head_size=lambda: text_cfg.head_dim,
            get_num_kv_heads=lambda _pc: local_kv_heads,
        ),
        cache_config=cache_config,
        attention_config=attention_config,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            pipeline_parallel_size=pp_size,
            decode_context_parallel_size=1,
        ),
        speculative_config=spec_config,
        kv_transfer_config=None,
        num_reprefillable_tokens=num_spec,
        max_in_flight_tokens=1 + num_spec,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            max_num_seqs=1,
        ),
    )


@pytest.mark.parametrize(
    (
        "cache_dtype",
        "indexer_kv_dtype",
        "attn_page_1_tok",
        "spec_method",
        "num_spec",
        "expected_block_size",
        "min_fill",
    ),
    [
        # NVFP4 + FP8 indexer: exact 576 B/tok even when caller passes uncustomized
        # dense uint8 1024 B/tok (before #72097) OR customized 576 B/tok (after #72097).
        ("nvfp4", "fp8", 1024, None, 0, 1088, 0.97),
        ("nvfp4", "fp8", 576, None, 0, 1088, 0.97),
        # NVFP4 + BF16/auto indexer (64 B/tok): 10*(576+64)=6400 B/tok -> 1024 tok.
        ("nvfp4", "bf16", 576, None, 0, 1024, 0.98),
        ("nvfp4", "auto", 576, None, 0, 1024, 0.98),
        # NVFP4 + MTP k=3: 11 QSA layers, GDN=2,195,456 B -> 1024 tok (96.2% fill).
        ("nvfp4", "fp8", 1024, "mtp", 3, 1024, 0.96),
        ("nvfp4", "fp8", 576, "mtp", 3, 1024, 0.96),
        # Non-MTP speculators do not add QSA layers to the attention row.
        ("nvfp4", "fp8", 576, "ngram", 3, 1088, 0.95),
        ("nvfp4", "fp8", 576, "dflash", 3, 1088, 0.95),
        # FP8 + FP8 indexer: 10*(1024+32)=10560 B/tok -> 640 tok (95.3% fill).
        ("fp8", "fp8", 1024, None, 0, 640, 0.95),
        ("fp8_e4m3", "fp8", 1024, "mtp", 3, 576, 0.98),
        # BF16 / auto + BF16 indexer: 10*(2048+64)=21120 B/tok -> 320 tok (95.3% fill).
        ("bfloat16", "bf16", 2048, None, 0, 320, 0.95),
        ("auto", "auto", 2048, None, 0, 320, 0.95),
        # AMD Octave / custom packed dtype via attn_page_size_1_token.
        ("fp8", "fp8", 768, None, 0, 832, 0.96),
    ],
)
def test_packed_qsa_block_size_dtypes_and_spec_modes(
    cache_dtype: str,
    indexer_kv_dtype: str,
    attn_page_1_tok: int,
    spec_method: str | None,
    num_spec: int,
    expected_block_size: int,
    min_fill: float,
) -> None:
    vllm_config = _make_vllm_config(
        cache_dtype=cache_dtype,
        indexer_kv_dtype=indexer_kv_dtype,
        spec_method=spec_method,
        num_spec=num_spec,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1, num_spec=num_spec)
    ple_bytes = _ple_state_bytes(num_spec=num_spec)
    mamba_bytes = max(gdn_bytes, ple_bytes)

    block_size = packed_qsa_block_size(
        vllm_config,
        attn_page_1_tok,
        mamba_bytes,
        alignment=64,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == expected_block_size
    assert block_size % 64 == 0
    assert block_size % 4 == 0

    main_b = 576 if get_kv_quant_mode(cache_dtype).is_nvfp4 else attn_page_1_tok
    idx_b = 32 if indexer_kv_dtype == "fp8" else 64
    num_row_qsa = 11 if spec_method == "mtp" else 10
    row_bytes = block_size * num_row_qsa * (main_b + idx_b)
    assert row_bytes >= 3 * gdn_bytes
    assert row_bytes >= ple_bytes
    assert (3 * gdn_bytes) / row_bytes >= min_fill


@pytest.mark.parametrize(
    ("tp_size", "expected_block_size"),
    [
        (1, 1088),
        (2, 1024),
        (4, 512),
        (8, 256),
        # At TP=16, PLE (147,456 B) exceeds GDN (134,144 B); using gdn_state_bytes
        # keeps target = max(3*134144, 147456) = 402,432 B -> 128 tok instead of
        # multiplying PLE by 3.
        (16, 128),
    ],
)
def test_packed_qsa_block_size_tp_scaling(
    tp_size: int, expected_block_size: int
) -> None:
    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4", indexer_kv_dtype="fp8", tp_size=tp_size
    )
    gdn_bytes = _gdn_state_bytes(tp_size=tp_size)
    ple_bytes = _ple_state_bytes()
    mamba_bytes = max(gdn_bytes, ple_bytes)
    local_kv_heads = max(1, 2 // tp_size)

    block_size = packed_qsa_block_size(
        vllm_config,
        local_kv_heads * 288,
        mamba_bytes,
        alignment=64,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == expected_block_size
    assert block_size % 64 == 0

    row_bytes = block_size * 10 * (local_kv_heads * 288 + 32)
    assert row_bytes >= 3 * gdn_bytes
    assert row_bytes >= ple_bytes


def test_packed_qsa_block_size_no_prefix_caching_alignment_16() -> None:
    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        enable_prefix_caching=False,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    block_size = packed_qsa_block_size(
        vllm_config, 576, gdn_bytes, alignment=16, gdn_state_bytes=gdn_bytes
    )
    assert block_size == 1072
    assert block_size % 16 == 0
    assert block_size % 4 == 0


def test_packed_qsa_block_size_supports_indexed_attention_spelling() -> None:
    layer_types = [
        "indexed_attention" if (i + 1) % 4 == 0 else "linear_attention"
        for i in range(40)
    ]
    vllm_config = _make_vllm_config(
        text_config=_qwen4_35b_text_config(layer_types=layer_types)
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    assert (
        packed_qsa_block_size(
            vllm_config, 576, gdn_bytes, alignment=64, gdn_state_bytes=gdn_bytes
        )
        == 1088
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text_config": _qwen4_35b_text_config(indexer_n_heads=None)},
        {
            "text_config": _qwen4_35b_text_config(
                layer_types=["linear_attention", "full_attention"]
            )
        },
        {
            "text_config": _qwen4_35b_text_config(
                layer_types=["qwen_sparse_attention"] * 10
            )
        },
        {"hisparse_config": HiSparseConfig()},
        {"kv_cache_dtype_skip_layers": ["3"]},
        {"kv_cache_layout": "NHD"},
    ],
    ids=[
        "no_indexer",
        "no_qsa_layers",
        "no_gdn_layers",
        "hisparse_enabled",
        "skip_layers_enabled",
        "non_block_outermost_layout",
    ],
)
def test_packed_qsa_block_size_returns_none_when_unpacked(kwargs: dict) -> None:
    vllm_config = _make_vllm_config(**kwargs)
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    assert (
        packed_qsa_block_size(
            vllm_config, 576, gdn_bytes, alignment=64, gdn_state_bytes=gdn_bytes
        )
        is None
    )


def test_packed_qsa_block_size_explicit_blnhc_layout_allowed() -> None:
    vllm_config = _make_vllm_config(kv_cache_layout="BLNHC")
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    assert (
        packed_qsa_block_size(
            vllm_config, 576, gdn_bytes, alignment=64, gdn_state_bytes=gdn_bytes
        )
        == 1088
    )


@pytest.mark.parametrize("backend", ["nvidia", "amd", "xpu"])
def test_qwen4_exp_models_expose_get_packed_hybrid_block_size(backend: str) -> None:
    mod = import_module(f"vllm.models.qwen4_exp.{backend}.model")
    vllm_config = _make_vllm_config(cache_dtype="nvfp4", indexer_kv_dtype="fp8")
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    causal_bs = mod.Qwen4ExpForCausalLM.get_packed_hybrid_block_size(
        vllm_config, 1024, gdn_bytes, 64
    )
    vl_bs = mod.Qwen4ExpForConditionalGeneration.get_packed_hybrid_block_size(
        vllm_config, 1024, gdn_bytes, 64
    )
    assert causal_bs == 1088
    assert vl_bs == 1088


@pytest.mark.parametrize(
    ("spec_method", "num_spec", "ring_align", "expected_bs", "expected_qsa_layers"),
    [
        (None, 0, 4, 1088, 10),
        ("mtp", 3, 8, 1024, 11),
    ],
    ids=["spec_none", "spec_mtp3"],
)
def test_align_hybrid_and_packed_kv_cache_groups_end_to_end(
    monkeypatch,
    spec_method: str | None,
    num_spec: int,
    ring_align: int,
    expected_bs: int,
    expected_qsa_layers: int,
) -> None:
    """Platform._align_hybrid_block_size + _get_packed_kv_cache_groups produce
    13 packed groups (1 QSA + 10x3 GDN + 1 PLE + 1 RawKey) with 0% Mamba page
    padding and >= 96% GDN block fill."""
    import vllm.config.vllm as vllm_config_mod
    import vllm.model_executor.layers.mamba.abstract as mamba_abstract
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
    )

    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        spec_method=spec_method,
        num_spec=num_spec,
        kv_cache_layout="BLNHC",
    )
    vllm_config.scheduler_config = SimpleNamespace(
        disable_hybrid_kv_cache_manager=False
    )

    indexer_backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [MultipleOf(ring_align)]
    )
    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        lambda *a, **k: (Qwen4ExpForConditionalGeneration, None),
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: nullcontext()
    )
    monkeypatch.setattr(
        mamba_abstract, "get_mamba_prefill_checkpoint_alignment", lambda _: 64
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [Qwen4ExpQSABackend, indexer_backend]),
    )

    Platform._align_hybrid_block_size(vllm_config, Qwen4ExpQSABackend)

    assert vllm_config.cache_config.block_size == expected_bs
    assert vllm_config.cache_config.mamba_block_size == expected_bs
    assert vllm_config.cache_config.mamba_page_size_padded is None

    # Build realistic layer_configs matching Qwen4-35B-A3B BLNHC layout.
    layer_configs = {}
    qsa_spec = AttentionSpec(
        block_size=expected_bs,
        num_kv_heads=2,
        head_size=256,
        head_size_v=256,
        dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode("nvfp4"),
        cache_role=SparseCacheRole.SPARSE,
        state_content_bytes=288,
    )
    comp_spec = MLAAttentionSpec(
        block_size=expected_bs,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    raw_spec = AttentionSpec(
        block_size=ring_align,
        num_kv_heads=1,
        head_size=140,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    for i in range(expected_qsa_layers):
        layer_configs[f"qsa.{i}"] = FullAttentionManager.layer_config(qsa_spec)
        layer_configs[f"qsa.{i}.comp"] = FullAttentionManager.layer_config(comp_spec)
        layer_configs[f"qsa.{i}.raw"] = CircularBufferManager.layer_config(raw_spec)

    gdn_spec = MambaSpec(
        shapes=Qwen4ExpForConditionalGeneration.get_mamba_state_shape_from_config(
            vllm_config
        ),
        dtypes=Qwen4ExpForConditionalGeneration.get_mamba_state_dtype_from_config(
            vllm_config
        ),
        block_size=expected_bs,
    )
    for i in range(30):
        layer_configs[f"gdn.{i}"] = MambaManager.layer_config(
            gdn_spec, enable_prefix_caching=True
        )

    ple_shapes = MambaStateShapeCalculator.short_conv_state_shape(
        tp_world_size=1,
        intermediate_size=2048 * 4,
        conv_kernel=(4 - 1) * 3 + 1,
        num_spec=num_spec,
    )
    ple_dtypes = MambaStateDtypeCalculator.short_conv_state_dtype(
        torch.bfloat16, "auto"
    )
    ple_spec = MambaSpec(
        shapes=ple_shapes,
        dtypes=ple_dtypes,
        block_size=expected_bs,
        tp_replicated=True,
    )
    layer_configs["ple.0"] = MambaManager.layer_config(
        ple_spec, enable_prefix_caching=True
    )

    groups = get_kv_cache_groups(vllm_config, layer_configs)
    # 1 QSA group + 10 GDN groups (3 layers each) + 1 PLE + 1 RawKey = 13 groups.
    assert len(groups) == 13
    gdn_groups = [
        g for g in groups if any(name.startswith("gdn.") for name in g.layer_names)
    ]
    assert len(gdn_groups) == 10
    assert all(len(g.layer_names) == 3 for g in gdn_groups)

    qsa_group = next(
        g for g in groups if any(name.startswith("qsa.0") for name in g.layer_names)
    )
    assert len(qsa_group.layer_names) == 2 * expected_qsa_layers
    qsa_row_bytes = sum(s.page_size_bytes for s in qsa_group.kv_cache_specs.values())
    gdn_row_bytes = sum(
        s.page_size_bytes for s in gdn_groups[0].kv_cache_specs.values()
    )
    assert gdn_row_bytes <= qsa_row_bytes
    assert gdn_row_bytes / qsa_row_bytes >= 0.96


@pytest.mark.parametrize(
    ("pp_size", "spec_method", "num_spec", "expected_block_size"),
    [
        # PP=1 remains unchanged.
        (1, None, 0, 1088),
        (1, "mtp", 3, 1024),
        # PP=2: 5 QSA/stage (6 on last with MTP), 15 GDN/stage.
        (2, None, 0, 1472),
        (2, "mtp", 3, 1216),
        # PP=4: [2, 3, 2, 3] QSA ([2, 3, 2, 4] with MTP), [8, 7, 8, 7] GDN.
        (4, None, 0, 1216),
        (4, "mtp", 3, 960),
        # PP=8: [1, 1, 1, 2, 1, 1, 1, 2] QSA (3 on last with MTP).
        (8, None, 0, 1792),
        (8, "mtp", 3, 1216),
    ],
)
def test_packed_qsa_block_size_pp_scaling(
    pp_size: int,
    spec_method: str | None,
    num_spec: int,
    expected_block_size: int,
) -> None:
    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        pp_size=pp_size,
        spec_method=spec_method,
        num_spec=num_spec,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1, num_spec=num_spec)
    ple_bytes = _ple_state_bytes(num_spec=num_spec)
    mamba_bytes = max(gdn_bytes, ple_bytes)

    block_size = packed_qsa_block_size(
        vllm_config,
        576,
        mamba_bytes,
        alignment=64,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == expected_block_size
    assert block_size % 64 == 0
    assert block_size % 4 == 0
    # Deterministic across all PP ranks (no process-group rank dependence).
    assert (
        packed_qsa_block_size(
            vllm_config,
            576,
            mamba_bytes,
            alignment=64,
            gdn_state_bytes=gdn_bytes,
        )
        == expected_block_size
    )


def test_packed_qsa_block_size_pp_custom_partition(monkeypatch) -> None:
    import vllm.envs as envs

    monkeypatch.setattr(envs, "VLLM_PP_LAYER_PARTITION", "4,16,16,4")
    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        pp_size=4,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    ple_bytes = _ple_state_bytes()
    # Stages have [1, 4, 4, 1] QSA and [3, 12, 12, 3] GDN; max_stage_qsa=4 -> 896.
    block_size = packed_qsa_block_size(
        vllm_config,
        576,
        max(gdn_bytes, ple_bytes),
        alignment=64,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == 896
    assert block_size % 64 == 0


def test_packed_qsa_block_size_pp_fixed_point_step_rounding() -> None:
    """When step rounding pushes global states_per_block up so a stage receives
    more projected GDN states than initially targeted, the fixed-point loop
    raises block_size so the bottleneck stage stays QSA-bound."""
    vllm_config = _make_vllm_config(
        cache_dtype="bfloat16",
        indexer_kv_dtype="bf16",
        tp_size=4,
        pp_size=2,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=4)
    ple_bytes = _ple_state_bytes()
    # At bs=256 (initial k=2), global 10 QSA holds 5 GDN states -> 6 groups ->
    # each stage gets cdiv(15, 6)=3 GDN states (1.61 MB > 5 QSA = 1.39 MB).
    # Iterating to k=3 gives bs=320 (5 QSA = 1.74 MB >= 3 GDN, 5 groups).
    block_size = packed_qsa_block_size(
        vllm_config,
        1024,
        max(gdn_bytes, ple_bytes),
        alignment=64,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == 320
    assert 5 * (1024 + 64) * block_size >= 3 * gdn_bytes


@pytest.mark.parametrize(
    ("pp_size", "spec_method", "num_spec", "ring_align", "expected_bs"),
    [
        (2, None, 0, 4, 1472),
        (2, "mtp", 3, 8, 1216),
        (4, None, 0, 4, 1216),
        (4, "mtp", 3, 8, 960),
        (8, None, 0, 4, 1792),
        (8, "mtp", 3, 8, 1216),
    ],
)
def test_packed_qsa_block_size_pp_end_to_end_stage_projection(
    monkeypatch,
    pp_size: int,
    spec_method: str | None,
    num_spec: int,
    ring_align: int,
    expected_bs: int,
) -> None:
    """Under PP > 1, Platform._align_hybrid_block_size + get_global_kv_cache_groups
    + get_kv_cache_configs keep the bottleneck stage 100% QSA-bound (zero wasted
    QSA block headroom on the limiting stage) with 0% Mamba page padding."""
    import vllm.config.vllm as vllm_config_mod
    import vllm.model_executor.layers.mamba.abstract as mamba_abstract
    from vllm.distributed.utils import get_pp_indices
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_planning import (
        get_global_kv_cache_groups,
        get_kv_cache_configs,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        CircularBufferManager,
        FullAttentionManager,
        MambaManager,
    )

    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        pp_size=pp_size,
        spec_method=spec_method,
        num_spec=num_spec,
        kv_cache_layout="BLNHC",
    )
    indexer_backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [MultipleOf(ring_align)]
    )
    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        lambda *a, **k: (Qwen4ExpForConditionalGeneration, None),
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: nullcontext()
    )
    monkeypatch.setattr(
        mamba_abstract, "get_mamba_prefill_checkpoint_alignment", lambda _: 64
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [Qwen4ExpQSABackend, indexer_backend]),
    )

    Platform._align_hybrid_block_size(vllm_config, Qwen4ExpQSABackend)
    assert vllm_config.cache_config.block_size == expected_bs
    assert vllm_config.cache_config.mamba_block_size == expected_bs
    assert vllm_config.cache_config.mamba_page_size_padded is None

    qsa_spec = AttentionSpec(
        block_size=expected_bs,
        num_kv_heads=2,
        head_size=256,
        head_size_v=256,
        dtype=torch.uint8,
        kv_quant_mode=get_kv_quant_mode("nvfp4"),
        cache_role=SparseCacheRole.SPARSE,
        state_content_bytes=288,
    )
    comp_spec = MLAAttentionSpec(
        block_size=expected_bs,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        tokens_per_state=4,
        cache_role=SparseCacheRole.INDEXER,
    )
    raw_spec = AttentionSpec(
        block_size=ring_align,
        num_kv_heads=1,
        head_size=140,
        head_size_v=0,
        dtype=torch.bfloat16,
    )
    gdn_spec = MambaSpec(
        shapes=Qwen4ExpForConditionalGeneration.get_mamba_state_shape_from_config(
            vllm_config
        ),
        dtypes=Qwen4ExpForConditionalGeneration.get_mamba_state_dtype_from_config(
            vllm_config
        ),
        block_size=expected_bs,
    )
    ple_spec = MambaSpec(
        shapes=MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=2048 * 4,
            conv_kernel=(4 - 1) * 3 + 1,
            num_spec=num_spec,
        ),
        dtypes=MambaStateDtypeCalculator.short_conv_state_dtype(torch.bfloat16, "auto"),
        block_size=expected_bs,
        tp_replicated=True,
    )

    per_stage_layer_configs: list[dict] = []
    for pp_rank in range(pp_size):
        start, end = get_pp_indices(len(_QWEN4_35B_LAYER_TYPES), pp_rank, pp_size)
        stage_cfg = {}
        for idx in range(start, end):
            if _QWEN4_35B_LAYER_TYPES[idx] == "qwen_sparse_attention":
                stage_cfg[f"qsa.{idx}"] = FullAttentionManager.layer_config(qsa_spec)
                stage_cfg[f"qsa.{idx}.comp"] = FullAttentionManager.layer_config(
                    comp_spec
                )
                stage_cfg[f"qsa.{idx}.raw"] = CircularBufferManager.layer_config(
                    raw_spec
                )
            else:
                stage_cfg[f"gdn.{idx}"] = MambaManager.layer_config(
                    gdn_spec, enable_prefix_caching=True
                )
        if pp_rank == 0:
            stage_cfg["ple.0"] = MambaManager.layer_config(
                ple_spec, enable_prefix_caching=True
            )
        if spec_method == "mtp" and pp_rank == pp_size - 1:
            stage_cfg["qsa.mtp.0"] = FullAttentionManager.layer_config(qsa_spec)
            stage_cfg["qsa.mtp.0.comp"] = FullAttentionManager.layer_config(comp_spec)
            stage_cfg["qsa.mtp.0.raw"] = CircularBufferManager.layer_config(raw_spec)
        per_stage_layer_configs.append(stage_cfg)

    global_groups = get_global_kv_cache_groups(vllm_config, per_stage_layer_configs)
    avail_mem = [40 * 1024**3] * pp_size
    kv_cache_configs = get_kv_cache_configs(
        vllm_config, per_stage_layer_configs, avail_mem, global_groups
    )

    assert len({cfg.num_blocks for cfg in kv_cache_configs}) == 1
    assert kv_cache_configs[0].num_blocks > 0

    stage_qsa_bytes = []
    stage_max_group_bytes = []
    for cfg in kv_cache_configs:
        qsa_group = next(
            g
            for g in cfg.kv_cache_groups
            if any(
                name.startswith("qsa.") and not name.endswith(".raw")
                for name in g.layer_names
            )
        )
        qsa_bytes = qsa_group.page_size_bytes
        max_group_bytes = max(g.page_size_bytes for g in cfg.kv_cache_groups)
        stage_qsa_bytes.append(qsa_bytes)
        stage_max_group_bytes.append(max_group_bytes)

    bottleneck_stage = max(range(pp_size), key=lambda r: stage_max_group_bytes[r])
    assert stage_qsa_bytes[bottleneck_stage] == stage_max_group_bytes[bottleneck_stage]


@pytest.mark.parametrize(
    ("user_block_size", "alignment", "enable_prefix_caching", "expected_block_size"),
    [
        (None, 64, True, 1088),
        (16, 64, True, 1088),
        (64, 64, True, 1088),
        (1088, 64, True, 1088),
        (2000, 64, True, 2048),
        (2048, 64, True, 2048),
        (3776, 64, True, 3776),
        (2000, 16, False, 2000),
        (2001, 16, False, 2016),
    ],
)
def test_packed_qsa_block_size_user_block_size_alignment(
    user_block_size: int | None,
    alignment: int,
    enable_prefix_caching: bool,
    expected_block_size: int,
) -> None:
    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        block_size=user_block_size,
        enable_prefix_caching=enable_prefix_caching,
    )
    gdn_bytes = _gdn_state_bytes(tp_size=1)
    block_size = packed_qsa_block_size(
        vllm_config,
        576,
        gdn_bytes,
        alignment=alignment,
        gdn_state_bytes=gdn_bytes,
    )
    assert block_size == expected_block_size
    assert block_size % alignment == 0
    assert block_size % 4 == 0


@pytest.mark.parametrize(
    ("user_block_size", "expected_block_size"),
    [
        (2000, 2048),
        (2048, 2048),
    ],
)
def test_align_hybrid_block_size_aligns_large_user_block_size(
    monkeypatch,
    user_block_size: int,
    expected_block_size: int,
) -> None:
    """When the user passes a large unaligned --block-size (e.g. 2000),
    Platform._align_hybrid_block_size rounds it up to the 64-token checkpoint
    alignment (2048) instead of keeping the unaligned user value."""
    import vllm.config.vllm as vllm_config_mod
    import vllm.model_executor.layers.mamba.abstract as mamba_abstract
    from vllm.model_executor.models import ModelRegistry
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSABackend
    from vllm.platforms.interface import Platform
    from vllm.v1.attention.backend import MultipleOf

    vllm_config = _make_vllm_config(
        cache_dtype="nvfp4",
        indexer_kv_dtype="fp8",
        block_size=user_block_size,
        kv_cache_layout="BLNHC",
    )
    indexer_backend = SimpleNamespace(
        get_supported_kernel_block_sizes=lambda: [MultipleOf(4)]
    )
    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        lambda *a, **k: (Qwen4ExpForConditionalGeneration, None),
    )
    monkeypatch.setattr(
        vllm_config_mod, "set_current_vllm_config", lambda _: nullcontext()
    )
    monkeypatch.setattr(
        mamba_abstract, "get_mamba_prefill_checkpoint_alignment", lambda _: 64
    )
    monkeypatch.setattr(
        Platform,
        "_find_non_ssm_backends",
        classmethod(lambda cls, _: [Qwen4ExpQSABackend, indexer_backend]),
    )

    Platform._align_hybrid_block_size(vllm_config, Qwen4ExpQSABackend)
    assert vllm_config.cache_config.block_size == expected_block_size
    assert vllm_config.cache_config.mamba_block_size == expected_block_size
    assert vllm_config.cache_config.block_size % 64 == 0
    assert vllm_config.cache_config.mamba_page_size_padded is None
