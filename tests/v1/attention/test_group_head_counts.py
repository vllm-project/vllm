# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata geometry must come from the builder's own group."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.cpu_attn import (
    CPUAttentionBackendImpl,
    CPUAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

requires_cpu = pytest.mark.skipif(
    not current_platform.is_cpu(), reason="CPU attention backend"
)

# Laguna's shape: 48 query heads model-wide, 64 on its sliding layers, both
# against 8 KV heads.
MODEL_WIDE_NUM_HEADS = 48
NUM_KV_HEADS = 8


def _layers(layer_num_heads: list[int]):
    """Stand-in attention layers, one per head count, as one attention group."""
    return {
        f"layer_{i}": SimpleNamespace(
            attn_type=AttentionType.DECODER,
            impl=MagicMock(
                spec=CPUAttentionBackendImpl,
                num_heads=num_heads,
                sliding_window=None,
            ),
        )
        for i, num_heads in enumerate(layer_num_heads)
    }


def _build(
    layer_num_heads: list[int],
    block_size: int = 16,
    num_kv_heads: int = NUM_KV_HEADS,
    head_size: int = 64,
    cache_dtype: str = "auto",
) -> CPUAttentionMetadataBuilder:
    layers = _layers(layer_num_heads)
    vllm_config = MagicMock()
    vllm_config.model_config.dtype = torch.bfloat16
    vllm_config.model_config.get_num_attention_heads.return_value = MODEL_WIDE_NUM_HEADS
    vllm_config.cache_config.cache_dtype = cache_dtype
    kv_cache_spec = SimpleNamespace(
        num_kv_heads=num_kv_heads,
        head_size=head_size,
        head_size_v=head_size,
        block_size=block_size,
    )

    with (
        patch(
            "vllm.v1.attention.backends.utils.get_layers_from_vllm_config",
            return_value=layers,
        ),
        patch(
            "vllm.v1.attention.backends.cpu_attn.get_layers_from_vllm_config",
            return_value=layers,
        ),
    ):
        return CPUAttentionMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=list(layers),
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )


@requires_cpu
@pytest.mark.parametrize("group_num_heads", [MODEL_WIDE_NUM_HEADS, 64, 16])
def test_num_heads_comes_from_the_group(group_num_heads):
    """The group's own count wins, even when it is not the model-wide one."""
    builder = _build([group_num_heads, group_num_heads])
    assert builder.num_heads == group_num_heads


@requires_cpu
def test_mixed_head_counts_in_one_group_are_rejected():
    """Grouping guarantees uniformity; a mixed group means that broke."""
    with pytest.raises(AssertionError, match="share num_heads"):
        _build([MODEL_WIDE_NUM_HEADS, 64])


def _request_group(
    query_len: int,
    seq_len: int,
    num_query_heads: int = 32,
    num_kv_heads: int = NUM_KV_HEADS,
    head_size: int = 64,
    block_size: int = 32,
    is_cross_attention: bool = False,
    enable_kv_split: bool = True,
    isa_hint: str | None = None,
    cache_dtype: str = "auto",
) -> int:
    """Return the CPU scheduler's query-head group for one request."""
    with patch("torch.cpu._is_amx_tile_supported", return_value=True):
        builder = _build(
            [num_query_heads],
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            cache_dtype=cache_dtype,
        )
    if isa_hint is not None:
        builder.isa = isa_hint
    builder.is_cross_attention = is_cross_attention
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=query_len,
        max_query_len=query_len,
        max_seq_len=seq_len,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32),
        block_table_tensor=torch.zeros(
            (1, (seq_len + block_size - 1) // block_size), dtype=torch.int32
        ),
        slot_mapping=torch.arange(query_len, dtype=torch.int64),
        causal=True,
    )
    with patch(
        "vllm.v1.attention.backends.cpu_attn.envs.VLLM_CPU_ATTN_SPLIT_KV",
        enable_kv_split,
    ):
        metadata = builder.build(0, common).scheduler_metadata

    # Workitem count is at byte 68; 48-byte items start at byte 192.
    assert metadata is not None
    words = metadata.view(torch.int32)
    workitem_count = words[68 // 4].item()
    workitems = words[192 // 4 : 192 // 4 + workitem_count * 12].reshape(-1, 12)
    groups = set(workitems[workitems[:, 0] == 0, 3].tolist())
    assert len(groups) == 1
    return groups.pop()


@requires_cpu
@pytest.mark.parametrize(
    ("query_len", "seq_len", "scheduler_options", "expected_group"),
    [
        pytest.param(4, 8192, {}, 4, id="q4-self"),
        pytest.param(4, 8192, {"is_cross_attention": True}, 4, id="q4-cross"),
        pytest.param(1, 128, {}, 4, id="q1-decode"),
        pytest.param(40, 8192, {}, 4, id="large-query-gqa"),
        pytest.param(
            10,
            8192,
            {"num_query_heads": 24, "enable_kv_split": False},
            3,
            id="nondivisible-short-no-split",
        ),
        pytest.param(11, 8192, {"num_query_heads": 24}, 1, id="nondivisible-long"),
        pytest.param(4, 128, {"num_query_heads": 512}, 1, id="group-larger-than-tile"),
        pytest.param(
            4,
            8192,
            {
                "block_size": 64,
                "isa_hint": "amx_fp8",
                "cache_dtype": "fp8_e4m3",
                "enable_kv_split": False,
            },
            4,
            id="amx-fp8",
        ),
    ],
)
def test_cpu_builder_selects_native_group_for_single_request(
    query_len, seq_len, scheduler_options, expected_group
):
    try:
        group = _request_group(query_len, seq_len, **scheduler_options)
    except RuntimeError as exc:
        if scheduler_options.get("isa_hint") != "amx_fp8" or (
            "Unsupported CPU attention configuration: head_dim=64 isa=7 kv_cache_idx=1"
        ) not in str(exc):
            raise
        pytest.skip("AMX_FP8 metadata specialization is not compiled in this binary")
    assert group == expected_group


def test_flash_attention_geometry_comes_from_the_group():
    """FA3 must use group geometry for layers without an `impl` wrapper."""
    layers = {f"layer_{i}": SimpleNamespace(num_heads=16) for i in range(2)}
    vllm_config = MagicMock()
    vllm_config.model_config.get_num_attention_heads.return_value = MODEL_WIDE_NUM_HEADS
    vllm_config.model_config.get_num_kv_heads.return_value = NUM_KV_HEADS
    vllm_config.model_config.get_head_size.return_value = 128
    vllm_config.model_config.rswa_window = None
    vllm_config.model_config.is_mm_prefix_lm = False
    vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
    vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs.return_value = (
        False
    )
    vllm_config.compilation_config.max_cudagraph_capture_size = None
    kv_cache_spec = SimpleNamespace(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
        kv_quant_mode=KVQuantMode.NONE,
        dcp_sharded=True,
    )

    with (
        patch(
            "vllm.v1.attention.backends.utils.get_layers_from_vllm_config",
            return_value=layers,
        ),
        patch(
            "vllm.distributed.parallel_state.get_dcp_group",
            side_effect=AssertionError,
        ),
        patch(
            "vllm.v1.attention.backends.flash_attn.get_flash_attn_version",
            return_value=3,
        ),
    ):
        builder = FlashAttentionMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=list(layers),
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )

    assert builder.aot_schedule
    assert builder.num_heads_q == 16
    assert builder.num_heads_kv == 2
    assert builder.headdim == 64


@pytest.mark.parametrize(
    "layer_heads,spec_kv_heads,has_config,expected",
    [
        pytest.param(40, 40, True, 64, id="mha-draft"),
        pytest.param(24, 4, True, 512, id="gqa"),
        pytest.param(None, 4, True, 512, id="no-layer"),
        pytest.param(24, 4, False, 64, id="no-config"),
    ],
)
def test_flashinfer_kernel_pages_use_layer_heads(
    monkeypatch, layer_heads, spec_kv_heads, has_config, expected
):
    """Kernel pages follow the layer's own head counts. The target model's 24
    query and 4 KV heads allow large pages, which an MHA draft layer cannot use.
    Without a matching layer, the model-wide counts apply as before."""
    pytest.importorskip("flashinfer")
    import vllm.v1.attention.backends.flashinfer as backend
    from vllm.v1.worker.utils import select_common_block_size

    config = SimpleNamespace(
        parallel_config=object(),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 24,
            get_num_kv_heads=lambda _: 4,
            is_mm_prefix_lm=False,
        ),
    )
    monkeypatch.setattr(
        backend,
        "get_current_vllm_config_or_none",
        lambda: config if has_config else None,
    )
    monkeypatch.setattr(
        backend.current_platform, "is_device_capability_family", lambda _: True
    )
    monkeypatch.setattr(backend, "can_use_trtllm_attention", lambda *a, **kw: True)
    layers = {}
    if layer_heads is not None:
        layers["draft"] = SimpleNamespace(num_heads=layer_heads)
    spec = AttentionSpec(
        block_size=512,
        num_kv_heads=spec_kv_heads,
        head_size=128,
        dtype=torch.bfloat16,
    )
    with patch(
        "vllm.v1.attention.backends.utils.get_layers_from_vllm_config",
        return_value=layers,
    ):
        selected = select_common_block_size(
            512, [backend.FlashInferBackend], [spec], [["draft"]]
        )
    assert selected == expected


def test_connector_groups_layers_by_query_heads():
    """P/D connectors choose the kernel block from the same groups as the model
    runner, so a draft layer that shares the target's spec keeps its own heads."""
    from vllm.distributed.kv_transfer.kv_connector.utils import (
        get_current_attn_backends_and_specs,
    )

    spec = AttentionSpec(
        block_size=512, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    backend = object()
    layers = {
        name: SimpleNamespace(num_heads=heads, get_attn_backend=lambda: backend)
        for name, heads in [("target.0", 24), ("draft", 4), ("target.1", 24)]
    }
    kv_cache_config = SimpleNamespace(
        transfer_groups=[
            SimpleNamespace(
                kv_cache_specs=dict.fromkeys(layers, spec), layer_names=list(layers)
            )
        ]
    )
    layout = SimpleNamespace(is_block_outermost=False)
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(get_resolved_kv_cache_layout=lambda: layout)
    )
    with patch(
        "vllm.distributed.kv_transfer.kv_connector.utils.get_layers_from_vllm_config",
        return_value=layers,
    ):
        backends, specs, layer_names = get_current_attn_backends_and_specs(
            vllm_config, kv_cache_config, []
        )
    assert backends == [backend, backend]
    assert specs == [spec, spec]
    assert layer_names == [["target.0", "target.1"], ["draft"]]


def _triton_builder(
    spec_num_kv_heads,
    spec_head_size,
    spec_head_size_v,
    max_num_seqs=256,
    capture_sizes=None,
):
    """Triton builder whose group geometry disagrees with the model-wide values."""
    from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder

    layers = {f"layer_{i}": SimpleNamespace(num_heads=16) for i in range(2)}
    vllm_config = MagicMock()
    vllm_config.model_config.get_num_attention_heads.return_value = MODEL_WIDE_NUM_HEADS
    vllm_config.model_config.get_num_kv_heads.return_value = NUM_KV_HEADS
    vllm_config.model_config.get_head_size.return_value = 128
    vllm_config.model_config.rswa_window = None
    vllm_config.speculative_config = None
    vllm_config.scheduler_config.max_num_seqs = max_num_seqs
    if capture_sizes is None:
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    else:
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_AND_PIECEWISE
        vllm_config.compilation_config.cudagraph_capture_sizes = capture_sizes
    kv_cache_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=spec_num_kv_heads,
        head_size=spec_head_size,
        head_size_v=spec_head_size_v,
        dtype=torch.bfloat16,
    )

    with patch(
        "vllm.v1.attention.backends.utils.get_layers_from_vllm_config",
        return_value=layers,
    ):
        return TritonAttentionMetadataBuilder(
            kv_cache_spec=kv_cache_spec,
            layer_names=list(layers),
            vllm_config=vllm_config,
            device=torch.device("cpu"),
        )


def test_triton_geometry_comes_from_the_group():
    """The 2D/3D threshold must follow the group's KV head count, not the model's."""
    from vllm.v1.attention.backends.triton_attn import MIN_LAUNCH_GRID_SIZE_2D

    builder = _triton_builder(
        spec_num_kv_heads=2, spec_head_size=512, spec_head_size_v=512
    )

    assert builder.num_heads_kv == 2
    assert builder.headdim == 512
    assert builder.seq_threshold_3D == MIN_LAUNCH_GRID_SIZE_2D // 2


def test_triton_threshold_snaps_before_the_max_num_seqs_cap():
    """An off-grid max_num_seqs caps the scratch rows, not the snapped threshold."""
    from vllm.v1.attention.backends.triton_attn import (
        MIN_LAUNCH_GRID_SIZE_2D,
        NUM_PAR_SOFTMAX_SEGMENTS,
    )

    builder = _triton_builder(
        spec_num_kv_heads=2,
        spec_head_size=512,
        spec_head_size_v=512,
        max_num_seqs=50,
        capture_sizes=[1, 2, 4, *range(8, 104, 8)],
    )

    assert builder.seq_threshold_3D == MIN_LAUNCH_GRID_SIZE_2D // 2
    # With 64 segments, build() reuses the scratch at 16 with 4x the rows.
    rows_at_16 = builder.softmax_segm_max.shape[0] * (
        builder.num_par_softmax_segments // NUM_PAR_SOFTMAX_SEGMENTS
    )
    assert rows_at_16 >= 50


def test_triton_softmax_scratch_matches_the_kernel_stride():
    """The scratch must match the kernel's stride, next_power_of_2(head_size)."""
    from vllm.utils.math_utils import next_power_of_2

    for head_size, head_size_v in ((192, 128), (128, 192), (256, 256)):
        builder = _triton_builder(
            spec_num_kv_heads=2,
            spec_head_size=head_size,
            spec_head_size_v=head_size_v,
        )
        assert builder.headdim == head_size
        assert builder.softmax_segm_output.shape[-1] == next_power_of_2(head_size)


@pytest.mark.parametrize("spec_kv_heads", [4, 40])
def test_flashinfer_cudagraph_support_ignores_model_heads(monkeypatch, spec_kv_heads):
    """A draft layer's KV heads need not divide the target's 24 query heads. Its
    group keeps full CUDA graphs, as the target's own group does."""
    pytest.importorskip("flashinfer")
    import vllm.v1.attention.backends.flashinfer as backend

    monkeypatch.setattr(backend, "_use_fa2_native_decode", lambda: False)
    monkeypatch.setattr(backend, "force_use_trtllm_attention", lambda: None)
    monkeypatch.setattr(backend, "supports_trtllm_attention", lambda **_: True)
    monkeypatch.setattr(
        backend,
        "can_use_trtllm_attention",
        lambda num_qo_heads, num_kv_heads, **_: num_qo_heads % num_kv_heads == 0,
    )
    monkeypatch.setattr(
        backend.current_platform, "is_device_capability", lambda _: False
    )
    monkeypatch.setattr(
        backend.current_platform, "is_device_capability_family", lambda f: f == 100
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(use_non_causal=False),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 24, get_num_kv_heads=lambda _: 4
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=spec_kv_heads, head_size=128, dtype=torch.bfloat16
    )
    support = backend.FlashInferMetadataBuilder.get_cudagraph_support(config, spec)
    assert support == backend.AttentionCGSupport.UNIFORM_BATCH


@pytest.mark.parametrize(
    ("q_tp", "tp", "expected_output_heads"),
    [
        pytest.param(1, 1, 32, id="no-q-replication-ignores-smaller-num-output-heads"),
        pytest.param(1, 2, 16, id="q-replication-honors-num-output-heads"),
    ],
)
def test_attention_num_output_heads_gated_on_replicates_q(
    monkeypatch, q_tp: int, tp: int, expected_output_heads: int
):
    """num_output_heads only shrinks the output tensor when Q is replicated."""
    from vllm.config import ParallelGroup
    from vllm.model_executor.layers.attention import attention as attn_module

    backend = MagicMock()
    backend.get_name.return_value = "FLASH_ATTN"
    backend.supports_alibi_sqrt.return_value = False
    backend.get_impl_cls.return_value = lambda *a, **kw: SimpleNamespace(
        supports_quant_query_input=False
    )

    parallel_config = SimpleNamespace(
        tensor_parallel_size=tp,
        for_group=lambda g: SimpleNamespace(
            tensor_parallel_size=q_tp if g == ParallelGroup.Q_PROJ else tp
        ),
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16, is_hybrid=False),
        parallel_config=parallel_config,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(attn_module, "get_current_vllm_config", lambda: vllm_config)

    layer = attn_module.Attention(
        num_heads=32,
        head_size=128,
        scale=1.0,
        num_kv_heads=8,
        num_output_heads=16,
        prefix="model.layers.0.self_attn.attn",
        attn_backend=backend,
    )
    assert layer.num_output_heads == expected_output_heads
