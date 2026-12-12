# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint name mapping and weight loading for the ROCm Muse Spark model."""

import importlib
import sys
from types import SimpleNamespace

import pytest
import torch

import vllm.models.muse_spark.amd.model as amd_model
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.models.muse_spark.amd.model import (
    MuseSparkForCausalLM,
    MuseSparkModel,
)
from vllm.models.muse_spark.amd.multimodal import MuseSparkForConditionalGeneration
from vllm.models.muse_spark.amd.muse_moe_runner import (
    MuseSparkRoutedExperts,
)
from vllm.models.muse_spark.common.moe import MuseSparkConsolidatedRoutedExperts
from vllm.platforms import current_platform


def test_rocm_mapper_retains_quark_dense_and_individual_expert_scales() -> None:
    """Quark scales survive the HF name mapping; q stacks into qkv_proj."""
    layer = "model.language_model.layers.0"
    expert_scale = f"{layer}.mlp.experts.7.gate_proj.weight_scale"
    dense_scale = f"{layer}.self_attn.o_proj.weight_scale"
    stacked_dense_scale = f"{layer}.self_attn.q_proj.weight_scale"

    amd_mapped = list(
        MuseSparkForConditionalGeneration.hf_to_vllm_mapper.apply(
            [
                (expert_scale, torch.ones(1)),
                (dense_scale, torch.ones(1)),
                (stacked_dense_scale, torch.ones(1)),
            ]
        )
    )

    assert [name for name, _ in amd_mapped] == [
        "model.layers.0.feed_forward.experts.7.gate_proj.weight_scale",
        "model.layers.0.self_attn.o_proj.weight_scale",
        "model.layers.0.self_attn.qkv_proj.weight_scale",
    ]
    assert amd_mapped[2][1].shard_id == "q"


def test_load_weights_moves_per_row_qk_scales_with_the_interleaved_rows(
    monkeypatch,
) -> None:
    """A PTPC-FP8 q/k projection dequantizes unchanged across the row interleave."""
    head_dim, q_rows, k_rows, hidden = 8, 4 * 8, 2 * 8, 16
    torch.manual_seed(0)
    weight = torch.randn(k_rows, hidden)
    scale = torch.rand(k_rows) + 0.5
    block_scale = torch.rand(k_rows, hidden // 4)
    input_scale = torch.tensor(0.25)
    # Same length as the k rows but indexed by input channel: must not move.
    per_channel_input = torch.rand(k_rows)
    o_proj = torch.randn(hidden, q_rows)
    layer = "model.language_model.layers.3.self_attn"
    seen: dict[str, torch.Tensor] = {}

    class RecordingLoader:
        def __init__(self, module) -> None:
            pass

        def load_weights(self, weights, *, mapper=None) -> set[str]:
            seen.update(dict(weights))
            return set(seen)

    model = object.__new__(MuseSparkForCausalLM)
    model.model = SimpleNamespace(
        config=SimpleNamespace(
            head_dim=head_dim, num_attention_heads=4, num_key_value_heads=2
        )
    )
    with monkeypatch.context() as patch:
        patch.setattr(amd_model, "AutoWeightsLoader", RecordingLoader)
        patch.setattr(
            amd_model, "materialize_residual_path_constants", lambda _model: 0
        )
        MuseSparkForCausalLM.load_weights(
            model,
            [
                (f"{layer}.k_proj.weight", weight),
                (f"{layer}.k_proj.weight_scale", scale),
                (f"{layer}.k_proj.weight_scale_block", block_scale),
                (f"{layer}.k_proj.input_scale", input_scale),
                (f"{layer}.k_proj.input_channel_scale", per_channel_input),
                (f"{layer}.o_proj.weight", o_proj),
            ],
        )

    def interleave(t: torch.Tensor) -> torch.Tensor:
        return (
            t.reshape(-1, 2, head_dim // 2, *t.shape[1:])
            .transpose(1, 2)
            .reshape(t.shape)
        )

    assert torch.equal(seen[f"{layer}.k_proj.weight"], interleave(weight))
    assert torch.equal(seen[f"{layer}.k_proj.weight_scale"], interleave(scale))
    assert torch.equal(
        seen[f"{layer}.k_proj.weight_scale_block"], interleave(block_scale)
    )
    assert torch.equal(
        seen[f"{layer}.k_proj.weight"] * seen[f"{layer}.k_proj.weight_scale"][:, None],
        interleave(weight * scale[:, None]),
    )
    assert seen[f"{layer}.k_proj.input_scale"] is input_scale
    assert seen[f"{layer}.k_proj.input_channel_scale"] is per_channel_input
    assert seen[f"{layer}.o_proj.weight"] is o_proj


def test_rocm_nested_mapper_preserves_individual_expert_projections() -> None:
    weights = [
        ("layers.0.feed_forward.experts.7.gate_proj.weight", torch.ones(1)),
        ("layers.0.feed_forward.experts.7.up_proj.weight", torch.ones(1)),
        ("layers.0.self_attn.q_proj.weight", torch.ones(1)),
    ]

    mapped = list(MuseSparkModel.hf_to_vllm_mapper.apply(weights))

    assert [name for name, _ in mapped] == [
        "layers.0.feed_forward.experts.7.gate_proj.weight",
        "layers.0.feed_forward.experts.7.up_proj.weight",
        "layers.0.self_attn.qkv_proj.weight",
    ]
    assert mapped[2][1].shard_id == "q"


def test_public_entry_point_selects_rocm_model(monkeypatch) -> None:
    import vllm.models.muse_spark as muse_spark

    original_model = muse_spark.MuseSparkForCausalLM
    original_omni_model = muse_spark.MuseSparkForConditionalGeneration
    with monkeypatch.context() as patch:
        patch.setattr(current_platform, "is_rocm", lambda: True)
        reloaded = importlib.reload(muse_spark)
        assert reloaded.MuseSparkForCausalLM.__module__.endswith(".amd.model")
        assert reloaded.MuseSparkForConditionalGeneration.__module__.endswith(
            ".amd.multimodal"
        )

    reloaded = importlib.reload(muse_spark)
    assert reloaded.MuseSparkForCausalLM is original_model
    assert reloaded.MuseSparkForConditionalGeneration is original_omni_model


def _individual_quark_expert_weights(
    num_experts: int,
) -> list[tuple[str, torch.Tensor]]:
    return [
        (f"{expert_id}.{projection}.{suffix}", torch.empty(1))
        for expert_id in range(num_experts)
        for projection in ("gate_proj", "up_proj", "down_proj")
        for suffix in ("weight", "weight_scale")
    ]


def test_unquantized_loader_routes_per_expert_names_to_expert_mapping(
    monkeypatch,
) -> None:
    """Quark exports keep some layers in BF16 but still store them per expert."""
    consolidated_calls: list[list[str]] = []
    per_expert_calls: list[list[str]] = []

    def _consolidated(self, weights):
        consolidated_calls.append([name for name, _ in weights])
        return iter(())

    def _per_expert(self, weights):
        per_expert_calls.append([name for name, _ in weights])
        return iter(())

    monkeypatch.setattr(
        MuseSparkConsolidatedRoutedExperts, "load_weights", _consolidated
    )
    monkeypatch.setattr(
        "vllm.model_executor.layers.fused_moe.routed_experts.RoutedExperts."
        "load_weights",
        _per_expert,
    )
    experts = MuseSparkRoutedExperts.__new__(MuseSparkRoutedExperts)
    object.__setattr__(experts, "quant_method", SimpleNamespace())

    stacked = [("w13_weight", torch.empty(1)), ("w2_weight", torch.empty(1))]
    list(MuseSparkRoutedExperts.load_weights(experts, stacked))
    assert consolidated_calls == [["w13_weight", "w2_weight"]]
    assert per_expert_calls == []

    individual = [
        (name, tensor)
        for name, tensor in _individual_quark_expert_weights(2)
        if name.endswith(".weight")
    ]
    list(MuseSparkRoutedExperts.load_weights(experts, individual))
    assert consolidated_calls == [["w13_weight", "w2_weight"]]
    assert per_expert_calls == [[name for name, _ in individual]]


@pytest.mark.parametrize("num_physical", [4, 6])
def test_consolidated_loader_fills_every_initial_redundant_replica(
    num_physical: int,
) -> None:
    """Slots filled match EplbState.build_initial_global_physical_to_logical_map;
    without redundant experts that is one call per expert, as before EPLB."""
    from vllm.distributed.eplb.eplb_state import EplbState

    num_logical = 4
    calls: list[tuple[str, int, float]] = []

    def weight_loader(*, param, loaded_weight, weight_name, shard_id, expert_id):
        calls.append((shard_id, expert_id, loaded_weight.item()))

    experts = MuseSparkConsolidatedRoutedExperts.__new__(
        MuseSparkConsolidatedRoutedExperts
    )
    object.__setattr__(
        experts,
        "moe_config",
        SimpleNamespace(num_experts=num_physical, num_logical_experts=num_logical),
    )
    object.__setattr__(
        experts, "w2_weight", SimpleNamespace(weight_loader=weight_loader)
    )

    w2 = torch.arange(num_logical, dtype=torch.float32).view(num_logical, 1)
    assert list(experts.load_weights([("w2_weight", w2)])) == ["w2_weight"]
    placement = EplbState.build_initial_global_physical_to_logical_map(
        num_logical, num_physical - num_logical
    )
    assert sorted(calls) == sorted(
        ("w2", physical, float(logical)) for physical, logical in enumerate(placement)
    )


def test_router_weight_reload_refolds_and_preserves_planes(monkeypatch) -> None:
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.models.muse_spark.amd.model import MuseSparkMoE

    moe = MuseSparkMoE.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(moe)
    moe.router = torch.nn.Linear(4, 2, bias=False)
    monkeypatch.setattr(
        moe.router,
        "weight_loader",
        ReplicatedLinear.weight_loader.__get__(moe.router),
        raising=False,
    )
    moe.router.weight.weight_loader = moe._load_router_weight
    moe.router_output_multiplier = 0.25
    moe._router_multiplier_folded = False
    moe.moe_router = SimpleNamespace(router_output_multiplier=0.25)
    monkeypatch.setattr(amd_model, "_supports_router_bf16x3_device", lambda: True)
    monkeypatch.setattr(amd_model, "supports_router_bf16x3", lambda *args: True)

    weight_ptr = moe.router.weight.data_ptr()
    planes_ptr = None
    for value in (1.0, 3.0):
        raw = torch.full_like(moe.router.weight, value)
        moe.router.weight.weight_loader(moe.router.weight, raw)
        moe.fold_router_output_multiplier()
        expected = raw * 0.25
        torch.testing.assert_close(moe.router.weight, expected)
        torch.testing.assert_close(moe._router_planes.float().sum(0), expected)
        assert moe.router.weight.data_ptr() == weight_ptr
        if planes_ptr is None:
            planes_ptr = moe._router_planes.data_ptr()
        assert moe._router_planes.data_ptr() == planes_ptr
        assert moe.moe_router.router_output_multiplier is None

        # Repeated materialization without loading must not rescale the weights.
        moe.fold_router_output_multiplier()
        torch.testing.assert_close(moe.router.weight, expected)
        assert moe._router_planes.data_ptr() == planes_ptr


@pytest.mark.parametrize(
    "sharing, bypass", [(False, False), (True, False), (False, True)]
)
def test_aiter_kv_workspace_only_for_cache_readers(
    monkeypatch, default_vllm_config, sharing, bypass
) -> None:
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.rocm_aiter_fa import (
        AiterFlashAttentionImpl,
        AiterFlashAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.impl = AiterFlashAttentionImpl.__new__(AiterFlashAttentionImpl)
    layer.impl.sliding_window = (-1, -1)  # type: ignore[attr-defined]
    layer.impl.num_heads = 1
    layer.impl.num_kv_heads = 1  # type: ignore[attr-defined]
    layer.impl.head_size = 64
    layer.impl.use_fp8_extend_query = False  # type: ignore[attr-defined]
    layer.impl.alibi_slopes = None  # type: ignore[attr-defined]
    layer.impl.sinks = None  # type: ignore[attr-defined]
    layer.impl._fast_verify = False  # type: ignore[attr-defined]
    layer.kv_sharing_target_layer_name = "source" if sharing else None
    layer.kv_cache_update_bypass = bypass
    monkeypatch.setattr(
        default_vllm_config.compilation_config,
        "static_forward_context",
        {"attn": layer},
    )
    monkeypatch.setattr(
        default_vllm_config,
        "model_config",
        SimpleNamespace(
            dtype=torch.bfloat16,
            get_num_attention_heads=lambda _: 1,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 64,
        ),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    builder = AiterFlashAttentionMetadataBuilder(
        spec, ["attn"], default_vllm_config, torch.device("cpu")
    )
    assert (builder.kv_sharing_workspace is not None) == (sharing or bypass)


@pytest.mark.parametrize(
    "expert_parallel,reduce_dtype,supported",
    [(True, "fp32", True), (False, "bf16", True), (False, "fp32", False)],
)
def test_token_sharded_stream_needs_ep_or_a_bf16_tp_reduction(
    monkeypatch, expert_parallel: bool, reduce_dtype: str, supported: bool
) -> None:
    from vllm import envs

    monkeypatch.setattr(envs, "VLLM_ROCM_MUSE_MOE_REDUCE_DTYPE", reduce_dtype)
    monkeypatch.setattr(envs, "VLLM_ROCM_MUSE_SP_MIN_TOKENS", 1024)
    parallel_config = SimpleNamespace(
        enable_expert_parallel=expert_parallel,
        tensor_parallel_size=8,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        use_sequence_parallel_moe=False,
    )
    vllm_config = SimpleNamespace(
        parallel_config=parallel_config,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(mlp_layer_types=["sparse"] * 4)
        ),
    )
    assert amd_model.token_sharded_stream_supported(vllm_config) is supported


@pytest.mark.parametrize(
    "online, rejected",
    [
        ({"targets": {"*layers.0.feed_forward.experts*": "mxfp4"}}, False),
        ({"targets": {"*o_proj": "fp8_per_tensor"}}, True),
        ({"linear": "fp8_per_tensor", "moe": "mxfp4"}, True),
    ],
)
def test_online_quantization_of_bf16_checkpoints_only_targets_experts(
    dist_init, online, rejected
) -> None:
    config = OnlineQuantizationConfig(QuantizationConfigArgs(**online))
    model = torch.nn.Module()
    with set_current_vllm_config(
        VllmConfig(model_config=ModelConfig(dtype=torch.bfloat16))
    ):
        model.o_proj = ReplicatedLinear(
            64,
            64,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=config,
            prefix="model.layers.0.self_attn.o_proj",
        )
    if rejected:
        with pytest.raises(NotImplementedError, match="only on the routed experts"):
            amd_model._reject_online_quantized_linears(model)
    else:
        amd_model._reject_online_quantized_linears(model)


@pytest.mark.parametrize(
    "cdna, default_gemm",
    [(2, False), (3, True), (4, True), (5, False)],
    ids=["cdna2", "cdna3", "cdna4", "cdna5"],
)
def test_pooler_gemm_dispatch_follows_the_cdna_version(
    monkeypatch, dist_init, cdna, default_gemm
) -> None:
    """Fails if the pooler or unpooler leaves the default unquantized GEMM
    dispatch on CDNA3 and CDNA4, or leaves PyTorch linear on any other CDNA."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    monkeypatch.setitem(
        sys.modules,
        "vllm.platforms.rocm",
        SimpleNamespace(get_cdna_version=lambda: cdna, on_gfx1250=lambda: False),
    )
    layer = amd_model._pooling_projection(16, 8, "pooler")
    expected = (
        UnquantizedLinearMethod
        if default_gemm
        else amd_model.MuseSparkTorchLinearMethod
    )
    assert type(layer.quant_method) is expected


def test_aiter_builder_sizes_workspace_from_kv_cache_spec_and_zero_chunk_extend(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
) -> None:
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends import rocm_aiter_fa
    from vllm.v1.attention.backends.rocm_aiter_fa import (
        AiterChunkContextMetadata,
        AiterFlashAttentionExtendMetadata,
        AiterFlashAttentionImpl,
        AiterFlashAttentionMetadata,
        AiterFlashAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import FullAttentionSpec

    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.impl = AiterFlashAttentionImpl.__new__(AiterFlashAttentionImpl)
    layer.impl.sliding_window = (-1, -1)
    layer.impl.num_kv_heads = 2
    layer.impl.head_size = 64
    layer.impl.scale = 0.125
    layer.impl.alibi_slopes = None
    layer.impl.sinks = None
    layer.impl.kv_cache_dtype = "auto"
    layer.kv_sharing_target_layer_name = None
    layer.kv_cache_update_bypass = False
    monkeypatch.setattr(
        default_vllm_config.compilation_config,
        "static_forward_context",
        {"drafter_attn": layer},
    )
    monkeypatch.setattr(
        default_vllm_config,
        "model_config",
        SimpleNamespace(
            dtype=torch.bfloat16,
            get_num_attention_heads=lambda _: 16,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 128,
        ),
    )
    drafter_spec = FullAttentionSpec(
        block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16
    )
    builder = AiterFlashAttentionMetadataBuilder(
        drafter_spec, ["drafter_attn"], default_vllm_config, torch.device("cpu")
    )
    assert builder.num_heads_kv == 2
    assert builder.headdim == 64
    assert tuple(builder.extend_workspace.shape[2:]) == (2, 64)

    expected_out = torch.randn(4, 4, 64, dtype=torch.bfloat16)
    expected_lse = torch.randn(4, 4, dtype=torch.float32)
    monkeypatch.setattr(
        rocm_aiter_fa.rocm_aiter_ops,
        "flash_attn_varlen_func",
        lambda **_: (expected_out, expected_lse),
    )
    chunk_meta = AiterChunkContextMetadata(
        workspace=builder.extend_workspace,
        cu_seq_lens_chunk=torch.zeros((0, 2), dtype=torch.int32),
        max_seq_lens=[],
        chunk_starts=torch.zeros((0, 1), dtype=torch.int32),
        token_to_batch=torch.zeros((0, 0), dtype=torch.int32),
        total_token_per_batch=[],
        num_chunks=0,
    )
    attn_meta = AiterFlashAttentionMetadata(
        num_actual_tokens=4,
        max_query_len=4,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        max_seq_len=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        use_cascade=False,
        common_prefix_len=0,
        cu_prefix_query_lens=None,
        prefix_kv_lens=None,
        suffix_kv_lens=None,
        num_decodes=0,
        num_decode_tokens=0,
        decode_metadata=None,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill_metadata=None,
        num_extends=1,
        num_extend_tokens=4,
        extend_metadata=AiterFlashAttentionExtendMetadata(
            max_query_len=4,
            min_query_len=4,
            max_seq_len=4,
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            chunk_context_metadata=chunk_meta,
            swa_metadata=None,
        ),
    )
    output = torch.zeros_like(expected_out)
    layer.impl.extend_forward(
        attn_metadata=attn_meta,
        query=expected_out,
        key=torch.zeros(4, 2, 64, dtype=torch.bfloat16),
        value=torch.zeros(4, 2, 64, dtype=torch.bfloat16),
        key_cache=torch.zeros(1, 16, 2, 64, dtype=torch.bfloat16),
        value_cache=torch.zeros(1, 16, 2, 64, dtype=torch.bfloat16),
        output=output,
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        max_seqlen_q=4,
        min_seqlen_q=4,
        max_seqlen_k=4,
        min_seqlen_k=4,
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        k_scale=torch.ones(1, dtype=torch.float32),
        v_scale=torch.ones(1, dtype=torch.float32),
    )
    torch.testing.assert_close(output, expected_out)

