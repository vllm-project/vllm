# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.models.qwen3.amd.specialized_decode.hooks import SpecializedDecodeMixin
from vllm.models.qwen3.amd.specialized_decode.model_state import _Qwen3DecodeOutput
from vllm.models.qwen3.amd.specialized_decode.runtime import (
    DecodeConfig,
    specialized_decode_config,
)
from vllm.models.qwen3.amd.specialized_decode.runtime.cache import (
    gather_kv_bindings,
)
from vllm.models.qwen3.amd.specialized_decode.runtime.decode import (
    SpecializedDecode,
)
from vllm.models.qwen3.amd.specialized_decode.runtime.guards import (
    decide_step,
)
from vllm.models.qwen3.amd.specialized_decode.runtime.weights import (
    LayerBinding,
    _row_major_bf16,
    build_layer_bindings,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.gpu.sample.output import SamplerOutput


def test_stock_decode_does_not_advertise_specialized_model_state():
    model = SpecializedDecodeMixin()
    model.init_specialized_decode(None)

    assert not hasattr(model, "get_model_state_cls")


def _make_vllm_config(
    *,
    monokernel: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    quant_config=None,
    cache_dtype: str = "auto",
    enable_prefix_caching: bool = False,
    enable_extensible_kv_cache: bool = False,
    kv_offloading_size: int = 0,
    use_replayssm: bool = False,
    kv_sharing_fast_prefill: bool = False,
    speculative_config=None,
    lora_config=None,
    kv_transfer_config=None,
    weight_transfer_config=None,
    is_sleep: bool = False,
    qk_norm: bool = True,
    hidden_act: str = "silu",
    attention_bias: bool = False,
    tp: int = 1,
    enforce_eager: bool = True,
    async_scheduling: bool = False,
    cpu_offload_gb: float = 0.0,
    offload_group_size: int = 0,
    max_num_seqs: int = 8,
):
    text_config = SimpleNamespace(
        qk_norm=qk_norm,
        hidden_act=hidden_act,
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        attention_bias=attention_bias,
        is_causal=True,
        use_sliding_window=False,
    )
    hf_config = SimpleNamespace(get_text_config=lambda: text_config)
    model_config = SimpleNamespace(
        dtype=dtype,
        enable_sleep_mode=is_sleep,
        hf_config=hf_config,
        enforce_eager=enforce_eager,
    )
    parallel = SimpleNamespace(
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        use_ubatching=False,
        enable_dbo=False,
        enable_expert_parallel=False,
        enable_eplb=False,
    )
    cache_config = SimpleNamespace(
        cache_dtype=cache_dtype,
        enable_prefix_caching=enable_prefix_caching,
        enable_extensible_kv_cache=enable_extensible_kv_cache,
        kv_offloading_size=kv_offloading_size,
        use_replayssm=use_replayssm,
        kv_sharing_fast_prefill=kv_sharing_fast_prefill,
    )
    kernel_config = SimpleNamespace(monokernel=monokernel)
    scheduler_config = SimpleNamespace(
        async_scheduling=async_scheduling, max_num_seqs=max_num_seqs
    )
    offload_config = SimpleNamespace(
        uva=SimpleNamespace(cpu_offload_gb=cpu_offload_gb),
        prefetch=SimpleNamespace(offload_group_size=offload_group_size),
    )
    return SimpleNamespace(
        kernel_config=kernel_config,
        model_config=model_config,
        parallel_config=parallel,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        offload_config=offload_config,
        quant_config=quant_config,
        speculative_config=speculative_config,
        lora_config=lora_config,
        kv_transfer_config=kv_transfer_config,
        weight_transfer_config=weight_transfer_config,
    )


def test_specialized_decode_config_disabled_when_monokernel_off():
    cfg = _make_vllm_config(monokernel=False)
    assert specialized_decode_config(cfg) is None


def test_specialized_decode_config_accepts_qualified_rdna(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config()
    decode = specialized_decode_config(cfg)
    assert decode == DecodeConfig()


def test_int8_requires_an_explicit_monokernel_option(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config()
    cfg.additional_config = {"qwen3_monokernel_weight_dtype": "int8"}
    assert specialized_decode_config(cfg).int8_weights
    cfg.kernel_config.monokernel = False
    with pytest.raises(ValueError, match="requires --monokernel"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_non_rdna(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: False,
    )
    cfg = _make_vllm_config()
    with pytest.raises(ValueError, match="requires gfx1151"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_quantized_weights(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(quant_config=object())
    with pytest.raises(ValueError, match="does not support quantized weights"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_unqualified_graph_mode(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(enforce_eager=False)
    with pytest.raises(ValueError, match="requires eager execution, uncompiled"):
        specialized_decode_config(cfg)


@pytest.mark.parametrize(
    "mode, graph_mode, max_num_seqs, capture_sizes, accepted",
    [
        (0, "FULL_DECODE_ONLY", 1, [1], True),
        (3, "FULL_AND_PIECEWISE", 2, [1], True),
        (3, "FULL_AND_PIECEWISE", 2, [1, 2], False),
    ],
)
def test_specialized_decode_config_requires_one_full_graph_row(
    monkeypatch, mode, graph_mode, max_num_seqs, capture_sizes, accepted
):
    from vllm.config.compilation import CompilationConfig

    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(enforce_eager=False, max_num_seqs=max_num_seqs)
    cfg.compilation_config = CompilationConfig(
        mode=mode,
        cudagraph_mode=graph_mode,
        decode_cudagraph_capture_request_sizes=capture_sizes,
    )
    if accepted:
        decode_config = specialized_decode_config(cfg)
        assert decode_config is not None
        assert decode_config.full_decode_graph
    else:
        with pytest.raises(ValueError, match="size must be 1"):
            specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_attention_bias(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(attention_bias=True)
    with pytest.raises(ValueError, match="requires bias-free attention projections"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_limits_async_scheduling_to_single_request_graphs(
    monkeypatch,
):
    from vllm.config import CompilationConfig, CompilationMode, CUDAGraphMode

    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(async_scheduling=True)
    with pytest.raises(ValueError, match="async scheduling requires single-request"):
        specialized_decode_config(cfg)
    cfg.model_config.enforce_eager = False
    cfg.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        decode_cudagraph_capture_request_sizes=[1],
    )
    with pytest.raises(ValueError, match="async scheduling requires single-request"):
        specialized_decode_config(cfg)
    cfg.scheduler_config.max_num_seqs = 1
    decode_config = specialized_decode_config(cfg)
    assert decode_config is not None and decode_config.full_decode_graph


def test_specialized_decode_config_rejects_prefix_caching(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(enable_prefix_caching=True)
    with pytest.raises(ValueError, match="does not support prefix caching"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_kv_transfer(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(kv_transfer_config=object())
    with pytest.raises(ValueError, match="does not support KV transfer or rebinding"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_weight_offload(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config(cpu_offload_gb=1.0)
    with pytest.raises(ValueError, match="does not support weight offloading"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_wrong_model_shape(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config()
    cfg.model_config.hf_config.get_text_config = lambda: SimpleNamespace(
        qk_norm=True,
        hidden_act="silu",
        hidden_size=4096,
        intermediate_size=6144,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        is_causal=True,
        use_sliding_window=False,
    )
    with pytest.raises(ValueError, match="requires hidden_size=2048"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_noncausal_attention(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.spec._on_gfx1151",
        lambda: True,
    )
    cfg = _make_vllm_config()
    cfg.model_config.hf_config.get_text_config = lambda: SimpleNamespace(
        qk_norm=True,
        hidden_act="silu",
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=28,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        is_causal=False,
        use_sliding_window=False,
    )
    with pytest.raises(ValueError, match="requires causal attention"):
        specialized_decode_config(cfg)


def _metadata(width=1, query_len=1, columns=8):
    from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata

    return RocmAttentionMetadata(
        num_actual_tokens=width,
        max_query_len=query_len,
        max_seq_len=34,
        query_start_loc=torch.arange(width + 1, dtype=torch.int32),
        seq_lens=torch.full((width,), 34, dtype=torch.int32),
        block_table=torch.zeros((width, columns), dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "case, reason",
    [
        ("single", ""),
        ("missing_slots", "slot_mapping_invalid"),
        ("padding", "slot_mapping=-1"),
        ("missing_positions", "positions_missing"),
        ("empty_table", "block_table_invalid"),
        ("wide_decode", "token_count=2"),
        ("multi_token_query", "max_query_len=2"),
        ("bad_dtype", "input_ids_dtype=torch.int64"),
        ("bad_position_dtype", "positions_dtype=torch.int32"),
        ("bad_stride", "block_table_invalid"),
        ("missing_metadata", "max_query_len=None"),
        ("embeddings", "inputs_embeds_present"),
    ],
)
def test_eager_tensor_contract(case, reason):
    width = 2 if case == "wide_decode" else 1
    metadata = _metadata(
        width,
        2 if case == "multi_token_query" else 1,
        0 if case == "empty_table" else 8,
    )
    if case == "bad_stride":
        metadata.block_table = torch.zeros((1, 16), dtype=torch.int32)[:, ::2]
    decision = decide_step(
        input_ids=torch.zeros(
            width, dtype=torch.int64 if case == "bad_dtype" else torch.int32
        ),
        positions=None
        if case == "missing_positions"
        else torch.zeros(
            width, dtype=torch.int32 if case == "bad_position_dtype" else torch.int64
        ),
        intermediate_tensors=None,
        inputs_embeds=torch.zeros((1, 2048)) if case == "embeddings" else None,
        metadata=None if case == "missing_metadata" else metadata,
        slot_mapping=None
        if case == "missing_slots"
        else torch.full((width,), -1 if case == "padding" else 33, dtype=torch.int64),
    )
    assert decision.reason == reason
    assert decision.use_specialized == (not reason)


def test_request_routing_uses_original_prompt_with_preemption_and_slot_reuse():
    import numpy as np

    from vllm.models.qwen3.amd.specialized_decode.model_state import (
        is_native_decode_batch,
    )
    from vllm.v1.worker.gpu.model_runner import BatchReqState

    batch = BatchReqState(
        req_ids=["a"],
        num_scheduled_tokens=np.array([1]),
        num_tokens=1,
        num_draft_tokens_np=None,
        idx_mapping_np=np.array([0]),
        prefill_len_np=np.array([128]),
        num_computed_prefill_tokens_np=np.array([128]),
        is_prefilling_np=np.array([False]),
        max_seq_len_np=None,
        has_prefill=False,
        prefill_runs_as_decode_np=None,
        decode_graph_eligible=True,
    )
    # a resumed after previous generated tokens were added to its prefill.
    requests = SimpleNamespace(
        req_id_to_index={"a": 0, "b": 1},
        prompt_len=SimpleNamespace(np=[32, 33]),
        num_computed_tokens_np=np.array([128, 33]),
    )
    assert not is_native_decode_batch(batch, requests, 34)
    single = batch._replace(req_ids=["b"], idx_mapping_np=np.array([1]))
    assert is_native_decode_batch(single, requests, 34)
    requests.num_computed_tokens_np[1] = 4351
    assert is_native_decode_batch(single, requests, 34)
    requests.num_computed_tokens_np[1] = 4352
    assert not is_native_decode_batch(single, requests, 34)
    requests.num_computed_tokens_np[1] = 33
    assert not is_native_decode_batch(single._replace(has_prefill=True), requests, 34)
    assert not is_native_decode_batch(
        batch._replace(req_ids=["a", "b"], num_tokens=2), requests, 34
    )
    assert is_native_decode_batch(single, requests, 34)
    requests.req_id_to_index = {"c": 1}
    assert not is_native_decode_batch(single, requests, 34)
    requests.prompt_len.np[1] = 8
    assert not is_native_decode_batch(single._replace(req_ids=["c"]), requests, 34)


def test_row_major_bf16_accepts_padded_weight_without_copy():
    base = torch.arange(16, dtype=torch.bfloat16).view(2, 8)
    padded = torch.nn.functional.pad(base, (0, 8))[..., :-8]
    assert tuple(padded.shape) == (2, 8)
    assert not padded.is_contiguous()

    keep: list[torch.Tensor] = []
    packed = _row_major_bf16("weight", padded, (2, 8), keep)

    assert packed.data_ptr() == padded.data_ptr()
    assert torch.equal(packed, base)
    assert keep == []


def test_row_major_bf16_rejects_unaligned_row_stride():
    storage = torch.zeros((2, 9), dtype=torch.bfloat16)
    tensor = storage[:, :8]
    keep: list[torch.Tensor] = []
    with pytest.raises(ValueError, match="not 8-element aligned"):
        _row_major_bf16("weight", tensor, (2, 8), keep)


def test_row_major_bf16_rejects_wrong_shape():
    keep: list[torch.Tensor] = []
    tensor = torch.zeros((2, 8), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not match"):
        _row_major_bf16("weight", tensor, (4, 8), keep)


def _make_kv_model(
    *kvs, interleaved_v_cache: bool = False, backend_name: str = "ROCM_ATTN"
):
    return SimpleNamespace(
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(
                    attn=SimpleNamespace(
                        kv_cache=kv,
                        attn_backend=SimpleNamespace(get_name=lambda: backend_name),
                        kv_sharing_target_layer_name=None,
                        impl=SimpleNamespace(
                            _use_interleaved_v_cache=interleaved_v_cache
                        ),
                    )
                )
            )
            for kv in kvs
        ]
    )


def test_gather_kv_bindings_accepts_native_rocm_layout():
    kv0 = torch.zeros((2, 3, 16, 1024), dtype=torch.bfloat16).transpose(0, 1)
    kv1 = torch.zeros((2, 3, 16, 1024), dtype=torch.bfloat16).transpose(0, 1)
    binding = gather_kv_bindings(_make_kv_model(kv0, kv1), 8, 128)
    assert binding is not None
    assert binding.block_size == 16
    assert binding.num_blocks == 3
    assert len(binding.key_caches) == 2
    assert len(binding.value_caches) == 2
    assert binding.key_ptrs[0] == binding.key_caches[0].data_ptr()
    assert binding.value_ptrs[0] == binding.value_caches[0].data_ptr()


def test_gather_kv_bindings_rejects_mixed_block_sizes():
    kv0 = torch.zeros((3, 2, 16, 1024), dtype=torch.bfloat16)
    kv1 = torch.zeros((3, 2, 32, 1024), dtype=torch.bfloat16)
    assert gather_kv_bindings(_make_kv_model(kv0, kv1), 8, 128) is None


def test_gather_kv_bindings_rejects_invalid_layout():
    kv = torch.zeros((3, 2, 16, 1024), dtype=torch.bfloat16)
    assert gather_kv_bindings(_make_kv_model(kv), 8, 128) is None


def test_gather_kv_bindings_rejects_interleaved_v_cache():
    kv = torch.zeros((2, 3, 16, 1024), dtype=torch.bfloat16).transpose(0, 1)
    assert (
        gather_kv_bindings(
            _make_kv_model(kv, interleaved_v_cache=True),
            8,
            128,
        )
        is None
    )


def test_build_layer_bindings_preserves_padded_row_stride():
    def padded(rows, cols, extra_cols):
        storage = torch.zeros((rows, cols + extra_cols), dtype=torch.bfloat16)
        return storage[:, :cols]

    qkv = padded(4096, 2048, 16)
    gate_up = padded(12288, 2048, 16)
    o_proj = padded(2048, 2048, 16)
    down_proj = padded(2048, 6144, 16)
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            qkv_proj=SimpleNamespace(weight=qkv, bias=None),
            o_proj=SimpleNamespace(weight=o_proj, bias=None),
            q_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
        ),
        mlp=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=gate_up, bias=None),
            down_proj=SimpleNamespace(weight=down_proj, bias=None),
        ),
        input_layernorm=SimpleNamespace(
            weight=torch.ones((2048,), dtype=torch.bfloat16)
        ),
        post_attention_layernorm=SimpleNamespace(
            weight=torch.ones((2048,), dtype=torch.bfloat16)
        ),
    )
    owner = SimpleNamespace(
        model=SimpleNamespace(layers=[layer]),
        config=SimpleNamespace(
            hidden_size=2048,
            intermediate_size=6144,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
        ),
    )
    keep: list[torch.Tensor] = []
    bindings = build_layer_bindings(owner, True, keep)
    row_stride_vec = qkv.stride(0) // 8
    gate_stride_vec = gate_up.stride(0) // 8
    o_stride_vec = o_proj.stride(0) // 8
    down_stride_vec = down_proj.stride(0) // 8

    assert isinstance(bindings[0], LayerBinding)
    assert bindings[0].q.data_ptr() == qkv.data_ptr()
    assert bindings[0].q.stride(0) // 8 == row_stride_vec
    assert (
        bindings[0].k.data_ptr()
        == qkv.data_ptr() + 2048 * qkv.stride(0) * qkv.element_size()
    )
    assert bindings[0].k.stride(0) // 8 == row_stride_vec
    assert (
        bindings[0].v.data_ptr()
        == qkv.data_ptr() + 3072 * qkv.stride(0) * qkv.element_size()
    )
    assert bindings[0].v.stride(0) // 8 == row_stride_vec
    assert bindings[0].o.data_ptr() == o_proj.data_ptr()
    assert bindings[0].o.stride(0) // 8 == o_stride_vec
    assert bindings[0].gate.data_ptr() == gate_up.data_ptr()
    assert bindings[0].gate.stride(0) // 8 == gate_stride_vec
    assert (
        bindings[0].up.data_ptr()
        == gate_up.data_ptr() + 6144 * gate_up.stride(0) * gate_up.element_size()
    )
    assert bindings[0].up.stride(0) // 8 == gate_stride_vec
    assert bindings[0].down.data_ptr() == down_proj.data_ptr()
    assert bindings[0].down.stride(0) // 8 == down_stride_vec


def test_build_layer_bindings_rejects_projection_bias():
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            qkv_proj=SimpleNamespace(
                weight=torch.zeros((4096, 2048), dtype=torch.bfloat16),
                bias=torch.zeros((4096,), dtype=torch.bfloat16),
            ),
            o_proj=SimpleNamespace(
                weight=torch.zeros((2048, 2048), dtype=torch.bfloat16), bias=None
            ),
            q_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
        ),
        mlp=SimpleNamespace(
            gate_up_proj=SimpleNamespace(
                weight=torch.zeros((12288, 2048), dtype=torch.bfloat16), bias=None
            ),
            down_proj=SimpleNamespace(
                weight=torch.zeros((2048, 6144), dtype=torch.bfloat16), bias=None
            ),
        ),
        input_layernorm=SimpleNamespace(
            weight=torch.ones((2048,), dtype=torch.bfloat16)
        ),
        post_attention_layernorm=SimpleNamespace(
            weight=torch.ones((2048,), dtype=torch.bfloat16)
        ),
    )
    owner = SimpleNamespace(
        model=SimpleNamespace(layers=[layer]),
        config=SimpleNamespace(
            hidden_size=2048,
            intermediate_size=6144,
            num_attention_heads=16,
            num_key_value_heads=8,
            head_dim=128,
        ),
    )
    with pytest.raises(ValueError, match="qkv_proj bias is not supported"):
        build_layer_bindings(owner, True, [])


def test_rdna_binding_addresses_interleaved_values_without_copy():
    kv = torch.zeros((3, 8, 16, 256), dtype=torch.bfloat16)
    binding = gather_kv_bindings(
        _make_kv_model(kv, backend_name="ROCM_RDNA_ATTN"), 8, 128
    )
    assert binding is not None and binding.rdna_kv
    assert binding.key_ptrs == (kv.data_ptr(),)
    assert binding.value_ptrs == (kv.data_ptr() + 256,)
    assert binding.num_blocks == 3 and binding.block_size == 16
    wrong_page = torch.empty((3, 8, 32, 256), dtype=torch.bfloat16)
    assert (
        gather_kv_bindings(
            _make_kv_model(wrong_page, backend_name="ROCM_RDNA_ATTN"), 8, 128
        )
        is None
    )
    bad_stride = torch.empty((3, 16, 8, 256), dtype=torch.bfloat16).transpose(1, 2)
    assert (
        gather_kv_bindings(
            _make_kv_model(bad_stride, backend_name="ROCM_RDNA_ATTN"), 8, 128
        )
        is None
    )


def test_eager_decode_resolves_its_layer_and_consumes_eligibility(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context
    from vllm.models.qwen3.amd.specialized_decode.runtime import backend

    owner = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name="layer0"))
                )
            ]
        )
    )
    decode = object.__new__(SpecializedDecode)
    decode.owner = owner
    decode.config = DecodeConfig()
    decode._handle = 1
    decode._kv_signature = ("bound",)
    decode._out = torch.empty((1, 2048), dtype=torch.bfloat16)
    decode._steps = 0
    metadata = _metadata()
    slot = torch.tensor([33], dtype=torch.int64)
    context = ForwardContext(
        no_compile_layers={},
        attn_metadata={"decoy": _metadata(width=2), "layer0": metadata},
        slot_mapping={"decoy": torch.tensor([-1]), "layer0": slot},
    )

    def launch(handle, ids, positions, table, slots, seq_lens, out):
        assert slots is slot and table is metadata.block_table
        out.fill_(7)
        return 0

    monkeypatch.setattr(backend, "launch", launch)
    ids = torch.tensor([1], dtype=torch.int32)
    positions = torch.tensor([33], dtype=torch.int64)
    try:
        with override_forward_context(context):
            decode.prepare_eager_step(True)
            result = decode.maybe_forward(ids, positions)
            torch.testing.assert_close(result, torch.full_like(decode._out, 7))
            assert decode.maybe_forward(ids, positions) is None
            decode.prepare_eager_step(True)
            decode._kv_signature = None
            with pytest.raises(RuntimeError, match="before KV binding"):
                decode.maybe_forward(ids, positions)
            assert decode.maybe_forward(ids, positions) is None
    finally:
        decode._handle = None


def _sampler_output(sampled, num_sampled):
    fields = {f.name for f in dataclasses.fields(SamplerOutput)}
    kw = {name: None for name in fields}
    kw["sampled_token_ids"] = sampled
    if "num_sampled" in fields:
        kw["num_sampled"] = num_sampled
    if "num_rejected" in fields:
        kw["num_rejected"] = torch.zeros_like(num_sampled)
    return SamplerOutput(**kw)


def _patch_cpu_async(monkeypatch):
    event = Mock()
    monkeypatch.setattr(torch, "Event", lambda **kwargs: event)
    monkeypatch.setattr(async_utils, "stream", lambda *args: nullcontext())
    monkeypatch.setattr(async_utils, "async_copy_to_np", lambda x: x.numpy())
    return event


def test_native_status_runs_after_copy_sync(monkeypatch):
    calls: list[str] = []
    event = _patch_cpu_async(monkeypatch)
    event.synchronize.side_effect = lambda: calls.append("sync")
    main_stream = Mock()
    copy_stream = Mock()
    sampled = torch.tensor([[7]], dtype=torch.int64)
    num_sampled = torch.tensor([1], dtype=torch.int32)

    out = AsyncOutput(
        ModelRunnerOutput(req_ids=["req"]),
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
    )

    decode = Mock()
    decode.check_status.side_effect = lambda: calls.append("check")
    result = _Qwen3DecodeOutput(out, decode).get_output()

    assert calls == ["sync", "check"]
    assert result.sampled_token_ids == [[7]]


def test_native_status_failure_drops_kv_salvage(monkeypatch):
    _patch_cpu_async(monkeypatch)
    main_stream = Mock()
    copy_stream = Mock()
    sampled = torch.tensor([[7]], dtype=torch.int64)
    num_sampled = torch.tensor([1], dtype=torch.int32)
    kv_connector_output = Mock()
    kv_connector_output.is_empty.return_value = False
    model_runner_output = ModelRunnerOutput(req_ids=["req"])
    model_runner_output.kv_connector_output = kv_connector_output

    out = AsyncOutput(
        model_runner_output,
        _sampler_output(sampled, num_sampled),
        num_sampled,
        main_stream=main_stream,
        copy_stream=copy_stream,
        check_ep_fault=False,
        pending_aux_output=None,
    )

    decode = Mock()
    decode.check_status.side_effect = RuntimeError("boom")
    wrapped = _Qwen3DecodeOutput(out, decode)
    with pytest.raises(RuntimeError, match="boom"):
        wrapped.get_output()

    assert wrapped.get_kv_connector_output() is None
