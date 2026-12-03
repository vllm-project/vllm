# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen3_amd.specialized_decode.backend import _Layer
from vllm.model_executor.models.qwen3_amd.specialized_decode.caches import (
    gather_kv_bindings,
)
from vllm.model_executor.models.qwen3_amd.specialized_decode.config import (
    DecodeConfig,
    specialized_decode_config,
)
from vllm.model_executor.models.qwen3_amd.specialized_decode.executor import (
    Qwen3DenseSpecializedDecode,
)
from vllm.model_executor.models.qwen3_amd.specialized_decode.planning import (
    StepDecision,
    decide_step,
)
from vllm.model_executor.models.qwen3_amd.specialized_decode.weights import (
    build_layer_bindings,
    _row_major_bf16,
)


def _make_vllm_config(
    *,
    monokernel: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    quant_config=None,
    cache_dtype: str = "auto",
    speculative_config=None,
    lora_config=None,
    is_sleep: bool = False,
    qk_norm: bool = True,
    hidden_act: str = "silu",
    tp: int = 1,
    enforce_eager: bool = True,
    async_scheduling: bool = False,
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
    cache_config = SimpleNamespace(cache_dtype=cache_dtype)
    kernel_config = SimpleNamespace(monokernel=monokernel)
    scheduler_config = SimpleNamespace(async_scheduling=async_scheduling)
    return SimpleNamespace(
        kernel_config=kernel_config,
        model_config=model_config,
        parallel_config=parallel,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        quant_config=quant_config,
        speculative_config=speculative_config,
        lora_config=lora_config,
    )


def test_specialized_decode_config_disabled_when_monokernel_off():
    cfg = _make_vllm_config(monokernel=False)
    assert specialized_decode_config(cfg) is None


def test_specialized_decode_config_accepts_qualified_rdna(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config()
    assert specialized_decode_config(cfg) == DecodeConfig()


def test_specialized_decode_config_rejects_non_rdna(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: False)
    cfg = _make_vllm_config()
    with pytest.raises(ValueError, match="requires gfx1151"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_quantized_weights(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(quant_config=object())
    with pytest.raises(ValueError, match="does not support quantized weights"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_non_eager_mode(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(enforce_eager=False)
    with pytest.raises(ValueError, match="currently supports eager-only execution"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_async_scheduling(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(async_scheduling=True)
    with pytest.raises(ValueError, match="does not support async scheduling"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_wrong_model_shape(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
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
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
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


def test_decide_step_accepts_one_token_decode():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((1,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.block_table is metadata.block_table
    assert decision.slot_mapping is metadata.slot_mapping
    assert decision.seq_lens is metadata.seq_lens


def test_decide_step_rejects_bad_block_table():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int64),
        slot_mapping=torch.zeros((1,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "block_table_invalid"


def test_decide_step_accepts_runtime_line_rocm_metadata():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([5], dtype=torch.int32),
        slot_mapping=torch.tensor([20], dtype=torch.int64),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.block_table is metadata.block_table


def test_decide_step_rejects_runtime_line_prefill_metadata():
    metadata = SimpleNamespace(
        num_decodes=0,
        num_prefills=1,
        num_actual_tokens=8,
        max_query_len=8,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        slot_mapping=torch.zeros((8,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=0"


def test_decide_step_rejects_missing_positions():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((1,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "positions_missing"


def test_decide_step_rejects_batch2_decode():
    metadata = SimpleNamespace(
        num_decodes=2,
        num_prefills=0,
        num_actual_tokens=2,
        max_query_len=1,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((2,), dtype=torch.int64),
        seq_lens=torch.ones((2,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((2,), dtype=torch.int32),
        positions=torch.zeros((2,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=2"


def test_decide_step_rejects_batch4_decode():
    metadata = SimpleNamespace(
        num_decodes=4,
        num_prefills=0,
        num_actual_tokens=4,
        max_query_len=1,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((4,), dtype=torch.int64),
        seq_lens=torch.ones((4,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((4,), dtype=torch.int32),
        positions=torch.zeros((4,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=4"


def test_decide_step_rejects_mixed_prefill_decode():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=1,
        num_actual_tokens=2,
        max_query_len=1,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((2,), dtype=torch.int64),
        seq_lens=torch.ones((2,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((2,), dtype=torch.int32),
        positions=torch.zeros((2,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_prefills=1"


def test_decide_step_rejects_missing_metadata():
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=None,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=None"


def test_decide_step_rejects_wrong_input_id_dtype():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((1,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int64),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "input_ids_dtype=torch.int64"


def test_decide_step_rejects_wrong_positions_dtype():
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((1,), dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int32),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "positions_dtype=torch.int32"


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


def _make_kv_model(*kvs):
    return SimpleNamespace(
        layers=[
            SimpleNamespace(
                self_attn=SimpleNamespace(attn=SimpleNamespace(kv_cache=kv))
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
            qkv_proj=SimpleNamespace(weight=qkv),
            o_proj=SimpleNamespace(weight=o_proj),
            q_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
            k_norm=SimpleNamespace(weight=torch.ones((128,), dtype=torch.bfloat16)),
        ),
        mlp=SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=gate_up),
            down_proj=SimpleNamespace(weight=down_proj),
        ),
        input_layernorm=SimpleNamespace(weight=torch.ones((2048,), dtype=torch.bfloat16)),
        post_attention_layernorm=SimpleNamespace(weight=torch.ones((2048,), dtype=torch.bfloat16)),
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

    assert isinstance(bindings[0], _Layer)
    assert bindings[0].q.data == qkv.data_ptr()
    assert bindings[0].q.row_stride_vec == row_stride_vec
    assert bindings[0].k.data == qkv.data_ptr() + 2048 * qkv.stride(0) * qkv.element_size()
    assert bindings[0].k.row_stride_vec == row_stride_vec
    assert bindings[0].v.data == qkv.data_ptr() + 3072 * qkv.stride(0) * qkv.element_size()
    assert bindings[0].v.row_stride_vec == row_stride_vec
    assert bindings[0].o.data == o_proj.data_ptr()
    assert bindings[0].o.row_stride_vec == o_stride_vec
    assert bindings[0].gate.data == gate_up.data_ptr()
    assert bindings[0].gate.row_stride_vec == gate_stride_vec
    assert bindings[0].up.data == gate_up.data_ptr() + 6144 * gate_up.stride(0) * gate_up.element_size()
    assert bindings[0].up.row_stride_vec == gate_stride_vec
    assert bindings[0].down.data == down_proj.data_ptr()
    assert bindings[0].down.row_stride_vec == down_stride_vec


def _executor_stub(off_reason: str):
    executor = object.__new__(Qwen3DenseSpecializedDecode)
    executor.owner = SimpleNamespace(
        model=SimpleNamespace(
            layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=None)))]
        )
    )
    executor._off_reason = off_reason
    executor._warned = False
    executor._steps = 0
    executor._setup = lambda: False
    return executor


def test_maybe_forward_allows_stock_before_kv_cache_bind(monkeypatch):
    executor = _executor_stub("kv_cache_unallocated")
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_amd.specialized_decode.executor.get_forward_context",
        lambda: SimpleNamespace(attn_metadata=object()),
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_amd.specialized_decode.executor.decide_step",
        lambda **_: StepDecision(True),
    )
    result = executor.maybe_forward(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
    )
    assert result is None


def test_maybe_forward_raises_on_native_setup_failure(monkeypatch):
    executor = _executor_stub("bind_failed:7")
    executor._setup = lambda: (_ for _ in ()).throw(
        RuntimeError(
            "Qwen3 RDNA dense specialized decode initialization failed: bind_failed:7"
        )
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_amd.specialized_decode.executor.get_forward_context",
        lambda: SimpleNamespace(attn_metadata=object()),
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.qwen3_amd.specialized_decode.executor.decide_step",
        lambda **_: StepDecision(True),
    )
    with pytest.raises(
        RuntimeError,
        match="Qwen3 RDNA dense specialized decode initialization failed: bind_failed:7",
    ):
        executor.maybe_forward(
            input_ids=torch.zeros((1,), dtype=torch.int32),
            positions=torch.zeros((1,), dtype=torch.int64),
        )
