# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.models.qwen3.amd.specialized_decode.hooks import SpecializedDecodeMixin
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
    StepDecision,
    decide_step,
)
from vllm.models.qwen3.amd.specialized_decode.runtime.weights import (
    LayerBinding,
    _row_major_bf16,
    build_layer_bindings,
)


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


def _row_config(max_rows: int) -> DecodeConfig:
    return DecodeConfig(
        max_rows=max_rows,
        widths=tuple(range(1, max_rows + 1)),
        max_num_seqs=max_rows,
    )


def test_specialized_decode_config_disabled_when_monokernel_off():
    cfg = _make_vllm_config(monokernel=False)
    assert specialized_decode_config(cfg) is None


def test_specialized_decode_config_accepts_qualified_rdna(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config()
    decode = specialized_decode_config(cfg)
    assert decode == DecodeConfig()
    assert decode.widths == (1,)


def test_specialized_decode_config_truncates_row_envelope_to_max_num_seqs(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(max_num_seqs=4)
    decode = specialized_decode_config(cfg)
    assert decode == DecodeConfig(max_num_seqs=4)
    assert decode.widths == (1,)


def test_specialized_decode_config_allows_large_max_num_seqs(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(max_num_seqs=9)
    decode = specialized_decode_config(cfg)
    assert decode == DecodeConfig(max_num_seqs=9)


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


def test_specialized_decode_config_rejects_unqualified_graph_mode(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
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
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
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
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(attention_bias=True)
    with pytest.raises(ValueError, match="requires bias-free attention projections"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_async_scheduling(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(async_scheduling=True)
    with pytest.raises(ValueError, match="does not support async scheduling"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_prefix_caching(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(enable_prefix_caching=True)
    with pytest.raises(ValueError, match="does not support prefix caching"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_kv_transfer(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(kv_transfer_config=object())
    with pytest.raises(ValueError, match="does not support KV transfer or rebinding"):
        specialized_decode_config(cfg)


def test_specialized_decode_config_rejects_weight_offload(monkeypatch):
    monkeypatch.setattr("vllm.platforms.current_platform.is_rocm", lambda: True)
    monkeypatch.setattr("vllm.platforms.rocm.on_gfx1151", lambda: True)
    cfg = _make_vllm_config(cpu_offload_gb=1.0)
    with pytest.raises(ValueError, match="does not support weight offloading"):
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
    config = DecodeConfig()
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.tensor([33], dtype=torch.int64),
        seq_lens=torch.tensor([34], dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.tensor([33], dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.num_rows == 1
    assert decision.block_table is metadata.block_table
    assert decision.slot_mapping is metadata.slot_mapping
    assert decision.seq_lens is metadata.seq_lens


def test_decide_step_rejects_bad_block_table():
    config = DecodeConfig()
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
        config=config,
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
    config = DecodeConfig()
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([34], dtype=torch.int32),
        slot_mapping=torch.tensor([33], dtype=torch.int64),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.tensor([33], dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.block_table is metadata.block_table


def test_decide_step_rejects_runtime_line_prefill_metadata():
    config = DecodeConfig()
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
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=0"


def test_decide_step_rejects_pad_slot_mapping():
    config = DecodeConfig()
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.tensor([-1], dtype=torch.int64),
        seq_lens=torch.ones((1,), dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "slot_mapping=-1"


def test_decide_step_rejects_short_seq_len():
    config = DecodeConfig()
    metadata = SimpleNamespace(
        num_decodes=1,
        num_prefills=0,
        num_actual_tokens=1,
        max_query_len=1,
        block_table=torch.zeros((1, 8), dtype=torch.int32),
        slot_mapping=torch.tensor([32], dtype=torch.int64),
        seq_lens=torch.tensor([32], dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.tensor([31], dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "seq_len=32"


def test_decide_step_rejects_missing_positions():
    config = DecodeConfig()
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
        config=config,
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=None,
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "positions_missing"


def test_decide_step_accepts_batch2_decode():
    config = _row_config(8)
    metadata = SimpleNamespace(
        num_decodes=2,
        num_prefills=0,
        num_actual_tokens=2,
        max_query_len=1,
        block_table=torch.zeros((2, 8), dtype=torch.int32),
        slot_mapping=torch.tensor([33, 34], dtype=torch.int64),
        seq_lens=torch.full((2,), 34, dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((2,), dtype=torch.int32),
        positions=torch.zeros((2,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.num_rows == 2


def test_decide_step_accepts_batch4_decode():
    config = _row_config(8)
    metadata = SimpleNamespace(
        num_decodes=4,
        num_prefills=0,
        num_actual_tokens=4,
        max_query_len=1,
        block_table=torch.zeros((4, 8), dtype=torch.int32),
        slot_mapping=torch.tensor([33, 34, 35, 36], dtype=torch.int64),
        seq_lens=torch.full((4,), 34, dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((4,), dtype=torch.int32),
        positions=torch.zeros((4,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert decision.use_specialized
    assert decision.num_rows == 4


def test_decide_step_rejects_batch9_decode():
    config = _row_config(8)
    metadata = SimpleNamespace(
        num_decodes=9,
        num_prefills=0,
        num_actual_tokens=9,
        max_query_len=1,
        block_table=torch.zeros((9, 8), dtype=torch.int32),
        slot_mapping=torch.arange(33, 42, dtype=torch.int64),
        seq_lens=torch.full((9,), 34, dtype=torch.int32),
    )
    decision = decide_step(
        config=config,
        input_ids=torch.zeros((9,), dtype=torch.int32),
        positions=torch.zeros((9,), dtype=torch.int64),
        intermediate_tensors=None,
        inputs_embeds=None,
        metadata=metadata,
        layer_name=None,
    )
    assert not decision.use_specialized
    assert decision.reason == "num_decodes=9"


def test_decide_step_rejects_mixed_prefill_decode():
    config = DecodeConfig()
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
        config=config,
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
    config = DecodeConfig()
    decision = decide_step(
        config=config,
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
    config = DecodeConfig()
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
        config=config,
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
    config = DecodeConfig()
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
        config=config,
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


def _executor_stub(off_reason: str):
    executor = object.__new__(SpecializedDecode)
    executor.owner = SimpleNamespace(
        model=SimpleNamespace(
            layers=[
                SimpleNamespace(
                    self_attn=SimpleNamespace(attn=SimpleNamespace(layer_name=None))
                )
            ]
        ),
        config=SimpleNamespace(hidden_size=2048),
    )
    executor.config = DecodeConfig()
    executor._steps = 0
    executor._pending_output_check = False
    executor._stock_decode_request = False
    executor._kv_signature = None
    executor.bind_caches = lambda: None  # type: ignore[method-assign]
    return executor


def test_maybe_forward_raises_before_kv_cache_bind(monkeypatch):
    executor = _executor_stub("kv_cache_unallocated")
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.get_forward_context",
        lambda: SimpleNamespace(attn_metadata=object(), slot_mapping={}),
    )
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.decide_step",
        lambda **_: StepDecision(True),
    )
    executor.bind_caches = lambda: (_ for _ in ()).throw(
        RuntimeError("kv_cache_unallocated")
    )  # type: ignore[method-assign]
    executor._handle = 1
    executor._out = torch.zeros((8, 2048), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kv_cache_unallocated"):
        executor.maybe_forward(
            input_ids=torch.zeros((1,), dtype=torch.int32),
            positions=torch.zeros((1,), dtype=torch.int64),
        )


def test_maybe_forward_raises_on_native_setup_failure(monkeypatch):
    executor = _executor_stub("bind_failed:7")
    executor.bind_caches = lambda: (_ for _ in ()).throw(  # type: ignore[method-assign]
        RuntimeError(
            "Qwen3 RDNA dense specialized decode initialization failed: bind_failed:7"
        )
    )
    executor._handle = 1
    executor._out = torch.zeros((8, 2048), dtype=torch.bfloat16)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.get_forward_context",
        lambda: SimpleNamespace(attn_metadata=object(), slot_mapping={}),
    )
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.decide_step",
        lambda **_: StepDecision(True),
    )
    with pytest.raises(
        RuntimeError,
        match=(
            "Qwen3 RDNA dense specialized decode initialization failed: bind_failed:7"
        ),
    ):
        executor.maybe_forward(
            input_ids=torch.zeros((1,), dtype=torch.int32),
            positions=torch.zeros((1,), dtype=torch.int64),
        )


def test_maybe_forward_keeps_stock_decode_request_on_stock(monkeypatch):
    executor = _executor_stub("ok")
    executor._handle = 1
    executor._out = torch.zeros((8, 2048), dtype=torch.bfloat16)
    executor._kv_signature = ("bound",)

    metadata = SimpleNamespace(num_prefills=0, num_decodes=1)
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata, slot_mapping={}),
    )
    decisions = iter(
        (
            StepDecision(False, "seq_len=32"),
            StepDecision(False, "num_prefills=1"),
            StepDecision(
                True,
                block_table=torch.zeros((1, 8), dtype=torch.int32),
                slot_mapping=torch.tensor([33], dtype=torch.int64),
                seq_lens=torch.tensor([34], dtype=torch.int32),
            ),
        )
    )
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.decide_step",
        lambda **_: next(decisions),
    )
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.backend.launch",
        lambda *args, **kwargs: 0,
    )

    first = executor.maybe_forward(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
    )
    assert first is None
    assert executor._stock_decode_request is True

    second = executor.maybe_forward(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
    )
    assert second is None
    assert executor._stock_decode_request is True

    metadata.num_decodes = 0
    metadata.num_prefills = 1
    third = executor.maybe_forward(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
    )
    assert third is None
    assert executor._stock_decode_request is False

    metadata.num_decodes = 1
    metadata.num_prefills = 0
    fourth = executor.maybe_forward(
        input_ids=torch.zeros((1,), dtype=torch.int32),
        positions=torch.zeros((1,), dtype=torch.int64),
    )
    assert fourth.shape == (1, 2048)


def test_maybe_forward_launches_per_row(monkeypatch):
    executor = _executor_stub("ok")
    executor._handle = 1
    executor._out = torch.zeros((8, 2048), dtype=torch.bfloat16)
    executor._kv_signature = ("bound",)
    launches: list[tuple[int, int]] = []

    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=SimpleNamespace(num_prefills=0, num_decodes=2),
            slot_mapping={},
        ),
    )
    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.decide_step",
        lambda **_: StepDecision(
            True,
            num_rows=2,
            block_table=torch.zeros((2, 8), dtype=torch.int32),
            slot_mapping=torch.tensor([33, 34], dtype=torch.int64),
            seq_lens=torch.full((2,), 34, dtype=torch.int32),
        ),
    )

    def record_launch(_handle, input_ids, positions, *_args):
        launches.append((int(input_ids[0].item()), int(positions[0].item())))
        return 0

    monkeypatch.setattr(
        "vllm.models.qwen3.amd.specialized_decode.runtime.decode.backend.launch",
        record_launch,
    )

    out = executor.maybe_forward(
        input_ids=torch.tensor([11, 12], dtype=torch.int32),
        positions=torch.tensor([33, 34], dtype=torch.int64),
    )
    assert launches == [(11, 33), (12, 34)]
    assert out.shape == (2, 2048)
