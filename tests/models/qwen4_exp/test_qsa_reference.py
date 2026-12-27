# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import itertools
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from vllm.config import SpeculativeConfig, VllmConfig
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.models.qwen4_exp.common import qsa_indexer as qsa_common
from vllm.models.qwen4_exp.common.qsa_indexer import (
    QSAIndexerMetadataBuilder,
    qsa_kv_cache_dtype,
)
from vllm.models.qwen4_exp.nvidia import (
    model as _qwen4_exp_model,  # noqa: F401
)
from vllm.models.qwen4_exp.nvidia import qsa, qsa_hisparse, qsa_indexer, qsa_metadata
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8 as qsa_fp8_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4 as qsa_nvfp4_ops
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton
from vllm.models.qwen4_exp.nvidia.qsa_metadata import (
    Qwen4ExpQSANvidiaMetadata,
    Qwen4ExpQSANvidiaMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import AttentionCGSupport, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    MLAAttentionSpec,
)
from vllm.v1.worker.utils import clear_layer_kv_caches

from ...utils import create_new_process_for_each_test

requires_qsa_kernels = pytest.mark.skipif(
    not current_platform.is_cuda() or not HAS_TRITON,
    reason="QSA kernels require CUDA and Triton",
)
requires_qsa_metadata_kernels = pytest.mark.skipif(
    not current_platform.is_cuda_alike() or not HAS_TRITON,
    reason="QSA metadata kernels require CUDA or ROCm and Triton",
)
requires_primts_nvfp4 = pytest.mark.skipif(
    current_platform.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="PrimTS NVFP4 requires SM100, SM103, or SM107",
)
requires_triton_nvfp4 = pytest.mark.skipif(
    not current_platform.has_device_capability(110),
    reason="QSA uses the Triton NVFP4 kernel on SM11x-12x only",
)
requires_triton_nvfp4_kernel = pytest.mark.skipif(
    not current_platform.has_device_capability(90),
    reason="The Triton NVFP4 kernel serves HiSparse on SM90+",
)


_HISPARSE_KV_TRANSFER_CONFIG = {
    "kv_connector": "HiSparseConnector",
    "kv_role": "kv_both",
    "kv_connector_extra_config": {"host_pool_gib": 1 / 64},
}
_TINY_QSA_TEXT_CONFIG = {
    "hidden_size": 256,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "indexer_n_heads": 8,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_compress_ratio": 4,
    "indexer_budget": 2048,
}


@pytest.mark.parametrize(
    ("is_cuda", "has_triton", "dtype", "quant_mode", "expected"),
    [
        (
            True,
            True,
            torch.bfloat16,
            KVQuantMode.NONE,
            AttentionCGSupport.ALWAYS,
        ),
        (
            True,
            True,
            torch.float8_e4m3fn,
            KVQuantMode.NONE,
            AttentionCGSupport.ALWAYS,
        ),
        (
            True,
            False,
            torch.bfloat16,
            KVQuantMode.NONE,
            AttentionCGSupport.UNIFORM_BATCH,
        ),
        (
            False,
            True,
            torch.bfloat16,
            KVQuantMode.NONE,
            AttentionCGSupport.UNIFORM_BATCH,
        ),
        (
            True,
            True,
            torch.uint8,
            KVQuantMode.NVFP4,
            AttentionCGSupport.UNIFORM_BATCH,
        ),
    ],
)
def test_qsa_main_cudagraph_support(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    has_triton: bool,
    dtype: torch.dtype,
    quant_mode: KVQuantMode,
    expected: AttentionCGSupport,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(qsa_metadata, "HAS_TRITON", has_triton)
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=dtype,
        kv_quant_mode=quant_mode,
    )
    assert (
        Qwen4ExpQSANvidiaMetadataBuilder.get_cudagraph_support(None, spec) == expected
    )
    assert (
        qsa_hisparse.Qwen4ExpQSAHiSparseMetadataBuilder.get_cudagraph_support(
            None, spec
        )
        == AttentionCGSupport.UNIFORM_BATCH
    )


@pytest.mark.parametrize(
    ("is_cuda", "has_triton", "expected"),
    [
        (True, True, AttentionCGSupport.ALWAYS),
        (True, False, AttentionCGSupport.UNIFORM_BATCH),
        (False, True, AttentionCGSupport.UNIFORM_BATCH),
    ],
)
def test_qsa_indexer_cudagraph_support(
    monkeypatch: pytest.MonkeyPatch,
    is_cuda: bool,
    has_triton: bool,
    expected: AttentionCGSupport,
) -> None:
    monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
    monkeypatch.setattr(qsa_common, "HAS_TRITON", has_triton)
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    assert QSAIndexerMetadataBuilder.get_cudagraph_support(None, spec) == expected


def test_qsa_mixed_full_runtime_metadata_skips_flashinfer_plan() -> None:
    builder = Qwen4ExpQSANvidiaMetadataBuilder.__new__(Qwen4ExpQSANvidiaMetadataBuilder)
    builder.reorder_batch_threshold = 1
    builder.is_nvfp4 = False
    builder.use_flashinfer = True
    query_start_loc = torch.tensor([0, 2, 6, 6], dtype=torch.int32)
    common = SimpleNamespace(
        num_actual_tokens=8,
        num_reqs=3,
        max_query_len=8,
        block_table_tensor=torch.zeros((3, 2), dtype=torch.int32),
        slot_mapping=torch.tensor([10, 11, 12, 13, 14, 15, -1, -1], dtype=torch.int64),
        query_start_loc_cpu=query_start_loc,
        seq_lens=torch.tensor([8, 12, 0], dtype=torch.int32),
        is_mixed_full_cudagraph=True,
    )

    metadata = builder.build(0, common)

    assert metadata.flashinfer_prefill is None
    assert metadata.is_mixed_full_cudagraph
    assert metadata.num_actual_tokens == 8
    assert metadata.num_decodes == metadata.num_decode_tokens == 0
    assert metadata.seq_lens.tolist() == [8, 12, 0]
    capture = builder.build_for_cudagraph_capture(common)
    assert capture.flashinfer_prefill is None
    assert capture.is_mixed_full_cudagraph


def test_qsa_indexer_mixed_full_runtime_metadata_pads_inert_tail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        qsa_common, "build_qsa_metadata", qsa_common._build_qsa_metadata_torch
    )
    monkeypatch.setattr(qsa_common.current_platform, "is_cpu", lambda: False)
    num_tokens = 8
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = False
    builder.storage_block_size = 16
    builder.kv_cache_spec = SimpleNamespace(block_size=16)
    builder.request_capacity = 8
    builder.token_to_req_buffer = torch.empty(num_tokens, dtype=torch.int32)
    builder.slot_mapping_buffer = torch.empty(num_tokens, dtype=torch.int64)
    builder.logical_positions_buffer = torch.empty(num_tokens, dtype=torch.int64)
    builder.visible_blocks_buffer = torch.empty(num_tokens, dtype=torch.int32)
    builder.k_work_metadata_buffer = torch.empty(8, 2, dtype=torch.int32)

    def make_common(
        q_lens: list[int],
        seq_lens: list[int],
        owners: list[int],
    ) -> SimpleNamespace:
        query_start_loc = torch.tensor(
            [0, *itertools.accumulate(q_lens)], dtype=torch.int32
        )
        token_to_req = torch.tensor(owners, dtype=torch.int32)

        def token_to_req_indices(buffer: torch.Tensor) -> torch.Tensor:
            buffer[:num_tokens].copy_(token_to_req)
            return buffer[:num_tokens]

        return SimpleNamespace(
            num_actual_tokens=num_tokens,
            num_reqs=len(q_lens),
            max_query_len=num_tokens,
            max_seq_len=16,
            query_start_loc=query_start_loc,
            query_start_loc_cpu=query_start_loc,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            slot_mapping=torch.tensor(
                [10, 11, 12, 13, 14, 15, -1, -1], dtype=torch.int64
            ),
            block_table_tensor=torch.tensor(
                [[2, 0], [3, 0], [0, 0], [0, 0]], dtype=torch.int32
            ),
            token_to_req_indices=token_to_req_indices,
            is_mixed_full_cudagraph=True,
        )

    metadata = builder.build(
        0, make_common([2, 4, 0], [8, 12, 0], [0] * 2 + [1] * 4 + [0] * 2)
    )
    pointers = {
        name: getattr(metadata, name).data_ptr()
        for name in (
            "token_to_req",
            "logical_positions",
            "visible_blocks",
            "slot_mapping",
            "k_work_metadata",
        )
    }

    assert metadata.num_actual_tokens == num_tokens
    assert metadata.num_decodes == metadata.num_decode_tokens == 0
    assert metadata.num_prefills == 2
    assert metadata.num_prefill_tokens == 6
    assert metadata.decode_query_len == 0
    assert metadata.is_mixed_full_cudagraph
    assert metadata.logical_positions.tolist() == [6, 7, 8, 9, 10, 11, -1, -1]
    assert metadata.visible_blocks.tolist() == [1, 2, 2, 2, 2, 3, 0, 0]
    assert metadata.slot_mapping.tolist() == [-1, 33, -1, -1, -1, 50, -1, -1]
    assert metadata.k_work_metadata.tolist() == [
        [0, 0],
        [1, 0],
        [-1, -1],
        [-1, -1],
    ]

    updated = builder.build(
        0, make_common([1, 2, 3, 0], [5, 8, 12, 0], [0] + [1] * 2 + [2] * 3 + [0] * 2)
    )
    assert updated.num_actual_tokens == num_tokens
    assert updated.num_prefills == 3
    assert updated.num_prefill_tokens == 6
    assert (updated.token_to_req[6:] == 0).all()
    assert (updated.logical_positions[6:] == -1).all()
    assert (updated.visible_blocks[6:] == 0).all()
    assert (updated.slot_mapping[6:] == -1).all()
    assert (updated.k_work_metadata[3:] == -1).all()
    assert {name: getattr(updated, name).data_ptr() for name in pointers} == pointers


@requires_qsa_kernels
@pytest.mark.parametrize("kv_cache_dtype", ["fp8_e4m3", "nvfp4"])
def test_qsa_hisparse_starts_with_automatic_cache_layout(
    tmp_path, vllm_runner, monkeypatch, kv_cache_dtype
):
    from transformers import Qwen4ExpConfig

    from vllm import SamplingParams

    if kv_cache_dtype == "nvfp4" and not current_platform.has_device_capability(90):
        pytest.skip("HiSparse NVFP4 QSA requires SM90+")
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            # QSA NVFP4 requires head_dim 256; partial RoPE keeps the rotary
            # dims within the 128-dim index head, as in the real model.
            **(
                {
                    "head_dim": 256,
                    "rope_parameters": {
                        "rope_type": "default",
                        "rope_theta": 10000.0,
                        "partial_rotary_factor": 0.25,
                    },
                }
                if kv_cache_dtype == "nvfp4"
                else {}
            ),
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "mtp_num_hidden_layers": 0,
        },
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        language_model_only=True,
        skip_tokenizer_init=True,
        load_format="dummy",
        dtype="bfloat16",
        kv_cache_dtype=kv_cache_dtype,
        attention_config={"hisparse_config": {}, "indexer_kv_dtype": "bf16"},
        kv_transfer_config=_HISPARSE_KV_TRANSFER_CONFIG,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=128 * 1024**2,
    ) as runner:
        (result,) = runner.llm.generate(
            {"prompt_token_ids": [1, 2, 3, 4]},
            SamplingParams(
                temperature=0, max_tokens=2, ignore_eos=True, detokenize=False
            ),
        )
        assert len(result.outputs[0].token_ids) == 2


@requires_qsa_kernels
def test_qsa_speculative_ring_divides_hybrid_block(tmp_path, vllm_runner):
    """Hybrid block sizing must preserve the 32-row ring for 16 draft tokens."""
    from transformers import Qwen4ExpTextConfig

    Qwen4ExpTextConfig(
        **_TINY_QSA_TEXT_CONFIG,
        architectures=["Qwen4ExpForCausalLM"],
        vocab_size=128,
        num_hidden_layers=2,
        full_attention_interval=2,
        moe_intermediate_size=64,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        output_gate_type="sigmoid",
        hc_lowrank=28,
    ).save_pretrained(tmp_path)
    with vllm_runner(
        str(tmp_path),
        skip_tokenizer_init=True,
        load_format="dummy",
        block_size=48,
        speculative_config={"method": "ngram", "num_speculative_tokens": 16},
        enable_prefix_caching=False,
        additional_config={"gdn_prefill_backend": "triton"},
        enforce_eager=True,
        max_model_len=128,
        max_num_seqs=2,
        kv_cache_memory_bytes=128 * 1024**2,
    ) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config
        effective_size = cache_config.effective_attention_block_size
        assert effective_size is not None and effective_size % 32 == 0


@requires_qsa_kernels
def test_qsa_kv_cache_spec_ignores_language_model_only(
    tmp_path, vllm_runner, enable_pickle
):
    """A text-only decode must accept KV from a multimodal prefill."""
    from transformers import Qwen4ExpConfig

    Qwen4ExpConfig(
        architectures=["Qwen4ExpForConditionalGeneration"],
        vision_config={
            "depth": 1,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 2,
            "out_hidden_size": 256,
            "deepstack_visual_indexes": [],
        },
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            "vocab_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "indexed_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "output_gate_type": "sigmoid",
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "mtp_num_hidden_layers": 0,
            "rope_parameters": {
                "rope_type": "default",
                "mrope_section": [11, 11, 10],
                "mrope_interleaved": True,
                "partial_rotary_factor": 1.0,
            },
        },
    ).save_pretrained(tmp_path)
    layouts = []
    for language_model_only in (False, True):
        with vllm_runner(
            str(tmp_path),
            tokenizer_name="Qwen/Qwen3-VL-2B-Instruct",  # for the mm processor
            language_model_only=language_model_only,
            limit_mm_per_prompt={"image": 0, "video": 0},
            load_format="dummy",
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=128,
            kv_cache_memory_bytes=128 * 1024**2,
        ) as runner:
            layouts += runner.llm.collective_rpc(
                lambda worker: repr(worker.get_kv_cache_layer_configs())
            )
    assert layouts[0] == layouts[1]


def test_qsa_mtp_index_share_updates_cache_but_skips_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = torch.tensor([[3, 1, 6], [5, 2, 7]], dtype=torch.int32)
    raw_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        block_table=torch.empty(0),
        query_start_loc=torch.arange(3),
        logical_positions=torch.arange(2),
    )
    compressed_metadata = SimpleNamespace(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        k_work_metadata=torch.empty(0),
    )
    updates = []
    selections = []
    indexer = SimpleNamespace(
        skip_topk=True,
        _metadata=lambda: (raw_metadata, compressed_metadata),
        index_n_heads=1,
        index_kv_heads=1,
        index_head_dim=1,
        indexer_dtype=torch.bfloat16,
        raw_key_cache=SimpleNamespace(
            kv_cache=torch.empty(0),
            rope_position_cache=None,
            rope_position_offset=0,
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=torch.empty(0)),
        rotary_emb=SimpleNamespace(cos_sin_cache=torch.empty(0)),
        q_layernorm=SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6),
        k_layernorm=SimpleNamespace(weight=torch.ones(1)),
        compress_ratio=2,
        token_topk=4,
    )
    attn = SimpleNamespace(
        use_fused_qsa_prepare=True,
        kv_cache=torch.empty(0, 1, 1, 2),
        kv_cache_dtype="auto",
        q_norm=SimpleNamespace(weight=torch.ones(1), variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight=torch.ones(1)),
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )

    monkeypatch.setattr(
        qsa_indexer,
        "qsa_prepare",
        lambda *args, **kwargs: updates.append((args, kwargs)),
    )
    monkeypatch.setattr(
        qsa_indexer_ops,
        "qsa_select_paged_decode",
        lambda *args, **kwargs: selections.append((args, kwargs)),
    )
    monkeypatch.setattr(
        qsa_indexer_ops,
        "qsa_select_paged_prefill",
        lambda *args, **kwargs: selections.append((args, kwargs)),
    )

    actual, _ = qsa_indexer.QSAIndexer.forward(
        indexer,
        torch.zeros(2, 2),
        torch.tensor([7, 8]),
        rows,
        attn=attn,
        qkv=torch.zeros(2, 4),
        slot_mapping=torch.arange(2),
        main_kv_cache=attn.kv_cache,
    )

    assert actual is rows
    assert len(updates) == 1
    assert not selections


def _qsa_mqa_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_lengths: torch.Tensor,
) -> torch.Tensor:
    pages = page_table.index_select(0, token_to_req.long()).long()
    keys = k_cache[pages, :, 0, :].flatten(1, 2)
    scores = torch.einsum("rhd,rnd->rnh", q.float(), keys.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    positions = torch.arange(keys.shape[1], device=q.device).unsqueeze(0)
    return logits.masked_fill(positions >= visible_lengths.unsqueeze(1), -torch.inf)


def _qsa_relative_topk_reference(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    topk: int,
) -> torch.Tensor:
    output = torch.full(
        (logits.shape[0], topk), -1, dtype=torch.int32, device=logits.device
    )
    for row in range(logits.shape[0]):
        start = int(row_starts[row].item())
        length = int((row_ends[row] - row_starts[row]).item())
        width = min(length, topk)
        if width:
            output[row, :width] = torch.topk(
                logits[row, start : start + length], width
            ).indices.to(torch.int32)
    return output


def _expand_qsa_indices_reference(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
) -> torch.Tensor:
    rows = block_indices.shape[0]
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    offsets = torch.arange(compress_ratio, device=block_indices.device)
    blocks = block_indices.long()
    expanded = blocks.unsqueeze(-1) * compress_ratio + offsets
    expanded = torch.where(
        blocks.unsqueeze(-1) >= 0, expanded, torch.full_like(expanded, -1)
    ).reshape(rows, block_topk * compress_ratio)
    expanded = expanded[:, :token_topk]
    expanded = torch.where(
        (expanded >= 0) & (expanded < sequence_lengths.unsqueeze(1)),
        expanded,
        torch.full_like(expanded, -1),
    )

    tail_offsets = torch.arange(compress_ratio - 1, device=block_indices.device)
    visible_tokens = query_positions + 1
    tail_start = visible_tokens // compress_ratio * compress_ratio
    tail = tail_start.unsqueeze(1) + tail_offsets.unsqueeze(0)
    tail_count = (visible_tokens - tail_start).unsqueeze(1)
    tail_valid = (tail_offsets.unsqueeze(0) < tail_count) & (
        tail < sequence_lengths.unsqueeze(1)
    )
    tail = torch.where(tail_valid, tail, torch.full_like(tail, -1))

    result = torch.cat((expanded, tail), dim=1)
    order = torch.arange(output_width, device=result.device).expand(rows, -1)
    sort_key = torch.where(result >= 0, order, order + output_width)
    return result.gather(1, torch.argsort(sort_key, dim=1, stable=True)).to(torch.int32)


def _qsa_select_paged_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
) -> torch.Tensor:
    row_sequence_lengths = sequence_lengths.index_select(0, token_to_req.long())
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        row_sequence_lengths // compress_ratio,
    ).to(torch.int32)
    logits = _qsa_mqa_paged_reference(
        q,
        k_cache,
        page_table,
        token_to_req,
        visible_blocks,
    )
    starts = torch.zeros_like(visible_blocks)
    return _qsa_relative_topk_reference(
        logits,
        starts,
        visible_blocks,
        token_topk // compress_ratio,
    )


def _qsa_sparse_paged_attention_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    softmax_scale: float,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> torch.Tensor:
    """Dense reference for QSA sparse paged attention.

    Mirrors the kernel's dequant: fp8-e4m3 K/V caches are dequantized with the
    per-tensor k_scale/v_scale host floats; bf16 caches use unit scales.
    """
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    output = torch.zeros(q.shape, dtype=out_dtype, device=q.device)
    repeats = q.shape[1] // k_cache.shape[2]
    page_size = k_cache.shape[1]
    for row in range(q.shape[0]):
        logical = logical_indices[row]
        logical = logical[logical >= 0].long()
        if not logical.numel():
            continue
        request = token_to_req[row].long()
        pages = block_table[request, logical // page_size].long()
        offsets = logical % page_size
        keys = (k_cache[pages, offsets].float() * k_scale).repeat_interleave(
            repeats, dim=1
        )
        values = (v_cache[pages, offsets].float() * v_scale).repeat_interleave(
            repeats, dim=1
        )
        scores = torch.einsum("hd,khd->hk", q[row].float(), keys)
        probabilities = torch.softmax(scores * softmax_scale, dim=-1)
        output[row] = torch.einsum("hk,khd->hd", probabilities, values).to(out_dtype)
    return output


@requires_qsa_kernels
def test_qsa_nvfp4_paged_cache_matches_reference() -> None:
    """Compare written cache bytes with independent QAT quantization."""
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(13)
    page_size, head_dim, num_heads = 16, 64, 2
    # Match the backend's view, including interleaved K/V within each head slot.
    backing = torch.full(
        (2, num_heads, page_size, 2 * 36), 0xFF, dtype=torch.uint8, device=device
    )
    packed_k, packed_v = backing.transpose(1, 2).split(36, dim=-1)
    slots = torch.tensor([17, 0, 5, 30, -1], device=device)
    src = torch.randn(
        2, 6, num_heads, head_dim, device=device, dtype=torch.bfloat16, generator=gen
    )
    key, value = src.unbind()
    # Exact ties with scale = 1 exercise the even-code rule and signed zeros.
    key[0, 0, :16] = torch.tensor(
        [6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.0, -(2**-14), -0.25, -6] + [0] * 4,
        device=device,
    )
    key[0, 1, 0] = torch.nan
    value[0, 1, 16] = torch.inf

    for x, packed in ((key, packed_k), (value, packed_v)):
        qsa_nvfp4_ops.qsa_store_nvfp4_cache(packed, slots, x)
        # Choose the nearest grid entry, giving even codes first priority on ties.
        values = x[:4].float().unflatten(-1, (-1, 16))
        amax = values.abs().amax(-1)
        scale = (amax * (1 / 6)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
        scale = torch.where(amax.isfinite(), scale.view(torch.uint8), 0x7F).view(
            torch.float8_e4m3fn
        )
        codes = torch.tensor([0, 2, 4, 6, 1, 3, 5, 7], device=device)
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
        grid = scale.float()[..., None, None] * table[codes]
        magnitudes = codes[(values.abs().unsqueeze(-1) - grid).abs().argmin(-1)]
        nibbles = magnitudes | (values.signbit().to(torch.int64) << 3)
        even, odd = nibbles.unflatten(-1, (8, 2)).unbind(-1)
        bytes_ = (even | (odd << 4)).to(torch.uint8)
        selected = packed[slots[:4] // page_size, slots[:4] % page_size]
        assert torch.equal(selected[..., 32:], scale.view(torch.uint8))
        assert torch.equal(
            selected[..., :32].unflatten(-1, (4, 8))[amax.isfinite()],
            bytes_[amax.isfinite()],
        )
        written = torch.zeros((2, page_size), dtype=torch.bool, device=device)
        written[slots[:4] // page_size, slots[:4] % page_size] = True
        assert (packed[~written] == 0xFF).all()


def _dequantize_nvfp4(cache):
    data, scales = cache.split([128, 16], dim=-1)
    codes = torch.stack((data & 15, data >> 4), dim=-1).flatten(-2).long()
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
    values = grid[codes & 7] * torch.where(codes & 8 != 0, -1, 1)
    return (
        values * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
    ).to(torch.bfloat16)


@pytest.fixture
def nvfp4_reader_inputs():
    """Strided K/V pages and selections with empty, full, and partial blocks."""
    gen = torch.Generator(device="cuda").manual_seed(23)
    backing = torch.empty(6, 2, 16, 288, device="cuda", dtype=torch.uint8)
    k, v = backing.transpose(1, 2).split(144, dim=-1)
    slots = torch.arange(96, device="cuda")
    for cache in (k, v):
        rows = torch.randn(
            96, 2, 256, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        qsa_nvfp4_ops.qsa_store_nvfp4_cache(cache, slots, rows)

    positions = torch.tensor([2, 3, 4, 5, 6, 31, 32, 33], device="cuda")
    # The indexer fills min(visible blocks, top-k) distinct IDs before padding.
    blocks = torch.tensor(
        [[-1, -1, -1, -1]] + [[0, -1, -1, -1]] * 4 + [[7, 1, 0, 5]] * 3,
        dtype=torch.int32,
        device="cuda",
    )
    logical = _expand_qsa_indices_reference(blocks, positions, positions + 1, 4, 16)
    packed = torch.cat((logical, (logical >= 0).sum(-1, keepdim=True).int()), dim=1)
    workspace = torch.zeros(
        qsa_nvfp4_ops.qsa_nvfp4_max_workspace_size(
            max_num_batched_tokens=8,
            max_num_seqs=2,
            max_decode_query_len=5,
            capture_sizes=[8],
            num_heads=4,
            num_kv_heads=2,
            head_dim=256,
            page_size=16,
            max_seq_len=48,
            block_topk=4,
            compress_ratio=4,
            device=k.device,
        )
        # Only the SM100 PrimTS readers use it, and sizing it needs clusters.
        if current_platform.is_device_capability_family(100)
        else 0,
        dtype=torch.uint8,
        device=k.device,
    )
    return dict(
        workspace=workspace,
        q=torch.randn(8, 4, 256, device="cuda", dtype=torch.bfloat16, generator=gen),
        gate=torch.randn(8, 4, 256, device="cuda", dtype=torch.bfloat16, generator=gen),
        cache=backing,
        k=k,
        v=v,
        decoded_k=_dequantize_nvfp4(k),
        decoded_v=_dequantize_nvfp4(v),
        table=torch.tensor([[3, 0, 5], [2, 4, 1]], device="cuda", dtype=torch.int32),
        token_to_req=torch.tensor([0] * 5 + [1] * 3, device="cuda", dtype=torch.int32),
        positions=positions,
        blocks=blocks,
        logical=logical,
        packed=packed,
    )


def _nvfp4_reader_reference(data, rows):
    out = _qsa_sparse_paged_attention_reference(
        data["q"][rows],
        data["decoded_k"],
        data["decoded_v"],
        data["logical"][rows],
        data["table"],
        data["token_to_req"][rows],
        256**-0.5,
    )
    return (out.float() * torch.sigmoid(data["gate"][rows].float())).to(out.dtype)


@requires_qsa_kernels
@requires_primts_nvfp4
@pytest.mark.parametrize("is_prefill", [False, True])
def test_qsa_nvfp4_readers_match_reference_and_graph(is_prefill, nvfp4_reader_inputs):
    """Check eager prefill and captured decode against the numerical reference."""
    data = nvfp4_reader_inputs
    out = torch.empty_like(data["q"])

    def build_metadata(offsets):
        return qsa_nvfp4_ops.build_qsa_nvfp4_primts_metadata(
            offsets,
            4,
            data["k"].shape[2],
            256,
            data["k"].shape[1],
            data["table"].shape[1] * data["k"].shape[1],
            4,
            4,
            data["q"].device,
            is_prefill,
            8,
            2,
            workspace_buffer=data["workspace"],
        )

    metadata = build_metadata([0, 5, 8])
    plans_before = len(qsa_nvfp4_ops._primts_plans)

    def run():
        qsa_nvfp4_ops.qsa_nvfp4_primts_attention(
            data["q"],
            data["k"],
            data["v"],
            data["blocks"],
            data["table"],
            data["token_to_req"],
            data["positions"],
            metadata,
            4,
            is_prefill,
            out,
            data["gate"],
        )

    run()
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )
    if is_prefill:
        prefills_after = len(qsa_nvfp4_ops._primts_prefill_plans)
        misses = qsa_nvfp4_ops.qsa_nvfp4_workspace_size.cache_info().misses
        for _ in range(128):
            metadata = build_metadata([0, 5, 8])
            run()
            assert metadata._qo_indptr is None
        assert len(qsa_nvfp4_ops._primts_prefill_plans) == prefills_after
        assert qsa_nvfp4_ops.qsa_nvfp4_workspace_size.cache_info().misses == misses
        # Different layer bindings must obey the prefill limit without evicting decode.
        for _ in range(4):
            data["k"] = data["k"].clone()
            run()
        assert len(qsa_nvfp4_ops._primts_prefill_plans) <= metadata.prefill_plan_limit
        assert len(qsa_nvfp4_ops._primts_plans) == plans_before
        retained = set(qsa_nvfp4_ops._primts_prefill_plans)
        metadata = build_metadata([0, 5, 8])
        metadata.cache_group = ("other-cache-group",)
        for _ in range(4):
            data["k"] = data["k"].clone()
            run()
        assert retained <= qsa_nvfp4_ops._primts_prefill_plans.keys()
        assert (
            sum(
                key[0] == metadata.cache_group
                for key in qsa_nvfp4_ops._primts_prefill_plans
            )
            <= metadata.prefill_plan_limit
        )
        data["q"].mul_(0.5)
        data["gate"].neg_()
        run()
        torch.testing.assert_close(
            out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
        )
        return
    plans_after = len(qsa_nvfp4_ops._primts_plans)
    for _ in range(128):
        metadata = build_metadata([0, 5, 8])
        run()
        assert metadata._qo_indptr is None
    assert len(qsa_nvfp4_ops._primts_plans) == plans_after
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    data["q"].mul_(0.5)
    data["gate"].neg_()
    graph.replay()
    replayed = out.clone()
    run()
    torch.testing.assert_close(replayed, out, rtol=0, atol=0)
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )

    # Same number of rows, but different request boundaries and ownership.
    data["token_to_req"].copy_(
        torch.tensor([0] * 4 + [1] * 4, device="cuda", dtype=torch.int32)
    )
    metadata = build_metadata([0, 4, 8])
    run()
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )


@requires_qsa_kernels
@requires_triton_nvfp4_kernel
@pytest.mark.parametrize("num_rows", [1, 8, 64, 256])
def test_qsa_nvfp4_triton_correctness(num_rows):
    """The Triton NVFP4 kernel matches dense attention over the dequantized
    cache, split-K and single-split, with padded selections and a trailing
    CUDA-graph padding row that must leave the output untouched."""
    gen = torch.Generator(device="cuda").manual_seed(29)
    num_pages, block_topk = 64, 64
    backing = torch.empty(num_pages, 2, 16, 288, device="cuda", dtype=torch.uint8)
    k, v = backing.transpose(1, 2).split(144, dim=-1)
    slots = torch.arange(num_pages * 16, device="cuda")
    for cache in (k, v):
        rows = torch.randn(
            slots.numel(), 2, 256, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        qsa_nvfp4_ops.qsa_store_nvfp4_cache(cache, slots, rows)
    table = torch.randperm(num_pages, device="cuda", generator=gen).int().view(2, 32)
    token_to_req = torch.arange(num_rows, device="cuda", dtype=torch.int32) % 2
    positions = torch.randint(300, 512, (num_rows,), device="cuda", generator=gen)
    # Distinct visible blocks, valid entries first; row 0 is half padding.
    scores = torch.rand(num_rows, 128, device="cuda", generator=gen)
    visible = torch.arange(128, device="cuda") < ((positions + 1) // 4)[:, None]
    blocks = scores.masked_fill(~visible, -1).topk(block_topk).indices.int()
    blocks[0, block_topk // 2 :] = -1
    q, gate = torch.randn(
        2, num_rows, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    logical = _expand_qsa_indices_reference(
        blocks, positions, positions + 1, 4, 4 * block_topk
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        _dequantize_nvfp4(k),
        _dequantize_nvfp4(v),
        logical,
        table,
        token_to_req,
        256**-0.5,
    )
    expected = (expected.float() * torch.sigmoid(gate.float())).to(expected.dtype)

    # Append a CUDA-graph padding row that still maps to request 0 and reuses
    # row 0's selections; position -1 is what must keep it from writing.
    q = torch.cat([q, q[:1]])
    gate = torch.cat([gate, gate[:1]])
    blocks = torch.cat([blocks, blocks[:1]])
    token_to_req = torch.cat([token_to_req, token_to_req.new_zeros(1)])
    kernel_positions = torch.cat([positions, positions.new_tensor([-1])])
    sentinel = torch.full_like(q, 0.375)
    out = sentinel.clone()
    qsa_nvfp4_triton(
        q, k, v, blocks, table, token_to_req, kernel_positions, 4, out, gate
    )
    torch.testing.assert_close(out[:num_rows], expected, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out[num_rows:], sentinel[num_rows:], rtol=0, atol=0)


def _make_nvfp4_mtp(tmp_path, share_topk):
    from transformers import Qwen4ExpConfig

    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMultiTokenPredictor

    Qwen4ExpConfig(
        architectures=["Qwen4MoeForConditionalGeneration"],
        text_config={
            **_TINY_QSA_TEXT_CONFIG,
            "vocab_size": 128,
            "num_attention_heads": 4,
            "head_dim": 256,
            "indexer_budget": 16,
            "num_hidden_layers": 1,
            "layer_types": ["indexed_attention"],
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "hc_lowrank": 28,
            "ple_layer_ids": [],
            "mtp_num_hidden_layers": 1,
            "max_position_embeddings": 128,
            "rope_parameters": {"rope_type": "default", "partial_rotary_factor": 0.25},
        },
    ).save_pretrained(tmp_path)
    config = EngineArgs(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        language_model_only=True,
        dtype="bfloat16",
        kv_cache_dtype="nvfp4",
        block_size=16,
        load_format="dummy",
        max_model_len=128,
        max_num_seqs=8,
        max_num_batched_tokens=128,
        speculative_config={
            "method": "mtp",
            "num_speculative_tokens": 3,
            "index_share_for_mtp_iteration": share_topk,
        },
    ).create_engine_config()
    with set_current_vllm_config(config), torch.device("cuda"):
        mtp = Qwen4ExpMultiTokenPredictor(vllm_config=config, prefix="mtp")
    return config, mtp


@pytest.fixture
def nvfp4_owner(tmp_path, dist_init):
    if current_platform.get_device_capability() not in (
        (10, 0),
        (10, 3),
        (10, 7),
    ) and not current_platform.has_device_capability(110):
        pytest.skip("The QSA owner serves NVFP4 on SM100, SM103, SM107 or SM11x-12x")
    config, mtp = _make_nvfp4_mtp(tmp_path, False)
    return config, mtp.layers[0].self_attn


def _nvfp4_owner_runner(data, primts_metadata, seq_lens, is_prefill, out, nvfp4_owner):
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.common.qsa_indexer import QSAIndexerMetadata
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSANvidiaMetadata

    config, owner = nvfp4_owner
    rows = data["q"].shape[0]
    empty = torch.empty(0, dtype=torch.int32, device="cuda")
    compressed = QSAIndexerMetadata(
        block_table=data["table"],
        slot_mapping=empty,
        seq_lens=seq_lens,
        query_start_loc=empty,
        token_to_req=data["token_to_req"],
        logical_positions=data["positions"],
        visible_blocks=empty,
        k_work_metadata=empty,
        common_slot_mapping=empty,
        num_actual_tokens=rows,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=2,
        num_prefill_tokens=rows,
        max_query_len=5,
        decode_query_len=4,
        max_seq_len=34,
        storage_block_size=4,
        compress_ratio=4,
    )
    metadata = Qwen4ExpQSANvidiaMetadata(
        num_actual_tokens=rows,
        max_query_len=5,
        block_table=data["table"],
        slot_mapping=empty,
        num_decodes=0,
        num_decode_tokens=0,
        flashinfer_prefill=None,
        nvfp4_primts=primts_metadata,
        seq_lens=seq_lens,
    )

    def run():
        with set_forward_context(
            {owner.indexer.compressed_key_cache.prefix: compressed}, config
        ):
            owner.impl.forward(
                owner,
                data["q"],
                data["cache"],
                metadata,
                out,
                token_to_req=data["token_to_req"],
                use_prefill_config=is_prefill,
                output_gate=data["gate"],
                block_indices=data["blocks"],
                positions=data["positions"],
            )

    return run


@requires_qsa_kernels
@requires_triton_nvfp4
def test_qsa_nvfp4_triton_owner_correctness(nvfp4_reader_inputs, nvfp4_owner):
    """The owner layer serves NVFP4 KV on SM12x."""
    data = nvfp4_reader_inputs
    out = torch.empty_like(data["q"])
    seq_lens = torch.tensor([7, 34], device="cuda", dtype=torch.int32)
    _nvfp4_owner_runner(data, None, seq_lens, False, out, nvfp4_owner)()
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )


@requires_qsa_kernels
@requires_primts_nvfp4
@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("batch", ["normal", "padding", "dummy"])
def test_qsa_nvfp4_dirty_tail_and_padding(
    nvfp4_reader_inputs, nvfp4_owner, is_prefill, batch
):
    """Dirty partial KV blocks and inactive graph rows must stay finite."""
    data = nvfp4_reader_inputs
    active_rows = {"normal": 8, "padding": 5, "dummy": 0}[batch]
    offsets = {"normal": [0, 5, 8], "padding": [0, 5, 5], "dummy": [0, 0, 0]}[batch]
    lengths = {"normal": [7, 34], "padding": [7, 0], "dummy": [0, 0]}[batch]
    original = data["cache"].clone()
    data["cache"].fill_(0xFF)
    written = torch.zeros((6, 16), dtype=torch.bool, device="cuda")
    tail = torch.zeros_like(written)
    for req, length in enumerate(lengths):
        tokens = torch.arange(length, device="cuda")
        pages = data["table"][req, tokens // 16].long()
        written[pages, tokens % 16] = True
        tokens = torch.arange(length, (length + 3) // 4 * 4, device="cuda")
        tail[data["table"][req, tokens // 16].long(), tokens % 16] = True
    data["cache"].transpose(1, 2)[written] = original.transpose(1, 2)[written]
    data["positions"][active_rows:] = -1
    data["blocks"][active_rows:] = -1
    data["token_to_req"][active_rows:] = 0
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    metadata = qsa_nvfp4_ops.build_qsa_nvfp4_primts_metadata(
        offsets,
        4,
        2,
        256,
        16,
        48,
        4,
        4,
        data["q"].device,
        is_prefill,
        2,
        4,
        num_tokens=8,
        cache_group=("dirty-tail", batch, str(is_prefill)),
        workspace_buffer=data["workspace"],
    )
    if batch != "normal":
        assert metadata.group == 1 and metadata.routes == 8
    out = torch.empty_like(data["q"])

    run = _nvfp4_owner_runner(data, metadata, seq_lens, is_prefill, out, nvfp4_owner)

    def check():
        assert torch.isfinite(out).all()
        torch.testing.assert_close(
            out[:active_rows],
            _nvfp4_reader_reference(data, slice(0, active_rows)),
            atol=2e-2,
            rtol=2e-2,
        )
        assert torch.count_nonzero(out[active_rows:]) == 0
        assert torch.count_nonzero(data["cache"].transpose(1, 2)[tail]) == 0
        torch.testing.assert_close(
            data["cache"].transpose(1, 2)[written],
            original.transpose(1, 2)[written],
            rtol=0,
            atol=0,
        )

    run()
    check()
    if not is_prefill:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        data["cache"].transpose(1, 2)[tail] = 0xFF
        data["q"].mul_(0.5)
        graph.replay()
        replayed = out.clone()
        check()
        run()
        torch.testing.assert_close(out, replayed, rtol=0, atol=0)


@requires_qsa_kernels
@requires_primts_nvfp4
def test_qsa_nvfp4_grouped_graph_padding(nvfp4_reader_inputs, nvfp4_owner):
    """Replay a grouped graph after requests become padding, without new offsets."""
    data = nvfp4_reader_inputs
    device = data["q"].device
    metadata = qsa_nvfp4_ops.build_qsa_nvfp4_primts_metadata(
        [0, 5, 8],
        4,
        2,
        256,
        16,
        48,
        4,
        4,
        device,
        False,
        2,
        4,
        cache_group=("grouped-padding",),
        workspace_buffer=data["workspace"],
    )
    offsets = (0, 2, 4, 5, 7, 8)
    metadata = replace(
        metadata,
        group=2,
        routes=5,
        offsets=offsets,
        query_layout=offsets,
    )
    seq_lens = torch.tensor([7, 34], dtype=torch.int32, device=device)
    out = torch.empty_like(data["q"])

    run = _nvfp4_owner_runner(data, metadata, seq_lens, False, out, nvfp4_owner)

    run()
    torch.testing.assert_close(
        out,
        _nvfp4_reader_reference(data, slice(None)),
        atol=2e-2,
        rtol=2e-2,
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for active_rows in (5, 0):
        data["positions"][active_rows:] = -1
        data["blocks"][active_rows:] = -1
        seq_lens[1 if active_rows else 0 :] = 0
        graph.replay()
        assert torch.isfinite(out).all()
        assert torch.count_nonzero(out[active_rows:]) == 0
        torch.testing.assert_close(
            out[:active_rows],
            _nvfp4_reader_reference(data, slice(0, active_rows)),
            atol=2e-2,
            rtol=2e-2,
        )
        replayed = out.clone()
        run()
        torch.testing.assert_close(out, replayed, rtol=0, atol=0)


@requires_qsa_kernels
@requires_primts_nvfp4
@pytest.mark.parametrize("share_topk", [False, True])
def test_qsa_primts_mtp_reuses_compacted_selection(
    tmp_path, dist_init, nvfp4_reader_inputs, share_topk
):
    """MTP must compact and retain each selected block row's step-0 position."""
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSANvidiaMetadata
    from vllm.v1.attention.backend import CommonAttentionMetadata

    config, mtp = _make_nvfp4_mtp(tmp_path, share_topk)
    owner = mtp.layers[0].self_attn
    if not share_topk:
        assert owner.topk_positions_buffer is None
        return
    assert owner.topk_positions_buffer is not None
    data = nvfp4_reader_inputs
    offsets = torch.tensor([0, 5, 8], device="cuda", dtype=torch.int32)
    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    common = CommonAttentionMetadata(
        num_actual_tokens=8,
        num_reqs=2,
        max_query_len=5,
        query_start_loc=offsets,
        query_start_loc_cpu=offsets.cpu(),
        max_seq_len=34,
        seq_lens=data["positions"][[4, 7]] + 1,
        block_table_tensor=data["table"],
        slot_mapping=empty,
    )
    from vllm.v1.worker.workspace import (
        init_workspace_manager,
        is_workspace_manager_initialized,
        reset_workspace_manager,
    )

    was_init = is_workspace_manager_initialized()
    if not was_init:
        init_workspace_manager(torch.device("cuda"))
    try:
        builder = owner.get_attn_backend().get_builder_cls()(
            owner.get_kv_cache_config(config).spec,
            [owner.layer_name],
            config,
            torch.device("cuda"),
        )
        assert builder.eager_plan_limit == 2
        assert builder.prefill_plan_limit == 4
        metadata = builder.build(0, common)
    finally:
        if not was_init:
            reset_workspace_manager()
    assert metadata.nvfp4_primts is not None
    owner.topk_indices_buffer[:8].copy_(data["blocks"])
    owner.topk_positions_buffer[:8].copy_(data["positions"])
    out = torch.empty_like(data["q"])
    owner.impl.forward(
        owner,
        data["q"],
        data["cache"],
        metadata,
        out,
        token_to_req=data["token_to_req"],
        use_prefill_config=True,
        output_gate=data["gate"],
        block_indices=owner.topk_indices_buffer[:8],
        positions=owner.topk_positions_buffer[:8],
    )
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )
    keep = torch.tensor([7, 2, 5], device="cuda")
    mtp.compact_topk_indices(keep)
    mtp.set_skip_topk(True)
    torch.testing.assert_close(owner.topk_indices_buffer[:3], data["blocks"][keep])
    torch.testing.assert_close(owner.topk_positions_buffer[:3], data["positions"][keep])
    metadata = Qwen4ExpQSANvidiaMetadata(
        num_actual_tokens=3,
        max_query_len=1,
        block_table=data["table"],
        slot_mapping=empty,
        num_decodes=3,
        num_decode_tokens=3,
        flashinfer_prefill=None,
        seq_lens=common.seq_lens,
        nvfp4_primts=qsa_nvfp4_ops.build_qsa_nvfp4_primts_metadata(
            [0, 1, 2, 3],
            4,
            data["k"].shape[2],
            256,
            data["k"].shape[1],
            data["table"].shape[1] * data["k"].shape[1],
            4,
            4,
            data["q"].device,
            False,
            8,
            2,
            workspace_buffer=data["workspace"],
        ),
    )
    out = torch.empty_like(data["q"][keep])
    owner.impl.forward(
        owner,
        data["q"][keep],
        data["cache"],
        metadata,
        out,
        token_to_req=data["token_to_req"][keep],
        use_prefill_config=False,
        output_gate=data["gate"][keep],
        block_indices=owner.topk_indices_buffer[:3],
        positions=owner.topk_positions_buffer[:3],
    )
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, keep), atol=2e-2, rtol=2e-2
    )


@requires_qsa_metadata_kernels
def test_qsa_indexer_metadata_marks_cudagraph_padding_inert() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 1
    builder.reorder_batch_threshold = 4
    builder.is_circular_buffer = False
    builder.storage_block_size = 64
    builder.token_to_req_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 4, 8, 12, 12], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0] * 4 + [1] * 4 + [2] * 4 + [0] * 4, device=device)
    common = SimpleNamespace(
        num_actual_tokens=16,
        num_reqs=4,
        max_query_len=4,
        max_seq_len=68,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([68, 68, 68, 0], dtype=torch.int32, device=device),
        slot_mapping=torch.tensor(list(range(12)) + [-1] * 4, device=device),
        block_table_tensor=torch.empty((4, 0), dtype=torch.int32, device=device),
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)

    assert metadata.logical_positions.tolist() == [
        64,
        65,
        66,
        67,
        64,
        65,
        66,
        67,
        64,
        65,
        66,
        67,
        -1,
        -1,
        -1,
        -1,
    ]
    assert metadata.slot_mapping.tolist() == list(range(12)) + [-1] * 4
    assert metadata.visible_blocks.tolist() == [65, 66, 67, 68] * 3 + [0] * 4


@requires_qsa_metadata_kernels
def test_qsa_circular_buffer_metadata_keeps_only_each_requests_suffix() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = True
    builder.kv_cache_spec = SimpleNamespace(block_size=4)
    builder.storage_block_size = 4
    builder.token_to_req_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(16, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(16, dtype=torch.int32, device=device)
    builder.k_work_metadata_buffer = torch.empty(0, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 7, 13, 13], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0] * 7 + [1] * 6 + [0] * 3, device=device)
    block_table = torch.tensor([[1], [3], [2]], dtype=torch.int32, device=device)
    common = SimpleNamespace(
        num_actual_tokens=16,
        num_reqs=3,
        max_query_len=7,
        max_seq_len=11,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([9, 11, 0], dtype=torch.int32, device=device),
        slot_mapping=torch.full((16,), -1, dtype=torch.int64, device=device),
        block_table_tensor=block_table,
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)
    expected = [
        -1,
        -1,
        -1,
        5,
        6,
        7,
        4,
        -1,
        -1,
        15,
        12,
        13,
        14,
        -1,
        -1,
        -1,
    ]

    assert metadata.slot_mapping.tolist() == expected

    # A dummy batch puts every request on the null block, which owns no ring.
    block_table.zero_()
    assert builder.build(0, common).slot_mapping.tolist() == [-1] * 16


@pytest.mark.parametrize("chunk_start", list(range(8)))
def test_qsa_circular_buffer_survives_one_speculative_step(chunk_start: int) -> None:
    """A speculative step must not overwrite the open group's committed keys.

    The step stores every row it computes, drafts included, before acceptance
    is known, while the next step still reads the earlier members of the group
    being compressed from the ring. A ring sized at the compression ratio makes
    those rows alias, so a rejected draft silently replaces a committed key.
    """
    compress_ratio = 4
    num_spec = 3
    capacity = compress_ratio * -(-(compress_ratio + num_spec) // compress_ratio)
    query_len = num_spec + 1

    slots = qsa_common.circular_qsa_slot_mapping(
        torch.tensor([[1]], dtype=torch.int32),
        torch.zeros(query_len, dtype=torch.int32),
        torch.arange(chunk_start, chunk_start + query_len),
        capacity,
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
    )

    committed = torch.arange(chunk_start - chunk_start % compress_ratio, chunk_start)
    assert set((slots % capacity).tolist()).isdisjoint((committed % capacity).tolist())


def _qsa_key_cache(
    block_size: int, compress_ratio: int, **kwargs
) -> qsa_common.QSARawKeyCache:
    return qsa_common.QSARawKeyCache(
        head_size=64,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=block_size),
        prefix=f"raw.{block_size}.{compress_ratio}",
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={})
        ),
        compress_ratio=compress_ratio,
        **kwargs,
    )


def test_qsa_state_caches_adapt_the_unified_logical_layout() -> None:
    raw_cache = _qsa_key_cache(block_size=32, compress_ratio=4)
    compressed_cache = qsa_common.QSACompressedKeyCache(
        head_size=64,
        dtype=torch.bfloat16,
        cache_config=SimpleNamespace(block_size=32),
        prefix="compressed.bind",
        vllm_config=SimpleNamespace(
            compilation_config=SimpleNamespace(static_forward_context={})
        ),
        compress_ratio=4,
    )
    raw_view = torch.empty(2, 1, 8, 64, dtype=torch.bfloat16)
    compressed_view = torch.empty(2, 1, 8, 64, dtype=torch.bfloat16)

    raw_cache.bind_kv_cache(raw_view)
    compressed_cache.bind_kv_cache(compressed_view)

    assert raw_cache.kv_cache.shape == (2, 8, 1, 64)
    assert compressed_cache.kv_cache.shape == (2, 8, 1, 64)
    assert raw_cache.kv_cache.data_ptr() == raw_view.data_ptr()
    assert compressed_cache.kv_cache.data_ptr() == compressed_view.data_ptr()


def test_clearing_qsa_key_cache_releases_its_storage() -> None:
    """Profiling teardown clears `kv_cache`; no derived view may keep it alive."""
    raw_cache = _qsa_key_cache(
        block_size=32, compress_ratio=4, cache_rope_positions=True
    )
    kv = torch.zeros(2, 1, 8, raw_cache.head_size, dtype=torch.bfloat16)
    references_before_bind = torch._C._storage_Use_Count(kv.untyped_storage()._cdata)
    raw_cache.bind_kv_cache(kv)
    assert raw_cache.key_cache.shape[-1] == 64
    assert raw_cache.rope_position_cache is not None
    assert raw_cache.rope_position_cache.dtype == torch.int64

    clear_layer_kv_caches([raw_cache])

    references = torch._C._storage_Use_Count(kv.untyped_storage()._cdata)
    assert references == references_before_bind


@pytest.mark.parametrize(
    ("compress_ratio", "num_spec", "expected"),
    [(4, 0, 4), (4, 1, 8), (4, 3, 8), (4, 4, 8), (4, 5, 16), (2, 3, 8), (3, 2, 8)],
)
def test_qsa_ring_capacity_covers_one_speculative_step(
    compress_ratio: int, num_spec: int, expected: int, default_vllm_config: VllmConfig
) -> None:
    """The power-of-two ring covers the open group and every speculative row."""
    if num_spec:
        default_vllm_config.speculative_config = SpeculativeConfig(
            method="ngram", num_speculative_tokens=num_spec
        )
    raw = _qsa_key_cache(block_size=48, compress_ratio=compress_ratio)
    assert raw.get_kv_cache_config(default_vllm_config).spec.block_size == expected


def test_qsa_kv_cache_dtype_honors_skip_layers() -> None:
    """`--kv-cache-dtype-skip-layers` keeps the listed QSA layers unquantized.

    The MTP layer's own attention is the one that matters on Flash-Next: FP8
    there cuts draft acceptance at depth while the target layers stay FP8.
    """
    cache_config = SimpleNamespace(cache_dtype="fp8", kv_cache_dtype_skip_layers=["48"])
    assert qsa_kv_cache_dtype(cache_config, "mtp.layers.48.self_attn") == "auto"
    assert qsa_kv_cache_dtype(cache_config, "model.layers.47.self_attn") == "fp8"
    cache_config.kv_cache_dtype_skip_layers = []
    assert qsa_kv_cache_dtype(cache_config, "mtp.layers.48.self_attn") == "fp8"


@requires_qsa_metadata_kernels
def test_qsa_compressed_metadata_keeps_dummy_slots_inert() -> None:
    device = torch.device("cuda")
    builder = QSAIndexerMetadataBuilder.__new__(QSAIndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.reorder_batch_threshold = 1
    builder.is_circular_buffer = False
    builder.storage_block_size = 16
    builder.token_to_req_buffer = torch.empty(8, dtype=torch.int32, device=device)
    builder.slot_mapping_buffer = torch.empty(8, dtype=torch.int64, device=device)
    builder.logical_positions_buffer = torch.empty(8, dtype=torch.int64, device=device)
    builder.visible_blocks_buffer = torch.empty(8, dtype=torch.int32, device=device)
    # Simulate max_num_seqs exceeding the three live requests below.
    builder.request_capacity = 8
    builder.k_work_metadata_buffer = torch.empty(4, 2, dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, 3, 3, 8], dtype=torch.int32, device=device)
    token_to_req = torch.tensor(
        [0, 0, 0, 2, 2, 2, 2, 2], dtype=torch.int32, device=device
    )
    common = SimpleNamespace(
        num_actual_tokens=8,
        num_reqs=3,
        max_query_len=5,
        max_seq_len=12,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor([7, 0, 12], dtype=torch.int32, device=device),
        slot_mapping=torch.full((8,), -1, dtype=torch.int64, device=device),
        block_table_tensor=torch.zeros((3, 1), dtype=torch.int32, device=device),
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    metadata = builder.build(0, common)

    assert metadata.slot_mapping.tolist() == [-1] * 8
    assert metadata.visible_blocks.tolist() == [1, 1, 1, 2, 2, 2, 2, 3]
    assert metadata.k_work_metadata.tolist() == [[0, 0], [2, 0], [2, 1], [-1, -1]]


@requires_qsa_kernels
@pytest.mark.parametrize("kind", ["circular", "compressed", "uncompressed"])
def test_qsa_draft_decode_update_cuda_graph(kind: str) -> None:
    """Captured update_draft_decode_metadata() matches build() on new live inputs."""
    num_reqs = 8
    device = torch.device("cuda")
    spec = (
        AttentionSpec(
            block_size=8,
            num_kv_heads=1,
            head_size=128,
            head_size_v=0,
            dtype=torch.bfloat16,
        )
        if kind == "circular"
        else MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            tokens_per_state=4 if kind == "compressed" else 1,
        )
    )
    cfg = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64, max_num_seqs=16),
    )

    def new_builder() -> QSAIndexerMetadataBuilder:
        return QSAIndexerMetadataBuilder(spec, ["indexer"], cfg, device)  # type: ignore[arg-type]

    assert QSAIndexerMetadataBuilder.supports_draft_decode_metadata_update
    builder = new_builder()

    qsl = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    seq_lens = torch.empty(num_reqs, dtype=torch.int32, device=device)
    slots = torch.empty(num_reqs, dtype=torch.int64, device=device)
    block_table = torch.empty(num_reqs, 16, dtype=torch.int32, device=device)

    def make_common(live: int, base: int, unmap_req0: bool) -> CommonAttentionMetadata:
        """`live` real requests padded to `num_reqs`, written into the same buffers."""
        qsl_cpu = torch.arange(num_reqs + 1, dtype=torch.int32).clamp_max(live)
        qsl.copy_(qsl_cpu)
        pad = [0] * (num_reqs - live)
        seq_lens.copy_(torch.tensor([base + 37 * i for i in range(live)] + pad))
        live_slots = [1000 + 3 * i for i in range(live)]
        if unmap_req0:
            live_slots[0] = -1
        slots.copy_(torch.tensor(live_slots + [-1] * (num_reqs - live)))
        block_table.copy_(torch.randint(1, 1 << 12, block_table.shape))
        return CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=seq_lens,
            num_reqs=num_reqs,
            num_actual_tokens=num_reqs,
            max_query_len=1,
            max_seq_len=1024,  # The decode-only update leaves it unchanged.
            block_table_tensor=block_table,
            slot_mapping=slots,
        )

    metadata = builder.build(0, make_common(num_reqs, 128, False))
    builder.update_draft_decode_metadata(metadata)  # Compile before capture.
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        builder.update_draft_decode_metadata(metadata)

    fields = [f.name for f in dataclasses.fields(metadata)]
    # Outputs the replay must rewrite; uncompressed slot_mapping aliases the input.
    outputs = ["token_to_req", "logical_positions", "visible_blocks", "k_work_metadata"]
    if kind != "uncompressed":
        outputs.append("slot_mapping")
    for live, base, unmap_req0 in ((5, 200, True), (5, 204, False), (8, 208, False)):
        common = make_common(live, base, unmap_req0)
        for name in outputs:
            getattr(metadata, name).fill_(1 << 20)
        graph.replay()
        torch.accelerator.synchronize()
        expected = new_builder().build(0, common)
        for name in fields:
            actual, want = getattr(metadata, name), getattr(expected, name)
            if isinstance(want, torch.Tensor):
                assert torch.equal(actual, want), name
            else:
                assert actual == want, name


@requires_qsa_kernels
def test_qsa_mixed_full_graph_metadata_reuses_buffers() -> None:
    """Runtime metadata builds keep the buffers captured by a mixed FULL graph."""
    num_tokens, num_reqs = 8, 4
    device = torch.device("cuda")
    spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    cfg = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=num_tokens, max_num_seqs=num_reqs
        ),
    )
    builder = QSAIndexerMetadataBuilder(spec, ["indexer"], cfg, device)
    qsl = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    seq_lens = torch.empty(num_reqs, dtype=torch.int32, device=device)
    slots = torch.empty(num_tokens, dtype=torch.int64, device=device)
    block_table = torch.empty((num_reqs, 8), dtype=torch.int32, device=device)

    def make_common(q_lens: list[int], context_lens: list[int]):
        qsl_cpu = torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32)
        qsl.copy_(qsl_cpu)
        live = sum(q_lens)
        seq_lens.copy_(torch.tensor(context_lens, dtype=torch.int32))
        slots.copy_(
            torch.tensor([100 + i for i in range(live)] + [-1] * (num_tokens - live))
        )
        block_table.copy_(torch.randint(1, 1 << 12, block_table.shape))
        return CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            seq_lens=seq_lens,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=num_tokens,
            max_seq_len=64,
            block_table_tensor=block_table,
            slot_mapping=slots,
            is_mixed_full_cudagraph=True,
        )

    capture = make_common([1, 2, 3, 2], [8, 12, 16, 20])
    metadata = builder.build_for_cudagraph_capture(capture)
    fields = [
        "token_to_req",
        "logical_positions",
        "visible_blocks",
        "slot_mapping",
        "k_work_metadata",
    ]
    pointers = {name: getattr(metadata, name).data_ptr() for name in fields}

    for q_lens, context_lens in (
        ([1, 1, 2, 0], [8, 12, 16, 0]),
        ([2, 2, 4, 0], [8, 12, 20, 0]),
        ([4, 0, 0, 4], [8, 0, 0, 20]),
    ):
        common = make_common(q_lens, context_lens)
        updated = builder.build(0, common)
        live = sum(q_lens)
        assert updated.is_mixed_full_cudagraph
        assert updated.num_actual_tokens == num_tokens
        assert updated.num_prefills == sum(length > 0 for length in q_lens)
        assert updated.num_prefill_tokens == live
        assert updated.num_decodes == updated.num_decode_tokens == 0
        assert updated.decode_query_len == 0
        assert (updated.token_to_req[live:] == 0).all()
        assert (updated.logical_positions[live:] == -1).all()
        assert (updated.visible_blocks[live:] == 0).all()
        assert (updated.slot_mapping[live:] == -1).all()
        assert {name: getattr(updated, name).data_ptr() for name in fields} == pointers
        expected = QSAIndexerMetadataBuilder(spec, ["expected"], cfg, device).build(
            0, common
        )
        for name in fields:
            assert torch.equal(getattr(updated, name), getattr(expected, name)), name


@requires_qsa_kernels
def test_qsa_mixed_prefill_decode_indexer_cuda_graph() -> None:
    """Captured prefill selection replays changing mixed compositions and padding."""
    num_tokens, num_reqs = 8, 4
    compress_ratio, token_topk, block_topk = 4, 2048, 512
    max_seq_len = 2048
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(41)
    q = torch.randn(8, 4, 128, dtype=torch.bfloat16, device=device, generator=gen)
    k_cache = torch.randn(
        256, 16, 1, 128, dtype=torch.bfloat16, device=device, generator=gen
    )
    block_table = torch.randperm(256, device=device, generator=gen).int().view(4, 64)
    qsl = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    visible = torch.empty(num_tokens, dtype=torch.int32, device=device)
    out = torch.empty(num_tokens, block_topk, dtype=torch.int32, device=device)

    def fill(q_lens: list[int], seq_lens: list[int]) -> int:
        q.copy_(torch.randn(q.shape, dtype=q.dtype, device=device, generator=gen))
        qsl.copy_(torch.tensor([0, *itertools.accumulate(q_lens)], dtype=torch.int32))
        positions: list[int] = []
        for q_len, seq_len in zip(q_lens, seq_lens):
            positions.extend(range(seq_len - q_len, seq_len))
        live = len(positions)
        visible.copy_(
            torch.tensor(
                [(position + 1) // compress_ratio for position in positions]
                + [0] * (num_tokens - live),
                dtype=torch.int32,
            )
        )
        return live

    def select(dst: torch.Tensor) -> None:
        qsa_indexer_ops.qsa_select_paged_prefill(
            q,
            k_cache,
            block_table,
            qsl,
            visible,
            token_topk,
            compress_ratio,
            num_tokens,
            dst,
            max_seq_len,
        )

    qsa_indexer_ops.init_gvr2(num_tokens)
    capture_stream = torch.cuda.Stream()
    with torch.cuda.stream(capture_stream):
        fill([1, 2, 3, 2], [800, 1200, 1600, 2000])
        select(out)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        select(out)

    for q_lens, seq_lens in (
        ([1, 1, 2, 0], [800, 1200, 1600, 0]),
        ([2, 2, 4, 0], [800, 1200, 2000, 0]),
        ([4, 0, 0, 4], [800, 0, 0, 2000]),
    ):
        live = fill(q_lens, seq_lens)
        expected = torch.empty_like(out)
        select(expected)
        out.fill_(1 << 20)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(out, expected)
        if live < num_tokens:
            assert (out[live:] == -1).all()
            q[live:].mul_(100)
            graph.replay()
            torch.accelerator.synchronize()
            assert torch.equal(out, expected)


@requires_qsa_kernels
def test_qsa_mixed_prefill_decode_attention_cuda_graph() -> None:
    """Captured split-K attention replays mixed rows without eager fallback."""
    num_tokens, num_reqs = 8, 4
    compress_ratio, block_topk = 4, 16
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(43)
    q = torch.randn(8, 4, 128, dtype=torch.bfloat16, device=device, generator=gen)
    gate = torch.randn(q.shape, dtype=q.dtype, device=device, generator=gen)
    kv_cache = torch.randn(
        64, 2, 16, 256, dtype=torch.bfloat16, device=device, generator=gen
    )
    block_table = torch.randperm(64, device=device, generator=gen).int().view(4, 16)
    indices = torch.empty(num_tokens, block_topk, dtype=torch.int32, device=device)
    positions = torch.empty(num_tokens, dtype=torch.int64, device=device)
    token_to_req = torch.empty(num_tokens, dtype=torch.int32, device=device)
    seq_lens = torch.empty(num_reqs, dtype=torch.int32, device=device)
    metadata = Qwen4ExpQSANvidiaMetadata(
        num_actual_tokens=num_tokens,
        max_query_len=num_tokens,
        block_table=block_table,
        slot_mapping=torch.full((num_tokens,), -1, dtype=torch.int64, device=device),
        num_decodes=0,
        num_decode_tokens=0,
        flashinfer_prefill=None,
        seq_lens=seq_lens,
        is_mixed_full_cudagraph=True,
    )
    layer = SimpleNamespace(
        indexer=SimpleNamespace(compress_ratio=compress_ratio),
        q_dtype=torch.bfloat16,
        _k_scale_float=1.0,
        _v_scale_float=1.0,
    )
    impl = qsa.Qwen4ExpQSAImpl(
        num_heads=4,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        kv_cache_dtype="bfloat16",
    )
    out = torch.empty_like(q)

    def fill(q_lens: list[int], context_lens: list[int]) -> int:
        q.copy_(torch.randn(q.shape, dtype=q.dtype, device=device, generator=gen))
        gate.copy_(
            torch.randn(gate.shape, dtype=gate.dtype, device=device, generator=gen)
        )
        seq_lens.copy_(torch.tensor(context_lens, dtype=torch.int32))
        pos: list[int] = []
        owners: list[int] = []
        selected: list[list[int]] = []
        for req, (q_len, seq_len) in enumerate(zip(q_lens, context_lens)):
            for position in range(seq_len - q_len, seq_len):
                pos.append(position)
                owners.append(req)
                visible = min((position + 1) // compress_ratio, block_topk)
                selected.append([*range(visible), *([-1] * (block_topk - visible))])
        live = len(pos)
        positions.copy_(
            torch.tensor(pos + [-1] * (num_tokens - live), dtype=torch.int64)
        )
        token_to_req.copy_(
            torch.tensor(owners + [0] * (num_tokens - live), dtype=torch.int32)
        )
        indices.copy_(torch.tensor(selected + [[0] * block_topk] * (num_tokens - live)))
        return live

    def attend(dst: torch.Tensor) -> None:
        impl.forward(
            layer,
            q,
            kv_cache,
            metadata,
            dst,
            token_to_req=token_to_req,
            use_prefill_config=True,
            output_gate=gate,
            block_indices=indices,
            positions=positions,
            use_mixed_full_graph=True,
        )

    fill([1, 2, 3, 2], [8, 12, 16, 20])
    attend(out)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend(out)

    for q_lens, context_lens in (
        ([1, 1, 2, 0], [8, 12, 16, 0]),
        ([2, 2, 4, 0], [8, 12, 20, 0]),
        ([4, 0, 0, 4], [8, 0, 0, 20]),
    ):
        live = fill(q_lens, context_lens)
        sentinel = torch.full_like(out, 0.375)
        expected = sentinel.clone()
        attend(expected)
        torch.testing.assert_close(expected[live:], sentinel[live:], rtol=0, atol=0)
        out.copy_(sentinel)
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(out[:live], expected[:live], rtol=0, atol=0)
        torch.testing.assert_close(out[live:], sentinel[live:], rtol=0, atol=0)
        if live < num_tokens:
            q[live:].mul_(100)
            gate[live:].neg_()
            graph.replay()
            torch.accelerator.synchronize()
            torch.testing.assert_close(out[live:], sentinel[live:], rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.usefixtures("default_vllm_config")
def test_qsa_unfused_cache_update_ignores_padded_qk() -> None:
    """Padded projected Q/K rows must not affect either indexer cache."""
    from vllm.model_executor.layers.rotary_embedding import get_rope

    device = torch.device("cuda")
    # Five tokens complete one compressed group and retain four keys in the ring.
    raw_metadata = SimpleNamespace(
        num_actual_tokens=5,
        slot_mapping=torch.tensor([-1, 1, 2, 3, 0], device=device),
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        token_to_req=torch.zeros(5, dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 5], dtype=torch.int32, device=device),
        logical_positions=torch.arange(5, device=device),
    )
    compressed_metadata = SimpleNamespace(
        slot_mapping=torch.tensor([-1, -1, -1, 0, -1], device=device),
    )
    with torch.device(device):
        rope = get_rope(
            head_size=128,
            max_position=32,
            rope_parameters={"rope_type": "default", "partial_rotary_factor": 0.5},
            dtype=torch.bfloat16,
        )
    raw_cache = torch.zeros((1, 4, 1, 64), dtype=torch.bfloat16, device=device)
    compressed_cache = torch.zeros((1, 2, 1, 64), dtype=torch.bfloat16, device=device)
    norm = GemmaRMSNorm(64).to(device=device, dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        _metadata=lambda: (raw_metadata, compressed_metadata),
        skip_topk=True,
        index_kv_heads=1,
        index_n_heads=1,
        index_head_dim=64,
        indexer_dtype=torch.bfloat16,
        q_layernorm=norm,
        k_layernorm=norm,
        rotary_emb=rope,
        compress_ratio=4,
        raw_key_cache=SimpleNamespace(
            kv_cache=raw_cache, key_cache=raw_cache, rope_position_cache=None
        ),
        compressed_key_cache=SimpleNamespace(kv_cache=compressed_cache),
    )
    keys = torch.arange(1, 6, dtype=torch.bfloat16, device=device)[:, None].expand(
        5, 64
    )
    padded_keys = torch.full((8, 64), torch.nan, dtype=torch.bfloat16, device=device)
    padded_keys[:5].copy_(keys)
    qsa_indexer.QSAIndexer.forward(
        indexer,
        torch.cat((torch.ones_like(padded_keys), padded_keys), dim=-1),
        torch.zeros(8, dtype=torch.long, device=device),
        torch.full((5, 1), -1, dtype=torch.int32, device=device),
        attn=SimpleNamespace(use_fused_qsa_prepare=False),
    )
    torch.testing.assert_close(raw_cache[0, :, 0], keys[[4, 1, 2, 3]])
    expected_compressed = torch.zeros_like(compressed_cache)
    expected_compressed[0, 0] = 1
    torch.testing.assert_close(compressed_cache, expected_compressed)


@requires_qsa_metadata_kernels
@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize("num_reqs", [2, 3, 4, 7, 8, 9])
def test_qsa_triton_metadata_matches_pytorch(
    compress_ratio: int, num_reqs: int
) -> None:
    device = torch.device("cuda")
    num_tokens = 8
    query_start_loc = torch.tensor(
        [0, 3, *([3] * (num_reqs - 2)), 8], dtype=torch.int32, device=device
    )
    token_to_req = torch.tensor(
        [0, 0, 0, *([num_reqs - 1] * 5)],
        dtype=torch.int32,
        device=device,
    )
    block_table_rows = torch.tensor(
        [
            [4, -1, 8, -1, 12, -1],
            [1, -1, 2, -1, 3, -1],
            [7, -1, 9, -1, 11, -1],
        ],
        dtype=torch.int32,
        device=device,
    )
    block_table_storage = block_table_rows[
        torch.arange(num_reqs, device=device) % block_table_rows.shape[0]
    ]
    seq_lens = torch.zeros(num_reqs, dtype=torch.int32, device=device)
    seq_lens[0] = 10
    seq_lens[-1] = 20
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=seq_lens,
        slot_mapping=torch.tensor(
            [0, 1, -1, 3, 4, -1, -1, -1], dtype=torch.int64, device=device
        ),
        block_table_tensor=block_table_storage[:, ::2],
        token_to_req_indices=lambda buffer: buffer.copy_(token_to_req),
    )

    def make_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
        )

    max_num_work = (
        (num_tokens + (compress_ratio - 1) * num_reqs) // compress_ratio
        if compress_ratio != 1
        else 0
    )
    actual_k_work = (
        torch.empty(max_num_work, 2, dtype=torch.int32, device=device)
        if max_num_work
        else None
    )
    actual_buffers = make_buffers()
    actual = qsa_common.build_qsa_metadata_triton(
        common,
        *actual_buffers,
        storage_block_size=2,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=actual_k_work,
        request_capacity=num_reqs,
    )

    expected_k_work = (
        torch.empty_like(actual_k_work) if actual_k_work is not None else None
    )
    expected_buffers = make_buffers()
    expected = qsa_common._build_qsa_metadata_torch(
        common,
        *expected_buffers,
        storage_block_size=2,
        compress_ratio=compress_ratio,
        k_work_metadata_buffer=expected_k_work,
        request_capacity=num_reqs,
    )

    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    if actual_k_work is not None:
        torch.testing.assert_close(actual_k_work, expected_k_work)


@requires_qsa_metadata_kernels
def test_qsa_fused_metadata_matches_pytorch_for_large_padded_prefill() -> None:
    device = torch.device("cuda")
    num_mapped_tokens = 4096
    num_tokens = 4224
    query_start_loc = torch.tensor(
        [0, num_mapped_tokens], dtype=torch.int32, device=device
    )
    common = SimpleNamespace(
        num_actual_tokens=num_tokens,
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc.cpu(),
        seq_lens=torch.tensor(
            [num_mapped_tokens + 32], dtype=torch.int32, device=device
        ),
        block_table_tensor=torch.arange(256, dtype=torch.int32, device=device)[None],
        slot_mapping=torch.tensor(
            [0] * num_mapped_tokens + [-1] * (num_tokens - num_mapped_tokens),
            dtype=torch.int64,
            device=device,
        ),
        token_to_req_indices=lambda buffer: buffer.zero_(),
    )

    def make_buffers() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
            torch.empty(num_tokens, dtype=torch.int32, device=device),
            torch.empty(num_tokens, dtype=torch.int64, device=device),
        )

    max_num_work = (num_tokens + 3) // 4
    actual_k_work = torch.empty(max_num_work, 2, dtype=torch.int32, device=device)
    expected_k_work = torch.empty_like(actual_k_work)
    actual = qsa_common.build_qsa_metadata_triton(
        common,
        *make_buffers(),
        storage_block_size=8,
        compress_ratio=4,
        k_work_metadata_buffer=actual_k_work,
    )
    expected = qsa_common._build_qsa_metadata_torch(
        common,
        *make_buffers(),
        storage_block_size=8,
        compress_ratio=4,
        k_work_metadata_buffer=expected_k_work,
    )

    for actual_tensor, expected_tensor in zip(actual, expected):
        torch.testing.assert_close(actual_tensor, expected_tensor)
    torch.testing.assert_close(actual_k_work, expected_k_work)


@requires_qsa_kernels
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_qsa_sparse_attention_warmup_covers_different_cache_pools(fp8: bool) -> None:
    """Host and device pool sizes must reuse the warmed logical-index kernel."""
    from vllm.triton_utils import triton

    if fp8 and not current_platform.has_device_capability(89):
        pytest.skip("Native FP8 pointers require sm_89 or newer")

    torch.manual_seed(7)
    q = torch.randn(4, 24, 64, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(q)
    cache = torch.randn(17, 16, 2, 128, device="cuda", dtype=torch.bfloat16)
    if fp8:
        q = q.to(torch.float8_e4m3fn)
        cache_fp8 = cache.to(torch.float8_e4m3fn)
        warmup_cache = cache_fp8.view(torch.uint8).transpose(1, 2)
        k_cache, v_cache = cache_fp8.split(64, dim=-1)
        k_scale, v_scale = 0.5, 2.0
    else:
        warmup_cache = cache.transpose(1, 2)
        k_cache, v_cache = cache.split(64, dim=-1)
        k_scale, v_scale = 1.0, 1.0
    # Slice at row 1 to also cover offset views of Q/out/gate.
    q_view = q[1:]
    gate_view = gate[1:]
    block_table = torch.zeros(2, 1, device="cuda", dtype=torch.int32)
    requests = torch.tensor([0, 1, 1], device="cuda", dtype=torch.int32)
    block_ids = torch.full((3, 8), -1, device="cuda", dtype=torch.int32)
    block_ids[:, :4] = torch.arange(4, device="cuda", dtype=torch.int32)
    positions = torch.full((3,), 15, device="cuda", dtype=torch.int64)
    expanded = torch.full((3, 35), -1, device="cuda", dtype=torch.int32)
    expanded[:, :16] = torch.arange(16, device="cuda", dtype=torch.int32)
    expected = _qsa_sparse_paged_attention_reference(
        q_view,
        k_cache,
        v_cache,
        expanded,
        block_table,
        requests,
        64**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(gate_view)

    qsa_ops.warmup_qsa_sparse_paged_attention(
        warmup_cache,
        block_table,
        num_query_heads=24,
        block_topk=8,
        compress_ratio=4,
    )

    def fail_compile(**kwargs):
        pytest.fail(f"QSA compiled after warmup: {kwargs.get('fn')}")

    # Restore Triton's compilation observer after checking the runtime calls.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(triton.knobs.runtime, "jit_post_compile_hook", fail_compile)
        for num_blocks in (16, 1, 17):
            out_buf = torch.empty(4, 24, 64, device="cuda", dtype=torch.bfloat16)
            actual = qsa_ops.qsa_sparse_paged_attention(
                q_view,
                k_cache[:num_blocks],
                v_cache[:num_blocks],
                block_ids,
                block_table,
                requests,
                use_prefill_config=True,
                out=out_buf[1:],
                k_scale=k_scale if fp8 else None,
                v_scale=v_scale if fp8 else None,
                output_gate=gate_view,
                positions=positions,
                compress_ratio=4,
            )
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.parametrize(
    ("decode_query_len", "num_requests"),
    [
        (1, 2),
        (2, 2),
        (3, 2),
        (4, 2),
        (4, 33),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_decode_selection_correctness(
    decode_query_len: int, num_requests: int, dtype: torch.dtype
) -> None:
    torch.manual_seed(1)
    heads, head_dim = 4, 128
    rows = num_requests * decode_query_len
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16).to(
        dtype
    )
    page_size, pages_per_request, max_sequence_length = (
        (16, 40, 2560) if num_requests > 32 else (4, 20, 320)
    )
    num_pages = num_requests * pages_per_request
    cache = torch.randn(
        num_pages,
        page_size,
        1,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    ).to(dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        num_requests, pages_per_request
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(num_requests, device="cuda", dtype=torch.int32),
        decode_query_len,
    )
    sequence_lengths = max_sequence_length - 4 * (
        torch.arange(num_requests, device="cuda", dtype=torch.int32) % 8
    )
    query_positions = torch.cat(
        [
            torch.arange(
                length - decode_query_len,
                length,
                device="cuda",
                dtype=torch.int32,
            )
            for length in sequence_lengths.tolist()
        ]
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // 4,
        sequence_lengths.index_select(0, token_to_req.long()) // 4,
    )

    token_topk, compress_ratio = 2048, 4
    actual = torch.empty(
        (rows, token_topk // compress_ratio), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.qsa_select_paged_decode(
        q,
        cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        actual,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )

    if dtype == torch.float8_e4m3fn:
        # fp8 logits tie at the top-k boundary more often than bf16, so index
        # identity is not stable; compare the selected value multisets.
        # SM90 wgmma accumulates fp8 in reduced precision (~3e-4 abs
        # observed); SM100 tcgen05 is exact fp32.
        rtol = atol = 1e-3 if current_platform.is_device_capability(90) else None
        logits = _qsa_mqa_paged_reference(
            q, cache, page_table, token_to_req, visible_blocks
        )
        for row in range(rows):
            selected = actual[row][actual[row] >= 0]
            wanted = expected[row][expected[row] >= 0]
            assert selected.numel() == wanted.numel()
            torch.testing.assert_close(
                logits[row, selected.long()].sort().values,
                logits[row, wanted.long()].sort().values,
                rtol=rtol,
                atol=atol,
            )
        return

    torch.testing.assert_close(actual.sort().values, expected.sort().values)


@requires_qsa_kernels
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("seq_len_slack", [0, 1792])
@pytest.mark.parametrize("force_chunk", [False, True])
@pytest.mark.parametrize(
    ("query_lens", "sequence_lens"),
    [
        ([3, 33], [5120, 4224]),
        ([1030, 64], [5120, 4224]),
        ([1030, 64], [140_000, 139_264]),
    ],
    ids=["small-chunk", "large-chunk", "large-chunk-wide"],
)
def test_qsa_prefill_selection_correctness(
    monkeypatch: pytest.MonkeyPatch,
    seq_len_slack: int,
    force_chunk: bool,
    dtype: torch.dtype,
    query_lens: list[int],
    sequence_lens: list[int],
) -> None:
    # page_size=24 (does not divide the 64-aligned clipped width) and an
    # oversized page table, so the clipped logits width comes from
    # max_seq_len, not page geometry. seq_len_slack > 0 simulates the
    # spec-decode case where the bound is an over-estimate. force_chunk
    # drives the logits budget to one row per chunk. large-chunk-wide
    # covers gvr_2's streaming prefill engine on SM100.
    if force_chunk:
        monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "0")
    torch.manual_seed(2)
    rows, heads, head_dim = sum(query_lens), 4, 128
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16).to(
        dtype
    )
    pages_per_request = max(64, -(-max(sequence_lens) // (4 * 24)) + 1)
    num_pages = len(query_lens) * pages_per_request
    cache = torch.randn(
        num_pages, 24, 1, head_dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        len(query_lens), -1
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(len(query_lens), device="cuda", dtype=torch.int32),
        torch.tensor(query_lens, device="cuda"),
    )
    query_start_loc = torch.tensor(
        [0, *itertools.accumulate(query_lens)], device="cuda", dtype=torch.int32
    )
    sequence_lengths = torch.tensor(sequence_lens, device="cuda", dtype=torch.int32)
    query_positions = torch.cat(
        [
            torch.arange(length - query_len, length, device="cuda", dtype=torch.int32)
            for query_len, length in zip(
                query_lens, sequence_lengths.tolist(), strict=True
            )
        ]
    )
    token_topk, compress_ratio = 2048, 4
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // compress_ratio,
    )

    actual = torch.empty(
        (rows, token_topk // compress_ratio), device="cuda", dtype=torch.int32
    )
    qsa_indexer_ops.init_gvr2(rows)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        query_start_loc,
        visible_blocks,
        token_topk,
        compress_ratio,
        max(query_lens),
        actual,
        max_seq_len=sequence_lengths.max().item() + seq_len_slack,
    )
    expected = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )

    if dtype == torch.float8_e4m3fn:
        # fp8 logits tie at the top-k boundary more often than bf16, so index
        # identity is not stable; compare the selected value multisets.
        # SM90 wgmma accumulates fp8 in reduced precision (~3e-4 abs
        # observed); SM100 tcgen05 is exact fp32.
        rtol = atol = 1e-3 if current_platform.is_device_capability(90) else None
        logits = _qsa_mqa_paged_reference(
            q, cache, page_table, token_to_req, visible_blocks
        )
        for row in range(rows):
            selected = actual[row][actual[row] >= 0]
            wanted = expected[row][expected[row] >= 0]
            assert selected.numel() == wanted.numel()
            torch.testing.assert_close(
                logits[row, selected.long()].sort().values,
                logits[row, wanted.long()].sort().values,
                rtol=rtol,
                atol=atol,
            )
        return

    torch.testing.assert_close(actual.sort().values, expected.sort().values)


@requires_qsa_kernels
def test_qsa_block_expansion_correctness() -> None:
    blocks = torch.tensor([[0, -1], [1, 0]], device="cuda", dtype=torch.int32)
    query_positions = torch.tensor([5, 10], device="cuda")
    sequence_lengths = torch.tensor([6, 11], device="cuda")
    # Row 0: 1 visible block + 2 tail; row 1: 2 blocks + 3 tail.
    actual = torch.empty((2, 11), device="cuda", dtype=torch.int32)
    qsa_nvfp4_ops.expand_qsa_block_indices(
        blocks,
        query_positions,
        compress_ratio=4,
        out=actual,
    )
    expected = _expand_qsa_indices_reference(
        blocks,
        query_positions,
        sequence_lengths,
        compress_ratio=4,
        token_topk=8,
    )

    torch.testing.assert_close(actual, expected)


@requires_qsa_kernels
@pytest.mark.parametrize(
    (
        "num_rows",
        "num_query_heads",
        "num_kv_heads",
        "page_size",
        "use_prefill_config",
        "num_requests",
        "kv",
    ),
    [
        # Production page sizes from hybrid-cache block alignment: 784/800
        # at TP4 and 1568/1600 at TP1/TP2 (no-MTP / MTP num_spec=3). Head
        # splits are per-rank TP1/TP2/TP4; the largest batch runs both
        # use_prefill_config variants.
        pytest.param(1, 24, 2, 1600, True, 2, "bf16", id="tp1_r1"),
        pytest.param(16, 12, 1, 1600, True, 3, "bf16", id="tp2_r16"),
        pytest.param(32, 6, 1, 800, True, 5, "bf16", id="tp4_r32"),
        pytest.param(128, 24, 2, 1568, True, 7, "bf16", id="tp1_r128"),
        pytest.param(257, 6, 1, 800, True, 13, "bf16", id="tp4_r257"),
        pytest.param(513, 6, 1, 784, True, 17, "bf16", id="tp4_r513"),
        pytest.param(700, 6, 1, 800, True, 23, "bf16", id="tp4_r700"),
        pytest.param(1024, 24, 2, 1600, True, 33, "bf16", id="tp1_r1024"),
        pytest.param(2048, 24, 2, 1600, True, 63, "bf16", id="tp1_r2048_prefill"),
        pytest.param(2048, 24, 2, 1600, False, 63, "bf16", id="tp1_r2048_uniform"),
        # fp8_e4m3 K/V caches on the TP1 head split.
        pytest.param(1, 24, 2, 1600, True, 2, "fp8", id="tp1_r1_fp8"),
        pytest.param(128, 24, 2, 1568, True, 7, "fp8", id="tp1_r128_fp8"),
        pytest.param(2048, 24, 2, 1600, True, 63, "fp8", id="tp1_r2048_prefill_fp8"),
        pytest.param(2048, 24, 2, 1600, False, 63, "fp8", id="tp1_r2048_uniform_fp8"),
        # Large-magnitude Q (|Q| ~ 19, like RMS-normalized Q) and a few
        # dominant keys (peaky softmax).
        pytest.param(32, 6, 1, 800, True, 5, "fp8_hard", id="tp4_r32_fp8_hard"),
        pytest.param(128, 24, 2, 1568, True, 7, "fp8_hard", id="tp1_r128_fp8_hard"),
    ],
)
def test_qsa_sparse_paged_attention_correctness(
    num_rows: int,
    num_query_heads: int,
    num_kv_heads: int,
    page_size: int,
    use_prefill_config: bool,
    num_requests: int,
    kv: str,
) -> None:
    """QSA sparse paged attention matches the dense reference.

    The fp8 cases cast Q and the K/V cache to e4m3 (with a per-tensor K/V scale
    pair); the reference reads the same Q and cache, so it also covers the
    host-side scale folding.
    """
    torch.manual_seed(2)
    # One QSA attention problem: bf16 Q and paged K/V, a packed selection with
    # the trailing count column, block table and row-to-request map.
    head_dim = 256
    num_selected_pages = 64
    # Keep the newest page outside the synthetic top-k as causal headroom.
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    q = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    block_table = (
        torch.randperm(num_cache_blocks, device="cuda")
        .reshape(num_requests, num_pages_per_request)
        .to(torch.int32)
    )
    rows_per_request = math.ceil(num_rows / num_requests)
    row_indices = torch.arange(num_rows, device="cuda", dtype=torch.int32)
    token_to_req = row_indices // rows_per_request
    # Uniform row split; the last request takes the remainder (possibly 0).
    request_row_counts = torch.full(
        (num_requests,), rows_per_request, device="cuda", dtype=torch.int32
    )
    request_row_counts[-1] = num_rows - rows_per_request * (num_requests - 1)

    # Mix context lengths: every third request is short-context, attending
    # to only its first few pages; the rest fill their cache.
    context_lengths = torch.full(
        (num_requests,),
        num_pages_per_request * page_size - 1,
        device="cuda",
        dtype=torch.int32,
    )
    short_requests = torch.arange(num_requests, device="cuda") % 3 == 1
    context_lengths[short_requests] = request_row_counts[short_requests] + 8
    block_topk = indexer_budget // indexer_compress_ratio
    compressed_blocks_per_page = page_size // indexer_compress_ratio
    selection = torch.arange(block_topk, device="cuda")
    selected_pages = selection % num_selected_pages
    selected_offsets = selection // num_selected_pages
    row_shifts = 2 * row_indices.unsqueeze(1)
    # Eight blocks per page; adjacent rows overlap by six of those eight.
    selected_offsets = (selected_offsets + row_shifts) % compressed_blocks_per_page
    block_indices = (selected_pages * compressed_blocks_per_page + selected_offsets).to(
        torch.int32
    )
    rows_within_request = row_indices % rows_per_request
    query_positions = (
        context_lengths[token_to_req.long()]
        - request_row_counts[token_to_req.long()]
        + rows_within_request
    ).to(torch.int64)
    logical_indices = torch.empty(
        (num_rows, selection_width), device="cuda", dtype=torch.int32
    )
    qsa_nvfp4_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        indexer_compress_ratio,
        logical_indices,
    )

    scale = head_dim**-0.5

    if kv != "bf16":
        # A fixed non-unit pair (k != v) exercises the host-side scale folding
        # and catches a k/v swap; scales are host floats, as the layer exposes
        # them. Stored values are the scaled ones, as reshape_and_cache does.
        k_scale, v_scale = 0.5, 2.0
        if kv == "fp8_hard":
            q = q * 4.5
            k_cache[:, :2] = k_cache[:, :2] * 3.0
        q = q.to(torch.float8_e4m3fn)
        k_cache = (k_cache / k_scale).to(torch.float8_e4m3fn)
        v_cache = (v_cache / v_scale).to(torch.float8_e4m3fn)
    else:
        k_scale, v_scale = 1.0, 1.0

    actual = torch.full(q.shape, torch.nan, device="cuda", dtype=torch.bfloat16)
    # Poisoned out buffer: the assert below fails if any actual row is left
    # unwritten, which is what lets the caller skip zero-filling it.
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        use_prefill_config=use_prefill_config,
        out=actual,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        positions=query_positions,
        compress_ratio=indexer_compress_ratio,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        scale,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = expected * torch.sigmoid(output_gate)

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="FlashInfer QSA prefill runs on sm_100/sm_103",
)
# Per-rank heads at TP1 and TP4.
@pytest.mark.parametrize("heads, kv_heads", [(24, 2), (6, 1)], ids=["tp1", "tp4"])
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "fp8"])
def test_qsa_flashinfer_prefill_correctness(
    heads: int, kv_heads: int, fp8: bool
) -> None:
    """FlashInfer prefill matches the dense reference. Slots past each sequence
    hold NaN, like stale bytes of another cache group. The FP8 case takes FP8
    Q over an FP8 cache with non-unit K/V scales."""
    from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr

    from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
        GROUP_SIZE,
        get_workspace_size,
        qsa_sparse_paged_prefill,
    )

    generator = torch.Generator(device="cuda").manual_seed(0)
    head_dim, page_size, budget, ratio, pages = 256, 1600, 2048, 4, 4
    max_seq_len_kv = pages * page_size
    scale = head_dim**-0.5
    # Prefill requests as (cached prefix, new rows): shorter than a group, a
    # fresh prefill and a chunked prefill past the selection budget, none
    # ending on a block boundary. A leading decode request owns block table row
    # 0 but no rows here, so prefill requests index the table from row 1.
    num_decodes = 1
    requests = [(0, 5), (0, 301), (2500, 503)]
    kv_rows = torch.full(
        ((num_decodes + len(requests)) * pages, page_size, kv_heads, 2 * head_dim),
        torch.nan,
        device="cuda",
        dtype=torch.bfloat16,
    )
    block_table = (
        torch.randperm(kv_rows.shape[0], device="cuda", generator=generator)
        .view(-1, pages)
        .int()
    )
    for req, (prefix, n) in enumerate(requests, num_decodes):
        slots = torch.arange(prefix + n, device="cuda")
        kv_rows[block_table[req, slots // page_size].long(), slots % page_size] = (
            torch.randn(
                slots.numel(),
                kv_heads,
                2 * head_dim,
                device="cuda",
                dtype=torch.bfloat16,
                generator=generator,
            )
        )

    query_lens = [n for _, n in requests]
    num_rows = sum(query_lens)
    seq_lens = torch.tensor(
        [p + n for p, n in requests], dtype=torch.int32, device="cuda"
    )
    token_to_req = torch.repeat_interleave(
        torch.arange(
            num_decodes, num_decodes + len(requests), dtype=torch.int32, device="cuda"
        ),
        torch.tensor(query_lens, device="cuda"),
        output_size=num_rows,
    )
    positions = torch.cat([torch.arange(p, p + n, device="cuda") for p, n in requests])
    q, output_gate = torch.randn(
        2,
        num_rows,
        heads,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
        generator=generator,
    )
    # Top-k of random block scores, -1 padded like the indexer's top-k.
    visible_blocks = ((positions + 1) // ratio).int()
    scores = torch.rand(
        num_rows, max_seq_len_kv // ratio, device="cuda", generator=generator
    )
    blocks = torch.arange(scores.shape[1], device="cuda")
    scores[blocks >= visible_blocks.unsqueeze(1)] = -1
    top_scores, block_indices = scores.topk(budget // ratio, dim=1)
    block_indices = torch.where(top_scores >= 0, block_indices, -1).int()
    selected = torch.empty(
        num_rows, budget + ratio - 1, device="cuda", dtype=torch.int32
    )
    qsa_nvfp4_ops.expand_qsa_block_indices(block_indices, positions, ratio, selected)
    k_scale = v_scale = 1.0
    if fp8:
        # The reference sees the FP8-rounded Q, K and V.
        k_scale, v_scale = 0.5, 2.0
        q = q.to(torch.float8_e4m3fn)
        k_rows, v_rows = kv_rows.split(head_dim, dim=-1)
        kv_rows = torch.cat([k_rows / k_scale, v_rows / v_scale], dim=-1).to(
            torch.float8_e4m3fn
        )
    k_cache, v_cache = kv_rows.split(head_dim, dim=-1)
    expected = _qsa_sparse_paged_attention_reference(
        q.float(),
        k_cache,
        v_cache,
        selected,
        block_table,
        token_to_req,
        scale,
        k_scale,
        v_scale,
    ) * torch.sigmoid(output_gate.float())

    qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
        torch.tensor([0, *itertools.accumulate(query_lens)]),
        num_rows,
        group_size=GROUP_SIZE,
        device="cuda",
    )
    actual = torch.full_like(output_gate, torch.nan)
    qsa_sparse_paged_prefill(
        q,
        # The serving cache stores FP8 as uint8.
        (kv_rows.view(torch.uint8) if fp8 else kv_rows).transpose(1, 2),
        block_table,
        num_decodes,
        seq_lens,
        block_indices,
        token_to_req,
        positions,
        qo_indptr,
        ratio,
        max_seq_len_kv,
        get_workspace_size(
            num_rows,
            len(requests),
            heads,
            kv_heads,
            head_dim,
            page_size,
            max_seq_len_kv,
            ratio,
            budget // ratio,
            torch.uint8 if fp8 else torch.bfloat16,
            torch.device("cuda"),
        ),
        scale,
        output_gate,
        actual,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    # FP8 MMAs round beyond the FP8 inputs the reference sees.
    tol = 5e-2 if fp8 else 2e-2
    torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=tol, atol=tol)

    # Each open-block tail is zeroed, and nothing past it is written.
    for req, (prefix, n) in enumerate(requests, num_decodes):
        end = prefix + n
        tail = torch.arange(end, cdiv(end, ratio) * ratio + 1, device="cuda")
        rows = kv_rows[block_table[req, tail // page_size].long(), tail % page_size]
        rows = rows.float()
        assert (rows[:-1] == 0).all() and rows[-1].isnan().all()


@requires_qsa_kernels
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the fp8 kernel runs on sm_100/sm_103",
)
# Per-rank heads at TP1/2/4/8.
@pytest.mark.parametrize(
    "num_query_heads,num_kv_heads", [(24, 2), (12, 1), (6, 1), (3, 1)]
)
@pytest.mark.parametrize("num_requests", [1, 4, 20, 100])
def test_qsa_fp8_kernel_correctness(
    num_query_heads: int, num_kv_heads: int, num_requests: int
) -> None:
    """The Blackwell fp8 kernel matches the dense reference.

    An MTP-verify-shaped batch (num_requests x 4 rows) over the engine's fp8
    cache layout (each token's per-head K|V side by side, page 1920). Covers
    short contexts (masked tails) and a CUDA-graph padding row, which must
    leave the output untouched.
    """
    cpu_generator = torch.Generator().manual_seed(0)
    generator = torch.Generator(device="cuda").manual_seed(0)
    head_dim, page_size = 256, 1920
    rows_per_request, block_topk, compress_ratio = 4, 512, 4
    selection_width = block_topk * compress_ratio + compress_ratio - 1
    num_rows = num_requests * rows_per_request
    context_lengths = torch.randint(
        600, 3 * page_size, (num_requests,), generator=cpu_generator
    ).tolist()
    pages = [math.ceil(length / page_size) for length in context_lengths]
    block_table = torch.full(
        (num_requests, max(pages)), -1, device="cuda", dtype=torch.int32
    )
    physical_pages = torch.randperm(
        sum(pages), device="cuda", dtype=torch.int32, generator=generator
    )
    for request, (first, count) in enumerate(
        zip(itertools.accumulate([0] + pages[:-1]), pages)
    ):
        block_table[request, :count] = physical_pages[first : first + count]
    token_to_req = torch.arange(
        num_requests, device="cuda", dtype=torch.int32
    ).repeat_interleave(rows_per_request)
    token_to_req[-1] = 0  # CUDA-graph padding maps to request 0
    positions = torch.empty(num_rows, device="cuda", dtype=torch.int64)
    block_ids = torch.full((num_rows, block_topk), -1, device="cuda", dtype=torch.int32)
    for row in range(num_rows):
        length = context_lengths[row // rows_per_request]
        pos = length - rows_per_request + (row % rows_per_request)
        positions[row] = -1 if row == num_rows - 1 else pos
        visible = (pos + 1) // compress_ratio
        count = min(visible, block_topk)
        if row != num_rows - 1 and count > 0:
            block_ids[row, :count] = torch.randperm(
                visible, device="cuda", generator=generator
            )[:count]
    logical_indices = torch.empty(
        (num_rows, selection_width), device="cuda", dtype=torch.int32
    )
    qsa_nvfp4_ops.expand_qsa_block_indices(
        block_ids, positions, compress_ratio, logical_indices
    )
    kv_cache = (
        torch.randn(
            sum(pages),
            page_size,
            num_kv_heads,
            2 * head_dim,
            device="cuda",
            generator=generator,
        )
        .to(torch.bfloat16)
        .to(torch.float8_e4m3fn)
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    q = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", generator=generator
    ).to(torch.float8_e4m3fn)
    output_gate = torch.randn(
        num_rows, num_query_heads, head_dim, device="cuda", generator=generator
    ).to(torch.bfloat16)
    k_scale, v_scale = 0.5, 2.0
    # The comparison is vacuous if the public entry does not dispatch to the
    # fp8 kernel at this shape.
    assert qsa_fp8_ops.use_fp8_decode_kernel(num_rows * num_kv_heads, k_cache.dtype)

    sentinel = torch.full(q.shape, 0.375, device="cuda", dtype=torch.bfloat16)
    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_ids,
        block_table,
        token_to_req,
        use_prefill_config=False,
        k_scale=k_scale,
        v_scale=v_scale,
        out=sentinel.clone(),
        output_gate=output_gate,
        positions=positions,
        compress_ratio=compress_ratio,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    expected = expected * torch.sigmoid(output_gate)

    # Position -1 makes the padding row inert even though it maps to request 0.
    torch.testing.assert_close(actual[:-1], expected[:-1], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual[-1], sentinel[-1], rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.skipif(
    not current_platform.is_device_capability_family(100),
    reason="the fp8 kernel runs on sm_100/sm_103",
)
@pytest.mark.parametrize("block_topk", [512, 1024, 2048])
def test_qsa_fp8_mixed_full_graph_cuda_graph(block_topk: int) -> None:
    """Captured Blackwell fp8 attention replays mixed batches with padding.

    The batch uses GVR2 selection widths with every live row's selection fully
    populated, so the capture covers the topk specialization that mixed
    prefill+decode graphs launch on GB300.
    """
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(0)
    num_tokens, num_reqs = 8, 4
    num_query_heads, num_kv_heads, head_dim = 6, 1, 256
    page_size, compress_ratio = 1920, 4
    k_scale, v_scale = 0.5, 2.0

    context_lengths = [4 * block_topk + 16 + 8 * i for i in range(num_reqs)]
    pages = [math.ceil(length / page_size) for length in context_lengths]
    block_table = torch.full(
        (num_reqs, max(pages)), -1, device=device, dtype=torch.int32
    )
    physical_pages = torch.randperm(
        sum(pages), device=device, dtype=torch.int32, generator=generator
    )
    for req, (first, count) in enumerate(
        zip(itertools.accumulate([0] + pages[:-1]), pages)
    ):
        block_table[req, :count] = physical_pages[first : first + count]
    kv_cache = (
        torch.randn(
            sum(pages),
            page_size,
            num_kv_heads,
            2 * head_dim,
            device=device,
            generator=generator,
        )
        .to(torch.bfloat16)
        .to(torch.float8_e4m3fn)
    )
    k_cache, v_cache = kv_cache.split(head_dim, dim=-1)
    q = torch.randn(
        num_tokens, num_query_heads, head_dim, device=device, generator=generator
    ).to(torch.float8_e4m3fn)
    output_gate = torch.randn(
        num_tokens, num_query_heads, head_dim, device=device, generator=generator
    ).to(torch.bfloat16)
    block_ids = torch.empty((num_tokens, block_topk), device=device, dtype=torch.int32)
    positions = torch.empty(num_tokens, device=device, dtype=torch.int64)
    token_to_req = torch.empty(num_tokens, device=device, dtype=torch.int32)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    assert qsa_fp8_ops.use_fp8_decode_kernel(num_tokens * num_kv_heads, k_cache.dtype)

    def fill(q_lens: list[int]) -> int:
        pos: list[int] = []
        owners: list[int] = []
        rows: list[list[int]] = []
        for req, (q_len, length) in enumerate(zip(q_lens, context_lengths)):
            for position in range(length - q_len, length):
                visible = (position + 1) // compress_ratio
                assert visible >= block_topk
                chosen = torch.randperm(visible, device=device, generator=generator)[
                    :block_topk
                ]
                pos.append(position)
                owners.append(req)
                rows.append(chosen.tolist())
        live = len(pos)
        positions.copy_(torch.tensor(pos + [-1] * (num_tokens - live), device=device))
        token_to_req.copy_(
            torch.tensor(
                owners + [0] * (num_tokens - live), device=device, dtype=torch.int32
            )
        )
        block_ids.copy_(
            torch.tensor(
                rows + [[0] * block_topk] * (num_tokens - live),
                device=device,
                dtype=torch.int32,
            )
        )
        return live

    def attend(dst: torch.Tensor) -> None:
        qsa_ops.qsa_sparse_paged_attention(
            q,
            k_cache,
            v_cache,
            block_ids,
            block_table,
            token_to_req,
            use_prefill_config=True,
            k_scale=k_scale,
            v_scale=v_scale,
            out=dst,
            output_gate=output_gate,
            positions=positions,
            compress_ratio=compress_ratio,
        )

    fill([2, 2, 2, 2])
    attend(out)
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        attend(out)

    for q_lens in ([1, 1, 2, 0], [2, 2, 4, 0], [4, 0, 0, 4], [2, 2, 2, 2]):
        live = fill(q_lens)
        sentinel = torch.full_like(out, 0.375)
        expected = sentinel.clone()
        attend(expected)
        torch.testing.assert_close(expected[live:], sentinel[live:], rtol=0, atol=0)
        out.copy_(sentinel)
        graph.replay()
        torch.accelerator.synchronize()
        torch.testing.assert_close(out[:live], expected[:live], rtol=0, atol=0)
        torch.testing.assert_close(out[live:], sentinel[live:], rtol=0, atol=0)
        if live < num_tokens:
            # Padding rows stay inert even when their metadata points at a
            # real request: only position -1 masks them.
            output_gate[live:].neg_()
            block_ids[live:].fill_(3)
            token_to_req[live:].fill_(1)
            out.copy_(sentinel)
            graph.replay()
            torch.accelerator.synchronize()
            torch.testing.assert_close(out[live:], sentinel[live:], rtol=0, atol=0)
            output_gate[live:].neg_()


@requires_qsa_kernels
def test_qsa_hisparse_decode_relabel_matches_paged_attention() -> None:
    """Relabeled HiSparse decode rows over compress_ratio-row units attend
    exactly the tokens the original rows attend through the block table."""
    torch.manual_seed(3)
    page_size, compress_ratio, block_topk = 16, 4, 5
    num_kv_heads, head_dim, num_pages = 2, 64, 12
    units_per_page = page_size // compress_ratio
    block_table = torch.tensor(
        [[7, 2, 9, 4], [1, 11, 5, 0]], device="cuda", dtype=torch.int32
    )
    seq_lens = torch.tensor([42, 23], device="cuda", dtype=torch.int32)
    # Request 0 verifies three MTP rows (positions 39-41); the last row is
    # CUDA-graph padding.
    token_to_req = torch.tensor([0, 0, 0, 1, -1], device="cuda", dtype=torch.int32)
    positions = torch.tensor([39, 40, 41, 19, -1], device="cuda", dtype=torch.int64)
    block_ids = torch.tensor(
        [
            [8, 0, 3, 9, 5],
            [2, 9, 6, 1, -1],
            [1, 4, 7, 9, 0],
            [4, 0, 2, -1, -1],
            [-1, -1, -1, -1, -1],
        ],
        device="cuda",
        dtype=torch.int32,
    )
    kv_cache = torch.randn(
        num_pages,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    num_rows = positions.numel()
    q = torch.randn(num_rows, 8, head_dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn_like(q)

    def attend(cache, indices, table, requests, query_positions):
        key_cache, value_cache = cache.split(head_dim, dim=-1)
        out = torch.full_like(q, 0.375)
        return qsa_ops.qsa_sparse_paged_attention(
            q,
            key_cache,
            value_cache,
            indices,
            table,
            requests,
            use_prefill_config=False,
            out=out,
            output_gate=gate,
            positions=query_positions,
            compress_ratio=compress_ratio,
        )

    expected = attend(kv_cache, block_ids, block_table, token_to_req, positions)

    logical_units = torch.empty(
        num_rows, block_topk + 1, device="cuda", dtype=torch.int32
    )
    relabeled = qsa_hisparse.QSADecodeRows.empty(
        num_rows, block_topk, torch.device("cuda")
    )
    qsa_hisparse.relabel_qsa_decode_rows(
        block_ids,
        positions,
        token_to_req,
        seq_lens,
        compress_ratio,
        logical_units,
        relabeled,
    )
    # What HiSparse residency resolves each logical unit to: its unit of the
    # same cache viewed in compress_ratio-row pages.
    requests = token_to_req.clamp(min=0).long()[:, None]
    pages = block_table[requests, logical_units.clamp(min=0) // units_per_page]
    hot_units = torch.where(
        logical_units >= 0,
        pages * units_per_page + logical_units.clamp(min=0) % units_per_page,
        -1,
    ).to(torch.int32)
    actual = attend(
        kv_cache.view(-1, compress_ratio, num_kv_heads, 2 * head_dim),
        relabeled.block_indices,
        hot_units,
        relabeled.token_to_req,
        relabeled.positions,
    )

    torch.testing.assert_close(actual[:-1], expected[:-1], rtol=0, atol=0)
    assert (actual[-1] == 0.375).all()
    # Zero-fill lengths: rows 1 and 2 share open group 10, and row 1 must not
    # clear row 2's K/V; rows 0 and 3 end on a complete group.
    tail_written = [0, 2, 2, 0, 0]
    assert relabeled.seq_lens[:num_rows].tolist() == [
        block_topk * compress_ratio + written for written in tail_written
    ]


@requires_qsa_kernels
def test_qsa_zero_partial_tail_skips_unresolved_pages() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
        _zero_partial_tail_kernel,
    )

    # HiSparse residency publishes -1 for units neither tier holds; kernels
    # skip them, so clearing a tail must not write through them either.
    page_size, num_kv_heads, row = 4, 2, 32
    storage = torch.ones(5, num_kv_heads, page_size, row, device="cuda")
    kv_cache = storage[1:]
    block_table = torch.tensor([[1, 0], [2, -1]], device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([6, 6], device="cuda", dtype=torch.int32)
    _zero_partial_tail_kernel[(2,)](
        kv_cache,
        block_table,
        seq_lens,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        block_table.stride(0),
        PAGE_SIZE=page_size,
        NUM_KV_HEADS=num_kv_heads,
        ROW=row,
        ROW_BLOCK=row,
        KV_BLOCK=page_size,
    )

    expected = torch.ones_like(storage)
    expected[1, :, 2:] = 0
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


@requires_qsa_kernels
@pytest.mark.parametrize("all_context_pages_on_device", [False, True])
def test_qsa_hisparse_prefill_ignores_unused_request_table_rows(
    tmp_path, dist_init, workspace_init, all_context_pages_on_device: bool
) -> None:
    """Unequal active lengths and reordered state slots keep the right KV rows."""
    from dataclasses import replace

    from transformers import Qwen4ExpTextConfig

    from vllm.config import AttentionConfig, HiSparseConfig, set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.forward_context import set_forward_context
    from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAAttention
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.hisparse.runtime import (
        allocate_pinned_host_pool,
        release_pinned_state,
    )

    torch.manual_seed(7)
    num_blocks, block_size, heads, dim = 8, 16, 2, 64
    config = Qwen4ExpTextConfig(
        **_TINY_QSA_TEXT_CONFIG,
        architectures=["Qwen4ExpForCausalLM"],
        num_hidden_layers=1,
        layer_types=["full_attention"],
        intermediate_size=512,
        partial_rotary_factor=1.0,
        ple_layer_ids=[],
    )
    config.save_pretrained(tmp_path)
    vllm_config = EngineArgs(
        model=str(tmp_path),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        block_size=block_size,
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enforce_eager=True,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        attention_config=AttentionConfig(
            hisparse_config=HiSparseConfig(),
            indexer_kv_dtype="bf16",
        ),
        kv_transfer_config=_HISPARSE_KV_TRANSFER_CONFIG,
    ).create_engine_config()
    with (
        set_current_vllm_config(vllm_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device("cuda"),
    ):
        owner = Qwen4ExpQSAAttention(
            vllm_config=vllm_config,
            config=config,
            layer_id=0,
            topk_indices_buffer=torch.empty(
                vllm_config.scheduler_config.max_num_batched_tokens,
                _qwen4_exp_model.get_qsa_topk_buffer_width(config),
                dtype=torch.int32,
            ),
            prefix="model.layers.0.self_attn",
        )
        owner.process_weights_after_loading()
    row_width = heads * 2 * dim
    original = torch.randn(
        num_blocks, block_size, heads, 2 * dim, device="cuda", dtype=torch.bfloat16
    )
    original[6].fill_(17)
    original[7].fill_(-19)
    backing = original.flatten().clone()
    host_table = torch.tensor(
        [[1, 2, 0], [3, 4, 5], [6, 6, 6], [7, 7, 7]],
        device="cuda",
        dtype=torch.int32,
    )
    device_table = host_table.clone()
    if not all_context_pages_on_device:
        device_table[1, 0] = 0
    # Residency uses persistent state rows, independent of this batch's order.
    state_indices = torch.tensor([1, 0, 2, 3], device="cuda", dtype=torch.int32)
    device_table = device_table.index_select(0, state_indices)
    slots = torch.tensor([31, 32, 79, 80], device="cuda", dtype=torch.int64)
    requests = torch.tensor([0, 0, 1, 1], device="cuda", dtype=torch.int32)
    positions = torch.tensor([15, 16, 31, 32], device="cuda", dtype=torch.int64)
    selection = torch.arange(33, device="cuda", dtype=torch.int32).expand(4, -1)
    selection = selection.masked_fill(selection > positions[:, None], -1)
    q = torch.zeros(4, 24, dim, device="cuda", dtype=torch.bfloat16)
    key = torch.zeros(4, heads, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(key)
    hidden = torch.eye(4, 256, device="cuda", dtype=torch.bfloat16)
    # Real projections produce Q=K=gate=0 and the specified V rows. Output
    # projection selects two Q heads from each KV head, exercising both shards.
    output_columns = torch.cat((torch.arange(128), torch.arange(768, 896))).cuda()
    with torch.no_grad():
        for parameter in owner.parameters():
            parameter.zero_()
        owner.qkv_proj.weight[
            2 * owner.q_size + owner.kv_size : 2 * owner.q_size + 2 * owner.kv_size,
            :4,
        ].copy_(value.flatten(1).transpose(0, 1))
        owner.o_proj.weight[torch.arange(256, device="cuda"), output_columns] = 1
    common = CommonAttentionMetadata(
        num_actual_tokens=4,
        num_reqs=2,
        max_query_len=2,
        query_start_loc=torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 4], dtype=torch.int32),
        max_seq_len=33,
        seq_lens=torch.tensor([17, 33], device="cuda", dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([17, 33], dtype=torch.int32),
        block_table_tensor=host_table[:2],
        slot_mapping=slots,
    )
    builder = owner.get_attn_backend().get_builder_cls()(
        owner.get_kv_cache_config(vllm_config).spec,
        [owner.layer_name],
        vllm_config,
        torch.device("cuda"),
    )
    all_metadata = {owner.layer_name: builder.build(0, common)}
    for side_cache, table in (
        (owner.indexer.raw_key_cache, torch.tensor([[1], [2]], dtype=torch.int32)),
        (owner.indexer.compressed_key_cache, host_table[:2]),
    ):
        spec = side_cache.get_kv_cache_config(vllm_config).spec
        assert isinstance(spec, AttentionSpec)
        side_cache.bind_kv_cache(
            torch.zeros(
                num_blocks, 1, spec.num_states, 128, device="cuda", dtype=spec.dtype
            )
        )
        all_metadata[side_cache.prefix] = QSAIndexerMetadataBuilder(
            spec, [side_cache.prefix], vllm_config, torch.device("cuda")
        ).build(0, replace(common, block_table_tensor=table.cuda()))
    cache = owner.hisparse_cache
    assert cache is not None
    runtime = cache.runtime
    cache.bind_cache(
        backing.view(torch.uint8),
        byte_offset=0,
        block_stride=block_size * row_width * backing.element_size(),
        num_blocks=num_blocks,
        block_size=block_size,
        block_table=device_table,
        slot_mapping=slots,
    )
    assert cache.view is not None
    cache.host_block_table = host_table
    runtime.request_state_indices = state_indices
    cache.all_context_pages_on_device = all_context_pages_on_device
    owner.bind_kv_cache(original.transpose(1, 2))
    host, registered = allocate_pinned_host_pool(original.nbytes)
    try:
        host_rows = host.view(original.dtype).view(-1, row_width)
        host_rows.copy_(original.flatten(2).reshape(-1, row_width).cpu())
        runtime.bind_host_cache(host_rows, registered_host_pool=registered)
        if not all_context_pages_on_device:
            # Only host retains this selected history page.
            cache.view.cache[3].fill_(29)
        new_rows = torch.cat((key, value), dim=-1)
        reference = original.clone()
        reference[slots // block_size, slots % block_size] = new_rows
        reference_k, reference_v = reference.split(dim, dim=-1)
        expected = (
            _qsa_sparse_paged_attention_reference(
                q,
                reference_k,
                reference_v,
                selection,
                host_table[:2],
                requests,
                dim**-0.5,
            )
            * 0.5
        )
        expected = expected.flatten(1)[:, output_columns]
        # Two active requests need five pages; max-length staging reserves six.
        # The unused capacity must not index row 2 of the two-row seq_lens.
        with (
            torch.inference_mode(),
            set_current_vllm_config(vllm_config),
            set_forward_context(all_metadata, vllm_config, num_tokens=4),
        ):
            actual = owner(positions, hidden)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        stored_rows = cache.view.cache[slots // block_size, slots % block_size]
        torch.testing.assert_close(
            stored_rows.view(new_rows.dtype).reshape_as(new_rows),
            new_rows,
            rtol=0,
            atol=0,
        )
        if not all_context_pages_on_device:
            assert torch.all(cache.view.cache[3] == 29)
    finally:
        release_pinned_state([registered])


@requires_qsa_kernels
@pytest.mark.parametrize("decode_query_len", [1, 2, 3, 4])
def test_qsa_split_selection_correctness(workspace_init, decode_query_len: int) -> None:
    query_lens = [decode_query_len, decode_query_len, 33]
    rows, heads, head_dim = sum(query_lens), 4, 128
    token_topk, compress_ratio = 2048, 4
    torch.manual_seed(13)
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(120, 16, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    page_table = torch.arange(120, device="cuda", dtype=torch.int32).view(3, 40)
    token_to_req = torch.repeat_interleave(
        torch.arange(3, device="cuda", dtype=torch.int32),
        torch.tensor(query_lens, device="cuda"),
    )
    query_start_loc = torch.tensor(
        [0, decode_query_len, 2 * decode_query_len, rows],
        device="cuda",
        dtype=torch.int32,
    )
    sequence_lengths = torch.full((3,), 2560, device="cuda", dtype=torch.int32)
    query_positions = torch.cat(
        [
            torch.arange(2560 - query_len, 2560, device="cuda")
            for query_len in query_lens
        ]
    )

    block_indices = torch.empty(
        rows,
        token_topk // compress_ratio,
        device="cuda",
        dtype=torch.int32,
    )
    visible_blocks = torch.minimum(
        (query_positions + 1) // compress_ratio,
        sequence_lengths.index_select(0, token_to_req.long()) // compress_ratio,
    ).to(torch.int32)
    num_decode_tokens = 2 * decode_query_len
    decode_slice = slice(0, num_decode_tokens)
    qsa_indexer_ops.qsa_select_paged_decode(
        q[decode_slice],
        cache,
        page_table[:2],
        visible_blocks[decode_slice],
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices[decode_slice],
    )
    prefill_slice = slice(num_decode_tokens, rows)
    qsa_indexer_ops.init_gvr2(rows)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q[prefill_slice],
        cache,
        page_table[2:],
        query_start_loc[2:],
        visible_blocks[prefill_slice],
        token_topk,
        compress_ratio,
        query_lens[-1],
        block_indices[prefill_slice],
        max_seq_len=sequence_lengths.max().item(),
    )
    actual = torch.empty(
        (rows, token_topk + compress_ratio - 1), device="cuda", dtype=torch.int32
    )
    qsa_nvfp4_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        compress_ratio,
        actual,
    )
    expected_blocks = _qsa_select_paged_reference(
        q,
        cache,
        page_table,
        token_to_req,
        query_positions,
        sequence_lengths,
        token_topk,
        compress_ratio,
    )
    expected = _expand_qsa_indices_reference(
        expected_blocks,
        query_positions,
        sequence_lengths.index_select(0, token_to_req.long()),
        compress_ratio,
        token_topk,
    )

    torch.testing.assert_close(
        actual.sort().values,
        expected.sort().values,
    )


@requires_qsa_kernels
def test_qsa_selection_handles_no_complete_compressed_blocks(workspace_init) -> None:
    q = torch.zeros(2, 4, 8, device="cuda", dtype=torch.bfloat16)
    cache = torch.zeros(1, 16, 1, 8, device="cuda", dtype=torch.bfloat16)
    page_table = torch.zeros(1, 1, device="cuda", dtype=torch.int32)
    query_positions = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    visible_blocks = torch.zeros(2, device="cuda", dtype=torch.int32)

    block_indices = torch.empty((2, 512), device="cuda", dtype=torch.int32)
    qsa_indexer_ops.init_gvr2(2)
    qsa_indexer_ops.qsa_select_paged_prefill(
        q,
        cache,
        page_table,
        torch.tensor([0, 2], device="cuda", dtype=torch.int32),
        visible_blocks,
        token_topk=2048,
        compress_ratio=4,
        max_query_len=2,
        block_indices=block_indices,
        max_seq_len=64,  # clamps to the page-table capacity
    )
    selected = torch.empty((2, 2051), device="cuda", dtype=torch.int32)
    qsa_nvfp4_ops.expand_qsa_block_indices(
        block_indices,
        query_positions,
        compress_ratio=4,
        out=selected,
    )

    assert selected[0, :2].tolist() == [0, 1]
    assert selected[1, :3].tolist() == [0, 1, 2]
    assert torch.all(selected[0, 2:] == -1)
    assert torch.all(selected[1, 3:] == -1)


@requires_qsa_kernels
def test_qsa_streaming_compression_and_compressor_state_store_match_reference() -> None:
    head_dim = 8
    current_pairs = [
        *((0, position) for position in range(2, 9)),
        *((1, position) for position in range(5, 11)),
    ]

    def key_row(request: int, position: int) -> torch.Tensor:
        return (
            torch.arange(head_dim, dtype=torch.float32) + request * 1000 + position * 10
        )

    def position_row(request: int, position: int) -> torch.Tensor:
        return torch.tensor(
            [
                request * 1000 + position,
                request * 1000 + position + 100,
                request * 1000 + position + 200,
            ],
            dtype=torch.int64,
        )

    raw_keys = (
        torch.stack([key_row(request, position) for request, position in current_pairs])
        .unsqueeze(1)
        .to(device="cuda", dtype=torch.bfloat16)
    )
    raw_positions = (
        torch.stack(
            [position_row(request, position) for request, position in current_pairs]
        )
        .unsqueeze(1)
        .to(device="cuda")
    )
    token_to_req = torch.tensor(
        [request for request, _ in current_pairs],
        dtype=torch.int32,
        device="cuda",
    )
    logical_positions = torch.tensor(
        [position for _, position in current_pairs],
        dtype=torch.int64,
        device="cuda",
    )
    query_start_loc = torch.tensor([0, 7, 13], dtype=torch.int32, device="cuda")
    compressor_state_block_table = torch.tensor(
        [[1], [2]], dtype=torch.int32, device="cuda"
    )
    compressor_state_cache = torch.zeros(
        3, 4, 1, head_dim, dtype=torch.bfloat16, device="cuda"
    )
    rope_cache = torch.zeros(3, 4, 1, 3, dtype=torch.int64, device="cuda")
    for request, position, block in ((0, 0, 1), (0, 1, 1), (1, 4, 2)):
        compressor_state_cache[block, position % 4, 0] = key_row(request, position).to(
            device="cuda", dtype=torch.bfloat16
        )
        rope_cache[block, position % 4, 0] = position_row(request, position).to("cuda")

    compressed_slots = torch.full(
        (len(current_pairs),), -1, dtype=torch.int64, device="cuda"
    )
    valid_rows = torch.tensor([1, 5, 9], dtype=torch.int64, device="cuda")
    compressed_slots[valid_rows] = torch.arange(3, device="cuda")
    pooled, first_positions = qsa_ops.qsa_compress_groups_with_ratio(
        raw_keys,
        raw_positions,
        compressor_state_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        compress_ratio=4,
        rope_cache=rope_cache,
    )
    pooled_without_rope, scalar_first_positions = (
        qsa_ops.qsa_compress_groups_with_ratio(
            raw_keys,
            raw_positions,
            compressor_state_cache,
            compressor_state_block_table,
            token_to_req,
            query_start_loc,
            logical_positions,
            compressed_slots,
            compress_ratio=4,
        )
    )

    groups = [
        [(0, position) for position in range(0, 4)],
        [(0, position) for position in range(4, 8)],
        [(1, position) for position in range(4, 8)],
    ]
    expected_pooled = (
        torch.stack(
            [
                torch.stack([key_row(*pair) for pair in group]).mean(dim=0)
                for group in groups
            ]
        )
        .unsqueeze(1)
        .to(device="cuda", dtype=torch.bfloat16)
    )
    expected_positions = torch.stack(
        [position_row(0, 0), position_row(0, 4), position_row(1, 4)]
    ).to("cuda")
    expected_scalar_positions = torch.tensor(
        [[0, 0, 0], [4, 4, 4], [4, 4, 4]],
        dtype=torch.int64,
        device="cuda",
    )

    torch.testing.assert_close(pooled[valid_rows], expected_pooled)
    torch.testing.assert_close(pooled_without_rope[valid_rows], expected_pooled)
    torch.testing.assert_close(first_positions[valid_rows], expected_positions)
    torch.testing.assert_close(
        scalar_first_positions[valid_rows], expected_scalar_positions
    )

    compressor_state_slots = torch.tensor(
        [-1, -1, -1, 5, 6, 7, 4, -1, -1, 11, 8, 9, 10],
        dtype=torch.int64,
        device="cuda",
    )
    qsa_ops.qsa_store_cache_rows(
        compressor_state_cache, compressor_state_slots, raw_keys
    )
    qsa_ops.qsa_store_cache_rows(rope_cache, compressor_state_slots, raw_positions)
    for request, positions, block in ((0, range(5, 9), 1), (1, range(7, 11), 2)):
        for position in positions:
            torch.testing.assert_close(
                compressor_state_cache[block, position % 4, 0],
                key_row(request, position).to(device="cuda", dtype=torch.bfloat16),
            )
            torch.testing.assert_close(
                rope_cache[block, position % 4, 0],
                position_row(request, position).to("cuda"),
            )


@requires_qsa_kernels
@pytest.mark.skipif(
    (cap := current_platform.get_device_capability()) is None
    or cap.major not in (8, 9),
    reason="Requires SM80-SM90 FlashInfer default backend",
)
def test_qsa_nvfp4_paged_attention_correctness(nvfp4_reader_inputs) -> None:
    """Verify FlashInfer qsa_sparse_paged_attention NVFP4 path matches reference."""
    data = nvfp4_reader_inputs
    out = torch.empty_like(data["q"])
    qsa_nvfp4_ops.qsa_nvfp4_paged_attention(
        data["q"],
        data["k"],
        data["v"],
        data["blocks"],
        data["table"],
        data["token_to_req"],
        data["positions"],
        4,
        False,
        out,
        data["gate"],
    )
    torch.testing.assert_close(
        out, _nvfp4_reader_reference(data, slice(None)), atol=2e-2, rtol=2e-2
    )
