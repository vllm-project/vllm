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
from vllm.models.qwen4_exp.nvidia import qsa_hisparse, qsa_indexer
from vllm.models.qwen4_exp.nvidia.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_fp8 as qsa_fp8_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as qsa_indexer_ops
from vllm.models.qwen4_exp.nvidia.ops import qsa_native
from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4 as qsa_nvfp4_ops
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import qsa_nvfp4_triton
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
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
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dense reference for QSA sparse paged attention.

    Mirrors the kernel's dequant: fp8-e4m3 K/V caches are dequantized with the
    per-tensor k_scale/v_scale host floats; low-precision caches use unit scales.
    """
    if out_dtype is None:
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
    cache, split-K and single-split, with padded selections."""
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
    out = torch.empty_like(q)
    qsa_nvfp4_triton(q, k, v, blocks, table, token_to_req, positions, 4, out, gate)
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
    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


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
        out_dtype=torch.bfloat16,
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
    qsa_hisparse.expand_qsa_block_indices(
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
        # FP16 activations and FP16 outputs, including over an FP8 cache.
        pytest.param(32, 6, 1, 800, True, 5, "fp16", id="tp4_r32_fp16"),
        pytest.param(32, 6, 1, 800, True, 5, "fp8_fp16", id="tp4_r32_fp8_fp16"),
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
    # One QSA attention problem: low-precision Q and paged K/V, a packed
    # selection with the trailing count column, block table and row-to-request
    # map.
    head_dim = 256
    num_selected_pages = 64
    # Keep the newest page outside the synthetic top-k as causal headroom.
    num_pages_per_request = num_selected_pages + 1
    num_cache_blocks = num_requests * num_pages_per_request
    indexer_budget = 2048
    indexer_compress_ratio = 4
    selection_width = indexer_budget + indexer_compress_ratio - 1
    out_dtype = torch.float16 if kv in ("fp16", "fp8_fp16") else torch.bfloat16
    is_fp8 = kv.startswith("fp8")
    q = torch.randn(num_rows, num_query_heads, head_dim, device="cuda", dtype=out_dtype)
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        num_cache_blocks,
        page_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=out_dtype,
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
    qsa_hisparse.expand_qsa_block_indices(
        block_indices,
        query_positions,
        indexer_compress_ratio,
        logical_indices,
    )

    scale = head_dim**-0.5

    if is_fp8:
        # A fixed non-unit pair (k != v) exercises the host-side scale folding
        # and catches a k/v swap; scales are host floats, as the layer exposes
        # them. Stored values are the scaled ones, as reshape_and_cache does.
        k_scale, v_scale = 0.5, 2.0
        if kv == "fp8_hard":
            q = q * 4.5
            k_cache[:, :2] = k_cache[:, :2] * 3.0
        q_ref = q.to(torch.float8_e4m3fn)
        k_ref = (k_cache / k_scale).to(torch.float8_e4m3fn)
        v_ref = (v_cache / v_scale).to(torch.float8_e4m3fn)
        q = q_ref
        if current_platform.has_device_capability(89):
            k_cache, v_cache = k_ref, v_ref
        else:
            # Below sm_89 the cache keeps its raw uint8 e4m3 bytes and the
            # kernel byte-decodes them, matching the engine's allocation.
            k_cache = k_ref.view(torch.uint8)
            v_cache = v_ref.view(torch.uint8)
    else:
        k_scale, v_scale = 1.0, 1.0
        q_ref, k_ref, v_ref = q, k_cache, v_cache

    actual = torch.full(q.shape, torch.nan, device="cuda", dtype=out_dtype)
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
        q_ref,
        k_ref,
        v_ref,
        logical_indices,
        block_table,
        token_to_req,
        scale,
        k_scale=k_scale,
        v_scale=v_scale,
        out_dtype=out_dtype,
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
@pytest.mark.parametrize(
    "fp8, out_dtype",
    [
        (False, torch.bfloat16),
        (False, torch.float16),
        (True, torch.bfloat16),
        (True, torch.float16),
    ],
    ids=["bf16", "fp16", "fp8-bf16", "fp8-fp16"],
)
def test_qsa_flashinfer_prefill_correctness(
    heads: int, kv_heads: int, fp8: bool, out_dtype: torch.dtype
) -> None:
    """FlashInfer prefill matches the dense reference. Slots past each sequence
    hold NaN, like stale bytes of another cache group. The FP8 cases take FP8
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
        dtype=out_dtype,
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
                dtype=out_dtype,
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
        dtype=out_dtype,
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
    qsa_hisparse.expand_qsa_block_indices(block_indices, positions, ratio, selected)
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
            torch.uint8 if fp8 else out_dtype,
            torch.device("cuda"),
            q_dtype=torch.float8_e4m3fn if fp8 else out_dtype,
            out_dtype=out_dtype,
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
    stay zero.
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
    token_to_req[-1] = -1  # CUDA-graph padding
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
    qsa_hisparse.expand_qsa_block_indices(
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

    # The reference computes garbage for the padding row (request -1); the
    # kernel must leave it zero.
    torch.testing.assert_close(actual[:-1], expected[:-1], rtol=2e-2, atol=2e-2)
    assert not actual[-1].any()


@requires_qsa_kernels
# Physical indices bypass the logical-index Blackwell FP8 decode kernel.
@pytest.mark.parametrize("fp8", [False, True], ids=["bf16", "large-fp8"])
def test_qsa_attention_consumes_hisparse_physical_indices(fp8: bool) -> None:
    """Resolved HiSparse rows bypass the logical block table on padded pages."""
    from vllm.v1.hisparse.runtime import PagedCacheView

    if fp8 and not current_platform.has_device_capability(89):
        pytest.skip("Native FP8 pointers require sm_89 or newer")

    torch.manual_seed(7)
    num_blocks, block_size, num_kv_heads, head_dim = 4, 16, 2, 64
    row_width = num_kv_heads * 2 * head_dim
    block_stride = (2 * block_size + 1) * row_width
    storage_dtype = torch.uint8 if fp8 else torch.bfloat16
    k_scale, v_scale = (0.5, 2.0) if fp8 else (1.0, 1.0)
    backing = torch.full(
        (num_blocks * block_stride,), 7, device="cuda", dtype=storage_dtype
    )
    view = PagedCacheView.bind(
        backing.view(torch.uint8),
        dtype=backing.dtype,
        row_width=row_width,
        byte_offset=block_size * row_width * backing.element_size(),
        block_stride=block_stride * backing.element_size(),
        num_blocks=num_blocks,
        block_size=block_size,
    )
    original = torch.randn(
        num_blocks,
        block_size,
        num_kv_heads,
        2 * head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    original_key, original_value = original.split(head_dim, dim=-1)
    if fp8:
        original_key = (original_key.float() / k_scale).to(torch.float8_e4m3fn)
        original_value = (original_value.float() / v_scale).to(torch.float8_e4m3fn)
    stored = torch.cat(
        (original_key.view(storage_dtype), original_value.view(storage_dtype)), dim=-1
    )
    view.cache.copy_(stored.flatten(2))
    attention_cache = view.attention_cache.unflatten(-1, (num_kv_heads, 2 * head_dim))
    key_cache, value_cache = attention_cache.split(head_dim, dim=-1)
    if fp8:
        key_cache = key_cache.view(torch.float8_e4m3fn)
        value_cache = value_cache.view(torch.float8_e4m3fn)
    selected = torch.tensor(
        [[55, 2, 43, -1, -1], [16, 63, 33, 6, 30], [-1, -1, -1, -1, -1]],
        device="cuda",
        dtype=torch.int32,
    ).repeat(11 if fp8 else 1, 1)
    counts = (selected >= 0).sum(dim=1, keepdim=True, dtype=torch.int32)
    physical_rows = torch.where(
        selected >= 0,
        selected // block_size * view.attention_block_stride + selected % block_size,
        -1,
    )
    # Counts stay in the logical packed buffer; resolved rows have no count.
    logical_packed = torch.cat((selected, counts), dim=1)
    num_rows = selected.shape[0]
    q = torch.randn(num_rows, 24, head_dim, device="cuda", dtype=torch.bfloat16)
    output_gate = torch.randn_like(q)
    if fp8:
        q = q.to(torch.float8_e4m3fn)
    token_to_req = torch.zeros(num_rows, device="cuda", dtype=torch.int32)
    identity = torch.arange(num_blocks, device="cuda", dtype=torch.int32)[None]
    expected = _qsa_sparse_paged_attention_reference(
        q,
        original_key,
        original_value,
        selected,
        identity,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(output_gate)

    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        key_cache,
        value_cache,
        physical_rows,
        identity.roll(1, dims=1),
        token_to_req,
        use_prefill_config=False,
        k_scale=k_scale,
        v_scale=v_scale,
        output_gate=output_gate,
        valid_counts=logical_packed[:, -1],
    )

    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@requires_qsa_kernels
@requires_triton_nvfp4_kernel
def test_qsa_nvfp4_triton_consumes_hisparse_physical_indices() -> None:
    """Resolved HiSparse rows into an NVFP4 cache with padded pages bypass the
    logical block table and read only each row's valid count."""
    from vllm.v1.hisparse.runtime import PagedCacheView

    gen = torch.Generator(device="cuda").manual_seed(11)
    num_blocks, block_size, num_kv_heads, cache_head = 4, 16, 2, 144
    row_width = num_kv_heads * 2 * cache_head
    block_stride = (2 * block_size + 1) * row_width
    backing = torch.full(
        (num_blocks * block_stride,), 7, device="cuda", dtype=torch.uint8
    )
    view = PagedCacheView.bind(
        backing,
        dtype=torch.uint8,
        row_width=row_width,
        byte_offset=block_size * row_width,
        block_stride=block_stride,
        num_blocks=num_blocks,
        block_size=block_size,
    )
    attention_cache = view.attention_cache.unflatten(-1, (num_kv_heads, 2 * cache_head))
    key_cache, value_cache = attention_cache.split(cache_head, dim=-1)
    slots = torch.arange(num_blocks * block_size, device="cuda")
    for cache in (key_cache, value_cache):
        rows = torch.randn(
            slots.numel(), num_kv_heads, 256, device="cuda", generator=gen
        ).bfloat16()
        qsa_nvfp4_ops.qsa_store_nvfp4_cache(cache, slots, rows)
    selected = torch.tensor(
        [[55, 2, 43, -1, -1], [16, 63, 33, 6, 30], [-1, -1, -1, -1, -1]],
        device="cuda",
        dtype=torch.int32,
    ).repeat(11, 1)
    counts = (selected >= 0).sum(dim=1, dtype=torch.int32)
    # A valid entry past the count must be ignored.
    selected[0, 3] = 9
    physical_rows = torch.where(
        selected >= 0,
        selected // block_size * view.attention_block_stride + selected % block_size,
        -1,
    )
    num_rows = selected.shape[0]
    q, gate = torch.randn(
        2, num_rows, 16, 256, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    token_to_req = torch.zeros(num_rows, device="cuda", dtype=torch.int32)
    identity = torch.arange(num_blocks, device="cuda", dtype=torch.int32)[None]
    logical = torch.where(
        torch.arange(selected.shape[1], device="cuda") < counts[:, None], selected, -1
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        _dequantize_nvfp4(key_cache),
        _dequantize_nvfp4(value_cache),
        logical,
        identity,
        token_to_req,
        256**-0.5,
    )
    expected = (expected.float() * torch.sigmoid(gate.float())).to(expected.dtype)

    out = torch.empty_like(q)
    qsa_nvfp4_triton(
        q,
        key_cache,
        value_cache,
        physical_rows,
        identity.roll(1, dims=1),
        token_to_req,
        None,
        4,
        out,
        gate,
        valid_counts=counts,
    )

    torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)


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
    qsa_hisparse.expand_qsa_block_indices(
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
    qsa_hisparse.expand_qsa_block_indices(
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


# Low-precision and native QSA routing tests.


def _fake_platform(cap):
    class FakePlatform:
        def is_cuda(self) -> bool:
            return True

        def get_device_capability(self, device_id=0):
            return None if cap is None else tuple(cap)

    return FakePlatform()


def _set_native(monkeypatch, cap=(9, 0), *, feature: bool = True) -> None:
    monkeypatch.setattr(qsa_native, "current_platform", _fake_platform(cap))
    monkeypatch.setattr(qsa_native, "has_flashinfer_qsa_native", lambda: feature)


def test_native_qsa_routing(monkeypatch) -> None:
    fp16, bf16, fp8, u8 = (
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint8,
    )

    def attention(q, kv, out, group_size=4, head_dim=256):
        return qsa_native.native_qsa_attention_routed(
            q, kv, out, group_size=group_size, head_dim=head_dim
        )

    def indexer(
        cache,
        *,
        num_heads=4,
        num_kv_heads=1,
        head_dim=128,
        cache_head_dim=128,
    ):
        return qsa_native.native_qsa_indexer_routed(
            cache,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            cache_head_dim=cache_head_dim,
        )

    for cap, native in (
        (None, False),
        ((7, 4), False),
        ((7, 5), True),
        ((8, 0), True),
        ((9, 0), True),
        ((10, 0), False),
    ):
        _set_native(monkeypatch, cap)
        assert attention(fp16, fp16, fp16) is native
        # FP16 Q over an FP8 cache (no FP8 MMA on SM75/SM80/SM86).
        assert attention(fp16, fp8, fp16) is native
        assert attention(fp16, u8, fp16) is native
        assert attention(fp8, u8, fp16) is native
        assert indexer(fp16) is native
        # BF16 requires major 8, and major 8/9 keep their default BF16 route.
        assert not attention(bf16, bf16, bf16)
        assert not attention(bf16, fp8, bf16)
        assert indexer(bf16) is (native and cap is not None and cap[0] >= 8)
        assert attention(fp8, u8, bf16) is (native and cap is not None and cap[0] >= 8)

    _set_native(monkeypatch, (9, 0))
    for args in (
        (fp16, fp16, fp16, 0, 256),
        (fp16, fp16, fp16, 17, 256),
        (fp16, fp16, fp16, 4, 128),
        (fp16, bf16, fp16, 4, 256),
        (fp16, fp8, bf16, 4, 256),
        (bf16, fp8, fp16, 4, 256),
        (fp8, fp16, fp16, 4, 256),
        (torch.float32, fp16, fp16, 4, 256),
    ):
        q, kv, out, group_size, head_dim = args
        assert not attention(q, kv, out, group_size, head_dim)
    for kwargs in (
        dict(num_heads=0),
        dict(num_heads=9),
        dict(num_kv_heads=2),
        dict(head_dim=64, cache_head_dim=64),
        dict(cache_head_dim=64),
    ):
        assert not indexer(fp16, **kwargs)
    assert not indexer(fp8)
    _set_native(monkeypatch, (9, 0), feature=False)
    assert not attention(fp16, fp16, fp16)
    assert not indexer(fp16)


def test_qsa_q_dtype_does_not_follow_fp8_cache_without_fp8_hardware(
    monkeypatch,
) -> None:
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    class FakePlatform:
        def __init__(self, supports_fp8: bool) -> None:
            self._supports_fp8 = supports_fp8

        def supports_fp8(self) -> bool:
            return self._supports_fp8

    for supports_fp8 in (False, True):
        monkeypatch.setattr(qsa_layer, "current_platform", FakePlatform(supports_fp8))
        fp8_q = torch.float8_e4m3fn if supports_fp8 else torch.float16
        assert qsa_layer._qsa_q_dtype(torch.float16, fp8_cache=True) == fp8_q
        assert qsa_layer._qsa_q_dtype(torch.bfloat16, fp8_cache=True) == (
            torch.float8_e4m3fn if supports_fp8 else torch.bfloat16
        )
        assert qsa_layer._qsa_q_dtype(torch.float16, fp8_cache=False) == torch.float16
        assert qsa_layer._qsa_q_dtype(torch.bfloat16, fp8_cache=False) == torch.bfloat16


def _set_pth_native(monkeypatch, cap=(7, 5), *, signature=True, feature=True):
    _set_native(monkeypatch, cap, feature=feature)
    monkeypatch.setattr(qsa_native, "_flashinfer_qsa_pth_signature", lambda: signature)


def test_native_qsa_pth_routing(monkeypatch) -> None:
    fp16, bf16, fp8 = torch.float16, torch.bfloat16, torch.float8_e4m3fn

    def routed(q, kv, out):
        return qsa_native.native_qsa_attention_routed(
            q, kv, out, group_size=4, head_dim=256, per_token_head=True
        )

    _set_pth_native(monkeypatch, (7, 5))
    assert routed(fp16, fp8, fp16)
    assert not routed(bf16, fp8, bf16)
    assert not routed(fp8, fp8, fp16)
    assert not routed(fp16, fp16, fp16)
    assert not routed(fp16, fp8, bf16)
    # Per-token-head caches bypass the default major 8/9 BF16 preference.
    _set_pth_native(monkeypatch, (8, 0))
    assert routed(bf16, fp8, bf16)
    _set_pth_native(monkeypatch, (9, 0))
    assert routed(fp16, fp8, fp16)
    for cap, signature, feature in (
        ((7, 4), True, True),
        ((10, 0), True, True),
        ((9, 0), False, True),
        ((9, 0), True, False),
    ):
        _set_pth_native(monkeypatch, cap, signature=signature, feature=feature)
        assert not routed(fp16, fp8, fp16)


def test_qsa_pth_sparse_attention_and_warmup(monkeypatch) -> None:
    _set_pth_native(monkeypatch, (7, 5))
    native_calls = []

    def fake_native(*args, **kwargs):
        native_calls.append((args, kwargs))
        return args[8]

    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_attention_native", fake_native)
    monkeypatch.setattr(qsa_ops, "warmup_native_qsa", lambda: None)
    rows, heads, kv_heads, head_dim, page_size = 2, 8, 1, 256, 16
    q = torch.zeros(rows, heads, head_dim, dtype=torch.float16)
    gate = torch.zeros_like(q)
    out = torch.zeros_like(q)
    k_cache = torch.zeros(4, page_size, kv_heads, head_dim, dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros_like(k_cache)
    k_sf = torch.ones(4, page_size, kv_heads, dtype=torch.float32)
    v_sf = torch.ones_like(k_sf)
    indices = torch.zeros(rows, 4, dtype=torch.int32)
    table = torch.zeros(2, 2, dtype=torch.int32)
    token_to_req = torch.zeros(rows, dtype=torch.int32)
    positions = torch.zeros(rows, dtype=torch.int64)
    base = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        indices=indices,
        block_table=table,
        token_to_req=token_to_req,
        use_prefill_config=False,
        out=out,
        output_gate=gate,
        positions=positions,
        compress_ratio=4,
        k_sf=k_sf,
        v_sf=v_sf,
    )

    def call(**overrides):
        return qsa_ops.qsa_sparse_paged_attention(**{**base, **overrides})

    assert call() is out
    args, kwargs = native_calls[-1]
    assert args[0] is q and args[1] is k_cache and args[8] is out
    assert args[10] == pytest.approx(head_dim**-0.5)
    assert args[11] == 1.0
    assert set(kwargs) == {"k_sf", "v_sf"}
    assert kwargs["k_sf"] is k_sf and kwargs["v_sf"] is v_sf
    for overrides, match in (
        ({"v_sf": None}, "both k_sf and v_sf"),
        ({"valid_counts": torch.zeros(rows, dtype=torch.int32)}, "valid_counts"),
        ({"positions": None}, "positions"),
        ({"k_scale": 2.0}, "inline scales"),
        ({"k_sf": k_sf.to(torch.float16)}, "float32"),
        (
            {
                "k_cache": k_cache.to(torch.float16),
                "v_cache": k_cache.to(torch.float16),
            },
            "float8_e4m3fn",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            call(**overrides)
    with pytest.raises(ValueError, match="FP16/BF16 Q"):
        call(q=q.to(torch.float8_e4m3fn))
    for cap, signature in (((10, 0), True), ((7, 5), False)):
        _set_pth_native(monkeypatch, cap, signature=signature)
        with pytest.raises(NotImplementedError, match="FlashInfer native QSA"):
            call()
    _set_pth_native(monkeypatch, (7, 5))
    bf16 = tuple(t.to(torch.bfloat16) for t in (q, gate, out))
    with pytest.raises(NotImplementedError, match="FlashInfer native QSA"):
        call(q=bf16[0], output_gate=bf16[1], out=bf16[2])

    native_calls.clear()
    cache = torch.zeros(2, 1, page_size, 2 * (head_dim + 16), dtype=torch.uint8)
    profiles = qsa_ops.warmup_qsa_sparse_paged_attention(
        cache,
        torch.zeros(1, 2, dtype=torch.int32),
        num_query_heads=heads,
        block_topk=8,
        compress_ratio=4,
        per_token_head=True,
        out_dtype=torch.float16,
        max_num_reqs=2,
        max_num_batched_tokens=4,
        decode_query_len=1,
    )
    assert profiles == ()
    assert len(native_calls) == 3
    for args, kwargs in native_calls:
        assert args[0].shape[1:] == (heads, head_dim)
        assert args[0].dtype == args[8].dtype == torch.float16
        assert kwargs["k_sf"].shape == (2, page_size, 1)
        assert kwargs["v_sf"].dtype == torch.float32
        assert set(kwargs) == {"k_sf", "v_sf"}
    with pytest.raises(ValueError, match="physical indices"):
        qsa_ops.warmup_qsa_sparse_paged_attention(
            cache,
            torch.zeros(1, 2, dtype=torch.int32),
            num_query_heads=heads,
            block_topk=8,
            compress_ratio=4,
            physical_indices=True,
            per_token_head=True,
            out_dtype=torch.float16,
        )


def test_fp8_per_token_head_cache_layout_and_backend() -> None:
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    heads, page, head_dim = 2, 16, 256
    slot_bytes = head_dim + 16
    raw = torch.zeros(2, heads, page, 2 * slot_bytes, dtype=torch.uint8)
    key_slot, value_slot, k_sf, v_sf = qsa_ops.fp8_per_token_head_cache_views(
        raw, head_dim
    )
    assert key_slot.shape == value_slot.shape == (2, page, heads, slot_bytes)
    assert k_sf.shape == v_sf.shape == (2, page, heads)
    assert k_sf.dtype == v_sf.dtype == torch.float32
    assert not k_sf.is_contiguous()
    block, token, head = 1, 3, 1
    k_sf[block, token, head] = 2.5
    v_sf[block, token, head] = 0.25
    assert raw[block, head, token, head_dim : head_dim + 4].view(
        torch.float32
    ).item() == pytest.approx(2.5)
    v_scale = raw[
        block, head, token, slot_bytes + head_dim : slot_bytes + head_dim + 4
    ].view(torch.float32)
    assert v_scale.item() == pytest.approx(0.25)
    key_slot[block, token, head, head_dim + 4 :] = 0xAB
    assert (raw[block, head, token, head_dim + 4 : slot_bytes] == 0xAB).all()
    with pytest.raises(ValueError, match="invalid layout"):
        qsa_ops.fp8_per_token_head_cache_views(raw[..., :-1], head_dim)

    spec = AttentionSpec(
        block_size=page,
        num_kv_heads=heads,
        head_size=head_dim,
        dtype=torch.uint8,
        kv_quant_mode=qsa_layer.KVQuantMode.FP8_PER_TOKEN_HEAD,
    )
    assert qsa_layer.Qwen4ExpQSABackend.supports_per_head_quant_scales()
    custom = qsa_layer.Qwen4ExpQSABackend.customize_spec(spec)
    assert custom.state_content_bytes == 2 * slot_bytes
    assert custom.page_size_bytes == page * heads * 2 * slot_bytes
    owner = SimpleNamespace(
        num_kv_heads=heads,
        head_dim=head_dim,
        kv_cache_torch_dtype=torch.uint8,
        kv_cache_dtype="fp8_per_token_head",
        indexer=SimpleNamespace(output_width=64),
        impl=SimpleNamespace(cache_head_size=slot_bytes, is_nvfp4=False, is_pth=True),
    )
    layer_cfg = qsa_layer.Qwen4ExpQSAAttention.get_kv_cache_config(
        owner, SimpleNamespace(cache_config=SimpleNamespace(block_size=page))
    )
    assert isinstance(layer_cfg.spec, AttentionSpec)
    assert layer_cfg.spec.state_content_bytes == 2 * slot_bytes
    assert layer_cfg.spec.page_size_bytes == page * heads * 2 * slot_bytes

    impl = qsa_layer.Qwen4ExpQSAImpl(
        8, head_dim, head_dim**-0.5, 1, "fp8_per_token_head"
    )
    assert impl.is_pth and impl.cache_head_size == slot_bytes
    cache_rows = torch.zeros(2, page, 2 * slot_bytes, dtype=torch.uint8)
    assert impl.kv_view(cache_rows).shape == (2, 1, page, 2 * slot_bytes)
    with pytest.raises(NotImplementedError, match="head_dim=256"):
        qsa_layer.Qwen4ExpQSAImpl(8, 128, 128**-0.5, 1, "fp8_per_token_head")
    with pytest.raises(NotImplementedError, match="HiSparse"):
        qsa_layer.Qwen4ExpQSAImpl(
            8, head_dim, head_dim**-0.5, 1, "fp8_per_token_head", index_group=object()
        )


def test_fp8_per_token_head_impl_update_and_attend(monkeypatch) -> None:
    import flashinfer

    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    heads, kv_heads, page, head_dim = 8, 2, 16, 256
    slot_bytes = head_dim + 16
    impl = qsa_layer.Qwen4ExpQSAImpl(
        heads, head_dim, head_dim**-0.5, kv_heads, "fp8_per_token_head"
    )
    raw = torch.full((2, kv_heads, page, 2 * slot_bytes), 0xA5, dtype=torch.uint8)
    key = torch.zeros(3, kv_heads, head_dim, dtype=torch.float16)
    value = torch.zeros_like(key)
    slots = torch.tensor([0, 1, 17], dtype=torch.int64)
    writer_calls = []
    monkeypatch.setattr(
        flashinfer,
        "fp8_token_head_quantize_append_paged_kv_cache_with_slot_mapping",
        lambda *args, **kwargs: writer_calls.append((args, kwargs)),
    )
    impl.do_kv_cache_update(None, key, value, raw, slots)
    assert len(writer_calls) == 1
    args, kwargs = writer_calls[0]
    assert args[0] is key and args[1] is value and args[2] is slots
    key_slot, value_slot = args[3]
    k_sf, v_sf = args[4]
    assert key_slot.shape == value_slot.shape == (2, page, kv_heads, slot_bytes)
    assert key_slot.dtype == value_slot.dtype == torch.uint8
    assert k_sf.shape == v_sf.shape == (2, page, kv_heads)
    assert k_sf.dtype == v_sf.dtype == torch.float32
    assert key_slot.data_ptr() == raw.data_ptr()
    assert value_slot.data_ptr() == raw.data_ptr() + slot_bytes
    assert k_sf.data_ptr() == raw.data_ptr() + head_dim
    assert v_sf.data_ptr() == raw.data_ptr() + slot_bytes + head_dim
    assert kwargs == {"kv_layout": "NHD", "kv_data_type": "e4m3"}

    attend_calls = []
    monkeypatch.setattr(
        qsa_ops,
        "qsa_sparse_paged_attention",
        lambda *args, **kwargs: attend_calls.append((args, kwargs)),
    )
    layer = SimpleNamespace(
        q_dtype=torch.float16, indexer=SimpleNamespace(compress_ratio=4)
    )
    q = torch.zeros(2, heads, head_dim, dtype=torch.float16)
    gate = torch.zeros_like(q)
    out = torch.zeros_like(q)
    indices = torch.zeros(2, 4, dtype=torch.int32)
    table = torch.zeros(2, 2, dtype=torch.int32)
    token_to_req = torch.zeros(2, dtype=torch.int32)
    positions = torch.zeros(2, dtype=torch.int64)
    impl.attend(
        layer, q, raw, indices, table, token_to_req, False, out, gate, positions
    )
    assert len(attend_calls) == 1
    args, kwargs = attend_calls[0]
    assert args[0] is q and args[1].dtype == args[2].dtype == torch.float8_e4m3fn
    assert args[1].shape == args[2].shape == (2, page, kv_heads, head_dim)
    assert args[7] is out
    assert kwargs["output_gate"] is gate and kwargs["positions"] is positions
    assert kwargs["compress_ratio"] == 4
    assert kwargs["k_sf"].shape == kwargs["v_sf"].shape == (2, page, kv_heads)
    assert "k_scale" not in kwargs and "v_scale" not in kwargs
    with pytest.raises(NotImplementedError, match="HiSparse"):
        impl.attend(
            layer,
            q,
            raw,
            indices,
            table,
            token_to_req,
            False,
            out,
            gate,
            positions,
            valid_counts=torch.zeros(2, dtype=torch.int32),
        )
    with pytest.raises(NotImplementedError, match="FP16/BF16 Q"):
        impl.attend(
            layer,
            q.to(torch.float8_e4m3fn),
            raw,
            indices,
            table,
            token_to_req,
            False,
            out,
            gate,
            positions,
        )


def test_qsa_indexer_uses_model_dtype_for_index_cache(monkeypatch) -> None:
    from vllm.models.qwen4_exp.nvidia import qsa_indexer as qsa_indexer_mod

    class StubLayer(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    captured = {}

    def make_cache(tag):
        def build(*args, **kwargs):
            captured[tag] = kwargs
            return StubLayer()

        return build

    monkeypatch.setattr(qsa_indexer_mod, "ReplicatedLinear", make_cache("linear"))
    monkeypatch.setattr(qsa_indexer_mod, "GemmaRMSNorm", make_cache("norm"))
    monkeypatch.setattr(qsa_indexer_mod, "QSARawKeyCache", make_cache("raw"))
    monkeypatch.setattr(
        qsa_indexer_mod, "QSACompressedKeyCache", make_cache("compressed")
    )
    config = SimpleNamespace(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=16,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    for dtype in (torch.float16, torch.bfloat16):
        captured.clear()
        cache_config = SimpleNamespace(
            cache_dtype="fp8_per_token_head", kv_cache_dtype_skip_layers=[]
        )
        vllm_config = SimpleNamespace(
            cache_config=cache_config,
            model_config=SimpleNamespace(dtype=dtype, uses_mrope=False),
            kernel_config=SimpleNamespace(sparse_indexer_topk_backend="persistent"),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
            attention_config=SimpleNamespace(
                resolve_indexer_kv_dtype=lambda default: default
            ),
        )
        indexer = qsa_indexer_mod.QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=0,
            rotary_emb=SimpleNamespace(rotary_dim=64, is_neox_style=False),
            prefix="model.layers.0.self_attn.indexer",
        )
        assert indexer.indexer_dtype == dtype
        assert captured["raw"]["dtype"] == dtype
        assert captured["compressed"]["dtype"] == dtype


@requires_qsa_kernels
@pytest.mark.parametrize("q_dtype", [torch.float16, torch.bfloat16])
def test_qsa_fp8_per_token_head_writer_and_native_attention(q_dtype) -> None:
    """Inline pth layout writes and reads through native FlashInfer QSA."""
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    raw_cap = current_platform.get_device_capability()
    if raw_cap is None:
        pytest.skip("Native QSA FP8 per-token-head requires SM75-SM90")
    cap = (raw_cap[0], raw_cap[1])
    if not ((7, 5) <= cap < (10, 0)):
        pytest.skip("Native QSA FP8 per-token-head requires SM75-SM90")
    if q_dtype == torch.bfloat16 and cap[0] < 8:
        pytest.skip("Native BF16 requires SM80+")
    if not qsa_native._flashinfer_qsa_pth_signature():
        pytest.skip("FlashInfer native QSA per-token-head support is unavailable")

    device = torch.device("cuda")
    num_blocks, page_size, kv_heads, q_heads = 4, 16, 2, 8
    head_dim, slot_bytes = 256, 272
    raw = torch.full(
        (num_blocks, kv_heads, page_size, 2 * slot_bytes),
        0xA5,
        dtype=torch.uint8,
        device=device,
    )
    total = num_blocks * page_size
    amplitudes = torch.linspace(0.25, 3.0, total, device=device).view(-1, 1, 1)
    key = (torch.randn(total, kv_heads, head_dim, device=device) * amplitudes).to(
        q_dtype
    )
    value = (
        torch.randn(total, kv_heads, head_dim, device=device) * amplitudes.flip(0)
    ).to(q_dtype)
    slots = torch.arange(total, dtype=torch.int32, device=device)
    slots[-1] = -1
    impl = qsa_layer.Qwen4ExpQSAImpl(
        q_heads, head_dim, head_dim**-0.5, kv_heads, "fp8_per_token_head"
    )
    impl.do_kv_cache_update(None, key, value, raw, slots)
    torch.accelerator.synchronize()
    key_slot, value_slot, k_sf, v_sf = qsa_ops.fp8_per_token_head_cache_views(
        raw, head_dim
    )
    assert (key_slot[..., head_dim + 4 :] == 0xA5).all()
    assert (value_slot[..., head_dim + 4 :] == 0xA5).all()
    assert (raw[-1, :, -1] == 0xA5).all()
    k_deq = key_slot[..., :head_dim].view(torch.float8_e4m3fn).float() * k_sf.unsqueeze(
        -1
    )
    v_deq = value_slot[..., :head_dim].view(
        torch.float8_e4m3fn
    ).float() * v_sf.unsqueeze(-1)
    written = torch.ones(total, dtype=torch.bool, device=device)
    written[-1] = False
    assert (k_sf.reshape(total, kv_heads)[written] > 0).all()
    torch.testing.assert_close(
        k_deq.reshape(total, kv_heads, head_dim)[written],
        key[written].float(),
        rtol=0.08,
        atol=0.02,
    )
    torch.testing.assert_close(
        v_deq.reshape(total, kv_heads, head_dim)[written],
        value[written].float(),
        rtol=0.08,
        atol=0.02,
    )

    rows = 4
    block_indices = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, -1],
            [0, 1, 2, 3, 4, 5, 6, -1],
            [0, 1, 2, 3, 4, 5, -1, -1],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int32,
        device=device,
    )
    positions = torch.tensor([30, 29, 27, 31], dtype=torch.int64, device=device)
    table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=device)
    logical = qsa_hisparse.expand_qsa_logical_indices(block_indices, positions, 4)[
        :, :-1
    ]
    q = torch.randn(rows, q_heads, head_dim, device=device).to(q_dtype)
    gate = torch.randn(rows, q_heads, head_dim, device=device).to(q_dtype)
    out = torch.empty_like(q)
    actual = qsa_ops.qsa_sparse_paged_attention(
        q,
        key_slot[..., :head_dim].view(torch.float8_e4m3fn),
        value_slot[..., :head_dim].view(torch.float8_e4m3fn),
        block_indices,
        table,
        token_to_req,
        False,
        out,
        output_gate=gate,
        positions=positions,
        compress_ratio=4,
        k_sf=k_sf,
        v_sf=v_sf,
    )
    assert actual is out
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_deq,
        v_deq,
        logical,
        table,
        token_to_req,
        head_dim**-0.5,
        out_dtype=q_dtype,
    )
    expected = (expected.float() * torch.sigmoid(gate.float())).to(q_dtype)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    profiles = qsa_ops.warmup_qsa_sparse_paged_attention(
        raw,
        table,
        num_query_heads=q_heads,
        block_topk=8,
        compress_ratio=4,
        per_token_head=True,
        out_dtype=q_dtype,
        max_num_reqs=2,
        max_num_batched_tokens=4,
        decode_query_len=1,
    )
    assert profiles == ()


@requires_qsa_kernels
def test_qsa_fp8_cache_keeps_activation_dtype_q_without_fp8_hardware() -> None:
    """On hardware without FP8 MMA, Q stays FP16 over an FP8 KV cache."""
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    cap = current_platform.get_device_capability()
    if cap is None or tuple(cap) < (7, 5):
        pytest.skip("QSA requires SM75 or newer")
    if current_platform.supports_fp8():
        pytest.skip("FP8-capable hardware keeps FP8 Q with the FP8 cache")
    if not qsa_native.has_flashinfer_qsa_native():
        pytest.skip("FlashInfer native QSA is unavailable")

    device = torch.device("cuda")
    torch.manual_seed(5)
    q_heads, kv_heads, head_dim, page_size, num_blocks = 8, 2, 256, 16, 4
    k_scale, v_scale = 0.5, 2.0
    q = torch.randn(4, q_heads, head_dim, device=device, dtype=torch.float16)
    gate = torch.randn_like(q)
    out = torch.empty_like(q)
    k_fp8 = (
        torch.randn(num_blocks, page_size, kv_heads, head_dim, device=device) / k_scale
    ).to(torch.float8_e4m3fn)
    v_fp8 = (
        torch.randn(num_blocks, page_size, kv_heads, head_dim, device=device) / v_scale
    ).to(torch.float8_e4m3fn)
    # Engine cache layout: [blocks, kv_heads, page_size, 2 * head_dim].
    kv_cache = torch.cat(
        [k_fp8.view(torch.uint8), v_fp8.view(torch.uint8)], dim=-1
    ).transpose(1, 2)
    block_indices = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, -1],
            [0, 1, 2, 3, 4, 5, 6, -1],
            [0, 1, 2, 3, 4, 5, -1, -1],
            [0, 1, 2, 3, 4, 5, 6, 7],
        ],
        dtype=torch.int32,
        device=device,
    )
    positions = torch.tensor([30, 29, 27, 31], dtype=torch.int64, device=device)
    table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32, device=device)
    token_to_req = torch.tensor([0, 1, 1, 0], dtype=torch.int32, device=device)
    logical = qsa_hisparse.expand_qsa_logical_indices(block_indices, positions, 4)[
        :, :-1
    ]
    layer = SimpleNamespace(
        q_dtype=torch.float16,
        _k_scale_float=k_scale,
        _v_scale_float=v_scale,
        indexer=SimpleNamespace(compress_ratio=4),
    )
    impl = qsa_layer.Qwen4ExpQSAImpl(q_heads, head_dim, head_dim**-0.5, kv_heads, "fp8")
    impl.attend(
        layer,
        q,
        kv_cache,
        block_indices,
        table,
        token_to_req,
        False,
        out,
        gate,
        positions,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_fp8,
        v_fp8,
        logical,
        table,
        token_to_req,
        head_dim**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
        out_dtype=torch.float16,
    )
    expected = (expected.float() * torch.sigmoid(gate.float())).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)

    profiles = qsa_ops.warmup_qsa_sparse_paged_attention(
        kv_cache,
        table,
        num_query_heads=q_heads,
        block_topk=8,
        compress_ratio=4,
        out_dtype=torch.float16,
        max_num_reqs=2,
        max_num_batched_tokens=4,
        decode_query_len=1,
    )
    assert profiles == ()


def _indexer_logits_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible: torch.Tensor,
    logits_width: int,
    query_start_loc: torch.Tensor,
) -> torch.Tensor:
    rows, head_dim = q.shape[0], q.shape[-1]
    out = torch.zeros((rows, logits_width), dtype=torch.float32, device=q.device)
    lengths = query_start_loc[1:] - query_start_loc[:-1]
    row_to_req = torch.repeat_interleave(
        torch.arange(page_table.shape[0], device=q.device), lengths.long()
    )
    offsets = torch.arange(k_cache.shape[1], device=q.device)
    for row in range(rows):
        pages = page_table[row_to_req[row]].long()
        keys = k_cache[pages[:, None], offsets[None, :], 0].reshape(-1, head_dim)
        logits = torch.relu(
            torch.einsum("hd,nd->nh", q[row].float(), keys.float())
        ).sum(dim=-1)
        width = min(int(visible[row].item()), logits_width)
        out[row, :width] = logits[:width]
    return out


@requires_qsa_kernels
def test_indexer_triton_low_precision_logits_and_selection(monkeypatch) -> None:
    from vllm import envs

    monkeypatch.setattr(
        qsa_indexer_ops, "native_qsa_indexer_routed", lambda *a, **k: False
    )
    heads, head_dim, page_size, pages_per_req = 4, 128, 4, 8
    query_lens = [2, 4]
    rows = sum(query_lens)
    logits_width = 16
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(23)
        num_pages = len(query_lens) * pages_per_req
        q = torch.randn(rows, heads, head_dim, device="cuda", dtype=dtype)
        k_cache = torch.randn(
            num_pages, page_size, 1, head_dim, device="cuda", dtype=dtype
        )
        page_table = torch.randperm(
            num_pages, device="cuda", dtype=torch.int32
        ).reshape(len(query_lens), pages_per_req)
        backing = torch.tensor(
            [[-1, 0, query_lens[0], rows, -1]], device="cuda", dtype=torch.int32
        )
        query_start_loc = backing[0, 1:-1]
        assert query_start_loc.is_contiguous()
        visible = torch.tensor([10, 14, 6, 8, 12, 4], device="cuda", dtype=torch.int32)
        expected_logits = _indexer_logits_reference(
            q, k_cache, page_table, visible, logits_width, query_start_loc
        )
        workspace = torch.empty(rows * logits_width, device="cuda", dtype=torch.float32)
        for query_offset, num_queries in ((0, rows), (2, 3)):
            workspace.zero_()
            actual = qsa_indexer_ops._prefill_logits(
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible,
                workspace,
                max(query_lens),
                logits_width,
                query_offset,
                num_queries,
            )
            torch.accelerator.synchronize()
            expected = expected_logits[query_offset : query_offset + num_queries]
            mask = (
                torch.arange(logits_width, device="cuda")[None, :]
                < visible[query_offset : query_offset + num_queries, None]
            )
            torch.testing.assert_close(
                actual[mask], expected[mask], rtol=3e-3, atol=3e-3
            )

        decode_rows, decode_query_len = 4, 2
        decode_block_topk = 2048 // 4
        decode_out = torch.empty(
            decode_rows, decode_block_topk, device="cuda", dtype=torch.int32
        )
        qsa_indexer_ops.qsa_select_paged_decode(
            q[:decode_rows],
            k_cache,
            page_table,
            visible[:decode_rows],
            2048,
            4,
            decode_query_len,
            decode_out,
        )
        torch.accelerator.synchronize()
        for row in range(decode_rows):
            width = min(decode_block_topk, int(visible[row].item()))
            selected = decode_out[row][decode_out[row] >= 0].long()
            assert selected.numel() == width
            expected = torch.topk(expected_logits[row, :width], width).indices
            torch.testing.assert_close(
                expected_logits[row, selected].sort().values,
                expected_logits[row, expected].sort().values,
                rtol=3e-3,
                atol=3e-3,
            )

        token_topk, compress_ratio = 2048, 4
        block_topk = token_topk // compress_ratio
        out = torch.empty(rows, block_topk, device="cuda", dtype=torch.int32)
        monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 0)
        qsa_indexer_ops.qsa_select_paged_prefill(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible,
            token_topk,
            compress_ratio,
            max(query_lens),
            out,
            64,
        )
        torch.accelerator.synchronize()
        for row in range(rows):
            width = min(block_topk, int(visible[row].item()))
            selected = out[row][out[row] >= 0].long()
            assert selected.numel() == width
            expected = torch.topk(expected_logits[row, :width], width).indices
            torch.testing.assert_close(
                expected_logits[row, selected].sort().values,
                expected_logits[row, expected].sort().values,
                rtol=3e-3,
                atol=3e-3,
            )


@requires_qsa_kernels
def test_indexer_native_dispatch_and_warmup(monkeypatch) -> None:
    import flashinfer

    calls = []

    def fake_decode(q, k_cache, page_table, visible_blocks, logits, decode_query_len):
        calls.append(("decode", q.dtype, k_cache.dtype, decode_query_len))

    def fake_prefill(
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        max_query_len,
        query_offset,
        num_queries,
    ):
        calls.append(("prefill", q.dtype, k_cache.dtype, num_queries))

    monkeypatch.setattr(flashinfer, "qsa_paged_mqa_logits", fake_decode, raising=False)
    monkeypatch.setattr(
        flashinfer, "qsa_paged_mqa_prefill_logits", fake_prefill, raising=False
    )
    monkeypatch.setattr(
        qsa_indexer_ops, "native_qsa_indexer_routed", lambda *a, **k: True
    )
    monkeypatch.setattr(qsa_indexer_ops, "_topk", lambda *a, **k: None)
    rows, heads, head_dim, dtype = 2, 4, 128, torch.float16
    page_table = torch.zeros(1, 2, dtype=torch.int32)
    visible = torch.tensor([8, 12], dtype=torch.int32)
    q = torch.randn(rows, heads, head_dim, dtype=dtype)
    k_cache = torch.randn(2, 4, 1, head_dim, dtype=dtype)
    qsa_indexer_ops.qsa_select_paged_decode(
        q,
        k_cache,
        page_table,
        visible,
        64,
        4,
        2,
        torch.empty(rows, 16, dtype=torch.int32),
    )
    assert calls == [("decode", dtype, dtype, 2)]
    calls.clear()
    qsa_indexer_ops._prefill_logits(
        q,
        k_cache,
        page_table,
        torch.tensor([0, rows], dtype=torch.int32),
        visible,
        torch.empty(rows * 8, dtype=torch.float32),
        rows,
        8,
        0,
        rows,
    )
    assert calls == [("prefill", dtype, dtype, rows)]
    native_warmups = []
    monkeypatch.setattr(
        qsa_indexer_ops, "warmup_native_qsa", lambda: native_warmups.append(1)
    )
    assert (
        qsa_indexer_ops.warmup_qsa_mqa_paged_decode(
            k_cache,
            page_table,
            num_heads=heads,
            head_dim=head_dim,
            max_decode_query_len=2,
            max_num_reqs=1,
            max_num_batched_tokens=8,
        )
        == ()
    )
    assert native_warmups == [1]


@requires_qsa_kernels
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_large_magnitude_triton_attention_and_indexer(
    monkeypatch, dtype
) -> None:
    monkeypatch.setattr(
        qsa_ops, "native_qsa_attention_routed", lambda *args, **kwargs: False
    )
    monkeypatch.setattr(
        qsa_indexer_ops, "native_qsa_indexer_routed", lambda *args, **kwargs: False
    )
    rows, heads, head_dim = 4, 4, 256
    page_size = 16
    # A float16 accumulator would overflow: 128 * 128 * 256 > 65504.
    assert torch.finfo(torch.float16).max < 128.0 * 128.0 * head_dim
    q = torch.full((rows, heads, head_dim), 128.0, device="cuda", dtype=dtype)
    k_cache = torch.full((4, page_size, 1, head_dim), 128.0, device="cuda", dtype=dtype)
    v_cache = torch.randn_like(k_cache) * 4
    gate = torch.randn(rows, heads, head_dim, device="cuda", dtype=dtype) * 32
    block_indices = torch.zeros(rows, 2, device="cuda", dtype=torch.int32)
    positions = torch.full((rows,), 15, device="cuda", dtype=torch.int64)
    block_table = torch.arange(4, device="cuda", dtype=torch.int32)[None, :]
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    logical = torch.empty((rows, 2 * 4 + 3), dtype=torch.int32, device="cuda")
    qsa_hisparse.expand_qsa_block_indices(block_indices, positions, 4, logical)
    expected = (
        _qsa_sparse_paged_attention_reference(
            q,
            k_cache,
            v_cache,
            logical,
            block_table,
            token_to_req,
            head_dim**-0.5,
            out_dtype=dtype,
        )
        * torch.sigmoid(gate.float())
    ).to(dtype)
    out = qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_indices,
        block_table,
        token_to_req,
        False,
        output_gate=gate,
        positions=positions,
        compress_ratio=4,
    )
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=0.25)

    # A float16 accumulator would overflow: 64 * 80 * 128 > 65504.
    assert torch.finfo(torch.float16).max < 64.0 * 80.0 * 128
    q_idx = torch.full((4, 4, 128), 64.0, device="cuda", dtype=dtype)
    k_idx = torch.full((4, page_size, 1, 128), 64.0, device="cuda", dtype=dtype)
    k_idx[0, 0, 0, :] = 80.0
    table_idx = torch.arange(4, device="cuda", dtype=torch.int32)[None, :]
    visible = torch.full((4,), 16, device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    expected_idx = _indexer_logits_reference(q_idx, k_idx, table_idx, visible, 16, qsl)
    actual = qsa_indexer_ops._prefill_logits(
        q_idx,
        k_idx,
        table_idx,
        qsl,
        visible,
        torch.empty(4 * 16, dtype=torch.float32, device="cuda"),
        4,
        16,
        0,
        4,
    )
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected_idx, rtol=1e-5, atol=1.0)


def test_small_shared_memory_kernel_configs(monkeypatch) -> None:
    for name in ("_is_sm120", "_is_sm121", "_is_sm90", "_is_sm100", "_is_sm80"):
        monkeypatch.setattr(qsa_ops, name, lambda: False)
    monkeypatch.setattr(qsa_ops, "has_small_shared_memory", lambda: False)
    assert qsa_ops._select_config(512, 1, False, 512, False)[0] == 64
    monkeypatch.setattr(qsa_ops, "has_small_shared_memory", lambda: True)
    assert qsa_ops._select_config(512, 1, False, 512, False)[0] == 32
    assert qsa_ops._select_config(1, 1, False, 512, False)[0] == 32
    monkeypatch.setattr(
        qsa_indexer_ops,
        "current_platform",
        SimpleNamespace(is_device_capability_family=lambda family: False),
    )
    monkeypatch.setattr(qsa_indexer_ops, "has_small_shared_memory", lambda: False)
    assert qsa_indexer_ops._prefill_triton_config(torch.float16, 8) == (32, 2, 8)
    assert qsa_indexer_ops._decode_triton_config(torch.float16, 8, 16) == (
        64,
        16,
        2,
    )
    monkeypatch.setattr(qsa_indexer_ops, "has_small_shared_memory", lambda: True)
    assert qsa_indexer_ops._prefill_triton_config(torch.float16, 4) == (16, 1, 4)
    assert qsa_indexer_ops._prefill_triton_config(torch.float16, 8) == (8, 1, 4)
    assert qsa_indexer_ops._prefill_triton_config(torch.bfloat16, 8) == (8, 1, 4)
    assert qsa_indexer_ops._decode_triton_config(torch.float16, 8, 16) == (
        64,
        8,
        2,
    )
    assert qsa_indexer_ops._decode_triton_config(torch.bfloat16, 4, 16) == (
        64,
        16,
        2,
    )


@requires_qsa_kernels
def test_warmup_native_qsa_sparse_attention(monkeypatch) -> None:
    _set_native(monkeypatch, (8, 0))
    native_warmups, native_calls = [], []
    monkeypatch.setattr(qsa_ops, "warmup_native_qsa", lambda: native_warmups.append(1))

    def fake_native(*args, **kwargs):
        native_calls.append(args)
        return args[8]

    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_attention_native", fake_native)
    kv_cache = torch.empty(4, 1, 16, 512, device="cuda", dtype=torch.float16)
    profiles = qsa_ops.warmup_qsa_sparse_paged_attention(
        kv_cache,
        torch.zeros(2, 4, device="cuda", dtype=torch.int32),
        num_query_heads=4,
        block_topk=8,
        compress_ratio=4,
        out_dtype=torch.float16,
        max_num_reqs=2,
        max_num_batched_tokens=8,
        decode_query_len=1,
    )
    assert profiles == ()
    assert native_warmups == [1]
    assert [(args[0].shape[0], args[7]) for args in native_calls] == [
        (1, False),
        (2, False),
        (8, True),
    ]
    for args in native_calls:
        assert args[0].dtype == args[8].dtype == args[9].dtype == torch.float16
        assert all(not isinstance(arg, torch.Tensor) or arg.is_cuda for arg in args)


@requires_qsa_kernels
def test_hisparse_warmup_routes_native_with_device_cache(monkeypatch) -> None:
    from vllm.model_executor.warmup.qwen4_exp_qsa_warmup import (
        qwen4_exp_qsa_triton_warmup,
    )
    from vllm.models.qwen4_exp.nvidia import qsa as qsa_layer

    _set_native(monkeypatch, (8, 0))
    native_warmups, native_calls = [], []
    monkeypatch.setattr(qsa_ops, "warmup_native_qsa", lambda: native_warmups.append(1))

    def fake_native(*args, **kwargs):
        native_calls.append(args)
        return args[8]

    monkeypatch.setattr(qsa_ops, "_qsa_sparse_paged_attention_native", fake_native)

    class FakeIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.compressed_key_cache = SimpleNamespace(
                kv_cache=torch.zeros(4, 16, 1, 128, device="cuda", dtype=torch.float16),
                prefix="layer0.indexer.compressed_key_cache",
            )
            self.compress_ratio = 4
            self.index_n_heads = 4
            self.index_head_dim = 128
            self.block_topk = 8
            self.topk_backend = "persistent"

    def kv_view(rows: torch.Tensor) -> torch.Tensor:
        return rows.unflatten(-1, (1, 512)).transpose(1, 2)

    class FakeOwner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_name = "layer0.attn"
            self.impl = SimpleNamespace(is_nvfp4=False, kv_view=kv_view)
            self.hot_cache = torch.zeros(4, 16, 512, device="cuda", dtype=torch.float16)
            self.index_group = SimpleNamespace(
                physical_kv_cache=lambda _: self.hot_cache
            )
            self.kv_cache = torch.zeros(
                4, 1, 16, 512, dtype=torch.float16
            )  # pinned host pool
            self.kv_cache_torch_dtype = torch.float16
            self.num_heads = 4
            self.head_dim = 256
            self.q_dtype = torch.float16
            self.flashinfer_qsa_supported = False

    monkeypatch.setattr(qsa_indexer, "QSAIndexer", FakeIndexer)
    monkeypatch.setattr(qsa_layer, "Qwen4ExpQSAAttention", FakeOwner)
    monkeypatch.setattr(
        qsa_indexer_ops, "warmup_qsa_mqa_paged_decode", lambda *a, **k: ()
    )
    calls = []
    real_warmup = qsa_ops.warmup_qsa_sparse_paged_attention

    def warmup_attention(kv_cache, *args, **kwargs):
        calls.append((kv_cache, kwargs))
        if kwargs.get("physical_indices"):
            return ()
        return real_warmup(kv_cache, *args, **kwargs)

    monkeypatch.setattr(qsa_ops, "warmup_qsa_sparse_paged_attention", warmup_attention)

    model = torch.nn.Module()
    indexer = FakeIndexer()
    owner = FakeOwner()
    model.add_module("indexer", indexer)
    model.add_module("attn", owner)
    block_table = torch.zeros(2, 4, device="cuda", dtype=torch.int32)
    runner = SimpleNamespace(
        decode_query_len=1,
        max_num_reqs=2,
        max_num_tokens=4,
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=[indexer.compressed_key_cache.prefix]),
                SimpleNamespace(layer_names=[owner.layer_name]),
            ]
        ),
        block_tables=SimpleNamespace(input_block_tables=[block_table, block_table]),
    )
    worker = SimpleNamespace(
        get_model=lambda: model,
        model_runner=runner,
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(dtype=torch.float16, max_model_len=128)
        ),
    )

    qwen4_exp_qsa_triton_warmup(worker)

    assert len(calls) == 2
    assert not calls[0][1].get("physical_indices", False)
    assert calls[1][1]["physical_indices"]
    for kv_cache, _ in calls:
        assert kv_cache.is_cuda
        assert kv_cache.data_ptr() == owner.hot_cache.data_ptr()
    assert native_warmups
    assert native_calls
    for args in native_calls:
        assert all(not isinstance(arg, torch.Tensor) or arg.is_cuda for arg in args)


@requires_qsa_kernels
def test_nvfp4_paged_attention_promotes_fp16(monkeypatch) -> None:
    import flashinfer.sparse as flashinfer_sparse

    from vllm.models.qwen4_exp.nvidia import qsa_hisparse as qsa_hisparse_model
    from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4

    calls, gate_calls = [], []
    monkeypatch.setattr(
        qsa_hisparse_model,
        "expand_qsa_logical_indices",
        lambda blocks, positions, ratio: torch.zeros(
            (blocks.shape[0], blocks.shape[1] * ratio + ratio), dtype=torch.int32
        ),
    )

    def fake_native(
        q,
        k,
        v,
        logical,
        table,
        token_to_req,
        is_prefill,
        out,
        *args,
        output_gate,
        k_sf,
        v_sf,
        backend,
    ):
        calls.append(
            dict(q=q, out=out, gate=output_gate, k=k, k_sf=k_sf, backend=backend)
        )
        out.fill_(1.5)
        return out

    def fake_gate(out, gate):
        gate_calls.append((out, gate))
        out.copy_((out.float() * torch.sigmoid(gate.float())).to(out.dtype))

    monkeypatch.setattr(flashinfer_sparse, "qsa_sparse_paged_attention", fake_native)
    monkeypatch.setattr(qsa_nvfp4, "_run_sigmoid_gate_mul", fake_gate)
    rows, q_heads, dim = 2, 4, 256
    k = torch.zeros(4, 16, 1, dim // 2 + dim // 16, dtype=torch.uint8)
    v = torch.zeros_like(k)
    blocks = torch.zeros(rows, 2, dtype=torch.int32)
    table = torch.zeros(2, 4, dtype=torch.int32)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    positions = torch.tensor([5, 7], dtype=torch.int64)
    for in_dtype in (torch.float16, torch.bfloat16):
        calls.clear()
        gate_calls.clear()
        torch.manual_seed(13)
        q = torch.randn(rows, q_heads, dim, dtype=in_dtype)
        out = torch.empty_like(q)
        gate = torch.randn_like(q)
        qsa_nvfp4.qsa_nvfp4_paged_attention(
            q, k, v, blocks, table, token_to_req, positions, 4, False, out, gate
        )
        assert len(calls) == 1
        call = calls[0]
        assert call["q"].dtype == call["out"].dtype == call["gate"].dtype
        assert call["q"].dtype == torch.bfloat16
        assert call["k"].shape[-1] == dim // 2
        assert call["k_sf"].dtype == torch.float8_e4m3fn
        assert call["backend"] == "default"
        if in_dtype == torch.float16:
            assert torch.equal(call["q"], q.to(torch.bfloat16))
            assert torch.equal(call["gate"], torch.full_like(q, 32.0))
            assert len(gate_calls) == 1
            assert gate_calls[0][0] is out
            torch.testing.assert_close(
                out, (1.5 * torch.sigmoid(gate.float())).half(), rtol=0, atol=0
            )
        else:
            assert torch.equal(call["gate"], gate)
            assert not gate_calls
            assert torch.equal(out, torch.full_like(out, 1.5))
    with pytest.raises(NotImplementedError):
        qsa_nvfp4.qsa_nvfp4_paged_attention(
            q,
            k,
            v,
            blocks,
            table,
            token_to_req,
            positions,
            4,
            False,
            out,
            gate.float(),
        )


@requires_qsa_kernels
def test_nvfp4_primts_attention_promotes_fp16(monkeypatch) -> None:
    import flashinfer.attention.prims_ts as primts_ts

    from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4

    plans, runs, gate_calls = [], [], []

    class FakeWrapper:
        def plan(self, *args, **kwargs):
            plans.append(kwargs)

        def run(self, q, kv, table, block_ids, token_to_req, positions, **kwargs):
            runs.append(dict(q=q, out=kwargs["out"]))
            kwargs["out"].fill_(3.0)

    def fake_gate(out, gate):
        gate_calls.append((out, gate))

    monkeypatch.setattr(qsa_nvfp4, "qsa_nvfp4_workspace_size", lambda *args: 256)
    monkeypatch.setattr(
        qsa_nvfp4.torch.cuda, "is_current_stream_capturing", lambda: False
    )
    monkeypatch.setattr(primts_ts, "QTokenKvBlockSparsePagedTSWrapper", FakeWrapper)
    monkeypatch.setattr(qsa_nvfp4, "_run_sigmoid_gate_mul", fake_gate)
    rows, q_heads, kv_heads, head_dim = 2, 4, 1, 256
    blocks, page, block_topk, compress_ratio = 4, 16, 2, 4
    k = torch.zeros(
        blocks, page, kv_heads, head_dim + head_dim // 16, dtype=torch.uint8
    )
    v = torch.zeros_like(k)
    block_ids = torch.zeros(rows, block_topk, dtype=torch.int32)
    table = torch.zeros(2, 4, dtype=torch.int32)
    token_to_req = torch.tensor([0, 1], dtype=torch.int32)
    positions = torch.tensor([5, 7], dtype=torch.int64)
    old_plans = dict(qsa_nvfp4._primts_plans)
    try:
        for in_dtype in (torch.float16, torch.bfloat16):
            plans.clear()
            runs.clear()
            gate_calls.clear()
            torch.manual_seed(17)
            q = torch.randn(rows, q_heads, head_dim, dtype=in_dtype)
            out = torch.empty_like(q)
            gate = torch.randn_like(q)
            metadata = SimpleNamespace(
                group=1,
                routes=rows,
                query_layout=(),
                eager_plan_limit=8,
                prefill_plan_limit=8,
                max_seq_len=64,
                workspace_buffer=torch.zeros(256, dtype=torch.uint8),
                cache_group=("test", str(in_dtype)),
                _qo_indptr=None,
            )
            qsa_nvfp4._primts_plans.clear()
            qsa_nvfp4.qsa_nvfp4_primts_attention(
                q,
                k,
                v,
                block_ids,
                table,
                token_to_req,
                positions,
                metadata,
                compress_ratio,
                False,
                out,
                gate,
                force_single_query=True,
            )
            assert len(plans) == 1
            assert plans[0]["q_dtype"] == plans[0]["out_dtype"] == torch.bfloat16
            assert plans[0]["kv_dtype"] == torch.uint8
            assert len(runs) == 1 and runs[0]["q"].dtype == torch.bfloat16
            assert torch.equal(
                runs[0]["q"].reshape_as(q), q.to(torch.bfloat16).contiguous()
            )
            assert runs[0]["out"].dtype == torch.bfloat16
            assert out.dtype == in_dtype
            assert torch.equal(out, torch.full_like(out, 3.0))
            assert len(gate_calls) == 1
            assert gate_calls[0][0] is out
            assert gate_calls[0][1].dtype == in_dtype
            with pytest.raises(NotImplementedError):
                qsa_nvfp4.qsa_nvfp4_primts_attention(
                    q,
                    k,
                    v,
                    block_ids,
                    table,
                    token_to_req,
                    positions,
                    metadata,
                    compress_ratio,
                    False,
                    out,
                    gate.float(),
                    force_single_query=True,
                )
    finally:
        qsa_nvfp4._primts_plans.clear()
        qsa_nvfp4._primts_plans.update(old_plans)


def test_flashinfer_qsa_dtype_support_and_workspace(monkeypatch) -> None:
    import flashinfer.attention.prims_ts as primts_ts

    from vllm.models.qwen4_exp.nvidia.ops import qsa_flashinfer

    class FakePlatform:
        def __init__(self, sm100: bool = True):
            self.sm100 = sm100

        def is_device_capability_family(self, family: int) -> bool:
            return self.sm100 and family == 100

    monkeypatch.setattr(qsa_flashinfer, "current_platform", FakePlatform())
    monkeypatch.setattr(qsa_flashinfer, "has_flashinfer", lambda: True)
    fp16, bf16, fp8, u8 = (
        torch.float16,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.uint8,
    )

    def supported(kv, q, out, **overrides):
        kwargs = dict(
            block_size=16,
            block_topk=512,
            head_dim=256,
            num_heads=8,
            num_kv_heads=1,
        )
        kwargs.update(overrides)
        return qsa_flashinfer.is_flashinfer_qsa_supported(
            kv,
            kwargs["block_size"],
            kwargs["block_topk"],
            kwargs["head_dim"],
            kwargs["num_heads"],
            kwargs["num_kv_heads"],
            q_dtype=q,
            out_dtype=out,
        )

    assert supported(fp16, fp16, fp16)
    assert supported(bf16, bf16, bf16)
    assert supported(u8, fp8, fp16)
    assert supported(u8, fp8, bf16)
    for args, overrides in (
        ((bf16, fp16, fp16), {}),
        ((fp16, fp16, bf16), {}),
        ((fp16, fp8, bf16), {}),
        ((bf16, fp8, bf16), {}),
        ((u8, fp16, fp16), {}),
        ((bf16, bf16, bf16), {"block_size": 2}),
        ((bf16, bf16, bf16), {"head_dim": 96}),
        ((bf16, bf16, bf16), {"block_topk": 513}),
        ((bf16, bf16, bf16), {"num_heads": 32}),
    ):
        assert not supported(*args, **overrides)
    monkeypatch.setattr(qsa_flashinfer, "current_platform", FakePlatform(sm100=False))
    assert not supported(bf16, bf16, bf16)
    monkeypatch.setattr(qsa_flashinfer, "has_flashinfer", lambda: False)
    assert not supported(bf16, bf16, bf16)

    captured = []
    monkeypatch.setattr(
        primts_ts,
        "get_q_token_kv_block_sparse_workspace_size",
        lambda q, k, table, **kwargs: captured.append((q, k, kwargs)) or 256,
    )
    device = torch.device("cpu")
    assert (
        qsa_flashinfer.get_workspace_size(
            64,
            4,
            8,
            2,
            256,
            16,
            256,
            16,
            512,
            u8,
            device,
            q_dtype=fp8,
            out_dtype=fp16,
        )
        == 256
    )
    q, k, kwargs = captured[-1]
    assert q.dtype == fp8 and k.dtype == fp8
    assert kwargs["out_dtype"] == fp16 and not kwargs["split_kv"]
    assert (
        qsa_flashinfer.get_workspace_size(
            32,
            2,
            4,
            1,
            128,
            16,
            128,
            8,
            64,
            fp16,
            device,
            q_dtype=fp16,
            out_dtype=fp16,
        )
        == 256
    )
    q, k, kwargs = captured[-1]
    assert q.dtype == fp16 and k.dtype == fp16 and kwargs["out_dtype"] == fp16


def test_flashinfer_sparse_paged_prefill_dtype_validation() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
        qsa_sparse_paged_prefill,
    )

    rows, heads, head_dim, page_size, block_size = 1, 4, 256, 16, 4
    query = torch.empty(rows, heads, head_dim, dtype=torch.float16)
    kv_cache = torch.empty(1, 1, page_size, 2 * head_dim, dtype=torch.uint8)
    with pytest.raises(ValueError, match="does not support"):
        qsa_sparse_paged_prefill(
            query,
            kv_cache,
            torch.zeros(2, 4, dtype=torch.int32),
            0,
            torch.tensor([4], dtype=torch.int32),
            torch.zeros(rows, 2, dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int32),
            torch.zeros(rows, dtype=torch.int64),
            torch.tensor([0, rows], dtype=torch.int32),
            block_size,
            64,
            256,
            head_dim**-0.5,
            torch.randn(rows, heads, head_dim, dtype=torch.float16),
            torch.empty(rows, heads, head_dim, dtype=torch.float16),
        )


requires_small_shared_memory = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not qsa_native.has_small_shared_memory()
    or current_platform.is_device_capability_family(100),
    reason="requires a 64 KiB shared-memory device",
)


@requires_qsa_kernels
@requires_small_shared_memory
def test_small_shared_memory_configs_launch(monkeypatch) -> None:
    for dtype in (torch.float16, torch.bfloat16):
        torch.manual_seed(11)
        rows, num_heads, head_dim = 512, 4, 256
        block_topk, compress_ratio = 8, 4
        selection_width = qsa_ops.qsa_selection_width(block_topk, compress_ratio)
        assert qsa_ops._select_config(rows, 1, False, selection_width, False)[0] == 32
        q = torch.randn(rows, num_heads, head_dim, device="cuda", dtype=dtype)
        kv_cache = torch.randn(4, 1, 16, 2 * head_dim, device="cuda", dtype=dtype)
        key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
        gate = torch.randn_like(q)
        indices = torch.zeros(rows, block_topk, device="cuda", dtype=torch.int32)
        positions = torch.zeros(rows, device="cuda", dtype=torch.int64)
        block_table = torch.zeros(1, 4, device="cuda", dtype=torch.int32)
        token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
        monkeypatch.setattr(
            qsa_ops, "native_qsa_attention_routed", lambda *args, **kwargs: False
        )
        actual = qsa_ops.qsa_sparse_paged_attention(
            q,
            key_cache,
            value_cache,
            indices,
            block_table,
            token_to_req,
            False,
            output_gate=gate,
            positions=positions,
            compress_ratio=compress_ratio,
        )
        torch.accelerator.synchronize()
        expected = value_cache[0, 0, 0].float()[None, None, :] * torch.sigmoid(
            gate.float()
        )
        torch.testing.assert_close(actual.float(), expected, rtol=2e-2, atol=2e-2)

        page_size, table_width = 16, 2
        k_cache = torch.randn(2, page_size, 1, 128, device="cuda", dtype=dtype)
        page_table = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        logits_width = table_width * page_size
        monkeypatch.setattr(
            qsa_indexer_ops, "native_qsa_indexer_routed", lambda *args, **kwargs: False
        )
        query_rows = 32
        query_start_loc = torch.tensor(
            [0, query_rows], device="cuda", dtype=torch.int32
        )
        visible = torch.full(
            (query_rows,), logits_width, device="cuda", dtype=torch.int32
        )
        workspace = torch.empty(
            query_rows * logits_width, dtype=torch.float32, device="cuda"
        )
        for heads, expected_tile in ((4, 16), (8, 8)):
            assert qsa_indexer_ops._prefill_triton_config(k_cache.dtype, heads) == (
                expected_tile,
                1,
                4,
            )
            q = torch.randn(query_rows, heads, 128, device="cuda", dtype=dtype)
            logits = qsa_indexer_ops._prefill_logits(
                q,
                k_cache,
                page_table,
                query_start_loc,
                visible,
                workspace,
                query_rows,
                logits_width,
                0,
                query_rows,
            )
            torch.accelerator.synchronize()
            expected_logits = _indexer_logits_reference(
                q, k_cache, page_table, visible, logits_width, query_start_loc
            )
            torch.testing.assert_close(logits, expected_logits, rtol=2e-2, atol=2e-2)

        # Decode rows beyond the query tile are split across programs.
        num_requests, decode_query_len, heads = 2, 16, 8
        rows = num_requests * decode_query_len
        q = torch.randn(rows, heads, 128, device="cuda", dtype=dtype)
        decode_table = torch.tensor([[0, 1], [1, 0]], device="cuda", dtype=torch.int32)
        visible = torch.full((rows,), logits_width, device="cuda", dtype=torch.int32)
        visible[::3] = 17
        decode_start_loc = torch.arange(
            0, rows + 1, decode_query_len, device="cuda", dtype=torch.int32
        )
        captured_logits = []
        monkeypatch.setattr(
            qsa_indexer_ops,
            "_topk",
            lambda logits, *args, _captured=captured_logits, **kwargs: _captured.append(
                logits
            ),
        )
        qsa_indexer_ops.qsa_select_paged_decode(
            q,
            k_cache,
            decode_table,
            visible,
            32,
            4,
            decode_query_len,
            torch.empty(rows, 8, device="cuda", dtype=torch.int32),
        )
        torch.accelerator.synchronize()
        assert len(captured_logits) == 1
        expected_logits = _indexer_logits_reference(
            q,
            k_cache,
            decode_table,
            visible,
            logits_width,
            decode_start_loc,
        )
        logits = captured_logits[0]
        mask = torch.arange(logits_width, device="cuda")[None, :] < visible[:, None]
        torch.testing.assert_close(
            logits[mask], expected_logits[mask], rtol=2e-2, atol=2e-2
        )
