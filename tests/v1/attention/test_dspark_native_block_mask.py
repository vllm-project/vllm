# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for opt-in native-block attention preservation in DSpark sparse SWA."""

import pytest
import torch

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.platforms import current_platform


def _make_real_dspark_vllm_config(
    *,
    k: int = 7,
    preserve: bool = True,
    use_non_causal: bool = True,
    backend=None,
    enable_lora: bool = False,
    sliding_window: int = 8,
    block_size: int = 64,
    max_model_len: int = 4096,
):
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        LoRAConfig,
        ParallelConfig,
        SchedulerConfig,
        SpeculativeConfig,
    )
    from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config

    hf_cfg = DeepseekV41Config(
        architectures=["DeepseekV4ForCausalLM"],
        text_config={
            "hidden_size": 768,
            "num_hidden_layers": 1,
            "n_routed_experts": 384,
            "num_experts_per_tok": 6,
            "dspark_n_routed_experts": 128,
            "dspark_num_experts_per_tok": 3,
            "dspark_block_size": 5,
            "sliding_window": sliding_window,
            "n_shared_experts": 1,
            "moe_intermediate_size": 128,
            "num_attention_heads": 12,
            "head_dim": 64,
            "vocab_size": 256,
            "max_position_embeddings": max_model_len,
        },
    )
    model_cfg = create_test_model_config(
        hf_cfg, tokenizer_mode="skip", max_model_len=max_model_len
    )
    parallel_cfg = ParallelConfig()
    spec_cfg = SpeculativeConfig(
        method="dspark",
        num_speculative_tokens=k,
        target_model_config=model_cfg,
        target_parallel_config=parallel_cfg,
        dspark_preserve_native_block=preserve,
    )
    cache_cfg = CacheConfig(block_size=block_size, cache_dtype="auto")
    cache_cfg.num_gpu_blocks = 1000
    cache_cfg.num_cpu_blocks = 0
    cache_cfg.kv_cache_layout = "LBNHC"
    return create_test_vllm_config(
        model_config=model_cfg,
        cache_config=cache_cfg,
        parallel_config=parallel_cfg,
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=64,
            max_model_len=max_model_len,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
        attention_config=AttentionConfig(
            backend=backend, use_non_causal=use_non_causal
        ),
        speculative_config=spec_cfg,
        lora_config=LoRAConfig(max_lora_rank=8) if enable_lora else None,
    )


def _reference_dspark_swa_indices(
    *,
    query_start_loc: list[int],
    seq_lens: list[int],
    is_valid_token: list[bool],
    block_table: list[list[int]],
    window_size: int,
    index_width: int,
    block_size: int,
    num_tokens: int,
    token_offset: int = 0,
    native_block_size: int = 0,
    draft_positions: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-Python reference matching ComputeDSparkNoncausalSWAIndicesKernel."""
    num_reqs = len(seq_lens)
    token_to_req: list[int] = []
    for req_idx in range(num_reqs):
        q_len = query_start_loc[req_idx + 1] - query_start_loc[req_idx]
        token_to_req.extend([req_idx] * q_len)

    indices = torch.full((num_tokens, 1, index_width), -1, dtype=torch.int32)
    lens = torch.zeros((num_tokens,), dtype=torch.int32)

    for pid in range(num_tokens):
        token_idx = pid + token_offset
        if not is_valid_token[token_idx]:
            lens[pid] = 0
            continue
        req_idx = token_to_req[token_idx]
        q_start = query_start_loc[req_idx]
        q_end = query_start_loc[req_idx + 1]
        q_len = q_end - q_start
        seq_len = seq_lens[req_idx]
        if native_block_size > 0:
            assert draft_positions is not None
            prefix_len = draft_positions[q_start]
        else:
            prefix_len = seq_len - q_len

        start_pos = max(prefix_len - window_size, 0)
        end_pos = seq_len
        if native_block_size > 0:
            q_in_block = token_idx - q_start
            if q_in_block < native_block_size:
                end_pos = min(seq_len, prefix_len + native_block_size)

        swa_len = end_pos - start_pos
        lens[pid] = swa_len
        for off in range(swa_len):
            pos = start_pos + off
            blk_idx = pos // block_size
            blk_num = block_table[req_idx][blk_idx]
            indices[pid, 0, off] = blk_num * block_size + (pos % block_size)

    return indices, lens


def _make_positions(
    query_start_loc: list[int],
    prefix_lens: list[int],
    max_model_len: int = 100000,
) -> list[int]:
    positions: list[int] = []
    for req_idx, prefix in enumerate(prefix_lens):
        q_len = query_start_loc[req_idx + 1] - query_start_loc[req_idx]
        for off in range(q_len):
            positions.append(min(prefix + off, max_model_len - 1))
    return positions


def _run_kernel(
    *,
    query_start_loc: list[int],
    seq_lens: list[int],
    is_valid_token: list[bool],
    block_table: list[list[int]],
    window_size: int,
    index_width: int,
    block_size: int,
    num_tokens: int,
    token_offset: int = 0,
    native_block_size: int = 0,
    draft_positions: list[int] | None = None,
    row_pad_cols: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    from vllm.v1.attention.backends.mla.sparse_swa import (
        _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL,
    )

    device = torch.device("cuda")
    token_to_req: list[int] = []
    for req_idx in range(len(seq_lens)):
        q_len = query_start_loc[req_idx + 1] - query_start_loc[req_idx]
        token_to_req.extend([req_idx] * q_len)

    backing = torch.full(
        (num_tokens, 1, index_width + row_pad_cols),
        777,
        dtype=torch.int32,
        device=device,
    )
    swa_indices = backing[:, :, :index_width]
    swa_lens = torch.full((num_tokens,), 777, dtype=torch.int32, device=device)
    pos_t = (
        torch.tensor(draft_positions, dtype=torch.int64, device=device)
        if draft_positions is not None
        else None
    )

    _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL(
        swa_indices,
        swa_lens,
        window_size,
        index_width,
        torch.tensor(query_start_loc, dtype=torch.int32, device=device),
        torch.tensor(seq_lens, dtype=torch.int32, device=device),
        torch.tensor(token_to_req, dtype=torch.int32, device=device),
        torch.tensor(is_valid_token, dtype=torch.bool, device=device),
        torch.tensor(block_table, dtype=torch.int32, device=device),
        block_size,
        num_tokens=num_tokens,
        token_offset=token_offset,
        native_block_size=native_block_size,
        draft_positions=pos_t,
    )
    sentinel = backing[:, :, index_width:].cpu() if row_pad_cols > 0 else None
    return swa_indices.cpu(), swa_lens.cpu(), sentinel


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_native_block_mask_backend_whitelist():
    """Exact-class whitelist admits only DeepseekV4FlashMLAAttention when active."""
    from vllm.config.attention import AttentionBackendEnum
    from vllm.models.deepseek_v4.nvidia import model as v4_model
    from vllm.models.deepseek_v41.nvidia import model as v41_model

    def _cfg(
        backend: AttentionBackendEnum | None,
        mask_active: bool,
        non_causal: bool,
        enable_lora: bool = False,
    ):
        return _make_real_dspark_vllm_config(
            k=7 if mask_active else 5,
            preserve=mask_active,
            use_non_causal=non_causal,
            backend=backend,
            enable_lora=enable_lora,
        )

    cap = current_platform.get_device_capability()
    is_sm12 = cap is not None and cap.major == 12
    is_sm80 = cap == (8, 0)
    expected_v4_fi = (
        v4_model.DeepseekV4FlashInferSM120Attention
        if is_sm12
        else v4_model.DeepseekV4FlashInferMLAAttention
    )
    expected_v41_fi = (
        v41_model.DeepseekV4FlashInferSM120Attention
        if is_sm12
        else v41_model.DeepseekV4FlashInferMLAAttention
    )

    # Explicit FlashInfer rejected when active & non-causal; preserved when
    # mask is inactive or target attention is causal.
    with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
        v4_model._select_dsv4_attn_cls(
            _cfg(AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4, True, True)
        )
    assert (
        v4_model._select_dsv4_attn_cls(
            _cfg(AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4, False, True)
        )
        is expected_v4_fi
    )

    if is_sm80:
        # SM80 DSv4.1 rejects explicit backend choices before whitelist checks,
        # and rejects the Ampere default kernel when native block masking is active.
        with pytest.raises(NotImplementedError):
            v41_model._select_dsv4_attn_cls(
                _cfg(AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, True, True)
            )
        with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
            v41_model._select_dsv4_attn_cls(_cfg(None, True, True))
    else:
        with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
            v41_model._select_dsv4_attn_cls(
                _cfg(AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, True, True)
            )
        assert (
            v41_model._select_dsv4_attn_cls(
                _cfg(AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV41, True, False)
            )
            is expected_v41_fi
        )

        # Explicit MegaAttn rejected when active; LoRA fallback to FlashMLA admitted.
        with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
            v41_model._select_dsv4_attn_cls(
                _cfg(AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41, True, True)
            )
        assert (
            v41_model._select_dsv4_attn_cls(
                _cfg(
                    AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41,
                    True,
                    True,
                    enable_lora=True,
                )
            )
            is v41_model.DeepseekV4FlashMLAAttention
        )

    # Default backend selection on Hopper/SM90 admits FlashMLA; SM120 defaults
    # to FlashInfer and fails fast when native block masking is active.
    if cap == (9, 0):
        assert (
            v4_model._select_dsv4_attn_cls(_cfg(None, True, True))
            is v4_model.DeepseekV4FlashMLAAttention
        )
        assert (
            v41_model._select_dsv4_attn_cls(_cfg(None, True, True))
            is v41_model.DeepseekV4FlashMLAAttention
        )
    elif is_sm12:
        with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
            v4_model._select_dsv4_attn_cls(_cfg(None, True, True))
        with pytest.raises(ValueError, match="DeepseekV4FlashMLAAttention"):
            v41_model._select_dsv4_attn_cls(_cfg(None, True, True))


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_prepare_dflash_inputs_to_capture_passes_positions():
    """DFlash FULL CUDA-graph capture forwards persistent input_buffers.positions."""
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWABackend,
        DeepseekSparseSWAMetadataBuilder,
    )
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        KVCacheConfig,
        KVCacheGroup,
        MLAAttentionSpec,
    )
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBuffers
    from vllm.v1.worker.gpu.spec_decode.dflash.cudagraph import (
        _prepare_dflash_inputs_to_capture,
    )
    from vllm.v1.worker.utils import AttentionGroup

    device = torch.device("cuda")
    block_size = 64
    window = 8
    vllm_cfg = _make_real_dspark_vllm_config(
        k=7,
        preserve=True,
        sliding_window=window,
        block_size=block_size,
    )
    spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
        model_version="deepseek_v4",
    )
    builder = DeepseekSparseSWAMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["layer0"],
        vllm_config=vllm_cfg,
        device=device,
    )
    assert builder.is_dspark is True
    assert builder.dspark_native_block_mask_size == 5

    input_buffers = InputBuffers(max_num_reqs=4, max_num_tokens=32, device=device)
    block_tables = BlockTables(
        block_sizes=[block_size],
        max_num_reqs=4,
        max_num_batched_tokens=32,
        max_num_blocks_per_group=[8],
        device=device,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup({"layer0": spec}, FullAttentionManager.config(), block_size)
        ],
    )
    group = AttentionGroup(
        backend=DeepseekSparseSWABackend,
        layer_names=["layer0"],
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        metadata_builders=[builder],
    )

    state = _prepare_dflash_inputs_to_capture(
        num_reqs=2,
        num_tokens=14,
        input_buffers=input_buffers,
        block_tables=block_tables,
        attn_groups=[[group]],
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        skip_attn=False,
        causal=False,
    )
    assert state.attn_metadata is not None
    md = state.attn_metadata["layer0"]
    assert md.draft_positions is not None
    assert md.draft_positions.data_ptr() == input_buffers.positions.data_ptr()

    # Replay update using real persistent buffers verifies native-block masking.
    input_buffers.seq_lens[:2] = torch.tensor(
        [15, 45], dtype=torch.int32, device=device
    )
    input_buffers.positions[:14] = torch.tensor(
        _make_positions([0, 7, 14], [8, 38]), dtype=torch.int64, device=device
    )
    block_tables.slot_mappings[0, :14] = torch.arange(
        14, dtype=torch.int64, device=device
    )
    builder.update_draft_decode_metadata(md)
    torch.accelerator.synchronize()
    expected_lens = torch.tensor(
        [13, 13, 13, 13, 13, 15, 15, 13, 13, 13, 13, 13, 15, 15],
        dtype=torch.int32,
        device=device,
    )
    assert torch.equal(md.decode_swa_lens, expected_lens)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("native_block_size", [0, 5])
@pytest.mark.parametrize("token_offset", [0, 3])
def test_compute_dspark_noncausal_swa_indices_kernel_cuda(
    native_block_size: int,
    token_offset: int,
):
    """Run the production Triton kernel on CUDA and verify exact index parity."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )

    window_size = 128
    block_size = 64
    num_spec = 8
    index_width = get_dspark_swa_index_width(window_size, num_spec)

    query_start_loc = [0, 8, 12, 17, 18]
    seq_lens = [210, 12, 133, 10]
    prefix_lens = [202, 8, 128, 9]
    is_valid = [True] * 17 + [False]
    block_table = [
        [11, 4, 9, 2],
        [6, 1, 0, 0],
        [8, 5, 3, 0],
        [0, 0, 0, 0],
    ]
    positions = _make_positions(query_start_loc, prefix_lens)
    total_tokens = query_start_loc[-1]
    num_tokens = total_tokens - token_offset

    swa_indices, swa_lens, _ = _run_kernel(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=num_tokens,
        token_offset=token_offset,
        native_block_size=native_block_size,
        draft_positions=positions if native_block_size > 0 else None,
    )
    ref_indices, ref_lens = _reference_dspark_swa_indices(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=num_tokens,
        token_offset=token_offset,
        native_block_size=native_block_size,
        draft_positions=positions if native_block_size > 0 else None,
    )
    assert torch.equal(swa_lens, ref_lens)
    assert torch.equal(swa_indices, ref_indices)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 7, 8])
def test_native_width_boundary_and_empty_context_cuda(k: int):
    """Verify k<=B matches unmasked kernel, k>B masks prefix, and prefix=0 works."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )

    window_size, block_size, native_b = 128, 64, 5
    index_width = get_dspark_swa_index_width(window_size, k)
    query_start_loc = [0, k, 2 * k]
    prefix_lens = [200, 0]
    seq_lens = [200 + k, k]
    is_valid = [True] * (2 * k)
    block_table = [[10, 3, 7, 2], [4, 5, 0, 0]]
    positions = _make_positions(query_start_loc, prefix_lens)

    idx_off, len_off, _ = _run_kernel(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=2 * k,
        native_block_size=0,
    )
    idx_on, len_on, _ = _run_kernel(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=2 * k,
        native_block_size=native_b,
        draft_positions=positions,
    )
    if k <= native_b:
        assert torch.equal(idx_on, idx_off)
        assert torch.equal(len_on, len_off)
    else:
        assert len_on[:native_b].tolist() == [128 + native_b] * native_b
        assert len_on[native_b:k].tolist() == [128 + k] * (k - native_b)
        assert len_on[k : k + native_b].tolist() == [native_b] * native_b
        assert len_on[k + native_b :].tolist() == [k] * (k - native_b)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    ("prefix_len", "is_valid", "expected_lens"),
    [
        (
            252,
            [True, True, True, True, False, False, False],
            [132, 132, 132, 132, 0, 0, 0],
        ),
        (
            250,
            [True, True, True, True, True, True, False],
            [133, 133, 133, 133, 133, 134, 0],
        ),
    ],
)
def test_native_block_partial_padding_near_max_model_len_cuda(
    prefix_len: int,
    is_valid: list[bool],
    expected_lens: list[int],
):
    """Verify truncated blocks at max_model_len=256 keep exact prefix/tail bounds."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )

    window_size, block_size, k, native_b, max_model_len = 128, 64, 7, 5, 256
    index_width = get_dspark_swa_index_width(window_size, k)
    query_start_loc = [0, k]
    seq_lens = [max_model_len]
    block_table = [[10, 20, 30, 40]]
    positions = _make_positions(query_start_loc, [prefix_len], max_model_len)

    idx_on, len_on, _ = _run_kernel(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=k,
        native_block_size=native_b,
        draft_positions=positions,
    )
    ref_idx, ref_len = _reference_dspark_swa_indices(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        is_valid_token=is_valid,
        block_table=block_table,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=k,
        native_block_size=native_b,
        draft_positions=positions,
    )
    assert len_on.tolist() == expected_lens
    assert torch.equal(len_on, ref_len)
    assert torch.equal(idx_on, ref_idx)
    for row, valid in enumerate(is_valid):
        if not valid:
            assert torch.all(idx_on[row] == -1)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_native_block_b1_strided_and_cross_page_cuda():
    """Cover B=1, mixed lengths, strided rows with sentinels, and page boundaries."""
    from vllm.v1.attention.backends.mla.compressor_utils import (
        get_dspark_swa_index_width,
    )

    window_size, block_size, k = 128, 64, 7
    index_width = get_dspark_swa_index_width(window_size, k)

    positions_b1 = _make_positions([0, k], [200])
    idx_b1, len_b1, sentinel = _run_kernel(
        query_start_loc=[0, k],
        seq_lens=[207],
        is_valid_token=[True] * k,
        block_table=[[5, 2, 9, 1]],
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=k,
        native_block_size=1,
        draft_positions=positions_b1,
        row_pad_cols=17,
    )
    assert len_b1.tolist() == [129, 135, 135, 135, 135, 135, 135]
    assert sentinel is not None and torch.all(sentinel == 777)

    prefixes = [63, 64, 65, 127, 128, 129]
    q_lens = [1, 3, 5, 7, 7, 7]
    qsl = [0]
    for ql in q_lens:
        qsl.append(qsl[-1] + ql)
    seq_lens = [p + ql for p, ql in zip(prefixes, q_lens)]
    bt = [[10 + i, 20 + i, 30 + i, 40 + i] for i in range(len(prefixes))]
    pos = _make_positions(qsl, prefixes)
    idx_cp, len_cp, _ = _run_kernel(
        query_start_loc=qsl,
        seq_lens=seq_lens,
        is_valid_token=[True] * qsl[-1],
        block_table=bt,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=qsl[-1],
        native_block_size=5,
        draft_positions=pos,
    )
    ref_idx, ref_len = _reference_dspark_swa_indices(
        query_start_loc=qsl,
        seq_lens=seq_lens,
        is_valid_token=[True] * qsl[-1],
        block_table=bt,
        window_size=window_size,
        index_width=index_width,
        block_size=block_size,
        num_tokens=qsl[-1],
        native_block_size=5,
        draft_positions=pos,
    )
    assert torch.equal(len_cp, ref_len)
    assert torch.equal(idx_cp, ref_idx)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_native_block_requires_draft_positions_cuda():
    """Active native_block_size > 0 rejects missing draft_positions."""
    with pytest.raises(ValueError, match="draft_positions"):
        _run_kernel(
            query_start_loc=[0, 7],
            seq_lens=[207],
            is_valid_token=[True] * 7,
            block_table=[[0, 1, 2, 3]],
            window_size=128,
            index_width=192,
            block_size=64,
            num_tokens=7,
            native_block_size=5,
            draft_positions=None,
        )


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_native_block_cuda_graph_capture_and_replay():
    """Real torch.cuda.CUDAGraph capture + 2x replay matches fresh builds."""
    from tests.v1.attention.test_deepseek_v4_swa_visible import (
        BLOCK_SIZE,
        WINDOW,
        make_batch,
    )
    from vllm.v1.attention.backends.mla.sparse_swa import (
        DeepseekSparseSWAMetadataBuilder,
    )
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    device = torch.device("cuda")
    num_spec = 7
    query_lens = [num_spec] * 3

    def _make_dspark_builder():
        vllm_cfg = _make_real_dspark_vllm_config(
            k=num_spec,
            preserve=True,
            sliding_window=WINDOW,
            block_size=BLOCK_SIZE,
            max_model_len=4096,
        )
        spec = MLAAttentionSpec(
            block_size=BLOCK_SIZE,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            cache_dtype_str="auto",
            model_version="deepseek_v4",
        )
        builder = DeepseekSparseSWAMetadataBuilder(
            kv_cache_spec=spec,
            layer_names=["layer0"],
            vllm_config=vllm_cfg,
            device=device,
        )
        assert builder.is_dspark is True
        assert builder.dspark_native_block_mask_size == 5
        return builder

    def _common(
        seq_lens_list: list[int],
        prefix_lens: list[int],
        *,
        block_offset: int = 0,
        pad_tail_req0: int = 0,
    ):
        qsl, seq_t, _, slot_mapping, bt = make_batch(seq_lens_list, query_lens, device)
        if block_offset:
            bt = bt + block_offset
        if pad_tail_req0:
            slot_mapping[num_spec - pad_tail_req0 : num_spec] = -1
        pos_list = _make_positions(qsl.tolist(), prefix_lens)
        return CommonAttentionMetadata(
            query_start_loc=qsl,
            query_start_loc_cpu=qsl.cpu(),
            seq_lens=seq_t,
            seq_lens_cpu_upper_bound=seq_t.cpu(),
            num_reqs=len(seq_lens_list),
            num_actual_tokens=int(qsl[-1]),
            max_query_len=num_spec,
            max_seq_len=max(seq_lens_list),
            block_table_tensor=bt,
            slot_mapping=slot_mapping,
            positions=torch.tensor(pos_list, dtype=torch.int64, device=device),
            causal=False,
        )

    builder = _make_dspark_builder()
    captured = _common([15, 45, 135], [8, 38, 128])
    md = builder.build(0, captured)

    # Warm up on side stream, then capture real CUDA graph.
    side = torch.cuda.Stream(device=device)
    side.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(side):
        builder.update_draft_decode_metadata(md)
    torch.cuda.current_stream(device=device).wait_stream(side)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        builder.update_draft_decode_metadata(md)

    # Replay 1: reordered physical blocks + partial tail padding on req 0.
    replay1 = _common([135, 12, 95], [130, 5, 88], block_offset=100, pad_tail_req0=2)
    expected1 = _make_dspark_builder().build(0, replay1)
    captured.seq_lens.copy_(replay1.seq_lens)
    captured.block_table_tensor.copy_(replay1.block_table_tensor)
    captured.slot_mapping.copy_(replay1.slot_mapping)
    captured.positions.copy_(replay1.positions)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(md.decode_swa_lens, expected1.decode_swa_lens)
    assert torch.equal(md.decode_swa_indices, expected1.decode_swa_indices)

    # Replay 2: different lengths & blocks ensuring zero stale state.
    replay2 = _common([40, 135, 15], [33, 128, 8], block_offset=200)
    expected2 = _make_dspark_builder().build(0, replay2)
    captured.seq_lens.copy_(replay2.seq_lens)
    captured.block_table_tensor.copy_(replay2.block_table_tensor)
    captured.slot_mapping.copy_(replay2.slot_mapping)
    captured.positions.copy_(replay2.positions)
    graph.replay()
    torch.accelerator.synchronize()
    assert torch.equal(md.decode_swa_lens, expected2.decode_swa_lens)
    assert torch.equal(md.decode_swa_indices, expected2.decode_swa_indices)
