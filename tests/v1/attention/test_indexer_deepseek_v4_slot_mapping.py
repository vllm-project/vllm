# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_vllm_config,
)
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import ParallelConfig, SpeculativeConfig
from vllm.distributed import get_dcp_group
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadataBuilder,
)
from vllm.models.deepseek_v4.sparse_mla import DeepseekV4SparseMLABackend
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4SparseMLABackend as DeepseekV41SparseMLABackend,
)
from vllm.platforms import current_platform
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla import indexer as indexer_module
from vllm.v1.attention.backends.mla.compressor_utils import (
    CompressedSlotMappingKernel,
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.mla.indexer import (
    BuildPrefillChunkMetadataKernel,
    DeepseekV4IndexerBackend,
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV41IndexerBackend,
    get_max_prefill_buffer_size,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    ConvertReqIndexToGlobalIndexKernel,
)
from vllm.v1.kv_cache_interface import (
    MLAAttentionSpec,
    SparseCacheRole,
    compute_layer_kv_cache_shape_bytes,
    get_block_table_width,
)
from vllm.v1.worker.utils import select_common_block_size

DEVICE_TYPE = current_platform.device_type

requires_accelerator = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA, ROCm or XPU device",
)


@requires_accelerator
def test_adaptive_indexer_uses_configured_max_decode_len():
    """GLM adaptive verification may replay wider rows than capture dummy rows."""
    device = torch.device(DEVICE_TYPE)
    num_speculative_tokens = 5
    configured_max_decode_len = num_speculative_tokens + 1

    kv_cache_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    vllm_config = create_vllm_config(
        model_name="vllm/tiny-random-LlamaForCausalLM",
        max_model_len=1024,
    )
    vllm_config.speculative_config = SpeculativeConfig(
        method="ngram",
        num_speculative_tokens=num_speculative_tokens,
        enable_adaptive_verification=True,
    )
    group = new_kv_cache_group(["layer"], kv_cache_spec)
    max_num_blocks = group.max_num_blocks_per_req(vllm_config, 1024)
    block_table_width = get_block_table_width(max_num_blocks, kv_cache_spec.block_size)
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=device,
        block_table_width=block_table_width,
    )

    # The dummy capture rows are at most two tokens wide, but adaptive
    # verification may assign all k+1 tokens to one request during replay.
    query_lens = torch.tensor([2, 2, 2, 2, 1, 1, 1, 1], dtype=torch.int32)
    query_start_loc_cpu = torch.cat(
        (torch.zeros(1, dtype=torch.int32), query_lens.cumsum(0))
    )
    query_start_loc = query_start_loc_cpu.to(device)
    seq_lens = (query_lens + 100).to(device)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        num_reqs=8,
        num_actual_tokens=12,
        max_query_len=2,
        max_seq_len=102,
        block_table_tensor=torch.ones(
            (8, block_table_width), dtype=torch.int32, device=device
        ),
        slot_mapping=torch.arange(12, dtype=torch.int64, device=device),
        causal=True,
    )

    metadata = builder.build(0, common)

    assert metadata.decode is not None
    assert metadata.decode.write_max_decode_len == configured_max_decode_len
    assert not metadata.decode.decode_is_uniform


@requires_accelerator
@pytest.mark.parametrize("query_lens", [[1], [6] * 16, [0, 2, 6, 0, 4], [0, 0, 0]])
@pytest.mark.parametrize("padding", [0, 17])
def test_fused_indexer_decode_metadata(query_lens, padding):
    """Flatten device query boundaries and clear graph padding on every replay."""
    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel

    device = DEVICE_TYPE
    lengths = torch.tensor(query_lens, device=device, dtype=torch.int32)
    qsl = torch.cat(
        [torch.zeros(1, device=device, dtype=torch.int32), lengths.cumsum(0).int()]
    )
    reqs = len(query_lens)
    n = sum(query_lens)
    tokens = n + padding
    capacity = max(tokens, reqs) + 31
    seq = lengths + 4096
    # Exercise block-table row padding and masked columns.
    bt = torch.arange(reqs * 74, device=device, dtype=torch.int32).view(reqs, 74)[
        :, :65
    ]
    out_bt = torch.full((capacity, 69), -99, device=device, dtype=torch.int32)
    outputs = [
        torch.full((capacity,), -99, device=device, dtype=torch.int32) for _ in range(4)
    ]
    out_seq, out_lens, indices, per_req = outputs
    grid = max(reqs, tokens + (capacity - tokens + 255) // 256)
    _indexer_decode_metadata_kernel[(grid,)](
        qsl,
        seq,
        bt,
        out_seq,
        out_bt,
        out_lens,
        indices,
        per_req,
        reqs,
        tokens,
        capacity,
        bt.stride(0),
        out_bt.stride(0),
        BLOCK_COLS=bt.shape[1],
        num_warps=4,
    )
    expected_req = torch.repeat_interleave(torch.arange(reqs, device=device), lengths)
    expected_seq = torch.cat(
        [torch.arange(4097, 4097 + q, device=device) for q in query_lens]
    )
    torch.testing.assert_close(out_seq[:n], expected_seq.int(), rtol=0, atol=0)
    assert torch.count_nonzero(out_seq[n:]) == 0
    torch.testing.assert_close(out_bt[:n, :65], bt[expected_req], rtol=0, atol=0)
    assert torch.count_nonzero(out_bt[n:tokens, :65]) == 0
    torch.testing.assert_close(indices[:n], expected_req.int(), rtol=0, atol=0)
    torch.testing.assert_close(
        indices[n:tokens],
        torch.arange(reqs, reqs + padding, device=device, dtype=torch.int32),
    )
    assert torch.all(out_lens[:tokens] == 1)
    torch.testing.assert_close(per_req[:reqs], lengths)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_indexer_draft_decode_metadata_update_is_capture_safe():
    if not indexer_module.has_deep_gemm():
        pytest.skip("requires DeepGEMM")
    device = torch.device(DEVICE_TYPE)
    num_reqs = 3
    seq_lens = torch.tensor([17, 33, 65], dtype=torch.int32, device=device)
    decode_seq_lens = torch.zeros((num_reqs, 1), dtype=torch.int32, device=device)
    # Block 0 is the reserved null block; live requests allocate block IDs >= 1.
    block_table = torch.arange(
        1, num_reqs * 4 + 1, dtype=torch.int32, device=device
    ).view(num_reqs, 4)
    num_sms = torch.cuda.get_device_properties(device).multi_processor_count
    # SM100's paged MQA logits only take varlen rows.
    indices = (
        torch.arange(num_reqs, dtype=torch.int32, device=device)
        if mqa_logits_use_mx_scales()
        else None
    )
    schedule_metadata = indexer_module.get_paged_mqa_logits_metadata(
        torch.div(seq_lens, 16, rounding_mode="floor").unsqueeze(1),
        64,
        num_sms,
        indices=indices,
    ).clone()

    builder = object.__new__(DeepseekV32IndexerMetadataBuilder)
    builder.dcp_world_size = 1
    builder.compress_ratio = 16
    builder.arange_buffer = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    builder.kv_cache_spec = SimpleNamespace(num_states=64)
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=128,
        slot_mapping=torch.zeros(num_reqs, dtype=torch.int64, device=device),
        num_decodes=num_reqs,
        num_decode_tokens=num_reqs,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=block_table,
            seq_lens=decode_seq_lens,
            decode_lens=torch.zeros(num_reqs, dtype=torch.int32, device=device),
            requires_padding=False,
            schedule_metadata=schedule_metadata,
            indices=indices,
        ),
        block_table=block_table,
    )

    builder.update_draft_decode_metadata(metadata)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        builder.update_draft_decode_metadata(metadata)

    seq_lens.copy_(torch.tensor([32, 48, 80], dtype=torch.int32, device=device))
    graph.replay()
    torch.accelerator.synchronize()

    expected_decode_seq_lens = torch.div(seq_lens, 16, rounding_mode="floor")
    torch.testing.assert_close(decode_seq_lens.flatten(), expected_decode_seq_lens)
    torch.testing.assert_close(
        schedule_metadata,
        indexer_module.get_paged_mqa_logits_metadata(
            expected_decode_seq_lens.unsqueeze(1), 64, num_sms, indices=indices
        ),
    )
    assert metadata.decode is not None
    assert torch.all(metadata.decode.decode_lens == 1)
    expected_slot_mapping = block_table[:, 0].to(torch.int64) * 64 + torch.tensor(
        [1, 2, 4], dtype=torch.int64, device=device
    )
    torch.testing.assert_close(metadata.slot_mapping, expected_slot_mapping)


@requires_accelerator
@pytest.mark.parametrize("compress_ratio", [1, 4])
def test_indexer_draft_decode_refresh_follows_new_batch(monkeypatch, compress_ratio):
    """Without a prior build(), the refresh must not keep the last batch's state."""
    monkeypatch.setattr(indexer_module, "has_deep_gemm", lambda: False)
    device = torch.device(DEVICE_TYPE)
    num_reqs, width = 3, 8

    builder = object.__new__(DeepseekV32IndexerMetadataBuilder)
    builder.dcp_world_size = 1
    builder.compress_ratio = compress_ratio
    builder.arange_buffer = torch.arange(num_reqs + 1, dtype=torch.int32, device=device)
    builder.kv_cache_spec = SimpleNamespace(block_size=64, num_states=64)

    def stale(*shape: int) -> torch.Tensor:
        return torch.full(shape, -7, dtype=torch.int32, device=device)

    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=stale(num_reqs, width),
        seq_lens=stale(num_reqs, 1),
        decode_lens=stale(num_reqs),
        requires_padding=False,
        schedule_metadata=stale(1),
        indices=stale(num_reqs),
        per_req_decode_lens=stale(num_reqs),
    )
    request_block_table = torch.randint(
        0, 1000, (num_reqs, width), dtype=torch.int32, device=device
    )
    seq_lens = torch.tensor([17, 33, 65], dtype=torch.int32, device=device)
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=128,
        slot_mapping=torch.zeros(num_reqs, dtype=torch.int64, device=device),
        num_decodes=num_reqs,
        num_decode_tokens=num_reqs,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
        block_table=request_block_table,
    )

    builder.update_draft_decode_metadata(metadata)

    torch.testing.assert_close(decode.block_table, request_block_table)
    torch.testing.assert_close(decode.indices, builder.arange_buffer[:num_reqs])
    assert torch.all(decode.per_req_decode_lens == 1)
    assert torch.all(decode.decode_lens == 1)
    expected_seq_lens = torch.div(seq_lens, compress_ratio, rounding_mode="floor")
    torch.testing.assert_close(decode.seq_lens.flatten(), expected_seq_lens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "query_lens", [[1], [0, 257, 1, 0, 3], [6] * 64, [2, 6, 4, 0], [0, 0, 0]]
)
@pytest.mark.parametrize("use_sparse_mla_builder", [False, True])
def test_device_token_request_mapping(query_lens, use_sparse_mla_builder):
    """Graph replay follows device boundaries even when CPU lengths are stale."""
    lengths = torch.tensor(query_lens, device=DEVICE_TYPE, dtype=torch.int32)
    qsl = torch.cat(
        [torch.zeros(1, device=DEVICE_TYPE, dtype=torch.int32), lengths.cumsum(0).int()]
    )
    n = sum(query_lens)
    output = torch.full((n + 7,), -99, device=DEVICE_TYPE, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.cpu(),
        seq_lens=lengths,
        num_reqs=len(query_lens),
        num_actual_tokens=output.numel(),
        max_query_len=max(query_lens),
        max_seq_len=max(query_lens),
        block_table_tensor=torch.empty(
            (len(query_lens), 1), device=DEVICE_TYPE, dtype=torch.int32
        ),
        slot_mapping=torch.full((n + 7,), -1, device=DEVICE_TYPE, dtype=torch.int64),
    )

    def build_mapping():
        if use_sparse_mla_builder:
            builder = SimpleNamespace(req_id_per_token_buffer=output)
            return SparseMLACommonMetadataBuilder._build_req_id_per_token(
                builder, common
            )
        return common.token_to_req_indices(output)

    result = build_mapping()
    assert result.data_ptr() == output.data_ptr()
    expected = torch.repeat_interleave(
        torch.arange(len(query_lens), device=DEVICE_TYPE, dtype=torch.int32), lengths
    )
    torch.testing.assert_close(output[:n], expected)
    assert torch.count_nonzero(output[n:]) == 0
    graph = torch.cuda.CUDAGraph()
    common._token_to_req_indices_cache = None
    with torch.cuda.graph(graph):
        build_mapping()
    reversed_lens = lengths.flip(0)
    qsl[1:].copy_(reversed_lens.cumsum(0))
    graph.replay()
    expected = torch.repeat_interleave(
        torch.arange(len(query_lens), device=DEVICE_TYPE, dtype=torch.int32),
        reversed_lens,
    )
    torch.testing.assert_close(output[:n], expected)
    assert torch.count_nonzero(output[n:]) == 0


def test_indexer_shares_uncompressed_block_size_with_deepseek_v4_mla():
    """Packed MLA/indexer groups must retain 64 compressed rows per page."""
    kernel_block_size = select_common_block_size(
        256,
        # indexer backend has no impl class
        [DeepseekV4SparseMLABackend, DeepseekV4IndexerBackend],  # type: ignore[type-abstract]
    )
    spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=4,
    )
    assert compute_layer_kv_cache_shape_bytes(spec, 2, kernel_block_size) == (
        2,
        1,
        64,
        132,
    )


def test_indexer_preserves_deepseek_v41_mla_block_size():
    """V4.1 retains its smaller pages independently of V4's C4 indexer."""
    block_size = DeepseekV41SparseMLABackend.get_supported_kernel_block_sizes()[0]
    assert isinstance(block_size, int)
    assert (
        select_common_block_size(
            block_size,
            # indexer backend has no impl class
            [DeepseekV41SparseMLABackend, DeepseekV41IndexerBackend],  # type: ignore[type-abstract]
        )
        == block_size
    )


def test_indexer_warmup_normalizes_zero_compress_ratios():
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                compress_ratios=[0, 0, 4, 128, 0], index_kpool=32
            )
        ),
        parallel_config=ParallelConfig(),
    )

    keys = BuildPrefillChunkMetadataKernel().get_warmup_keys(config)

    assert {key.compress_ratio for key in keys} == {1, 4, 32, 128}
    assert {(key.query_slice_start, key.query_slice_stop) for key in keys} == {
        (query_slice_start, query_slice_stop)
        for query_slice_start in (1, 2, 16)
        for query_slice_stop in (1, 2, 16)
    }


# PCP+DCP and DCP ShardQ steps launch the normalized rank 0 / world 1 key.
@pytest.mark.parametrize(
    "pcp,attention_pcp,normalized", [(4, 1, True), (1, 4, True), (1, 1, False)]
)
def test_indexer_warmup_includes_pcp_normalized_dcp_key(
    monkeypatch, pcp, attention_pcp, normalized
):
    monkeypatch.setattr(
        "vllm.v1.attention.backends.mla.indexer.get_dcp_group",
        lambda: SimpleNamespace(rank_in_group=2),
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(compress_ratios=[32], index_kpool=32)
        ),
        parallel_config=ParallelConfig(
            distributed_executor_backend="mp",
            tensor_parallel_size=4,
            decode_context_parallel_size=4,
            prefill_context_parallel_size=pcp,
            prefill_context_parallel_group_sizes={"attention": attention_pcp},
        ),
    )

    keys = BuildPrefillChunkMetadataKernel().get_warmup_keys(config)

    # Triton's compile key normalizes generic i32 values to 2 and divisible
    # i32 values (including zero) to 16.
    expected = {(2, 2), (16, 1)} if normalized else {(2, 2)}
    assert {(key.dcp_rank, key.dcp_world) for key in keys} == expected
    assert all(
        key.has_positions == (attention_pcp > 1 and key.dcp_world == 1) for key in keys
    )
    assert {
        (
            key.input_variant.is_aligned("uncompressed_seq_lens"),
            key.input_variant.is_aligned("cu_compressed_seq_lens"),
        )
        for key in keys
    } == {(False, False), (False, True), (True, False), (True, True)}


def test_compressed_slot_mapping_warmup_includes_index_kpool():
    config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=256),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_kpool=32)),
        parallel_config=ParallelConfig(),
    )

    keys = CompressedSlotMappingKernel().get_warmup_keys(config)
    assert {(key.compress_ratio, key.block_size) for key in keys} == {(32, 2)}


@requires_accelerator
def test_compressed_slot_mapping_inherits_padded_token_slots():
    """A token whose own slot is padded (SWA bounded replay) closes no
    compressed state either."""
    device = torch.device(DEVICE_TYPE)
    query_start_loc = torch.tensor([0, 8], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([8], dtype=torch.int32, device=device)
    block_table = torch.tensor([[3]], dtype=torch.int32, device=device)
    slot_mapping = torch.arange(8, dtype=torch.int64, device=device)
    slot_mapping[:4] = -1
    compressed = get_compressed_slot_mapping(
        8,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size=4,
        compress_ratio=2,
    )
    assert compressed.tolist() == [-1, -1, -1, -1, -1, 3 * 4 + 2, -1, 3 * 4 + 3]


@requires_accelerator
def test_compressed_slot_mapping_skips_null_block():
    """Block 0 is the reserved null block. Even when callers pass non-PAD
    token slots (e.g. arange_buffer in update_draft_decode_metadata), dummy
    or padded requests mapped to block 0 must emit PAD (-1) so downstream
    cache-insert kernels never clobber overlaid physical block 0.
    """
    device = torch.device(DEVICE_TYPE)
    # Req 0: dummy/padded row pointing at null block 0;
    # Req 1: live request pointing at physical block 5.
    query_start_loc = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([4, 4], dtype=torch.int32, device=device)
    block_table = torch.tensor([[0], [5]], dtype=torch.int32, device=device)
    slot_mapping = torch.arange(8, dtype=torch.int64, device=device)
    compressed = get_compressed_slot_mapping(
        8,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size=4,
        compress_ratio=2,
    )
    assert compressed.tolist() == [-1, -1, -1, -1, -1, 5 * 4 + 0, -1, 5 * 4 + 1]


@requires_accelerator
def test_compressed_slot_mapping_dcp_uses_rank_local_state_positions():
    """Under DCP each rank writes only the states it owns, at the state's
    rank-local position."""
    device = torch.device(DEVICE_TYPE)
    dcp, interleave, ratio, block_size = 2, 4, 2, 4
    num_tokens = 32
    query_start_loc = torch.tensor([0, num_tokens], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([num_tokens], dtype=torch.int32, device=device)
    block_table = torch.tensor([[5, 7]], dtype=torch.int32, device=device)
    pos = torch.arange(num_tokens)
    for rank in range(dcp):
        owned = (pos // interleave) % dcp == rank
        slot_mapping = torch.where(owned, 0, -1).to(torch.int64).to(device)
        compressed = get_compressed_slot_mapping(
            num_tokens,
            slot_mapping,
            query_start_loc,
            seq_lens,
            block_table,
            block_size=block_size,
            compress_ratio=ratio,
            dcp_world_size=dcp,
            cp_interleave=interleave,
        )
        local_pos = pos // (interleave * dcp) * interleave + pos % interleave
        state = local_pos // ratio
        expected = torch.where(
            owned & ((pos + 1) % ratio == 0),
            block_table[0].cpu()[state // block_size] * block_size + state % block_size,
            -1,
        )
        assert compressed.tolist() == expected.tolist()


def test_index_conversion_warmup_uses_physical_block_stride():
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(block_size=64),
        model_config=SimpleNamespace(
            max_model_len=1024,
            hf_text_config=SimpleNamespace(index_topk=2048),
        ),
        parallel_config=ParallelConfig(),
    )

    keys = ConvertReqIndexToGlobalIndexKernel().get_warmup_keys(
        config,
        block_stride_rows=4096,
    )
    assert {key.block_stride_rows for key in keys} == {4096}


def test_zero_token_pcp_rank_participates_in_compressed_mapping_gather(monkeypatch):
    builder = object.__new__(DeepseekV32IndexerMetadataBuilder)
    builder.compress_ratio = 4
    builder.use_pcp = True
    builder.pcp_world_size = 4
    builder.pcp_rank = 0
    builder.dcp_world_size = 1
    builder.cp_kv_cache_interleave_size = 1
    builder.kv_cache_spec = SimpleNamespace(block_size=64, num_states=64)
    builder.compressed_slot_mapping_buffer = torch.zeros(8, dtype=torch.int64)

    def fake_get_compressed_slot_mapping(
        num_tokens,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        out,
        dcp_world_size,
        cp_interleave,
    ):
        assert num_tokens == 0
        assert dcp_world_size == 1
        assert block_size == 64
        assert compress_ratio == 4
        out.fill_(-1)
        return out[:num_tokens]

    gathered_slot_mapping = torch.tensor([123, -1, -1, -1], dtype=torch.int64)

    class FakePCPGroup:
        def __init__(self):
            self.calls = 0

        def all_gather(self, tensor, dim=0):
            self.calls += 1
            assert dim == 0
            torch.testing.assert_close(tensor, torch.tensor([-1]))
            return gathered_slot_mapping

    fake_pcp_group = FakePCPGroup()
    monkeypatch.setattr(
        indexer_module,
        "get_compressed_slot_mapping",
        fake_get_compressed_slot_mapping,
    )
    monkeypatch.setattr(indexer_module, "get_pcp_group", lambda: fake_pcp_group)

    query_start_loc = torch.tensor([0, 0], dtype=torch.int32)
    seq_lens = torch.tensor([16], dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens,
        num_reqs=1,
        num_actual_tokens=0,
        max_query_len=0,
        max_seq_len=16,
        block_table_tensor=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([11, 22, 33, 44], dtype=torch.int64),
        causal=True,
        pcp_partitioned=True,
    )

    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)

    assert fake_pcp_group.calls == 1
    assert metadata.num_decodes == 0
    assert metadata.num_decode_tokens == 0
    assert metadata.num_prefills == 0
    assert metadata.num_prefill_tokens == 0
    torch.testing.assert_close(metadata.slot_mapping, gathered_slot_mapping)


@requires_accelerator
def test_indexer_builder_deepseek_v4_compressed_slot_mapping_uses_num_states():
    """Regression test: DeepseekV4 compression path must compute slot_mapping from
    compressed positions, not reuse the uncompressed common metadata mapping.
    """
    device = torch.device(DEVICE_TYPE)

    # num_states = block_size // tokens_per_state = 256 // 4 = 64
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    vllm_config = create_vllm_config(max_model_len=1024)
    group = new_kv_cache_group(["layer"], kv_cache_spec)
    max_num_blocks = group.max_num_blocks_per_req(vllm_config, 1024)
    block_table_width = get_block_table_width(max_num_blocks, kv_cache_spec.block_size)
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=device,
        block_table_width=block_table_width,
    )

    # Construct a single request where:
    # - num_computed = 240 (=> compressed_pos_start = 60)
    # - query_len = 40 (=> num_groups = 10)
    # => compressed positions are 60..69 which cross the storage block boundary at 64.
    query_start_loc = torch.tensor([0, 40], dtype=torch.int32, device=device)
    query_start_loc_cpu = query_start_loc.cpu()
    seq_lens = torch.tensor([280], dtype=torch.int32, device=device)  # 240 + 40

    # Two blocks: compressed positions 0..63 map to block 5, 64..127 map to block 7.
    block_table_tensor = torch.tensor([[5, 7]], dtype=torch.int32, device=device)

    # Dummy uncompressed slot mapping (length == uncompressed num_actual_tokens).
    slot_mapping = torch.full((40,), -123, dtype=torch.int64, device=device)

    common = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        seq_lens_cpu_upper_bound=seq_lens.cpu(),
        num_reqs=1,
        num_actual_tokens=40,
        max_query_len=40,
        max_seq_len=280,
        block_table_tensor=block_table_tensor,
        slot_mapping=slot_mapping,
        causal=True,
    )

    md = builder.build(common_prefix_len=0, common_attn_metadata=common)

    # The compressed slot_mapping retains the original uncompressed size (40).
    # Only every compress_ratio-th position gets a valid slot; the rest are -1.
    assert md.slot_mapping.numel() == 40
    valid_slots = md.slot_mapping[md.slot_mapping >= 0]
    assert valid_slots.numel() == 10  # 40 tokens / compress_ratio 4

    storage_bs = kv_cache_spec.num_states  # 64
    # Compressed positions 60..63 land in block 5, positions 64..69 in block 7.
    expected = torch.tensor(
        [
            5 * storage_bs + 60,
            5 * storage_bs + 61,
            5 * storage_bs + 62,
            5 * storage_bs + 63,
        ]
        + [
            7 * storage_bs + 0,
            7 * storage_bs + 1,
            7 * storage_bs + 2,
            7 * storage_bs + 3,
            7 * storage_bs + 4,
            7 * storage_bs + 5,
        ],
        dtype=torch.int64,
        device=device,
    )
    torch.testing.assert_close(valid_slots, expected)


@pytest.mark.parametrize("compress_ratio", [1, 4])
@pytest.mark.parametrize("pcp,dcp", [(1, 1), (4, 1), (1, 4), (4, 4)])
def test_indexer_prefill_budget_matches_compressed_workspace(
    dist_init, monkeypatch, compress_ratio, pcp, dcp
):
    """The chunker budget is in compressed rows, like the K-gather workspace."""
    max_model_len = 1024
    # The fp8 keys and their scale, which PCP+DCP gathers.
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=compress_ratio,
        cache_role=SparseCacheRole.INDEXER,
    )
    vllm_config = create_vllm_config(
        max_model_len=max_model_len,
        hf_config_override={
            "index_n_heads": 32,
            "index_head_dim": 128,
            "index_topk": 2048,
        },
    )
    vllm_config.parallel_config.tensor_parallel_size = max(1, dcp // pcp)
    vllm_config.parallel_config.prefill_context_parallel_size = pcp
    vllm_config.parallel_config.decode_context_parallel_size = dcp
    monkeypatch.setattr(get_dcp_group(), "world_size", dcp)
    vllm_config.parallel_config.cp_kv_cache_interleave_size = compress_ratio
    group = new_kv_cache_group(["layer"], kv_cache_spec)
    max_num_blocks = group.max_num_blocks_per_req(vllm_config, max_model_len)
    block_table_width = get_block_table_width(max_num_blocks, kv_cache_spec.block_size)
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        block_table_width=block_table_width,
    )

    workspace_rows = get_max_prefill_buffer_size(vllm_config) // compress_ratio
    assert builder.dcp_world_size == dcp
    assert builder.max_prefill_buffer_size == workspace_rows

    # Overflows the workspace unless the chunker splits.
    num_reqs = 3 * (workspace_rows // (max_model_len // compress_ratio)) + 1
    compressed_seq_lens = torch.full((num_reqs,), max_model_len // compress_ratio)
    query_lens = torch.ones(num_reqs, dtype=torch.int64)
    chunks = builder._split_indexer_prefill_chunks(
        compressed_seq_lens,
        query_lens,
        builder.max_prefill_buffer_size,
        max_logits_bytes=10**15,
    )
    assert len(chunks) > 1
    for req_slice, _ in chunks:
        assert int(compressed_seq_lens[req_slice].sum()) <= workspace_rows

    eligible = indexer_module.use_fused_mqa_topk(
        query_shape=(32, 128),
        topk=2048,
        fp4_cache=False,
        full_context=pcp > 1 or dcp == 1,
    )
    assert builder.fused_mqa_topk_eligible is eligible
    if pcp > 1 and dcp > 1:
        import numpy as np

        context = max_model_len // compress_ratio
        chunks = builder._split_pcp_dcp_prefill_chunks(
            np.array([0]),
            np.array([context // dcp]),
            torch.tensor([64]),
            max_logits_bytes=8 * context * 4,
            request_offset=0,
            is_dummy=True,
        )
        lengths = [64] if eligible else [8] * 8
        assert [q.stop - q.start for _, q in chunks] == lengths

        # A missing head for one request and a missing tail for another
        # must not change the gather plan or the query budget.
        for ids, lengths in [([0, 1, 1], [1, 1, 1]), ([0, 1], [0, 1])]:
            # The tight budget fits one logits row per sub-chunk. Even an
            # empty head must reserve two query slices on the dense path.
            for budget in (10**15, context * 4):
                chunks = builder._split_pcp_dcp_prefill_chunks(
                    np.array(ids),
                    np.full(len(ids), context // dcp),
                    torch.tensor(lengths),
                    max_logits_bytes=budget,
                    request_offset=0,
                )
                if eligible or budget == 10**15:
                    assert chunks == [(slice(0, len(ids)), slice(0, 4))]
                else:
                    assert chunks == [
                        (rows, query)
                        for rows in (slice(0, 1), slice(1, len(ids)))
                        for query in (slice(0, 1), slice(1, 2))
                    ]


@requires_accelerator
@pytest.mark.parametrize("num_decodes", [0, 1])
def test_pcp_dcp_indexer_gathers_without_prefill_queries(dist_init, num_decodes):
    device = torch.device(DEVICE_TYPE)
    config = create_vllm_config(
        max_model_len=1024,
        hf_config_override=dict(index_n_heads=32, index_head_dim=128, index_topk=2048),
    )
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = 2
    spec = MLAAttentionSpec(
        block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    builder = DeepseekV32IndexerMetadataBuilder(
        spec, ["dummy"], config, device, block_table_width=4
    )
    common = create_common_attn_metadata(
        BatchSpec([16] * (num_decodes + 1), [1] * num_decodes + [0]),
        spec.block_size,
        device,
    )
    common.pcp_partitioned = True
    common.is_prefilling = torch.tensor([False] * num_decodes + [True])
    common.dcp_local_seq_lens_cpu_upper_bound = torch.full(
        (common.num_reqs,), 8, dtype=torch.int32
    )
    common.dcp_local_seq_lens = common.dcp_local_seq_lens_cpu_upper_bound.to(device)
    metadata = builder.build(0, common)
    assert metadata.num_decodes == num_decodes
    assert metadata.num_prefills == 1 and metadata.prefill is not None
    (chunk,) = metadata.prefill.chunks
    assert chunk.token_start == chunk.token_end == num_decodes
    assert not chunk.skip_kv_gather
    assert chunk.local_total_seq_lens == 8 and chunk.total_seq_lens == 16


def test_indexer_expanded_block_table_sized_by_decode_tokens():
    """Allocated after the memory profile, so it must not scale with the token
    budget: only decode tokens (one per request without drafts) are expanded."""
    kv_cache_spec = MLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        tokens_per_state=4,
    )
    vllm_config = create_vllm_config(
        max_model_len=1024, max_num_seqs=8, max_num_batched_tokens=8192
    )
    group = new_kv_cache_group(["layer"], kv_cache_spec)
    max_num_blocks = group.max_num_blocks_per_req(vllm_config, 1024)
    block_table_width = get_block_table_width(max_num_blocks, kv_cache_spec.block_size)
    builder = DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        block_table_width=block_table_width,
    )

    assert builder.expanded_block_table_buffer.shape == (8, block_table_width)
