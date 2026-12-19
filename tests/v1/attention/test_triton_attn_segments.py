# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config import CUDAGraphMode
from vllm.platforms import current_platform
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadataBuilder
from vllm.v1.attention.backends.triton_attn_diffkv import (
    TritonAttentionDiffKVMetadataBuilder,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode


def _build(
    monkeypatch,
    builder_cls,
    capability,
    num_kv_heads,
    query_lens,
    max_num_seqs=16,
    num_speculative_tokens=None,
    parallel_drafting=False,
    kv_quant_mode=KVQuantMode.NONE,
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    monkeypatch.setattr(current_platform, "num_compute_units", lambda: 188)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda _: 8,
            get_num_kv_heads=lambda _: num_kv_heads,
            get_head_size=lambda: 128,
            rswa_window=None,
        ),
        parallel_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        speculative_config=(
            None
            if num_speculative_tokens is None
            else SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                speculator_config=SimpleNamespace(parallel_drafting=parallel_drafting),
            )
        ),
        compilation_config=SimpleNamespace(
            cudagraph_mode=CUDAGraphMode.NONE, static_forward_context={}
        ),
    )
    spec = AttentionSpec(
        block_size=16,
        num_kv_heads=num_kv_heads,
        head_size=128,
        dtype=torch.bfloat16,
        kv_quant_mode=kv_quant_mode,
    )
    builder = builder_cls(spec, ["layer.0"], config, "cpu")
    batch = BatchSpec(seq_lens=[128] * len(query_lens), query_lens=query_lens)
    metadata = builder.build(0, create_common_attn_metadata(batch, 16, "cpu"))
    assert metadata.softmax_segm_output.shape[2] == metadata.num_par_softmax_segments
    assert metadata.softmax_segm_max.shape[0] >= sum(query_lens)
    # DiffKV re-allocates the output; it must stay sized like the base buffers.
    assert builder.softmax_segm_output.shape[0] == builder.softmax_segm_max.shape[0]
    assert (
        metadata.softmax_segm_output.data_ptr()
        == builder.softmax_segm_output.data_ptr()
    )
    return builder, metadata


BUILDERS = [TritonAttentionMetadataBuilder, TritonAttentionDiffKVMetadataBuilder]


# Verify batches: the 64-segment scratch holds min(11, max_num_seqs) * (1 + K)
# rows, and its 16-segment view covers every 3D-eligible sequence. 64 segments
# follow the request count, not Q blocks: on SM12.0 they stay faster for verify
# batches up to 11 requests (22 Q blocks at K=3).
@pytest.mark.parametrize("builder_cls", BUILDERS)
@pytest.mark.parametrize(
    "max_num_seqs,num_speculative_tokens,num_seqs,rows,segments",
    [
        (16, 3, 10, 44, 64),
        (16, 3, 11, 44, 64),
        (16, 3, 12, 44, 16),
        (16, 3, 16, 44, 16),
        (1, 5, 1, 6, 64),
    ],
)
def test_split_k_segment_rows_cover_verify_queries(
    monkeypatch,
    builder_cls,
    max_num_seqs,
    num_speculative_tokens,
    num_seqs,
    rows,
    segments,
):
    builder, metadata = _build(
        monkeypatch,
        builder_cls,
        (12, 0),
        1,
        [1 + num_speculative_tokens] * num_seqs,
        max_num_seqs,
        num_speculative_tokens,
    )
    assert builder.softmax_segm_max.shape[:2] == (rows, 8)
    assert metadata.num_par_softmax_segments == segments


# Without SM12.0 64-segment reuse, the scratch holds exactly
# min(seq_threshold_3D, max_num_seqs) * query_len rows for split-K query_lens.
@pytest.mark.parametrize(
    "num_speculative_tokens,parallel_drafting,max_num_seqs,rows",
    [
        (None, False, 8, 8),
        (4, False, 8, 40),
        (7, False, 8, 64),
        (8, False, 8, 64),
        (3, True, 8, 56),
        (4, True, 8, 64),
        (5, False, 1, 6),
    ],
)
@pytest.mark.parametrize(
    "kv_quant_mode", [KVQuantMode.NONE, KVQuantMode.INT4_PER_TOKEN_HEAD]
)
def test_split_k_scratch_rows_follow_speculative_config(
    monkeypatch,
    num_speculative_tokens,
    parallel_drafting,
    max_num_seqs,
    rows,
    kv_quant_mode,
):
    builder, _ = _build(
        monkeypatch,
        TritonAttentionMetadataBuilder,
        (9, 0),
        1,
        [1],
        max_num_seqs,
        num_speculative_tokens,
        parallel_drafting,
        kv_quant_mode,
    )
    assert builder.softmax_segm_output.shape == (rows, 8, 16, 128)
    assert builder.softmax_segm_max.shape == (rows, 8, 16)
    assert builder.softmax_segm_expsum.shape == (rows, 8, 16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("query_lens", [[4, 4], [1, 4, 2, 4]])
def test_int4_multiquery_3d_split_k_parity_and_fallback(
    monkeypatch, query_lens: list[int]
):
    """Multi-query INT4 batches within MAX_3D_QUERY_LEN use the 3D split-KV
    path and match 2D output; undersized scratch safely falls back to 2D."""
    import vllm.v1.attention.ops.int4_per_token_head as int4_mod

    device = torch.device("cuda")
    torch.manual_seed(0)
    num_seqs = len(query_lens)
    total_q = sum(query_lens)
    kv_lens = [512 + 128 * i for i in range(num_seqs)]
    max_kv = max(kv_lens)
    head_size, num_q_heads, num_kv_heads, block_size, num_segments = 128, 32, 8, 16, 16
    blocks_per_seq = (max_kv + block_size - 1) // block_size
    num_blocks = num_seqs * blocks_per_seq

    q = (
        torch.randn(
            (total_q, num_q_heads, head_size), dtype=torch.bfloat16, device=device
        )
        * 0.2
    )
    k_cache = torch.randint(
        0,
        256,
        (num_blocks, block_size, num_kv_heads, head_size // 2),
        dtype=torch.uint8,
        device=device,
    )
    v_cache = torch.randint(
        0,
        256,
        (num_blocks, block_size, num_kv_heads, head_size // 2),
        dtype=torch.uint8,
        device=device,
    )
    k_scale = (
        torch.rand(
            (num_blocks, block_size, num_kv_heads), dtype=torch.float32, device=device
        )
        * 0.05
        + 0.01
    )
    v_scale = (
        torch.rand(
            (num_blocks, block_size, num_kv_heads), dtype=torch.float32, device=device
        )
        * 0.05
        + 0.01
    )
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        num_seqs, blocks_per_seq
    )
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)

    common = dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(query_lens),
        seqused_k=seqused_k,
        max_seqlen_k=max_kv,
        softmax_scale=head_size**-0.5,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0.0,
        k_scale_cache=k_scale,
        v_scale_cache=v_scale,
        sinks=None,
        alibi_slopes=None,
        use_alibi_sqrt=False,
        qq_bias=None,
        output_scale=None,
        mm_prefix_range=None,
    )

    out_2d = torch.empty_like(q)
    int4_mod.unified_attention_int4(out=out_2d, **common)

    reduce_calls = 0
    orig_reduce = int4_mod.reduce_segments

    class _CountingKernel:
        def __getitem__(self, grid):
            nonlocal reduce_calls
            reduce_calls += 1
            return orig_reduce[grid]

    monkeypatch.setattr(int4_mod, "reduce_segments", _CountingKernel())

    segm_out = torch.empty(
        (total_q, num_q_heads, num_segments, head_size),
        dtype=torch.float32,
        device=device,
    )
    segm_max = torch.empty(
        (total_q, num_q_heads, num_segments), dtype=torch.float32, device=device
    )
    segm_exp = torch.empty(
        (total_q, num_q_heads, num_segments), dtype=torch.float32, device=device
    )
    out_3d = torch.empty_like(q)
    int4_mod.unified_attention_int4(
        out=out_3d,
        **common,
        seq_threshold_3D=128 // num_kv_heads,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segm_out,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_exp,
    )
    assert reduce_calls == 1, "Expected 3D split-KV launch for multi-query INT4 batch"
    torch.testing.assert_close(out_3d, out_2d, atol=2e-3, rtol=2e-3)

    # Undersized scratch (fewer rows than q tokens) must fall back to 2D.
    out_fallback = torch.empty_like(q)
    int4_mod.unified_attention_int4(
        out=out_fallback,
        **common,
        seq_threshold_3D=128 // num_kv_heads,
        num_par_softmax_segments=num_segments,
        softmax_segm_output=segm_out[: total_q - 1],
        softmax_segm_max=segm_max[: total_q - 1],
        softmax_segm_expsum=segm_exp[: total_q - 1],
    )
    assert reduce_calls == 1, (
        "Expected 2D fallback when split-K scratch rows < q.shape[0]"
    )
    assert torch.equal(out_fallback, out_2d)
