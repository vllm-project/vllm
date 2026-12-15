# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Speculative verify requests stay on the decode path."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.turboquant_attn import (
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
)
from vllm.v1.attention.backends.ultraquant_attn import (
    UltraQuantAttentionImpl,
    UltraQuantMetadataBuilder,
    _split_multi_query_decode,
)
from vllm.v1.attention.ops.ultraquant.format import slot_size
from vllm.v1.attention.ops.ultraquant.reference import reference_ultraquant_attention
from vllm.v1.attention.ops.ultraquant.triton_store import ultraquant_store
from vllm.v1.attention.ops.ultraquant.triton_unified_attention import (
    ultraquant_unified_attention,
)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP device")
def test_ragged_verify_batch_matches_causal_reference():
    device = torch.device("cuda")
    set_random_seed(0)

    query_lens = [3, 1, 4]
    B, Hk, Hq, N, D = len(query_lens), 1, 6, 128, 256
    block_size = 32
    blocks_per_seq = N // block_size
    scale = D**-0.5

    key = torch.randn(B, N, Hk, D, dtype=torch.bfloat16, device=device)
    value = torch.randn_like(key)
    kv_cache = torch.zeros(
        B * blocks_per_seq,
        block_size,
        Hk,
        slot_size(D),
        dtype=torch.uint8,
        device=device,
    )
    ultraquant_store(
        key.reshape(-1, Hk, D),
        value.reshape(-1, Hk, D),
        kv_cache,
        torch.arange(B * N, dtype=torch.int64, device=device),
    )
    block_table = torch.arange(
        B * blocks_per_seq, dtype=torch.int32, device=device
    ).view(B, blocks_per_seq)

    # One zero-length padded request and two padded query rows, as the model
    # runner produces for a CUDA-graph batch.
    num_rows = sum(query_lens) + 2
    query_start_loc = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist(), sum(query_lens)],
        dtype=torch.int32,
        device=device,
    )
    metadata = _split_multi_query_decode(
        num_rows,
        TurboQuantMetadata(
            seq_lens=torch.tensor([N] * B + [0], dtype=torch.int32, device=device),
            slot_mapping=torch.empty(0, dtype=torch.int64, device=device),
            block_table=torch.cat([block_table, torch.zeros_like(block_table[:1])]),
            query_start_loc=query_start_loc,
            max_seq_len=N,
        ),
    )
    query = torch.randn(num_rows, Hq, D, dtype=torch.bfloat16, device=device)
    actual = ultraquant_unified_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=metadata.block_table,
        seq_lens=metadata.seq_lens,
        query_start_loc=metadata.query_start_loc,
        scale=scale,
        max_query_len=1,
        max_seq_len=N,
    )

    row = 0
    for req, q_len in enumerate(query_lens):
        for j in range(q_len):
            ctx = N - q_len + 1 + j
            expected = reference_ultraquant_attention(
                query=query[row : row + 1],
                key=key[req : req + 1, :ctx],
                value=value[req : req + 1, :ctx],
                scale=scale,
            )
            cos = torch.nn.functional.cosine_similarity(
                actual[row].float().reshape(-1),
                expected.float().reshape(-1),
                dim=0,
            ).item()
            assert cos > 0.995, (req, j, cos)
            row += 1
    assert torch.isfinite(actual[row:]).all()


def _verify_builder(
    monkeypatch,
    *,
    head_size=256,
    num_heads=6,
    num_spec_tokens=5,
    flydsl=True,
) -> UltraQuantMetadataBuilder:
    from vllm.v1.attention.backends import turboquant_attn, ultraquant_attn
    from vllm.v1.kv_cache_interface import AttentionSpec

    monkeypatch.setattr(
        turboquant_attn, "is_workspace_manager_initialized", lambda: False
    )
    monkeypatch.setattr(
        ultraquant_attn, "is_ultraquant_flydsl_available", lambda: flydsl
    )
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=4096,
            enable_chunked_prefill=False,
        ),
        model_config=SimpleNamespace(
            max_model_len=8192,
            dtype=torch.bfloat16,
            get_num_attention_heads=lambda parallel_config: num_heads,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        attention_config=SimpleNamespace(tq_max_kv_splits_for_cuda_graph=4),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=num_spec_tokens,
            max_num_new_slots_for_drafting=0,
        ),
    )
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=head_size,
        head_size_v=head_size,
        dtype=torch.uint8,
        state_content_bytes=272,
    )
    return UltraQuantMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["layers.0.self_attn.attn"],
        vllm_config=config,
        device=torch.device("cpu"),
    )


def _cam(query_lens, seq_lens):
    qsl = [0]
    for length in query_lens:
        qsl.append(qsl[-1] + length)
    qsl_cpu = torch.tensor(qsl, dtype=torch.int32)
    seq = torch.tensor(seq_lens, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=qsl_cpu,
        query_start_loc_cpu=qsl_cpu,
        seq_lens=seq,
        num_reqs=len(query_lens),
        num_actual_tokens=qsl[-1],
        max_query_len=max(query_lens),
        max_seq_len=int(max(seq_lens)),
        block_table_tensor=torch.zeros(len(query_lens), 2, dtype=torch.int32),
        slot_mapping=torch.zeros(qsl[-1], dtype=torch.int64),
        seq_lens_cpu_upper_bound=seq.clone(),
    )


def test_spec_as_decode_follows_static_flydsl_eligibility(monkeypatch):
    # Eligible: head 256, group 6. The threshold is the verify width.
    assert _verify_builder(monkeypatch).reorder_batch_threshold == 6
    # k=8 is width 9, wider than the kernel. The impl splits it per token, so
    # the builder still opts in.
    builder = _verify_builder(monkeypatch, num_spec_tokens=8)
    assert builder.reorder_batch_threshold == 9


@pytest.mark.parametrize(
    "kwargs",
    [
        {"head_size": 128},
        {"num_heads": 4},  # group 4 is not compiled
        {"flydsl": False},
    ],
)
def test_spec_as_decode_off_when_flydsl_cannot_serve(monkeypatch, kwargs):
    builder = _verify_builder(monkeypatch, **kwargs)
    assert builder.reorder_batch_threshold == 1
    # A k-token verify is then a continuation, as it was before spec-as-decode.
    meta = builder.build(0, _cam([6, 4], [128, 96]))
    assert meta.num_decodes == 0


@pytest.mark.parametrize(
    "num_spec_tokens,query_lens",
    [
        (5, [6, 4]),
        # DSpark's k=7: seven drafts plus the bonus, the widest verify.
        (7, [8, 8]),
    ],
)
def test_pure_verify_batch_routes_as_decode(monkeypatch, num_spec_tokens, query_lens):
    builder = _verify_builder(monkeypatch, num_spec_tokens=num_spec_tokens)
    # Two verify requests, no prefill. max_query_len > 1 must not set is_prefill.
    meta = builder.build(0, _cam(query_lens, [128, 96]))
    assert meta.num_decodes == 2
    assert meta.is_prefill is False
    assert meta.max_query_len == max(query_lens)

    mixed = builder.build(0, _cam([6, 64], [128, 64]))
    assert mixed.num_decodes == 1
    assert mixed.is_prefill is True


@pytest.mark.parametrize(
    "num_spec_tokens,verify_lens",
    [
        (5, [2, 4]),
        # DSpark's k=7, with one width-8 verify.
        (7, [8, 6]),
    ],
)
def test_mixed_verify_slice_keeps_real_width(monkeypatch, num_spec_tokens, verify_lens):
    """Prefill stays on prefill attention. The verify half keeps its width.

    Two verify requests plus one 64-token prefill. The verify slice is ragged,
    and the decode call carries its longest request as max_query_len.
    TurboQuant's own helper stays at 1.
    """
    builder = _verify_builder(monkeypatch, num_spec_tokens=num_spec_tokens)
    meta = builder.build(0, _cam([*verify_lens, 64], [128, 96, 64]))
    assert meta.num_decodes == 2
    assert meta.num_decode_tokens == sum(verify_lens)
    assert meta.is_prefill is True

    impl = UltraQuantAttentionImpl.__new__(UltraQuantAttentionImpl)
    impl.num_heads = 6
    impl.head_size = 4
    impl.num_kv_heads = 1
    seen: dict[str, object] = {}

    def decode(query, kv_cache, attn_metadata, *args, **kwargs):
        del kv_cache, args, kwargs
        seen["decode_max_q"] = int(attn_metadata.max_query_len)
        seen["decode_rows"] = query.shape[0]
        seen["decode_reqs"] = int(attn_metadata.seq_lens.shape[0])
        seen["qsl"] = attn_metadata.query_start_loc.tolist()
        return torch.zeros(query.shape[0], impl.num_heads, impl.head_size)

    def prefill(query, key, value, kv_cache, attn_metadata, *args, **kwargs):
        del key, value, kv_cache, args, kwargs
        seen["prefill_rows"] = query.shape[0]
        seen["prefill"] = bool(attn_metadata.is_prefill)
        return torch.zeros(query.shape[0], impl.num_heads, impl.head_size)

    impl._ensure_on_device = lambda layer, device: None
    impl._decode_attention = decode
    impl._prefill_attention = prefill

    n = meta.num_actual_tokens
    flat_q = impl.num_heads * impl.head_size
    flat_kv = impl.num_kv_heads * impl.head_size
    layer = SimpleNamespace(_tq_Pi=None, _tq_PiT=None, _tq_centroids=None)
    impl.forward(
        layer,
        torch.zeros(n, flat_q),
        torch.zeros(n, flat_kv),
        torch.zeros(n, flat_kv),
        torch.zeros(2, 4, 8),
        meta,
    )

    assert seen == {
        "decode_max_q": max(verify_lens),
        "decode_rows": sum(verify_lens),
        "decode_reqs": 2,
        "qsl": [0, verify_lens[0], sum(verify_lens)],
        "prefill_rows": 64,
        "prefill": True,
    }

    one = builder.build(0, _cam([1, 64], [32, 64]))
    assert impl._decode_slice_max_query_len(one, one.num_decodes) == 1

    wide = builder.build(0, _cam([2, 4, 64], [128, 96, 64]))
    wide.query_start_loc_cpu = torch.tensor([0, 9, 73], dtype=torch.int32)
    assert impl._decode_slice_max_query_len(wide, 1) == 9

    base = TurboQuantAttentionImpl.__new__(TurboQuantAttentionImpl)
    assert base._decode_slice_max_query_len(meta, meta.num_decodes) == 1


def _pool_cfg(max_seqs, max_tokens, capture, nspec):
    spec = (
        None
        if nspec is None
        else SimpleNamespace(
            num_speculative_tokens=nspec,
            max_num_new_slots_for_drafting=0,
        )
    )
    return SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=capture),
        scheduler_config=SimpleNamespace(
            max_num_seqs=max_seqs,
            max_num_batched_tokens=max_tokens,
        ),
        speculative_config=spec,
    )


def test_pool_rows_cover_verify_rows():
    """One rule: max_num_seqs times the widest decode request, capped by tokens."""
    from vllm.v1.attention.ops.flydsl_ultraquant_decode import (
        ultraquant_segm_pool_rows,
    )

    rows = ultraquant_segm_pool_rows
    assert rows(_pool_cfg(256, 8192, [1, 2, 512], None)) == 512

    # k=5 is width 6. No decode request is wider, so 6 rows per request.
    assert rows(_pool_cfg(256, 8192, [1, 2, 512], 5)) == 256 * 6
    # DSpark's k=7 is width 8. The first allocation must hold it, because a
    # later grow frees buffers a CUDA graph already captured.
    assert rows(_pool_cfg(256, 8192, [1, 2, 512], 7)) == 256 * 8

    # max_num_batched_tokens is a hard cap on rows in one step.
    assert rows(_pool_cfg(256, 1000, [1, 2, 512], 5)) == 1000

    # Wider than the kernel's verify range still has one row per token.
    assert rows(_pool_cfg(256, 8192, [512], 16)) == 256 * 17


def _impl_cfg():
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=256, max_num_batched_tokens=8192),
        model_config=SimpleNamespace(max_model_len=8192),
        attention_config=SimpleNamespace(tq_max_kv_splits_for_cuda_graph=4),
        compilation_config=SimpleNamespace(cudagraph_capture_sizes=[1, 2, 512]),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=5,
            max_num_new_slots_for_drafting=0,
        ),
    )


def test_impl_reads_pool_rows_at_init_and_passes_them_on(monkeypatch):
    """The size is read where the config is set and reaches every launch.

    The first forward runs in CUDA-graph warmup, where the current config is
    not set. The getter raises there, so a launch that looked the config up
    would fail instead of falling back to a guess.
    """
    from vllm.v1.attention.backends import ultraquant_attn

    cfg = _impl_cfg()
    monkeypatch.setattr(ultraquant_attn, "get_current_vllm_config", lambda: cfg)
    impl = UltraQuantAttentionImpl(
        num_heads=24,
        head_size=256,
        scale=256**-0.5,
        num_kv_heads=4,
        kv_cache_dtype="ultraquant_4bit",
    )
    assert impl._pool_rows == 256 * 6

    def no_config():
        raise AssertionError("Current vLLM config is not set.")

    monkeypatch.setattr(ultraquant_attn, "get_current_vllm_config", no_config)
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config",
        no_config,
    )

    seen: dict[str, object] = {}

    def launch(**kwargs):
        seen.update(kwargs)
        return torch.zeros(kwargs["query"].shape)

    monkeypatch.setattr(ultraquant_attn, "flydsl_ultraquant_decode_attention", launch)
    impl._flydsl_decode_eligible = True
    impl._decode_attention(
        torch.zeros(1, 24, 256),
        torch.zeros(1),
        SimpleNamespace(
            seq_lens=torch.tensor([128], dtype=torch.int32),
            max_query_len=1,
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            max_seq_len=128,
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        ),
        None,
        None,
        PiT=torch.eye(256),
        layer=torch.nn.Module(),
    )
    assert seen["pool_rows"] == 256 * 6


def test_pool_pairs_bound_every_launch_the_kernel_can_make():
    """No launch of up to `rows` rows needs more (row, partition) pairs.

    The pool is sized from `_segm_row_partitions` and the launcher picks its
    partition cap from `_max_partitions`. Both read the same constants, and
    this checks the first is an upper bound on the second.
    """
    from vllm.v1.attention.ops import flydsl_ultraquant_decode as mod

    rows = 256 * 6
    cap = mod._segm_row_partitions(rows)
    for B in (1, 2, 7, 8, 9, 16, 64, 143, 256, 858, rows):
        for Hk in (1, 4, 8):
            for num_reqs in (1, 2, 3, 4, 8, 64, 256):
                for width in (1, 2, 6, 8):
                    if width == 1 and num_reqs != B:
                        continue
                    if width > 1 and num_reqs > B:
                        continue
                    parts = mod._max_partitions(B, Hk, num_reqs, width)
                    assert B * parts <= cap, (B, Hk, num_reqs, width, parts)


def test_pool_pairs_value():
    from vllm.v1.attention.ops import flydsl_ultraquant_decode as mod

    # 256 partitions at full batch is the largest product. 512 partitions only
    # occurs at 8 rows or fewer.
    assert mod._segm_row_partitions(1536) == 1536 * 256
    assert mod._segm_row_partitions(4) == 4 * 512
    assert mod._segm_row_partitions(8) == 8 * 512


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP device")
def test_pool_sized_up_front_never_reallocates(monkeypatch):
    """After the first allocation, no launch moves the buffers.

    A grow after CUDA-graph capture frees buffers the graphs still point at.
    The config getter raises, so the pool cannot size itself from it. Launches
    cover every partition count the launcher can pick, in one pool.
    """
    from vllm.v1.attention.ops import flydsl_ultraquant_decode as mod

    def no_config():
        raise AssertionError("Current vLLM config is not set.")

    monkeypatch.setattr("vllm.config.get_current_vllm_config", no_config)

    rows = 256 * 6
    Hk, QG, D = 4, 6, 256
    pool = mod._SegmBufPool()
    args = dict(
        Hk=Hk,
        Hq=24,
        QG=QG,
        D=D,
        device=torch.device("cuda"),
        q_dtype=torch.bfloat16,
    )
    first = pool.get(B=512, num_partitions=64, min_rows=rows, **args)
    # get() returns views. The allocation behind them is the whole pool.
    pairs = mod._segm_row_partitions(rows)
    assert first["segm_out"].untyped_storage().nbytes() == (
        pairs * Hk * QG * D * first["segm_out"].element_size()
    )
    ptr = first["segm_out"].data_ptr()
    out_ptr = first["output"].data_ptr()
    for B, parts in (
        (1, 512),
        (8, 512),
        (9, 256),
        (143, 64),
        (512, 128),
        (858, 256),
        (rows, 256),
    ):
        bufs = pool.get(B=B, num_partitions=parts, min_rows=rows, **args)
        assert bufs["segm_out"].data_ptr() == ptr
        assert bufs["output"].data_ptr() == out_ptr
        assert bufs["segm_out"].shape == (B, Hk, parts, QG, D)
        assert bufs["segm_max"].shape == (B, Hk, parts, QG)
        assert bufs["segm_max"].is_contiguous()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA/HIP device")
def test_pool_views_do_not_overlap_the_other_outputs():
    """Views of one flat buffer are written independently of the other slots."""
    from vllm.v1.attention.ops import flydsl_ultraquant_decode as mod

    pool = mod._SegmBufPool()
    bufs = pool.get(
        B=4,
        Hk=1,
        Hq=6,
        num_partitions=512,
        QG=6,
        D=256,
        device=torch.device("cuda"),
        q_dtype=torch.bfloat16,
        min_rows=4,
    )
    bufs["segm_out"].fill_(1)
    bufs["segm_max"].fill_(2)
    bufs["segm_sum"].fill_(3)
    bufs["output"].fill_(4)
    assert bufs["segm_out"].float().eq(1).all()
    assert bufs["segm_max"].eq(2).all()
    assert bufs["segm_sum"].eq(3).all()
    assert bufs["output"].float().eq(4).all()
