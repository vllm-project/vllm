# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-only aiter path"
)


def _rows_from_ragged(indices: torch.Tensor, indptr: torch.Tensor) -> list[list[int]]:
    ends = indptr.tolist()
    return [indices[s:e].tolist() for s, e in zip(ends, ends[1:])]


def test_triton_sparse_mla_gate(monkeypatch) -> None:
    import vllm._aiter_ops as aiter_ops
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    warnings: list[str] = []
    monkeypatch.setattr(
        aiter_ops.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args),
    )

    def enabled(aiter: bool, flag: bool) -> bool:
        monkeypatch.setenv("VLLM_ROCM_USE_AITER", str(int(aiter)))
        monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", str(int(flag)))
        rocm_aiter_ops.refresh_env_variables()
        return bool(rocm_aiter_ops.is_triton_sparse_mla_enabled())

    try:
        assert not enabled(aiter=True, flag=False) and not warnings
        assert not enabled(aiter=False, flag=True)
        assert "VLLM_ROCM_USE_AITER is off" in warnings.pop()
        # On gfx950 the flag takes effect; elsewhere it warns and falls back.
        assert enabled(aiter=True, flag=True) == on_gfx950()
        if not on_gfx950():
            assert "gfx950" in warnings.pop()
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


def test_triton_sparse_mla_gate_gfx942(monkeypatch) -> None:
    """gfx942 takes the flag only for callers that opt in, and only with an aiter
    whose kernel lists gfx942."""
    import vllm._aiter_ops as aiter_ops
    import vllm.platforms.rocm as rocm
    from vllm._aiter_ops import rocm_aiter_ops

    warnings: list[str] = []
    monkeypatch.setattr(
        aiter_ops.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args),
    )
    monkeypatch.setattr(rocm, "on_gfx950", lambda: False)
    monkeypatch.setattr(rocm, "on_gfx942", lambda: True)
    archs = {"SUPPORTED_ARCHS": ("gfx942", "gfx950")}
    monkeypatch.setattr(
        aiter_ops, "_aiter_sparse_mla_archs", lambda name: archs.get(name, ())
    )
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_SPARSE_MLA", "1")
    rocm_aiter_ops.refresh_env_variables()
    try:
        assert rocm_aiter_ops.is_triton_sparse_mla_enabled(gfx942_ok=True)
        assert not warnings
        # DeepSeek V4 does not opt in: its packed caches are gfx950-only.
        assert not rocm_aiter_ops.is_triton_sparse_mla_enabled()
        assert "gfx950-only" in warnings.pop()
        # An aiter from before ROCm/aiter#5721 has no gfx942 kernel.
        archs["SUPPORTED_ARCHS"] = ("gfx950",)
        assert not rocm_aiter_ops.is_triton_sparse_mla_enabled(gfx942_ok=True)
        assert "ROCm/aiter#5721" in warnings.pop()
    finally:
        monkeypatch.undo()
        rocm_aiter_ops.refresh_env_variables()


@pytest.mark.parametrize(
    ("rope_dim", "kv_cache_dtype", "reads_fp8", "reason"),
    [
        (0, "auto", True, "fp8 KV cache only"),
        (0, "fp8", True, None),
        (0, "fp8", False, "ROCm/aiter#6199"),
        (64, "fp8", True, "rope-free"),
    ],
    ids=["bf16", "fp8", "fp8_old_aiter", "rope"],
)
def test_aiter_sparse_mla_gfx942_scope(
    monkeypatch, rope_dim: int, kv_cache_dtype: str, reads_fp8: bool, reason
) -> None:
    """On gfx942 the backend takes aiter's kernel only for rope-free sparse MLA
    with an fp8 cache, and only if the installed aiter reads it there."""
    import vllm.platforms.rocm as rocm
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
    )

    monkeypatch.setattr(rocm, "on_gfx942", lambda: True)
    monkeypatch.setattr(
        rocm_aiter_ops, "triton_sparse_mla_reads_fp8_on_gfx942", lambda: reads_fp8
    )
    impl = ROCMAiterMLASparseImpl.__new__(ROCMAiterMLASparseImpl)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.qk_rope_head_dim = rope_dim
    impl.dcp_world_size = impl.pcp_world_size = 1
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16))

    got = impl._aiter_sparse_mla_unsupported_reason(vllm_config)
    if reason is None:
        assert got is None
    else:
        assert got is not None and reason in got


@pytest.mark.parametrize(
    "rope_dim",
    [0, 64],
    ids=["rope_free", "appended_rope"],  # GLM-5.3-Flash; GLM-5.1/5.2, V3.2
)
@pytest.mark.parametrize(
    ("kv_cache_dtype", "quantizes_q"),
    [("auto", False), ("fp8", False), ("fp8", True)],
    ids=["bf16", "fp8", "fp8_bf16_q"],  # fp8_bf16_q: gfx942's kernel
)
@torch.inference_mode()
def test_forward_mqa_prepares_triton_sparse_mla_inputs(
    monkeypatch, rope_dim: int, kv_cache_dtype: str, quantizes_q: bool
) -> None:
    """What forward_mqa hands aiter: global slots built from the request-local
    top-k rows, q quantized with the layer's scale (or, where the kernel
    quantizes q itself, q as is with fp8 dots), and the cache as stored."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        ROCMAiterMLASparseImpl,
    )

    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    kv_lora_rank, num_heads, topk, block_size = 512, 16, 128, 16
    head_size = kv_lora_rank + rope_dim
    fp8 = kv_cache_dtype == "fp8"

    # A decode row, then a short prefill.
    query_lens, seq_lens = [1, 5], [40, 20]
    num_tokens = sum(query_lens)
    block_table = torch.randperm(8, generator=gen).view(2, 4).to(device, torch.int32)
    topk_indices = torch.full((num_tokens, topk), -1, dtype=torch.int32)
    req_id_per_token: list[int] = []
    rows: list[list[int]] = []
    for req, (query_len, seq_len) in enumerate(zip(query_lens, seq_lens)):
        for pos in range(seq_len - query_len, seq_len):
            local = torch.randperm(pos + 1, generator=gen)
            topk_indices[len(rows), : pos + 1] = local.int()
            slots = block_table[req, local // block_size].cpu() * block_size
            rows.append((slots + local % block_size).tolist())
            req_id_per_token.append(req)
    indptr = torch.tensor([0] + [len(row) for row in rows]).cumsum(0)

    impl = ROCMAiterMLASparseImpl.__new__(ROCMAiterMLASparseImpl)
    impl.num_heads = num_heads
    impl.kv_lora_rank = kv_lora_rank
    impl.qk_rope_head_dim = rope_dim
    impl.scale = head_size**-0.5
    impl.sinks = torch.randn(num_heads, generator=gen).to(device)
    impl.kv_cache_dtype = kv_cache_dtype
    impl.topk_indices_buffer = topk_indices.to(device)
    impl.owns_indexer = True
    impl.index_epoch = 0
    impl.use_aiter_sparse_mla = True
    impl.aiter_sparse_mla_quantizes_q = quantizes_q
    layer = SimpleNamespace(
        _q_scale=torch.tensor([0.02], device=device),
        _k_scale=torch.tensor([0.01], device=device),
    )
    metadata = SimpleNamespace(
        num_actual_tokens=num_tokens,
        topk_tokens=topk,
        topk_start=0,
        req_id_per_token=torch.tensor(req_id_per_token, dtype=torch.int32).to(device),
        block_table=block_table,
        block_size=block_size,
        paged_kv_indptr=indptr.to(device, torch.int32),
        paged_kv_indices=torch.zeros(num_tokens * topk, dtype=torch.int32).to(device),
        attn_out_dtype=torch.bfloat16,
    )
    cache_dtype = current_platform.fp8_dtype() if fp8 else torch.bfloat16
    kv_cache = torch.zeros(8, block_size, head_size, device=device).to(cache_dtype)
    # Two rows of cudagraph padding past the real tokens.
    q = torch.randn(num_tokens + 2, num_heads, head_size, generator=gen).to(
        device, torch.bfloat16
    )
    calls = []
    monkeypatch.setattr(
        rocm_aiter_ops, "triton_sparse_mla_fwd", lambda *a, **k: calls.append((a, k))
    )

    out, lse = impl.forward_mqa(q, kv_cache, metadata, layer)

    assert len(calls) == 1
    (q_in, kv_in, o, sm_scale, kv_indptr, kv_indices), kwargs = calls[0]
    assert _rows_from_ragged(kv_indices, kv_indptr) == rows
    assert q_in.shape[0] == num_tokens
    if fp8 and not quantizes_q:
        assert q_in.dtype == cache_dtype
        torch.testing.assert_close(
            q_in.float() * layer._q_scale, q[:num_tokens].float(), atol=1e-3, rtol=0.07
        )
    else:
        assert q_in.data_ptr() == q.data_ptr()
    assert kv_in.shape == (8 * block_size, 1, 1, head_size)
    assert kv_in.data_ptr() == kv_cache.data_ptr()
    assert o.data_ptr() == out.data_ptr() and o.shape[0] == num_tokens
    assert sm_scale == impl.scale
    assert kwargs["kv_lora_rank"] == kv_lora_rank
    assert kwargs["qk_rope_head_dim"] == rope_dim
    assert kwargs["q_scale"] is layer._q_scale
    assert kwargs["kv_scale"] is layer._k_scale
    assert kwargs["attn_sink"] is impl.sinks
    assert kwargs["dot_precision"] == ("fp8" if quantizes_q else None)
    assert lse is None


@pytest.mark.parametrize(
    ("num_heads", "repeats", "block_h"),
    [
        pytest.param(16, 1, 16, id="tp4"),
        pytest.param(24, 1, 16, id="uneven_head_block"),
        pytest.param(16, 32, 16, id="tp4_prefill"),
        pytest.param(24, 32, 32, id="uneven_32_head_tile"),
        pytest.param(32, 32, 32, id="tp2_prefill"),
        pytest.param(64, 32, 64, id="tp1_prefill"),
        pytest.param(96, 32, 64, id="two_64_head_tiles"),
    ],
)
@torch.inference_mode()
def test_sparse_attn_prefill_fp8_dots_matches_reference(
    num_heads: int, repeats: int, block_h: int
) -> None:
    """The fp8-dots prefill kernel against float32 attention over what the
    cache holds: ragged rows, a row without keys, a cache scale. From 256
    query rows a call with more than 16 heads runs a 32- or 64-head tile."""
    from vllm.platforms.rocm import on_gfx942
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        _sparse_prefill_fp8_dots_tile,
        rocm_sparse_attn_prefill_fp8_dots,
    )

    if not on_gfx942():
        pytest.skip("the fp8-dots prefill kernel is routed on gfx942 only")
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(0)
    head_dim, num_kv, kv_scale = 512, 4096, 0.5
    lens = [0, 1, 31, 32, 33, 100, 2048, 2048] * repeats
    assert _sparse_prefill_fp8_dots_tile(len(lens), num_heads)[0] == block_h
    indptr = torch.tensor([0] + lens).cumsum(0).to(device, torch.int32)
    indices = torch.randint(num_kv, (sum(lens),), generator=gen).to(device, torch.int32)
    kv = torch.randn(num_kv, head_dim, generator=gen).clamp_(-3, 3) / kv_scale
    kv = kv.to(device).to(current_platform.fp8_dtype())
    q = torch.randn(len(lens), num_heads, head_dim, generator=gen).to(
        device, torch.bfloat16
    )
    scale = head_dim**-0.5
    out = torch.full_like(q, float("nan"))

    rocm_sparse_attn_prefill_fp8_dots(
        q=q,
        kv=kv,
        indices=indices,
        indptr=indptr,
        scale=scale,
        kv_scale=torch.tensor(kv_scale, device=device),
        output=out,
    )

    kv_f32 = kv.float() * kv_scale
    for row, num_keys in enumerate(lens):
        got = out[row].float()
        if num_keys == 0:
            assert not got.any()
            continue
        keys = kv_f32[indices[indptr[row] : indptr[row + 1]].long()]
        ref = torch.softmax(q[row].float() @ keys.T * scale, dim=-1) @ keys
        # q, the softmax weights and both dots are fp8: 3% on random rows.
        assert torch.linalg.norm(got - ref) / torch.linalg.norm(ref) < 0.05


@pytest.mark.parametrize(
    ("model", "compress_ratio"),
    [("deepseek_v41", 1), ("deepseek_v41", 2), ("deepseek_v4", 4)],
)
@torch.inference_mode()
def test_paged_prefill_indices_match_gathered_prefill(
    monkeypatch, model: str, compress_ratio: int
) -> None:
    """The aiter prefill reads the paged caches through the SWA builder's rows
    and build_prefill_topk_ragged_indices, and must attend exactly the keys the
    dequantize-and-gather prefill does."""
    import importlib

    from tests.v1.attention.utils import create_vllm_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        build_prefill_topk_ragged_indices,
    )
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    rocm = importlib.import_module(f"vllm.models.{model}.amd.rocm")
    builder_cls = (
        rocm.DeepseekV41ROCMAiterSparseSWAMetadataBuilder
        if model == "deepseek_v41"
        else rocm.DeepseekV4ROCMAiterSparseSWAMetadataBuilder
    )
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(compress_ratio)
    window, width, block_size, max_model_len = 16, 32, 16, 128
    comp_block = block_size // compress_ratio
    num_compressed = max_model_len // compress_ratio

    # A decode row, then prefills with and without a prefix.
    prefix_lens, query_lens = [20, 0, 13, 40], [1, 7, 20, 9]
    seq_lens = [p + q for p, q in zip(prefix_lens, query_lens)]
    num_decodes = num_decode_tokens = 1
    num_tokens = sum(query_lens)
    qsl = torch.tensor([0] + query_lens).cumsum(0).to(torch.int32)
    positions = torch.cat([torch.arange(p, s) for p, s in zip(prefix_lens, seq_lens)])
    token_to_req = torch.repeat_interleave(
        torch.arange(len(query_lens)), torch.tensor(query_lens)
    )
    swa_bt = torch.randperm(32, generator=gen)[:16].view(4, 4).to(device, torch.int32)
    comp_bt = torch.randperm(32, generator=gen)[:16].view(4, 4).to(device, torch.int32)

    vllm_config = create_vllm_config(
        model_name="facebook/opt-125m",
        max_model_len=max_model_len,
        block_size=block_size,
        max_num_seqs=4,
        max_num_batched_tokens=64,
        hf_config_override={
            "compress_ratios": [compress_ratio],
            "index_topk": width,
            "sliding_window": window,
        },
    )
    swa_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.bfloat16,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    slots = swa_bt.cpu()[token_to_req, positions // block_size] * block_size + (
        positions % block_size
    )
    common = CommonAttentionMetadata(
        query_start_loc=qsl.to(device),
        query_start_loc_cpu=qsl,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32).to(device),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=len(query_lens),
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=swa_bt,
        slot_mapping=slots.to(device, torch.int64),
        positions=positions.to(device),
        causal=True,
    )

    def build(enabled: bool):
        monkeypatch.setattr(
            rocm_aiter_ops, "is_triton_sparse_mla_enabled", lambda: enabled
        )
        return builder_cls(swa_spec, ["swa"], vllm_config, device).build(0, common)

    assert build(enabled=False).prefill_swa_ragged_indices is None
    md = build(enabled=True)
    assert md.num_decode_tokens == num_decode_tokens

    # Local top-k rows. Under each row's causal cap sit a failed candidate and
    # one past the pool; past the cap, stale values neither path may read.
    num_prefill_tokens = num_tokens - num_decode_tokens
    topk = torch.full((num_prefill_tokens, width), -1, dtype=torch.int32)
    for row in range(num_prefill_tokens):
        visible = (int(positions[row + num_decode_tokens]) + 1) // compress_ratio
        cap = min(visible, width)
        topk[row, :cap] = torch.randperm(visible, generator=gen)[:cap].int()
        if cap >= 2:
            topk[row, :2] = torch.tensor([-1, num_compressed + 3])
        topk[row, cap:] = torch.randint(
            0, num_compressed, (width - cap,), generator=gen
        ).int()
    topk = topk.to(device)

    topk_indices, topk_indptr = build_prefill_topk_ragged_indices(
        topk,
        md.token_to_req_indices,
        md.query_start_loc,
        md.seq_lens,
        md.is_valid_token,
        comp_bt,
        block_size=comp_block,
        compress_ratio=compress_ratio,
        num_compressed=num_compressed,
        token_offset=num_decode_tokens,
    )
    paged_keys = [
        sorted([("s", x) for x in swa if x >= 0] + [("c", x) for x in top if x >= 0])
        for swa, top in zip(
            _rows_from_ragged(
                md.prefill_swa_ragged_indices, md.prefill_swa_ragged_indptr
            ),
            _rows_from_ragged(topk_indices, topk_indptr),
        )
    ]

    # The gathered path's combine, mapped from workspace offsets to cache slots.
    M = num_compressed + window + num_tokens
    combined, combined_lens = rocm.combine_topk_swa_indices(
        topk,
        md.query_start_loc[num_decodes:],
        md.prefill_seq_lens,
        md.prefill_gather_lens,
        window,
        compress_ratio,
        width,
        M,
        num_compressed,
    )
    gather_start = (md.prefill_seq_lens - md.prefill_gather_lens).tolist()
    swa_bt_cpu, comp_bt_cpu = swa_bt.cpu(), comp_bt.cpu()

    def slot(block_table, req, pos, size):
        return int(block_table[req, pos // size]) * size + pos % size

    gathered_keys = []
    for row, (values, n) in enumerate(zip(combined.tolist(), combined_lens.tolist())):
        req = int(token_to_req[row + num_decode_tokens])
        chunk_req = req - num_decodes
        keys = []
        for value in values[:n]:
            if value < 0:
                continue
            offset = value - chunk_req * M
            if offset < num_compressed:
                keys.append(("c", slot(comp_bt_cpu, req, offset, comp_block)))
            else:
                pos = gather_start[chunk_req] + offset - num_compressed
                keys.append(("s", slot(swa_bt_cpu, req, pos, block_size)))
        gathered_keys.append(sorted(keys))

    assert paged_keys == gathered_keys


@pytest.mark.parametrize("model", ["deepseek_v4", "deepseek_v41"])
def test_aiter_sparse_mla_stays_off_with_kv_connector(monkeypatch, model) -> None:
    import importlib

    from vllm._aiter_ops import rocm_aiter_ops

    rocm = importlib.import_module(f"vllm.models.{model}.amd.rocm")
    monkeypatch.setattr(rocm_aiter_ops, "is_triton_sparse_mla_enabled", lambda: True)
    assert rocm._aiter_sparse_mla_enabled(False)
    assert not rocm._aiter_sparse_mla_enabled(True)


def _swa_forward_mqa_case(
    monkeypatch, rocm, builder_cls, layer_cls, num_heads: int, compress_ratio: int
):
    """An SWA-only layer of `layer_cls` over a mixed decode + prefill batch,
    with a real fp8_ds_mla cache and `builder_cls` metadata. Returns the
    layer, the builder, q, positions and the torch reference: attention with
    the sink over each token's window, before the inverse RoPE."""
    from tests.v1.attention.utils import create_vllm_config
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v4.common.ops import dequantize_and_gather_k_cache
    from vllm.models.deepseek_v4.common.ops.cache_utils import (
        quantize_and_insert_k_cache,
    )
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.kv_cache_interface import MLAAttentionSpec

    device = torch.device("cuda")
    head_dim, nope_dim, rope_dim = 512, 448, 64
    window, block_size, max_model_len = 128, 64, 1024

    # Two decode rows, then prefills with and without a prefix.
    prefix_lens, query_lens = [300, 700, 100, 0], [1, 1, 40, 50]
    seq_lens = [p + q for p, q in zip(prefix_lens, query_lens)]
    num_reqs, num_tokens = len(query_lens), sum(query_lens)
    num_blocks = num_reqs * max_model_len // block_size
    block_table = torch.randperm(num_blocks, device=device).view(num_reqs, -1).int()
    positions = torch.cat([torch.arange(p, s) for p, s in zip(prefix_lens, seq_lens)])
    token_to_req = torch.repeat_interleave(
        torch.arange(num_reqs), torch.tensor(query_lens)
    )
    positions = positions.to(device)

    def slots(req, pos):
        block = block_table[req, pos // block_size].long()
        return block * block_size + pos % block_size

    # The SWA cache holds every token so far, this step's included.
    swa_cache = torch.zeros(
        (num_blocks, block_size, 584), dtype=torch.uint8, device=device
    )
    for req, seq_len in enumerate(seq_lens):
        k = torch.randn(seq_len, head_dim, device=device) * 0.5
        pos = torch.arange(seq_len, device=device)
        quantize_and_insert_k_cache(
            k.bfloat16(), swa_cache, slots(req, pos), block_size=block_size
        )

    vllm_config = create_vllm_config(
        model_name="facebook/opt-125m",
        max_model_len=max_model_len,
        block_size=block_size,
        max_num_seqs=num_reqs,
        max_num_batched_tokens=256,
        hf_config_override={
            "compress_ratios": [compress_ratio],
            "sliding_window": window,
        },
    )
    vllm_config.model_config.model_arch_config.total_num_attention_heads = num_heads
    swa_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=head_dim,
        dtype=torch.bfloat16,
        cache_dtype_str="fp8_ds_mla",
        model_version="deepseek_v4",
    )
    qsl = torch.tensor([0] + query_lens).cumsum(0).to(torch.int32)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32)
    common = CommonAttentionMetadata(
        query_start_loc=qsl.to(device),
        query_start_loc_cpu=qsl,
        seq_lens=seq_lens_t.to(device),
        seq_lens_cpu_upper_bound=seq_lens_t,
        num_reqs=num_reqs,
        num_actual_tokens=num_tokens,
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=block_table,
        slot_mapping=slots(token_to_req.to(device), positions),
        positions=positions,
        causal=True,
    )
    monkeypatch.setattr(rocm_aiter_ops, "is_triton_sparse_mla_enabled", lambda: True)
    swa_builder = builder_cls(swa_spec, ["swa"], vllm_config, device)
    swa_metadata = swa_builder.build(0, common)
    monkeypatch.setattr(
        rocm,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"swa": swa_metadata}),
    )

    inv_freq = 1.0 / 10000 ** (
        torch.arange(0, rope_dim, 2, device=device).float() / rope_dim
    )
    freqs = torch.outer(torch.arange(max_model_len, device=device).float(), inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)

    # The attributes the decode and prefill paths read.
    attn = layer_cls.__new__(layer_cls)
    torch.nn.Module.__init__(attn)
    attn.prefix = "attn"
    attn.swa_cache_layer = SimpleNamespace(prefix="swa", kv_cache=swa_cache)
    attn.kv_cache = None
    attn.compressed_cache_prefix = None
    attn.compress_ratio = compress_ratio
    attn.window_size = window
    attn.max_image_tokens = 0
    attn.topk_indices_buffer = torch.full(
        (num_tokens, 1), -1, dtype=torch.int32, device=device
    )
    attn.n_local_heads = num_heads
    attn.head_dim, attn.nope_head_dim, attn.rope_head_dim = head_dim, nope_dim, rope_dim
    attn.scale = head_dim**-0.5
    attn.attn_sink = torch.randn(num_heads, device=device)
    attn.kv_cache_dtype = "fp8_ds_mla"
    attn._has_foreign_kv_writer = False
    attn.use_pcp = False
    attn.rotary_emb = SimpleNamespace(cos_sin_cache=cos_sin_cache)

    q = (torch.randn(num_tokens, num_heads, head_dim, device=device) * 0.5).bfloat16()

    keys = torch.empty(
        num_reqs, max(seq_lens), head_dim, dtype=torch.bfloat16, device=device
    )
    dequantize_and_gather_k_cache(
        keys,
        swa_cache,
        seq_lens=seq_lens_t.to(device),
        gather_lens=None,
        block_table=block_table,
        block_size=block_size,
        offset=0,
        use_fnuz=current_platform.is_fp8_fnuz(),
    )
    expected = torch.empty(num_tokens, num_heads, head_dim, device=device)
    for row in range(num_tokens):
        pos = int(positions[row])
        k = keys[token_to_req[row], max(0, pos - window + 1) : pos + 1].float()
        scores = q[row].float() @ k.T * attn.scale
        m = torch.maximum(scores.amax(-1), attn.attn_sink)
        p = torch.exp(scores - m[:, None])
        expected[row] = p @ k / (p.sum(-1) + torch.exp(attn.attn_sink - m))[:, None]
    return attn, swa_builder, q, positions, expected


def _inverse_gptj_rope(x, positions, cos_sin_cache, nope_dim: int) -> torch.Tensor:
    cos, sin = cos_sin_cache[positions].unsqueeze(1).chunk(2, dim=-1)
    x = x.clone()
    even = x[..., nope_dim::2].clone()
    odd = x[..., nope_dim + 1 :: 2].clone()
    x[..., nope_dim::2] = even * cos + odd * sin
    x[..., nope_dim + 1 :: 2] = odd * cos - even * sin
    return x


def _max_row_rel_err(actual: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
    # Per row, so a single unrotated or twice-rotated row cannot hide.
    err = (actual.float() - expected).flatten(1).norm(dim=1)
    return (err / expected.flatten(1).norm(dim=1)).max()


@pytest.mark.parametrize("wo_a_fp8", [False, True])
@pytest.mark.parametrize(
    "num_heads", [64, 128], ids=["aiter", "aiter_decode_opus_prefill"]
)
@torch.inference_mode()
def test_deepseek_v4_forward_mqa_matches_reference(
    monkeypatch,
    workspace_init,
    num_heads: int,
    wo_a_fp8: bool,
) -> None:
    """forward_mqa on a mixed decode + prefill batch matches a torch reference
    whichever kernels serve it: each row comes out inverse-RoPE'd exactly once,
    by the store of the kernel that wrote it or by the standalone pass. With an
    fp8 wo_a no row is rotated here (inverse_rope_group_quant does it later)."""
    import vllm.models.deepseek_v4.amd.rocm as rocm
    from vllm.platforms.rocm import on_gfx950
    from vllm.utils.torch_utils import set_random_seed

    if not on_gfx950():
        pytest.skip("the aiter sparse MLA kernel is gfx950-only")
    set_random_seed(0)
    attn, swa_builder, q, positions, expected = _swa_forward_mqa_case(
        monkeypatch,
        rocm,
        rocm.DeepseekV4ROCMAiterSparseSWAMetadataBuilder,
        rocm.DeepseekV4ROCMAiterMLAAttention,
        num_heads,
        compress_ratio=1,
    )
    attn._wo_a_fp8_weight = torch.empty(0) if wo_a_fp8 else None
    attn._use_aiter_sparse_mla_decode = rocm._aiter_sparse_mla_enabled(False)
    attn._use_aiter_sparse_mla_prefill = swa_builder._use_aiter_sparse_mla_prefill
    attn._plain_fp8_kv = False

    output = torch.empty_like(q)
    attn.forward_mqa(q, None, positions, output)

    if not wo_a_fp8:
        expected = _inverse_gptj_rope(
            expected, positions, attn.rotary_emb.cos_sin_cache, attn.nope_head_dim
        )
    assert _max_row_rel_err(output, expected) < 1e-2


@torch.inference_mode()
def test_deepseek_v41_forward_mqa_mxfp8_matches_reference(
    monkeypatch, workspace_init
) -> None:
    """V4.1's forward_mqa into the MXFP8 wo_a input: aiter's store applies the
    inverse RoPE and quantizes every decode and prefill row."""
    import vllm.models.deepseek_v41.amd.rocm as rocm
    from vllm.platforms.rocm import on_gfx950
    from vllm.utils.torch_utils import set_random_seed

    if not on_gfx950():
        pytest.skip("the aiter sparse MLA kernel is gfx950-only")
    set_random_seed(0)
    attn, swa_builder, q, positions, expected = _swa_forward_mqa_case(
        monkeypatch,
        rocm,
        rocm.DeepseekV41ROCMAiterSparseSWAMetadataBuilder,
        rocm.DeepseekV41ROCMAiterMLAAttention,
        num_heads=64,
        compress_ratio=0,
    )
    attn._use_aiter_sparse_mla = swa_builder._use_aiter_sparse_mla
    attn._plain_fp8_kv = False

    output = attn._alloc_attn_out(q.shape[0], q)
    attn.forward_mqa(q, None, positions, output)

    expected = _inverse_gptj_rope(
        expected, positions, attn.rotary_emb.cos_sin_cache, attn.nope_head_dim
    )
    blocks = output.data.float().view(q.shape[0], -1, 32)
    blocks = blocks * torch.exp2(output.scale.float() - 127).unsqueeze(-1)
    # MXFP8 rounding alone puts rows about 0.03 rel-L2 off.
    assert _max_row_rel_err(blocks.view_as(q), expected) < 0.05


@pytest.mark.parametrize("model", ["deepseek_v4", "deepseek_v41"])
@pytest.mark.parametrize("width", [8, 128, 1024, 2048])
@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_sparse_mla_store_epilogue_topk_indices_are_compact(
    model: str, width: int, use_graph: bool
) -> None:
    """Unmasked attention must see every valid key and no negative live slots."""
    import importlib

    build = importlib.import_module(
        f"vllm.models.{model}.amd.rocm"
    ).compute_global_topk_ragged_indices_and_indptr

    source = (
        torch.arange(4 * width, dtype=torch.int32, device="cpu").view(4, width) % 64
    )
    source[0, 1::3] = -1
    source[1] = -1
    source[2, [0, width // 2, width - 1]] = -1
    valid = torch.tensor([True, True, True, False], device="cpu")
    requests = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device="cpu")
    table = torch.arange(32, dtype=torch.int32, device="cpu").view(2, 16).flip(1)
    # Keep a padded row stride on the inputs.
    backing = torch.full((4, width + 3), -1, dtype=torch.int32, device="cuda")
    indices = backing[:, :width]
    indices.copy_(source)
    valid_gpu = valid.to("cuda")
    requests_gpu = requests.to("cuda")
    table_gpu = table.to("cuda")

    def run():
        return build(indices, requests_gpu, table_gpu, 4, valid_gpu)

    def check(result):
        flat, indptr, lengths = result
        expected = [
            [int(table[r, x // 4]) * 4 + x % 4 for x in row if x >= 0] if keep else []
            for row, r, keep in zip(source.tolist(), requests.tolist(), valid.tolist())
        ]
        live = flat[: int(indptr[-1])]
        assert (live >= 0).all(), "negative top-k slot inside a live indptr range"
        assert _rows_from_ragged(flat, indptr) == expected
        assert lengths.tolist() == [len(row) for row in expected]

    check(run())
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        # Replay with different lengths and holes at the same input addresses.
        source = source.roll(1, dims=1)
        valid = torch.tensor([True, False, True, True], device="cpu")
        indices.copy_(source)
        valid_gpu.copy_(valid)
        graph.replay()
        check(captured)


@pytest.mark.parametrize("use_graph", [False, True])
@torch.inference_mode()
def test_sparse_mla_store_epilogue_req_index_mapper_live_indices_are_nonnegative(
    use_graph: bool,
) -> None:
    """The request-to-global index mapper bounds invalid local slots and does
    not touch the unused tail."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
        triton_convert_req_index_to_global_index,
    )

    indices = torch.full((3, 128), -1, dtype=torch.int32, device="cuda")
    indices[0, :5] = torch.tensor([-1, 0, 4, 8, -1], device="cuda")
    indices[2, :3] = torch.tensor([7, -1, 3], device="cuda")
    requests = torch.tensor([0, 0, 1], dtype=torch.int32, device="cuda")
    table = torch.tensor([[3, 1], [2, 0]], dtype=torch.int32, device="cuda")
    indptr = torch.tensor([0, 5, 5, 8], dtype=torch.int32, device="cuda")
    mapped = torch.full((384,), -777, dtype=torch.int32, device="cuda")

    def run():
        triton_convert_req_index_to_global_index(
            requests,
            table,
            indices,
            indptr,
            mapped,
            BLOCK_STRIDE_ROWS=4,
            BLOCK_SIZE=4,
            NUM_TOPK_TOKENS=128,
        )

    run()
    assert mapped[:8].tolist() == [0, 12, 4, 0, 0, 3, 0, 11]
    assert (mapped[8:] == -777).all()
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        indices[0, 0] = 7
        indptr.copy_(torch.tensor([0, 1, 1, 1], dtype=torch.int32, device="cuda"))
        mapped.fill_(-777)
        graph.replay()
        assert mapped[0].item() == 7
        assert (mapped[1:] == -777).all()


@pytest.mark.parametrize("output", ["bf16", "mxfp8"])
@pytest.mark.parametrize(
    "cache_dtype, q_dtype",
    [
        ("fp8_ds_mla", torch.bfloat16),
        ("fp8_e4m3", torch.bfloat16),
        ("fp8_e4m3", torch.float8_e4m3fn),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 256])
@torch.inference_mode()
def test_sparse_mla_store_epilogue_matches_standalone_passes(
    output: str, cache_dtype: str, q_dtype: torch.dtype, num_tokens: int
) -> None:
    """The inverse RoPE (and MXFP8 quantization) aiter applies in its store
    matches running the kernel without it and then the standalone passes it
    replaces: rocm_inverse_rope_rows_ / rocm_inverse_rope_mxfp8_rows."""
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.models.deepseek_v4.common.ops.cache_utils import (
        quantize_and_insert_k_cache,
    )
    from vllm.platforms.rocm import on_gfx950
    from vllm.utils.torch_utils import set_random_seed
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_inverse_rope_mxfp8_rows,
        rocm_inverse_rope_rows_,
    )

    if not on_gfx950():
        pytest.skip("the aiter sparse MLA kernel is gfx950-only")
    device = torch.device("cuda")
    set_random_seed(0)
    num_heads, head_dim, rope_dim, block_size = 64, 512, 64, 64
    kv_scale = torch.tensor([0.01], dtype=torch.float32, device=device)
    q_scale = torch.tensor([0.01], dtype=torch.float32, device=device)

    def make_kv_cache(num_rows: int) -> torch.Tensor:
        if cache_dtype == "fp8_e4m3":
            values = (
                torch.randn(
                    num_rows // block_size,
                    block_size,
                    head_dim,
                    dtype=torch.float32,
                    device=device,
                )
                * 0.5
            )
            limits = torch.finfo(torch.float8_e4m3fn)
            return (
                (values / kv_scale)
                .clamp(limits.min, limits.max)
                .to(torch.float8_e4m3fn)
            )
        cache = torch.zeros(
            (num_rows // block_size, block_size, 584), dtype=torch.uint8, device=device
        )
        k = torch.randn(num_rows, head_dim, device=device) * 0.5
        slots = torch.arange(num_rows, device=device)
        quantize_and_insert_k_cache(k.bfloat16(), cache, slots, block_size=block_size)
        return cache

    def ragged(keys_per_row: int, num_rows: int):
        indices = torch.cat(
            [
                torch.randperm(num_rows, device=device)[:keys_per_row]
                for _ in range(num_tokens)
            ]
        )
        if cache_dtype == "fp8_e4m3":
            from vllm.models.deepseek_v4.amd.rocm import (
                compute_global_topk_ragged_indices_and_indptr,
            )

            # Use the production packer with holes before unmasked attention.
            dense = torch.full(
                (num_tokens, 2 * keys_per_row), -1, dtype=torch.int32, device=device
            )
            dense[:, ::2] = indices.view(num_tokens, keys_per_row).int()
            if num_tokens > 1:
                dense[0] = -1
            flat, indptr, _ = compute_global_topk_ragged_indices_and_indptr(
                dense,
                torch.zeros(num_tokens, dtype=torch.int32, device=device),
                torch.arange(
                    num_rows // block_size, dtype=torch.int32, device=device
                ).view(1, -1),
                block_size,
                torch.ones(num_tokens, dtype=torch.bool, device=device),
            )
            assert (flat[: int(indptr[-1])] >= 0).all()
            flat[int(indptr[-1]) :].fill_(-1)
            return indptr, flat
        indptr = torch.arange(0, (num_tokens + 1) * keys_per_row, keys_per_row)
        return indptr.to(device, torch.int32), indices.int()

    swa_cache, compressed_cache = make_kv_cache(256), make_kv_cache(128)
    swa_indptr, swa_indices = ragged(32, 256)
    topk_indptr, topk_indices = ragged(48, 128)
    q = (torch.randn(num_tokens, num_heads, head_dim, device=device) * 0.5).bfloat16()
    if q_dtype == torch.float8_e4m3fn:
        q = (q.float() / q_scale).to(q_dtype)
    sink = torch.randn(num_heads, device=device)
    positions = torch.randint(0, 4096, (num_tokens,), device=device)
    inv_freq = 1.0 / 10000 ** (
        torch.arange(0, rope_dim, 2, device=device).float() / rope_dim
    )
    freqs = torch.outer(torch.arange(4096, device=device).float(), inv_freq)
    cos_sin_cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1)

    def sparse_mla(o, rotate: bool, out_mxfp8=None) -> None:
        plain_kwargs = {}
        if cache_dtype == "fp8_e4m3":
            plain_kwargs = {
                "qk_rope_head_dim": 0,
                "q_scale": q_scale,
                "kv_scale": kv_scale,
                "has_invalid": False,
                "dot_precision": "fp8",
            }
        rocm_aiter_ops.triton_sparse_mla_fwd(
            q,
            swa_cache,
            o,
            head_dim**-0.5,
            swa_indptr,
            swa_indices,
            attn_sink=sink,
            extra_kv_buffer=compressed_cache,
            extra_kv_indptr=topk_indptr,
            extra_kv_indices=topk_indices,
            inv_rope_positions=positions if rotate else None,
            inv_rope_cos_sin_cache=cos_sin_cache if rotate else None,
            out_mxfp8=out_mxfp8,
            **plain_kwargs,
        )

    unrotated = torch.empty(q.shape, dtype=torch.bfloat16, device=device)
    sparse_mla(unrotated, rotate=False)
    if cache_dtype == "fp8_e4m3" and num_tokens > 1:
        assert (unrotated[0] == 0).all()
    expected = unrotated.clone()
    rocm_inverse_rope_rows_(expected, positions, cos_sin_cache, rope_dim)

    if output == "bf16":
        fused = torch.empty_like(unrotated)
        sparse_mla(fused, rotate=True)
        torch.testing.assert_close(fused, expected)
        return

    def mxfp8_buffers():
        return (
            torch.empty(
                num_tokens,
                num_heads * head_dim,
                dtype=torch.float8_e4m3fn,
                device=device,
            ),
            torch.empty(
                num_tokens, num_heads * head_dim // 32, dtype=torch.uint8, device=device
            ),
        )

    def dequantize(data, scale):
        blocks = data.float().view(num_tokens, -1, 32)
        blocks = blocks * torch.exp2(scale.float() - 127).unsqueeze(-1)
        return blocks.view_as(q)

    fused_mxfp8 = mxfp8_buffers()
    sparse_mla(None, rotate=True, out_mxfp8=fused_mxfp8)
    standalone_mxfp8 = mxfp8_buffers()
    rocm_inverse_rope_mxfp8_rows(
        unrotated, positions, cos_sin_cache, rope_dim, *standalone_mxfp8
    )
    # MXFP8 rounding alone puts both about 0.03 rel-L2 off the bf16 rows
    for data, scale in (fused_mxfp8, standalone_mxfp8):
        actual = dequantize(data, scale)
        if cache_dtype == "fp8_e4m3" and num_tokens > 1:
            assert (actual[0] == 0).all()
        err = (actual - expected.float()).norm()
        assert err / expected.float().norm() < 0.05


def test_dsv4_swa_replay_only_with_a_connector_that_asks() -> None:
    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.models.deepseek_v4.compressor import dsv4_swa_replay_enabled

    def config(connector="UMBPStoreConnector", extra=None, pcp=1):
        extra = {"rebuild_sliding_window": True} if extra is None else extra
        return SimpleNamespace(
            kv_transfer_config=None
            if connector is None
            else KVTransferConfig(
                kv_connector=connector,
                kv_role="kv_both",
                kv_connector_extra_config=extra,
            ),
            cache_config=SimpleNamespace(swa_bounded_replay=True),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        )

    assert dsv4_swa_replay_enabled(config())
    assert not dsv4_swa_replay_enabled(config(None))
    assert not dsv4_swa_replay_enabled(config("ExampleConnector"))
    assert not dsv4_swa_replay_enabled(config(extra={}))
    assert not dsv4_swa_replay_enabled(config(extra={"rebuild_sliding_window": False}))
    assert not dsv4_swa_replay_enabled(config(pcp=2))
