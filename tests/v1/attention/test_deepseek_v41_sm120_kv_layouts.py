# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120 DeepSeek-V4.1 inline KV cache layout support (ue8m0_g32 / nvfp4_ds_mla)."""

import math
from types import SimpleNamespace

import pytest
import torch

from vllm.models.deepseek_v41 import attention as dsv41_attention
from vllm.models.deepseek_v41.nvidia.flashinfer_sparse import (
    DeepseekV4FlashInferMLASparseBackend,
    DeepseekV4FlashInferSM120Attention,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability


def _mock_cuda_family(monkeypatch: pytest.MonkeyPatch, family: int) -> None:
    monkeypatch.setattr(dsv41_attention.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        dsv41_attention.current_platform,
        "is_device_capability_family",
        lambda cap, device_id=0: cap // 10 == family // 10,
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize("dsv41_inline_available", [True, False])
def test_sm120_use_v41_mxfp8_kv_record_follows_flashinfer_support(
    monkeypatch: pytest.MonkeyPatch,
    dsv41_inline_available: bool,
) -> None:
    _mock_cuda_family(monkeypatch, 120)
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120_dsv41_inline",
        lambda: dsv41_inline_available,
    )
    assert dsv41_attention._use_v41_mxfp8_kv_record() is dsv41_inline_available


@pytest.mark.cpu_test
def test_sm120_backend_supports_combination_nvfp4_ds_mla(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sm120 = DeviceCapability(12, 0)
    sm100 = DeviceCapability(10, 0)

    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120", lambda: True
    )
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120_dsv41_inline",
        lambda: True,
    )
    assert (
        DeepseekV4FlashInferMLASparseBackend.supports_combination(
            head_size=512,
            dtype=torch.bfloat16,
            kv_cache_dtype="nvfp4_ds_mla",
            block_size=64,
            use_mla=True,
            has_sink=True,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=sm120,
        )
        is None
    )
    assert (
        DeepseekV4FlashInferMLASparseBackend.supports_combination(
            head_size=512,
            dtype=torch.bfloat16,
            kv_cache_dtype="fp8_ds_mla",
            block_size=64,
            use_mla=True,
            has_sink=True,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=sm120,
        )
        is None
    )
    # SM100 FlashInfer backend keeps plain per-tensor FP8/BF16 only.
    assert (
        DeepseekV4FlashInferMLASparseBackend.supports_combination(
            head_size=512,
            dtype=torch.bfloat16,
            kv_cache_dtype="nvfp4_ds_mla",
            block_size=128,
            use_mla=True,
            has_sink=True,
            use_sparse=True,
            use_mm_prefix=False,
            device_capability=sm100,
        )
        is not None
    )

    # Without dsv4_1_inline in FlashInfer, nvfp4_ds_mla is rejected on SM120.
    monkeypatch.setattr(
        "vllm.utils.flashinfer.has_flashinfer_sparse_mla_sm120_dsv41_inline",
        lambda: False,
    )
    err = DeepseekV4FlashInferMLASparseBackend.supports_combination(
        head_size=512,
        dtype=torch.bfloat16,
        kv_cache_dtype="nvfp4_ds_mla",
        block_size=64,
        use_mla=True,
        has_sink=True,
        use_sparse=True,
        use_mm_prefix=False,
        device_capability=sm120,
    )
    assert err is not None and "dsv4_1_inline" in err


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("kv_mxfp8", "kv_cache_dtype", "has_extra", "expected"),
    [
        (False, "fp8_ds_mla", True, None),
        (False, "fp8_ds_mla", False, None),
        (True, "fp8_ds_mla", True, "fp8_dsv41_inline"),
        (True, "fp8_ds_mla", False, "fp8_dsv41_inline"),
        (True, "nvfp4_ds_mla", False, "fp8_dsv41_inline"),
        (True, "nvfp4_ds_mla", True, "fp8_dsv41_inline_fp4_ca"),
    ],
)
def test_sm120_kv_cache_format_selection(
    kv_mxfp8: bool,
    kv_cache_dtype: str,
    has_extra: bool,
    expected: str | None,
) -> None:
    stub = SimpleNamespace(kv_mxfp8=kv_mxfp8, kv_cache_dtype=kv_cache_dtype)
    assert (
        DeepseekV4FlashInferSM120Attention._kv_cache_format(stub, has_extra=has_extra)
        == expected
    )


def _is_sm120_cuda() -> bool:
    return (
        torch.cuda.is_available()
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    )


@pytest.mark.skipif(not _is_sm120_cuda(), reason="Requires SM120 CUDA GPU")
@pytest.mark.parametrize(
    ("kv_cache_dtype", "ca_bytes", "min_cos"),
    [
        ("fp8_ds_mla", 528, 0.998),
        ("nvfp4_ds_mla", 288, 0.995),
    ],
)
@pytest.mark.parametrize("num_tokens", [1, 8, 128])
def test_sm120_v41_inline_padded_decode_and_prefill_accuracy(
    kv_cache_dtype: str,
    ca_bytes: int,
    min_cos: float,
    num_tokens: int,
) -> None:
    from vllm.models.deepseek_v41.common.ops import (
        compute_global_topk_indices_and_lens,
        remap_packed_sparse_indices,
    )
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        rope_quant_insert,
    )
    from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120_dsv41_inline

    if not has_flashinfer_sparse_mla_sm120_dsv41_inline():
        pytest.skip("Installed FlashInfer lacks SM120 dsv4_1_inline support")

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    cos_sin = torch.zeros((256, 64), dtype=torch.float32, device=device)
    cos_sin[:, :32] = 1.0  # identity RoPE

    num_blocks = 16
    swa_bs = 32
    ca_bs = 32
    # Padded interleaved block stride matching unified hybrid KV pool alignment.
    page_bytes = math.lcm(528, 288) * 12

    n_swa = 64
    n_ca = 64
    kv_swa = torch.randn((n_swa, 512), dtype=torch.bfloat16, device=device) * 0.5
    kv_ca = torch.randn((n_ca, 512), dtype=torch.bfloat16, device=device) * 0.5
    pos = torch.arange(n_swa, dtype=torch.int64, device=device)

    # Non-zero physical blocks (2, 5 for SWA; 3, 7 for compressed) to exercise
    # page-gap remapping.
    swa_slots = torch.cat(
        [
            torch.arange(2 * swa_bs, 3 * swa_bs, device=device),
            torch.arange(5 * swa_bs, 6 * swa_bs, device=device),
        ]
    ).to(torch.int64)
    ca_slots = torch.cat(
        [
            torch.arange(3 * ca_bs, 4 * ca_bs, device=device),
            torch.arange(7 * ca_bs, 8 * ca_bs, device=device),
        ]
    ).to(torch.int64)

    swa_raw = torch.zeros((num_blocks, page_bytes), dtype=torch.uint8, device=device)
    swa_buf = swa_raw[:, : swa_bs * 528].view(num_blocks, swa_bs, 528)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        kv_swa, swa_buf, swa_slots, pos, cos_sin, swa_bs, None, True
    )

    ca_raw = torch.zeros((num_blocks, page_bytes), dtype=torch.uint8, device=device)
    ca_buf = ca_raw[:, : ca_bs * ca_bytes].view(num_blocks, ca_bs, ca_bytes)
    rope_quant_insert(kv_ca, pos, cos_sin, ca_buf, ca_slots, compress_ratio=1)

    # Verify remap_packed_sparse_indices preserves -1 sentinels.
    swa_span = page_bytes // 528
    ca_span = page_bytes // ca_bytes
    logical_swa = torch.full((num_tokens, 1, 128), -1, dtype=torch.int32, device=device)
    logical_swa[:, 0, :n_swa] = swa_slots.to(torch.int32)
    remapped_swa = remap_packed_sparse_indices(logical_swa, swa_bs, swa_span)
    assert (remapped_swa[:, 0, n_swa:] == -1).all()

    # Verify compute_global_topk_indices_and_lens honors block_span.
    local_topk = torch.full((num_tokens, 512), -1, dtype=torch.int32, device=device)
    local_topk[:, :n_ca] = torch.arange(n_ca, dtype=torch.int32, device=device)
    token_to_req = torch.zeros((num_tokens,), dtype=torch.int32, device=device)
    block_table = torch.tensor([[3, 7]], dtype=torch.int32, device=device)
    is_valid = torch.ones((num_tokens,), dtype=torch.bool, device=device)
    remapped_ca, ca_lens = compute_global_topk_indices_and_lens(
        local_topk,
        token_to_req,
        block_table,
        ca_bs,
        is_valid,
        block_span=ca_span,
    )
    assert (ca_lens == n_ca).all()
    assert (remapped_ca[:, n_ca:] == -1).all()

    # Exercise DeepseekV4FlashInferSM120Attention._forward_decode / _forward_prefill.
    q = torch.randn((num_tokens, 64, 512), dtype=torch.bfloat16, device=device) * 0.2
    sinks = torch.randn((64,), dtype=torch.float32, device=device) * 0.5
    out = torch.empty_like(q)

    layer = object.__new__(DeepseekV4FlashInferSM120Attention)
    layer.kv_mxfp8 = True
    layer.kv_cache_dtype = kv_cache_dtype
    layer.kv_cache_torch_dtype = torch.uint8
    layer.compress_ratio = 1
    layer.scale = 512**-0.5
    layer.attn_sink = sinks
    layer.topk_indices_buffer = local_topk
    layer.swa_cache_layer = SimpleNamespace(kv_cache=swa_buf)
    layer.PREFILL_CHUNK_SIZE = 16

    is_decode = num_tokens <= 8
    swa_lens = torch.full((num_tokens,), n_swa, dtype=torch.int32, device=device)
    attn_meta = SimpleNamespace(block_size=ca_bs, block_table=block_table)
    swa_meta = SimpleNamespace(
        num_decodes=1 if is_decode else 0,
        num_prefills=0 if is_decode else 1,
        num_decode_tokens=num_tokens if is_decode else 0,
        num_prefill_tokens=0 if is_decode else num_tokens,
        block_size=swa_bs,
        token_to_req_indices=token_to_req,
        is_valid_token=is_valid,
        decode_swa_indices=logical_swa if is_decode else None,
        decode_swa_lens=swa_lens if is_decode else None,
        prefill_swa_indices=None if is_decode else logical_swa,
        prefill_swa_lens=None if is_decode else swa_lens,
        query_start_loc_cpu=torch.tensor([0, num_tokens], dtype=torch.int32),
        flashinfer_sparse_index_cache={},
    )
    if is_decode:
        layer._forward_decode(
            q=q,
            kv_cache=ca_buf,
            swa_metadata=swa_meta,
            attn_metadata=attn_meta,
            swa_only=False,
            output=out,
        )
        assert f"sm120_swa_decode_{swa_span}" in swa_meta.flashinfer_sparse_index_cache
    else:
        layer._forward_prefill(
            q=q,
            compressed_k_cache=ca_buf,
            swa_k_cache=swa_buf,
            output=out,
            attn_metadata=attn_meta,
            swa_metadata=swa_meta,
        )
        assert f"sm120_swa_prefill_{swa_span}" in swa_meta.flashinfer_sparse_index_cache

    torch.accelerator.synchronize()
    all_k = torch.cat([kv_swa, kv_ca], dim=0).float()
    scores = torch.einsum("thd,nd->thn", q.float(), all_k) * (512**-0.5)
    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    ref = torch.einsum("thn,nd->thd", torch.softmax(scores, dim=-1), all_k)
    ref = ref * torch.sigmoid(lse - sinks.view(1, 64, 1))
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > min_cos, (
        f"cos={cos:.6f} <= {min_cos} for {kv_cache_dtype} T={num_tokens}"
    )
