# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math
from types import SimpleNamespace

import pytest
import torch

if torch.version.cuda is None:
    pytest.skip("requires a CUDA build of PyTorch", allow_module_level=True)

from tests.kernels.quantization.nvfp4_utils import dequant_nvfp4_kv_cache
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.torch_utils import (
    fp8_k_nvfp4_v_cache_split_views,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backends.flashinfer import (
    FlashInferBackend,
    FlashInferDecodeKernel,
    FlashInferMetadataBuilder,
)

requires_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100 or SM103",
)


def _to_fp8(x: torch.Tensor) -> tuple[torch.Tensor, float]:
    scale = float(x.abs().amax().item() / torch.finfo(torch.float8_e4m3fn).max)
    return (x / scale).to(torch.float8_e4m3fn), scale


def test_fp8_k_nvfp4_v_query_dtype_is_e4m3(monkeypatch) -> None:
    monkeypatch.setattr(current_platform, "is_device_capability", lambda n: n == 100)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda n: n == 100
    )
    builder = FlashInferMetadataBuilder.__new__(FlashInferMetadataBuilder)
    builder.use_dcp = False
    builder.vllm_config = SimpleNamespace(
        attention_config=SimpleNamespace(disable_flashinfer_q_quantization=False)
    )
    builder.model_config = SimpleNamespace(dtype=torch.bfloat16)
    builder.cache_dtype = "fp8_k_nvfp4_v"

    assert builder.get_q_data_type(is_prefill=True) == torch.float8_e4m3fn
    assert builder.get_q_data_type(is_prefill=False) == torch.float8_e4m3fn


def test_fp8_k_nvfp4_v_rejects_sm107() -> None:
    kwargs = dict(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8_k_nvfp4_v",
        block_size=64,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
    )
    reason = FlashInferBackend.supports_combination(
        **kwargs, device_capability=DeviceCapability(10, 7)
    )
    assert reason == "fp8_k_nvfp4_v requires SM100 or SM103"


@pytest.mark.parametrize(
    "head_size,advertised,has_sizer,error",
    [
        (128, True, True, None),
        (256, True, True, None),
        (64, True, True, "head_size=128 or 256"),
        (128, False, True, "TRTLLM-Gen registry"),
        (256, None, False, "TRTLLM-Gen registry"),
        (128, True, False, "counter-sizing helper"),
    ],
)
def test_mixed_selection_checks_installed_package(
    monkeypatch, head_size, advertised, has_sizer, error
):
    from flashinfer import artifacts, utils

    sm = DeviceCapability(10, 3)
    monkeypatch.setattr(
        utils,
        "get_trtllm_gen_mixed_decode_num_qo_heads",
        (lambda h, kv: h) if has_sizer else None,
        raising=False,
    )
    if advertised is None:
        monkeypatch.delattr(artifacts, "supports_trtllm_gen_mixed_kv", raising=False)
    else:

        def supports(capability, dim, page):
            assert (capability, dim, page) == (sm, head_size, 64)
            return advertised

        monkeypatch.setattr(
            artifacts, "supports_trtllm_gen_mixed_kv", supports, raising=False
        )
    reason = FlashInferBackend.supports_combination(
        head_size=head_size,
        dtype=torch.bfloat16,
        kv_cache_dtype="fp8_k_nvfp4_v",
        block_size=64,
        use_mla=False,
        has_sink=False,
        use_sparse=False,
        use_mm_prefix=False,
        device_capability=sm,
    )
    if error is None:
        assert reason is None
    else:
        assert reason is not None and error in reason


def test_fp8_k_nvfp4_v_routes_spec_decode_to_context() -> None:
    builder = FlashInferMetadataBuilder.__new__(FlashInferMetadataBuilder)
    builder.vllm_config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )
    builder.flashinfer_trtllm_api_decode_kernel = FlashInferDecodeKernel.TRTLLM_GEN
    builder.is_kvcache_fp8_k_nvfp4_v = True
    builder.use_fa2_native_decode = False

    builder._init_reorder_batch_threshold(
        1,
        supports_spec_as_decode=builder._supports_spec_as_decode(),
    )

    assert builder.reorder_batch_threshold == 1

    builder.is_kvcache_fp8_k_nvfp4_v = False
    builder._init_reorder_batch_threshold(
        1,
        supports_spec_as_decode=builder._supports_spec_as_decode(),
    )

    assert builder.reorder_batch_threshold == 4


@requires_blackwell
@torch.inference_mode()
def test_fp8_k_nvfp4_v_store_rejects_fp16() -> None:
    page_size, num_heads, head_size = 64, 1, 128
    total_dim = head_size + head_size // 2 + head_size // 16
    packed_cache = torch.empty(
        1,
        page_size,
        num_heads,
        total_dim,
        dtype=torch.uint8,
        device="cuda",
    )
    key = torch.randn(1, num_heads, head_size, dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slot_mapping = torch.zeros(1, dtype=torch.int64, device="cuda")
    scale = torch.ones(1, dtype=torch.float32, device="cuda")

    with pytest.raises(RuntimeError):
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            key,
            value,
            packed_cache,
            packed_cache,
            slot_mapping,
            "fp8_k_nvfp4_v",
            scale,
            scale,
        )


@requires_blackwell
@torch.inference_mode()
@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_mixed_store_strided_slots_with_padded_pages(head_size):
    d, h, p = head_size, 2, 64
    width = d + d // 2 + d // 16
    data = torch.full((2, p * h * width + 32), 37, device="cuda", dtype=torch.uint8)
    ref = data.clone()
    # The backing array contains valid *other* slots between the live slots.
    slots = torch.tensor([9, 65, 2, -1, 11, 0], device="cuda")[1::2]
    k = torch.randn(5, h, d, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    scale = torch.ones(1, device="cuda")
    for raw, mapping in ((data, slots), (ref, slots.contiguous())):
        view = raw[:, :-32].view(2, p, h, width)
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k, v, view, view, mapping, "fp8_k_nvfp4_v", scale, scale
        )
    assert torch.equal(data, ref)
    assert (data[:, -32:] == 37).all()


@requires_blackwell
@torch.inference_mode()
def test_mixed_store_checks_page_and_slot_bounds():
    k = torch.ones(1, 2, 128, dtype=torch.bfloat16, device="cuda")
    cache = torch.full((2, 64, 2, 200), 37, dtype=torch.uint8, device="cuda")
    slots = torch.zeros(2, dtype=torch.long, device="cuda")
    scale = torch.ones(1, device="cuda")
    store = torch.ops._C_cache_ops.reshape_and_cache_flash

    def write(c, s):
        store(k, k, c, c, s, "fp8_k_nvfp4_v", scale, scale)

    write(cache, slots[:0])
    with pytest.raises(RuntimeError, match="one slot per K/V row"):
        write(cache, slots)
    with pytest.raises(RuntimeError, match="must not overlap"):
        write(cache.as_strided(cache.shape, (8, *cache.stride()[1:])), slots[:1])
    raw = torch.empty(cache.numel() + 1, dtype=torch.uint8, device="cuda")
    with pytest.raises(RuntimeError, match="align packed V stores"):
        write(raw[1:].view_as(cache), slots[:1])
    unaligned_v = torch.empty(k.numel() + 1, device="cuda", dtype=k.dtype)[1:].view_as(
        k
    )
    with pytest.raises(RuntimeError, match="align BF16 pairs"):
        store(k, unaligned_v, cache, cache, slots[:1], "fp8_k_nvfp4_v", scale, scale)
    assert (cache == 37).all()


@requires_blackwell
@torch.inference_mode()
@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("num_heads", [1, 4])
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_mixed_store_matches_homogeneous(
    kv_cache_factory_flashinfer, head_size: int, num_heads: int, layout: str
) -> None:
    d, h = head_size, num_heads
    k = torch.randn(5, h, d, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    slots = torch.tensor([68, 0, -1, 63, 3], device="cuda")
    ks, vs = (torch.tensor([s], device="cuda") for s in (0.5, 2.0))
    dims = (2, h, 64) if layout == "HND" else (2, 64, h)
    mixed = torch.full(
        (*dims, d + d // 2 + d // 16), 37, dtype=torch.uint8, device="cuda"
    )
    if layout == "HND":
        mixed = mixed.transpose(1, 2)
    store = torch.ops._C_cache_ops.reshape_and_cache_flash
    store(k, v, mixed, mixed, slots, "fp8_k_nvfp4_v", ks, vs)
    key, value, sf = fp8_k_nvfp4_v_cache_split_views(mixed, d)
    for fmt in ("fp8", "nvfp4"):
        (ref_k,), (ref_v,) = kv_cache_factory_flashinfer(
            2, 64, 1, h, d, fmt, k.dtype, cache_layout=layout
        )
        for ref in (ref_k, ref_v):
            ref.view(torch.uint8).fill_(37)
        store(k, v, ref_k, ref_v, slots, fmt, ks, vs)
        if fmt == "fp8":
            assert torch.equal(key.view(torch.uint8), ref_k.view(torch.uint8))
        else:
            ref_data, ref_sf = nvfp4_split_data_scale(ref_v)
            assert torch.equal(value, ref_data)
            assert torch.equal(sf.view(torch.uint8), ref_sf.view(torch.uint8))


@requires_blackwell
@torch.inference_mode()
@pytest.mark.parametrize("head_size", [64, 128, 256])
def test_mixed_store_single_local_kv_head(head_size: int) -> None:
    # Fused projection rows remain strided across tokens. Only the singleton
    # head stride is arbitrary; it may differ between K and V.
    d = head_size
    qkv = torch.randn(5, 6 * d, dtype=torch.bfloat16, device="cuda")
    key = qkv.as_strided((5, 1, d), (6 * d, 1, 1), 4 * d)
    value = qkv.as_strided((5, 1, d), (6 * d, 0, 1), 5 * d)
    slots = torch.tensor([67, 0, -1, 63, 8], device="cuda")
    scale = torch.ones(1, device="cuda")
    cache = torch.full(
        (2, 64, 1, d + d // 2 + d // 16), 37, device="cuda", dtype=torch.uint8
    )
    expected = cache.clone()

    def store(k, v, out):
        torch.ops._C_cache_ops.reshape_and_cache_flash(
            k, v, out, out, slots, "fp8_k_nvfp4_v", scale, scale
        )

    store(key.contiguous(), value.contiguous(), expected)
    store(key, value, cache)
    assert torch.equal(cache, expected)
    with pytest.raises(RuntimeError, match="contiguous K/V inner dimensions"):
        store(key[..., ::2], value[..., ::2], cache)
    multi = qkv.as_strided((5, 2, d), (6 * d, 2 * d, 1))
    with pytest.raises(RuntimeError, match="contiguous K/V inner dimensions"):
        store(multi, multi, cache.expand(-1, -1, 2, -1))


@requires_blackwell
@torch.inference_mode()
@pytest.mark.parametrize("head_size", [128, 256])
def test_fp8_k_nvfp4_v_store_and_native_decode(head_size: int) -> None:
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache

    torch.manual_seed(0)
    num_pages, page_size = 4, 64
    num_kv_heads, group_size = 4, 4
    num_qo_heads = num_kv_heads * group_size
    total_dim = head_size + head_size // 2 + head_size // 16

    packed_cache = torch.empty(
        num_pages,
        num_kv_heads,
        page_size,
        total_dim,
        dtype=torch.uint8,
        device="cuda",
    )
    key = torch.randn(
        num_pages * page_size,
        num_kv_heads,
        head_size,
        dtype=torch.bfloat16,
        device="cuda",
    )
    value = torch.randn_like(key)
    slot_mapping = torch.arange(key.shape[0], dtype=torch.int64, device="cuda")
    k_scale = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    v_scale = torch.tensor(0.75, dtype=torch.float32, device="cuda")

    packed_cache_nhd = packed_cache.permute(0, 2, 1, 3)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        key,
        value,
        packed_cache_nhd,
        packed_cache_nhd,
        slot_mapping,
        "fp8_k_nvfp4_v",
        k_scale,
        v_scale,
    )
    k_cache, v_cache, v_block_scales = fp8_k_nvfp4_v_cache_split_views(
        packed_cache, head_size
    )

    key_qdq = k_cache.bfloat16() * k_scale
    value_qdq = dequant_nvfp4_kv_cache(
        v_cache, v_block_scales, float(v_scale.item()), head_size, page_size
    )
    torch.testing.assert_close(
        key_qdq.permute(0, 2, 1, 3).reshape_as(key),
        key,
        atol=0.05,
        rtol=0.05,
    )

    batch_size, pages_per_seq = 2, 2
    query = torch.randn(
        batch_size,
        num_qo_heads,
        head_size,
        dtype=torch.bfloat16,
        device="cuda",
    )
    query_fp8, q_scale = _to_fp8(query)
    block_tables = torch.arange(
        batch_size * pages_per_seq, dtype=torch.int32, device="cuda"
    ).reshape(batch_size, pages_per_seq)
    seq_lens = torch.tensor([96, 128], dtype=torch.int32, device="cuda")
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")

    output = trtllm_batch_decode_with_kv_cache(
        query_fp8,
        (k_cache, v_cache),
        workspace,
        block_tables,
        seq_lens,
        int(seq_lens.max().item()),
        bmm1_scale=q_scale * float(k_scale.item()) / math.sqrt(head_size),
        bmm2_scale=float(v_scale.item()),
        out_dtype=torch.bfloat16,
        backend="trtllm-gen",
        kv_layout="HND",
        kv_cache_sf=(None, v_block_scales),
    )

    output_ref = []
    query_qdq = query_fp8.float() * q_scale
    for batch_idx, seq_len in enumerate(seq_lens.tolist()):
        page_ids = block_tables[batch_idx]
        key_seq = (
            key_qdq[page_ids]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_size)[:, :seq_len]
            .repeat_interleave(group_size, dim=0)
            .float()
        )
        value_seq = (
            value_qdq[page_ids]
            .permute(1, 0, 2, 3)
            .reshape(num_kv_heads, -1, head_size)[:, :seq_len]
            .repeat_interleave(group_size, dim=0)
        )
        logits = torch.einsum("hd,hnd->hn", query_qdq[batch_idx], key_seq)
        probs = torch.softmax(logits / math.sqrt(head_size), dim=-1)
        output_ref.append(torch.einsum("hn,hnd->hd", probs, value_seq))

    cosine = torch.nn.functional.cosine_similarity(
        output.float().reshape(-1), torch.stack(output_ref).reshape(-1), dim=0
    )
    assert cosine.item() > 0.99
