# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

if torch.version.cuda is None:
    pytest.skip("requires a CUDA build of PyTorch", allow_module_level=True)

from vllm.v1.attention.backends import flashinfer
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode
from vllm.v1.worker.utils import select_common_block_size


@pytest.mark.parametrize("causal", [False, torch.tensor([True, False])])
def test_mixed_cache_rejects_non_causal_batch_before_planning(causal):
    builder = object.__new__(flashinfer.FlashInferMetadataBuilder)
    builder.is_kvcache_fp8_k_nvfp4_v = True
    common = SimpleNamespace(num_reqs=2, num_actual_tokens=4, causal=causal)
    with pytest.raises(NotImplementedError, match="fp8_k_nvfp4_v requires causal"):
        builder.build(0, common)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="builds CUDA segment metadata"
)
def test_mixed_cache_rejects_bidirectional_document_segments():
    builder = object.__new__(flashinfer.FlashInferMetadataBuilder)
    builder.is_kvcache_fp8_k_nvfp4_v = True
    builder.use_doc_segments = True
    common = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=4,
        causal=True,
        mm_req_doc_ranges={0: [(1, 2)]},
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
        seq_lens=torch.tensor([4], device="cuda", dtype=torch.int32),
        block_table_tensor=torch.zeros((1, 1), device="cuda", dtype=torch.int32),
        slot_mapping=torch.arange(4, device="cuda"),
    )
    with pytest.raises(NotImplementedError, match="bidirectional document segments"):
        builder.build(0, common)


def test_mixed_cache_rejects_alibi_at_construction():
    with pytest.raises(NotImplementedError, match="does not support ALiBi"):
        flashinfer.FlashInferImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=2,
            alibi_slopes=[0.125] * 8,
            sliding_window=None,
            kv_cache_dtype="fp8_k_nvfp4_v",
        )


@pytest.mark.parametrize("content_bytes", [None, 164])
def test_asymmetric_head_dimensions_rejected_before_allocation(content_bytes):
    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=128,
        head_size_v=64,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.FP8_K_NVFP4_V,
        state_content_bytes=content_bytes,
    )
    with pytest.raises(ValueError, match="matching K and V head dimensions"):
        flashinfer.FlashInferBackend.customize_spec(spec)


@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize("local_kv_heads", [1, 2, 4, 8])
def test_cache_page_sizes(head_size, local_kv_heads):
    def page(mode):
        spec = AttentionSpec(
            block_size=64,
            num_kv_heads=local_kv_heads,
            head_size=head_size,
            dtype=torch.uint8,
            kv_quant_mode=mode,
        )
        return flashinfer.FlashInferBackend.customize_spec(spec).page_size_bytes

    elements = 64 * local_kv_heads * head_size
    assert page(KVQuantMode.FP8_PER_TENSOR) == 2 * elements
    assert page(KVQuantMode.FP8_K_NVFP4_V) == 25 * elements // 16
    assert page(KVQuantMode.NVFP4) == 18 * elements // 16


@pytest.mark.parametrize(
    ("global_dtype", "mode", "sm100", "pages"),
    [
        ("auto", KVQuantMode.FP8_K_NVFP4_V, True, [64]),
        ("auto", KVQuantMode.NVFP4, True, [16, 32, 64]),
        ("auto", KVQuantMode.NVFP4, False, [16, 32, 64]),
        ("fp8_k_nvfp4_v", KVQuantMode.NONE, True, [16, 32, 64]),
    ],
)
def test_kernel_pages_follow_layer_spec(monkeypatch, global_dtype, mode, sm100, pages):
    config = SimpleNamespace(
        model_config=None, cache_config=SimpleNamespace(cache_dtype=global_dtype)
    )
    monkeypatch.setattr(flashinfer, "get_current_vllm_config_or_none", lambda: config)
    monkeypatch.setattr(
        flashinfer.current_platform, "is_device_capability_family", lambda _: sm100
    )
    spec = AttentionSpec(
        block_size=2688,
        num_kv_heads=2,
        head_size=256,
        dtype=torch.uint8,
        kv_quant_mode=mode,
    )
    backend = flashinfer.FlashInferBackend
    assert backend.get_supported_kernel_block_sizes(spec) == pages
    assert select_common_block_size(2688, [backend], [spec]) == 64


@pytest.mark.parametrize("mode", [KVQuantMode.FP8_PER_TENSOR, KVQuantMode.NVFP4])
def test_homogeneous_blackwell_keeps_large_pages(monkeypatch, mode):
    monkeypatch.setattr(
        flashinfer.current_platform, "is_device_capability_family", lambda n: n == 100
    )
    monkeypatch.setattr(flashinfer, "can_use_trtllm_attention", lambda *args: True)
    monkeypatch.setattr(flashinfer, "_native_mm_prefix", lambda config: False)
    spec = AttentionSpec(
        block_size=512,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=mode,
    )
    assert flashinfer._kernel_block_sizes(None, 8, 2, 128, spec) == [
        16,
        32,
        64,
        128,
        256,
        512,
        1024,
    ]
