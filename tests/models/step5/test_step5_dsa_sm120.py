# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for Step5 DSA SM120 capability gating and Triton MQA logits fallback."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.models.step5.nvidia.flashinfer_sparse import Step5FlashInferSparse
from vllm.models.step5.nvidia.sparse_attention import Step5DSAAttentionBackend
from vllm.platforms.interface import DeviceCapability


@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        (DeviceCapability(8, 0), False),
        (DeviceCapability(8, 9), False),
        (DeviceCapability(9, 0), True),
        (DeviceCapability(10, 0), True),
        (DeviceCapability(10, 3), True),
        (DeviceCapability(12, 0), True),
        (DeviceCapability(12, 1), True),
    ],
)
def test_dsa_supports_compute_capability(capability, expected):
    with patch(
        "vllm.models.step5.nvidia.sparse_attention.get_current_vllm_config_or_none",
        return_value=None,
    ):
        assert (
            Step5DSAAttentionBackend.supports_compute_capability(capability) is expected
        )


def test_prims_ts_still_rejects_sm120():
    cfg = SimpleNamespace(
        kernel_config=SimpleNamespace(step5_attention_backend="prims_ts")
    )
    with patch(
        "vllm.models.step5.nvidia.sparse_attention.get_current_vllm_config_or_none",
        return_value=cfg,
    ):
        assert not Step5DSAAttentionBackend.supports_compute_capability(
            DeviceCapability(12, 0)
        )
        assert not Step5DSAAttentionBackend.supports_compute_capability(
            DeviceCapability(12, 1)
        )
        assert Step5DSAAttentionBackend.supports_compute_capability(
            DeviceCapability(10, 0)
        )


@pytest.mark.parametrize(
    ("capability", "expect_triton"),
    [
        ((9, 0), True),
        ((12, 0), True),
        ((12, 1), True),
        ((10, 0), False),
        ((10, 3), False),
    ],
)
def test_flashinfer_sparse_logits_dispatch(capability, expect_triton):
    from vllm.models.step5.common.ops.sparse_indexer_scores import (
        paged_mqa_logits_sm90,
    )

    fake_fp8_logits = MagicMock(name="fp8_paged_mqa_logits")
    fake_wrapper_cls = MagicMock(name="BatchPrefillWithRaggedKVCacheWrapper")
    fake_props = SimpleNamespace(multi_processor_count=170)

    with (
        patch.dict(
            "sys.modules",
            {
                "flashinfer": SimpleNamespace(
                    BatchPrefillWithRaggedKVCacheWrapper=fake_wrapper_cls
                ),
                "flashinfer.attn_scores": SimpleNamespace(
                    fp8_paged_mqa_logits=fake_fp8_logits
                ),
            },
        ),
        patch(
            "vllm.models.step5.nvidia.flashinfer_sparse.get_current_vllm_config_or_none",
            return_value=None,
        ),
        patch("torch.cuda.get_device_capability", return_value=capability),
        patch("torch.cuda.get_device_properties", return_value=fake_props),
        patch("torch.empty", return_value=MagicMock()),
        patch("torch.cuda.Event", return_value=MagicMock()),
    ):
        adapter = Step5FlashInferSparse(torch.device("cuda:0"))

    if expect_triton:
        assert adapter._logits is paged_mqa_logits_sm90
    else:
        assert adapter._logits is fake_fp8_logits


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [4, 8, 16])
@pytest.mark.parametrize("next_n", [1, 2])
def test_paged_mqa_logits_sm90_numerical_accuracy(heads, next_n):
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8 float8_e4m3fn requires SM89+")

    from vllm.models.step5.common.ops.sparse_indexer_scores import (
        paged_mqa_logits_sm90,
    )

    device = torch.device("cuda")
    torch.manual_seed(0)
    batch = 3
    max_seq_len = 75
    page_size = 32
    num_pages = 12

    q_fp8 = (torch.randn(batch, next_n, heads, 256, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    q_ref = q_fp8.float()

    keys_fp8 = (torch.randn(num_pages, page_size, 256, device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand(num_pages, page_size, device=device, dtype=torch.float32) + 0.1
    kv_bytes = torch.empty(
        (num_pages, page_size * 260), dtype=torch.uint8, device=device
    )
    kv_bytes[:, : page_size * 256] = keys_fp8.view(torch.uint8).reshape(
        num_pages, page_size * 256
    )
    kv_bytes[:, page_size * 256 :] = scales.view(torch.uint8).reshape(
        num_pages, page_size * 4
    )
    kv_fused = kv_bytes.view(num_pages, page_size, 1, 260).contiguous()

    weights = torch.randn(batch * next_n, heads, device=device, dtype=torch.float32)
    seq_lens = torch.tensor([17, 64, 75], dtype=torch.int32, device=device)
    block_tables = torch.arange(num_pages, dtype=torch.int32, device=device).reshape(
        batch, -1
    )

    out = paged_mqa_logits_sm90(
        q=q_fp8,
        kv_fused=kv_fused,
        weights=weights,
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len=max_seq_len,
    )

    ref = torch.full(
        (batch * next_n, max_seq_len), float("-inf"), dtype=torch.float32, device=device
    )
    for b in range(batch):
        length = int(seq_lens[b].item())
        for r in range(length):
            phys = int(block_tables[b, r // page_size].item())
            k_vec = keys_fp8[phys, r % page_size].float()
            sc = scales[phys, r % page_size]
            for n in range(next_n):
                row = b * next_n + n
                dots = torch.relu((q_ref[b, n] * k_vec[None, :]).sum(dim=-1))
                ref[row, r] = (dots * weights[row]).sum() * sc

    valid = ref != float("-inf")
    assert torch.equal(out == float("-inf"), ~valid)
    torch.testing.assert_close(out[valid], ref[valid], rtol=1e-4, atol=1e-4)


@pytest.fixture(scope="module")
def real_step5_sparse_adapter():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    capability = torch.cuda.get_device_capability()
    if capability != (9, 0) and capability[0] not in (10, 12):
        pytest.skip("Step5FlashInferSparse requires SM90, SM10x, or SM12x")
    pytest.importorskip("flashinfer")
    return Step5FlashInferSparse(torch.device("cuda"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("heads", [4, 16])
@pytest.mark.parametrize("paired", [False, True])
def test_real_step5_logits_empty_and_permuted_pages(
    real_step5_sparse_adapter, heads, paired
):
    generator = torch.Generator().manual_seed(37)
    batch, page_size, num_pages, maximum = 3, 32, 12, 75
    next_n = 2 if paired else 1
    query = (torch.randn(batch, next_n, heads, 256, generator=generator) * 0.5).to(
        torch.float8_e4m3fn
    )
    keys = (torch.randn(num_pages, page_size, 256, generator=generator) * 0.5).to(
        torch.float8_e4m3fn
    )
    scales = torch.rand(num_pages, page_size, generator=generator) + 0.1
    weights = torch.randn(batch * next_n, heads, generator=generator)
    table = torch.randperm(num_pages, generator=generator).int().reshape(batch, -1)
    lengths = torch.tensor([0, 32, 75], dtype=torch.int32)
    packed = torch.empty(num_pages, page_size * 260, dtype=torch.uint8)
    packed[:, : page_size * 256] = keys.view(torch.uint8).flatten(1)
    packed[:, page_size * 256 :] = scales.view(torch.uint8).flatten(1)
    packed = packed.view(num_pages, page_size, 1, 260)

    expected = torch.full((batch * next_n, maximum), float("-inf"))
    for b in range(batch):
        for token in range(int(lengths[b])):
            physical = int(table[b, token // page_size])
            key = keys[physical, token % page_size].float()
            for n in range(next_n):
                row = b * next_n + n
                dots = (query[b, n].float() * key).sum(-1).relu()
                expected[row, token] = (dots * weights[row]).sum() * scales[
                    physical, token % page_size
                ]

    gpu_table, gpu_lengths = table.cuda(), lengths.cuda()
    actual = real_step5_sparse_adapter.logits(
        query=query.flatten(0, 1).unsqueeze(1).cuda(),
        weights=weights.unsqueeze(1).cuda(),
        packed=packed.cuda(),
        pages=num_pages // batch,
        requests=torch.arange(batch, device="cuda").repeat_interleave(next_n),
        lengths=gpu_lengths.repeat_interleave(next_n),
        regions=maximum,
        block_table=gpu_table,
        pairs=(gpu_lengths, gpu_table, None) if paired else None,
        paired_heads=heads if paired else 0,
    ).cpu()

    valid = expected != float("-inf")
    assert torch.equal(actual == float("-inf"), ~valid)
    torch.testing.assert_close(actual[valid], expected[valid], rtol=1e-4, atol=1e-4)
