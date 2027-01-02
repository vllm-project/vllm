# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 software E4M3 and paged sparse attention on Ampere."""

from typing import Any

import pytest
import torch

from vllm.models.step5.common.ops.sm80_e4m3 import pack_e4m3, unpack_e4m3
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

HAS_CUDA = current_platform.is_cuda() and torch.cuda.is_available()
pytestmark = pytest.mark.skipif(
    not HAS_CUDA or not current_platform.has_device_capability(80),
    reason="Step5 software E4M3 kernels require CUDA SM80 or newer",
)


@triton.jit
def _roundtrip(X, Packed, Decoded):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    raw = pack_e4m3(tl.load(X + i))
    tl.store(Packed + i, raw)
    tl.store(Decoded + i, unpack_e4m3(raw))


def test_e4m3_roundtrip_all_finite_bf16():
    x = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16).nan_to_num()
    expected = x.float().clamp(-448, 448).to(torch.float8_e4m3fn)
    x = x.to("cuda")
    packed = torch.empty_like(x, dtype=torch.uint8)
    decoded = torch.empty_like(x)
    _roundtrip[(256,)](x, packed, decoded)
    assert torch.equal(packed.cpu(), expected.view(torch.uint8))
    torch.testing.assert_close(decoded.cpu().float(), expected.float(), atol=0, rtol=0)


def test_paged_summary_scores_across_tile_boundary():
    from vllm.models.step5.common.ops.sparse_indexer_scores import decode_summary_scores

    torch.manual_seed(0)
    # Integer operands keep the weighted ReLU reduction exact in FP32.
    q = torch.randint(-3, 4, (2, 1, 8, 256)).float().to(torch.float8_e4m3fn)
    w = torch.randint(-2, 3, (2, 1, 8)).float()
    keys = torch.randint(-3, 4, (17, 2, 256)).float().to(torch.float8_e4m3fn)
    table = torch.randperm(17, dtype=torch.int32)[None]
    scores, meta = decode_summary_scores(
        q.view(torch.uint8).to("cuda"),
        w.to("cuda"),
        keys.view(torch.uint8).to("cuda"),
        table.to("cuda"),
        torch.tensor([0, 1], device="cuda"),
        torch.tensor([265], dtype=torch.int32, device="cuda"),
        34,
        num_sms=1,
        query_len=2,
    )
    assert meta.topk_lengths.tolist() == [32, 33]
    logical = keys.float()[table[0]].flatten(0, 1)
    for row, length in enumerate((32, 33)):
        expected = (logical[:length] @ q[row, 0].float().T).relu() @ w[row, 0]
        assert torch.equal(scores[row, :length].cpu(), expected)


def test_tied_history_keeps_current_region():
    from vllm.models.step5.common.ops.sparse_indexer import select_regions

    # Positions 4095, 4096 and 4104 straddle the 512-region cutoff.
    current = torch.tensor([511, 512, 513], device="cuda")
    scores = torch.zeros(3, 514, device="cuda")
    selected = select_regions(scores, current, 512, "per_row", sort=False)
    for row, region in zip(selected.tolist(), current.tolist()):
        assert [i for i in row if i >= 0] == [*range(min(region, 512)), region]


@pytest.mark.skipif(
    not HAS_CUDA or not current_platform.is_device_capability(80),
    reason="Requires SM80 dispatch",
)
def test_sparse_prefill_excludes_future_and_unselected_regions(default_vllm_config):
    from vllm.forward_context import set_forward_context
    from vllm.models.step5.common.config import Step5SparseConfig
    from vllm.models.step5.common.csa_tail_ring import (
        Step5CSATailRing,
        Step5CSATailRingMetadata,
    )
    from vllm.models.step5.common.sparse_summary_cache import Step5SparseSummaryCache
    from vllm.models.step5.nvidia.sparse_attention import Step5DSAAttentionImpl
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

    config = Step5SparseConfig(topk=2)
    with set_default_torch_dtype(torch.bfloat16):
        impl = Step5DSAAttentionImpl(
            8, 192, 192**-0.5, 1, None, None, "auto", sparse_config=config
        )
    mean = torch.zeros(4, 2, 256, device="cuda", dtype=torch.uint8)
    impl.summary_cache = Step5SparseSummaryCache(mean)
    ring = Step5CSATailRing(
        prefix="ring",
        main_layer_name="attn",
        num_speculative_tokens=0,
        static_forward_context={},
    )
    ring.bind_kv_cache(torch.empty(2, 12, 512, device="cuda", dtype=torch.bfloat16))
    impl.csa_ring = ring
    pos = torch.arange(64, device="cuda")
    base = (pos // 32) * 12
    context = {"ring": Step5CSATailRingMetadata(base, torch.full_like(base, -1))}
    starts = torch.tensor([0, 32, 64], dtype=torch.int32)
    meta: Any = FlashAttentionMetadata(
        num_actual_tokens=64,
        max_query_len=32,
        query_start_loc=starts.to("cuda"),
        max_seq_len=32,
        seq_lens=starts.diff().to("cuda"),
        block_table=torch.tensor([[1, 0], [3, 2]], dtype=torch.int32, device="cuda"),
        slot_mapping=pos ^ 16,
    )
    meta.num_actual_reqs = 2
    meta.query_start_loc_cpu = starts
    meta.step5_runtime = None
    query = torch.zeros(64, 8, 192, dtype=torch.bfloat16, device="cuda")
    cache = query.new_zeros((4, 1, 16, 384))
    # Opposite values expose cross-request page reads.
    ids = torch.cat([pos[:32], -pos[:32]])
    cache[:, 0, :, 192:] = ids[pos ^ 16].view(4, 16, 1)
    offsets = torch.tensor([4, 1, 3, 2], device="cuda")
    key = (offsets[pos % 32 // 8] + pos % 8).to(query.dtype)
    key = key[:, None, None].expand(64, 1, 256).contiguous()
    proxy = torch.ones(64, 1, 8, 256).to(torch.float8_e4m3fn)
    with set_forward_context(context, default_vllm_config):
        output = impl.forward(
            None,
            query,
            None,
            None,
            cache,
            meta,
            torch.empty_like(query),
            dsa_proxy_query=proxy.to("cuda"),
            dsa_proxy_key=key,
            dsa_proxy_weights=torch.ones(64, 1, 8, device="cuda"),
            dsa_proxy_z=torch.zeros_like(key),
        )
    expected = key.cpu().float().view(8, 8, 256).mean(1).to(torch.float8_e4m3fn)
    assert torch.equal(
        mean.cpu()[[1, 0, 3, 2]].view(8, 256), expected.view(torch.uint8)
    )
    # Uniform attention over token IDs. Region 1 drops out when region 3 starts.
    mask = torch.ones(32, 32).tril()
    mask[24:, 8:16] = 0
    values = (mask @ torch.arange(32).float()) / mask.sum(1)
    values = torch.cat([values, -values])
    assert torch.equal(output.cpu(), values.bfloat16()[:, None, None].expand_as(query))
