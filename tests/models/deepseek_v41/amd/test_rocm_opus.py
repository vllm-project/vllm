# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 OPUS sparse MLA glue on gfx1250: the V4.1 record views, the
slot-to-row remap for a shared-block cache, and the CSR arguments, against a
dequantized torch reference. The kernel's own numerics are aiter's tests."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    dequant_mxfp8_to_bf16,
    mxfp8_e4m3_quantize,
)
from vllm.models.deepseek_v41.amd.rocm_opus import (
    opus_sparse_mla,
    opus_sparse_mla_enabled,
)

pytestmark = pytest.mark.skipif(
    not opus_sparse_mla_enabled(),
    reason="needs gfx1250, VLLM_ROCM_USE_AITER=1 and aiter mla_sparse_prefill_v41",
)

D = 512
H = 16
BLOCK_SIZE = 64


def _record_cache(kv, num_blocks, rows_per_block):
    """A [num_blocks, BLOCK_SIZE, 528] record cache of bf16 `kv` whose blocks
    are rows_per_block records apart, and the dequantized rows."""
    values, scales = mxfp8_e4m3_quantize(kv)
    base = torch.zeros(
        num_blocks, rows_per_block, 528, dtype=torch.uint8, device=kv.device
    )
    cache = base[:, :BLOCK_SIZE]
    cache[..., :D] = values.view(torch.uint8).view(num_blocks, BLOCK_SIZE, D)
    cache[..., D:] = scales.view(torch.uint8).view(num_blocks, BLOCK_SIZE, -1)
    return cache, dequant_mxfp8_to_bf16(values, scales).float()


def _csr(lists, device):
    indptr = torch.tensor(
        [0] + [len(x) for x in lists], dtype=torch.int32, device=device
    ).cumsum(0, dtype=torch.int32)
    indices = torch.tensor(
        [i for x in lists for i in x], dtype=torch.int32, device=device
    )
    return indices, indptr


def _reference(q, kv_rows, slot_lists, sink, scale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for t, slots in enumerate(slot_lists):
        k = kv_rows[slots]
        s = (q[t] @ k.T) * scale
        m = torch.maximum(s.amax(-1), sink)
        p = torch.exp(s - m[:, None])
        out[t] = (p @ k) / (p.sum(-1) + torch.exp(sink - m))[:, None]
    return out


@pytest.mark.parametrize("rows_per_block", [BLOCK_SIZE, 3 * BLOCK_SIZE])
@pytest.mark.parametrize("compressed", [False, True])
def test_opus_sparse_mla_matches_reference(rows_per_block, compressed):
    torch.manual_seed(0)
    device = torch.device("cuda")
    num_blocks, num_tokens = 6, 5
    swa_cache, swa_rows = _record_cache(
        torch.randn(num_blocks * BLOCK_SIZE, D, device=device, dtype=torch.bfloat16),
        num_blocks,
        rows_per_block,
    )
    num_slots = num_blocks * BLOCK_SIZE
    swa_lists = [
        torch.randperm(num_slots)[: 17 + 9 * t].tolist() for t in range(num_tokens)
    ]
    swa_indices, swa_indptr = _csr(swa_lists, device)
    comp_cache = comp_indices = comp_indptr = None
    comp_lists = [[] for _ in range(num_tokens)]
    comp_rows = swa_rows
    if compressed:
        comp_cache, comp_rows = _record_cache(
            torch.randn(num_slots, D, device=device, dtype=torch.bfloat16),
            num_blocks,
            rows_per_block,
        )
        comp_lists = [
            torch.randperm(num_slots)[: 5 + 11 * t].tolist() for t in range(num_tokens)
        ]
        comp_indices, comp_indptr = _csr(comp_lists, device)

    q = torch.randn(num_tokens, H, D, device=device, dtype=torch.bfloat16)
    sink = torch.randn(H, device=device, dtype=torch.float32)
    scale = D**-0.5
    out = torch.empty_like(q)
    opus_sparse_mla(
        q,
        out,
        swa_cache,
        swa_indices,
        swa_indptr,
        comp_cache,
        comp_indices,
        comp_indptr,
        attn_sink=sink,
        scale=scale,
    )

    q_values, q_scales = mxfp8_e4m3_quantize(q.reshape(-1, D))
    q_ref = dequant_mxfp8_to_bf16(q_values, q_scales).float().view_as(q)
    kv_rows = torch.cat([swa_rows, comp_rows])
    slot_lists = [
        s + [num_slots + c for c in cs] for s, cs in zip(swa_lists, comp_lists)
    ]
    ref = _reference(q_ref, kv_rows, slot_lists, sink, scale)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
