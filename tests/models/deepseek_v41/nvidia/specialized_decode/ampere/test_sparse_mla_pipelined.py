# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for pipelined SparseMlaPartial and SharedSwaMla on Ampere SM80+."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() < (8, 0),
    reason="Requires NVIDIA SM80+",
)


@pytest.mark.parametrize("mode", ["causal_512", "noncausal_260", "boundary_pad_275"])
def test_shared_swa_mla_accuracy_and_cudagraph(mode: str):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla

    device = "cuda"
    torch.manual_seed(hash(mode) & 0xFFFF)
    heads, dim, block_size, num_blocks = 8, 512, 64, 128
    swa_cache = torch.randint(
        0,
        120,
        (num_blocks, block_size, sparse_mla.SWA_RECORD),
        dtype=torch.uint8,
        device=device,
    )
    swa_cache[:, :, dim:] = 120
    sink = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
    cos_sin = torch.randn(4096, 64, dtype=torch.float32, device=device) * 0.5

    if mode == "causal_512":
        t = 512
        swa_idx = (
            100
            + torch.arange(t, dtype=torch.int32, device=device)[:, None]
            + torch.arange(128, dtype=torch.int32, device=device)[None, :]
        ) % (num_blocks * block_size)
        swa_len = torch.full((t,), 128, dtype=torch.int32, device=device)
    elif mode == "noncausal_260":
        t = 260
        swa_idx = torch.full((t, 134), -1, dtype=torch.int32, device=device)
        swa_len = torch.full((t,), 134, dtype=torch.int32, device=device)
        for req in range(t // 4):
            slots = (
                200 + req * 50 + torch.arange(134, dtype=torch.int32, device=device)
            ) % (num_blocks * block_size)
            swa_idx[req * 4 : (req + 1) * 4] = slots
    else:
        t = 275
        swa_idx = (
            100
            + torch.arange(t, dtype=torch.int32, device=device)[:, None]
            + torch.arange(128, dtype=torch.int32, device=device)[None, :]
        ) % (num_blocks * block_size)
        swa_len = torch.full((t,), 128, dtype=torch.int32, device=device)
        swa_idx[130:, :] = (
            4000
            + torch.arange(t - 130, dtype=torch.int32, device=device)[:, None]
            + torch.arange(128, dtype=torch.int32, device=device)[None, :]
        ) % (num_blocks * block_size)
        swa_len[129] = 0
        swa_idx[129, :] = -1
        swa_len[130], swa_len[131] = 1, 2
        swa_idx[130, 1:] = -1
        swa_idx[131, 2:] = -1

    q = torch.randn((t, heads, dim), dtype=torch.bfloat16, device=device) * 0.2
    pos = torch.arange(100, 100 + t, dtype=torch.int64, device=device)
    ref = torch.empty_like(q)
    got = torch.empty_like(q)
    # splits=1 forces SparseMlaPartial; splits=None selects SharedSwaMla.
    sparse_mla.sparse_mla(
        q,
        swa_cache,
        swa_idx,
        swa_len,
        None,
        None,
        None,
        sink,
        0.1,
        pos,
        cos_sin,
        ref,
        splits=1,
    )
    sparse_mla.sparse_mla(
        q,
        swa_cache,
        swa_idx,
        swa_len,
        None,
        None,
        None,
        sink,
        0.1,
        pos,
        cos_sin,
        got,
    )
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        sparse_mla.sparse_mla(
            q,
            swa_cache,
            swa_idx,
            swa_len,
            None,
            None,
            None,
            sink,
            0.1,
            pos,
            cos_sin,
            got,
        )
    q.copy_(torch.randn_like(q) * 0.2)
    cg.replay()
    sparse_mla.sparse_mla(
        q,
        swa_cache,
        swa_idx,
        swa_len,
        None,
        None,
        None,
        sink,
        0.1,
        pos,
        cos_sin,
        ref,
        splits=1,
    )
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("tokens", [12, 512])
def test_pipelined_sparse_mla_swa_and_cmp(tokens: int):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla

    device = "cuda"
    torch.manual_seed(tokens)
    heads, dim, block_size, num_blocks = 8, 512, 64, 128
    swa_cache = torch.randint(
        0,
        120,
        (num_blocks, block_size, sparse_mla.SWA_RECORD),
        dtype=torch.uint8,
        device=device,
    )
    swa_cache[:, :, dim:] = 120
    cmp_cache = torch.randint(
        0,
        120,
        (num_blocks, block_size, sparse_mla.NVFP4_RECORD),
        dtype=torch.uint8,
        device=device,
    )
    cmp_cache[:, :, dim // 2 :] = 120

    swa_idx = torch.randint(
        0, num_blocks * block_size, (tokens, 128), dtype=torch.int32, device=device
    )
    swa_len = torch.full((tokens,), 128, dtype=torch.int32, device=device)
    cmp_idx = torch.randint(
        0, num_blocks * block_size, (tokens, 512), dtype=torch.int32, device=device
    )
    cmp_len = torch.full((tokens,), 512, dtype=torch.int32, device=device)
    sink = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
    cos_sin = torch.randn(4096, 64, dtype=torch.float32, device=device) * 0.5
    q = torch.randn((tokens, heads, dim), dtype=torch.bfloat16, device=device) * 0.2
    pos = torch.arange(100, 100 + tokens, dtype=torch.int64, device=device)

    out_split1 = torch.empty_like(q)
    out_auto = torch.empty_like(q)
    sparse_mla.sparse_mla(
        q,
        swa_cache,
        swa_idx,
        swa_len,
        cmp_cache,
        cmp_idx,
        cmp_len,
        sink,
        0.1,
        pos,
        cos_sin,
        out_split1,
        splits=1,
    )
    sparse_mla.sparse_mla(
        q,
        swa_cache,
        swa_idx,
        swa_len,
        cmp_cache,
        cmp_idx,
        cmp_len,
        sink,
        0.1,
        pos,
        cos_sin,
        out_auto,
    )
    assert torch.isfinite(out_auto).all()
    torch.testing.assert_close(out_auto, out_split1, rtol=2e-2, atol=2e-2)
