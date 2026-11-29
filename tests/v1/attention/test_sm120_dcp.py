# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real SM120 sparse MLA DCP partials against a dense reference."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.v1.attention.backend import AttentionLayer
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseMetadata,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM120",
)
@pytest.mark.parametrize("interleave", [1, 64])
def test_sm120_dcp_partials_merge_to_global_attention(interleave):
    device = "cuda"
    generator = torch.Generator(device=device).manual_seed(42)
    latent = torch.randint(-4, 5, (256, 512), generator=generator, device=device).to(
        torch.bfloat16
    )
    rope = torch.randint(-4, 5, (256, 64), generator=generator, device=device).to(
        torch.bfloat16
    )
    # Exact FP8 query values isolate DCP mapping/LSE from SM120's Q quantization.
    q = (
        torch.randint(-2, 3, (3, 8, 576), generator=generator, device=device).to(
            torch.bfloat16
        )
        * 0.25
    )
    positions = torch.arange(256, device=device)
    owners = positions // interleave % 2
    selected = torch.full((3, 2048), -1, dtype=torch.int32, device=device)
    selected[0, :130] = positions[:130].int()
    selected[1, :128] = positions[owners == 0].int()
    selected[2, :128] = positions[owners == 1].int()
    metadata = SimpleNamespace(
        topk_start=0,
        num_decode_tokens=3,
        block_size=64,
        kv_gathered=False,
        req_id_per_token=torch.zeros(3, dtype=torch.int32, device=device),
        block_table=torch.tensor([[0, 1]], dtype=torch.int32, device=device),
        cp_kv_cache_interleave_size=interleave,
    )
    outputs, lses = [], []
    for rank in range(2):
        local = owners == rank
        cache = torch.zeros((2, 64, 656), dtype=torch.uint8, device=device)
        ops.concat_and_cache_mla(
            latent[local],
            rope[local],
            cache,
            torch.arange(128, dtype=torch.int64, device=device),
            kv_cache_dtype="fp8_ds_mla",
            scale=torch.ones(1, device=device),
        )
        impl = object.__new__(FlashInferMLASparseSM120Impl)
        impl.topk_indices_buffer = selected
        impl.index_group = None
        impl.dcp_world_size = 2
        impl.dcp_rank = rank
        impl.kv_lora_rank = 512
        impl.qk_nope_head_dim = 128
        impl.qk_rope_head_dim = 64
        impl.scale = 576**-0.5
        impl.kv_scale_format = "pow2_fp32"
        impl.need_to_return_lse_for_decode = True
        impl._workspace_buffer = None
        out, lse = impl.forward_mqa(
            q,
            cache,
            cast(FlashInferMLASparseMetadata, metadata),
            cast(AttentionLayer, SimpleNamespace()),
        )
        assert lse is not None
        # All-sentinel local selections must be the cross-rank merge identity.
        empty_row = 2 if rank == 0 else 1
        assert torch.isneginf(lse[empty_row]).all()
        torch.testing.assert_close(out[empty_row], torch.zeros_like(out[empty_row]))
        outputs.append(out.float())
        lses.append(lse)

    log_weights = torch.stack(lses) * torch.log(torch.tensor(2.0, device=device))
    global_lse = torch.logsumexp(log_weights, dim=0)
    weights = torch.exp(log_weights - global_lse)
    merged = (torch.stack(outputs) * weights[..., None]).sum(dim=0)
    kv = torch.cat((latent, rope), dim=-1).float()
    for row in range(3):
        indices = selected[row][selected[row] >= 0].long()
        scores = q[row].float() @ kv[indices].T * 576**-0.5
        expected = scores.softmax(dim=-1) @ latent[indices].float()
        # Match sparse MLA's FP8 PV tolerance; LSE still checks merge weights tightly.
        torch.testing.assert_close(merged[row], expected, rtol=0.065, atol=0.05)
        torch.testing.assert_close(
            global_lse[row], scores.logsumexp(dim=-1), rtol=2e-3, atol=2e-3
        )
