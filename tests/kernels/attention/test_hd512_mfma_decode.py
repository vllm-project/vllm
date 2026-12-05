# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.hd512_mfma_decode import (
    hd512_decode_attention,
    hd512_partial_scratch_shape,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


@pytest.mark.skipif(not _on_gfx942(), reason="MFMA kernel requires gfx942")
@torch.inference_mode()
def test_hd512_decode_attention_matches_unified_attention():
    set_random_seed(0)
    device = current_platform.device_type
    seq_lens_list = [0, 1, 15, 16, 17, 31, 65, 127, 513, 1025, 2049]
    num_seqs = len(seq_lens_list)
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
    num_blocks_per_seq = [(length + 15) // 16 for length in seq_lens_list]
    max_blocks = max(num_blocks_per_seq)
    num_blocks = sum(num_blocks_per_seq) + 3

    # Fragment physical page IDs and leave unused block-table entries invalid.
    physical_blocks = torch.randperm(num_blocks, device=device, dtype=torch.int32)
    block_table = torch.full(
        (num_seqs, max_blocks), -1, dtype=torch.int32, device=device
    )
    offset = 1
    for row, count in enumerate(num_blocks_per_seq):
        block_table[row, :count] = physical_blocks[offset : offset + count]
        offset += count

    query = torch.randn(num_seqs, 8, 512, dtype=torch.bfloat16, device=device)
    kv_cache = torch.randn(num_blocks, 2, 16, 1024, dtype=torch.bfloat16, device=device)
    softmax_scale = 512**-0.5
    expected = torch.empty_like(query)
    key_cache, value_cache = kv_cache.transpose(1, 2).split(512, dim=-1)
    unified_attention(
        q=query,
        k=key_cache,
        v=value_cache,
        out=expected,
        cu_seqlens_q=torch.arange(num_seqs + 1, dtype=torch.int32, device=device),
        max_seqlen_q=1,
        seqused_k=seq_lens,
        max_seqlen_k=max(seq_lens_list),
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_table,
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=0,
    )

    part_o_size, part_ml_size = hd512_partial_scratch_shape(num_seqs)
    part_o = torch.empty(part_o_size, dtype=torch.float32, device=device)
    part_ml = torch.empty(part_ml_size, dtype=torch.float32, device=device)
    actual = torch.empty_like(query)
    hd512_decode_attention(
        query,
        kv_cache,
        block_table,
        seq_lens,
        part_o,
        part_ml,
        actual,
        softmax_scale,
    )

    # Accumulation noise can round the two bf16 outputs to adjacent values.
    torch.testing.assert_close(actual[1:], expected[1:], atol=2e-3, rtol=3e-2)
    torch.testing.assert_close(actual[0], torch.zeros_like(actual[0]))
