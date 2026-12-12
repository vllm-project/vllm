# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which steps the gfx942 specialized decode takes under DSpark 7 (8 rows a
request): whole uniform verify steps go to the kernels; ragged, mixed, prefill
and piecewise-graph steps go stock. Host only, no GPU."""

import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context
from vllm.models.muse_spark.amd.specialized_decode.refusals import step_refusal
from vllm.v1.attention.backends.rocm_aiter_fa import (
    AiterFlashAttentionDecodeMetadata,
    AiterFlashAttentionMetadata,
)

Q = 8
WIDTHS = [8, 16, 24, 32, 40, 48, 56, 64]
NAMES = ["layers.0.attn", "layers.1.attn"]


def _md(decodes: int, decode_query_len: int, prefills: int = 0):
    empty = torch.empty(0, dtype=torch.int32)
    return AiterFlashAttentionMetadata(
        num_actual_tokens=decodes * decode_query_len,
        query_start_loc=empty,
        max_seq_len=0,
        seq_lens=empty,
        slot_mapping=empty,
        block_table=empty,
        causal=True,
        num_decodes=decodes,
        num_decode_tokens=decodes * decode_query_len,
        num_prefills=prefills,
        num_extends=0,
        num_extend_tokens=0,
        decode_metadata=AiterFlashAttentionDecodeMetadata(decode_query_len),
        prefill_metadata=None,
        extend_metadata=None,
        k_scale=None,
        v_scale=None,
    )


@pytest.mark.parametrize(
    ("rows", "query_len", "md", "mode", "expected"),
    [
        (16, Q, _md(2, Q), CUDAGraphMode.FULL, None),
        (8, 1, _md(8, 1), CUDAGraphMode.FULL, None),
        (16, Q, _md(2, Q - 1), CUDAGraphMode.FULL, "query-len:7"),
        (16, Q, _md(16, 1), CUDAGraphMode.FULL, "width:16/16"),
        (16, Q, _md(1, Q, prefills=1), CUDAGraphMode.FULL, "not-decode"),
        (12, Q, _md(1, Q), CUDAGraphMode.FULL, "rows:12"),
        (16, Q, _md(2, Q), CUDAGraphMode.PIECEWISE, "cudagraph:PIECEWISE"),
    ],
    ids=[
        "verify",
        "plain-decode",
        "ragged",
        "plain-width",
        "mixed",
        "rows",
        "piecewise",
    ],
)
def test_step_refusal(rows, query_len, md, mode, expected):
    ctx = ForwardContext(
        no_compile_layers={},
        attn_metadata=dict.fromkeys(NAMES, md),
        slot_mapping={},
        cudagraph_runtime_mode=mode,
    )
    with override_forward_context(ctx):
        assert step_refusal(rows, WIDTHS, NAMES, query_len) == expected
