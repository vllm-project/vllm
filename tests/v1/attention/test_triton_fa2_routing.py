# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routing and eligibility of the TRITON_FA2 composite (runs without a GPU)."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.triton_fa2 import (
    PREFILL_MIN_QUERY_LEN,
    PrefillQueryRouting,
    TritonFA2Backend,
)


def _select(query_lens: list[int]) -> int:
    spec = BatchSpec(seq_lens=[q + 512 for q in query_lens], query_lens=query_lens)
    metadata = create_common_attn_metadata(spec, 16, torch.device("cpu"))
    return PrefillQueryRouting([], None).select(metadata)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("query_lens", "expected"),
    [
        ([1] * 8, 0),  # decode
        ([4, 4, 4], 0),  # spec-decode verify
        ([PREFILL_MIN_QUERY_LEN, 1], 0),  # still in the small-query band
        ([PREFILL_MIN_QUERY_LEN + 1], 1),  # prefill
        ([1, 1, 2048], 1),  # one prefill row sends the mixed batch to FA
    ],
)
def test_routing(query_lens, expected):
    assert _select(query_lens) == expected


@pytest.mark.parametrize(
    ("num_speculative_tokens", "expected"),
    [
        (None, AttentionCGSupport.UNIFORM_BATCH),
        (2, AttentionCGSupport.UNIFORM_BATCH),  # verify batches stay on Triton
        (PREFILL_MIN_QUERY_LEN, AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE),
    ],
)
def test_capture_stays_on_triton(num_speculative_tokens, expected):
    assert PrefillQueryRouting.capture_variant == 0
    config = SimpleNamespace(
        speculative_config=None
        if num_speculative_tokens is None
        else SimpleNamespace(
            num_speculative_tokens=num_speculative_tokens,
            max_num_new_slots_for_drafting=0,
        )
    )
    support = PrefillQueryRouting.get_cudagraph_support(config, None)  # type: ignore[arg-type]
    assert support == expected


@pytest.mark.parametrize(
    ("kwargs", "supported"),
    [
        ({}, True),
        ({"kv_cache_dtype": "fp8"}, False),
        ({"has_sink": True}, False),
        ({"use_mm_prefix": True}, False),
        ({"device_capability": DeviceCapability(9, 0)}, False),
    ],
)
def test_fails_closed(kwargs, supported):
    args = (
        dict(
            head_size=128,
            dtype=torch.bfloat16,
            kv_cache_dtype=None,
            block_size=16,
            use_mla=False,
            has_sink=False,
            use_sparse=False,
            use_mm_prefix=False,
            device_capability=DeviceCapability(8, 9),
        )
        | kwargs
    )
    capability = args["device_capability"]
    ok = TritonFA2Backend.supports_compute_capability(capability)
    ok = ok and TritonFA2Backend.supports_combination(**args) is None  # type: ignore[arg-type]
    assert ok == supported


def test_unsupported_features():
    assert not TritonFA2Backend.supports_sliding_window()
    # Either child can receive image-mask batches, and FA2 cannot build them.
    assert not TritonFA2Backend.supports_mm_prefix()
