# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""rocm_custom_paged_attention_skip_reasons() must agree with
use_rocm_custom_paged_attention(): no reasons exactly when the kernel is used."""

import itertools

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm-only helpers", allow_module_level=True)

import vllm.platforms.rocm as rocm  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_predicate_cache():
    # use_rocm_custom_paged_attention is @cache'd: clear it so each arch sees
    # its own answers, and so the patched arch does not leak into other tests.
    rocm.use_rocm_custom_paged_attention.cache_clear()
    yield
    rocm.use_rocm_custom_paged_attention.cache_clear()


GRID = list(
    itertools.product(
        [torch.bfloat16, torch.half, torch.float32],  # qtype
        [64, 80, 96, 128, 256],  # head_size
        [16, 32, 64],  # block_size
        [1, 3, 7, 16, 32],  # gqa_ratio
        [4096, 128 * 1024 + 1],  # max_seq_len
        [0, (-1, -1), 4096],  # sliding_window
        ["auto", "fp8"],  # kv_cache_dtype
        [False, True],  # alibi
        [False, True],  # sinks
    )
)


@pytest.mark.parametrize("arch", ["cdna", "gfx1x", "other"])
def test_skip_reasons_match_predicate(monkeypatch, arch):
    monkeypatch.setattr(rocm, "on_cdna", lambda: arch == "cdna")
    monkeypatch.setattr(rocm, "_ON_GFX1X", arch == "gfx1x")
    alibi = torch.zeros(1)
    sinks = torch.zeros(1)
    for qt, hs, bs, gqa, msl, sw, kvd, has_alibi, has_sinks in GRID:
        args = (qt, hs, bs, gqa, msl, sw, kvd, alibi if has_alibi else None)
        kwargs = {"sinks": sinks if has_sinks else None}
        used = rocm.use_rocm_custom_paged_attention(*args, **kwargs)
        reasons = rocm.rocm_custom_paged_attention_skip_reasons(*args, **kwargs)
        assert used == (not reasons), (arch, args, kwargs, reasons)


def test_skip_reasons_name_the_cause(monkeypatch):
    monkeypatch.setattr(rocm, "on_cdna", lambda: True)
    reasons = rocm.rocm_custom_paged_attention_skip_reasons(
        torch.bfloat16, 96, 64, 4, 4096, 4096, "auto"
    )
    assert reasons == [
        "sliding window",
        "head size 96 (supported: 64, 128)",
        "block size 64 (supported: 16, 32)",
    ]
