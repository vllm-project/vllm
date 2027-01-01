# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel choice for chunked prefill on the trtllm-gen generation kernel."""

import pytest

from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv

if not current_platform.is_cuda():
    pytest.skip("FlashInfer backend requires a CUDA platform.", allow_module_level=True)

from vllm.v1.attention.backends.flashinfer import (  # noqa: E402
    trtllm_gen_prefill_sm_count,
)

HQ, HKV, D, SMS = 16, 2, 256, 212
WS = 394 * 1024 * 1024


def choose(q, kv, ws=WS):
    return choose_batch([q], [kv], ws)


def choose_batch(qs, kvs, ws=WS):
    return trtllm_gen_prefill_sm_count(qs, kvs, HQ, HKV, D, SMS, ws)


def test_empty_or_invalid_inputs_return_none():
    assert trtllm_gen_prefill_sm_count([], [], HQ, HKV, D, SMS, WS) is None
    assert trtllm_gen_prefill_sm_count([128], [0], HQ, HKV, D, SMS, WS) is None
    assert trtllm_gen_prefill_sm_count([128], [131200], HQ, 0, D, SMS, WS) is None


@pytest.mark.parametrize("q,kv", [(4096, 4096), (2048, 10240), (4096, 30000)])
def test_short_prefix_keeps_context_kernel(q, kv):
    # Causal tiles of a chunk without a long prefix are unequal; the wave model
    # does not hold there.
    assert choose(q, kv) is None


@pytest.mark.parametrize(
    "q,kv",
    [(128, 131200), (512, 98816), (2096, 123664), (2144, 40736), (3336, 131976)],
)
def test_split_count_is_a_multiple_of_ctas_and_fits(q, kv):
    sm = choose(q, kv)
    assert sm is not None
    num_ctas = cdiv(q, 16) * HKV  # 128 rows = 16 tokens x 8 heads/kv
    assert sm % num_ctas == 0
    splits = sm // num_ctas
    assert 1 <= splits <= 8
    assert splits == 1 or kv // splits >= 8192
    assert sm * 128 * (2 * D + 8) <= WS // 2


def test_full_context_wave_keeps_context_kernel():
    # A full context wave (14*16 = 224 > 212, and 26*16 = 416 ~ 2 waves) has
    # little tail to recover; context wins.
    assert choose(3328, 60000) is None


def test_workspace_caps_splits():
    # Tight workspace forces fewer splits than the unconstrained choice.
    wide = choose(128, 131200)
    tight = choose(128, 131200, ws=16 * 1024 * 1024)
    assert wide is not None
    assert tight is None or tight < wide


def test_kv_floor_caps_splits():
    # 16k KV allows at most 2 splits of >= 8192 tokens.
    sm = choose(128, 16384)
    if sm is not None:
        num_ctas = cdiv(128, 16) * HKV
        assert sm // num_ctas <= 2


@pytest.mark.parametrize(
    "qs,kvs",
    [
        ([128, 128], [131200, 131200]),
        ([2096, 16], [123664, 123664]),
        ([64, 128, 256, 512], [90000, 110000, 80000, 120000]),
    ],
)
def test_multi_request_launch_uses_padded_grid(qs, kvs):
    sm = choose_batch(qs, kvs)
    assert sm is not None
    grid_ctas = cdiv(max(qs), 16) * HKV * len(qs)
    assert sm % grid_ctas == 0
    splits = sm // grid_ctas
    assert 1 <= splits <= 8
    assert splits == 1 or max(kvs) // splits >= 8192
    assert sm * 128 * (2 * D + 8) <= WS // 2


def test_long_sequence_alone_bounds_the_split():
    # One long sequence sets the critical path; a short one in the same launch
    # neither forbids the split nor caps it at its own length.
    sm = choose_batch([128, 128], [131200, 4000])
    grid_ctas = cdiv(128, 16) * HKV * 2
    assert sm is not None and sm % grid_ctas == 0
    assert 1 < sm // grid_ctas <= 131200 // 8192


def test_multi_request_workspace_cap_uses_padded_grid():
    qs, kvs = [2048, 16], [190000, 190000]
    grid_ctas = cdiv(max(qs), 16) * HKV * len(qs)
    # Room for one split of the padded grid only.
    tight = choose_batch(qs, kvs, ws=2 * grid_ctas * 128 * (2 * D + 8))
    assert tight == grid_ctas or tight is None
