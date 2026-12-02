# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DCP path's row bound and the trtllm-gen softmax-stats slab it sizes
(AttentionConfig.dcp_path_row_bound / dcp_prefill_layout="shardq_v2"):
stock configurations keep max_num_batched_tokens rows; a bounded decode-only
instance bounds the path at the DCP workspace's tokens; ShardQ v2 at the steps
its planner leaves on the DCP path. CPU only."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.v1.attention.backends.mla import flashinfer_mla_sparse as fi
from vllm.v1.attention.ops import dcp
from vllm.v1.attention.ops.dcp_shardq import context

MAX_TOKENS = 8192
WORKSPACE_TOKENS = 1024
FALLBACK_TOKENS = 2048


def _config(role: str | None, row_bound: bool, layout: str = "stock"):
    kv_transfer_config = None
    if role is not None:
        kv_transfer_config = SimpleNamespace(
            is_kv_consumer=role in ("kv_consumer", "kv_both"),
            is_kv_producer=role in ("kv_producer", "kv_both"),
        )
    return SimpleNamespace(
        kv_transfer_config=kv_transfer_config,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=MAX_TOKENS),
        attention_config=SimpleNamespace(
            dcp_path_row_bound=row_bound, dcp_prefill_layout=layout
        ),
    )


@pytest.fixture(autouse=True)
def _workspace_tokens():
    with (
        patch.object(
            dcp, "get_dcp_workspace_max_num_tokens", lambda _: WORKSPACE_TOKENS
        ),
        patch.object(context, "dcp_fallback_max_tokens", lambda _: FALLBACK_TOKENS),
    ):
        yield


@pytest.mark.parametrize(
    "role,bound",
    [
        (None, None),
        ("kv_producer", None),
        ("kv_both", None),
        ("kv_consumer", WORKSPACE_TOKENS),
    ],
)
def test_rows_bound_only_on_bounded_decode_only_instances(role, bound):
    assert dcp.dcp_path_rows_bound(_config(role, row_bound=True)) == bound
    # Off by default: stock behaviour on every instance.
    assert dcp.dcp_path_rows_bound(_config(role, row_bound=False)) is None


def test_shardq_v2_implies_the_bound():
    config = _config("kv_consumer", row_bound=False, layout="shardq_v2")
    assert dcp.dcp_path_rows_bound(config) == WORKSPACE_TOKENS


@pytest.mark.parametrize("role", [None, "kv_consumer"])
def test_stock_slab_and_path_keep_every_row(role):
    config = _config(role, row_bound=False)
    assert fi.dcp_path_max_rows(config, dcp_shardq_v2=False) is None
    assert fi.trtllm_gen_lse_slab_rows(config, dcp_shardq_v2=False) == MAX_TOKENS


def test_bounded_decode_only_slab_holds_the_decode_rows():
    config = _config("kv_consumer", row_bound=True)
    assert fi.dcp_path_max_rows(config, dcp_shardq_v2=False) == WORKSPACE_TOKENS
    # At least _TRTLLM_GEN_LSE_MIN_SLAB_ROWS, at most max_num_batched_tokens.
    assert fi.trtllm_gen_lse_slab_rows(config, dcp_shardq_v2=False) == max(
        WORKSPACE_TOKENS, fi._TRTLLM_GEN_LSE_MIN_SLAB_ROWS
    )


def test_shardq_v2_slab_holds_the_fallback_steps():
    config = _config(None, row_bound=False, layout="shardq_v2")
    assert fi.dcp_path_max_rows(config, dcp_shardq_v2=True) == FALLBACK_TOKENS
    assert fi.trtllm_gen_lse_slab_rows(config, dcp_shardq_v2=True) == FALLBACK_TOKENS


@pytest.mark.parametrize(
    "rows,cap", [(1, 1024), (1024, 1024), (1025, 1024), (8192, 2048)]
)
def test_lse_launches_are_balanced(rows, cap):
    per_launch = fi.trtllm_gen_lse_launch_rows(rows, cap)
    assert per_launch <= cap
    launches = -(-rows // per_launch)
    assert launches == -(-rows // cap)
    assert rows - (launches - 1) * per_launch >= per_launch - launches
