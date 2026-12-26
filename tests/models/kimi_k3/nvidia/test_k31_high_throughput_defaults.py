# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_KIMI_K3_HIGH_THROUGHPUT fills in the settings of the pool shapes it knows and
leaves every other engine unchanged (vllm/k31_served_defaults.py)."""

import os
from types import SimpleNamespace
from unittest import mock

import pytest

from vllm import k31_served_defaults

NAME = "VLLM_KIMI_K3_HIGH_THROUGHPUT"
PREFILL = {"tp": 1, "pp": 4, "dp": 5, "seats": 32}
DEP32 = {"tp": 1, "dp": 32, "seats": 36}
HYBRID = {"tp": 8, "dp": 4, "seats": 32}


def _config(*, tp, dp, seats, dcp=None, pp=1, active=None, k=5):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"]),
        kv_transfer_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            decode_context_parallel_size=dcp or tp,
            pipeline_parallel_size=pp,
            data_parallel_size=dp,
            enable_expert_parallel=True,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=seats, max_num_active_seqs=active
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=k),
    )


def _apply(role, env, **pool):
    """The environment that apply() adds for this pool."""
    env = {"VLLM_PD_ROLE": role, **env}
    with mock.patch.dict(os.environ, env, clear=True):
        k31_served_defaults.apply(_config(**pool))
        return {n: v for n, v in os.environ.items() if n not in env}


@pytest.mark.parametrize(
    ("role", "pool", "env", "expected"),
    [
        (
            "prefill",
            PREFILL,
            {"VLLM_PP_LAYER_PARTITION": "24,24,23,22"},
            {"K31P_POOL_ROLE": "prefill", "VLLM_K31_PP_MOE_SPILL": "23:1,47:2"},
        ),
        (
            "decode",
            DEP32,
            {},
            {
                "K31_MKDEP_R2D_ROWS": "216",
                "K31_R2D_NMAX": "64",
                "K31_D_NODE_TP4_FAMS": "l0",
                "K31_LMHEAD_TP4_CAP": "128",
            },
        ),
        (
            "decode",
            DEP32 | {"active": 11},
            {},
            {
                "K31_D_NODE_TP4_FAMS": "mla,l0",
                "K31_LMHEAD_TP4_CAP": "96",
                "VLLM_K31_DEP_GENPHASE": "1",
            },
        ),
        (
            "decode",
            HYBRID,
            {"VLLM_KIMI_K3_HYBRID_EP_MOE": "1"},
            {"VLLM_K31_MLA_REQ_OWNER": "30", "K31_HYB_KDA_B32": "1"},
        ),
        (
            "decode",
            HYBRID | {"seats": 16, "k": 7},
            {"VLLM_KIMI_K3_HYBRID_EP_MOE": "1"},
            {"VLLM_K31_MLA_REQ_OWNER": "26"},
        ),
    ],
)
def test_pool_shapes(role, pool, env, expected):
    base = _apply(role, env, **pool)
    added = _apply(role, env | {NAME: "1"}, **pool)
    assert base.items() <= added.items()
    assert expected.items() <= added.items()
    assert not expected.keys() & base.keys()
    # Kernel modules read these at import, so the engine must start new processes.
    assert added["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


@pytest.mark.parametrize(
    ("role", "pool"),
    [
        ("prefill", PREFILL | {"pp": 1}),
        ("decode", DEP32 | {"dp": 28}),
        ("decode", DEP32 | {"k": 7}),
        ("decode", HYBRID),  # without VLLM_KIMI_K3_HYBRID_EP_MOE
        ("", DEP32),
    ],
)
def test_other_engines_unchanged(role, pool):
    assert _apply(role, {NAME: "1"}, **pool) == _apply(role, {}, **pool)


@pytest.mark.parametrize(
    ("role", "pool", "draft"),
    [("prefill", PREFILL, {"pp": 1}), ("decode", HYBRID, {"dcp": 1})],
)
def test_draft_config_in_worker(role, pool, draft):
    """A worker builds a second config for the draft model: it adds nothing and does
    not warn. The same shape as an engine's own config still warns."""
    env = {"VLLM_PD_ROLE": role, "VLLM_KIMI_K3_HYBRID_EP_MOE": "1", NAME: "1"}
    logger = k31_served_defaults.logger
    with (
        mock.patch.dict(os.environ, env, clear=True),
        mock.patch.object(logger, "warning_once") as warning,
    ):
        k31_served_defaults.apply(_config(**pool))
        applied = dict(os.environ)
        k31_served_defaults.apply(_config(**(pool | draft)))
        assert dict(os.environ) == applied
        warning.assert_not_called()

        os.environ.clear()
        os.environ.update(env)
        k31_served_defaults.apply(_config(**(pool | draft)))
        warning.assert_called_once()


def test_user_value_kept():
    env = {NAME: "1", "VLLM_K31_SWA_RING": "0"}
    assert "VLLM_K31_SWA_RING" not in _apply("decode", env, **DEP32)
