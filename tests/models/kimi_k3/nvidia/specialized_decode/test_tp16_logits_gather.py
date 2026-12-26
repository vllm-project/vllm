# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone TP16 verification policies. No process group or accelerator required."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

import vllm.config
from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import logits_gather


def _config(cap=6):
    pc = NS(
        tensor_parallel_size=16,
        decode_context_parallel_size=16,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    return NS(
        speculative_config=NS(
            target_parallel_config=pc, num_speculative_tokens=5, method="dspark"
        ),
        scheduler_config=NS(max_num_seqs=cap),
    )


@pytest.mark.parametrize("cap,expected", [(3, ()), (4, (24,)), (6, (24, 36))])
def test_tp16_logits_install(monkeypatch, cap, expected):
    cfg = _config(cap)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    install = Mock(return_value=())
    monkeypatch.setattr(logits_gather, "_install_gather", install)
    model = NS(
        logits_processor=NS(logits_as_input=False, use_all_gather=True),
        lm_head=NS(weight=torch.empty(10240, 8, dtype=torch.bfloat16), tp_size=16),
    )
    logits_gather.install_logits_gather(model, None, 16, 0, torch.device("cpu"), 16)
    install.assert_called_once()
    rows = install.call_args.args[-1]
    assert tuple(r for r in rows if r > 8) == expected
    assert set(range(1, 9)) <= set(rows)


@pytest.mark.parametrize(
    "key,value",
    [
        ("enable_expert_parallel", True),
        ("tensor_parallel_size", 8),
        ("decode_context_parallel_size", 8),
        ("data_parallel_size", 2),
        ("pipeline_parallel_size", 2),
    ],
)
def test_tp16_logits_topology_guard(monkeypatch, key, value):
    cfg = _config()
    setattr(cfg.speculative_config.target_parallel_config, key, value)
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    assert logits_gather._tp16_verify_rows(None, 10240) == ()


def test_tp16_logits_shape_guard(monkeypatch):
    cfg = _config()
    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: cfg)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 0))
    assert logits_gather._tp16_verify_rows(None, 10240) == ()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (10, 3))
    assert logits_gather._tp16_verify_rows(None, 20480) == ()
    cfg.speculative_config.num_speculative_tokens = 7
    assert logits_gather._tp16_verify_rows(None, 10240) == ()
    cfg.speculative_config = None
    assert logits_gather._tp16_verify_rows(None, 10240) == ()
