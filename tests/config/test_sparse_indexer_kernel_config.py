# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KernelConfig surface of the DSA indexer: top-k backend values and alias,
the prefill logits schedule and the logits budget (all default to stock)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import KernelConfig
from vllm.config.kernel import normalize_sparse_indexer_topk_backend

pytestmark = pytest.mark.cpu_test


def test_defaults_are_stock():
    config = KernelConfig()
    assert config.sparse_indexer_topk_backend == "auto"
    assert config.indexer_prefill_schedule == "stock"
    assert config.sparse_indexer_max_logits_mb is None


@pytest.mark.parametrize("value", ["trtllm_gvr2", "TRTLLM-GVR2"])
def test_trtllm_gvr2_is_an_alias_of_deep_select(value):
    config = KernelConfig(sparse_indexer_topk_backend=value)
    assert config.sparse_indexer_topk_backend == "deep_select"
    assert normalize_sparse_indexer_topk_backend(value) == "deep_select"


@pytest.mark.parametrize("value", ["deep_select", "flashinfer_gvr2"])
def test_topk_backend_values(value):
    config = KernelConfig(sparse_indexer_topk_backend=value)
    assert config.sparse_indexer_topk_backend == value


@pytest.mark.parametrize("value", ["trtllm_gvr2_nondet", "balanced"])
def test_unknown_backends_are_rejected(value):
    with pytest.raises(ValueError):
        KernelConfig(sparse_indexer_topk_backend=value)


def test_prefill_schedule_values():
    config = KernelConfig(indexer_prefill_schedule="cost-balanced")
    assert config.indexer_prefill_schedule == "cost_balanced"
    with pytest.raises(ValueError):
        KernelConfig(indexer_prefill_schedule="balanced")


def test_max_logits_mb_must_be_positive():
    config = KernelConfig(sparse_indexer_max_logits_mb=1024)
    assert config.sparse_indexer_max_logits_mb == 1024
    with pytest.raises(ValueError):
        KernelConfig(sparse_indexer_max_logits_mb=0)


def test_cli_accepts_the_alias():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = EngineArgs.add_cli_args(FlexibleArgumentParser())
    args = parser.parse_args(["--sparse-indexer-topk-backend", "trtllm_gvr2"])
    assert args.sparse_indexer_topk_backend == "deep_select"
    args = parser.parse_args(["--sparse-indexer-topk-backend", "deep_select"])
    assert args.sparse_indexer_topk_backend == "deep_select"


def _merge_config(topk_backend: str, logits_dtype: str):
    kernel_config = KernelConfig(sparse_indexer_topk_backend=topk_backend)
    attention_config = SimpleNamespace(
        resolve_indexer_logits_dtype=lambda default: logits_dtype
    )
    return SimpleNamespace(
        kernel_config=kernel_config, attention_config=attention_config
    )


def test_dcp_merge_warms_bf16_logits_only_for_deep_select(monkeypatch):
    """The DCP top-k candidate pack is compiled for BF16 logits only when the
    deep_select top-k keeps them (SM100, BF16 indexer logits); stock keeps the
    FP32 variant alone."""
    pytest.importorskip("cutlass")
    from vllm.model_executor.kernels.attention.dsa import dcp_indexer_cutedsl
    from vllm.platforms import current_platform

    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda major: major == 100
    )
    dtypes = dcp_indexer_cutedsl.dcp_merge_logits_dtypes
    assert dtypes(_merge_config("auto", "bfloat16")) == (torch.float32,)
    assert dtypes(_merge_config("deep_select", "float32")) == (torch.float32,)
    assert dtypes(_merge_config("deep_select", "bfloat16")) == (
        torch.float32,
        torch.bfloat16,
    )

