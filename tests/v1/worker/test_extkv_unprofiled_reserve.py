# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Extensible KV sizing reserve for eager per-step workspaces (CPU only): the
registry, and the sparse indexer's decode-logits peak it registers."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import sparse_attn_indexer as sai
from vllm.utils.math_utils import round_up
from vllm.v1.worker import extensible_kv_cache as ekv

GIB = 1 << 30


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch):
    monkeypatch.setattr(ekv, "_UNPROFILED_WORKSPACES", {})
    monkeypatch.delenv("VLLM_EXTKV_EXTRA_RESERVE_MIB", raising=False)


def test_registry_keeps_the_largest_workspace():
    assert ekv.unprofiled_workspace_bytes() == 0
    ekv.register_unprofiled_workspace("a", 3 * GIB)
    ekv.register_unprofiled_workspace("a", 1 * GIB)  # a smaller layer: max kept
    ekv.register_unprofiled_workspace("b", 2 * GIB)
    # Layers run one at a time: only the largest workspace is live at once.
    assert ekv.unprofiled_workspace_bytes() == 3 * GIB


def test_registry_adds_the_stated_extra_margin(monkeypatch):
    ekv.register_unprofiled_workspace("a", GIB)
    monkeypatch.setenv("VLLM_EXTKV_EXTRA_RESERVE_MIB", "256")
    assert ekv.unprofiled_workspace_bytes() == GIB + 256 * (1 << 20)
    monkeypatch.setenv("VLLM_EXTKV_EXTRA_RESERVE_MIB", "-5")  # never below 0
    assert ekv.unprofiled_workspace_bytes() == GIB


@pytest.mark.parametrize(
    "seqs,k,mbt,rows", [(144, 4, 720, 720), (90, 4, 8192, 450), (64, 0, 32, 32)]
)
def test_max_decode_rows(seqs, k, mbt, rows):
    spec = SimpleNamespace(num_speculative_tokens=k) if k else None
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=seqs, max_num_batched_tokens=mbt),
        speculative_config=spec,
    )
    assert sai.max_decode_rows(cfg) == rows


@pytest.mark.parametrize("dtype,split", [(torch.bfloat16, 384), (torch.float32, 256)])
@pytest.mark.parametrize("rows,max_len", [(720, 1 << 20), (450, 1 << 20), (7, 1000)])
def test_decode_logits_reserve_generic_topk(monkeypatch, dtype, split, rows, max_len):
    """Generic top-k (no DCP merge): DeepGEMM logits at the aligned stride plus,
    for 16-bit logits, their FP32 copy at the same stride; both live at once."""
    monkeypatch.setattr(sai, "_prefill_logits_dtype", lambda: (dtype, split))
    stride = round_up(max_len, sai.math.lcm(split, 1024 // dtype.itemsize))
    copy = 4 if dtype != torch.float32 else 0
    want = rows * stride * (dtype.itemsize + copy)
    got = sai.decode_logits_reserve_bytes(rows, max_len, "auto", 2048, 0, 1, 1, False)
    assert got == want
    # Exceeds the old flat rows x max_model_len x 4 count for 16-bit logits.
    assert got >= rows * max_len * 4


def test_decode_logits_reserve_skips_copy_for_bf16_rankers(monkeypatch):
    monkeypatch.setattr(sai, "_prefill_logits_dtype", lambda: (torch.bfloat16, 384))
    stride = round_up(1 << 20, 1536)
    for backend in ("deep_select", "trtllm_gvr2"):
        got = sai.decode_logits_reserve_bytes(720, 1 << 20, backend, 2048, 0, 1, 1, False)
        assert got == 720 * stride * 2


def test_decode_logits_reserve_matches_the_profile_helper(monkeypatch):
    """Same bytes as the profile run's helper for the same gates."""
    monkeypatch.setattr(sai, "_prefill_logits_dtype", lambda: (torch.bfloat16, 384))
    got = sai.decode_logits_reserve_bytes(336, 1 << 20, "auto", 2048, 0, 1, 1, False)
    ref = sai._decode_logits_profile_bytes(336, 1 << 20, torch.bfloat16, 1536, True, 0, 1)
    assert got == ref


def test_register_decode_logits_workspace(monkeypatch):
    """The shared registration (SparseAttnIndexer and Kimi K3's DSA indexer)
    records the decode logits peak at the most decode rows."""
    monkeypatch.setattr(sai, "_prefill_logits_dtype", lambda: (torch.bfloat16, 384))
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=90, max_num_batched_tokens=720),
        speculative_config=SimpleNamespace(num_speculative_tokens=7),
    )
    got = sai.register_decode_logits_workspace(cfg, 1 << 20, "auto", 2048, 0, 4, 1, False)
    assert got == 720 * round_up(1 << 20, 1536) * 6
    assert ekv.unprofiled_workspace_bytes() == got
