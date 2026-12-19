# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Regression tests for CutlassMLA using the shared WorkspaceManager."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from vllm.platforms import current_platform

from vllm.v1.attention.backends.mla import cutlass_mla
from vllm.v1.worker import workspace as ws_mod


def _make_impl(num_kv_splits: int = -1) -> cutlass_mla.CutlassMLAImpl:
    impl = object.__new__(cutlass_mla.CutlassMLAImpl)
    impl._block_size = cutlass_mla._CUTLASS_MLA_BLOCK_SIZE
    impl._sm_count = 148
    impl._num_kv_splits = num_kv_splits
    impl.scale = 1.0
    impl.need_to_return_lse_for_decode = False
    return impl


def _call_forward(
    impl: cutlass_mla.CutlassMLAImpl, device: torch.device
) -> torch.Tensor:
    q_nope = torch.zeros((1, 16, 512), device=device)
    q_pe = torch.zeros((1, 16, 64), device=device)
    kv = torch.zeros((1, 128, 576), device=device)
    meta = SimpleNamespace(
        num_reqs=1,
        max_query_len=1,
        decode=SimpleNamespace(seq_lens=None, block_table=None),
    )
    layer = SimpleNamespace(_q_scale_float=1.0, _k_scale_float=1.0)
    seen: list[torch.Tensor] = []

    def _capture(*args):
        seen.append(args[5])
        return torch.empty_like(q_nope), torch.empty(0, device=device)

    with patch.object(impl, "_sm100_cutlass_mla_decode", side_effect=_capture):
        impl.forward_mqa((q_nope, q_pe), kv, meta, layer)
    return seen[0]


@pytest.fixture(autouse=True)
def _reset_workspace_manager(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ws_mod, "dbo_current_ubatch_id", lambda: 0)
    ws_mod.reset_workspace_manager()
    yield
    ws_mod.reset_workspace_manager()


def test_reserve_workspace_sizes_shared_buffer(monkeypatch: pytest.MonkeyPatch):
    ws_mod.init_workspace_manager(torch.device("cpu"))
    impl = _make_impl(num_kv_splits=4)
    fake_cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=64))
    monkeypatch.setattr(cutlass_mla, "get_current_vllm_config", lambda: fake_cfg)
    monkeypatch.setattr(cutlass_mla, "_INITIAL_WORKSPACE_BYTES", 256)

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=128
    ):
        impl.reserve_workspace()
    assert ws_mod.current_workspace_manager()._current_workspaces[0].numel() == 256

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=1024
    ):
        impl.reserve_workspace()
    assert ws_mod.current_workspace_manager()._current_workspaces[0].numel() == 1024


def test_forward_mqa_reuses_locked_workspace_and_rejects_growth():
    ws_mod.init_workspace_manager(torch.device("cpu"))
    impl = _make_impl()

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=512
    ):
        buf0 = _call_forward(impl, torch.device("cpu"))
    ws_mod.lock_workspace()

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=256
    ):
        buf1 = _call_forward(impl, torch.device("cpu"))
    assert buf1.data_ptr() == buf0.data_ptr()

    with (
        patch.object(
            cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=1024
        ),
        pytest.raises(AssertionError, match="Workspace is locked"),
    ):
        _call_forward(impl, torch.device("cpu"))


def test_forward_mqa_zero_workspace_when_manager_initialized():
    ws_mod.init_workspace_manager(torch.device("cpu"))
    impl = _make_impl()

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=0
    ):
        buf = _call_forward(impl, torch.device("cpu"))
    assert buf.shape == (0,)
    assert buf.dtype == torch.uint8


@pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA required")
def test_forward_mqa_keeps_captured_cuda_graph_safe_when_locked():
    ws_mod.init_workspace_manager(torch.device("cuda"))
    impl = _make_impl()

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=4096
    ):
        ws = _call_forward(impl, torch.device("cuda"))
    ws.fill_(3)
    out = torch.empty_like(ws)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out.copy_(ws)
    torch.accelerator.synchronize()
    ws_mod.lock_workspace()

    with patch.object(
        cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=2048
    ):
        assert _call_forward(impl, torch.device("cuda")).data_ptr() == ws.data_ptr()
    with (
        patch.object(
            cutlass_mla.ops, "sm100_cutlass_mla_get_workspace_size", return_value=65536
        ),
        pytest.raises(AssertionError, match="Workspace is locked"),
    ):
        _call_forward(impl, torch.device("cuda"))

    g.replay()
    torch.accelerator.synchronize()
    assert torch.all(out == 3)
