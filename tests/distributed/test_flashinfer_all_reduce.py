# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import flashinfer_all_reduce as fi_ar

MiB = 1024 * 1024


def _uninitialized_comm() -> fi_ar.FlashInferAllReduce:
    comm = fi_ar.FlashInferAllReduce.__new__(fi_ar.FlashInferAllReduce)
    comm.disabled = False
    comm.group = object()
    comm.device = torch.device("cuda:0")
    comm.world_size = 2
    comm.rank = 0
    comm.max_workspace_size = 8 * MiB
    comm.uses_tuned_max_size = False
    return comm


def _fake_tensor(shape, dtype) -> SimpleNamespace:
    element_size = torch.empty((), dtype=dtype).element_size()
    numel = shape[0] * shape[1]
    return SimpleNamespace(
        is_cuda=True,
        is_contiguous=lambda: True,
        shape=shape,
        dtype=dtype,
        nbytes=numel * element_size,
        element_size=lambda: element_size,
    )


@pytest.mark.parametrize(
    ("shape", "dtype", "expected"),
    [
        # Mamba2 with n_groups=1 all-reduces an fp32 (num_tokens, 1) partial sum.
        ((16, 1), torch.float32, False),
        ((16, 2), torch.float32, False),
        ((16, 0), torch.bfloat16, False),
        ((16, 1), torch.bfloat16, False),
        ((16, 4), torch.bfloat16, False),
        ((16, 4), torch.float32, True),
        ((16, 8), torch.bfloat16, True),
        ((16, 4096), torch.bfloat16, True),
    ],
)
def test_should_use_requires_16_byte_row_width(monkeypatch, shape, dtype, expected):
    comm = _uninitialized_comm()
    monkeypatch.setattr(
        fi_ar,
        "get_fi_ar_workspace",
        lambda **_: SimpleNamespace(
            backend="mnnvl", is_buffer_size_sufficient=lambda **__: True
        ),
    )

    assert comm.should_use_fi_ar(_fake_tensor(shape, dtype)) is expected


def test_narrow_row_does_not_allocate_a_workspace(monkeypatch):
    # Workspace creation is collective, so a shape the kernel cannot accept must
    # be rejected before any rank starts allocating one.
    def _fail(*_, **__):
        raise AssertionError("workspace must not be created for a rejected shape")

    monkeypatch.setattr(fi_ar, "get_fi_ar_workspace", _fail)

    comm = _uninitialized_comm()
    assert comm.should_use_fi_ar(_fake_tensor((16, 1), torch.float32)) is False


def test_token_bound_follows_row_width(monkeypatch):
    # The size cutoff bounds every row width: the first width seen must not set
    # the row limit of narrower inputs, or the workspace size they request.
    requested_bytes = []

    def get_workspace(max_token_num, hidden_dim, dtype, **_):
        requested_bytes.append(max_token_num * hidden_dim * dtype.itemsize)
        return SimpleNamespace(
            backend="mnnvl", is_buffer_size_sufficient=lambda **_: True
        )

    monkeypatch.setattr(fi_ar, "get_fi_ar_workspace", get_workspace)

    comm = _uninitialized_comm()
    for rows, hidden_dim, expected in [
        (1024, 4096, True),
        (4096, 1024, True),
        (4097, 1024, False),
    ]:
        x = _fake_tensor((rows, hidden_dim), torch.bfloat16)
        assert comm.should_use_fi_ar(x) is expected
    assert set(requested_bytes) == {comm.max_workspace_size}


def test_one_workspace_per_row_size(monkeypatch):
    workspaces = []

    def create_workspace(*_):
        workspaces.append(
            Mock(backend="mnnvl", is_buffer_size_sufficient=lambda **_: True)
        )
        return workspaces[-1]

    monkeypatch.setattr(fi_ar, "_fi_ar_workspaces", {})
    monkeypatch.setattr(fi_ar, "_resolve_fi_ar_backend", lambda _: ("mnnvl", True))
    monkeypatch.setattr(fi_ar, "_get_tuned_standalone_max_size", lambda *_: None)
    monkeypatch.setattr(fi_ar, "_create_workspace", create_workspace)

    comm = _uninitialized_comm()
    for shape, dtype, expected, created in [
        # A batch above the size cutoff, as in memory profiling, creates it too.
        ((4097, 1024), torch.bfloat16, False, 1),
        ((16, 1024), torch.bfloat16, True, 1),
        ((1, 512), torch.float32, True, 1),
        ((16, 512), torch.bfloat16, True, 2),
        ((16, 1024), torch.float32, True, 3),
    ]:
        assert comm.should_use_fi_ar(_fake_tensor(shape, dtype)) is expected
        assert len(workspaces) == created

    fi_ar.destroy_fi_ar_workspace()
    for workspace in workspaces:
        workspace.destroy.assert_called_once_with()
    assert not fi_ar._fi_ar_workspaces


def _sm100(monkeypatch):
    from vllm.platforms.interface import DeviceCapability

    platform = SimpleNamespace(
        is_cuda=lambda: True, get_device_capability=lambda: DeviceCapability(10, 0)
    )
    monkeypatch.setattr("vllm.platforms.current_platform", platform)
    monkeypatch.setattr(fi_ar, "current_platform", platform)


@pytest.mark.parametrize(
    ("mode", "use_standalone", "explicit", "trtllm_tokens"),
    [
        # auto, mnnvl has no multicast -> trtllm; the tuned standalone request
        # (128 MiB = 13107 tokens) is kept, as on main.
        ("auto", "1", False, 13107),
        # The same fallback without standalone all-reduce: the 1 MiB fusion limit
        # (main: its 1 MiB default).
        ("auto", "0", False, 102),
        # Explicit trtllm: no tuned standalone size, 1 MiB (main: the same).
        ("trtllm", "1", False, 102),
        # An explicit fusion size (set by the pass) wins: 16 MiB.
        ("trtllm", "1", True, 1638),
    ],
)
def test_trtllm_workspace_size(
    monkeypatch, mode, use_standalone, explicit, trtllm_tokens
):
    _sm100(monkeypatch)
    monkeypatch.setenv("VLLM_ALLREDUCE_USE_FLASHINFER", use_standalone)
    monkeypatch.setattr(fi_ar, "_fi_ar_workspaces", {})
    monkeypatch.setattr(fi_ar, "_fi_ar_workspace_groups", {})
    fallback = mode == "auto"
    monkeypatch.setattr(
        fi_ar,
        "_resolve_fi_ar_backend",
        lambda group: ("mnnvl", True) if fallback else ("trtllm", False),
    )
    monkeypatch.setattr(fi_ar, "_node_count", lambda group: 1)
    monkeypatch.setattr(fi_ar, "_mnnvl_group_supported", lambda *_: True)
    monkeypatch.setattr(fi_ar, "TorchDistBackend", lambda group: None, raising=False)
    created = {}

    def _create(**kwargs):
        created[kwargs["backend"]] = kwargs["max_token_num"]
        # mc_ptr=0: no multicast, so the mnnvl workspace is dropped.
        return SimpleNamespace(
            backend=kwargs["backend"], mc_ptr=0, destroy=lambda: None
        )

    monkeypatch.setattr(
        fi_ar,
        "flashinfer_comm",
        SimpleNamespace(create_allreduce_fusion_workspace=_create),
    )
    # The fusion pass asks with its budget (16 MB here) and says whether the
    # user set it.
    workspace = fi_ar.get_fi_ar_workspace(
        world_size=8,
        rank=0,
        max_token_num=1638,
        hidden_dim=5120,
        dtype=torch.bfloat16,
        group=object(),
        fusion_size_explicit=explicit,
    )

    assert workspace.backend == "trtllm"
    assert ("mnnvl" in created) is fallback
    assert created["trtllm"] == trtllm_tokens


@pytest.mark.parametrize(
    ("uses_tuned_max_size", "expected"), [(True, True), (False, False)]
)
def test_standalone_trtllm_limit(monkeypatch, uses_tuned_max_size, expected):
    # The fused 1 MiB limit applies to standalone all-reduce only when its budget
    # is the default one; a tuned standalone size stays as on main.
    _sm100(monkeypatch)
    monkeypatch.setattr(
        fi_ar,
        "get_fi_ar_workspace",
        lambda **_: SimpleNamespace(
            backend="trtllm", is_buffer_size_sufficient=lambda **__: True
        ),
    )
    comm = _uninitialized_comm()
    comm.world_size = 8
    comm.max_workspace_size = 128 * MiB if uses_tuned_max_size else 16 * MiB
    comm.uses_tuned_max_size = uses_tuned_max_size

    # 205 x 5120 BF16 is 2 MiB.
    tensor = _fake_tensor((205, 5120), torch.bfloat16)
    assert comm.should_use_fi_ar(tensor) is expected


@pytest.mark.parametrize(("num_tokens", "expected"), [(102, True), (205, False)])
def test_gemma_op_keeps_the_trtllm_limit(monkeypatch, num_tokens, expected):
    from vllm.model_executor.layers import fused_allreduce_gemma_rms_norm as gemma

    _sm100(monkeypatch)
    monkeypatch.setattr(gemma, "flashinfer_trtllm_fused_allreduce_norm", object())
    monkeypatch.setattr(gemma, "_AR_RESIDUAL_RMS_NORM", object())
    monkeypatch.setattr(gemma, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(gemma, "get_tp_group", lambda: SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(
        gemma,
        "get_fi_ar_workspace",
        lambda **_: SimpleNamespace(
            backend="trtllm", is_buffer_size_sufficient=lambda **__: True
        ),
    )
    hidden_states = _fake_tensor((num_tokens, 5120), torch.bfloat16)
    hidden_states.dim = lambda: 2

    assert gemma._can_use_flashinfer(hidden_states, 8)[0] is expected
