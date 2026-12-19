# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.hierarchical_custom_all_reduce import (
    HierarchicalCustomAllReduce,
)


def _make_comm(
    min_bytes: int = 65536,
    max_bytes: int = 573440,
    socket_oneshot: bool = True,
    pair_oneshot: bool = True,
) -> HierarchicalCustomAllReduce:
    comm = HierarchicalCustomAllReduce.__new__(HierarchicalCustomAllReduce)
    comm.disabled = False
    comm._min_bytes = min_bytes
    comm._max_bytes = max_bytes
    comm._socket_ca = Mock()
    comm._socket_ca._should_fly_oneshot.return_value = socket_oneshot
    comm._pair_ca = Mock()
    comm._pair_ca._should_fly_oneshot.return_value = pair_oneshot
    return comm


@pytest.mark.parametrize(
    ("num_elems", "expected"),
    [
        (16384, False),   # 32 KiB < 64 KiB
        (32768, True),    # 64 KiB (inclusive lower bound)
        (114688, True),   # 224 KiB
        (262144, True),   # 512 KiB
        (286720, False),  # 560 KiB (exclusive upper bound)
    ],
)
def test_should_all_reduce_byte_window(num_elems: int, expected: bool) -> None:
    comm = _make_comm()
    x = torch.empty(num_elems, dtype=torch.bfloat16)
    assert comm.should_all_reduce(x) is expected


def test_should_all_reduce_rejects_non_contiguous_and_unsupported_dtype() -> None:
    comm = _make_comm()
    x = torch.empty((64, 1024), dtype=torch.bfloat16).t()  # 128 KiB, non-contiguous
    assert not x.is_contiguous()
    assert comm.should_all_reduce(x) is False

    x_int = torch.empty(65536, dtype=torch.int32)  # 256 KiB, int32
    assert comm.should_all_reduce(x_int) is False


def test_should_all_reduce_requires_both_laps_fly_oneshot() -> None:
    x = torch.empty(114688, dtype=torch.bfloat16)  # 224 KiB
    assert _make_comm(socket_oneshot=False, pair_oneshot=True).should_all_reduce(x) is False
    assert _make_comm(socket_oneshot=True, pair_oneshot=False).should_all_reduce(x) is False
    assert _make_comm(socket_oneshot=True, pair_oneshot=True).should_all_reduce(x) is True


def test_all_reduce_runs_socket_then_pair_and_handles_fallback() -> None:
    comm = _make_comm()
    x = torch.ones(32768, dtype=torch.bfloat16)
    mid = x * 4
    final = mid * 2
    comm._socket_ca.custom_all_reduce.return_value = mid
    comm._pair_ca.custom_all_reduce.return_value = final

    out = comm.all_reduce(x)
    assert out is final
    comm._socket_ca.custom_all_reduce.assert_called_once_with(x)
    comm._pair_ca.custom_all_reduce.assert_called_once_with(mid)

    # Fallback when lap 1 returns None
    comm._socket_ca.custom_all_reduce.return_value = None
    comm._pair_ca.custom_all_reduce.reset_mock()
    assert comm.all_reduce(x) is None
    comm._pair_ca.custom_all_reduce.assert_not_called()


def test_cuda_communicator_dispatches_hier_ca_before_flat_ca() -> None:
    communicator = CudaCommunicator.__new__(CudaCommunicator)
    communicator.fi_ar_comm = None
    communicator.fi_pcie_ipc_ar_comm = None
    communicator.pynccl_comm = None
    communicator.qr_comm = None
    communicator.use_aiter_allreduce = True
    communicator.aiter_ar_comm = Mock(disabled=False)
    communicator.ca_comm = Mock(disabled=False)
    communicator.symm_mem_comm = None

    hier_ca = _make_comm()
    expected = torch.zeros(32768, dtype=torch.bfloat16)
    hier_ca._socket_ca.custom_all_reduce.return_value = expected
    hier_ca._pair_ca.custom_all_reduce.return_value = expected
    communicator.hier_ca_comm = hier_ca

    x = torch.ones(32768, dtype=torch.bfloat16)
    out = communicator.all_reduce(x)
    assert out is expected
    communicator.aiter_ar_comm.custom_all_reduce.assert_not_called()
    communicator.ca_comm.custom_all_reduce.assert_not_called()
