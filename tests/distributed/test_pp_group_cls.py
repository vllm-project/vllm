# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`ParallelConfig.pp_group_cls` replaces the class of the PP group only."""

import contextlib
import os
import tempfile
from unittest.mock import Mock

import pytest
import torch

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    cleanup_dist_env_and_memory,
    get_pp_group,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)


class RecordingPPGroup(GroupCoordinator):
    sent: list[dict] = []

    def send_tensor_dict(self, tensor_dict, dst=None, *args, **kwargs):
        self.sent.append(tensor_dict)
        return None


@contextlib.contextmanager
def _dist_env(pp_group_cls: str):
    fd, path = tempfile.mkstemp()
    os.close(fd)
    config = VllmConfig(parallel_config=ParallelConfig(pp_group_cls=pp_group_cls))
    try:
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{path}",
                local_rank=0,
                backend="gloo",
            )
            try:
                initialize_model_parallel(1, 1)
                yield
            finally:
                cleanup_dist_env_and_memory()
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


def test_pp_group_cls_is_used_for_pp_group_only():
    with _dist_env(f"{__name__}.RecordingPPGroup"):
        pp_group = get_pp_group()
        assert type(pp_group) is RecordingPPGroup
        assert type(get_tp_group()) is GroupCoordinator
        assert pp_group.unique_name.startswith("pp")

        pp_group.send_tensor_dict({"x": 1})
        assert RecordingPPGroup.sent == [{"x": 1}]


def test_pp_group_cls_must_be_group_coordinator():
    with (
        pytest.raises(TypeError, match="GroupCoordinator subclass"),
        _dist_env("collections.OrderedDict"),
    ):
        pass


def test_sibling_broadcast_default_uses_the_given_group():
    calls = []

    class BroadcastGroup:
        def broadcast(self, tensor, src=0):
            calls.append((tensor.tolist(), src))
            return tensor

    with _dist_env(""):
        tensor = torch.arange(4)
        get_pp_group().sibling_broadcast(tensor, src=1, group=BroadcastGroup())
        assert calls == [([0, 1, 2, 3], 1)]


def test_sampled_token_broadcast_goes_through_pp_group(monkeypatch):
    """The V2 runner's sampled-token broadcast goes through the PP group, so
    a `pp_group_cls` can carry it over its own transport."""
    from vllm.distributed import parallel_state
    from vllm.distributed.pp_transport import NcclBroadcast

    calls = []
    broadcast_group = Mock(world_size=2)

    class FakePPGroup:
        def sibling_broadcast(self, tensor, src, group):
            calls.append((tuple(tensor.shape), src, group))

    monkeypatch.setattr(parallel_state, "_PP", FakePPGroup())
    monkeypatch.setattr(
        parallel_state, "get_pp_broadcast_group", lambda: broadcast_group
    )
    bcast = NcclBroadcast({"sampled": (torch.int64, 2)}, torch.device("cpu"))
    bcast.send({"sampled": torch.zeros(2, 1, dtype=torch.int64)})
    out = bcast.recv({"sampled": (2, 2)})
    assert out["sampled"].shape == (2, 2)
    assert calls == [((2, 1), 1, broadcast_group), ((2, 2), 1, broadcast_group)]
